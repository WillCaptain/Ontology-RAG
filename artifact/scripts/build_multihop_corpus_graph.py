#!/usr/bin/env python3
"""
Zero-leakage Corpus-Only Ontology-RAG World Builder for MultiHop-RAG.

STRICT BENCHMARK INTEGRITY:
  Reads ONLY artifact/benchmarks/multihop_corpus_609.json.gz (609 articles).
  Never reads or inspects MultiHopRAG.json (evaluation queries / gold answers).
"""
import collections
import datetime
import gzip
import json
import os
from pathlib import Path
import math
import re
import time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

CORPUS_PATH = os.environ.get("MULTIHOP_CORPUS", str(Path(__file__).resolve().parents[1] / "benchmarks/multihop_corpus_609.json.gz"))
OUT_DIR = os.environ.get("MULTIHOP_PREP_DIR", str(Path(__file__).resolve().parents[1] / ".cache/multihop_prepared"))
EMBED_MODEL = os.environ.get("BGE_EMBED_MODEL", "BAAI/bge-base-en-v1.5")
HF_LOCAL_ONLY = os.environ.get("HF_LOCAL_FILES_ONLY", "0") == "1"


def select_torch_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

STOP_PROPER = {
    "The", "This", "That", "These", "Those", "There", "Their", "They", "What", "When",
    "Where", "Which", "While", "With", "From", "Into", "Over", "After", "Before", "Under",
    "About", "Against", "Between", "During", "Without", "Within", "Along", "Across",
    "Behind", "Beyond", "Plus", "Except", "But", "And", "For", "Nor", "Yet", "Here",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December", "Image", "Credits", "Photo",
    "Getty", "Images", "Reuters", "Associated", "Press", "Read", "More", "Also",
    "However", "Meanwhile", "According", "Although", "Because", "Since", "Though",
    "Unless", "Until", "Whether", "First", "Second", "Third", "Last", "Next", "Many",
    "Some", "Most", "Other", "Such", "Each", "Every", "Both", "Either", "Neither",
    "Today", "Yesterday", "Tomorrow", "Year", "Years", "Month", "Months", "Week"
}


def slugify(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "unknown").lower()).strip("-")
    return (s[:max_len].strip("-") or "item")


def parse_epoch(iso_str: str) -> int:
    if not iso_str:
        return 0
    try:
        dt = datetime.datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return int(dt.timestamp())
    except Exception:
        return 0


def extract_entities(text: str, max_entities: int = 16) -> list[tuple[str, int]]:
    """Deterministic proper-noun & acronym entity extraction from corpus text."""
    counts = collections.Counter()
    # Multi-word capitalized proper noun phrases (e.g. "Sam Bankman-Fried", "New York City", "Alameda Research")
    for m in re.finditer(r"\b([A-Z][a-zA-Z0-9'-]+(?:\s+(?:of|the|and|for|in|on)\s+[A-Z][a-zA-Z0-9'-]+|\s+[A-Z][a-zA-Z0-9'-]+){1,3})\b", text):
        phrase = m.group(1).strip()
        parts = phrase.split()
        while parts and parts[0] in STOP_PROPER:
            parts = parts[1:]
        while parts and parts[-1] in STOP_PROPER:
            parts = parts[:-1]
        if len(parts) >= 2:
            clean = " ".join(parts)
            if len(clean) >= 5:
                counts[clean] += 2

    # Single salient proper nouns / acronyms (e.g. "FTX", "OpenAI", "Nvidia", "Altman")
    for m in re.finditer(r"\b([A-Z]{2,8}|[A-Z][a-z]{3,18}(?:-[A-Z][a-z]{2,15})?)\b", text):
        tok = m.group(1)
        if tok not in STOP_PROPER and not tok.isupper() or (tok.isupper() and 2 <= len(tok) <= 6 and tok not in {"US", "UK", "CEO", "CFO", "COO", "CTO", "TV", "AI", "IT", "AM", "PM", "II", "III"}):
            if tok not in STOP_PROPER:
                counts[tok] += 1

    return counts.most_common(max_entities)


def sentence_spans(body: str) -> list[tuple[int, int, int]]:
    """Returns [(start_char, end_char, word_count)] covering body cleanly on sentence/newline boundaries."""
    spans = []
    pattern = re.compile(r"[^\n.!?]+(?:[.!?]+[\"')\]]*|\n+|$)")
    for m in pattern.finditer(body):
        s, e = m.start(), m.end()
        if s == e:
            continue
        sub = body[s:e]
        lstrip_len = len(sub) - len(sub.lstrip())
        rstrip_len = len(sub) - len(sub.rstrip())
        cs = s + lstrip_len
        ce = e - rstrip_len
        if cs < ce:
            wc = len(body[cs:ce].split())
            if wc > 0:
                spans.append((cs, ce, wc))
    if not spans and body.strip():
        cs = len(body) - len(body.lstrip())
        ce = len(body.rstrip())
        spans.append((cs, ce, len(body[cs:ce].split())))
    return spans


def chunk_document_body(body: str, target_words: int = 190, max_words: int = 235) -> list[tuple[int, int]]:
    """
    Groups sentence spans into ~190-word chunks with 2-sentence (~45-word) overlap.
    Guarantees exact character range body[start_char:end_char] and never splits mid-sentence.
    """
    sents = sentence_spans(body)
    if not sents:
        return [(0, len(body))]

    chunks = []
    i = 0
    n = len(sents)
    while i < n:
        words = 0
        j = i
        while j < n:
            w = sents[j][2]
            if j > i and words + w > max_words and words >= 90:
                break
            words += w
            j += 1
            if words >= target_words:
                break
        start_char = sents[i][0]
        end_char = sents[j - 1][1]
        chunks.append((start_char, end_char))
        if j >= n:
            break
        # Step back up to 2 sentences (at most ~55 words) for boundary continuity
        back = 0
        back_words = 0
        k = j - 1
        while k > i and back < 2 and back_words + sents[k][2] <= 60:
            back_words += sents[k][2]
            back += 1
            k -= 1
        next_i = max(i + 1, j - back)
        i = next_i

    return chunks


def build_extractive_summary(title: str, source: str, category: str, author: str, pub_date: str,
                             body: str, top_entities: list[str]) -> str:
    """Builds a corpus-only rich summary covering metadata, lead facts, and salient middle/closing claims."""
    sents = sentence_spans(body)
    selected = []
    words_used = 0
    # Lead 2 sentences
    for cs, ce, wc in sents[:2]:
        selected.append(body[cs:ce].replace("\n", " "))
        words_used += wc
        if words_used >= 85:
            break
    # Pick up to 2 high-entity-density sentences from remainder of article
    if len(sents) > 3:
        ent_lower = [e.lower() for e in top_entities[:8]]
        scored = []
        for idx in range(2, len(sents)):
            cs, ce, wc = sents[idx]
            if wc < 8 or wc > 55:
                continue
            txt = body[cs:ce]
            low = txt.lower()
            score = sum(2.0 for e in ent_lower if e in low) + (1.0 if any(ch.isdigit() for ch in txt) else 0.0)
            scored.append((score, idx, txt.replace("\n", " "), wc))
        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen_idx = sorted(scored[:2], key=lambda x: x[1])
        for _, _, txt, wc in chosen_idx:
            if words_used + wc <= 185:
                selected.append(txt)
                words_used += wc

    meta = f"{title} | Source: {source} | Category: {category}"
    if author:
        meta += f" | Author: {author}"
    if pub_date:
        meta += f" | Published: {pub_date[:10]}"
    if top_entities:
        meta += f" | Entities: {', '.join(top_entities[:10])}"
    return meta + ". " + " ".join(selected)


def embed_texts_mps(texts: list[str], tok, mod, batch_size: int = 16, max_length: int = 384, device: str = "cpu") -> np.ndarray:
    """Memory-safe length-sorted batch embedding across CUDA, Apple MPS, or CPU."""
    n = len(texts)
    order = sorted(range(n), key=lambda i: len(texts[i]))
    dim = mod.config.hidden_size
    out_arr = np.zeros((n, dim), dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            batch_idx = order[start:start + batch_size]
            batch_txt = [texts[i] for i in batch_idx]
            enc = tok(batch_txt, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            emb = mod(**enc).last_hidden_state[:, 0]
            emb = torch.nn.functional.normalize(emb, p=2, dim=-1).cpu().to(torch.float32).numpy()
            for bi, orig_idx in enumerate(batch_idx):
                out_arr[orig_idx] = emb[bi]
            if (start // batch_size) % 50 == 0 and start > 0:
                if device == "mps":
                    torch.mps.synchronize()
                elif device == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.time() - t0
                print(f"    embedded {start}/{n} ({start/elapsed:.1f} texts/s)")
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
    elapsed = time.time() - t0
    print(f"  -> Embedded {n} texts in {elapsed:.2f}s ({n/max(elapsed,1e-3):.1f} texts/s)")
    return out_arr


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.time()
    opener = gzip.open if CORPUS_PATH.endswith(".gz") else open
    with opener(CORPUS_PATH, "rt", encoding="utf-8") as f:
        corpus = json.load(f)
    print(f"[1/5] Loaded {CORPUS_PATH}: {len(corpus)} documents")

    # 1. Build Folder hierarchy: ROOT -> CATEGORY -> PUBLISHER
    folders = []
    folder_index_by_key = {}

    def add_folder(key, name, path, kind, depth, domain_cat, parent_idx):
        idx = len(folders)
        folders.append({
            "idx": idx,
            "folder_key": key,
            "name": name,
            "folder_path": path,
            "kind": kind,
            "depth": depth,
            "domain_category": domain_cat,
            "summary": "",
            "doc_count": 0,
            "chunk_count": 0,
            "dominant_entities": "",
            "parent_idx": parent_idx,
            "peer_folder_indices": []
        })
        folder_index_by_key[key] = idx
        return idx

    root_idx = add_folder("root", "Knowledge Base Root", "/kb", "ROOT", 0, "all", None)

    categories = sorted({(d.get("category") or "general").strip().lower() for d in corpus})
    for cat in categories:
        add_folder(f"cat:{cat}", cat.title(), f"/kb/{slugify(cat)}", "CATEGORY", 1, cat, root_idx)

    # Create Publisher folders under Categories
    pub_keys = sorted({
        ((d.get("category") or "general").strip().lower(), (d.get("source") or "Unknown").strip())
        for d in corpus
    })
    for cat, src in pub_keys:
        cat_idx = folder_index_by_key[f"cat:{cat}"]
        fkey = f"pub:{cat}:{slugify(src)}"
        if fkey not in folder_index_by_key:
            add_folder(fkey, src, f"/kb/{slugify(cat)}/{slugify(src)}", "PUBLISHER", 2, cat, cat_idx)

    print(f"[2/5] Built Folder hierarchy: {len(folders)} folders (1 root, {len(categories)} categories, {len(folders)-1-len(categories)} publisher folders)")

    # 2. Build Documents & Chunks
    documents = []
    chunks = []
    folder_entities = collections.defaultdict(collections.Counter)
    folder_titles = collections.defaultdict(list)
    doc_entity_sets = []
    entity_doc_freq = collections.Counter()

    for doc_idx, raw in enumerate(corpus):
        title = (raw.get("title") or f"Untitled {doc_idx}").strip()
        body = raw.get("body") or ""
        cat = (raw.get("category") or "general").strip().lower()
        src = (raw.get("source") or "Unknown").strip()
        author = (raw.get("author") or "").strip() or None
        pub_at = (raw.get("published_at") or "").strip() or None
        pub_epoch = parse_epoch(pub_at)
        url = (raw.get("url") or "").strip() or None

        f_idx = folder_index_by_key[f"pub:{cat}:{slugify(src)}"]
        cat_idx = folder_index_by_key[f"cat:{cat}"]

        ents_with_cnt = extract_entities(title + "\n" + body, max_entities=16)
        top_ents = [e for e, _ in ents_with_cnt]
        ent_set = set(top_ents)
        doc_entity_sets.append(ent_set)
        for e in ent_set:
            entity_doc_freq[e] += 1
            folder_entities[f_idx][e] += 1
            folder_entities[cat_idx][e] += 1
            folder_entities[root_idx][e] += 1

        date_prefix = pub_at[:10] if pub_at and len(pub_at) >= 10 else "undated"
        file_path = f"{folders[f_idx]['folder_path']}/{date_prefix}-{slugify(title, 56)}.md"
        summary = build_extractive_summary(title, src, cat, author, pub_at, body, top_ents)

        c_ranges = chunk_document_body(body)
        doc_key = f"doc:{doc_idx:04d}"
        folder_titles[f_idx].append(title)
        folder_titles[cat_idx].append(title)

        first_chunk_idx = len(chunks)
        total_c = len(c_ranges)
        for ci, (sc, ec) in enumerate(c_ranges):
            content = body[sc:ec]
            assert body[sc:ec] == content and len(content) > 0, f"Invalid chunk range on doc {doc_idx}"
            start_line = 1 + body[:sc].count("\n")
            end_line = 1 + body[:ec].count("\n")
            c_ents = [e for e, _ in extract_entities(content, max_entities=8)]
            # Include brief lead sentence from previous chunk for pronoun/coreference continuity in embed_text
            prev_hint = ""
            if ci > 0:
                psc, pec = c_ranges[ci - 1]
                prev_tail = body[max(psc, pec - 180):pec].replace("\n", " ").strip()
                prev_hint = f"[Prev context: ...{prev_tail}] "
            pub_short = pub_at[:10] if pub_at else "unknown"
            embed_text = (
                f"Title: {title} | Source: {src} | Category: {cat} | Published: {pub_short} | "
                f"Entities: {', '.join(top_ents[:8])}\n{prev_hint}{content}"
            )
            global_ci = len(chunks)
            chunks.append({
                "idx": global_ci,
                "chunk_key": f"{doc_key}#{ci:02d}",
                "content": content,
                "embed_text": embed_text,
                "chunk_index": ci,
                "total_chunks": total_c,
                "start_char": sc,
                "end_char": ec,
                "start_line": start_line,
                "end_line": end_line,
                "token_count": len(content.split()),
                "section_path": f"{cat} > {src} > {title} [{ci+1}/{total_c}]",
                "entity_mentions": ", ".join(c_ents if c_ents else top_ents[:5]),
                "source_name": src,
                "category": cat,
                "published_epoch": pub_epoch,
                "doc_idx": doc_idx,
                "folder_idx": f_idx,
                "prev_chunk_idx": (global_ci - 1) if ci > 0 else None,
                "next_chunk_idx": (global_ci + 1) if ci + 1 < total_c else None
            })

        documents.append({
            "idx": doc_idx,
            "doc_key": doc_key,
            "title": title,
            "file_path": file_path,
            "summary": summary,
            "category": cat,
            "source_name": src,
            "author": author,
            "published_at": pub_at,
            "published_epoch": pub_epoch,
            "url": url,
            "entity_tags": ", ".join(top_ents[:12]),
            "char_length": len(body),
            "chunk_count": total_c,
            "folder_idx": f_idx,
            "related_doc_indices": [],
            "first_chunk_idx": first_chunk_idx
        })

        for anc in (f_idx, cat_idx, root_idx):
            folders[anc]["doc_count"] += 1
            folders[anc]["chunk_count"] += total_c

    # Populate Folder summaries & dominant entities
    for f in folders:
        f_idx = f["idx"]
        dom = [e for e, _ in folder_entities[f_idx].most_common(12)]
        f["dominant_entities"] = ", ".join(dom)
        sample_titles = "; ".join(folder_titles[f_idx][:6])
        if f["kind"] == "ROOT":
            f["summary"] = (
                f"MultiHop-RAG Root Knowledge Base ({f['doc_count']} documents, {f['chunk_count']} chunks) "
                f"covering {', '.join(categories)}. Key entities: {f['dominant_entities']}."
            )
        elif f["kind"] == "CATEGORY":
            f["summary"] = (
                f"Category Folder {f['name']} ({f['folder_path']}) containing {f['doc_count']} articles "
                f"and {f['chunk_count']} chunks. Key entities: {f['dominant_entities']}. "
                f"Representative coverage: {sample_titles}"
            )
        else:
            f["summary"] = (
                f"Publisher Folder {f['name']} in {f['domain_category']} ({f['folder_path']}), "
                f"{f['doc_count']} articles ({f['chunk_count']} chunks). "
                f"Key entities: {f['dominant_entities']}. Articles include: {sample_titles}"
            )

    print(f"[3/5] Extracted {len(documents)} documents and {len(chunks)} sentence-aligned chunks (avg {len(chunks)/len(documents):.1f} chunks/doc)")

    # 3. Compute Neural Embeddings across CUDA / MPS / CPU
    device = select_torch_device()
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    print(f"[4/5] Computing {EMBED_MODEL} embeddings on {device} ({dtype})...")
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL, local_files_only=HF_LOCAL_ONLY)
    mod = AutoModel.from_pretrained(EMBED_MODEL, torch_dtype=dtype, local_files_only=HF_LOCAL_ONLY).to(device).eval()

    folder_vecs = embed_texts_mps([f["summary"] for f in folders], tok, mod, batch_size=16, max_length=256, device=device)
    doc_vecs = embed_texts_mps([d["summary"] for d in documents], tok, mod, batch_size=16, max_length=320, device=device)
    chunk_vecs_ontorag = embed_texts_mps([c["embed_text"] for c in chunks], tok, mod, batch_size=16, max_length=384, device=device)
    chunk_vecs_flat = embed_texts_mps([c["content"] for c in chunks], tok, mod, batch_size=16, max_length=320, device=device)

    del mod, tok
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()

    # 4. Construct Corpus-Derived Lateral Edges: DocumentLink & non-child FolderLink
    print("[5/5] Constructing lateral DocumentLink and non-child FolderLink graphs...")
    n_docs = len(documents)
    sim_matrix = doc_vecs @ doc_vecs.T  # cosine similarity since L2-normalized

    # IDF weights for entities
    ent_idf = {
        e: math.log((n_docs + 1.0) / (df + 0.5))
        for e, df in entity_doc_freq.items()
        if 2 <= df <= 90
    }

    doc_links = []
    folder_pair_bridges = collections.defaultdict(lambda: {"weight_sum": 0.0, "count": 0, "topics": collections.Counter()})

    for i in range(n_docs):
        di = documents[i]
        ei = doc_entity_sets[i]
        scored_peers = []
        for j in range(n_docs):
            if i == j:
                continue
            dj = documents[j]
            shared = [e for e in (ei & doc_entity_sets[j]) if e in ent_idf]
            idf_sum = sum(ent_idf[e] for e in shared)
            sem_sim = float(sim_matrix[i, j])
            if sem_sim < 0.52 and idf_sum < 3.5:
                continue
            entity_score = min(1.0, idf_sum / 10.0)
            cross_src_bonus = 0.08 if (di["source_name"] != dj["source_name"] and ( shared or sem_sim >= 0.68 )) else 0.0
            weight = 0.58 * sem_sim + 0.34 * entity_score + cross_src_bonus
            if weight < 0.46:
                continue

            gap_days = abs(di["published_epoch"] - dj["published_epoch"]) // 86400 if (di["published_epoch"] and dj["published_epoch"]) else 0
            if di["source_name"] != dj["source_name"] and len(shared) >= 2:
                kind = "SAME_STORY_CROSS_SOURCE"
            elif di["author"] and di["author"] == dj["author"]:
                kind = "SAME_AUTHOR_TOPIC"
            elif len(shared) >= 2 and gap_days >= 2:
                kind = "TEMPORAL_SEQUENCE"
            elif len(shared) >= 1:
                kind = "SHARED_ENTITY"
            else:
                kind = "SEMANTIC_COMPANION"

            shared_sorted = sorted(shared, key=lambda x: -ent_idf[x])[:6]
            scored_peers.append((weight, j, kind, ", ".join(shared_sorted) if shared_sorted else di["category"], int(gap_days)))

        scored_peers.sort(key=lambda x: -x[0])
        top_peers = scored_peers[:8]
        di["related_doc_indices"] = [p[1] for p in top_peers]
        for weight, j, kind, shared_str, gap_days in top_peers:
            doc_links.append({
                "source_doc_idx": i,
                "target_doc_idx": j,
                "link_kind": kind,
                "weight": round(weight, 4),
                "shared_entities": shared_str,
                "temporal_gap_days": gap_days
            })
            fi = di["folder_idx"]
            fj = documents[j]["folder_idx"]
            if fi != fj and folders[fi]["parent_idx"] != fj and folders[fj]["parent_idx"] != fi:
                rec = folder_pair_bridges[(fi, fj)]
                rec["weight_sum"] += weight
                rec["count"] += 1
                for tok_e in shared_str.split(", "):
                    if tok_e:
                        rec["topics"][tok_e] += 1

    # Build non-child FolderLinks (publisher <-> publisher & category <-> category)
    folder_sim = folder_vecs @ folder_vecs.T
    folder_links = []
    by_src_folder = collections.defaultdict(list)
    for (fi, fj), rec in folder_pair_bridges.items():
        if rec["count"] < 1:
            continue
        f_src, f_tgt = folders[fi], folders[fj]
        assert f_src["parent_idx"] != fj and f_tgt["parent_idx"] != fi
        bridge_strength = min(1.0, rec["weight_sum"] / 4.5)
        f_cos = float(folder_sim[fi, fj])
        w = round(0.60 * bridge_strength + 0.40 * max(0.0, f_cos), 4)
        if w < 0.35:
            continue
        kind = "CROSS_DOMAIN_TOPIC" if f_src["domain_category"] != f_tgt["domain_category"] else "SHARED_ENTITY_HUB"
        topics = ", ".join(t for t, _ in rec["topics"].most_common(6)) or f_src["domain_category"]
        by_src_folder[fi].append((w, fj, kind, topics, rec["count"]))

    for fi, candidates in by_src_folder.items():
        candidates.sort(key=lambda x: -x[0])
        chosen = candidates[:6]
        folders[fi]["peer_folder_indices"] = [c[1] for c in chosen]
        for w, fj, kind, topics, cnt in chosen:
            folder_links.append({
                "source_folder_idx": fi,
                "target_folder_idx": fj,
                "link_kind": kind,
                "weight": w,
                "shared_topics": topics,
                "bridge_doc_count": cnt
            })

    # Save artifacts
    with open(os.path.join(OUT_DIR, "folders.json"), "w") as f:
        json.dump(folders, f)
    with open(os.path.join(OUT_DIR, "folder_links.json"), "w") as f:
        json.dump(folder_links, f)
    with open(os.path.join(OUT_DIR, "documents.json"), "w") as f:
        json.dump(documents, f)
    with open(os.path.join(OUT_DIR, "document_links.json"), "w") as f:
        json.dump(doc_links, f)
    with open(os.path.join(OUT_DIR, "chunks.json"), "w") as f:
        json.dump(chunks, f)

    np.save(os.path.join(OUT_DIR, "folder_vecs.npy"), folder_vecs)
    np.save(os.path.join(OUT_DIR, "doc_vecs.npy"), doc_vecs)
    np.save(os.path.join(OUT_DIR, "chunk_vecs_ontorag.npy"), chunk_vecs_ontorag)
    np.save(os.path.join(OUT_DIR, "chunk_vecs_flat.npy"), chunk_vecs_flat)

    print(
        f"DONE in {time.time()-t_start:.1f}s! "
        f"Folders={len(folders)}, FolderLinks={len(folder_links)}, "
        f"Docs={len(documents)}, DocLinks={len(doc_links)}, Chunks={len(chunks)}"
    )


if __name__ == "__main__":
    main()
