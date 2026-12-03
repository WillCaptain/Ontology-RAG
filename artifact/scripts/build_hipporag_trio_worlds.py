#!/usr/bin/env python3
"""
Builds 12-definition `Subject + SubjectMention` Ontology-RAG worlds directly from Wikipedia
multi-hop corpora (`2wikimultihopqa_corpus.json.gz`, `hotpotqa_corpus.json.gz`) and precomputed
768d `BAAI/bge-base-en-v1.5` vectors (`cvecs.npy`).

100% Corpus-Intrinsic & Zero-LLM Construction:
  - Populates `Folder`, `Document`, `Chunk`, `Subject`, `SubjectMention`, and `DocumentLink`
    using the exact 12-class Spine (`spine_v3_subject_definitions.json`).
  - Zero server secrets or hardcoded paths (uses `ENTITIR_APP_URL` and `ENTITIR_WORLDS_DIR`).
"""
import argparse
import collections
import gzip
import json
import math
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_subject_worlds import (
    ACRONYM_RE, AKA_RE, ANAPHORA_RE, DEMONYMS, DISAMBIG_RE, SENT_RE, STOP_SUBJECTS,
    call_tool, clean_surface, extract_spans, infer_kind, norm_key, spine_definitions,
)

DATA_ROOT = os.environ.get("ENTITIR_WORLDS_DIR", "./data/worlds")

NEW_WORLDS = {
    "2wikimultihopqa": {
        "world_id": "2wikimultihopqa-subject-v4",
        "name": "Ontology-RAG 2WikiMultiHopQA Subject Spine v4",
        "corpus": "artifact/benchmarks/2wikimultihopqa_corpus.json.gz",
        "cvecs": "artifact/.cache/2wikimultihopqa_bge_base_cvecs.npy",
        "probe_q": "Lothair II Ermengarde of Tours",
    },
    "hotpotqa": {
        "world_id": "hotpotqa-subject-v4",
        "name": "Ontology-RAG HotpotQA Subject Spine v4",
        "corpus": "artifact/benchmarks/hotpotqa_corpus.json.gz",
        "cvecs": "artifact/.cache/hotpotqa_bge_base_cvecs.npy",
        "probe_q": "The Newcomers Chris Evans",
    },
    "musique": {
        "world_id": "musique-subject-v5",
        "name": "Ontology-RAG MuSiQue Subject Spine v5",
        "corpus": "artifact/benchmarks/musique_corpus_11656.json.gz",
        "cvecs": "artifact/.cache/musique_bge_base_cvecs.npy",
        "probe_q": "Diego Maradona Barcelona",
        "embed_as_title_passage": True,
    },
}


def fmt_vec(row: np.ndarray) -> str:
    return "vec:[" + ",".join(f"{float(x):.5f}" for x in row) + "]"


def build_wiki_subject_world(dataset: str, corpus_path: str = None, cvecs_path: str = None):
    cfg = NEW_WORLDS[dataset]
    t0 = time.time()
    c_path = corpus_path or cfg["corpus"]
    v_path = cvecs_path or cfg["cvecs"]
    corpus = json.load(gzip.open(c_path, "rt", encoding="utf-8"))
    cvecs = np.load(v_path).astype(np.float32, copy=False)
    assert len(corpus) == cvecs.shape[0], f"Mismatch: {len(corpus)} passages vs {cvecs.shape}"

    print(f"\n=== Building {dataset} 12-Class Subject World ({cfg['world_id']}, {len(corpus)} passages) ===", flush=True)
    res_create = call_tool("entitir_world_create", {
        "world_id": cfg["world_id"],
        "name": cfg["name"],
        "description": f"Zero-LLM 12-definition Subject + SubjectMention world for {dataset}",
    })
    assert res_create.get("ok"), f"world_create failed: {res_create}"

    res_apply = call_tool("entitir_model_apply", {
        "world_id": cfg["world_id"],
        "upsert": spine_definitions(),
        "build": True,
        "confirmed": True,
    })
    assert res_apply.get("ok"), f"model_apply failed: {res_apply}"
    print(f"  [1/5] Created & compiled 12-class schema ({time.time()-t0:.1f}s)", flush=True)

    db_path = f"{DATA_ROOT}/{cfg['world_id']}/data.db"
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")

    for tbl in ("subjectmention", "subject", "documentlink", "chunk", "document", "folderlink", "folder"):
        conn.execute(f"DELETE FROM {tbl}")

    # 1. Root Folder
    root_vec = cvecs.mean(axis=0)
    root_vec /= (np.linalg.norm(root_vec) + 1e-8)
    conn.execute(
        "INSERT INTO folder (id, parent_id, folder_key, name, folder_path, summary, folder_vector, kind, sync_status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (1, None, "root", f"{dataset} Wikipedia Graph", "/wiki", f"Wikipedia corpus for {dataset}", fmt_vec(root_vec), "ROOT", "synced"),
    )

    # 2. Documents & Chunks
    title_to_doc_id = {}
    doc_rows = []
    chunk_rows = []
    doc_chunks_idx = collections.defaultdict(list)
    for ci, item in enumerate(corpus):
        title = (item.get("title") or "").strip()
        text = (item.get("text") or "").strip()
        if title not in title_to_doc_id:
            did = len(doc_rows) + 1
            title_to_doc_id[title] = did
            v_str = fmt_vec(cvecs[ci])
            doc_rows.append((
                did, 1, f"doc:{did-1:05d}", title, f"/wiki/{did-1:05d}",
                f"{title}: {text[:360]}", v_str, "", "", 0, "", "synced",
            ))
        did = title_to_doc_id[title]
        c_idx_in_doc = len(doc_chunks_idx[did])
        prev_cid = doc_chunks_idx[did][-1] if c_idx_in_doc > 0 else None
        cid = ci + 1
        doc_chunks_idx[did].append(cid)
        sec_path = f"{title} [#{c_idx_in_doc + 1}]"
        embed_text = f"{title}\n{text}" if cfg.get("embed_as_title_passage") else f"Title: {title}\nPassage: {text}"
        chunk_rows.append((
            cid, did, prev_cid, f"p:{ci:05d}", text, embed_text,
            fmt_vec(cvecs[ci]), c_idx_in_doc, 0, len(text), sec_path, "synced",
        ))

    conn.executemany(
        "INSERT INTO document (id, folder_id, doc_key, title, file_path, summary, summary_vector, author, updated_date, updated_at, tags, sync_status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        doc_rows,
    )
    conn.executemany(
        "INSERT INTO chunk (id, document_id, prev_chunk_id, chunk_key, content, embed_text, chunk_vector, chunk_index, start_char, end_char, section_path, sync_status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        chunk_rows,
    )
    conn.commit()
    print(f"  [2/5] Populated {len(doc_rows)} Documents & {len(chunk_rows)} Chunks ({time.time()-t0:.1f}s)", flush=True)

    # 3. Extract Canonical Subjects & Sentence-Scoped / COREF SubjectMentions
    subj_meta = {}
    alias_to_skey = {}
    doc_primary_skeys = collections.defaultdict(list)
    doc_titles = {r[0]: r[3] for r in doc_rows}
    chunks_by_doc = collections.defaultdict(list)
    for r in chunk_rows:
        chunks_by_doc[r[1]].append({"id": r[0], "doc_id": r[1], "content": r[4]})

    def register_subject(raw_name: str, is_primary: bool = False, doc_title: str = "") -> str:
        clean = clean_surface(raw_name)
        if len(clean) < 2:
            return ""
        low = clean.lower()
        if low in STOP_SUBJECTS or clean.isdigit():
            return ""
        canonical = DEMONYMS.get(low, clean)
        skey = alias_to_skey.get(low) or norm_key(canonical)
        if not skey or len(skey) < 2 or skey in STOP_SUBJECTS:
            return ""
        entry = subj_meta.get(skey)
        if entry is None:
            entry = {
                "skey": skey,
                "canonical": canonical,
                "aliases": collections.OrderedDict([(canonical, True)]),
                "kind": "LOCATION" if low in DEMONYMS else infer_kind(canonical),
                "is_primary_any": False,
                "sample_title": doc_title,
            }
            subj_meta[skey] = entry
        entry["aliases"][clean] = True
        alias_to_skey[low] = skey
        alias_to_skey[canonical.lower()] = skey
        if is_primary:
            entry["is_primary_any"] = True
        return skey

    for doc_id, raw_title in doc_titles.items():
        title = clean_surface(raw_title)
        d_chunks = chunks_by_doc[doc_id]
        lead_text = d_chunks[0]["content"][:400] if d_chunks else ""
        sk_full = register_subject(title, is_primary=True, doc_title=title)
        if sk_full:
            doc_primary_skeys[doc_id].append(sk_full)
        m_dis = DISAMBIG_RE.match(title)
        if m_dis:
            core_t, qual_t = clean_surface(m_dis.group(1)), clean_surface(m_dis.group(2))
            sk_core = register_subject(core_t, is_primary=True, doc_title=title)
            if sk_core:
                subj_meta[sk_core]["aliases"][title] = True
                if sk_core not in doc_primary_skeys[doc_id]:
                    doc_primary_skeys[doc_id].append(sk_core)
            for sp in extract_spans(qual_t):
                register_subject(sp, is_primary=False, doc_title=title)
        for m_aka in AKA_RE.finditer(lead_text):
            aka = clean_surface(m_aka.group(1))
            if doc_primary_skeys[doc_id] and 2 <= len(aka) <= 48:
                p_sk = doc_primary_skeys[doc_id][0]
                subj_meta[p_sk]["aliases"][aka] = True
                alias_to_skey[aka.lower()] = p_sk
                sk_aka = register_subject(aka, is_primary=True, doc_title=title)
                if sk_aka and sk_aka not in doc_primary_skeys[doc_id]:
                    doc_primary_skeys[doc_id].append(sk_aka)
        full_doc_txt = "\n".join(c["content"] for c in d_chunks)
        for m_acr in ACRONYM_RE.finditer(full_doc_txt):
            full_n, acr = clean_surface(m_acr.group(1)), clean_surface(m_acr.group(2))
            sk = register_subject(full_n, is_primary=False, doc_title=title)
            if sk and 2 <= len(acr) <= 7:
                subj_meta[sk]["aliases"][acr] = True
                alias_to_skey[acr.lower()] = sk

    raw_chunk_mentions = []
    doc_freq = collections.Counter()
    chunk_c_maps = {}
    for doc_id, d_chunks in chunks_by_doc.items():
        d_title = doc_titles[doc_id]
        prim_keys = doc_primary_skeys[doc_id]
        prev_explicit = []
        surname_map = {}
        for sk in prim_keys:
            parts = subj_meta[sk]["canonical"].split()
            if len(parts) == 2 and len(parts[1]) >= 5 and parts[1][0].isupper():
                surname_map[parts[1].lower()] = sk

        m_dis_doc = DISAMBIG_RE.match(clean_surface(d_title))
        qual_skeys = []
        if m_dis_doc:
            for sp in extract_spans(clean_surface(m_dis_doc.group(2))):
                sk_q = register_subject(sp, is_primary=False, doc_title=d_title)
                if sk_q and sk_q not in prim_keys:
                    qual_skeys.append(sk_q)

        for ci_in_doc, ch in enumerate(d_chunks):
            cid = ch["id"]
            txt = ch["content"]
            sents = [m.group(0).strip() for m in SENT_RE.finditer(txt) if m.group(0).strip()] or ([txt] if txt else [])
            c_map = {pk: ("PRIMARY", 0, 2.0) for pk in prim_keys}
            for sk_q in qual_skeys:
                c_map.setdefault(sk_q, ("EXPLICIT", 0, 1.85))
            cur_explicit = []
            for si, s_txt in enumerate(sents):
                for sp in extract_spans(s_txt):
                    low = sp.lower()
                    sk = surname_map.get(low) or register_subject(sp, is_primary=False, doc_title=d_title)
                    if not sk:
                        continue
                    if len(sp.split()) == 2 and len(sp.split()[1]) >= 5:
                        surname_map.setdefault(sp.split()[1].lower(), sk)
                    is_prim = sk in prim_keys
                    role = "PRIMARY" if is_prim else "EXPLICIT"
                    sal = 2.0 if is_prim else (1.65 if si == 0 else 1.15)
                    prev_m = c_map.get(sk)
                    if prev_m is None or (role == "PRIMARY" and prev_m[0] != "PRIMARY") or (role == prev_m[0] and sal > prev_m[2]):
                        c_map[sk] = (role, si, sal)
                    if sk not in cur_explicit:
                        cur_explicit.append(sk)

            if ci_in_doc > 0 and ANAPHORA_RE.search(txt):
                for pk in prim_keys[:3]:
                    c_map.setdefault(pk, ("COREF", -1, 0.85))
                for prev_sk in prev_explicit[:2]:
                    c_map.setdefault(prev_sk, ("COREF", -1, 0.70))

            chunk_c_maps[cid] = (doc_id, txt, c_map)
            if cur_explicit:
                prev_explicit = cur_explicit

    # Second-pass dictionary scan for uncapitalized / surface mentions of known subjects & demonyms
    first_tok_dict = collections.defaultdict(list)
    for sk, meta in subj_meta.items():
        for surf in list(meta["aliases"].keys()):
            s_low = surf.lower().strip()
            if meta["is_primary_any"] or (" " in s_low and len(s_low) >= 5):
                ft = re.split(r"[^a-z0-9]+", s_low)[0]
                if len(ft) >= 3 and ft not in STOP_SUBJECTS:
                    first_tok_dict[ft].append((s_low, sk, meta["is_primary_any"]))
    for ft in first_tok_dict:
        first_tok_dict[ft].sort(key=lambda x: -len(x[0]))

    word_re = re.compile(r"\b[a-z0-9]{3,}")
    doc_seen = collections.defaultdict(set)
    for cid, (doc_id, txt, c_map) in chunk_c_maps.items():
        low_txt = txt.lower()
        for m in word_re.finditer(low_txt):
            w = m.group(0)
            if w in DEMONYMS:
                sk_d = register_subject(DEMONYMS[w], is_primary=False, doc_title=doc_titles[doc_id])
                if sk_d and sk_d not in c_map:
                    c_map[sk_d] = ("EXPLICIT", 0, 1.25)
            cands = first_tok_dict.get(w)
            if not cands:
                continue
            pos = m.start()
            for s_low, sk_c, is_p_any in cands:
                end = pos + len(s_low)
                if end <= len(low_txt) and low_txt[pos:end] == s_low:
                    if end == len(low_txt) or not low_txt[end].isalnum():
                        if " " not in s_low and not txt[pos].isupper() and len(s_low) < 5:
                            continue
                        sal_c = 1.75 if is_p_any else 1.25
                        prev_m = c_map.get(sk_c)
                        if prev_m is None:
                            c_map[sk_c] = ("EXPLICIT", 0, sal_c)
                        elif prev_m[0] == "EXPLICIT" and sal_c > prev_m[2]:
                            c_map[sk_c] = ("EXPLICIT", prev_m[1], sal_c)
                        break
        for sk, (role, s_idx, sal) in c_map.items():
            raw_chunk_mentions.append((sk, cid, doc_id, role, s_idx, sal))
            doc_seen[doc_id].add(sk)

    for _doc_id, sset in doc_seen.items():
        for sk in sset:
            doc_freq[sk] += 1

    max_hub_df = max(180, int(0.04 * len(doc_rows)))
    kept_skeys = set()
    for sk, meta in subj_meta.items():
        df = doc_freq[sk]
        if df == 0:
            continue
        if meta["is_primary_any"] or (2 <= df <= max_hub_df):
            kept_skeys.add(sk)

    ordered_skeys = sorted(kept_skeys)
    skey_to_id = {sk: idx + 1 for idx, sk in enumerate(ordered_skeys)}

    acc = np.zeros((len(ordered_skeys), 768), dtype=np.float32)
    for sk, cid, _doc_id, role, _s_idx, sal in raw_chunk_mentions:
        sid = skey_to_id.get(sk)
        if sid is None:
            continue
        w = 2.5 if role == "PRIMARY" else (1.0 if role == "EXPLICIT" else 0.4)
        acc[sid - 1] += w * cvecs[cid - 1]
    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    acc /= norms

    subject_rows = []
    for i, sk in enumerate(ordered_skeys):
        meta = subj_meta[sk]
        aliases_list = list(meta["aliases"].keys())[:10]
        summary = f"{meta['canonical']} ({meta['kind']}; aliases: {', '.join(aliases_list[:8])}) — {meta['sample_title']}"
        subject_rows.append((
            i + 1, f"subj:{sk}", meta["canonical"], " | ".join(aliases_list),
            summary, fmt_vec(acc[i]), meta["kind"], "synced",
        ))
    conn.executemany(
        "INSERT INTO subject (id, subject_key, canonical_name, aliases, summary, subject_vector, kind, sync_status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        subject_rows,
    )

    mention_rows = []
    mid = 0
    doc_explicit_skeys = collections.defaultdict(set)
    skey_primary_docs = collections.defaultdict(set)
    skey_all_docs = collections.defaultdict(set)
    for sk, cid, doc_id, role, s_idx, sal in raw_chunk_mentions:
        sid = skey_to_id.get(sk)
        if sid is None:
            continue
        if role != "PRIMARY" and doc_freq[sk] > max_hub_df:
            continue
        mid += 1
        mention_rows.append((mid, sid, cid, int(s_idx), float(sal), role, "synced"))
        skey_all_docs[sk].add(doc_id)
        if role == "PRIMARY":
            skey_primary_docs[sk].add(doc_id)
        else:
            doc_explicit_skeys[doc_id].add(sk)
    conn.executemany(
        "INSERT INTO subjectmention (id, subject_id, chunk_id, sentence_idx, salience, role, sync_status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        mention_rows,
    )

    edge_map = {}
    for src_doc, exp_skeys in doc_explicit_skeys.items():
        for sk in exp_skeys:
            df = doc_freq[sk]
            w = round(min(0.98, 1.0 / math.log2(df + 2.0)), 4)
            cname = subj_meta[sk]["canonical"]
            for dst_doc in skey_primary_docs.get(sk, ()):
                if dst_doc == src_doc:
                    continue
                cur = edge_map.get((src_doc, dst_doc))
                if cur is None:
                    edge_map[(src_doc, dst_doc)] = ["EXPLICIT_REFERENCE", w, [cname], 0]
                else:
                    cur[1] = round(min(0.99, max(cur[1], w) + 0.05), 4)
                    if cname not in cur[2] and len(cur[2]) < 5:
                        cur[2].append(cname)
    for sk, dset in skey_all_docs.items():
        if 2 <= len(dset) <= 10:
            cname = subj_meta[sk]["canonical"]
            w = round(min(0.88, 0.85 / math.log2(len(dset) + 1.5)), 4)
            dlist = sorted(dset)
            for a in dlist:
                for b in dlist:
                    if a != b and (a, b) not in edge_map:
                        edge_map[(a, b)] = ["SHARED_ENTITY", w, [cname], 0]

    by_src = collections.defaultdict(list)
    for (s_doc, t_doc), (kind, w, names, gap) in edge_map.items():
        by_src[s_doc].append((s_doc, t_doc, kind, w, ", ".join(names), int(gap)))
    doclink_rows = []
    lid = 0
    for s_doc, elist in by_src.items():
        elist.sort(key=lambda x: -x[3])
        for s_d, t_d, kind, w, tags_str, gap in elist[:25]:
            lid += 1
            doclink_rows.append((lid, s_d, t_d, float(w), tags_str, gap, kind, "synced"))
    conn.executemany(
        "INSERT INTO documentlink (id, source_doc_id, target_doc_id, weight, shared_tags, temporal_gap_days, link_kind, sync_status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        doclink_rows,
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunk_chunk_key ON chunk(chunk_key)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_subject_subject_key ON subject(subject_key)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_subjectmention_salience ON subjectmention(subject_id, salience)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_subjectmention_chunk ON subjectmention(chunk_id, salience)")
    conn.commit()
    conn.close()
    print(f"  [3-4/5] Inserted {len(subject_rows)} Subjects, {len(mention_rows)} Mentions, {len(doclink_rows)} DocLinks ({time.time()-t0:.1f}s)", flush=True)

    rel = call_tool("entitir_world_release", {"world_id": cfg["world_id"], "confirmed": True})
    assert rel.get("ok"), f"world_release failed: {rel}"

    counts = call_tool("entitir_data_eval", {
        "world_id": cfg["world_id"],
        "env": "production",
        "expression": "[folders.count(), documents.count(), chunks.count(), subjects.count(), subjectMentions.count(), documentLinks.count()]",
    })
    probe = call_tool("entitir_data_eval", {
        "world_id": cfg["world_id"],
        "env": "production",
        "expression": (
            f'chunks.fts(c -> [c.section_path, c.content])("{cfg["probe_q"]}")'
            f'.nearest(c -> c.chunk_vector)("{cfg["probe_q"]}").take(3)'
            '.map(c -> [c.chunk_key, c.document().title]).to_list()'
        ),
    })
    print(f"  [5/5] Released & verified in {time.time()-t0:.1f}s!", flush=True)
    print("        Counts [F, D, C, S, SM, DL]:", counts.get("display") or counts.get("result"), flush=True)
    print("        Live RRF probe:", (probe.get("display") or probe.get("result") or "")[:300], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["2wikimultihopqa", "hotpotqa", "musique", "both"], default="both")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--cvecs", default=None)
    args = ap.parse_args()
    targets = ["2wikimultihopqa", "hotpotqa"] if args.dataset == "both" else [args.dataset]
    for ds in targets:
        build_wiki_subject_world(ds, args.corpus, args.cvecs)


if __name__ == "__main__":
    main()
