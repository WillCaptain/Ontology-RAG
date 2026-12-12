#!/usr/bin/env python3
"""
Standalone Open-Weights Reference Runner for Ontology-RAG Light Mode
====================================================================
Self-contained Python + SQLite FTS5 + HuggingFace (`BAAI/bge-base-en-v1.5` &
`BAAI/bge-reranker-v2-m3`) reference executor for researchers who want to run
Ontology-RAG's Zero-LLM 12-Definition `Subject` + `SubjectMention` compilation
and Listing 1 `VirtualSet` Light Mode algebra end-to-end on a fresh machine
(CPU, Apple MPS, or CUDA GPU) — either on the bundled benchmark corpora or on
their own custom JSON document collection!

Install optional neural dependencies:
    pip install -r requirements.txt

Quickstart (evaluates MuSiQue queries end-to-end with 0 LLM calls):
    python3 artifact/scripts/run_standalone_light_demo.py --dataset musique --limit 10

Custom query over a benchmark or custom corpus (`[{"title": "...", "text": "..."}]`):
    python3 artifact/scripts/run_standalone_light_demo.py --corpus my_docs.json --query "Your multi-hop question?"
"""
from __future__ import annotations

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

SCRIPT_DIR = Path(__file__).resolve().parent
ART_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from build_subject_worlds import (
    ANAPHORA_RE,
    DISAMBIG_RE,
    SENT_RE,
    STOP_SUBJECTS,
    clean_surface,
    extract_spans,
    infer_kind,
    norm_key,
)


def select_device(np_mod, torch_mod) -> str:
    if torch_mod.cuda.is_available():
        return "cuda"
    if getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_zero_llm_subject_index(passages: list[dict]) -> dict:
    """Compiles raw `{title, text}` passages into Document, Chunk, Subject, SubjectMention, and DocumentLink tables (0 LLM calls)."""
    docs, chunks = [], []
    title_to_doc: dict[str, int] = {}
    subjects: dict[str, dict] = {}
    mentions_by_chunk: dict[int, list[tuple[str, float, str]]] = collections.defaultdict(list)
    mentions_by_subj: dict[str, list[tuple[int, float, str]]] = collections.defaultdict(list)

    for ci, item in enumerate(passages):
        title = (item.get("title") or f"Doc {ci}").strip()
        text = (item.get("text") or item.get("body") or "").strip()
        if title not in title_to_doc:
            did = len(docs)
            title_to_doc[title] = did
            docs.append({"id": did, "title": title, "chunk_ids": []})
        did = title_to_doc[title]
        docs[did]["chunk_ids"].append(ci)
        chunks.append({
            "id": ci,
            "doc_id": did,
            "title": title,
            "content": text,
            "section_path": item.get("section_path") or title,
            "chunk_key": item.get("chunk_key") or f"chunk:{ci}",
            "meta": item.get("meta") or "",
        })

        # PRIMARY title subject
        m_dis = DISAMBIG_RE.match(title)
        canon_title = clean_surface(m_dis.group(1)) if m_dis else clean_surface(title)
        pk = norm_key(canon_title)
        lead_sent = text.split(". ")[0][:240] if text else title
        if pk and canon_title.lower() not in STOP_SUBJECTS:
            subjects.setdefault(
                pk,
                {"key": pk, "canonical_name": canon_title, "aliases": title, "kind": infer_kind(canon_title)},
            )
            mentions_by_chunk[ci].append((pk, 2.0, f"{title}: {lead_sent}"))
            mentions_by_subj[pk].append((ci, 2.0, f"{title}: {lead_sent}"))

        # Sentence-scoped EXPLICIT + COREF subject mentions
        seen_in_chunk: set[str] = {pk} if pk else set()
        for sm in SENT_RE.finditer(text):
            sent = sm.group(0).strip()
            if not sent:
                continue
            sent_spans = extract_spans(sent)
            for surf in sent_spans:
                sk = norm_key(surf)
                if not sk or sk in seen_in_chunk:
                    continue
                seen_in_chunk.add(sk)
                subjects.setdefault(
                    sk,
                    {"key": sk, "canonical_name": surf, "aliases": surf, "kind": infer_kind(surf)},
                )
                mentions_by_chunk[ci].append((sk, 1.0, sent[:240]))
                mentions_by_subj[sk].append((ci, 1.0, sent[:240]))
            if pk and not sent_spans and ANAPHORA_RE.search(sent):
                # COREF link back to document primary subject
                mentions_by_chunk[ci].append((pk, 0.65, sent[:240]))

    # SQLite FTS5 lexical index over chunks and subjects
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE chunk_fts USING fts5(title, content)")
    conn.executemany("INSERT INTO chunk_fts(rowid, title, content) VALUES (?, ?, ?)", [(c["id"] + 1, c["title"], c["content"]) for c in chunks])
    conn.execute("CREATE VIRTUAL TABLE subj_fts USING fts5(sk UNINDEXED, canonical_name, aliases)")
    conn.executemany(
        "INSERT INTO subj_fts(sk, canonical_name, aliases) VALUES (?, ?, ?)",
        [(s["key"], s["canonical_name"], s["aliases"]) for s in subjects.values()],
    )
    return {
        "docs": docs,
        "chunks": chunks,
        "subjects": subjects,
        "mentions_by_chunk": mentions_by_chunk,
        "mentions_by_subj": mentions_by_subj,
        "fts_conn": conn,
    }


def fts_chunks(conn: sqlite3.Connection, query: str, candidate_ids: set[int] | None = None, limit: int = 100) -> dict[int, float]:
    toks = [t for t in re.findall(r"[A-Za-z0-9]{2,}", query) if t.lower() not in {"and", "or", "not", "the", "what", "who", "when", "where", "which"}]
    if not toks:
        return {}
    fts_q = " OR ".join(f'"{t}"' for t in toks[:16])
    rows = conn.execute("SELECT rowid - 1, -bm25(chunk_fts, 1.2, 1.0) FROM chunk_fts WHERE chunk_fts MATCH ? ORDER BY bm25(chunk_fts, 1.2, 1.0) LIMIT ?", (fts_q, limit * 4)).fetchall()
    if candidate_ids is not None:
        rows = [(cid, sc) for cid, sc in rows if cid in candidate_ids]
    if not rows:
        return {}
    mx = max(sc for _, sc in rows) or 1.0
    return {cid: max(0.0, sc / mx) for cid, sc in rows[:limit]}


def subj_spec(deg: int) -> float:
    if deg <= 3:
        return 1.05
    if deg <= 10:
        return 0.88
    if deg <= 35:
        return 0.72
    return 0.52


def execute_light_virtualset(
    query: str,
    world: dict,
    cvecs,
    encode_fn,
    rerank_fn,
    top_k: int = 5,
    use_rerank: bool = True,
) -> list[tuple[int, float]]:
    """Reference execution of Listing 1 (`Ontology-RAG Light Mode` VirtualSet algebra)."""
    import numpy as np

    ql = query.lower()
    chunks = world["chunks"]
    subjects = world["subjects"]
    m_by_c = world["mentions_by_chunk"]
    m_by_s = world["mentions_by_subj"]
    conn = world["fts_conn"]

    qvec = encode_fn([f"Represent this sentence for searching relevant passages: {query}"])[0]
    sims = cvecs @ qvec
    top_vec_idx = np.argsort(-sims)[:64]
    mx_v = float(sims[top_vec_idx[0]]) if len(top_vec_idx) else 1.0
    s_vec = {int(i): max(0.0, float(sims[i]) / max(mx_v, 1e-6)) for i in top_vec_idx}
    s_lex = fts_chunks(conn, query, limit=64)

    # Hop-1 query-named subject seed boost (`q_chunk`)
    toks = [t for t in re.findall(r"[A-Za-z0-9]{2,}", query) if t.lower() not in {"and", "or", "not", "the"}]
    q_chunk: dict[int, float] = collections.defaultdict(float)
    if toks:
        fts_q = " OR ".join(f'"{t}"' for t in toks[:16])
        s_rows = conn.execute("SELECT sk FROM subj_fts WHERE subj_fts MATCH ? LIMIT 150", (fts_q,)).fetchall()
        matched_sks = []
        for (sk,) in s_rows:
            deg = len(m_by_s[sk])
            if deg <= 160 and subjects[sk]["canonical_name"].lower() in ql:
                matched_sks.append(sk)
                if len(matched_sks) >= 12:
                    break
        for sk in matched_sks:
            deg = len(m_by_s[sk])
            sp = subj_spec(deg)
            for cid, sal, _ in m_by_s[sk]:
                w = (0.90 * sp) if sal >= 1.9 else ((0.18 * sal * sp) if deg <= 28 else 0.0)
                if w > q_chunk[cid]:
                    q_chunk[cid] = w

    hop1_raw: dict[int, float] = collections.defaultdict(float)
    for cid, sc in s_vec.items():
        hop1_raw[cid] += 0.75 * sc
    for cid, sc in s_lex.items():
        hop1_raw[cid] += 0.25 * sc
    for cid, sc in q_chunk.items():
        hop1_raw[cid] += 0.32 * sc

    def fmt_chunk(c: int) -> str:
        ch = chunks[c]
        hdr = f"{ch['meta']} | {ch['title']}" if ch.get("meta") else ch["title"]
        return f"{hdr}: {ch['content']}"

    hop1_top = sorted(hop1_raw.items(), key=lambda x: -x[1])
    if use_rerank and rerank_fn is not None:
        u14_ids = list(dict.fromkeys([c for c, _ in hop1_top[:10]] + [int(i) for i in top_vec_idx[:8]]))[:14]
        ce1 = rerank_fn(query, [fmt_chunk(c) for c in u14_ids])
        hop1_ce = {cid: 0.35 * hop1_raw.get(cid, 0.0) + 0.65 * float(ce_sc) for cid, ce_sc in zip(u14_ids, ce1)}
        seeds4 = [c for c, _ in sorted(hop1_ce.items(), key=lambda x: -x[1])[:4]]
        hop1 = dict(hop1_top[:24])
        for cid, sc in hop1_ce.items():
            hop1[cid] = max(hop1.get(cid, 0.0), sc)
    else:
        seeds4 = [c for c, _ in hop1_top[:4]]
        hop1 = dict(hop1_top[:24])

    # Hop-2 bipartite SubjectMention gather -> reweight -> scatter + residual gating + provenance tracking
    prov_by_chunk: dict[int, str] = {}
    subj1_scores: dict[str, float] = {}
    for rank_i, scid in enumerate(seeds4):
        seed_s = hop1.get(scid, 1.0)
        for sk, sal, sent in m_by_c[scid]:
            deg = len(m_by_s[sk])
            if 2 <= deg <= 160:
                sp = subj_spec(deg)
                in_q = subjects[sk]["canonical_name"].lower() in ql
                base = (1.15 if sal >= 1.9 else sal) * sp * (0.15 if in_q else 1.0)
                val = seed_s * base
                if val > subj1_scores.get(sk, 0.0):
                    subj1_scores[sk] = val

    subjs1 = [sk for sk, _ in sorted(subj1_scores.items(), key=lambda x: -x[1])[:48]]
    hop2_sat: dict[int, float] = {}
    for sk in subjs1:
        deg = len(m_by_s[sk])
        sp = subj_spec(deg)
        s_sc = subj1_scores[sk]
        for cid, sal, sent in m_by_s[sk]:
            w = 0.78 if sal >= 1.9 else ((0.055 * sal * sp) if deg <= 38 else 0.0)
            if w <= 0.0:
                continue
            cand_sc = s_sc * w
            if cand_sc > hop2_sat.get(cid, 0.0):
                hop2_sat[cid] = cand_sc
                prov_by_chunk[cid] = f"[Bridge via {subjects[sk]['canonical_name']}] {sent}"

    # Residual orthogonal dense + residual lexical gating (`nearest_residual` + `fts_residual` + `gate`)
    seed_vecs = cvecs[seeds4[:3]]
    mean_seed = seed_vecs.mean(axis=0)
    mean_seed = mean_seed / max(float(np.linalg.norm(mean_seed)), 1e-6)
    res_qvec = qvec - 0.55 * float(qvec @ mean_seed) * mean_seed
    res_qvec = res_qvec / max(float(np.linalg.norm(res_qvec)), 1e-6)

    seed_toks = set()
    for scid in seeds4[:2]:
        seed_toks.update(t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", chunks[scid]["content"]))
    res_q_str = " ".join(t for t in re.findall(r"[A-Za-z0-9]{2,}", query) if t.lower() not in seed_toks) or query
    rbm2 = fts_chunks(conn, res_q_str, candidate_ids=set(hop2_sat.keys()), limit=120)

    hop2: dict[int, float] = {}
    for cid, sat_sc in hop2_sat.items():
        orth_sc = max(0.0, float(cvecs[cid] @ res_qvec))
        sig2 = 0.85 * orth_sc + 0.95 * rbm2.get(cid, 0.0)
        if sig2 >= 0.20:
            hop2[cid] = sat_sc * sig2

    merged: dict[int, float] = collections.defaultdict(float)
    for cid, sc in hop1.items():
        merged[cid] += sc
    for cid, sc in hop2.items():
        merged[cid] += 0.65 * sc

    cand48 = [c for c, _ in sorted(merged.items(), key=lambda x: -x[1])[:48]]
    # MMR diversity selection -> Top 14
    mmr_sel: list[int] = []
    seen_docs: collections.Counter = collections.Counter()
    while cand48 and len(mmr_sel) < 14:
        best_c, best_v = None, -1e9
        for c in cand48:
            red = max((float(cvecs[c] @ cvecs[s]) for s in mmr_sel), default=0.0)
            doc_pen = 0.08 * seen_docs[chunks[c]["doc_id"]]
            val = 0.72 * merged[c] - 0.28 * red - doc_pen
            if val > best_v:
                best_v, best_c = val, c
        mmr_sel.append(best_c)
        seen_docs[chunks[best_c]["doc_id"]] += 1
        cand48.remove(best_c)

    if use_rerank and rerank_fn is not None and mmr_sel:
        # Provenance-conditioned Pass-2 cross-encoder reranking (Lemma 1 / Listing 1: 0.50*onto + 1.00*max(ce_raw, ce_prov))
        base_bodies = [fmt_chunk(c) for c in mmr_sel]
        ce_raw = rerank_fn(query, base_bodies)
        ce_eff = list(ce_raw)
        prov_idxs = [i for i, c in enumerate(mmr_sel) if prov_by_chunk.get(c)]
        if prov_idxs:
            prov_pairs_q = [f"{query} [Bridge context | {prov_by_chunk[mmr_sel[i]]}]" for i in prov_idxs]
            prov_bodies = [base_bodies[i] for i in prov_idxs]
            for idx_pos, pq, pb in zip(prov_idxs, prov_pairs_q, prov_bodies):
                sc_p = rerank_fn(pq, [pb])[0]
                if sc_p > ce_eff[idx_pos]:
                    ce_eff[idx_pos] = sc_p
        mx_onto = max((merged[c] for c in mmr_sel), default=1.0) or 1.0
        scored = sorted(
            [(c, 0.50 * (merged[c] / mx_onto) + 1.00 * float(ce)) for c, ce in zip(mmr_sel, ce_eff)],
            key=lambda x: -x[1],
        )
    else:
        scored = [(c, merged[c]) for c in mmr_sel]

    # Document-diversified top-K (`diversify(c -> c.document_id)(0.12).take(K)`)
    doc_counts: collections.Counter = collections.Counter()
    diversified = []
    for cid, sc in scored:
        did = chunks[cid]["doc_id"]
        adj = float(sc) - 0.12 * doc_counts[did]
        doc_counts[did] += 1
        diversified.append((cid, adj))
    diversified.sort(key=lambda x: -x[1])
    return diversified[:top_k]


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone Open-Weights Reference Runner for Ontology-RAG Light Mode.")
    parser.add_argument("--dataset", choices=["musique", "2wiki", "hotpot", "multihop"], default="musique", help="Bundled benchmark to run")
    parser.add_argument("--corpus", default="", help="Optional path to custom JSON/JSON.GZ corpus ([{'title': ..., 'text': ...}])")
    parser.add_argument("--query", default="", help="Optional single custom multi-hop question to answer")
    parser.add_argument("--limit", type=int, default=10, help="Number of benchmark queries to evaluate (default: 10)")
    parser.add_argument("--no-rerank", action="store_true", help="Run 109M Light Mode w/o cross-encoder rerank")
    parser.add_argument("--embed-model", default=os.environ.get("BGE_EMBED_MODEL", "BAAI/bge-base-en-v1.5"))
    parser.add_argument("--rerank-model", default=os.environ.get("BGE_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"))
    args = parser.parse_args()

    try:
        import numpy as np
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        print(
            "Missing optional neural dependencies (`numpy`, `torch`, `transformers`).\n"
            "Install them first with:\n"
            "    pip install -r requirements.txt\n"
            "(For instant zero-dependency verification of all paper results, run `./reproduce.sh` instead.)",
            file=sys.stderr,
        )
        return 2

    device = select_device(np, torch)
    print(f"[1/4] Loading corpus & compiling zero-LLM 12-definition Subject+SubjectMention world (device={device}) ...")
    t0 = time.time()
    if args.corpus:
        opener = gzip.open if args.corpus.endswith(".gz") else open
        passages = json.load(opener(args.corpus, "rt", encoding="utf-8"))
        queries, gold_map = [], []
    elif args.dataset == "multihop":
        import tarfile

        with tarfile.open(ART_DIR / "worlds" / "multihop_rag_world_graph.tar.gz", "r:gz") as tf:
            mh_docs = json.load(tf.extractfile("documents.json"))
            mh_chunks = json.load(tf.extractfile("chunks.json"))
        doc_by_idx = {int(d["idx"]): d for d in mh_docs}
        passages = []
        for ch in mh_chunks:
            doc = doc_by_idx.get(int(ch["doc_idx"]), {})
            m_date = re.search(r"Published:\s*([0-9]{4}-[0-9]{2}-[0-9]{2})", doc.get("summary", ""))
            pub = m_date.group(1) if m_date else ""
            src = doc.get("source_name") or ch.get("source_name") or ""
            meta = " | ".join(x for x in (src, pub) if x)
            passages.append({
                "title": doc.get("title", ""),
                "text": ch.get("content", ""),
                "chunk_key": ch.get("chunk_key", ""),
                "section_path": ch.get("section_path", ""),
                "meta": meta,
            })
        raw_qs = json.load(gzip.open(ART_DIR / "benchmarks" / "MultiHopRAG_2255.json.gz", "rt", encoding="utf-8"))
        queries = [q for q in raw_qs if q.get("question_type") != "null_query"][: args.limit]
        gold_map = []
    else:
        ds_files = {
            "musique": ("musique_corpus_11656.json.gz", "musique_1000.json.gz", "musique_world_graph.tar.gz", "gold_passages"),
            "2wiki": ("2wikimultihopqa_corpus.json.gz", "2wikimultihopqa.json.gz", "2wikimultihopqa_world_graph.tar.gz", "gold_chunk_keys"),
            "hotpot": ("hotpotqa_corpus.json.gz", "hotpotqa.json.gz", "hotpotqa_world_graph.tar.gz", "gold_chunk_keys"),
        }
        cf, qf, wf, gk = ds_files[args.dataset]
        passages = json.load(gzip.open(ART_DIR / "benchmarks" / cf, "rt", encoding="utf-8"))
        queries = json.load(gzip.open(ART_DIR / "benchmarks" / qf, "rt", encoding="utf-8"))[: args.limit]
        import tarfile

        with tarfile.open(ART_DIR / "worlds" / wf, "r:gz") as tf:
            gm = json.load(tf.extractfile("queries_1000_gold_map.json"))[: args.limit]
            gold_map = [[int(pk.split(":")[1]) for pk in r[gk]] for r in gm]

    world = build_zero_llm_subject_index(passages)
    print(
        f"      Compiled {len(world['docs'])} Documents, {len(world['chunks'])} Chunks, "
        f"{len(world['subjects'])} Subjects in {time.time() - t0:.2f}s (0 LLM calls)."
    )

    print(f"[2/4] Loading bi-encoder `{args.embed_model}` on {device} ...", flush=True)
    model_dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    tok = AutoTokenizer.from_pretrained(args.embed_model)
    enc = AutoModel.from_pretrained(args.embed_model).to(device=device, dtype=model_dtype).eval()

    def encode_texts(texts: list[str], batch_size: int = 64, show_progress: bool = False):
        n = len(texts)
        order = sorted(range(n), key=lambda idx: len(texts[idx])) if n > batch_size else list(range(n))
        sorted_texts = [texts[idx] for idx in order]
        out = []
        t_enc = time.time()
        with torch.inference_mode():
            for i in range(0, n, batch_size):
                inp = tok(sorted_texts[i : i + batch_size], padding=True, truncation=True, max_length=384, return_tensors="pt").to(device)
                emb = enc(**inp).last_hidden_state[:, 0].float()
                emb = torch.nn.functional.normalize(emb, p=2, dim=-1).cpu().numpy().astype("float32")
                out.append(emb)
                done = min(i + batch_size, n)
                if show_progress and (done == n or done % (batch_size * 16) == 0):
                    dt = max(time.time() - t_enc, 1e-6)
                    print(f"      encoded {done}/{n} chunks ({done / dt:.1f} chunks/s)", flush=True)
        stacked = np.vstack(out)
        if n > batch_size:
            restored = np.empty_like(stacked)
            for pos, orig_idx in enumerate(order):
                restored[orig_idx] = stacked[pos]
            return restored
        return stacked

    cache_dir = ART_DIR / ".cache"
    cache_dir.mkdir(exist_ok=True)
    cache_file = cache_dir / f"standalone_{args.dataset if not args.corpus else Path(args.corpus).stem}_bge.npy"
    if cache_file.exists():
        cvecs = np.load(cache_file)
        print(f"[3/4] Loaded cached chunk embeddings `{cache_file.name}` ({cvecs.shape}).", flush=True)
    else:
        print(f"[3/4] Encoding {len(world['chunks'])} chunks (cached to `{cache_file}` for subsequent runs) ...", flush=True)
        cvecs = encode_texts([f"Title: {c['title']}\nPassage: {c['content']}" for c in world["chunks"]], show_progress=True)
        np.save(cache_file, cvecs)

    rerank_fn = None
    if not args.no_rerank:
        print(f"[4/4] Loading cross-encoder `{args.rerank_model}` on {device} ...", flush=True)
        rr_tok = AutoTokenizer.from_pretrained(args.rerank_model)
        rr_mod = AutoModelForSequenceClassification.from_pretrained(args.rerank_model).to(device=device, dtype=model_dtype).eval()

        def rerank_fn(q_str: str, docs_list: list[str]) -> list[float]:
            with torch.inference_mode():
                pairs = [[q_str, d] for d in docs_list]
                inp = rr_tok(pairs, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
                logits = rr_mod(**inp).logits.float().squeeze(-1)
                if logits.ndim == 0:
                    logits = logits.unsqueeze(0)
                return torch.sigmoid(logits).cpu().tolist()

    if args.query:
        top = execute_light_virtualset(args.query, world, cvecs, encode_texts, rerank_fn, top_k=5, use_rerank=not args.no_rerank)
        print(f"\nQuery: {args.query}")
        for rank, (cid, sc) in enumerate(top, 1):
            ch = world["chunks"][cid]
            print(f"  [{rank}] (score={sc:.4f}) {ch['title']} — {ch['content'][:180]}...")
        return 0

    if args.dataset == "multihop" and not args.corpus:
        from run_ccfa_upgrade_suite import score_multihop_tuples

        all_tups = []
        for qi, q_obj in enumerate(queries):
            top = execute_light_virtualset(q_obj["query"], world, cvecs, encode_texts, rerank_fn, top_k=10, use_rerank=not args.no_rerank)
            tups = [(world["chunks"][cid]["chunk_key"], world["chunks"][cid]["title"], world["chunks"][cid]["content"]) for cid, _ in top]
            all_tups.append(tups)
            s_one = score_multihop_tuples([q_obj], [tups])
            print(
                f"  [q={qi:03d}] Hits@4={s_one['hits_4']:5.1f}% SF@4={s_one['strict_fact_4']:5.1f}% "
                f"AD@10={s_one['all_docs_10']:5.1f}% | {q_obj['query'][:64]}"
            )
        agg = score_multihop_tuples(queries, all_tups)
        print("=" * 76)
        print(
            f"Standalone Reference Light Mode ({len(queries)} queries on multihop): "
            f"Hits@4={agg['hits_4']:.2f}%, StrictFact@4={agg['strict_fact_4']:.2f}%, "
            f"Hits@10={agg['hits_10']:.2f}%, AllDocs@10={agg['all_docs_10']:.2f}%, MAP@10={agg['map_10']:.2f}%"
        )
        return 0

    r2s, r5s = [], []
    for qi, (q_obj, gold) in enumerate(zip(queries, gold_map)):
        top = execute_light_virtualset(q_obj["question"], world, cvecs, encode_texts, rerank_fn, top_k=5, use_rerank=not args.no_rerank)
        pred_ids = [cid for cid, _ in top]
        r2 = sum(1 for g in gold if g in set(pred_ids[:2])) / max(1, len(gold))
        r5 = sum(1 for g in gold if g in set(pred_ids[:5])) / max(1, len(gold))
        r2s.append(100.0 * r2)
        r5s.append(100.0 * r5)
        print(f"  [q={qi:03d}] R@2={100*r2:5.1f}% R@5={100*r5:5.1f}% | {q_obj['question'][:72]}")
    print("=" * 76)
    print(f"Standalone Reference Light Mode ({len(r5s)} queries on {args.dataset}): Recall@2={sum(r2s)/len(r2s):.2f}%, Recall@5={sum(r5s)/len(r5s):.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
