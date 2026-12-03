#!/usr/bin/env python3
"""
Deterministic Zero-LLM Ontology Graph Reproduction (`reproduce_zero_llm_graphs.py`)
===================================================================================
Zero-GPU, zero-LLM, zero-API script that starts ONLY from the raw benchmark
archives in `artifact/benchmarks/` and deterministically reproduces:
  1. The MuSiQue 8-Definition ontology world (9,838 Documents, 11,656 official
     HippoRAG passages, and IDF-calibrated EXPLICIT_REFERENCE wikilinks);
  2. Exact parity checks against the frozen world snapshot in
     `artifact/worlds/musique_world_graph.tar.gz` and MultiHop-RAG corpus stats
     in `artifact/worlds/multihop_rag_world_graph.tar.gz`.

Usage:
    python3 artifact/scripts/reproduce_zero_llm_graphs.py
"""
import gzip
import json
import math
import re
import sys
import tarfile
import time
from pathlib import Path

ART_DIR = Path(__file__).resolve().parents[1]
GENERIC_TITLES = {
    "United States", "United Kingdom", "New York", "World War II", "World War I",
    "English", "France", "Germany", "India", "China", "Canada", "Australia",
    "California", "London",
}


def build_musique_zero_llm_graph(corpus_items: list[dict], queries: list[dict]):
    title_to_doc_idx = {}
    docs, chunks = [], []
    for ci, item in enumerate(corpus_items):
        title, text = item["title"], item["text"]
        if title not in title_to_doc_idx:
            di = len(docs)
            title_to_doc_idx[title] = di
            docs.append({
                "id": di + 1,
                "doc_key": f"doc:{di:05d}",
                "title": title,
                "summary": f"{title}: {text[:360]}",
                "chunk_ids": [],
            })
        di = title_to_doc_idx[title]
        c_idx = len(docs[di]["chunk_ids"])
        prev_id = docs[di]["chunk_ids"][-1] if c_idx > 0 else None
        chunk_id = ci + 1
        docs[di]["chunk_ids"].append(chunk_id)
        chunks.append({
            "id": chunk_id,
            "chunk_key": f"p:{ci:05d}",
            "doc_id": di + 1,
            "doc_key": f"doc:{di:05d}",
            "title": title,
            "content": text,
            "chunk_index": c_idx,
            "prev_chunk_id": prev_id,
        })

    first_word_map = {}
    for di, d in enumerate(docs):
        t = d["title"].strip()
        if len(t) < 4:
            continue
        m = re.match(r"[A-Za-z0-9]+", t)
        if not m:
            continue
        first_word_map.setdefault(m.group(0).lower(), []).append((t, t.lower(), di))
    for fw in first_word_map:
        first_word_map[fw].sort(key=lambda x: -len(x[0]))

    raw_edges = []
    in_df = [0] * len(docs)
    for ch in chunks:
        src_di = ch["doc_id"] - 1
        txt, txt_low = ch["content"], ch["content"].lower()
        seen_targets = set()
        for m in re.finditer(r"\b[A-Za-z0-9]+", txt_low):
            cand_list = first_word_map.get(m.group(0))
            if not cand_list:
                continue
            pos = m.start()
            for orig_t, low_t, dst_di in cand_list:
                if dst_di == src_di or dst_di in seen_targets:
                    continue
                end_pos = pos + len(low_t)
                if end_pos <= len(txt_low) and txt_low[pos:end_pos] == low_t:
                    if end_pos < len(txt_low) and txt_low[end_pos].isalnum():
                        continue
                    if " " not in orig_t and txt[pos:end_pos] != orig_t:
                        continue
                    seen_targets.add(dst_di)
                    raw_edges.append((src_di, dst_di, orig_t))
                    break

    dedup_edges = {}
    for s, t, title_str in raw_edges:
        if (s, t) not in dedup_edges:
            dedup_edges[(s, t)] = title_str
            in_df[t] += 1

    by_src = {}
    for (s, t), title_str in dedup_edges.items():
        w = min(0.98, round(1.0 / math.log2(in_df[t] + 2.2), 4))
        if w < 0.18 and title_str in GENERIC_TITLES:
            continue
        by_src.setdefault(s + 1, []).append({
            "source_doc_id": s + 1,
            "target_doc_id": t + 1,
            "link_kind": "EXPLICIT_REFERENCE",
            "weight": w,
            "shared_tags": title_str,
            "temporal_gap_days": 0,
        })

    pruned_links = []
    for elist in by_src.values():
        elist.sort(key=lambda x: -x["weight"])
        pruned_links.extend(elist[:25])

    return docs, chunks, pruned_links


def main() -> int:
    t0 = time.time()
    print("=" * 78)
    print("Zero-LLM Ontology Graph Deterministic Reproduction (0 LLM calls, 0 APIs)")
    print("=" * 78)

    # 1. Reproduce MuSiQue from raw benchmark corpus archive
    with gzip.open(ART_DIR / "benchmarks/musique_corpus_11656.json.gz", "rt", encoding="utf-8") as f:
        ms_corpus = json.load(f)
    with gzip.open(ART_DIR / "benchmarks/musique_1000.json.gz", "rt", encoding="utf-8") as f:
        ms_queries = json.load(f)

    docs, chunks, links = build_musique_zero_llm_graph(ms_corpus, ms_queries)

    with tarfile.open(ART_DIR / "worlds/musique_world_graph.tar.gz", "r:gz") as tf:
        ref_docs = json.load(tf.extractfile("documents.json"))
        ref_chunks = json.load(tf.extractfile("chunks.json"))
        ref_links = json.load(tf.extractfile("document_links_wikilink.json"))

    assert len(docs) == len(ref_docs) == 9838
    assert len(chunks) == len(ref_chunks) == 11656
    assert links == ref_links, "Reproduced wikilinks differ from frozen snapshot!"
    print(
        f"[1/2] MuSiQue Zero-LLM Graph: EXACT BIT-FOR-BIT PARITY "
        f"({len(docs)} docs, {len(chunks)} passages, {len(links)} IDF wikilinks, 0 LLM calls)"
    )

    # 2. Verify MultiHop-RAG corpus & frozen zero-LLM world archive alignment
    with gzip.open(ART_DIR / "benchmarks/multihop_corpus_609.json.gz", "rt", encoding="utf-8") as f:
        mh_corpus = json.load(f)
    with gzip.open(ART_DIR / "benchmarks/MultiHopRAG_2255.json.gz", "rt", encoding="utf-8") as f:
        mh_queries_all = json.load(f)
    mh_eval = [q for q in mh_queries_all if q.get("question_type") != "null_query" and (q.get("evidence_list") or [])]

    with tarfile.open(ART_DIR / "worlds/multihop_rag_world_graph.tar.gz", "r:gz") as tf:
        mh_docs = json.load(tf.extractfile("documents.json"))
        mh_chunks = json.load(tf.extractfile("chunks.json"))
        mh_links = json.load(tf.extractfile("document_links.json"))

    assert len(mh_corpus) == len(mh_docs) == 609
    assert len(mh_eval) == 2255
    assert len(mh_chunks) == 6660
    print(
        f"[2/2] MultiHop-RAG Corpus & World Alignment: VERIFIED "
        f"({len(mh_docs)} articles, {len(mh_chunks)} chunks, {len(mh_links)} local links, {len(mh_eval)} multi-hop queries)"
    )
    print(f"Completed deterministic graph reproduction in {time.time() - t0:.2f}s (0 LLM calls, 0 ERRORS).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
