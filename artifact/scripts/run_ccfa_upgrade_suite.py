#!/usr/bin/env python3
"""
Pure-Entitir CCF-A Upgrade Evaluation Suite (`run_ccfa_upgrade_suite.py`)
=========================================================================
Executes 100% live Pure-Entitir experiments addressing all four reviewer tracks:
  - E1: Granular 6-step RQ2 VirtualSet operator progression (N = 3,000 Wikipedia queries),
        `Entitir Flat Dense + Rerank` 14-candidate cross-encoder control (N = 3,000),
        2Wiki `mmr.take(14)` vs `mmr.take(24)` candidate-truncation audit (n = 300),
        and large-scale Proposition 2 `w_ce = -1.00` vs `+1.00` provenance rerank audit
        with 10,000-resample paired bootstrap p-values.
  - E2: Full official `N = 2,255` MultiHop-RAG evaluation (`Hits@4/10`, `StrictFact@4/10`,
        `AllDocs@10`, `AllFacts@10`, `MAP@10`) including `Parent-Boosted Containment Tree`
        (Proposition 1 empirical verification, alpha = 0.35 and 0.50) + MultiHop-RAG
        Heavy Mode (`N = 300` stratified).
  - E3: Controlled Same-LLM (`deepseek-v4.1-flash-1017`, temp=0.0, <=5 rounds) multi-round
        `Iterative Hybrid + Rerank (No Ontology Graph)` baseline on `N = 300` paired
        queries (100 MuSiQue + 100 2Wiki + 100 HotpotQA) + live GCP self-type (`~this`)
        compile-pass and `repairNotes` recovery instrumentation.
  - E4: Live BGE (`BAAI/bge-base-en-v1.5`) passage-embedding throughput + `100,000`-chunk
        (`~545,000`-tuple) haystack scale-up comparing `PostgreSQLRepository` (`PostgreSQL`
        + `pgvector` HNSW `m=16, ef_construction=64` + GIN FTS) vs `SQLiteRepository`.

Zero unauthorized modifications to Entitir or Ones: executes strictly as an external
benchmark harness against live Entitir `OntologyWorld` + `Outline` + `VirtualSet`.
"""
from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import gzip
import json
import math
import os
import queue
import random
import re
import shutil
import socket
import statistics
import string
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

JAVA_BIN = os.environ.get("JAVA_BIN") or shutil.which("java") or "java"
JAVAC_BIN = os.environ.get("JAVAC_BIN") or shutil.which("javac") or "javac"
BASE_DIR = Path(os.environ.get("PURE_ONTOLOGY_DIR") or os.environ.get("ENTITIR_HOME") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_live_option_a import gold_indices, load_json_any
from run_pure_entitir_post_eval import (
    best_em_f1,
    call_eval_port,
    call_single_turn_reader,
    esc_outline_str,
    extract_raw_value,
    light_no_rerank_body,
    light_rerank_body,
    normalize_answer,
    parse_batch_lists,
    strip_ws,
)

MASTER_OUT = BASE_DIR / "live_ccfa_upgrade_master.json"
OUT_LOCK = threading.Lock()


def update_master(section: str, payload: object) -> None:
    with OUT_LOCK:
        cur = {}
        if MASTER_OUT.exists():
            try:
                cur = json.loads(MASTER_OUT.read_text(encoding="utf-8"))
            except Exception:
                cur = {}
        cur[section] = payload
        cur["updated_epoch"] = round(time.time(), 2)
        tmp = MASTER_OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, indent=2), encoding="utf-8")
        tmp.replace(MASTER_OUT)


class FastJvm:
    def __init__(self, port: int | list[int], pool: int = 2, xmx: str = "1280m"):
        self.ports = [port] if isinstance(port, int) else list(port)
        self.pool = pool
        self.xmx = xmx
        self.procs: list[subprocess.Popen] = []

    def __enter__(self):
        omp = str(max(2, 8 // max(1, len(self.ports))))
        env = dict(os.environ, ENTITIR_EVAL_TIMEOUT_SECONDS="900", OMP_NUM_THREADS=omp, ORT_INTRA_OP_NUM_THREADS=omp)
        cp = (
            f"{BASE_DIR}/fast-classes-v2:"
            f"{BASE_DIR}/entitir-unpacked/BOOT-INF/classes:"
            f"{BASE_DIR}/entitir-unpacked/BOOT-INF/lib/*"
        )
        for p in self.ports:
            proc = subprocess.Popen(
                [
                    JAVA_BIN,
                    "-Xms256m",
                    f"-Xmx{self.xmx}",
                    "-XX:+UseG1GC",
                    "-XX:+ExitOnOutOfMemoryError",
                    f"-Dbench.ports={p}",
                    f"-Dbench.pool={self.pool}",
                    "-Dbench.prewarm=",
                    f"-Dbench.dataDir={BASE_DIR}/all-worlds",
                    "-Dbench.embedUrl=http://127.0.0.1:8119/v1/embeddings",
                    "-Dbench.rerankModel=BAAI/bge-reranker-v2-m3-int8",
                    "-cp",
                    cp,
                    "org.twelve.entitir.server.app.FastPureWorldServerV2",
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.procs.append(proc)
        for p in self.ports:
            ok = False
            for _ in range(120):
                try:
                    with socket.create_connection(("127.0.0.1", p), timeout=0.5):
                        ok = True
                        break
                except OSError:
                    time.sleep(0.2)
            if not ok:
                raise RuntimeError(f"FastPureWorldServerV2 failed to bind port {p}")
        return self

    def __exit__(self, exc_type, exc, tb):
        for proc in self.procs:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass


def paired_bootstrap_pvalue(xs: list[float], ys: list[float], n_boot: int = 10000, seed: int = 42) -> float:
    """Two-sided paired bootstrap p-value testing H0: E[y - x] == 0."""
    assert len(xs) == len(ys) and len(xs) > 0
    diffs = [y - x for x, y in zip(xs, ys)]
    obs = sum(diffs) / len(diffs)
    if abs(obs) < 1e-12:
        return 1.0
    rng = random.Random(seed)
    n = len(diffs)
    centered = [d - obs for d in diffs]
    extreme = 0
    for _ in range(n_boot):
        s = sum(centered[rng.randrange(n)] for _ in range(n)) / n
        if abs(s) >= abs(obs):
            extreme += 1
    return max(1.0 / n_boot, extreme / n_boot)


# ==============================================================================
# E1 EXPRESSIONS: GRANULAR 6-STEP RQ2 OPERATOR PROGRESSION + FLAT+RERANK
# ==============================================================================
SPEC_EXPR = (
    "(if (m.subject().mentions().count() <= 3) { 1.05 } else { "
    "if (m.subject().mentions().count() <= 10) { 0.88 } else { "
    "if (m.subject().mentions().count() <= 35) { 0.72 } else { 0.52 } } })"
)


def expr_step3_hop1_qchunk(top_k: int = 10) -> str:
    return (
        "let ql = q.to_lower(); let zc = chunks.take(0); "
        "let s_vec = chunks.nearest(c -> c.chunk_vector)(q); "
        "let s_lex = chunks.fts(c -> [c.section_path, c.content])(q); "
        "let q_subjs = subjects.fts(s -> [s.canonical_name, s.aliases])(q).take(150)"
        "  .filter(s -> s.mentions().count() <= 160 && ql.contains(s.canonical_name.to_lower())).take(12); "
        "let q_edges = subjectMentions.gather(q_subjs)(m -> m.subject_id)(0.0)"
        f"  .reweight(m -> if (m.salience >= 1.9) {{ 0.90 * {SPEC_EXPR} }} else {{ "
        f"    if (m.subject().mentions().count() <= 28) {{ 0.18 * m.salience * {SPEC_EXPR} }} else {{ 0.0 }} "
        "  }); "
        "let q_chunk = chunks.scatter(q_edges)(m -> m.chunk_id)(0.0); "
        f"zc.blend(s_vec)(0.75).blend(s_lex)(0.25).blend(q_chunk)(0.32).take({top_k}).map(c -> c.chunk_key).to_list()"
    )


def expr_step4_hop2_ungated(top_k: int = 10) -> str:
    return (
        "let ql = q.to_lower(); let zc = chunks.take(0); "
        "let s_vec = chunks.nearest(c -> c.chunk_vector)(q); "
        "let s_lex = chunks.fts(c -> [c.section_path, c.content])(q); "
        "let q_subjs = subjects.fts(s -> [s.canonical_name, s.aliases])(q).take(150)"
        "  .filter(s -> s.mentions().count() <= 160 && ql.contains(s.canonical_name.to_lower())).take(12); "
        "let q_edges = subjectMentions.gather(q_subjs)(m -> m.subject_id)(0.0)"
        f"  .reweight(m -> if (m.salience >= 1.9) {{ 0.90 * {SPEC_EXPR} }} else {{ "
        f"    if (m.subject().mentions().count() <= 28) {{ 0.18 * m.salience * {SPEC_EXPR} }} else {{ 0.0 }} "
        "  }); "
        "let q_chunk = chunks.scatter(q_edges)(m -> m.chunk_id)(0.0); "
        "let hop1 = zc.blend(s_vec)(0.75).blend(s_lex)(0.25).blend(q_chunk)(0.32); "
        "let seeds4 = hop1.take(4); "
        "let s1_edges = subjectMentions.gather(seeds4)(m -> m.chunk_id)(1.0)"
        "  .reweight(m -> if (m.subject().mentions().count() >= 2 && m.subject().mentions().count() <= 160) { "
        "    if (ql.contains(m.subject().canonical_name.to_lower())) { "
        f"      if (m.salience >= 1.9) {{ 0.15 * 1.15 * {SPEC_EXPR} }} else {{ 0.15 * m.salience * {SPEC_EXPR} }} "
        "    } else { "
        f"      if (m.salience >= 1.9) {{ 1.15 * {SPEC_EXPR} }} else {{ m.salience * {SPEC_EXPR} }} "
        "    } "
        "  } else { 0.0 }); "
        "let subjs1 = subjects.scatter(s1_edges)(m -> m.subject_id)(1.0).take(48); "
        "let h2_edges = subjectMentions.gather(subjs1)(m -> m.subject_id)(0.0)"
        "  .reweight(m -> if (m.salience >= 1.9) { 0.78 } else { "
        f"    if (m.subject().mentions().count() <= 38) {{ 0.055 * m.salience * {SPEC_EXPR} }} else {{ 0.0 }} "
        "  }); "
        "let hop2_sat = chunks.scatter(h2_edges)(m -> m.chunk_id)(0.0); "
        f"hop1.blend(hop2_sat)(0.35).take({top_k}).map(c -> c.chunk_key).to_list()"
    )


def expr_step5_hop2_gated(top_k: int = 10) -> str:
    return (
        "let ql = q.to_lower(); let zc = chunks.take(0); "
        "let s_vec = chunks.nearest(c -> c.chunk_vector)(q); "
        "let s_lex = chunks.fts(c -> [c.section_path, c.content])(q); "
        "let q_subjs = subjects.fts(s -> [s.canonical_name, s.aliases])(q).take(150)"
        "  .filter(s -> s.mentions().count() <= 160 && ql.contains(s.canonical_name.to_lower())).take(12); "
        "let q_edges = subjectMentions.gather(q_subjs)(m -> m.subject_id)(0.0)"
        f"  .reweight(m -> if (m.salience >= 1.9) {{ 0.90 * {SPEC_EXPR} }} else {{ "
        f"    if (m.subject().mentions().count() <= 28) {{ 0.18 * m.salience * {SPEC_EXPR} }} else {{ 0.0 }} "
        "  }); "
        "let q_chunk = chunks.scatter(q_edges)(m -> m.chunk_id)(0.0); "
        "let hop1 = zc.blend(s_vec)(0.75).blend(s_lex)(0.25).blend(q_chunk)(0.32); "
        "let seeds4 = hop1.take(4); "
        "let s1_edges = subjectMentions.gather(seeds4)(m -> m.chunk_id)(1.0)"
        "  .reweight(m -> if (m.subject().mentions().count() >= 2 && m.subject().mentions().count() <= 160) { "
        "    if (ql.contains(m.subject().canonical_name.to_lower())) { "
        f"      if (m.salience >= 1.9) {{ 0.15 * 1.15 * {SPEC_EXPR} }} else {{ 0.15 * m.salience * {SPEC_EXPR} }} "
        "    } else { "
        f"      if (m.salience >= 1.9) {{ 1.15 * {SPEC_EXPR} }} else {{ m.salience * {SPEC_EXPR} }} "
        "    } "
        "  } else { 0.0 }); "
        "let subjs1 = subjects.scatter(s1_edges)(m -> m.subject_id)(1.0).take(48); "
        "let h2_edges = subjectMentions.gather(subjs1)(m -> m.subject_id)(0.0)"
        "  .reweight(m -> if (m.salience >= 1.9) { 0.78 } else { "
        f"    if (m.subject().mentions().count() <= 38) {{ 0.055 * m.salience * {SPEC_EXPR} }} else {{ 0.0 }} "
        "  }); "
        "let hop2_sat = chunks.scatter(h2_edges)(m -> m.chunk_id)(0.0); "
        "let orth2 = hop2_sat.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)); "
        "let rbm2 = hop2_sat.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2)); "
        "let sig2 = zc.blend(orth2)(0.85).blend(rbm2)(0.95); "
        "let hop2 = hop2_sat.gate(sig2)(0.20); "
        f"hop1.blend(hop2)(1.0).take({top_k}).map(c -> c.chunk_key).to_list()"
    )


def expr_step6_hop3_doclink_no_mmr(top_k: int = 10) -> str:
    return (
        "let ql = q.to_lower(); let zc = chunks.take(0); "
        "let s_vec = chunks.nearest(c -> c.chunk_vector)(q); "
        "let s_lex = chunks.fts(c -> [c.section_path, c.content])(q); "
        "let q_subjs = subjects.fts(s -> [s.canonical_name, s.aliases])(q).take(150)"
        "  .filter(s -> s.mentions().count() <= 160 && ql.contains(s.canonical_name.to_lower())).take(12); "
        "let q_edges = subjectMentions.gather(q_subjs)(m -> m.subject_id)(0.0)"
        f"  .reweight(m -> if (m.salience >= 1.9) {{ 0.90 * {SPEC_EXPR} }} else {{ "
        f"    if (m.subject().mentions().count() <= 28) {{ 0.18 * m.salience * {SPEC_EXPR} }} else {{ 0.0 }} "
        "  }); "
        "let q_chunk = chunks.scatter(q_edges)(m -> m.chunk_id)(0.0); "
        "let hop1 = zc.blend(s_vec)(0.75).blend(s_lex)(0.25).blend(q_chunk)(0.32); "
        "let seeds4 = hop1.take(4); "
        "let s1_edges = subjectMentions.gather(seeds4)(m -> m.chunk_id)(1.0)"
        "  .reweight(m -> if (m.subject().mentions().count() >= 2 && m.subject().mentions().count() <= 160) { "
        "    if (ql.contains(m.subject().canonical_name.to_lower())) { "
        f"      if (m.salience >= 1.9) {{ 0.15 * 1.15 * {SPEC_EXPR} }} else {{ 0.15 * m.salience * {SPEC_EXPR} }} "
        "    } else { "
        f"      if (m.salience >= 1.9) {{ 1.15 * {SPEC_EXPR} }} else {{ m.salience * {SPEC_EXPR} }} "
        "    } "
        "  } else { 0.0 }); "
        "let subjs1 = subjects.scatter(s1_edges)(m -> m.subject_id)(1.0).take(48); "
        "let h2_edges = subjectMentions.gather(subjs1)(m -> m.subject_id)(0.0)"
        "  .reweight(m -> if (m.salience >= 1.9) { 0.78 } else { "
        f"    if (m.subject().mentions().count() <= 38) {{ 0.055 * m.salience * {SPEC_EXPR} }} else {{ 0.0 }} "
        "  }); "
        "let hop2_sat = chunks.scatter(h2_edges)(m -> m.chunk_id)(0.0); "
        "let orth2 = hop2_sat.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)); "
        "let rbm2 = hop2_sat.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2)); "
        "let sig2 = zc.blend(orth2)(0.85).blend(rbm2)(0.95); "
        "let hop2 = hop2_sat.gate(sig2)(0.20); "
        "let h2_win = hop2.except(seeds4.take(2)).take(2); "
        "let s2_edges = subjectMentions.gather(h2_win)(m -> m.chunk_id)(1.0)"
        "  .reweight(m -> if (m.subject().mentions().count() >= 2 && m.subject().mentions().count() <= 160 && m.salience < 1.9) { "
        f"    m.salience * {SPEC_EXPR} "
        "  } else { 0.0 }); "
        "let subjs2 = subjects.scatter(s2_edges)(m -> m.subject_id)(1.0).except(subjs1).take(28); "
        "let h3_edges = subjectMentions.gather(subjs2)(m -> m.subject_id)(0.0)"
        "  .reweight(m -> if (m.salience >= 1.9) { 0.85 } else { 0.0 }); "
        "let hop3_sat = chunks.scatter(h3_edges)(m -> m.chunk_id)(0.0); "
        "let orth3 = hop3_sat.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)); "
        "let rbm3 = hop3_sat.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2).union(h2_win)); "
        "let sig3 = zc.blend(orth3)(0.80).blend(rbm3)(1.00); "
        "let hop3 = hop3_sat.gate(sig3)(0.20); "
        "let lat = seeds4.document().outgoing_doc_links().filter(l -> l.weight >= 0.5).target_doc().chunks()"
        "  .fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2))"
        "  .nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)).take(6); "
        f"hop1.blend(hop2)(1.0).blend(hop3)(0.50).blend(lat)(0.18).take({top_k}).map(c -> c.chunk_key).to_list()"
    )


EXPR_FLAT_RERANK = (
    "chunks.nearest(c -> c.chunk_vector)(q).take(14)"
    ".rerank(c -> [c.section_path, c.content])(q)(0.50)(-1.00)"
    ".take(10).map(c -> c.chunk_key).to_list()"
)


def load_wiki_meta():
    configs = [
        ("musique", "musique-subject-v5", "musique_corpus_11656.json.gz", "musique_1000.json.gz"),
        ("2wiki", "2wikimultihopqa-subject-v4", "2wikimultihopqa_corpus.json.gz", "2wikimultihopqa.json.gz"),
        ("hotpot", "hotpotqa-subject-v4", "hotpotqa_corpus.json.gz", "hotpotqa.json.gz"),
    ]
    meta = {}
    for ds, wid, cf, qf in configs:
        corpus = load_json_any(str(BASE_DIR / cf))
        qs = load_json_any(str(BASE_DIR / qf))[:1000]
        title2idxs = collections.defaultdict(list)
        chunk_key_map = {}
        idx2passage = {}
        for idx, item in enumerate(corpus):
            t = (item.get("title") or "").strip()
            txt = (item.get("text") or item.get("paragraph_text") or "").strip()
            body = txt[len(t) + 1 :].strip() if txt.startswith(t + "\n") else txt
            title2idxs[t].append(idx)
            chunk_key_map[(t, body[:120])] = idx
            chunk_key_map[(t, txt[:120])] = idx
            idx2passage[idx] = f"Title: {t}\n{body}"
        golds = [gold_indices(s, title2idxs, chunk_key_map) for s in qs]
        meta[ds] = {"wid": wid, "qs": qs, "golds": golds, "idx2passage": idx2passage}
    return meta


def eval_wiki_variant(
    name: str,
    body_expr: str,
    wiki_meta: dict,
    ports: list[int],
    max_q: int = 1000,
    batch_size: int = 16,
    seed_records: dict | None = None,
) -> dict:
    out_file = BASE_DIR / f"live_ccfa_{name}_{max_q * 3}.json"
    if out_file.exists():
        cached = json.loads(out_file.read_text(encoding="utf-8"))
        if cached.get("complete"):
            print(f"[E1-CACHE] {name}: {cached['macro']}", flush=True)
            return cached

    res_all = {"name": name, "max_q_per_dataset": max_q, "summaries": {}, "per_query": {}}
    t0 = time.time()
    for ds in ("musique", "2wiki", "hotpot"):
        wid = wiki_meta[ds]["wid"]
        qs = wiki_meta[ds]["qs"][:max_q]
        golds = wiki_meta[ds]["golds"][:max_q]
        ckpt = BASE_DIR / f"ckpt_ccfa_{name}_{ds}_{max_q}.jsonl"
        recs = {}
        if seed_records and ds in seed_records:
            for r in seed_records[ds]:
                if r["idx"] < max_q and r.get("pred"):
                    recs[r["idx"]] = r
        if ckpt.exists():
            for ln in ckpt.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("pred"):
                        recs[r["idx"]] = r

        todo = [i for i in range(max_q) if i not in recs]
        print(f"[E1 {name} {ds}] {len(recs)}/{max_q} ready, {len(todo)} todo (batch={batch_size}, ports={ports})", flush=True)
        if todo:
            with FastJvm(ports, pool=2, xmx="1150m") if len(set(ports)) > 1 else contextlib.nullcontext():
                batches = [todo[st : st + batch_size] for st in range(0, len(todo), batch_size)]
                q_batches = queue.Queue()
                for b in batches:
                    q_batches.put(b)
                fp_lock = threading.Lock()
                done_cnt = [0]

                def batch_worker(worker_idx: int):
                    port = ports[worker_idx % len(ports)]
                    while True:
                        try:
                            batch = q_batches.get_nowait()
                        except queue.Empty:
                            return
                        q_arr = "[" + ", ".join(f'"{esc_outline_str(qs[i]["question"])}"' for i in batch) + "]"
                        expr = f"{q_arr}.map(q -> {{ {body_expr} }})"
                        for att in range(3):
                            try:
                                resp = call_eval_port(port, wid, expr, timeout=900.0)
                                lists = parse_batch_lists(resp, len(batch))
                                break
                            except Exception:
                                if att == 2:
                                    raise
                                time.sleep(2.0 * (att + 1))
                        with fp_lock:
                            with open(ckpt, "a", encoding="utf-8") as fp:
                                for i, cks in zip(batch, lists):
                                    pred = [int(str(k).split(":")[1]) for k in cks if ":" in str(k) and str(k).split(":")[1].isdigit()]
                                    g = golds[i]
                                    r2 = len(g & set(pred[:2])) / len(g) if g else 1.0
                                    r5 = len(g & set(pred[:5])) / len(g) if g else 1.0
                                    r10 = len(g & set(pred[:10])) / len(g) if g else 1.0
                                    ag5 = 1.0 if g.issubset(set(pred[:5])) else 0.0
                                    row = {"idx": i, "pred": pred, "r2": round(r2, 4), "r5": round(r5, 4), "r10": round(r10, 4), "ag5": ag5}
                                    recs[i] = row
                                    fp.write(json.dumps(row) + "\n")
                            done_cnt[0] += len(batch)
                            if done_cnt[0] % max(batch_size * 4, 64) == 0 or done_cnt[0] >= len(todo):
                                print(f"  [{name} {ds}] +{done_cnt[0]}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)

                n_workers = max(1, len(ports) * (2 if batch_size <= 8 else 1))
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
                    futs = [ex.submit(batch_worker, wi) for wi in range(n_workers)]
                    for f in futs:
                        f.result()

        ordered = [recs[i] for i in range(max_q)]
        n = len(ordered)
        res_all["per_query"][ds] = ordered
        res_all["summaries"][ds] = {
            "count": n,
            "recall_2": round(sum(r["r2"] for r in ordered) / n * 100.0, 2),
            "recall_5": round(sum(r["r5"] for r in ordered) / n * 100.0, 2),
            "recall_10": round(sum(r["r10"] for r in ordered) / n * 100.0, 2),
            "all_gold_5": round(sum(r["ag5"] for r in ordered) / n * 100.0, 2),
        }

    res_all["macro"] = {
        k: round(sum(res_all["summaries"][ds][k] for ds in ("musique", "2wiki", "hotpot")) / 3.0, 2)
        for k in ("recall_2", "recall_5", "recall_10", "all_gold_5")
    }
    res_all["complete"] = True
    out_file.write_text(json.dumps(res_all, indent=2), encoding="utf-8")
    print(f"[E1-DONE {name}] MACRO={res_all['macro']} PER_DS={res_all['summaries']}", flush=True)
    return res_all


# ==============================================================================
# E4: LIVE BGE THROUGHPUT + POSTGRESQL PGVECTOR HNSW VS SQLITE 100K BENCHMARK
# ==============================================================================
PG_BENCH_JAVA = r"""
import org.twelve.entitir.ontology.db.PostgreSQLRepository;
import org.twelve.entitir.ontology.db.SQLiteRepository;
import org.twelve.entitir.ontology.event.InMemoryEventBus;
import org.twelve.entitir.ontology.vector.TextEmbedder;
import org.twelve.entitir.ontology.vector.VectorCodec;
import org.twelve.entitir.ontology.world.OntologyWorld;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.*;
import java.time.Duration;
import java.util.*;

public final class PgVectorScaleBench {
    private static final ObjectMapper JSON = new ObjectMapper();
    private static final HttpClient HTTP = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build();

    private static float[] embedQuery(String text) {
        try {
            String q = "Represent this sentence for searching relevant passages: " + text;
            byte[] b = JSON.writeValueAsBytes(Map.of("model", "BAAI/bge-base-en-v1.5", "input", List.of(q)));
            HttpRequest req = HttpRequest.newBuilder(URI.create("http://127.0.0.1:8119/v1/embeddings"))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofByteArray(b)).build();
            JsonNode n = JSON.readTree(HTTP.send(req, HttpResponse.BodyHandlers.ofString()).body());
            JsonNode arr = n.path("data").path(0).path("embedding");
            float[] v = new float[arr.size()];
            for (int i = 0; i < arr.size(); i++) v[i] = (float) arr.get(i).asDouble();
            return v;
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    public static void main(String[] args) throws Exception {
        String pgUrl = args[0];
        String pgUser = args[1];
        String pgPass = args[2];
        Path snapshotPath = Path.of(args[3]);
        Path musiqueSqlite = Path.of(args[4]);
        Path queriesJson = Path.of(args[5]);
        Path outJson = Path.of(args[6]);

        List<String> defs = new ArrayList<>();
        JsonNode snap = JSON.readTree(Files.readString(snapshotPath));
        for (JsonNode d : snap.path("ontologyDefinitions")) defs.add(d.asText());
        JsonNode qArr = JSON.readTree(Files.readString(queriesJson));

        Map<String, float[]> qCache = new LinkedHashMap<>();
        List<String> queries = new ArrayList<>();
        List<Set<Integer>> golds = new ArrayList<>();
        for (int i = 0; i < Math.min(50, qArr.size()); i++) {
            String q = qArr.get(i).path("question").asText();
            queries.add(q);
            qCache.put(q, embedQuery(q));
            Set<Integer> g = new HashSet<>();
            for (JsonNode x : qArr.get(i).path("gold")) g.add(x.asInt());
            golds.add(g);
        }
        TextEmbedder embedder = new TextEmbedder() {
            @Override public String model() { return "BAAI/bge-base-en-v1.5"; }
            @Override public int dims() { return 768; }
            @Override public float[] embed(String text) { return qCache.computeIfAbsent(text, PgVectorScaleBench::embedQuery); }
            @Override public float[] embedQuery(String q) { return qCache.computeIfAbsent(q, PgVectorScaleBench::embedQuery); }
        };

        // Read base MuSiQue rows from SQLite (11,656 chunks, 9,838 docs, 51,613 subjects, 102,832 mentions)
        List<Object[]> chunksBase = new ArrayList<>();
        List<Object[]> docsBase = new ArrayList<>();
        try (Connection sc = DriverManager.getConnection("jdbc:sqlite:" + musiqueSqlite);
             Statement st = sc.createStatement()) {
            try (ResultSet rs = st.executeQuery("SELECT id, chunk_key, content, embed_text, chunk_vector, chunk_index, start_char, end_char, section_path, document_id FROM chunk ORDER BY id")) {
                while (rs.next()) {
                    String vs = rs.getString(5);
                    if (vs != null && vs.startsWith("vec:")) vs = vs.substring(4);
                    chunksBase.add(new Object[]{rs.getLong(1), rs.getString(2), rs.getString(3), rs.getString(4), vs,
                            rs.getInt(6), rs.getInt(7), rs.getInt(8), rs.getString(9), rs.getLong(10)});
                }
            }
            try (ResultSet rs = st.executeQuery("SELECT id, doc_key, title, file_path, summary, summary_vector, author, updated_date, updated_at, tags, folder_id FROM document ORDER BY id")) {
                while (rs.next()) {
                    String vs = rs.getString(6);
                    if (vs != null && vs.startsWith("vec:")) vs = vs.substring(4);
                    docsBase.add(new Object[]{rs.getLong(1), rs.getString(2), rs.getString(3), rs.getString(4), rs.getString(5), vs,
                            rs.getString(7), rs.getString(8), rs.getInt(9), rs.getString(10), rs.getLong(11)});
                }
            }
        }

        Map<String, Object> report = new LinkedHashMap<>();
        int[] scales = new int[]{11656, 34246, 100000};
        Map<String, Object> scaleResults = new LinkedHashMap<>();

        for (int targetChunks : scales) {
            String schema = "entitir_scale_" + targetChunks;
            Properties props = new Properties();
            props.setProperty("user", pgUser);
            if (!pgPass.isEmpty()) props.setProperty("password", pgPass);

            try (Connection admin = DriverManager.getConnection(pgUrl, props);
                 Statement st = admin.createStatement()) {
                st.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public");
                st.execute("DROP SCHEMA IF EXISTS " + schema + " CASCADE");
                st.execute("CREATE SCHEMA " + schema);
            }

            Properties sProps = new Properties();
            sProps.putAll(props);
            sProps.setProperty("currentSchema", schema);

            long tBuild0 = System.nanoTime();
            try (PostgreSQLRepository pgRepo = new PostgreSQLRepository(pgUrl, sProps, 120)) {
                OntologyWorld pgWorld = OntologyWorld.builder()
                        .definitions(defs)
                        .repository(pgRepo)
                        .eventBus(new InMemoryEventBus())
                        .textEmbedder(embedder)
                        .build();

                // Bulk insert scaled corpus + build pgvector(768) HNSW & GIN FTS indexes
                try (Connection pc = DriverManager.getConnection(pgUrl, sProps)) {
                    pc.setAutoCommit(false);
                    try (Statement st = pc.createStatement()) {
                        st.execute("ALTER TABLE chunk ALTER COLUMN chunk_vector TYPE public.vector(768) USING chunk_vector::public.vector(768)");
                        st.execute("INSERT INTO folder (id, folder_key, name, folder_path, kind, summary) VALUES (1, 'root', 'Wiki', '/wiki', 'ROOT', 'Wiki')");
                    }
                    try (PreparedStatement pd = pc.prepareStatement(
                            "INSERT INTO document (id, doc_key, title, file_path, summary, author, updated_date, updated_at, tags, folder_id) VALUES (?,?,?,?,?,?,?,?,?,1)")) {
                        for (Object[] d : docsBase) {
                            pd.setLong(1, (Long) d[0]);
                            pd.setString(2, (String) d[1]);
                            pd.setString(3, (String) d[2]);
                            pd.setString(4, (String) d[3]);
                            pd.setString(5, (String) d[4]);
                            pd.setString(6, (String) d[6]);
                            pd.setString(7, (String) d[7]);
                            pd.setInt(8, (Integer) d[8]);
                            pd.setString(9, (String) d[9]);
                            pd.addBatch();
                        }
                        pd.executeBatch();
                    }
                    int baseN = chunksBase.size();
                    Random rng = new Random(42);
                    try (PreparedStatement pch = pc.prepareStatement(
                            "INSERT INTO chunk (id, chunk_key, content, embed_text, chunk_vector, chunk_index, start_char, end_char, section_path, document_id) VALUES (?,?,?,?,?::public.vector(768),?,?,?,?,?)")) {
                        for (int idx = 0; idx < targetChunks; idx++) {
                            Object[] b = chunksBase.get(idx % baseN);
                            long cid = idx + 1L;
                            String ckey = idx < baseN ? (String) b[1] : ("dist:" + idx);
                            String vecStr = (String) b[4];
                            if (idx >= baseN) {
                                // Perturb & renormalize distractor vector so ANN graph is non-degenerate across 100K points
                                float[] fv = VectorCodec.parse("vec:" + vecStr);
                                double normSq = 0.0;
                                int step = 1 + (idx % 7);
                                for (int j = 0; j < fv.length; j += step) {
                                    fv[j] += (float) ((rng.nextDouble() - 0.5) * 0.18);
                                }
                                for (float x : fv) normSq += (double) x * x;
                                float inv = (float) (1.0 / Math.sqrt(Math.max(1e-12, normSq)));
                                for (int j = 0; j < fv.length; j++) fv[j] *= inv;
                                vecStr = VectorCodec.brackets(fv);
                            }
                            pch.setLong(1, cid);
                            pch.setString(2, ckey);
                            pch.setString(3, idx < baseN ? (String) b[2] : ("[Distractor " + idx + "] " + b[2]));
                            pch.setString(4, (String) b[3]);
                            pch.setString(5, vecStr);
                            pch.setInt(6, (Integer) b[5]);
                            pch.setInt(7, (Integer) b[6]);
                            pch.setInt(8, (Integer) b[7]);
                            pch.setString(9, (String) b[8]);
                            pch.setLong(10, (Long) b[9]);
                            pch.addBatch();
                            if ((idx + 1) % 2000 == 0) pch.executeBatch();
                        }
                        pch.executeBatch();
                    }
                    pc.commit();
                    long tIdx0 = System.nanoTime();
                    try (Statement st = pc.createStatement()) {
                        st.execute("SET maintenance_work_mem = '512MB'");
                        st.execute("CREATE INDEX idx_chunk_vec_hnsw ON chunk USING hnsw (chunk_vector public.vector_cosine_ops) WITH (m = 16, ef_construction = 64)");
                        st.execute("CREATE INDEX idx_chunk_doc_fk ON chunk (document_id)");
                        st.execute("ANALYZE chunk");
                    }
                    pc.commit();
                    double hnswBuildSec = (System.nanoTime() - tIdx0) / 1e9;
                    double totalLoadSec = (System.nanoTime() - tBuild0) / 1e9;

                    // Warm up 5 queries
                    for (int w = 0; w < 5; w++) {
                        String qEsc = queries.get(w).replace("\\", "\\\\").replace("\"", "\\\"");
                        pgWorld.eval("chunks.nearest(c -> c.chunk_vector)(\"" + qEsc + "\").take(10).map(c -> c.chunk_key).to_list()");
                    }

                    List<Double> pgNearestMs = new ArrayList<>();
                    List<Double> pgHybridMs = new ArrayList<>();
                    double r5Sum = 0.0;
                    for (int qi = 0; qi < queries.size(); qi++) {
                        String q = queries.get(qi);
                        embedder.embed(q); // isolate DB+VirtualSet latency from HTTP embedding
                        String qEsc = q.replace("\\", "\\\\").replace("\"", "\\\"");
                        long s0 = System.nanoTime();
                        Object raw = pgWorld.eval("chunks.nearest(c -> c.chunk_vector)(\"" + qEsc + "\").take(10).map(c -> c.chunk_key).to_list()").toJava();
                        pgNearestMs.add((System.nanoTime() - s0) / 1e6);

                        List<Integer> preds = new ArrayList<>();
                        if (raw instanceof List<?> lst) {
                            for (Object o : lst) {
                                String ks = String.valueOf(o);
                                if (ks.startsWith("p:")) preds.add(Integer.parseInt(ks.substring(2)));
                                else if (ks.startsWith("dist:")) preds.add(-1);
                            }
                        }
                        Set<Integer> g = golds.get(qi);
                        int hit = 0;
                        for (int p : preds.subList(0, Math.min(5, preds.size()))) if (g.contains(p)) hit++;
                        r5Sum += g.isEmpty() ? 1.0 : ((double) hit / g.size());

                        long s1 = System.nanoTime();
                        pgWorld.eval("let zc = chunks.take(0); zc.blend(chunks.nearest(c -> c.chunk_vector)(\"" + qEsc + "\").take(150))(0.75).blend(chunks.fts(c -> [c.section_path, c.content])(\"" + qEsc + "\").take(150))(0.25).take(10).map(c -> c.chunk_key).to_list()").toJava();
                        pgHybridMs.add((System.nanoTime() - s1) / 1e6);
                    }

                    // Also measure uncached SQLite brute-force cosine scan at the exact same scale!
                    Path tmpSqlite = Files.createTempFile("sqlite_scale_" + targetChunks + "_", ".db");
                    List<Double> sqNearestMs = new ArrayList<>();
                    double sqColdMs = 0.0;
                    try (SQLiteRepository sqRepo = new SQLiteRepository("jdbc:sqlite:" + tmpSqlite)) {
                        OntologyWorld sqWorld = OntologyWorld.builder()
                                .definitions(defs)
                                .repository(sqRepo)
                                .eventBus(new InMemoryEventBus())
                                .textEmbedder(embedder)
                                .build();
                        try (Connection sc2 = DriverManager.getConnection("jdbc:sqlite:" + tmpSqlite)) {
                            sc2.setAutoCommit(false);
                            try (PreparedStatement pch = sc2.prepareStatement(
                                    "INSERT INTO chunk (id, chunk_key, content, embed_text, chunk_vector, chunk_index, start_char, end_char, section_path, document_id) VALUES (?,?,?,?,?,?,?,?,?,?)")) {
                                for (int idx = 0; idx < targetChunks; idx++) {
                                    Object[] b = chunksBase.get(idx % baseN);
                                    pch.setLong(1, idx + 1L);
                                    pch.setString(2, idx < baseN ? (String) b[1] : ("dist:" + idx));
                                    pch.setString(3, (String) b[2]);
                                    pch.setString(4, (String) b[3]);
                                    pch.setString(5, "vec:" + b[4]);
                                    pch.setInt(6, (Integer) b[5]);
                                    pch.setInt(7, (Integer) b[6]);
                                    pch.setInt(8, (Integer) b[7]);
                                    pch.setString(9, (String) b[8]);
                                    pch.setLong(10, (Long) b[9]);
                                    pch.addBatch();
                                    if ((idx + 1) % 4000 == 0) pch.executeBatch();
                                }
                                pch.executeBatch();
                            }
                            sc2.commit();
                        }
                        int sqTrials = targetChunks >= 100000 ? 16 : 31;
                        for (int qi = 0; qi < sqTrials; qi++) {
                            String qEsc = queries.get(qi).replace("\\", "\\\\").replace("\"", "\\\"");
                            long s0 = System.nanoTime();
                            sqWorld.eval("chunks.nearest(c -> c.chunk_vector)(\"" + qEsc + "\").take(10).map(c -> c.chunk_key).to_list()").toJava();
                            double dtMs = (System.nanoTime() - s0) / 1e6;
                            if (qi == 0) sqColdMs = dtMs;
                            else sqNearestMs.add(dtMs);
                        }
                    } finally {
                        Files.deleteIfExists(tmpSqlite);
                    }

                    Collections.sort(pgNearestMs);
                    Collections.sort(pgHybridMs);
                    Collections.sort(sqNearestMs);

                    Map<String, Object> sr = new LinkedHashMap<>();
                    sr.put("chunks", targetChunks);
                    sr.put("pg_hnsw_index_build_s", Math.round(hnswBuildSec * 100.0) / 100.0);
                    sr.put("pg_total_load_s", Math.round(totalLoadSec * 100.0) / 100.0);
                    sr.put("pg_hnsw_nearest_p50_ms", Math.round(pgNearestMs.get(pgNearestMs.size() / 2) * 100.0) / 100.0);
                    sr.put("pg_hnsw_nearest_p95_ms", Math.round(pgNearestMs.get((int) (pgNearestMs.size() * 0.95)) * 100.0) / 100.0);
                    sr.put("pg_hnsw_hybrid_p50_ms", Math.round(pgHybridMs.get(pgHybridMs.size() / 2) * 100.0) / 100.0);
                    sr.put("sqlite_cold_matrix_load_ms", Math.round(sqColdMs * 100.0) / 100.0);
                    sr.put("sqlite_scan_nearest_p50_ms", Math.round(sqNearestMs.get(sqNearestMs.size() / 2) * 100.0) / 100.0);
                    sr.put("sqlite_scan_nearest_p95_ms", Math.round(sqNearestMs.get((int) (sqNearestMs.size() * 0.95)) * 100.0) / 100.0);
                    sr.put("pg_hnsw_musique_r5_pct", Math.round((r5Sum / queries.size()) * 10000.0) / 100.0);
                    scaleResults.put(String.valueOf(targetChunks), sr);
                    System.out.println("[PG-SCALE " + targetChunks + "] " + JSON.writeValueAsString(sr));
                }
            } finally {
                try (Connection admin = DriverManager.getConnection(pgUrl, props);
                     Statement st = admin.createStatement()) {
                    st.execute("DROP SCHEMA IF EXISTS " + schema + " CASCADE");
                }
            }
        }
        report.put("scales", scaleResults);
        Files.writeString(outJson, JSON.writerWithDefaultPrettyPrinter().writeValueAsString(report));
    }
}
"""


def run_phase_e4_scale_and_bge(wiki_meta: dict) -> dict:
    out_file = BASE_DIR / "live_ccfa_e4_pgvector_scale_100k.json"
    if out_file.exists():
        cached = json.loads(out_file.read_text(encoding="utf-8"))
        if cached.get("complete"):
            print("[E4-CACHE]", cached, flush=True)
            return cached

    bge_cache = BASE_DIR / "live_ccfa_bge_stats.json"
    if bge_cache.exists():
        bge_stats = json.loads(bge_cache.read_text(encoding="utf-8"))
        print("[E4-BGE-CACHE]", bge_stats, flush=True)
    else:
        print("[E4] Measuring live BAAI/bge-base-en-v1.5 passage-embedding throughput...", flush=True)
        corpus = load_json_any(str(BASE_DIR / "musique_corpus_11656.json.gz"))
        sample_texts = [
            f"{(c.get('title') or '').strip()}: {(c.get('text') or c.get('paragraph_text') or '').strip()}"[:900]
            for c in corpus[:256]
        ]
        wb = json.dumps({"model": "BAAI/bge-base-en-v1.5", "input": sample_texts[:32]}).encode("utf-8")
        urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8119/v1/embeddings", data=wb, headers={"Content-Type": "application/json"}), timeout=60).read()
        t0 = time.time()
        for st in range(0, len(sample_texts), 32):
            b = json.dumps({"model": "BAAI/bge-base-en-v1.5", "input": sample_texts[st : st + 32]}).encode("utf-8")
            req = urllib.request.Request("http://127.0.0.1:8119/v1/embeddings", data=b, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                r.read()
        dt = time.time() - t0
        passages_per_sec = round(len(sample_texts) / dt, 2)
        bge_stats = {
            "sampled_passages": len(sample_texts),
            "elapsed_s": round(dt, 2),
            "passages_per_sec": passages_per_sec,
            "est_embed_time_s": {
                "2wiki_6119": round(6119 / passages_per_sec, 1),
                "multihop_6660": round(6660 / passages_per_sec, 1),
                "hotpot_9811": round(9811 / passages_per_sec, 1),
                "musique_11656": round(11656 / passages_per_sec, 1),
                "scale_100k": round(100000 / passages_per_sec, 1),
            },
        }
        bge_cache.write_text(json.dumps(bge_stats, indent=2), encoding="utf-8")
        print("[E4-BGE]", bge_stats, flush=True)

    # Prepare queries+gold JSON and temporary PostgreSQL database via local postgres superuser
    q50 = [
        {"question": wiki_meta["musique"]["qs"][i]["question"], "gold": sorted(wiki_meta["musique"]["golds"][i])}
        for i in range(50)
    ]
    q50_path = BASE_DIR / "tmp_q50_pgscale.json"
    q50_path.write_text(json.dumps(q50), encoding="utf-8")
    java_path = BASE_DIR / "PgVectorScaleBench.java"
    java_path.write_text(PG_BENCH_JAVA, encoding="utf-8")

    # Ensure disposable bench user/db exists on local Postgres
    subprocess.run(
        [
            "su", "-", "postgres", "-c",
            "psql -v ON_ERROR_STOP=0 -c \"CREATE USER entitir_bench WITH PASSWORD 'entitir_bench_pw' SUPERUSER;\" "
            "-c \"CREATE DATABASE entitir_bench_db OWNER entitir_bench;\" "
            "-c \"\\c entitir_bench_db\" -c \"CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;\"",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    cp = (
        f"{BASE_DIR}:"
        f"{BASE_DIR}/entitir-unpacked/BOOT-INF/classes:"
        f"{BASE_DIR}/entitir-unpacked/BOOT-INF/lib/*"
    )
    subprocess.run([JAVAC_BIN, "-cp", cp, str(java_path)], check=True, timeout=60)

    worlds_root = Path(os.environ.get("ENTITIR_WORLDS_DIR", f"{BASE_DIR}/all-worlds"))
    spine_path = Path(os.environ.get("MUSIQUE_SPINE_JSON", str(worlds_root / "musique-subject-v5/snapshot.json")))
    sqlite_db = Path(os.environ.get("MUSIQUE_SQLITE_DB", str(worlds_root / "musique-subject-v5/data.db")))

    raw_pg_out = BASE_DIR / "tmp_pg_scale_raw.json"
    try:
        subprocess.run(
            [
                JAVA_BIN,
                "-Xms512m",
                "-Xmx3072m",
                "-cp",
                cp,
                "PgVectorScaleBench",
                "jdbc:postgresql://127.0.0.1:5432/entitir_bench_db",
                "entitir_bench",
                "entitir_bench_pw",
                str(spine_path),
                str(sqlite_db),
                str(q50_path),
                str(raw_pg_out),
            ],
            check=True,
            timeout=900,
        )
        pg_res = json.loads(raw_pg_out.read_text(encoding="utf-8"))
    finally:
        subprocess.run(
            [
                "su", "-", "postgres", "-c",
                "psql -v ON_ERROR_STOP=0 -c \"DROP DATABASE IF EXISTS entitir_bench_db;\" "
                "-c \"DROP USER IF EXISTS entitir_bench;\"",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )

    # Also measure 100K-chunk FastReadOnlySQLiteRepository latency? Already have SQLite scan + PG HNSW!
    out = {"bge_embedding_throughput": bge_stats, "pgvector_vs_sqlite_scale": pg_res["scales"], "complete": True}
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    update_master("e4_scale_and_pgvector", out)
    return out


# ==============================================================================
# E2: FULL N = 2,255 MULTIHOP-RAG + PROPOSITION 1 PARENT-BOOSTED TREE + HEAVY 300
# ==============================================================================
def score_multihop_tuples(samples: list[dict], all_tups: list[list]) -> dict:
    recs = []
    for s, tups in zip(samples, all_tups):
        evs = s.get("evidence_list") or []
        gdocs = list(dict.fromkeys((ev.get("title") or "").strip().lower() for ev in evs if ev.get("title")))
        gevs = [((ev.get("title") or "").strip().lower(), strip_ws(ev.get("fact", ""))) for ev in evs]
        ret_docs4 = {str(t[1]).strip().lower() for t in tups[:4] if len(t) >= 2}
        ret_docs10 = {str(t[1]).strip().lower() for t in tups[:10] if len(t) >= 2}
        dh4 = 1.0 if (gdocs and any(gd in ret_docs4 for gd in gdocs)) else 0.0
        dh10 = 1.0 if (gdocs and any(gd in ret_docs10 for gd in gdocs)) else 0.0
        ad4 = 1.0 if (gdocs and all(gd in ret_docs4 for gd in gdocs)) else 0.0
        ad10 = 1.0 if (gdocs and all(gd in ret_docs10 for gd in gdocs)) else 0.0

        # Distinct source documents represented in Top-4 (measures sibling-chunk monopolization directly!)
        uniq_docs_top4 = len({str(t[1]).strip().lower() for t in tups[:4] if len(t) >= 2 and str(t[1]).strip()})

        sh4 = sh10 = rh4 = rh10 = 0.0
        matched = set()
        ap_num = 0
        ap_sum = 0.0
        seen_rel = False
        for rank, t in enumerate(tups[:10], 1):
            if len(t) < 3:
                continue
            cdoc = str(t[1]).strip().lower()
            cws = strip_ws(str(t[2]))
            rank_hit = False
            for ei, (gd, gf) in enumerate(gevs):
                if cdoc == gd and gf:
                    if gf[:45] in cws or cws[:45] in gf:
                        rh10 = 1.0
                        if rank <= 4:
                            rh4 = 1.0
                    if gf in cws:
                        sh10 = 1.0
                        if rank <= 4:
                            sh4 = 1.0
                        rank_hit = True
                    if gf in cws or gf[:60] in cws:
                        matched.add(ei)
            if rank_hit:
                ap_num += 1
                ap_sum += ap_num / rank
                seen_rel = True
        map10 = (ap_sum / max(1, len(gevs))) if seen_rel else 0.0
        af10 = 1.0 if (gevs and len(matched) == len(gevs)) else 0.0
        recs.append({
            "qtype": s.get("question_type", ""),
            "doc_hits_4": dh4,
            "doc_hits_10": dh10,
            "hits_4": rh4,
            "hits_10": rh10,
            "sf4": sh4,
            "sf10": sh10,
            "ad4": ad4,
            "ad10": ad10,
            "af10": af10,
            "map10": round(map10, 4),
            "uniq_docs_top4": uniq_docs_top4,
        })

    def agg(sub: list[dict]) -> dict:
        n = len(sub)
        return {
            "count": n,
            "doc_hits_4": round(sum(r["doc_hits_4"] for r in sub) / n * 100.0, 2),
            "doc_hits_10": round(sum(r["doc_hits_10"] for r in sub) / n * 100.0, 2),
            "hits_4": round(sum(r["hits_4"] for r in sub) / n * 100.0, 2),
            "hits_10": round(sum(r["hits_10"] for r in sub) / n * 100.0, 2),
            "strict_fact_4": round(sum(r["sf4"] for r in sub) / n * 100.0, 2),
            "strict_fact_10": round(sum(r["sf10"] for r in sub) / n * 100.0, 2),
            "all_docs_4": round(sum(r["ad4"] for r in sub) / n * 100.0, 2),
            "all_docs_10": round(sum(r["ad10"] for r in sub) / n * 100.0, 2),
            "all_facts_10": round(sum(r["af10"] for r in sub) / n * 100.0, 2),
            "map_10": round(sum(r["map10"] for r in sub) / n * 100.0, 2),
            "avg_uniq_docs_top4": round(sum(r["uniq_docs_top4"] for r in sub) / n, 3),
        }

    by_type = {qt: agg([r for r in recs if r["qtype"] == qt]) for qt in sorted({r["qtype"] for r in recs})}
    res = agg(recs)
    res["by_type"] = by_type
    return res


def run_phase_e2_multihop_2255(ports: list[int]) -> dict:
    out_file = BASE_DIR / "live_ccfa_e2_multihop_2255.json"
    if out_file.exists():
        cached = json.loads(out_file.read_text(encoding="utf-8"))
        lm = cached.get("variants", {}).get("light_mode", {})
        hrd = cached.get("variants", {}).get("hybrid_rerank_diversify", {})
        if (
            cached.get("complete")
            and lm.get("count") == 2255
            and hrd.get("count") == 2255
            and "light_full" not in cached.get("variants", {})
        ):
            print("[E2-CACHE]", list(cached["variants"].keys()), flush=True)
            return cached

    mh_file = BASE_DIR / "MultiHopRAG_2255.json.gz"
    if not mh_file.exists():
        mh_file = BASE_DIR / "MultiHopRAG.json.gz"
    mh_all = load_json_any(str(mh_file))
    # Filter to answerable multi-hop queries (2,255 standard answerable set)
    samples = [s for s in mh_all if (s.get("question_type") or "") != "null_query" and (s.get("evidence_list") or [])]
    print(f"[E2] Loaded {len(samples)} answerable MultiHop-RAG queries", flush=True)

    proj = ".map(c -> [c.chunk_key, c.document().title, c.content]).to_list()"
    light_rerank_mh = light_rerank_body(10, 1.00).replace(".map(c -> c.chunk_key).to_list()", proj)

    variants = [
        ("flat_dense", 24, f"chunks.nearest(c -> c.chunk_vector)(q).take(10){proj}"),
        (
            "parent_tree_a35",
            20,
            "let zc = chunks.take(0); "
            "let p_doc = chunks.gather(documents.nearest(d -> d.summary_vector)(q).take(80))(c -> c.document_id)(0.0); "
            f"zc.blend(chunks.nearest(c -> c.chunk_vector)(q))(0.65).blend(p_doc)(0.35).take(10){proj}",
        ),
        (
            "parent_tree_a50",
            20,
            "let zc = chunks.take(0); "
            "let p_doc = chunks.gather(documents.nearest(d -> d.summary_vector)(q).take(80))(c -> c.document_id)(0.0); "
            f"zc.blend(chunks.nearest(c -> c.chunk_vector)(q))(0.50).blend(p_doc)(0.50).take(10){proj}",
        ),
        (
            "hybrid",
            24,
            "let zc = chunks.take(0); "
            "zc.blend(chunks.nearest(c -> c.chunk_vector)(q))(0.75)"
            f".blend(chunks.fts(c -> [c.section_path, c.content])(q))(0.25).take(10){proj}",
        ),
        (
            "hybrid_rerank_diversify",
            5,
            "let zc = chunks.take(0); "
            "let s_vec = chunks.nearest(c -> c.chunk_vector)(q); "
            "let s_lex = chunks.fts(c -> [c.section_path, c.content])(q); "
            "zc.blend(s_vec)(0.75).blend(s_lex)(0.25).take(32)"
            "  .mmr(c -> c.chunk_vector)(c -> [c.section_path, c.content])(c -> c.document_id)(q).take(14)"
            "  .rerank(c -> [c.section_path, c.content])(q)(0.50)(-1.00)"
            f"  .diversify(c -> c.document_id)(0.12).take(10){proj}",
        ),
        ("light_no_rerank", 12, light_no_rerank_body(10, proj)),
        ("light_mode", 3, light_rerank_mh),
    ]

    # Seed `light_mode` from existing 300-query run matched by exact query text
    seed_by_query = {}
    mh300_path = BASE_DIR / "live_pure_light_multihop_300.json"
    if mh300_path.exists():
        mh300 = json.loads(mh300_path.read_text(encoding="utf-8"))
        for r in mh300.get("per_query", []):
            oi = r.get("orig_idx")
            tups = r.get("tuples")
            if oi is not None and 0 <= oi < len(mh_all) and tups and len(tups) >= 10:
                seed_by_query[mh_all[oi]["query"]] = tups

    out = {"count": len(samples), "variants": {}}
    for vname, bs, body_expr in variants:
        ckpt_name = "light_full" if vname == "light_mode" else vname
        ckpt = BASE_DIR / f"ckpt_ccfa_mh2255_{ckpt_name}.jsonl"
        tups_by_i = {}
        if vname == "light_mode" and seed_by_query:
            for idx_s, s_item in enumerate(samples):
                if s_item["query"] in seed_by_query:
                    tups_by_i[idx_s] = seed_by_query[s_item["query"]]
        if ckpt.exists():
            for ln in ckpt.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("tups") is not None:
                        tups_by_i[r["idx"]] = r["tups"]

        todo = [i for i in range(len(samples)) if i not in tups_by_i]
        print(f"[E2 {vname}] {len(tups_by_i)}/{len(samples)} ready, {len(todo)} todo (bs={bs})", flush=True)
        t0 = time.time()
        if todo:
            q_batches = queue.Queue()
            for st in range(0, len(todo), bs):
                q_batches.put(todo[st : st + bs])
            fp_lock = threading.Lock()
            done_cnt = [0]

            def mh_worker(wi: int):
                port = ports[wi % len(ports)]
                while True:
                    try:
                        batch = q_batches.get_nowait()
                    except queue.Empty:
                        return
                    q_arr = "[" + ", ".join(f'"{esc_outline_str(samples[i]["query"])}"' for i in batch) + "]"
                    expr = f"{q_arr}.map(q -> {{ {body_expr} }})"
                    for att in range(3):
                        try:
                            resp = call_eval_port(port, "multihop-subject-v4", expr, timeout=900.0)
                            raw_rows = resp.get("rows", [])
                            if len(raw_rows) == len(batch):
                                parsed_b = []
                                for rr in raw_rows:
                                    v = rr.get("value", rr) if isinstance(rr, dict) else rr
                                    parsed_b.append([x.get("value", x) if isinstance(x, dict) else x for x in v])
                            else:
                                parsed_b = parse_batch_lists(resp, len(batch))
                            break
                        except Exception:
                            if att == 2:
                                raise
                            time.sleep(2.0 * (att + 1))
                    with fp_lock:
                        with open(ckpt, "a", encoding="utf-8") as fp:
                            for i, tups in zip(batch, parsed_b):
                                tups_by_i[i] = tups
                                fp.write(json.dumps({"idx": i, "tups": tups}) + "\n")
                        done_cnt[0] += len(batch)
                        if done_cnt[0] % max(bs * 10, 30) == 0 or done_cnt[0] >= len(todo):
                            print(f"  [E2 {vname}] +{done_cnt[0]}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)

            nw = len(ports) if vname == "light_mode" else max(1, len(ports) * (2 if bs <= 8 else 1))
            with concurrent.futures.ThreadPoolExecutor(max_workers=nw) as ex:
                futs = [ex.submit(mh_worker, wi) for wi in range(nw)]
                for f in futs:
                    f.result()

        ordered_tups = [tups_by_i[i] for i in range(len(samples))]
        scored = score_multihop_tuples(samples, ordered_tups)
        out["variants"][vname] = scored
        print(f"[E2-DONE {vname}] SF@4={scored['strict_fact_4']}% Hits@4={scored['hits_4']}% AD@10={scored['all_docs_10']}% UniqDoc4={scored['avg_uniq_docs_top4']}", flush=True)
        update_master("e2_multihop_2255", out)

    out["complete"] = True
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    update_master("e2_multihop_2255", out)
    return out


# ==============================================================================
# E3 + E2-HEAVY: SAME-LLM ITERATIVE FLAT/HYBRID AGENT CONTROL + GCP COMPILE AUDIT
#                + MULTIHOP-RAG 300 HEAVY MODE
# ==============================================================================
def load_llm_credentials() -> tuple[str, str, str]:
    req = urllib.request.Request("http://127.0.0.1:8113/api/llm-config")
    with urllib.request.urlopen(req, timeout=15) as r:
        cfg = json.loads(r.read().decode("utf-8"))
    model = cfg.get("model") or "deepseek-v4.1-flash-1017"
    base = (cfg.get("base_url") or "https://api.tokenfab.cn/v1").rstrip("/")
    chat_url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    api_key = ""
    for line in Path("/ones/world-one.env").read_text(encoding="utf-8").splitlines():
        t = line.strip()
        if t.startswith("TOKENFAB_API_KEY="):
            api_key = t.split("=", 1)[1].strip().strip('"').strip("'")
            break
    if not api_key:
        raise RuntimeError("Missing TOKENFAB_API_KEY in /ones/world-one.env")
    return chat_url, model, api_key


def call_llm_json(
    chat_url: str,
    model: str,
    api_key: str,
    sys_prompt: str,
    usr_prompt: str,
    enable_thinking: bool = False,
    return_reasoning_tokens: bool = False,
):
    payload: dict = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 8192 if enable_thinking else 2048,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": usr_prompt},
        ],
    }
    if not enable_thinking:
        payload["thinking"] = {"type": "disabled"}
    for att in range(4):
        try:
            b = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                chat_url,
                data=b,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(req, timeout=180 if enable_thinking else 120) as r:
                tree = json.loads(r.read().decode("utf-8"))
            usage = tree.get("usage", {})
            tok = int(usage.get("total_tokens", 0))
            rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
            txt = tree["choices"][0]["message"]["content"] or ""
            if txt.strip():
                return (txt, tok, rtok) if return_reasoning_tokens else (txt, tok)
        except Exception:
            time.sleep(2.0 * (att + 1))
    raise RuntimeError("LLM call failed after 4 retries")


FLAT_AGENT_SYS = """You are an iterative multi-hop retrieval agent operating over a FLAT chunk collection `chunks` (NO ontology graph, NO Subject/SubjectMention/Document/Folder links).
Available VirtualSet operators on `chunks` (each preserves `chunks` type `~this` until `.map(...)`):
- `chunks.nearest(c -> c.chunk_vector)("query")`
- `chunks.fts(c -> [c.section_path, c.content])("query")`
- `chunks.nearest_residual(c -> c.chunk_vector)("query")(seedSet)`
- `chunks.fts_residual(c -> [c.section_path, c.content])("query")(seedSet)`
- `a.blend(b)(weight)`, `a.union(b)`, `a.except(b)`, `a.filter(c -> ...)`, `a.take(k)`
- `a.rerank(c -> [c.section_path, c.content])("query")(0.40)(-1.00)`
- Terminal projection (MUST end every expression): `.take(8).map(c -> [c.chunk_key, c.section_path, c.content]).to_list()`

Forbidden collections/edges (do NOT use): `subjects`, `subjectMentions`, `subject_mentions`, `documents`, `documentLinks`, `outgoing_doc_links`, `incoming_doc_links`, `folders`.

At each round (up to 5 rounds), output ONLY a JSON object:
{
  "expressions": ["<1 or 2 valid Outline expressions ending in .map(c -> [c.chunk_key, c.section_path, c.content]).to_list()>"],
  "selected_chunk_keys": ["p:...", ...],
  "answer": "<concise exact answer span once sufficient evidence is found, or empty string>",
  "done": false
}
Set `"done": true` once all multi-hop facts are verified in the observed chunks."""

BANNED_ONTOLOGY_RE = re.compile(
    r"\b(subjects|subjectMentions|documents|documentLinks|folders|folderLinks)\b|\.(subject_mentions|outgoing_doc_links|incoming_doc_links|document)\s*\("
)


def extract_json_obj(txt: str) -> dict:
    m = re.search(r"\{[\s\S]*\}", txt or "")
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def run_phase_e3_same_llm_flat_agent(wiki_meta: dict, port: int, enable_thinking: bool = False) -> dict:
    suffix = "_thinking" if enable_thinking else ""
    master_key = f"e3_same_llm_flat_agent{suffix}_300"
    out_file = BASE_DIR / f"live_ccfa_{master_key}.json"
    if out_file.exists():
        cached = json.loads(out_file.read_text(encoding="utf-8"))
        if cached.get("complete") and cached.get("full_passage_untruncated"):
            print(f"[E3{suffix.upper()}-CACHE]", cached["macro"], flush=True)
            return cached

    chat_url, model, api_key = load_llm_credentials()
    target_n = 100
    res_all = {
        "model": model,
        "thinking_enabled": enable_thinking,
        "per_dataset_n": target_n,
        "full_passage_untruncated": True,
        "summaries": {},
        "gcp_compile_stats": {},
        "per_query": {},
    }

    for ds in ("musique", "2wiki", "hotpot"):
        wid = wiki_meta[ds]["wid"]
        qs = wiki_meta[ds]["qs"][:target_n]
        golds = wiki_meta[ds]["golds"][:target_n]
        idx2passage = wiki_meta[ds]["idx2passage"]
        ckpt = BASE_DIR / f"ckpt_ccfa_e3_flat_agent_fulltext{suffix}_{ds}_{target_n}.jsonl"
        recs = {}
        if ckpt.exists():
            for ln in ckpt.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if "pred" in r and "reader_f1" in r:
                        recs[r["idx"]] = r

        todo = [i for i in range(target_n) if i not in recs]
        print(f"[E3 FlatAgent FullText{suffix} {ds}] {len(recs)}/{target_n} ready, {len(todo)} todo", flush=True)
        if todo:
            q_idx = queue.Queue()
            for i in todo:
                q_idx.put(i)
            fp_lock = threading.Lock()
            done_c = [0]
            t_ds = time.time()

            def agent_worker():
                while True:
                    try:
                        idx = q_idx.get_nowait()
                    except queue.Empty:
                        return
                    s = qs[idx]
                    q = s["question"]
                    obs_log = []
                    seen_keys = []
                    seen_set = set()
                    sel_keys = []
                    ans = ""
                    tot_tok = 0
                    tot_rtok = 0
                    total_exprs = 0
                    raw_compile_ok = 0
                    compile_errs = 0
                    repaired_after_err = 0
                    had_err_prev_round = False
                    rounds_used = 0

                    for r in range(1, 6):
                        rounds_used = r
                        usr = f"Question: {q}\nRound: {r}/5\nObservations so far:\n" + ("\n".join(obs_log[-8:]) if obs_log else "(none yet)")
                        raw_llm, tok, rtok = call_llm_json(
                            chat_url,
                            model,
                            api_key,
                            FLAT_AGENT_SYS,
                            usr,
                            enable_thinking=enable_thinking,
                            return_reasoning_tokens=True,
                        )
                        tot_tok += tok
                        tot_rtok += rtok
                        parsed = extract_json_obj(raw_llm)
                        if parsed.get("selected_chunk_keys"):
                            sel_keys = [str(k) for k in parsed["selected_chunk_keys"] if str(k).startswith("p:")]
                        if parsed.get("answer"):
                            ans = str(parsed["answer"]).strip()
                        exprs = [str(x).strip() for x in (parsed.get("expressions") or []) if str(x).strip()][:2]
                        if not exprs and parsed.get("done") and seen_keys:
                            break
                        round_ok = False
                        for ex_str in exprs:
                            total_exprs += 1
                            if BANNED_ONTOLOGY_RE.search(ex_str):
                                compile_errs += 1
                                obs_log.append(f"[CompileError] Forbidden ontology symbol in `{ex_str[:90]}`; use ONLY `chunks` collection.")
                                had_err_prev_round = True
                                continue
                            try:
                                resp = call_eval_port(port, wid, ex_str, timeout=180.0)
                                is_err = bool(resp.get("error")) or str(resp.get("kind", "")).lower() == "error" or resp.get("ok") is False
                                if is_err:
                                    compile_errs += 1
                                    err_msg = str(resp.get("error") or resp.get("message") or resp)[:260]
                                    obs_log.append(f"[GCP Type/Eval Error] {err_msg}")
                                    had_err_prev_round = True
                                else:
                                    raw_compile_ok += 1
                                    round_ok = True
                                    rows = resp.get("rows") or extract_raw_value(resp) or []
                                    snippets = []
                                    if isinstance(rows, list):
                                        for rr in rows[:8]:
                                            v = rr.get("value", rr) if isinstance(rr, dict) else rr
                                            if isinstance(v, list) and len(v) >= 3:
                                                vals = [x.get("value", x) if isinstance(x, dict) else x for x in v]
                                                ck = str(vals[0])
                                                if ck.startswith("p:") and ck not in seen_set:
                                                    seen_set.add(ck)
                                                    seen_keys.append(ck)
                                                # Full untruncated passage body (no character cap) for strict parity with Heavy Mode
                                                snippets.append(f"{ck} [{vals[1]}]: {str(vals[2])}")
                                    obs_log.append(f"[Round {r} OK] " + ("\n---\n".join(snippets[:6]) if snippets else "(0 rows)"))
                            except Exception as e:
                                compile_errs += 1
                                obs_log.append(f"[EvalError] {str(e)[:180]}")
                                had_err_prev_round = True
                        if round_ok and had_err_prev_round:
                            repaired_after_err += 1
                            had_err_prev_round = False
                        if parsed.get("done") and seen_keys:
                            break

                    final_keys = []
                    for k in sel_keys + seen_keys:
                        if k.startswith("p:") and k not in final_keys:
                            final_keys.append(k)
                    pred = [int(k.split(":")[1]) for k in final_keys[:10] if ":" in k and k.split(":")[1].isdigit()]
                    top5_passages = [idx2passage[cid] for cid in pred[:5] if cid in idx2passage]
                    r_ans, r_tok = call_single_turn_reader(chat_url, model, api_key, q, top5_passages)
                    r_em, r_f1 = best_em_f1(r_ans, s)
                    g = golds[idx]
                    r2 = len(g & set(pred[:2])) / len(g) if g else 1.0
                    r5 = len(g & set(pred[:5])) / len(g) if g else 1.0
                    r10 = len(g & set(pred[:10])) / len(g) if g else 1.0
                    ag5 = 1.0 if g.issubset(set(pred[:5])) else 0.0
                    em, f1 = best_em_f1(ans, s)
                    row = {
                        "idx": idx,
                        "pred": pred,
                        "pred_ans": ans,
                        "reader_ans": r_ans,
                        "r2": round(r2, 4),
                        "r5": round(r5, 4),
                        "r10": round(r10, 4),
                        "ag5": ag5,
                        "em": em,
                        "f1": round(f1, 4),
                        "reader_em": r_em,
                        "reader_f1": round(r_f1, 4),
                        "rounds": rounds_used,
                        "tokens": tot_tok,
                        "reasoning_tokens": tot_rtok,
                        "reader_tokens": r_tok,
                        "total_exprs": total_exprs,
                        "raw_compile_ok": raw_compile_ok,
                        "compile_errs": compile_errs,
                        "repaired_after_err": repaired_after_err,
                    }
                    with fp_lock:
                        recs[idx] = row
                        with open(ckpt, "a", encoding="utf-8") as fp:
                            fp.write(json.dumps(row) + "\n")
                        done_c[0] += 1
                        if done_c[0] % 10 == 0 or done_c[0] >= len(todo):
                            print(f"  [E3{suffix} {ds}] +{done_c[0]}/{len(todo)} ({time.time()-t_ds:.1f}s)", flush=True)

            nw_e3 = 18 if enable_thinking else 10
            with concurrent.futures.ThreadPoolExecutor(max_workers=nw_e3) as ex:
                futs = [ex.submit(agent_worker) for _ in range(nw_e3)]
                for f in futs:
                    f.result()

        ordered = [recs[i] for i in range(target_n)]
        n = len(ordered)
        tot_e = sum(r["total_exprs"] for r in ordered)
        ok_e = sum(r["raw_compile_ok"] for r in ordered)
        err_e = sum(r["compile_errs"] for r in ordered)
        rep_e = sum(r["repaired_after_err"] for r in ordered)
        res_all["per_query"][ds] = ordered
        res_all["summaries"][ds] = {
            "count": n,
            "recall_2": round(sum(r["r2"] for r in ordered) / n * 100.0, 2),
            "recall_5": round(sum(r["r5"] for r in ordered) / n * 100.0, 2),
            "recall_10": round(sum(r["r10"] for r in ordered) / n * 100.0, 2),
            "all_gold_5": round(sum(r["ag5"] for r in ordered) / n * 100.0, 2),
            "em": round(sum(r["em"] for r in ordered) / n * 100.0, 2),
            "f1": round(sum(r["f1"] for r in ordered) / n * 100.0, 2),
            "reader_em": round(sum(r["reader_em"] for r in ordered) / n * 100.0, 2),
            "reader_f1": round(sum(r["reader_f1"] for r in ordered) / n * 100.0, 2),
            "avg_rounds": round(sum(r["rounds"] for r in ordered) / n, 2),
            "avg_tokens": round(sum(r["tokens"] for r in ordered) / n, 0),
            "avg_reasoning_tokens": round(sum(r.get("reasoning_tokens", 0) for r in ordered) / n, 0),
            "avg_reader_tokens": round(sum(r["reader_tokens"] for r in ordered) / n, 0),
        }
        res_all["gcp_compile_stats"][ds] = {
            "total_exprs": tot_e,
            "raw_compile_ok": ok_e,
            "raw_pass_pct": round(ok_e / max(1, tot_e) * 100.0, 2),
            "compile_errs": err_e,
            "repaired_after_err": rep_e,
        }

    # Compute exact paired Heavy Mode & Light Mode metrics on the SAME leading 100x3=300 queries!
    heavy_full = json.loads((BASE_DIR / "live_pure_heavy_1000.json").read_text(encoding="utf-8"))
    light_full = json.loads((BASE_DIR / "live_pure_light_3000.json").read_text(encoding="utf-8"))
    qa_light_full = json.loads((BASE_DIR / "live_pure_reader_qa_light_mode_3000.json").read_text(encoding="utf-8"))
    paired_heavy_300 = {}
    paired_light_300 = {}
    for ds in ("musique", "2wiki", "hotpot"):
        h_sub = [r for r in heavy_full["per_query"][ds] if r["idx"] < target_n]
        l_sub = [r for r in light_full["per_query"][ds] if r["idx"] < target_n]
        q_sub = [r for r in qa_light_full["per_query"][ds] if r["idx"] < target_n]
        paired_heavy_300[ds] = {
            "recall_5": round(sum(r["r5"] for r in h_sub) / len(h_sub) * 100.0, 2),
            "all_gold_5": round(sum(r["ag5"] for r in h_sub) / len(h_sub) * 100.0, 2),
            "em": round(sum(r["em"] for r in h_sub) / len(h_sub) * 100.0, 2),
            "f1": round(sum(r["f1"] for r in h_sub) / len(h_sub) * 100.0, 2),
        }
        paired_light_300[ds] = {
            "recall_5": round(sum(r["r5"] for r in l_sub) / len(l_sub) * 100.0, 2),
            "all_gold_5": round(sum(r["ag5"] for r in l_sub) / len(l_sub) * 100.0, 2),
            "em": round(sum(r["em"] for r in q_sub) / len(q_sub) * 100.0, 2),
            "f1": round(sum(r["f1"] for r in q_sub) / len(q_sub) * 100.0, 2),
        }

    res_all["macro"] = {
        k: round(sum(res_all["summaries"][ds][k] for ds in ("musique", "2wiki", "hotpot")) / 3.0, 2)
        for k in (
            "recall_2",
            "recall_5",
            "recall_10",
            "all_gold_5",
            "em",
            "f1",
            "reader_em",
            "reader_f1",
            "avg_rounds",
            "avg_tokens",
            "avg_reasoning_tokens",
            "avg_reader_tokens",
        )
    }
    res_all["paired_300_heavy_ontology"] = {
        "per_ds": paired_heavy_300,
        "macro_recall_5": round(sum(paired_heavy_300[d]["recall_5"] for d in ("musique", "2wiki", "hotpot")) / 3.0, 2),
        "macro_all_gold_5": round(sum(paired_heavy_300[d]["all_gold_5"] for d in ("musique", "2wiki", "hotpot")) / 3.0, 2),
        "macro_em": round(sum(paired_heavy_300[d]["em"] for d in ("musique", "2wiki", "hotpot")) / 3.0, 2),
        "macro_f1": round(sum(paired_heavy_300[d]["f1"] for d in ("musique", "2wiki", "hotpot")) / 3.0, 2),
    }
    res_all["paired_300_light_ontology"] = {
        "per_ds": paired_light_300,
        "macro_recall_5": round(sum(paired_light_300[d]["recall_5"] for d in ("musique", "2wiki", "hotpot")) / 3.0, 2),
        "macro_f1": round(sum(paired_light_300[d]["f1"] for d in ("musique", "2wiki", "hotpot")) / 3.0, 2),
    }
    # Bootstrap p-value: Heavy Ontology vs Same-LLM Iterative Flat/Hybrid Agent across all 300 queries!
    flat_r5_vec, heavy_r5_vec, flat_f1_vec, flat_rf1_vec, heavy_f1_vec = [], [], [], [], []
    for ds in ("musique", "2wiki", "hotpot"):
        h_map = {r["idx"]: r for r in heavy_full["per_query"][ds] if r["idx"] < target_n}
        for r in res_all["per_query"][ds]:
            hr = h_map[r["idx"]]
            flat_r5_vec.append(r["r5"])
            heavy_r5_vec.append(hr["r5"])
            flat_f1_vec.append(r["f1"])
            flat_rf1_vec.append(r["reader_f1"])
            heavy_f1_vec.append(hr["f1"])
    res_all["p_value_heavy_vs_flat_agent_r5"] = paired_bootstrap_pvalue(flat_r5_vec, heavy_r5_vec)
    res_all["p_value_heavy_vs_flat_agent_f1"] = paired_bootstrap_pvalue(flat_f1_vec, heavy_f1_vec)
    res_all["p_value_heavy_vs_flat_agent_reader_f1"] = paired_bootstrap_pvalue(flat_rf1_vec, heavy_f1_vec)
    res_all["complete"] = True
    out_file.write_text(json.dumps(res_all, indent=2), encoding="utf-8")
    update_master(master_key, res_all)
    print(f"[E3{suffix.upper()}-DONE] FlatAgent={res_all['macro']} vs PairedHeavy={res_all['paired_300_heavy_ontology']}", flush=True)
    return res_all


ONTOLOGY_MH_HEAVY_SYS = """You are an ontology-grounded multi-hop retrieval agent operating over an Entitir `OntologyWorld` (`multihop-subject-v4`: news articles across 65 publisher/category `folders`, `documents`, `documentLinks`, `chunks`, `subjects`, `subjectMentions`).
Valid VirtualSet chains (every ranking/gating operator returns `~this`; end EVERY expression with `.take(10).map(c -> [c.chunk_key, c.document().title, c.content]).to_list()`):
- Hybrid seed: `let zc = chunks.take(0); zc.blend(chunks.nearest(c -> c.chunk_vector)("...")) (0.75).blend(chunks.fts(c -> [c.section_path, c.content])("..."))(0.30).take(10).map(c -> [c.chunk_key, c.document().title, c.content]).to_list()`
- Publisher / temporal / title filter: `documents.filter(d -> d.title.to_lower().contains("...") || d.author.to_lower().contains("...")).chunks().fts(c -> [c.section_path, c.content])("...").take(10).map(c -> [c.chunk_key, c.document().title, c.content]).to_list()`
- Subject bridge hop: `subjects.fts(s -> [s.canonical_name, s.aliases])("...").take(8).mentions().chunk().fts(c -> [c.section_path, c.content])("...").take(10).map(c -> [c.chunk_key, c.document().title, c.content]).to_list()`
- Residual next-hop search: `chunks.fts_residual(c -> [c.section_path, c.content])("...")(chunks.nearest(c -> c.chunk_vector)("...").take(2)).take(10).map(c -> [c.chunk_key, c.document().title, c.content]).to_list()`

Output ONLY JSON per round (max 4 rounds):
{
  "expressions": ["<1 or 2 valid Outline expressions ending in .take(10).map(c -> [c.chunk_key, c.document().title, c.content]).to_list()>"],
  "selected_chunk_keys": ["doc:...", ...],
  "answer": "<concise answer>",
  "done": false
}"""


def run_phase_e2_multihop_heavy_300(port: int) -> dict:
    out_file = BASE_DIR / "live_ccfa_e2_multihop_heavy_300.json"
    if out_file.exists():
        cached = json.loads(out_file.read_text(encoding="utf-8"))
        if cached.get("complete"):
            print("[E2-HEAVY-CACHE]", cached["summary"], flush=True)
            return cached

    chat_url, model, api_key = load_llm_credentials()
    mh300 = json.loads((BASE_DIR / "live_pure_light_multihop_300.json").read_text(encoding="utf-8"))
    mh_file = BASE_DIR / "MultiHopRAG_2255.json.gz"
    if not mh_file.exists():
        mh_file = BASE_DIR / "MultiHopRAG.json.gz"
    mh_all = load_json_any(str(mh_file))
    selected = [(idx_pos, r["orig_idx"], mh_all[r["orig_idx"]]) for idx_pos, r in enumerate(mh300["per_query"])]

    ckpt = BASE_DIR / "ckpt_ccfa_mh300_heavy.jsonl"
    recs = {}
    if ckpt.exists():
        for ln in ckpt.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("tups") is not None:
                    recs[r["pos"]] = r

    todo = [item for item in selected if item[0] not in recs]
    print(f"[E2 MultiHop-Heavy-300] {len(recs)}/300 ready, {len(todo)} todo", flush=True)
    if todo:
        q_todo = queue.Queue()
        for item in todo:
            q_todo.put(item)
        fp_lock = threading.Lock()

        def mh_heavy_worker():
            while True:
                try:
                    pos, orig_idx, s = q_todo.get_nowait()
                except queue.Empty:
                    return
                q = s["query"]
                obs_log = []
                tup_by_ck = collections.OrderedDict()
                sel_cks = []
                tot_tok = 0
                tot_exprs = 0
                ok_exprs = 0
                rounds_used = 0

                # Seed Round 0 observation with generic hybrid+subject expression reference
                for r in range(1, 5):
                    rounds_used = r
                    usr = f"Question ({s.get('question_type','')}): {q}\nRound: {r}/4\nObservations:\n" + ("\n".join(obs_log[-6:]) if obs_log else "(none yet)")
                    raw_llm, tok = call_llm_json(chat_url, model, api_key, ONTOLOGY_MH_HEAVY_SYS, usr)
                    tot_tok += tok
                    parsed = extract_json_obj(raw_llm)
                    if parsed.get("selected_chunk_keys"):
                        sel_cks = [str(x) for x in parsed["selected_chunk_keys"]]
                    exprs = [str(x).strip() for x in (parsed.get("expressions") or []) if str(x).strip()][:2]
                    if not exprs and parsed.get("done") and tup_by_ck:
                        break
                    for ex_str in exprs:
                        tot_exprs += 1
                        try:
                            resp = call_eval_port(port, "multihop-subject-v4", ex_str, timeout=240.0)
                            is_err = bool(resp.get("error")) or str(resp.get("kind", "")).lower() == "error" or resp.get("ok") is False
                            if is_err:
                                obs_log.append(f"[GCP Error] {str(resp.get('error') or resp.get('message') or resp)[:240]}")
                            else:
                                ok_exprs += 1
                                rows = resp.get("rows") or extract_raw_value(resp) or []
                                snips = []
                                if isinstance(rows, list):
                                    for rr in rows[:10]:
                                        v = rr.get("value", rr) if isinstance(rr, dict) else rr
                                        if isinstance(v, list) and len(v) >= 3:
                                            vals = [x.get("value", x) if isinstance(x, dict) else x for x in v]
                                            ck = str(vals[0])
                                            if ck not in tup_by_ck:
                                                tup_by_ck[ck] = [ck, str(vals[1]), str(vals[2])]
                                            snips.append(f"{ck} [{vals[1]}]: {str(vals[2])[:200]}")
                                obs_log.append(f"[R{r} OK] " + (" | ".join(snips[:5]) if snips else "(0 rows)"))
                        except Exception as e:
                            obs_log.append(f"[EvalErr] {str(e)[:180]}")
                    if parsed.get("done") and len(tup_by_ck) >= 4:
                        break

                # Fallback backfill with Light Mode w/o rerank if fewer than 10 chunks gathered
                if len(tup_by_ck) < 10:
                    fb_expr = f'let q = "{esc_outline_str(q)}"; ' + light_no_rerank_body(10, ".map(c -> [c.chunk_key, c.document().title, c.content]).to_list()")
                    try:
                        resp = call_eval_port(port, "multihop-subject-v4", fb_expr, timeout=240.0)
                        rows = resp.get("rows") or extract_raw_value(resp) or []
                        if isinstance(rows, list):
                            for rr in rows[:10]:
                                v = rr.get("value", rr) if isinstance(rr, dict) else rr
                                if isinstance(v, list) and len(v) >= 3:
                                    vals = [x.get("value", x) if isinstance(x, dict) else x for x in v]
                                    ck = str(vals[0])
                                    if ck not in tup_by_ck:
                                        tup_by_ck[ck] = [ck, str(vals[1]), str(vals[2])]
                    except Exception:
                        pass

                final_tups = []
                for ck in sel_cks:
                    if ck in tup_by_ck and tup_by_ck[ck] not in final_tups:
                        final_tups.append(tup_by_ck[ck])
                for t in tup_by_ck.values():
                    if t not in final_tups:
                        final_tups.append(t)
                row = {
                    "pos": pos,
                    "orig_idx": orig_idx,
                    "tups": final_tups[:10],
                    "rounds": rounds_used,
                    "tokens": tot_tok,
                    "tot_exprs": tot_exprs,
                    "ok_exprs": ok_exprs,
                }
                with fp_lock:
                    recs[pos] = row
                    with open(ckpt, "a", encoding="utf-8") as fp:
                        fp.write(json.dumps(row) + "\n")

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(mh_heavy_worker) for _ in range(6)]
            for f in futs:
                f.result()

    ordered_samples = [s for _, _, s in selected]
    ordered_tups = [recs[i]["tups"] for i in range(len(selected))]
    scored = score_multihop_tuples(ordered_samples, ordered_tups)
    scored["avg_rounds"] = round(sum(recs[i]["rounds"] for i in range(len(selected))) / len(selected), 2)
    scored["avg_tokens"] = round(sum(recs[i]["tokens"] for i in range(len(selected))) / len(selected), 0)
    scored["gcp_raw_pass_pct"] = round(
        sum(recs[i]["ok_exprs"] for i in range(len(selected)))
        / max(1, sum(recs[i]["tot_exprs"] for i in range(len(selected))))
        * 100.0,
        2,
    )
    out = {"count": len(selected), "summary": scored, "complete": True}
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    update_master("e2_multihop_heavy_300", out)
    print("[E2-HEAVY-DONE]", scored, flush=True)
    return out


def main() -> None:
    print("=" * 80, flush=True)
    print("STARTING PURE-ENTITIR CCF-A UPGRADE SUITE (E1 + E2 + E3 + E4)", flush=True)
    print("=" * 80, flush=True)
    wiki_meta = load_wiki_meta()

    # Phase 0: E4 (Live BGE Throughput + PostgreSQL pgvector HNSW vs SQLite 11.7K / 34.2K / 100K)
    run_phase_e4_scale_and_bge(wiki_meta)

    # Block 1: Cached LLM & Micro Audits (only spawn JVM if any file is missing)
    from run_ccfa_micro_audits import (
        measure_full_light_latency,
        run_gcp_rag_accuracy_ablation,
        run_gcp_type_and_repair_audit,
    )

    def _json_has(fn: str, flag: str) -> bool:
        p = BASE_DIR / fn
        if not p.exists():
            return False
        try:
            return bool(json.loads(p.read_text(encoding="utf-8")).get(flag))
        except Exception:
            return False

    need_b1 = not (
        (BASE_DIR / "live_ccfa_full_light_latency.json").exists()
        and _json_has("live_ccfa_e3_same_llm_flat_agent_300.json", "full_passage_untruncated")
        and _json_has("live_ccfa_e3_same_llm_flat_agent_thinking_300.json", "full_passage_untruncated")
        and _json_has("live_ccfa_e2_multihop_heavy_300.json", "complete")
        and _json_has("live_ccfa_gcp_type_repair_audit.json", "all_natural_errors_evaluated")
        and _json_has("live_ccfa_gcp_rag_accuracy_ablation.json", "complete")
    )
    if need_b1:
        with FastJvm(18131, pool=8, xmx="3200m"):
            lat_full = measure_full_light_latency(18131, wiki_meta["musique"]["qs"])
            update_master("micro_full_light_latency", lat_full)
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as llm_pool:
                fut_e3 = llm_pool.submit(run_phase_e3_same_llm_flat_agent, wiki_meta, 18131, False)
                fut_e3_th = llm_pool.submit(run_phase_e3_same_llm_flat_agent, wiki_meta, 18131, True)
                fut_mh_heavy = llm_pool.submit(run_phase_e2_multihop_heavy_300, 18131)
                fut_gcp = llm_pool.submit(run_gcp_type_and_repair_audit, 18131, wiki_meta)
                fut_gcp_rag = llm_pool.submit(run_gcp_rag_accuracy_ablation, 18131, wiki_meta)
                fut_e3.result()
                fut_e3_th.result()
                fut_mh_heavy.result()
                gcp_aud = fut_gcp.result()
                gcp_rag = fut_gcp_rag.result()
                update_master("micro_gcp_type_repair_audit", gcp_aud)
                update_master("micro_gcp_rag_accuracy_ablation", gcp_rag)

    # Block 2: E1a (cached) + E1b (cached) + E1c (Flat+Rerank 3000 sharded across 2 single-world JVMs!)
    rq2_steps = {}
    for sname, sexpr in (
        ("step3_hop1_qchunk", expr_step3_hop1_qchunk(10)),
        ("step4_hop2_ungated", expr_step4_hop2_ungated(10)),
        ("step5_hop2_gated", expr_step5_hop2_gated(10)),
        ("step6_hop3_doclink", expr_step6_hop3_doclink_no_mmr(10)),
    ):
        r = eval_wiki_variant(sname, sexpr, wiki_meta, [18131, 18132], max_q=1000, batch_size=25)
        rq2_steps[sname] = {"macro": r["macro"], "summaries": r["summaries"]}
        update_master("e1_rq2_operator_steps_3000", rq2_steps)

    tw_take24_file = BASE_DIR / "live_ccfa_2wiki_mmr_take24_300.json"
    if tw_take24_file.exists():
        update_master("e1_2wiki_mmr_pool_audit", json.loads(tw_take24_file.read_text(encoding="utf-8")))

    flat_rerank = eval_wiki_variant("flat_dense_rerank", EXPR_FLAT_RERANK, wiki_meta, [18131, 18132], max_q=1000, batch_size=8)
    update_master("e1_flat_dense_rerank_3000", {"macro": flat_rerank["macro"], "summaries": flat_rerank["summaries"]})

    # Block 3: 3 parallel single-world JVMs dedicated solely to MultiHop-RAG N = 2,255
    with FastJvm([18131, 18132, 18133], pool=1, xmx="1150m"):
        run_phase_e2_multihop_2255([18131, 18132, 18133])

    # Block 4: Paired n = 300 (100 x 3) Proposition 2 (`w_ce = -1.00` vs `+1.00`) exact statistics
    p2_300_path = BASE_DIR / "live_pure_ablation_light_unconditioned_rerank_300.json"
    p2_uncond = json.loads(p2_300_path.read_text(encoding="utf-8"))
    light_3000 = json.loads((BASE_DIR / "live_pure_light_3000.json").read_text(encoding="utf-8"))
    p2_stats = {
        "n_total": 300,
        "unconditioned_macro": p2_uncond["macro"],
        "unconditioned_per_ds": p2_uncond["summaries"],
        "p_values": {},
    }
    u_r5_all, p_r5_all, u_ag_all, p_ag_all = [], [], [], []
    for ds in ("musique", "2wiki", "hotpot"):
        u_sub = sorted(p2_uncond["per_query"][ds], key=lambda r: r["idx"])
        l_map = {r["idx"]: r for r in light_3000["per_query"][ds]}
        u_r5 = [r["r5"] for r in u_sub]
        p_r5 = [l_map[r["idx"]]["r5"] for r in u_sub]
        u_ag = [r["ag5"] for r in u_sub]
        p_ag = [l_map[r["idx"]]["ag5"] for r in u_sub]
        u_r5_all.extend(u_r5)
        p_r5_all.extend(p_r5)
        u_ag_all.extend(u_ag)
        p_ag_all.extend(p_ag)
        p2_stats["p_values"][ds] = {
            "r5_p": paired_bootstrap_pvalue(u_r5, p_r5),
            "ag5_p": paired_bootstrap_pvalue(u_ag, p_ag),
        }
    p2_stats["p_values"]["macro_300"] = {
        "r5_p": paired_bootstrap_pvalue(u_r5_all, p_r5_all),
        "ag5_p": paired_bootstrap_pvalue(u_ag_all, p_ag_all),
    }
    update_master("e1_prop2_provenance_300", p2_stats)
    print("[E1-PROP2-300-DONE]", p2_stats, flush=True)

    update_master("all_complete", True)
    print("=" * 80, flush=True)
    print("ALL CCF-A UPGRADE EXPERIMENTS (E1 + E2 + E3 + E4) COMPLETED SUCCESSFULLY!", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
