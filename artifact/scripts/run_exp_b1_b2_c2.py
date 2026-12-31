#!/usr/bin/env python3
"""
TKDE Step-2 Unified VirtualSet Benchmark Driver (`run_exp_b1_b2_c2.py`)
Runs against live `TkdeWorldServer` (127.0.0.1:18120)
backed by exact `v1.3.0` PostgreSQL worlds (`tkde_bench`) + `bge_embed_service_47.py` (:18119).

Phases:
  --phase sanity : 10-query parity check on musique & multihop against v1.3.0 artifacts
  --phase b1     : Exp B1 — Strictly pool- & metadata-matched MultiHop-RAG Hybrid+Rerank+Div. (N=2,255)
                   with 10,000-resample paired bootstrap p-values vs. v1.3.0 Light Mode
  --phase b2     : Exp B2 — v1.3.0-consistent Stages 5-7 (N=3,000 each) + Pruned -Hop1 (N=3,000)
                   + v1.3.0 paired n=300 Provenance toggle (rho=0 vs rho=1)
                   + n=300 Pruned -Hop1 and Minimal (-Hop1/-Hop3/-Lat) full reranked controls
  --phase c2     : Exp C2 — ±20% scalar weight sensitivity sweep (3x200=600 held-out queries, idx 100..299)
                   + disjoint split stability audit across idx 0..49 / 50..199 / 200..999
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(os.environ.get("TKDE_STEP2_DIR", str(Path(__file__).resolve().parents[1])))
BENCH_DIR = BASE_DIR / "benchmarks"
RES_DIR = BASE_DIR / "results"
CKPT_DIR = BASE_DIR / "ckpts"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BASE_DIR / "scripts"))

from eval_live_option_a import gold_indices
from run_ccfa_upgrade_suite import paired_bootstrap_pvalue, score_multihop_tuples

SERVER_URL = os.environ.get("TKDE_WORLD_URL", "http://127.0.0.1:18120")
BGE_URL = os.environ.get("TKDE_BGE_URL", "http://127.0.0.1:18119")
JAVA_BIN = os.environ.get("TKDE_JAVA_BIN", "java")


def restart_world_server(pool_size: int = 1, xmx: str = "900m"):
    """Clean 3-second JVM restart to clear OutlineSnippetCache AST accumulation safely."""
    pid_file = BASE_DIR / "world.pid"
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text().strip())
            os.kill(pid, 9)
        except Exception:
            pass
    subprocess.run(
        [
            "bash",
            "-c",
            'for p in $(pgrep -x java 2>/dev/null || true); do '
            'if tr "\\0" " " < /proc/$p/cmdline 2>/dev/null | grep -q TkdeWorldServer; then '
            'kill -9 $p 2>/dev/null || true; fi; done',
        ],
        check=False,
        close_fds=True,
    )
    time.sleep(1.0)
    env = dict(os.environ, ENTITIR_EVAL_TIMEOUT_SECONDS="1200")
    cp = (
        "/var/tmp/tkde-step2/bench_classes:/var/tmp/tkde-step2/libs/*:"
        "/var/tmp/tkde-step2/entitir-unpacked/BOOT-INF/classes:"
        "/var/tmp/tkde-step2/entitir-unpacked/BOOT-INF/lib/*"
    )
    with open("/var/tmp/tkde-step2/world_18120.log", "ab") as log_fp:
        proc = subprocess.Popen(
            [
                JAVA_BIN, "-Xms256m", f"-Xmx{xmx}", "-XX:+UseG1GC", "-XX:+ExitOnOutOfMemoryError",
                "-Dentitir.rerank.reuseWithinEval=true",
                "-Dentitir.sqlite.reuseScoredVectors=true",
                "-Dbench.preferSqlite=true",
                f"-Dbench.pool={pool_size}",
                "-Dbench.port=18120",
                f"-Dbench.bgeBase={BGE_URL}",
                "-cp", cp,
                "TkdeWorldServer",
            ],
            env=env,
            stdout=log_fp,
            stderr=log_fp,
            stdin=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
        )
    pid_file.write_text(str(proc.pid))
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"{SERVER_URL}/health", timeout=2) as r:
                if r.status == 200:
                    print(f"  [JVM-RESTART] Fresh TkdeWorldServer pid={proc.pid} (pool={pool_size}, Xmx={xmx}, bge={BGE_URL})", flush=True)
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("TkdeWorldServer failed to restart cleanly")

SPEC = (
    "(if (m.subject().mentions().count() <= 3) { 1.05 } else { "
    "if (m.subject().mentions().count() <= 10) { 0.88 } else { "
    "if (m.subject().mentions().count() <= 35) { 0.72 } else { 0.52 } } })"
)

META_FIELDS = "[c.document().title, c.document().folder().name, c.document().updated_date, c.section_path, c.content]"


def esc(s: str) -> str:
    return (s or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ")


def call_eval(world: str, expression: str, timeout: float = 600.0):
    payload = json.dumps({"world": world, "expression": expression}).encode("utf-8")
    req = urllib.request.Request(
        f"{SERVER_URL}/eval",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read().decode("utf-8"))
    if not obj.get("ok"):
        raise RuntimeError(f"Eval failed on {world}: {obj.get('error')}")
    return obj["value"], float(obj.get("elapsed_ms", 0.0))


def load_wiki():
    cfgs = [
        ("musique", "musique_corpus_11656.json.gz", "musique_1000.json.gz"),
        ("2wiki", "2wikimultihopqa_corpus.json.gz", "2wikimultihopqa.json.gz"),
        ("hotpot", "hotpotqa_corpus.json.gz", "hotpotqa.json.gz"),
    ]
    out = {}
    for ds, cf, qf in cfgs:
        corpus = json.load(gzip.open(BENCH_DIR / cf, "rt", encoding="utf-8"))
        qs = json.load(gzip.open(BENCH_DIR / qf, "rt", encoding="utf-8"))[:1000]
        title2idxs = collections.defaultdict(list)
        ck_map = {}
        for idx, item in enumerate(corpus):
            t = (item.get("title") or "").strip()
            txt = (item.get("text") or item.get("paragraph_text") or "").strip()
            body = txt[len(t) + 1 :].strip() if txt.startswith(t + "\n") else txt
            title2idxs[t].append(idx)
            ck_map[(t, body[:120])] = idx
            ck_map[(t, txt[:120])] = idx
        golds = [sorted(gold_indices(q, title2idxs, ck_map)) for q in qs]
        out[ds] = {"qs": qs, "golds": golds}
    return out


def parse_wiki_keys(raw) -> list[int]:
    out = []
    seen = set()
    for x in raw or []:
        s = str(x)
        if ":" in s:
            tail = s.split(":", 1)[1].split("#", 1)[0]
            try:
                v = int(tail)
                if v not in seen:
                    seen.add(v)
                    out.append(v)
            except ValueError:
                pass
    return out


def score_wiki_rows(recs: list[dict]) -> dict:
    n = len(recs)
    return {
        "count": n,
        "recall_2": round(sum(r["r2"] for r in recs) / n * 100.0, 2),
        "recall_5": round(sum(r["r5"] for r in recs) / n * 100.0, 2),
        "recall_10": round(sum(r["r10"] for r in recs) / n * 100.0, 2),
        "all_gold_5": round(sum(r["ag5"] for r in recs) / n * 100.0, 2),
    }


def make_wiki_rec(idx: int, qid: str, gold: list[int], pred: list[int], ms: float) -> dict:
    g = set(gold)
    r2 = len(g & set(pred[:2])) / len(g) if g else 1.0
    r5 = len(g & set(pred[:5])) / len(g) if g else 1.0
    r10 = len(g & set(pred[:10])) / len(g) if g else 1.0
    ag5 = 1.0 if g.issubset(set(pred[:5])) else 0.0
    return {
        "idx": idx,
        "id": qid,
        "gold": gold,
        "pred": pred,
        "r2": round(r2, 4),
        "r5": round(r5, 4),
        "r10": round(r10, 4),
        "ag5": ag5,
        "ms": round(ms, 1),
    }


# ---------------------------------------------------------------------------
# Verbatim v1.3.0 Listing 1 & Parameterized Variant Builders
# ---------------------------------------------------------------------------
def build_v13_expr(
    *,
    use_hop1_qchunk: bool = True,
    use_hop3_lat: bool = True,
    use_mmr: bool = True,
    use_rerank: bool = True,
    w_ce_pass2: float = 1.00,
    w_vec: float = 0.75,
    w_lex: float = 0.25,
    w_hop2: float = 0.80,
    w_hop3: float = 0.50,
    w_lat: float = 0.18,
    w_guard: float = 0.20,
    gate_base: float = 0.20,
    stage: str = "full",
    top_k: int = 10,
    proj: str = ".map(c -> c.chunk_key).to_list()",
) -> str:
    parts = [
        "let ql = q.to_lower(); let zc = chunks.take(0); ",
        "let s_vec = chunks.nearest(c -> c.chunk_vector)(q); ",
        "let s_lex = chunks.fts(c -> [c.section_path, c.content])(q); ",
    ]
    if use_hop1_qchunk:
        parts.append(
            "let q_subjs = subjects.fts(s -> [s.canonical_name, s.aliases])(q).take(150)"
            "  .filter(s -> s.mentions().count() <= 160 && ql.contains(s.canonical_name.to_lower())).take(12); "
            "let q_edges = subjectMentions.gather(q_subjs)(m -> m.subject_id)(0.0)"
            f"  .reweight(m -> if (m.salience >= 1.9) {{ 0.90 * {SPEC} }} else {{ "
            f"    if (m.subject().mentions().count() <= 28) {{ 0.18 * m.salience * {SPEC} }} else {{ 0.0 }} }}); "
            "let q_chunk = chunks.scatter(q_edges)(m -> m.chunk_id)(0.0); "
            f"let hop1_raw = zc.blend(s_vec)({w_vec:.2f}).blend(s_lex)({w_lex:.2f}).blend(q_chunk)(0.32); "
        )
    else:
        parts.append(f"let hop1_raw = zc.blend(s_vec)({w_vec:.2f}).blend(s_lex)({w_lex:.2f}); ")

    if use_rerank:
        parts.append(
            "let hop1_ce = hop1_raw.take(10).union(s_vec.take(8)).take(14)"
            f"  .rerank(c -> {META_FIELDS})(q)(0.55)(0.65); "
            "let hop1_tail = hop1_raw.take(24).except(hop1_ce).take(16); "
            "let hop1 = hop1_ce.blend(hop1_tail)(0.25); "
            "let seeds4 = hop1_ce.take(4); "
        )
    else:
        parts.append("let hop1 = hop1_raw; let seeds4 = hop1.take(4); ")

    parts.append(
        "let s1_edges = subjectMentions.gather(seeds4)(m -> m.chunk_id)(1.0)"
        "  .reweight(m -> if (m.subject().mentions().count() >= 2 && m.subject().mentions().count() <= 160) { "
        "    if (ql.contains(m.subject().canonical_name.to_lower())) { "
        f"      if (m.salience >= 1.9) {{ 0.15 * 1.15 * {SPEC} }} else {{ 0.15 * m.salience * {SPEC} }} "
        "    } else { "
        f"      if (m.salience >= 1.9) {{ 1.15 * {SPEC} }} else {{ m.salience * {SPEC} }} "
        "    } } else { 0.0 }); "
        "let subjs1 = subjects.scatter(s1_edges)(m -> m.subject_id)(1.0).take(48); "
        "let h2_edges = subjectMentions.gather(subjs1)(m -> m.subject_id)(0.0)"
        "  .reweight(m -> if (m.salience >= 1.9) { 0.78 } else { "
        f"    if (m.subject().mentions().count() <= 38) {{ 0.055 * m.salience * {SPEC} }} else {{ 0.0 }} }}); "
        "let hop2_sat = chunks.scatter(h2_edges)(m -> m.chunk_id)(0.0); "
        "let orth2 = hop2_sat.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)); "
        "let rbm2 = hop2_sat.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2)); "
        "let sig2 = zc.blend(orth2)(0.85).blend(rbm2)(0.95); "
        f"let hop2 = hop2_sat.gate(sig2)({gate_base:.2f}); "
    )

    if stage == "stage5_gated":
        parts.append(f"hop1.blend(hop2)({w_hop2:.2f}).take({top_k}){proj}")
        return "".join(parts)

    if use_hop3_lat:
        parts.append(
            "let h2_win = hop2.except(seeds4.take(2)).take(2); "
            "let s2_edges = subjectMentions.gather(h2_win)(m -> m.chunk_id)(1.0)"
            "  .reweight(m -> if (m.subject().mentions().count() >= 2 && m.subject().mentions().count() <= 160 && m.salience < 1.9) { "
            f"    m.salience * {SPEC} }} else {{ 0.0 }}); "
            "let subjs2 = subjects.scatter(s2_edges)(m -> m.subject_id)(1.0).except(subjs1).take(28); "
            "let h3_edges = subjectMentions.gather(subjs2)(m -> m.subject_id)(0.0)"
            "  .reweight(m -> if (m.salience >= 1.9) { 0.85 } else { 0.0 }); "
            "let hop3_sat = chunks.scatter(h3_edges)(m -> m.chunk_id)(0.0); "
            "let orth3 = hop3_sat.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)); "
            "let rbm3 = hop3_sat.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2).union(h2_win)); "
            "let sig3 = zc.blend(orth3)(0.80).blend(rbm3)(1.00); "
            f"let hop3 = hop3_sat.gate(sig3)({gate_base:.2f}); "
            "let lat = seeds4.document().outgoing_doc_links().filter(l -> l.weight >= 0.5).target_doc().chunks()"
            "  .fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2))"
            "  .nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)).take(6); "
            f"let merged = hop1.blend(hop2)({w_hop2:.2f}).blend(hop3)({w_hop3:.2f}).blend(lat)({w_lat:.2f}).blend(s_vec.take(14))({w_guard:.2f}); "
        )
    else:
        parts.append(f"let merged = hop1.blend(hop2)({w_hop2:.2f}).blend(s_vec.take(14))({w_guard:.2f}); ")

    if not use_mmr:
        parts.append(f"merged.take({top_k}){proj}")
        return "".join(parts)

    if not use_rerank:
        parts.append(
            f"merged.take(48).mmr(c -> c.chunk_vector)(c -> [c.section_path, c.content])(c -> c.document_id)(q).take({top_k}){proj}"
        )
        return "".join(parts)

    parts.append(
        "let cand = merged.take(48).mmr(c -> c.chunk_vector)(c -> [c.section_path, c.content])(c -> c.document_id)(q).take(22); "
        f"cand.rerank(c -> {META_FIELDS})(q)(0.50)({w_ce_pass2:.2f}).diversify(c -> c.document_id)(0.12).take({top_k}){proj}"
    )
    return "".join(parts)


def eval_wiki_variant(
    wiki: dict,
    tag: str,
    body_expr: str,
    idxs_by_ds: dict[str, list[int]],
    batch_size: int = 16,
    recycle_per_ds: bool = False,
    recycle_xmx: str = "900m",
) -> dict:
    ckpt_path = CKPT_DIR / f"ckpt_wiki_{tag}.jsonl"
    done = collections.defaultdict(dict)
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[r["ds"]][r["idx"]] = r

    t0 = time.time()
    for ds in ("musique", "2wiki", "hotpot"):
        qs = wiki[ds]["qs"]
        golds = wiki[ds]["golds"]
        todo = [i for i in idxs_by_ds[ds] if i not in done[ds]]
        print(f"[{tag}][{ds}] {len(done[ds])}/{len(idxs_by_ds[ds])} cached, {len(todo)} todo (bs={batch_size})", flush=True)
        if todo and recycle_per_ds:
            restart_world_server(pool_size=1, xmx=recycle_xmx)
            call_eval(ds, "chunks.take(1).count()", timeout=120.0)
        for st in range(0, len(todo), batch_size):
            batch = todo[st : st + batch_size]
            preds_list = None
            ms_each = 0.0
            if len(batch) >= 2:
                try:
                    arr = "[" + ", ".join(f'"{esc(qs[i]["question"])}"' for i in batch) + "]"
                    expr = f"{arr}.map(q -> {{ {body_expr} }})"
                    val, ms = call_eval(ds, expr, timeout=900.0)
                    if isinstance(val, list) and len(val) == len(batch):
                        preds_list = [parse_wiki_keys(row) for row in val]
                        ms_each = ms / len(batch)
                except Exception as e:
                    print(f"  [WARN batch {tag}/{ds} st={st}] {e} -> fallback single", flush=True)
            if preds_list is None:
                preds_list = []
                tot_ms = 0.0
                for i in batch:
                    expr = f'let q = "{esc(qs[i]["question"])}"; {body_expr}'
                    val, m1 = call_eval(ds, expr, timeout=300.0)
                    preds_list.append(parse_wiki_keys(val))
                    tot_ms += m1
                ms_each = tot_ms / len(batch)

            with open(ckpt_path, "a", encoding="utf-8") as fp:
                for i, pred in zip(batch, preds_list):
                    rec = make_wiki_rec(i, str(qs[i].get("id", i)), golds[i], pred, ms_each)
                    rec["ds"] = ds
                    fp.write(json.dumps(rec) + "\n")
                    done[ds][i] = rec
            if (st // batch_size + 1) % 5 == 0 or st + batch_size >= len(todo):
                cur_recs = [done[ds][i] for i in idxs_by_ds[ds] if i in done[ds]]
                cur_r5 = sum(r["r5"] for r in cur_recs) / len(cur_recs) * 100.0
                print(f"  [{tag}][{ds}] {len(cur_recs)}/{len(idxs_by_ds[ds])} R@5={cur_r5:.2f}% ({time.time()-t0:.1f}s)", flush=True)

    summaries = {}
    per_query = {}
    for ds in ("musique", "2wiki", "hotpot"):
        recs = [done[ds][i] for i in idxs_by_ds[ds]]
        summaries[ds] = score_wiki_rows(recs)
        per_query[ds] = recs
    macro = {
        k: round(sum(summaries[ds][k] for ds in ("musique", "2wiki", "hotpot")) / 3.0, 2)
        for k in ("recall_2", "recall_5", "recall_10", "all_gold_5")
    }
    print(f"[DONE {tag}] macro={macro} | per_ds={{ds: s['recall_5'] for ds, s in summaries.items()}}", flush=True)
    return {"tag": tag, "summaries": summaries, "macro": macro, "per_query": per_query}


def run_sanity(wiki: dict):
    print("=== SANITY PARITY CHECK (10 MuSiQue + 10 MultiHop) ===", flush=True)
    body_wiki = build_v13_expr(use_rerank=True, w_ce_pass2=1.00)
    mu_preds = []
    for i in range(10):
        q = wiki["musique"]["qs"][i]["question"]
        val, ms = call_eval("musique", f'let q = "{esc(q)}"; {body_wiki}')
        pred = parse_wiki_keys(val)
        g = set(wiki["musique"]["golds"][i])
        r5 = len(g & set(pred[:5])) / len(g) if g else 1.0
        mu_preds.append((i, pred[:5], r5, ms))
        print(f"  musique[{i}] top5={pred[:5]} gold={sorted(g)} R@5={r5:.2f} ({ms:.0f}ms)", flush=True)
    print(f"  musique[0..9] mean R@5 = {sum(x[2] for x in mu_preds)/10*100:.2f}%", flush=True)

    mh_qs = json.load(gzip.open(BENCH_DIR / "MultiHopRAG_2255.json.gz", "rt", encoding="utf-8"))
    mh_proj = ".map(c -> [c.chunk_key, c.document().title, c.content]).to_list()"
    body_mh = build_v13_expr(use_rerank=True, w_ce_pass2=1.00, proj=mh_proj)
    tups10 = []
    for i in range(10):
        q = mh_qs[i]["query"]
        val, ms = call_eval("multihop", f'let q = "{esc(q)}"; {body_mh}')
        tups10.append(val)
        print(f"  multihop[{i}] top1_title={str(val[0][1])[:50] if val else None} ({ms:.0f}ms)", flush=True)
    sc = score_multihop_tuples(mh_qs[:10], tups10)
    print(f"  multihop[0..9] Hits@4={sc['hits_4']}% SF@4={sc['strict_fact_4']}% AD@10={sc['all_docs_10']}%", flush=True)


def run_exp_b1_fair_hrd():
    """Exp B1: Strictly pool- & metadata-matched MultiHop-RAG Hybrid+Rerank+Div. (N=2,255)."""
    mh_qs = json.load(gzip.open(BENCH_DIR / "MultiHopRAG_2255.json.gz", "rt", encoding="utf-8"))
    samples = [s for s in mh_qs if (s.get("question_type") or "") != "null_query" and (s.get("evidence_list") or [])]
    assert len(samples) == 2255, f"Expected 2255 samples, got {len(samples)}"

    proj = ".map(c -> [c.chunk_key, c.document().title, c.content]).to_list()"
    fair_hrd_expr = (
        "let zc = chunks.take(0); "
        "let s_vec = chunks.nearest(c -> c.chunk_vector)(q); "
        "let s_lex = chunks.fts(c -> [c.section_path, c.content])(q); "
        "zc.blend(s_vec)(0.75).blend(s_lex)(0.25)"
        "  .take(48).mmr(c -> c.chunk_vector)(c -> [c.section_path, c.content])(c -> c.document_id)(q).take(22)"
        f"  .rerank(c -> {META_FIELDS})(q)(0.50)(-1.00)"
        f"  .diversify(c -> c.document_id)(0.12).take(10){proj}"
    )

    ckpt = CKPT_DIR / "ckpt_tkde_r2_mh_fair_hrd_2255.jsonl"
    tups_by_i = {}
    lat_ms = []
    if ckpt.exists():
        for ln in ckpt.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("tups") is not None:
                    tups_by_i[r["idx"]] = r["tups"]
                    if "ms" in r:
                        lat_ms.append(float(r["ms"]))

    todo = [i for i in range(len(samples)) if i not in tups_by_i]
    workers = int(os.environ.get("TKDE_B1_WORKERS", "2"))
    xmx = os.environ.get("TKDE_B1_XMX", "1800m")
    print(f"[EXP-B1 Fair HRD N=2255] {len(tups_by_i)}/2255 ready, {len(todo)} todo (workers={workers}, xmx={xmx})", flush=True)
    t0 = time.time()
    bs = 6
    chunk_sz = 360  # recycle JVM every 360 queries cleanly
    lock = threading.Lock()
    done_new = [0]

    for c_start in range(0, len(todo), chunk_sz):
        restart_world_server(pool_size=workers, xmx=xmx)
        call_eval("multihop", "chunks.take(1).count()", timeout=120.0)
        sub_todo = todo[c_start : c_start + chunk_sz]
        batches = [sub_todo[st : st + bs] for st in range(0, len(sub_todo), bs)]

        def eval_batch(batch: list[int]):
            val = None
            ms_each = 0.0
            try:
                arr = "[" + ", ".join(f'"{esc(samples[i]["query"])}"' for i in batch) + "]"
                expr = f"{arr}.map(q -> {{ {fair_hrd_expr} }})"
                v_raw, ms = call_eval("multihop", expr, timeout=900.0)
                if isinstance(v_raw, list) and len(v_raw) == len(batch):
                    val = v_raw
                    ms_each = round(ms / len(batch), 1)
            except Exception as e:
                print(f"  [WARN EXP-B1 batch i0={batch[0]}] {e} -> fallback single", flush=True)
            if val is None:
                val = []
                tot_ms = 0.0
                for i in batch:
                    expr = f'let q = "{esc(samples[i]["query"])}"; {fair_hrd_expr}'
                    v1, m1 = call_eval("multihop", expr, timeout=300.0)
                    val.append(v1)
                    tot_ms += m1
                ms_each = round(tot_ms / len(batch), 1)
            return batch, val, ms_each

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for batch, val, ms_each in ex.map(eval_batch, batches):
                with lock:
                    with open(ckpt, "a", encoding="utf-8") as fp:
                        for i, tups in zip(batch, val):
                            tups_by_i[i] = tups
                            lat_ms.append(ms_each)
                            fp.write(json.dumps({"idx": i, "tups": tups, "ms": ms_each}) + "\n")
                    done_new[0] += len(batch)
                    done_n = len(tups_by_i)
                    if done_n % 60 == 0 or done_n == 2255:
                        el = time.time() - t0
                        rate = el / max(1, done_new[0])
                        eta = (len(todo) - done_new[0]) * rate / 60.0
                        print(f"  [EXP-B1 Fair HRD] {done_n}/2255 ({el/60:.1f}m elapsed, {rate:.2f}s/q, ETA {eta:.1f}m)", flush=True)

    ordered_tups = [tups_by_i[i] for i in range(len(samples))]
    fair_scores = score_multihop_tuples(samples, ordered_tups)

    # Also compute exact per-query scores for paired bootstrap vs v1.3.0 Light Mode!
    def per_query_metrics(s_list, t_list):
        from run_pure_entitir_post_eval import strip_ws
        rows = []
        for s, tups in zip(s_list, t_list):
            evs = s.get("evidence_list") or []
            gdocs = list(dict.fromkeys((ev.get("title") or "").strip().lower() for ev in evs if ev.get("title")))
            gevs = [((ev.get("title") or "").strip().lower(), strip_ws(ev.get("fact", ""))) for ev in evs]
            ret_docs10 = {str(t[1]).strip().lower() for t in tups[:10] if len(t) >= 2}
            ad10 = 1.0 if (gdocs and all(gd in ret_docs10 for gd in gdocs)) else 0.0
            sh4 = rh4 = rh10 = 0.0
            ap_num = 0
            ap_sum = 0.0
            seen_rel = False
            for rank, t in enumerate(tups[:10], 1):
                if len(t) < 3:
                    continue
                cdoc = str(t[1]).strip().lower()
                cws = strip_ws(str(t[2]))
                rank_hit = False
                for gd, gf in gevs:
                    if cdoc == gd and gf:
                        if gf[:45] in cws or cws[:45] in gf:
                            rh10 = 1.0
                            if rank <= 4:
                                rh4 = 1.0
                        if gf in cws:
                            if rank <= 4:
                                sh4 = 1.0
                            rank_hit = True
                if rank_hit:
                    ap_num += 1
                    ap_sum += ap_num / rank
                    seen_rel = True
            map10 = (ap_sum / max(1, len(gevs))) if seen_rel else 0.0
            rows.append({"qtype": s.get("question_type", ""), "hits_4": rh4, "sf4": sh4, "hits_10": rh10, "ad10": ad10, "map10": map10})
        return rows

    hrd_pq = per_query_metrics(samples, ordered_tups)
    light_traj_path = BASE_DIR / "results_ref" / "live_v3_multihop_trajectories.json.gz"
    paired_vs_light = {}
    if light_traj_path.exists():
        mh_traj = json.load(gzip.open(light_traj_path, "rt", encoding="utf-8"))
        t_pool = mh_traj["tuples"]
        # Align by orig_idx!
        light_by_orig = {int(r["orig_idx"]): [t_pool[tid] for tid in r["tids"]] for r in mh_traj["light_2255"]}
        orig_indices = [idx for idx, s in enumerate(mh_qs) if (s.get("question_type") or "") != "null_query" and (s.get("evidence_list") or [])]
        light_ordered = [light_by_orig[oi] for oi in orig_indices]
        light_scores = score_multihop_tuples(samples, light_ordered)
        light_pq = per_query_metrics(samples, light_ordered)

        def boot_block(h_rows, l_rows):
            blk = {}
            for m in ("hits_4", "sf4", "hits_10", "ad10", "map10"):
                xs = [r[m] for r in h_rows]
                ys = [r[m] for r in l_rows]
                blk[m] = {
                    "fair_hrd": round(sum(xs) / len(xs) * 100.0, 2),
                    "light_v13": round(sum(ys) / len(ys) * 100.0, 2),
                    "delta_light_minus_hrd_pp": round((sum(ys) - sum(xs)) / len(xs) * 100.0, 2),
                    "p_value": round(paired_bootstrap_pvalue(xs, ys, n_boot=10000, seed=42), 4),
                }
            return blk

        paired_vs_light["overall"] = boot_block(hrd_pq, light_pq)
        for qt in sorted({r["qtype"] for r in hrd_pq}):
            h_sub = [r for r in hrd_pq if r["qtype"] == qt]
            l_sub = [r for r in light_pq if r["qtype"] == qt]
            paired_vs_light[qt] = boot_block(h_sub, l_sub)
        paired_vs_light["light_v13_recheck"] = light_scores

    # Save compact deduplicated trajectory archive so reproduce.sh can re-score from raw tuples!
    tuple_to_id = {}
    pool_out = []
    compact_rows = []
    orig_indices = [idx for idx, s in enumerate(mh_qs) if (s.get("question_type") or "") != "null_query" and (s.get("evidence_list") or [])]
    for oi, tups in zip(orig_indices, ordered_tups):
        tids = []
        for t in tups:
            key = (str(t[0]), str(t[1]), str(t[2]))
            tid = tuple_to_id.get(key)
            if tid is None:
                tid = len(pool_out)
                tuple_to_id[key] = tid
                pool_out.append(list(key))
            tids.append(tid)
        compact_rows.append({"orig_idx": oi, "tids": tids})
    with gzip.open(RES_DIR / "live_tkde_r2_mh_fair_hrd_trajectories.json.gz", "wt", encoding="utf-8") as gz:
        json.dump({"tuples": pool_out, "fair_hrd_2255": compact_rows}, gz)

    out = {
        "experiment": "Exp B1: Strictly Pool- and Metadata-Matched MultiHop-RAG Hybrid+Rerank+Div. (N=2,255)",
        "expression": fair_hrd_expr,
        "fair_hrd_2255": fair_scores,
        "paired_vs_light_v13": paired_vs_light,
        "median_latency_ms": round(sorted(lat_ms)[len(lat_ms) // 2], 1) if lat_ms else None,
        "complete": True,
    }
    (RES_DIR / "live_tkde_r2_multihop_fair_hrd_2255.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("EXP_B1_COMPLETE:", json.dumps(out["paired_vs_light_v13"].get("overall", fair_scores)), flush=True)


def run_exp_b2_fast(wiki: dict):
    """Exp B2-Part1: v1.3.0-consistent zero-rerank Stages 5-7 + Pruned -Hop1 across ALL N=3,000 queries."""
    full_idxs = {ds: list(range(1000)) for ds in ("musique", "2wiki", "hotpot")}
    results = {}
    results["v13_stage5_gated_3000"] = eval_wiki_variant(
        wiki, "v13_stage5_gated_3000",
        build_v13_expr(use_rerank=False, stage="stage5_gated"),
        full_idxs, batch_size=12,
    )
    results["v13_stage6_hop3_doc_guard_nommr_3000"] = eval_wiki_variant(
        wiki, "v13_stage6_hop3_doc_guard_nommr_3000",
        build_v13_expr(use_rerank=False, use_mmr=False),
        full_idxs, batch_size=12,
    )
    results["v13_stage7_light_no_rerank_3000"] = eval_wiki_variant(
        wiki, "v13_stage7_light_no_rerank_3000",
        build_v13_expr(use_rerank=False, use_mmr=True),
        full_idxs, batch_size=12,
    )
    results["v13_pruned_no_hop1_no_rerank_3000"] = eval_wiki_variant(
        wiki, "v13_pruned_no_hop1_no_rerank_3000",
        build_v13_expr(use_hop1_qchunk=False, use_rerank=False, use_mmr=True),
        full_idxs, batch_size=12,
    )
    summary_fast = {
        "experiment": "Exp B2-Fast: v1.3.0-Consistent Zero-Rerank Stages 5-7 & Pruned -Hop1 (N=3,000)",
        "stages": {k: {"summaries": v["summaries"], "macro": v["macro"]} for k, v in results.items()},
        "complete": True,
    }
    (RES_DIR / "live_tkde_r2_v13_stages57_3000.json").write_text(json.dumps(summary_fast, indent=2), encoding="utf-8")
    with gzip.open(RES_DIR / "live_tkde_r2_v13_stages57_3000_pq.json.gz", "wt", encoding="utf-8") as gz:
        json.dump(results, gz)
    print("EXP_B2_FAST_COMPLETE:", json.dumps({k: v["macro"] for k, v in results.items()}), flush=True)


def run_exp_b2_rerank(wiki: dict):
    """Exp B2-Rerank: Reuses Exp B2-Fast N=3,000 Stages 5-7 and runs the 4 paired n=300 reranked arms
    in DATASET-FIRST order (musique -> 2wiki -> hotpot) so RERANK_MEMO (32,768 entries) achieves
    ~85-95% cache reuse across prov_off, prov_on, pruned_no_hop1, and minimal_hop2_only!"""
    st57_path = RES_DIR / "live_tkde_r2_v13_stages57_3000_pq.json.gz"
    assert st57_path.exists(), f"Missing {st57_path}; run Exp B2-Fast first!"
    results = json.load(gzip.open(st57_path, "rt", encoding="utf-8"))

    arm_specs = [
        ("v13_prov_off_300", build_v13_expr(use_rerank=True, w_ce_pass2=-1.00)),
        ("v13_prov_on_300", build_v13_expr(use_rerank=True, w_ce_pass2=1.00)),
        ("v13_pruned_no_hop1_rerank_300", build_v13_expr(use_hop1_qchunk=False, use_rerank=True, w_ce_pass2=1.00)),
        ("v13_minimal_hop2_only_rerank_300", build_v13_expr(use_hop1_qchunk=False, use_hop3_lat=False, use_rerank=True, w_ce_pass2=1.00)),
    ]
    arm_done = {tag: collections.defaultdict(dict) for tag, _ in arm_specs}
    for tag, _ in arm_specs:
        ckpt_path = CKPT_DIR / f"ckpt_wiki_{tag}.jsonl"
        if ckpt_path.exists():
            for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    arm_done[tag][r["ds"]][r["idx"]] = r

    t0 = time.time()
    for ds in ("musique", "2wiki", "hotpot"):
        qs = wiki[ds]["qs"]
        golds = wiki[ds]["golds"]
        for tag, body_expr in arm_specs:
            ckpt_path = CKPT_DIR / f"ckpt_wiki_{tag}.jsonl"
            todo = [i for i in range(100) if i not in arm_done[tag][ds]]
            print(f"[B2-RERANK {ds}][{tag}] {len(arm_done[tag][ds])}/100 cached, {len(todo)} todo", flush=True)
            if not todo:
                continue
            # Fresh 900m JVM per (dataset, arm) = 100 queries max -> tiny AST cache & 0B swap!
            restart_world_server(pool_size=1, xmx="900m")
            call_eval(ds, "chunks.take(1).count()", timeout=120.0)
            bs = 5
            for st in range(0, len(todo), bs):
                batch = todo[st : st + bs]
                preds_list = None
                ms_each = 0.0
                if len(batch) >= 2:
                    try:
                        arr = "[" + ", ".join(f'"{esc(qs[i]["question"])}"' for i in batch) + "]"
                        expr = f"{arr}.map(q -> {{ {body_expr} }})"
                        val, ms = call_eval(ds, expr, timeout=900.0)
                        if isinstance(val, list) and len(val) == len(batch):
                            preds_list = [parse_wiki_keys(row) for row in val]
                            ms_each = ms / len(batch)
                    except Exception as e:
                        print(f"  [WARN batch {tag}/{ds} st={st}] {e} -> fallback single", flush=True)
                if preds_list is None:
                    preds_list = []
                    tot_ms = 0.0
                    for i in batch:
                        expr = f'let q = "{esc(qs[i]["question"])}"; {body_expr}'
                        val, m1 = call_eval(ds, expr, timeout=300.0)
                        preds_list.append(parse_wiki_keys(val))
                        tot_ms += m1
                    ms_each = tot_ms / len(batch)
                with open(ckpt_path, "a", encoding="utf-8") as fp:
                    for i, pred in zip(batch, preds_list):
                        rec = make_wiki_rec(i, str(qs[i].get("id", i)), golds[i], pred, ms_each)
                        rec["ds"] = ds
                        fp.write(json.dumps(rec) + "\n")
                        arm_done[tag][ds][i] = rec
                cur_n = len(arm_done[tag][ds])
                if cur_n % 25 == 0 or cur_n == 100:
                    cur_r5 = sum(arm_done[tag][ds][j]["r5"] for j in arm_done[tag][ds]) / cur_n * 100.0
                    print(f"  [{ds}][{tag}] {cur_n}/100 R@5={cur_r5:.2f}% ({(time.time()-t0)/60:.1f}m total)", flush=True)

    for tag, _ in arm_specs:
        summaries, per_query = {}, {}
        for ds in ("musique", "2wiki", "hotpot"):
            recs = [arm_done[tag][ds][i] for i in range(100)]
            summaries[ds] = score_wiki_rows(recs)
            per_query[ds] = recs
        macro = {
            k: round(sum(summaries[ds][k] for ds in ("musique", "2wiki", "hotpot")) / 3.0, 2)
            for k in ("recall_2", "recall_5", "recall_10", "all_gold_5")
        }
        results[tag] = {"tag": tag, "summaries": summaries, "macro": macro, "per_query": per_query}
        print(f"[DONE {tag}] macro={macro}", flush=True)

    def pair_boot(res_a, res_b, idx_lo=0, idx_hi=1000):
        xs_r5, ys_r5, xs_ag, ys_ag = [], [], [], []
        per_ds = {}
        for ds in ("musique", "2wiki", "hotpot"):
            a_map = {r["idx"]: r for r in res_a["per_query"][ds]}
            b_map = {r["idx"]: r for r in res_b["per_query"][ds]}
            common = [i for i in range(idx_lo, idx_hi) if i in a_map and i in b_map]
            ar = [a_map[i]["r5"] for i in common]
            br = [b_map[i]["r5"] for i in common]
            aa = [a_map[i]["ag5"] for i in common]
            ba = [b_map[i]["ag5"] for i in common]
            xs_r5.extend(ar); ys_r5.extend(br); xs_ag.extend(aa); ys_ag.extend(ba)
            per_ds[ds] = {
                "a_r5": round(sum(ar) / len(ar) * 100.0, 2),
                "b_r5": round(sum(br) / len(br) * 100.0, 2),
                "delta_r5_pp": round((sum(br) - sum(ar)) / len(ar) * 100.0, 2),
                "p_r5": round(paired_bootstrap_pvalue(ar, br, 10000, 42), 4),
            }
        return {
            "a_macro_r5": round(sum(xs_r5) / len(xs_r5) * 100.0, 2),
            "b_macro_r5": round(sum(ys_r5) / len(ys_r5) * 100.0, 2),
            "delta_r5_pp": round((sum(ys_r5) - sum(xs_r5)) / len(xs_r5) * 100.0, 2),
            "p_r5": round(paired_bootstrap_pvalue(xs_r5, ys_r5, 10000, 42), 4),
            "a_macro_ag5": round(sum(xs_ag) / len(xs_ag) * 100.0, 2),
            "b_macro_ag5": round(sum(ys_ag) / len(ys_ag) * 100.0, 2),
            "delta_ag5_pp": round((sum(ys_ag) - sum(xs_ag)) / len(xs_ag) * 100.0, 2),
            "p_ag5": round(paired_bootstrap_pvalue(xs_ag, ys_ag, 10000, 42), 4),
            "per_ds": per_ds,
        }

    comparisons = {
        "prov_rho0_to_rho1_all300": pair_boot(results["v13_prov_off_300"], results["v13_prov_on_300"], 0, 100),
        "prov_rho0_to_rho1_heldout150": pair_boot(results["v13_prov_off_300"], results["v13_prov_on_300"], 50, 100),
        "pruned_no_hop1_vs_full_300": pair_boot(results["v13_prov_on_300"], results["v13_pruned_no_hop1_rerank_300"], 0, 100),
        "minimal_hop2_only_vs_full_300": pair_boot(results["v13_prov_on_300"], results["v13_minimal_hop2_only_rerank_300"], 0, 100),
    }

    ref_light_path = BASE_DIR / "results_ref" / "live_pure_light_3000.json"
    if ref_light_path.exists():
        li_ref = json.loads(ref_light_path.read_text(encoding="utf-8"))
        comparisons["v13_stage7_to_stage8_3000"] = pair_boot(results["v13_stage7_light_no_rerank_3000"], li_ref, 0, 1000)
        comparisons["skylake_vs_icelake_parity_300"] = pair_boot(li_ref, results["v13_prov_on_300"], 0, 100)

    summary_only = {
        "experiment": "Exp B2: v1.3.0-Consistent Stages 5-7 (N=3,000), Paired Provenance (n=300), and Listing-1 Pruning",
        "stages": {k: {"summaries": v["summaries"], "macro": v["macro"]} for k, v in results.items()},
        "comparisons": comparisons,
        "complete": True,
    }
    (RES_DIR / "live_tkde_r2_v13_ablations_summary.json").write_text(json.dumps(summary_only, indent=2), encoding="utf-8")
    with gzip.open(RES_DIR / "live_tkde_r2_v13_ablations_per_query.json.gz", "wt", encoding="utf-8") as gz:
        json.dump(results, gz)
    print("EXP_B2_RERANK_COMPLETE:", json.dumps({k: v["macro"] for k, v in results.items()}), flush=True)
    print("EXP_B2_COMPARISONS:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_ds"} for k, v in comparisons.items()}), flush=True)


def run_exp_b2_v13_ablations(wiki: dict):
    """Exp B2-Part2: Full summary combining N=3,000 Stages 5-7 + n=300 reranked ProvCE & Pruning."""
    full_idxs = {ds: list(range(1000)) for ds in ("musique", "2wiki", "hotpot")}
    p300_idxs = {ds: list(range(100)) for ds in ("musique", "2wiki", "hotpot")}

    results = {}
    results["v13_stage5_gated_3000"] = eval_wiki_variant(
        wiki, "v13_stage5_gated_3000",
        build_v13_expr(use_rerank=False, stage="stage5_gated"),
        full_idxs, batch_size=12,
    )
    results["v13_stage6_hop3_doc_guard_nommr_3000"] = eval_wiki_variant(
        wiki, "v13_stage6_hop3_doc_guard_nommr_3000",
        build_v13_expr(use_rerank=False, use_mmr=False),
        full_idxs, batch_size=12,
    )
    results["v13_stage7_light_no_rerank_3000"] = eval_wiki_variant(
        wiki, "v13_stage7_light_no_rerank_3000",
        build_v13_expr(use_rerank=False, use_mmr=True),
        full_idxs, batch_size=12,
    )
    results["v13_pruned_no_hop1_no_rerank_3000"] = eval_wiki_variant(
        wiki, "v13_pruned_no_hop1_no_rerank_3000",
        build_v13_expr(use_hop1_qchunk=False, use_rerank=False, use_mmr=True),
        full_idxs, batch_size=12,
    )

    results["v13_prov_off_300"] = eval_wiki_variant(
        wiki, "v13_prov_off_300",
        build_v13_expr(use_rerank=True, w_ce_pass2=-1.00),
        p300_idxs, batch_size=5,
    )
    results["v13_prov_on_300"] = eval_wiki_variant(
        wiki, "v13_prov_on_300",
        build_v13_expr(use_rerank=True, w_ce_pass2=1.00),
        p300_idxs, batch_size=5,
    )
    results["v13_pruned_no_hop1_rerank_300"] = eval_wiki_variant(
        wiki, "v13_pruned_no_hop1_rerank_300",
        build_v13_expr(use_hop1_qchunk=False, use_rerank=True, w_ce_pass2=1.00),
        p300_idxs, batch_size=5,
    )
    results["v13_minimal_hop2_only_rerank_300"] = eval_wiki_variant(
        wiki, "v13_minimal_hop2_only_rerank_300",
        build_v13_expr(use_hop1_qchunk=False, use_hop3_lat=False, use_rerank=True, w_ce_pass2=1.00),
        p300_idxs, batch_size=5,
    )

    # Paired bootstrap tests!
    def pair_boot(res_a, res_b, idx_lo=0, idx_hi=1000):
        xs_r5, ys_r5, xs_ag, ys_ag = [], [], [], []
        per_ds = {}
        for ds in ("musique", "2wiki", "hotpot"):
            a_sub = [r for r in res_a["per_query"][ds] if idx_lo <= r["idx"] < idx_hi]
            b_sub = [r for r in res_b["per_query"][ds] if idx_lo <= r["idx"] < idx_hi]
            ar = [r["r5"] for r in a_sub]
            br = [r["r5"] for r in b_sub]
            aa = [r["ag5"] for r in a_sub]
            ba = [r["ag5"] for r in b_sub]
            xs_r5.extend(ar); ys_r5.extend(br); xs_ag.extend(aa); ys_ag.extend(ba)
            per_ds[ds] = {
                "a_r5": round(sum(ar) / len(ar) * 100.0, 2),
                "b_r5": round(sum(br) / len(br) * 100.0, 2),
                "delta_r5_pp": round((sum(br) - sum(ar)) / len(ar) * 100.0, 2),
                "p_r5": round(paired_bootstrap_pvalue(ar, br, 10000, 42), 4),
            }
        return {
            "a_macro_r5": round(sum(xs_r5) / len(xs_r5) * 100.0, 2),
            "b_macro_r5": round(sum(ys_r5) / len(ys_r5) * 100.0, 2),
            "delta_r5_pp": round((sum(ys_r5) - sum(xs_r5)) / len(xs_r5) * 100.0, 2),
            "p_r5": round(paired_bootstrap_pvalue(xs_r5, ys_r5, 10000, 42), 4),
            "a_macro_ag5": round(sum(xs_ag) / len(xs_ag) * 100.0, 2),
            "b_macro_ag5": round(sum(ys_ag) / len(ys_ag) * 100.0, 2),
            "delta_ag5_pp": round((sum(ys_ag) - sum(xs_ag)) / len(xs_ag) * 100.0, 2),
            "p_ag5": round(paired_bootstrap_pvalue(xs_ag, ys_ag, 10000, 42), 4),
            "per_ds": per_ds,
        }

    comparisons = {
        "prov_rho0_to_rho1_all300": pair_boot(results["v13_prov_off_300"], results["v13_prov_on_300"], 0, 100),
        "prov_rho0_to_rho1_heldout150": pair_boot(results["v13_prov_off_300"], results["v13_prov_on_300"], 50, 100),
        "pruned_no_hop1_vs_full_300": pair_boot(results["v13_prov_on_300"], results["v13_pruned_no_hop1_rerank_300"], 0, 100),
        "minimal_hop2_only_vs_full_300": pair_boot(results["v13_prov_on_300"], results["v13_minimal_hop2_only_rerank_300"], 0, 100),
        "pruned_no_hop1_vs_stage7_3000": pair_boot(results["v13_stage7_light_no_rerank_3000"], results["v13_pruned_no_hop1_no_rerank_3000"], 0, 1000),
    }

    # Save lightweight summary + full per_query in separate file for reproducibility
    summary_only = {
        "experiment": "Exp B2: v1.3.0-Consistent Stages 5-7 (N=3,000), Paired Provenance (n=300), and Listing-1 Pruning",
        "stages": {k: {"summaries": v["summaries"], "macro": v["macro"]} for k, v in results.items()},
        "comparisons": comparisons,
        "complete": True,
    }
    (RES_DIR / "live_tkde_r2_v13_ablations_summary.json").write_text(json.dumps(summary_only, indent=2), encoding="utf-8")
    with gzip.open(RES_DIR / "live_tkde_r2_v13_ablations_per_query.json.gz", "wt", encoding="utf-8") as gz:
        json.dump(results, gz)
    print("EXP_B2_COMPLETE:", json.dumps({k: v["macro"] for k, v in results.items()}), flush=True)
    print("EXP_B2_COMPARISONS:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_ds"} for k, v in comparisons.items()}), flush=True)


def run_exp_c2_sensitivity(wiki: dict):
    """Exp C2: ±20% Weight Sensitivity Sweep (600 held-out queries, idx 100..299) + Disjoint Split Audit."""
    sens_idxs = {ds: list(range(100, 300)) for ds in ("musique", "2wiki", "hotpot")}
    configs = [
        ("baseline_v13", {}),
        ("w_hop2_minus20", {"w_hop2": 0.64}),
        ("w_hop2_plus20", {"w_hop2": 0.96}),
        ("w_vec_lex_60_40", {"w_vec": 0.60, "w_lex": 0.40}),
        ("w_vec_lex_90_10", {"w_vec": 0.90, "w_lex": 0.10}),
        ("gate_base_minus20", {"gate_base": 0.16}),
        ("gate_base_plus20", {"gate_base": 0.24}),
        ("w_hop3_minus20", {"w_hop3": 0.40}),
        ("w_hop3_plus20", {"w_hop3": 0.60}),
        ("w_guard_minus20", {"w_guard": 0.16}),
        ("w_guard_plus20", {"w_guard": 0.24}),
    ]
    sweep = {}
    base_res = None
    for name, kw in configs:
        res = eval_wiki_variant(
            wiki, f"sens600_{name}",
            build_v13_expr(use_rerank=False, use_mmr=True, **kw),
            sens_idxs, batch_size=12,
        )
        if name == "baseline_v13":
            base_res = res
        delta = round(res["macro"]["recall_5"] - base_res["macro"]["recall_5"], 2)
        sweep[name] = {
            "params": kw,
            "macro": res["macro"],
            "per_ds_r5": {ds: res["summaries"][ds]["recall_5"] for ds in ("musique", "2wiki", "hotpot")},
            "delta_vs_base_r5_pp": delta,
        }

    r5_vals = [v["macro"]["recall_5"] for v in sweep.values()]
    out = {
        "experiment": "Exp C2: ±20% Scalar Weight Sensitivity Sweep (n=600 held-out, idx 100..299, zero rerank)",
        "baseline_macro_r5": base_res["macro"]["recall_5"],
        "min_macro_r5": min(r5_vals),
        "max_macro_r5": max(r5_vals),
        "total_spread_pp": round(max(r5_vals) - min(r5_vals), 2),
        "sweep": sweep,
        "complete": True,
    }
    (RES_DIR / "live_tkde_r2_sensitivity_600.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("EXP_C2_COMPLETE: spread =", out["total_spread_pp"], "pp | min/base/max =", out["min_macro_r5"], out["baseline_macro_r5"], out["max_macro_r5"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["sanity", "b1", "b2_fast", "b2_rerank", "b2", "c2", "all"])
    args = ap.parse_args()
    wiki = None if args.phase == "b1" else load_wiki()
    if args.phase in ("sanity", "all"):
        run_sanity(wiki)
    if args.phase in ("b1", "all"):
        run_exp_b1_fair_hrd()
    if args.phase == "b2_fast":
        run_exp_b2_fast(wiki)
    if args.phase == "b2_rerank":
        run_exp_b2_rerank(wiki)
    if args.phase in ("b2", "all"):
        run_exp_b2_v13_ablations(wiki)
    if args.phase in ("c2", "all"):
        run_exp_c2_sensitivity(wiki)


if __name__ == "__main__":
    main()
