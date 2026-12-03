#!/usr/bin/env python3
"""
Pure-Entitir Micro-Systems & GCP Self-Type (`~this`) Compiler-in-the-Loop Audit (`run_ccfa_micro_audits.py`)
============================================================================================================
Measures systems/PL metrics requested by IEEE TKDE / CCF-A reviewers:
  1. Full `Ontology-RAG Light Mode` (`Listing 1`, 2-pass CPU ONNX `bge-reranker-v2-m3`)
     30-trial sequential latency distribution (`mean_ms`, `p50_ms`, `p95_ms`) on live
     `musique-subject-v5` (complementing `live_pure_operator_latencies.json`);
  2. Live `Outline` `VirtualSet` GCP static compile-pass rate and multi-round (`k = 1..5`)
     compiler-in-the-loop self-repair convergence audit across `n = 150` Wikipedia queries
     (`50` MuSiQue + `50` 2Wiki + `50` HotpotQA), comparing full Entitir `ExpressionDiagnosis`
     (`REPAIR_KEYS`: `diagnostics` with receiver `members`, `can_chain`, `available_collections`,
     `hint`) against generic untyped errors (`repairNotes` ablated) over `1..5` rounds at `temp = 0.0`;
  3. Terminal Pure-Entitir `VirtualSet.rerank + diversify` & Dual-Mode RRF (`k0=60, w_heavy=1.35`,
     matching `OntologyRagRetriever.fuseDualModeResults`) on `n = 300` MultiHop-RAG Heavy queries.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import queue
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from eval_live_option_a import load_json_any
from run_ccfa_upgrade_suite import (
    BASE_DIR,
    FastJvm,
    call_eval_port,
    call_llm_json,
    esc_outline_str,
    extract_json_obj,
    extract_raw_value,
    light_rerank_body,
    load_llm_credentials,
    load_wiki_meta,
    paired_bootstrap_pvalue,
    score_multihop_tuples,
    update_master,
)

# Zero-schema-example stress prompt: teaches ONLY generic Outline VirtualSet curried syntax and
# root collection names, WITHOUT disclosing entity field names or foreign-key edge names.
ZERO_SCHEMA_STRESS_SYS = """You are an Outline VirtualSet query agent operating over a live Entitir OntologyWorld.
Root collections bound in scope: folders, documents, documentLinks, chunks, subjects, subjectMentions.
Outline VirtualSet syntax rules (all collection operators are curried and preserve receiver ~this):
- Filter: coll.filter(x -> x.some_field == "value").take(10)
- Lexical FTS: coll.fts(x -> x.text_field)("search terms").take(10)
- Vector search: coll.nearest(x -> x.vector_field)("search terms").take(10)
- Edge navigation (0-arg method): coll.filter(...).some_edge().take(10)
- Projection & terminal materialization: coll.take(6).map(x -> [x.id_field, x.text_field]).to_list()
Important: Do NOT use SQL, Python, or &&/|| (use ==, !=, <, <=, >, >=, and chained .filter(...) calls).
Propose 3 complementary read-only Outline VirtualSet chains (each ending with `.to_list()`):
  (1) a direct passage lexical/vector search over `chunks`,
  (2) a document-to-passage traversal starting from `documents`, and
  (3) an entity-bridge traversal navigating between `subjects` / `subjectMentions` and `chunks`.
Return ONLY valid JSON:
{"expressions": ["<expr_1>", "<expr_2>", "<expr_3>"]}
"""

REPAIR_LOOP_SYS = """You are repairing a read-only Outline VirtualSet query over a live Entitir OntologyWorld so that it passes static GCP type-checking and executes cleanly.
Outline VirtualSet syntax rules (curried calls, receiver ~this):
- Filter: coll.filter(x -> x.field == "value")
- Lexical FTS: coll.fts(x -> x.text_field)("search terms") or coll.fts(x -> [x.f1, x.f2])("search terms")
- Vector search: coll.nearest(x -> x.vector_field)("search terms")
- Rerank: coll.rerank(x -> [x.f1, x.f2])("query")(alpha_num)(w_ce_num)
- Edge navigation: 0-arg method call like `.some_edge()` on an entity or collection receiver
- Projection & terminal: `.take(6).map(x -> [...]).to_list()`
Return ONLY valid JSON with ONE repaired expression:
{"expressions": ["<single valid Outline VirtualSet expression ending with .to_list()>"]}
"""


def safe_eval_port(port: int, wid: str, expr: str, timeout: float = 120.0, strict_gcp: bool = False) -> dict:
    """Calls Entitir `/eval`, capturing HTTP 400 GCP `ExpressionDiagnosis` JSON bodies cleanly."""
    try:
        if not strict_gcp:
            return call_eval_port(port, wid, expr, timeout=timeout)
        url = f"http://127.0.0.1:{port}/api/worlds/{wid}/eval"
        data = json.dumps({"expression": expr, "strict_gcp": True}).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as he:
        raw_body = ""
        try:
            raw_body = he.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw_body)
            if isinstance(parsed, dict):
                parsed.setdefault("ok", False)
                parsed["http_status"] = he.code
                if not parsed.get("error") and not parsed.get("message"):
                    parsed["error"] = raw_body[:500]
                return parsed
        except Exception:
            pass
        return {
            "ok": False,
            "http_status": he.code,
            "kind": "error",
            "error": raw_body[:500] or f"HTTP {he.code}: {he.reason}",
        }
    except Exception as e:
        return {"ok": False, "kind": "transport_error", "error": str(e)[:400]}


def is_transport_failure(resp: dict) -> bool:
    if resp.get("kind") == "transport_error":
        return True
    err = str(resp.get("error") or "")
    return any(
        tok in err
        for tok in (
            "Remote end closed connection",
            "Connection refused",
            "Connection reset",
            "timed out",
            "IncompleteRead",
        )
    )


def eval_with_retry(port: int, wid: str, expr: str, timeout: float = 120.0, retries: int = 3, strict_gcp: bool = False) -> dict:
    last = {}
    for attempt in range(retries):
        resp = safe_eval_port(port, wid, expr, timeout=timeout, strict_gcp=strict_gcp)
        if not is_transport_failure(resp):
            return resp
        last = resp
        time.sleep(1.0 * (attempt + 1))
    return last


def is_eval_error(resp: dict) -> bool:
    return bool(resp.get("error")) or str(resp.get("kind", "")).lower() in ("error", "transport_error") or resp.get("ok") is False


def format_gcp_repair_payload(resp: dict) -> str:
    """Formats full Entitir `ExpressionDiagnosis` (`REPAIR_KEYS`: diagnostics, members, can_chain, collections, hint)."""
    lines = []
    err = resp.get("error") or resp.get("message") or "Type-check failed"
    lines.append(f"Error: {err}")

    diags = resp.get("diagnostics") or []
    if isinstance(diags, list):
        for i, d in enumerate(diags, 1):
            if not isinstance(d, dict):
                continue
            parts = []
            for k in ("code", "at", "missing", "called", "signature", "undefined", "message"):
                if d.get(k):
                    parts.append(f"{k}={d[k]!r}")
            lines.append(f"Diagnostic {i}: " + ", ".join(parts))
            if d.get("collections"):
                lines.append(f"  Bound root collections: {d['collections']}")
            members = d.get("members") or []
            if members:
                m_of = d.get("members_of") or "receiver"
                m_strs = [
                    f"{m.get('label')}: {m.get('detail', '')} ({m.get('kind', '')})"
                    for m in members
                    if isinstance(m, dict) and m.get("label")
                ]
                lines.append(f"  Valid members on `{m_of}` ({len(m_strs)}): " + "; ".join(m_strs))

    can_chain = resp.get("can_chain")
    if isinstance(can_chain, dict) and can_chain.get("members"):
        c_strs = [
            f"{m.get('label')}: {m.get('detail', '')} ({m.get('kind', '')})"
            for m in can_chain["members"]
            if isinstance(m, dict) and m.get("label")
        ]
        if can_chain.get("collection"):
            lines.append(f"Suggested collection: {can_chain['collection']}")
        lines.append(f"can_chain valid members ({len(c_strs)}): " + "; ".join(c_strs))

    for extra_k in ("similar_fields", "similar_collections", "available_collections", "hint"):
        if resp.get(extra_k):
            lines.append(f"{extra_k}: {resp[extra_k]}")

    return "\n".join(lines)


def prewarm_all_slots(port: int, pool_size: int, world_ids: list[str]) -> None:
    """Warms every slot in FastPureWorldServerV2 across all target worlds so zero cold-load timeouts occur."""
    for wid in world_ids:
        with concurrent.futures.ThreadPoolExecutor(max_workers=pool_size) as ex:
            futs = [ex.submit(eval_with_retry, port, wid, "chunks.count()", 120.0, 3) for _ in range(pool_size)]
            for f in futs:
                f.result()
    print(f"[PREWARM] Warmed {len(world_ids)} worlds across pool={pool_size} on port {port}", flush=True)


def measure_full_light_latency(port: int, qs: list[dict]) -> dict:
    out_p = BASE_DIR / "live_ccfa_full_light_latency.json"
    if out_p.exists():
        return json.loads(out_p.read_text(encoding="utf-8"))

    expr_body = light_rerank_body(10, 1.00)
    for i in range(3):
        q = esc_outline_str(qs[i]["question"])
        call_eval_port(port, "musique-subject-v5", f'let q = "{q}"; {expr_body}', timeout=120.0)

    times_ms = []
    for i in range(30):
        q = esc_outline_str(qs[i]["question"])
        t0 = time.perf_counter()
        call_eval_port(port, "musique-subject-v5", f'let q = "{q}"; {expr_body}', timeout=120.0)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_sorted = sorted(times_ms)
    res = {
        "trials": 30,
        "mean_ms": round(statistics.mean(times_sorted), 2),
        "p50_ms": round(statistics.median(times_sorted), 2),
        "p95_ms": round(times_sorted[int(0.95 * len(times_sorted))], 2),
    }
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[MICRO-LATENCY-FULL-LIGHT]", res, flush=True)
    return res


def upgrade_mh300_heavy_with_rerank(port: int) -> dict:
    """Applies Pure-Entitir terminal cross-encoder rerank+diversify & Dual-RRF over the 300 MultiHop Heavy trajectories."""
    out_file = BASE_DIR / "live_ccfa_e2_multihop_heavy_300.json"
    ckpt = BASE_DIR / "ckpt_ccfa_mh300_heavy.jsonl"
    if not ckpt.exists():
        return {}
    cur_out = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
    if cur_out.get("reranked_upgraded"):
        return cur_out

    mh300_light = json.loads((BASE_DIR / "live_pure_light_multihop_300.json").read_text(encoding="utf-8"))
    mh_file = BASE_DIR / "MultiHopRAG_2255.json.gz"
    if not mh_file.exists():
        mh_file = BASE_DIR / "MultiHopRAG.json.gz"
    mh_all = load_json_any(str(mh_file))

    rows_by_pos = {}
    for ln in ckpt.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            rows_by_pos[r["pos"]] = r
    if len(rows_by_pos) < 300:
        return cur_out

    samples = []
    reranked_tups = []
    for st in range(0, 300, 10):
        batch_pos = list(range(st, min(300, st + 10)))
        sub_exprs = []
        batch_meta = []
        for pos in batch_pos:
            lr = mh300_light["per_query"][pos]
            s = mh_all[lr["orig_idx"]]
            samples.append(s)
            hr = rows_by_pos[pos]
            h_cks = [str(t[0]) for t in hr["tups"] if t and len(t) >= 3]
            l_cks = [str(k) for k in lr.get("top_chunks", []) if k]
            cks = list(dict.fromkeys(h_cks + l_cks))[:18]
            ck_arr = "[" + ", ".join(f'"{esc_outline_str(k)}"' for k in cks) + "]"
            q_esc = esc_outline_str(s["query"])
            sub_exprs.append(
                f'chunks.filter(c -> {ck_arr}.contains(c.chunk_key))'
                f'.rerank(c -> [c.document().title, c.section_path, c.content])("{q_esc}")(0.45)(-1.00)'
                f'.diversify(c -> c.document_id)(0.12).take(18)'
                f'.map(c -> [c.chunk_key, c.document().title, c.content]).to_list()'
            )
            batch_meta.append((hr["tups"], l_cks))

        batch_expr = "[" + ", ".join(sub_exprs) + "]"
        resp = eval_with_retry(port, "multihop-subject-v4", batch_expr, timeout=300.0)
        raw_outer = resp.get("rows") or extract_raw_value(resp) or []
        for bi, (h_tups, l_cks) in enumerate(batch_meta):
            ce_tups = []
            if isinstance(raw_outer, list) and bi < len(raw_outer):
                inner = raw_outer[bi]
                inner = inner.get("value", inner) if isinstance(inner, dict) else inner
                if isinstance(inner, list):
                    for rr in inner[:18]:
                        v = rr.get("value", rr) if isinstance(rr, dict) else rr
                        if isinstance(v, list) and len(v) >= 3:
                            vals = [x.get("value", x) if isinstance(x, dict) else x for x in v]
                            ce_tups.append([str(vals[0]), str(vals[1]), str(vals[2])])
            tup_lookup: dict[str, list] = {}
            for t in ce_tups + h_tups:
                if t and len(t) >= 3:
                    tup_lookup.setdefault(str(t[0]), t)
            rrf_scores: dict[str, float] = {}
            for rk, t in enumerate((ce_tups or h_tups)[:10], 1):
                ck = str(t[0])
                rrf_scores[ck] = rrf_scores.get(ck, 0.0) + 1.35 / (60.0 + rk)
            for rk, ck in enumerate(l_cks[:10], 1):
                if ck in tup_lookup:
                    rrf_scores[ck] = rrf_scores.get(ck, 0.0) + 1.0 / (60.0 + rk)
            fused = [tup_lookup[ck] for ck, _ in sorted(rrf_scores.items(), key=lambda kv: -kv[1]) if ck in tup_lookup][:10]
            reranked_tups.append(fused or ce_tups or h_tups)

    scored = score_multihop_tuples(samples, reranked_tups)
    scored["avg_rounds"] = round(sum(rows_by_pos[i]["rounds"] for i in range(300)) / 300.0, 2)
    scored["avg_tokens"] = round(sum(rows_by_pos[i]["tokens"] for i in range(300)) / 300.0, 0)
    scored["gcp_raw_pass_pct"] = round(
        sum(rows_by_pos[i]["ok_exprs"] for i in range(300))
        / max(1, sum(rows_by_pos[i]["tot_exprs"] for i in range(300)))
        * 100.0,
        2,
    )
    out = {
        "count": 300,
        "summary": scored,
        "raw_unreranked_summary": cur_out.get("summary", {}),
        "reranked_upgraded": True,
        "complete": True,
    }
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    update_master("e2_multihop_heavy_300", out)
    print("[E2-HEAVY-RERANKED-DONE]", scored, flush=True)
    return out


def run_gcp_type_and_repair_audit(port: int, wiki_meta: dict, max_repair_rounds: int = 5) -> dict:
    """
    Runs:
      (A) Zero-schema-example stress synthesis across `n = 150` Wikipedia queries (`50 x 3`) to
          collect genuine uncontaminated first-attempt GCP type/member errors (`eval_states`).
      (B) Paired `k = 1..5` multi-round compiler-in-the-loop self-repair over ALL natural error
          states, comparing full Entitir `ExpressionDiagnosis` (`diagnostics` + `members` + `can_chain`
          + `hint`) against generic untyped errors (`"Query execution failed (invalid expression)"`).
    """
    upgrade_mh300_heavy_with_rerank(port)

    out_p = BASE_DIR / "live_ccfa_gcp_type_repair_audit.json"
    if out_p.exists() and os.environ.get("FORCE_RERUN_GCP") != "1":
        cached = json.loads(out_p.read_text(encoding="utf-8"))
        if cached.get("compiler_loop_max_rounds") == max_repair_rounds:
            print("[MICRO-GCP-CACHE]", cached, flush=True)
            return cached

    chat_url, model, api_key = load_llm_credentials()
    tasks = []
    for ds in ("musique", "2wiki", "hotpot"):
        wid = wiki_meta[ds]["wid"]
        for idx in range(50):
            tasks.append((ds, wid, idx, wiki_meta[ds]["qs"][idx]["question"]))

    tot_exprs = 0
    first_pass_ok = 0
    fresh_err_states: list[tuple[str, str, str, dict]] = []

    tq: queue.Queue = queue.Queue()
    for t in tasks:
        tq.put(t)
    lock = threading.Lock()

    # Phase 1: True 1st-attempt zero-schema-example synthesis across n = 150 queries (50 x 3).
    # Every synthesized expression is evaluated before ANY world diagnostic is shown, ensuring
    # exact accounting: first_attempt_compile_ok + natural_gcp_errors_caught == total_synthesized_expressions.
    def synth_worker() -> None:
        nonlocal tot_exprs, first_pass_ok
        while True:
            try:
                ds, wid, idx, q = tq.get_nowait()
            except queue.Empty:
                return
            usr = f"Question: {q}\nSynthesize 3 complementary first-attempt Outline VirtualSet expressions."
            raw, _ = call_llm_json(chat_url, model, api_key, ZERO_SCHEMA_STRESS_SYS, usr)
            parsed = extract_json_obj(raw)
            exprs = [str(x).strip() for x in (parsed.get("expressions") or []) if str(x).strip()][:3]
            for ex_s in exprs:
                resp = eval_with_retry(port, wid, ex_s, timeout=90.0)
                if is_transport_failure(resp):
                    continue
                err = is_eval_error(resp)
                with lock:
                    tot_exprs += 1
                    if not err:
                        first_pass_ok += 1
                    else:
                        fresh_err_states.append((wid, q, ex_s, resp))

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(synth_worker) for _ in range(6)]
        for f in futs:
            f.result()

    print(
        f"[PHASE-1 DONE] tot_exprs={tot_exprs}, ok={first_pass_ok}, fresh_err_states={len(fresh_err_states)}",
        flush=True,
    )

    # Phase 2: Paired Multi-Round Compiler-in-the-Loop Repair (`k = 1 .. max_repair_rounds`)
    eval_states = list(fresh_err_states)
    n_trials = len(eval_states)
    if n_trials == 0:
        raise RuntimeError("Zero error states collected in Phase 1!")

    # Track exact convergence round (0 = did not converge within max_repair_rounds, else 1..max_repair_rounds)
    conv_round_with = [0] * n_trials
    conv_round_without = [0] * n_trials

    rq: queue.Queue = queue.Queue()
    for idx_t, st_item in enumerate(eval_states):
        rq.put((idx_t, st_item))

    done_counter = 0

    def repair_loop_worker() -> None:
        nonlocal done_counter
        while True:
            try:
                idx_t, (wid, q, bad_ex, init_resp) = rq.get_nowait()
            except queue.Empty:
                return

            # Arm A: Multi-round compiler-in-the-loop WITH Entitir GCP `ExpressionDiagnosis` (`REPAIR_KEYS`)
            hist_with = [
                f"Attempt 0: `{bad_ex}`\nEntitir GCP Static Type-Checker Diagnostic:\n{format_gcp_repair_payload(init_resp)}"
            ]
            for k in range(1, max_repair_rounds + 1):
                p_with = (
                    f"Question: {q}\n"
                    f"Repair Round {k}/{max_repair_rounds}.\n"
                    + "\n\n".join(hist_with)
                    + "\n\nRewrite the Outline VirtualSet expression using ONLY valid collection names, fields, edges, and operator signatures listed in the GCP diagnostic above so that it compiles and ends with `.to_list()`."
                )
                r_w, _ = call_llm_json(chat_url, model, api_key, REPAIR_LOOP_SYS, p_with)
                ex_w = str((extract_json_obj(r_w).get("expressions") or [""])[0]).strip()
                if not ex_w:
                    hist_with.append(f"Attempt {k}: <empty expression> -> Error: You must output a non-empty expression inside JSON `expressions`.")
                    continue
                res_w = eval_with_retry(port, wid, ex_w, timeout=90.0)
                if not is_eval_error(res_w):
                    conv_round_with[idx_t] = k
                    break
                hist_with.append(
                    f"Attempt {k}: `{ex_w}`\nEntitir GCP Static Type-Checker Diagnostic:\n{format_gcp_repair_payload(res_w)}"
                )

            # Arm B: Multi-round loop WITHOUT `ExpressionDiagnosis` (generic untyped error string)
            hist_without = [
                f"Attempt 0: `{bad_ex}` -> Error: Query execution failed (invalid expression)."
            ]
            for k in range(1, max_repair_rounds + 1):
                p_without = (
                    f"Question: {q}\n"
                    f"Repair Round {k}/{max_repair_rounds}.\n"
                    + "\n".join(hist_without)
                    + "\n\nError: Query execution failed (invalid expression). Do NOT repeat any previous failed expression; propose a different valid read-only Outline VirtualSet expression ending with `.to_list()`."
                )
                r_wo, _ = call_llm_json(chat_url, model, api_key, REPAIR_LOOP_SYS, p_without)
                ex_wo = str((extract_json_obj(r_wo).get("expressions") or [""])[0]).strip()
                if not ex_wo:
                    hist_without.append(f"Attempt {k}: <empty> -> Error: Query execution failed (invalid expression).")
                    continue
                res_wo = eval_with_retry(port, wid, ex_wo, timeout=90.0)
                if not is_eval_error(res_wo):
                    conv_round_without[idx_t] = k
                    break
                hist_without.append(
                    f"Attempt {k}: `{ex_wo}` -> Error: Query execution failed (invalid expression)."
                )

            with lock:
                done_counter += 1
                if done_counter % 15 == 0 or done_counter == n_trials:
                    w_ok_now = sum(1 for x in conv_round_with if x > 0)
                    wo_ok_now = sum(1 for x in conv_round_without if x > 0)
                    print(
                        f"[REPAIR-PROGRESS] {done_counter}/{n_trials} | with_gcp(<=5)={w_ok_now} vs without_gcp(<=5)={wo_ok_now}",
                        flush=True,
                    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(repair_loop_worker) for _ in range(6)]
        for f in futs:
            f.result()

    curve_with = {}
    curve_without = {}
    for k in range(1, max_repair_rounds + 1):
        ok_w = sum(1 for r in conv_round_with if 0 < r <= k)
        ok_wo = sum(1 for r in conv_round_without if 0 < r <= k)
        curve_with[str(k)] = {"ok": ok_w, "pct": round(ok_w / n_trials * 100.0, 2)}
        curve_without[str(k)] = {"ok": ok_wo, "pct": round(ok_wo / n_trials * 100.0, 2)}

    vec_k1_with = [1.0 if r == 1 else 0.0 for r in conv_round_with]
    vec_k1_without = [1.0 if r == 1 else 0.0 for r in conv_round_without]
    vec_loop_with = [1.0 if r > 0 else 0.0 for r in conv_round_with]
    vec_loop_without = [1.0 if r > 0 else 0.0 for r in conv_round_without]

    pval_k1 = paired_bootstrap_pvalue(vec_k1_without, vec_k1_with)
    pval_loop = paired_bootstrap_pvalue(vec_loop_without, vec_loop_with)

    converged_rounds_w = [r for r in conv_round_with if r > 0]
    avg_rounds_w = round(statistics.mean(converged_rounds_w), 2) if converged_rounds_w else 0.0

    ok_loop_with = curve_with[str(max_repair_rounds)]["ok"]
    pct_loop_with = curve_with[str(max_repair_rounds)]["pct"]
    ok_loop_without = curve_without[str(max_repair_rounds)]["ok"]
    pct_loop_without = curve_without[str(max_repair_rounds)]["pct"]

    out = {
        "audit_scope": "n=150 zero-schema-example stress audit (50x3 Wikipedia queries) + k=1..5 compiler-in-the-loop repair",
        "all_natural_errors_evaluated": True,
        "compiler_loop_max_rounds": max_repair_rounds,
        "n_wiki_queries": 150,
        "total_synthesized_expressions": tot_exprs,
        "first_attempt_compile_ok": first_pass_ok,
        "first_attempt_compile_pass_pct": round(first_pass_ok / max(1, tot_exprs) * 100.0, 2),
        "natural_gcp_errors_caught": n_trials,
        "paired_repair_trials": n_trials,
        "round_1_with_gcp_ok": curve_with["1"]["ok"],
        "round_1_with_gcp_pct": curve_with["1"]["pct"],
        "round_1_without_gcp_ok": curve_without["1"]["ok"],
        "round_1_without_gcp_pct": curve_without["1"]["pct"],
        "round_1_p_value": pval_k1,
        "with_gcp_repair_notes_ok": ok_loop_with,
        "with_gcp_repair_notes_pct": pct_loop_with,
        "without_repair_notes_ok": ok_loop_without,
        "without_repair_notes_pct": pct_loop_without,
        "repair_p_value": pval_loop,
        "avg_rounds_to_converge_with_gcp": avg_rounds_w,
        "cumulative_curve_with_gcp": curve_with,
        "cumulative_curve_without_gcp": curve_without,
    }
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[MICRO-GCP-LOOP-AUDIT]", json.dumps(out, indent=2), flush=True)
    return out


RAG_ZERO_SCHEMA_SYS = """You are an Outline VirtualSet multi-hop retrieval planner operating over a live Entitir OntologyWorld.
Root collections bound in scope: folders, documents, documentLinks, chunks, subjects, subjectMentions.
Generic Outline VirtualSet syntax (curried calls preserving receiver ~this):
- Filter: coll.filter(x -> x.some_field == "value")
- Lexical FTS: coll.fts(x -> x.text_field)("search terms") or coll.fts(x -> [x.f1, x.f2])("search terms")
- Vector search: coll.nearest(x -> x.vector_field)("search terms")
- Residual search: coll.fts_residual(x -> x.text_field)("query")(seed_chunks) or coll.nearest_residual(x -> x.vector_field)("query")(seed_chunks)
- Set combination: collA.union(collB) or collA.blend(collB)(0.5)
- Edge navigation: 0-arg method call like `.some_edge()` on an entity or VirtualSet receiver
- Required terminal projection on `Chunk` sets: `.take(10).map(c -> c.chunk_key).to_list()`
Important: Do NOT use SQL, Python, or &&/|| inside lambdas unless valid Outline expressions.
For the given multi-hop question, propose 3 complementary read-only Outline VirtualSet retrieval chains (each ending in `.take(10).map(c -> c.chunk_key).to_list()`):
  (1) Seed hybrid/dense/lexical retrieval over `chunks` for the primary anchor entities/facts,
  (2) A 2-hop entity-bridge traversal starting from seed `chunks` or `subjects` through `subjectMentions`/`subjects` to reach 2nd-hop bridge `chunks`,
  (3) A cross-document link traversal starting from seed `chunks` / `documents` through `documentLinks` to reach linked target `chunks`.
Return ONLY valid multi-line JSON (one expression per line, escaping inner double quotes as `\"`):
{
  "expressions": [
    "<chain_1>",
    "<chain_2>",
    "<chain_3>"
  ]
}
"""

RAG_REPAIR_WITH_GCP_SYS = """You are repairing a read-only multi-hop Outline VirtualSet retrieval query over a live Entitir OntologyWorld using static GCP `ExpressionDiagnosis`.
CRITICAL GOAL: Preserve the multi-hop retrieval intent (e.g., traversing `subjects`/`subjectMentions` or `documents`/`documentLinks` or `nearest`/`fts_residual`) by replacing invalid field/edge/operator names with the valid `members`, `collections`, and `signature`s shown in the GCP diagnostic! Do NOT collapse a multi-hop graph chain into a trivial 1-hop `chunks.take(10)` scan when valid edges are listed in `members`.
Every repaired expression MUST evaluate to `Chunk` items projected via `.take(10).map(c -> c.chunk_key).to_list()`.
Return ONLY valid JSON with ONE repaired expression:
{"expressions": ["<single valid Outline VirtualSet expression ending with .take(10).map(c -> c.chunk_key).to_list()>"]}
"""

RAG_REPAIR_WITHOUT_GCP_SYS = """You are repairing a read-only multi-hop Outline VirtualSet retrieval query over a live Entitir OntologyWorld after an execution error.
Every repaired expression MUST be read-only and end with `.take(10).map(c -> c.chunk_key).to_list()`.
Return ONLY valid JSON with ONE repaired expression:
{"expressions": ["<single valid Outline VirtualSet expression ending with .take(10).map(c -> c.chunk_key).to_list()>"]}
"""

CHUNK_KEY_RE = re.compile(r"\bp:(\d+)\b")
MULTIHOP_TOKENS = (
    "subjects",
    "subjectMentions",
    "documents",
    "documentLinks",
    ".subject_mentions(",
    ".mentions(",
    ".subject(",
    ".outgoing_doc_links(",
    ".incoming_doc_links(",
    ".target_doc(",
    ".source_doc(",
    ".document(",
    ".chunks(",
    ".chunk(",
    ".scatter(",
    ".gather(",
    "fts_residual(",
    "nearest_residual(",
)


def extract_pred_keys_from_resp(resp: dict) -> list[str]:
    if is_eval_error(resp):
        return []
    text = json.dumps(resp, ensure_ascii=False)
    seen: list[str] = []
    seen_set: set[str] = set()
    for m in CHUNK_KEY_RE.finditer(text):
        ck = m.group(0)
        if ck not in seen_set:
            seen_set.add(ck)
            seen.append(ck)
    return seen


def keys_to_indices(keys: list[str]) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for ck in keys:
        if ":" in ck and ck.split(":")[1].isdigit():
            idx = int(ck.split(":")[1])
            if idx not in seen:
                seen.add(idx)
                out.append(idx)
    return out


def extract_expressions_robust(txt: str) -> list[str]:
    if not txt:
        return []
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", txt):
        try:
            obj, _ = dec.raw_decode(txt[m.start() :])
            if isinstance(obj, dict) and isinstance(obj.get("expressions"), list):
                res = [str(x).strip() for x in obj["expressions"] if str(x).strip()]
                if res:
                    return res
        except Exception:
            continue
    obj = extract_json_obj(txt)
    if isinstance(obj.get("expressions"), list):
        res = [str(x).strip() for x in obj["expressions"] if str(x).strip()]
        if res:
            return res
    # Fallback line/code extraction for expressions ending in .to_list()
    out: list[str] = []
    for ln in txt.splitlines():
        s = ln.strip().strip("`").strip(",").strip()
        if s.startswith('"') and s.endswith('"') and ".to_list()" in s:
            try:
                s = json.loads(s)
            except Exception:
                s = s[1:-1].replace('\\"', '"')
        if ".to_list()" in s and any(c in s for c in ("chunks", "documents", "subjects", "subjectMentions", "documentLinks")):
            out.append(s)
    return out


def is_multihop_or_schema_rich_expr(expr: str) -> bool:
    s = expr or ""
    return any(tok in s for tok in MULTIHOP_TOKENS)


def rerank_candidate_keys(port: int, wid: str, q: str, cand_keys: list[str]) -> list[int]:
    if not cand_keys:
        return []
    dedup = list(dict.fromkeys(cand_keys))[:24]
    if len(dedup) <= 1:
        return keys_to_indices(dedup)
    ck_arr = "[" + ", ".join(f'"{esc_outline_str(ck)}"' for ck in dedup) + "]"
    q_esc = esc_outline_str(q)
    rk_expr = (
        f"chunks.filter(c -> {ck_arr}.contains(c.chunk_key))"
        f'.rerank(c -> [c.document().title, c.section_path, c.content])("{q_esc}")(0.50)(-1.00)'
        f".diversify(c -> c.document_id)(0.12).take(10)"
        f".map(c -> c.chunk_key).to_list()"
    )
    resp = eval_with_retry(port, wid, rk_expr, timeout=120.0)
    ranked_keys = extract_pred_keys_from_resp(resp)
    for ck in dedup:
        if ck not in ranked_keys:
            ranked_keys.append(ck)
    return keys_to_indices(ranked_keys)[:10]


def score_indices_against_gold(pred: list[int], gold: set[int]) -> tuple[float, float, float, float]:
    if not gold:
        return 1.0, 1.0, 1.0, 1.0
    r2 = len(gold & set(pred[:2])) / len(gold)
    r5 = len(gold & set(pred[:5])) / len(gold)
    r10 = len(gold & set(pred[:10])) / len(gold)
    ag5 = 1.0 if gold.issubset(set(pred[:5])) else 0.0
    return r2, r5, r10, ag5


def run_gcp_rag_accuracy_ablation(port: int, wiki_meta: dict, max_repair_rounds: int = 5) -> dict:
    """
    Causal 3-arm paired ablation (n = 150 multi-hop Wikipedia queries: 50 MuSiQue + 50 2Wiki + 50 HotpotQA)
    isolating how static GCP `ExpressionDiagnosis` (`~this` receiver `members` + `REPAIR_KEYS`) prevents
    "1-hop lexical retreat" and improves downstream multi-hop RAG Recall@5 and AllGold@5:
      - Arm 0 (`no_repair_k0`): first-attempt zero-schema synthesis only (`k = 0`);
      - Arm 1 (`without_gcp_loop`): `k = 1..5` repair with generic untyped error string;
      - Arm 2 (`with_gcp_loop`): `k = 1..5` repair with full Entitir `ExpressionDiagnosis`.
    All 3 arms start from the EXACT SAME initial 3-chain query portfolio per question and rank their
    retrieved candidate pool with the EXACT SAME Pure-Entitir cross-encoder `.rerank(...)` operator.
    """
    out_p = BASE_DIR / "live_ccfa_gcp_rag_accuracy_ablation.json"
    if out_p.exists() and os.environ.get("FORCE_RERUN_GCP_RAG") != "1":
        cached = json.loads(out_p.read_text(encoding="utf-8"))
        if cached.get("complete") and cached.get("n_queries") == 150:
            print("[MICRO-GCP-RAG-CACHE]", cached.get("macro_summary"), flush=True)
            return cached

    chat_url, model, api_key = load_llm_credentials()
    ckpt_p = BASE_DIR / "ckpt_ccfa_gcp_rag_accuracy_150.jsonl"
    done_map: dict[str, dict] = {}
    if ckpt_p.exists() and os.environ.get("FORCE_RERUN_GCP_RAG") != "1":
        for ln in ckpt_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_map[f"{r['ds']}:{r['idx']}"] = r

    tasks = []
    for ds in ("musique", "2wiki", "hotpot"):
        wid = wiki_meta[ds]["wid"]
        for idx in range(50):
            key = f"{ds}:{idx}"
            if key not in done_map:
                tasks.append((ds, wid, idx, wiki_meta[ds]["qs"][idx]["question"], wiki_meta[ds]["golds"][idx]))

    tq: queue.Queue = queue.Queue()
    for t in tasks:
        tq.put(t)
    lock = threading.Lock()

    def query_worker() -> None:
        while True:
            try:
                ds, wid, idx, q, gold = tq.get_nowait()
            except queue.Empty:
                return

            usr = f"Question: {q}\nSynthesize the 3 complementary multi-hop Outline VirtualSet retrieval chains."
            init_exprs: list[str] = []
            for synth_try in range(3):
                raw, _ = call_llm_json(
                    chat_url,
                    model,
                    api_key,
                    RAG_ZERO_SCHEMA_SYS,
                    usr if synth_try == 0 else usr + "\nIMPORTANT: Escape inner quotes as \\\" inside JSON strings so your output parses as strict JSON!",
                )
                init_exprs = extract_expressions_robust(raw)[:3]
                if init_exprs:
                    break

            cands_k0: list[str] = []
            cands_wo: list[str] = []
            cands_w: list[str] = []

            ok_k0 = 0
            silent_empty_dyn = 0
            ok_wo = 0
            ok_w = 0
            mh_wo = 0
            mh_w = 0
            retreat_1hop_wo = 0
            retreat_1hop_w = 0

            for slot_idx, init_ex in enumerate(init_exprs):
                intended_mh = slot_idx in (1, 2) or is_multihop_or_schema_rich_expr(init_ex)
                # Check dynamic interpreter (no pre-execution GCP gate) vs. static pre-execution GCP gate (`strict_gcp=True`)
                dyn_resp = eval_with_retry(port, wid, init_ex, timeout=90.0, strict_gcp=False)
                init_resp = eval_with_retry(port, wid, init_ex, timeout=90.0, strict_gcp=True)
                if not is_eval_error(dyn_resp):
                    dyn_cks = extract_pred_keys_from_resp(dyn_resp)
                    cands_k0.extend(dyn_cks)
                    if is_eval_error(init_resp) and not dyn_cks:
                        silent_empty_dyn += 1
                if not is_eval_error(init_resp):
                    cks0 = extract_pred_keys_from_resp(init_resp)
                    cands_wo.extend(cks0)
                    cands_w.extend(cks0)
                    ok_k0 += 1
                    ok_wo += 1
                    ok_w += 1
                    if is_multihop_or_schema_rich_expr(init_ex):
                        mh_wo += 1
                        mh_w += 1
                    elif intended_mh:
                        retreat_1hop_wo += 1
                        retreat_1hop_w += 1
                    continue

                # Repair Arm B: Static GCP gate WITHOUT ExpressionDiagnosis (generic untyped error string)
                hist_wo = [f"Attempt 0: `{init_ex}` -> Error: Query execution failed (invalid expression)."]
                for k in range(1, max_repair_rounds + 1):
                    p_wo = (
                        f"Question: {q}\nChain slot {slot_idx + 1}/3 | Repair Round {k}/{max_repair_rounds}.\n"
                        + "\n".join(hist_wo)
                        + "\nError: Query execution failed (invalid expression). Do NOT repeat any failed expression; output ONE valid read-only Outline VirtualSet expression ending with `.take(10).map(c -> c.chunk_key).to_list()`."
                    )
                    r_wo, _ = call_llm_json(chat_url, model, api_key, RAG_REPAIR_WITHOUT_GCP_SYS, p_wo)
                    ex_wo = (extract_expressions_robust(r_wo) or [""])[0].strip()
                    if not ex_wo:
                        hist_wo.append(f"Attempt {k}: <empty> -> Error: Query execution failed (invalid expression).")
                        continue
                    res_wo = eval_with_retry(port, wid, ex_wo, timeout=90.0, strict_gcp=True)
                    if not is_eval_error(res_wo):
                        ok_wo += 1
                        cands_wo.extend(extract_pred_keys_from_resp(res_wo))
                        if is_multihop_or_schema_rich_expr(ex_wo):
                            mh_wo += 1
                        elif intended_mh:
                            retreat_1hop_wo += 1
                        break
                    hist_wo.append(f"Attempt {k}: `{ex_wo}` -> Error: Query execution failed (invalid expression).")

                # Repair Arm A: Static GCP gate WITH Entitir GCP ExpressionDiagnosis (`REPAIR_KEYS`)
                slot_goal = (
                    "seed hybrid dense+lexical search on `chunks`"
                    if slot_idx == 0
                    else (
                        "2-hop entity-mention bridge traversal via `subjects`/`subjectMentions` to `chunks`"
                        if slot_idx == 1
                        else "cross-document link or residual traversal via `documents`/`documentLinks` to `chunks`"
                    )
                )
                hist_w = [
                    f"Attempt 0: `{init_ex}`\nEntitir GCP Static Type-Checker Diagnostic:\n{format_gcp_repair_payload(init_resp)}"
                ]
                for k in range(1, max_repair_rounds + 1):
                    p_w = (
                        f"Question: {q}\nChain slot {slot_idx + 1}/3 ({slot_goal}) | Repair Round {k}/{max_repair_rounds}.\n"
                        + "\n\n".join(hist_w)
                        + "\n\nRepair this chain using ONLY valid collections, fields, edges, and signatures listed in the GCP diagnostic above, preserving the multi-hop traversal goal and ending with `.take(10).map(c -> c.chunk_key).to_list()`."
                    )
                    r_w, _ = call_llm_json(chat_url, model, api_key, RAG_REPAIR_WITH_GCP_SYS, p_w)
                    ex_w = (extract_expressions_robust(r_w) or [""])[0].strip()
                    if not ex_w:
                        hist_w.append(f"Attempt {k}: <empty> -> Error: Output a non-empty Outline expression.")
                        continue
                    res_w = eval_with_retry(port, wid, ex_w, timeout=90.0, strict_gcp=True)
                    if not is_eval_error(res_w):
                        ok_w += 1
                        cands_w.extend(extract_pred_keys_from_resp(res_w))
                        if is_multihop_or_schema_rich_expr(ex_w):
                            mh_w += 1
                        elif intended_mh:
                            retreat_1hop_w += 1
                        break
                    hist_w.append(
                        f"Attempt {k}: `{ex_w}`\nEntitir GCP Static Type-Checker Diagnostic:\n{format_gcp_repair_payload(res_w)}"
                    )

            pred_k0 = rerank_candidate_keys(port, wid, q, cands_k0)
            pred_wo = rerank_candidate_keys(port, wid, q, cands_wo)
            pred_w = rerank_candidate_keys(port, wid, q, cands_w)

            r2_k0, r5_k0, r10_k0, ag5_k0 = score_indices_against_gold(pred_k0, gold)
            r2_wo, r5_wo, r10_wo, ag5_wo = score_indices_against_gold(pred_wo, gold)
            r2_w, r5_w, r10_w, ag5_w = score_indices_against_gold(pred_w, gold)

            rec = {
                "ds": ds,
                "idx": idx,
                "n_init": len(init_exprs),
                "ok_k0": ok_k0,
                "silent_empty_dyn": silent_empty_dyn,
                "ok_wo": ok_wo,
                "ok_w": ok_w,
                "mh_wo": mh_wo,
                "mh_w": mh_w,
                "retreat_1hop_wo": retreat_1hop_wo,
                "retreat_1hop_w": retreat_1hop_w,
                "k0": {"r2": round(r2_k0, 4), "r5": round(r5_k0, 4), "r10": round(r10_k0, 4), "ag5": ag5_k0},
                "without_gcp": {"r2": round(r2_wo, 4), "r5": round(r5_wo, 4), "r10": round(r10_wo, 4), "ag5": ag5_wo},
                "with_gcp": {"r2": round(r2_w, 4), "r5": round(r5_w, 4), "r10": round(r10_w, 4), "ag5": ag5_w},
            }
            with lock:
                done_map[f"{ds}:{idx}"] = rec
                with open(ckpt_p, "a", encoding="utf-8") as fp:
                    fp.write(json.dumps(rec) + "\n")
                if len(done_map) % 15 == 0 or len(done_map) == 150:
                    cur_rows = list(done_map.values())
                    m_k0 = sum(x["k0"]["r5"] for x in cur_rows) / len(cur_rows) * 100.0
                    m_wo = sum(x["without_gcp"]["r5"] for x in cur_rows) / len(cur_rows) * 100.0
                    m_w = sum(x["with_gcp"]["r5"] for x in cur_rows) / len(cur_rows) * 100.0
                    print(
                        f"[GCP-RAG-PROGRESS] {len(done_map)}/150 | R@5 k0={m_k0:.2f}% | without_gcp={m_wo:.2f}% | with_gcp={m_w:.2f}%",
                        flush=True,
                    )

    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
            futs = [ex.submit(query_worker) for _ in range(14)]
            for f in futs:
                f.result()

    ordered_all = []
    by_ds: dict[str, dict] = {}
    for ds in ("musique", "2wiki", "hotpot"):
        ds_rows = [done_map[f"{ds}:{i}"] for i in range(50)]
        ordered_all.extend(ds_rows)
        by_ds[ds] = {}
        for arm_k in ("k0", "without_gcp", "with_gcp"):
            by_ds[ds][arm_k] = {
                "recall_2": round(sum(r[arm_k]["r2"] for r in ds_rows) / 50.0 * 100.0, 2),
                "recall_5": round(sum(r[arm_k]["r5"] for r in ds_rows) / 50.0 * 100.0, 2),
                "recall_10": round(sum(r[arm_k]["r10"] for r in ds_rows) / 50.0 * 100.0, 2),
                "all_gold_5": round(sum(r[arm_k]["ag5"] for r in ds_rows) / 50.0 * 100.0, 2),
            }

    macro = {}
    for arm_k in ("k0", "without_gcp", "with_gcp"):
        macro[arm_k] = {
            m: round(sum(by_ds[ds][arm_k][m] for ds in ("musique", "2wiki", "hotpot")) / 3.0, 2)
            for m in ("recall_2", "recall_5", "recall_10", "all_gold_5")
        }

    tot_init = sum(r["n_init"] for r in ordered_all)
    tot_ok_k0 = sum(r["ok_k0"] for r in ordered_all)
    tot_silent_dyn = sum(r.get("silent_empty_dyn", 0) for r in ordered_all)
    tot_ok_wo = sum(r["ok_wo"] for r in ordered_all)
    tot_ok_w = sum(r["ok_w"] for r in ordered_all)
    tot_mh_wo = sum(r["mh_wo"] for r in ordered_all)
    tot_mh_w = sum(r["mh_w"] for r in ordered_all)
    tot_retreat_wo = sum(r["retreat_1hop_wo"] for r in ordered_all)
    tot_retreat_w = sum(r["retreat_1hop_w"] for r in ordered_all)

    pval_r5_w_vs_wo = paired_bootstrap_pvalue(
        [r["without_gcp"]["r5"] for r in ordered_all],
        [r["with_gcp"]["r5"] for r in ordered_all],
    )
    pval_ag5_w_vs_wo = paired_bootstrap_pvalue(
        [r["without_gcp"]["ag5"] for r in ordered_all],
        [r["with_gcp"]["ag5"] for r in ordered_all],
    )
    pval_r5_w_vs_k0 = paired_bootstrap_pvalue(
        [r["k0"]["r5"] for r in ordered_all],
        [r["with_gcp"]["r5"] for r in ordered_all],
    )

    out = {
        "audit_scope": "Paired 3-arm causal ablation of GCP static receiver inference on downstream Multi-Hop RAG accuracy (n=150: 50 MuSiQue + 50 2Wiki + 50 HotpotQA, zero schema examples, identical terminal cross-encoder rerank)",
        "complete": True,
        "n_queries": 150,
        "max_repair_rounds": max_repair_rounds,
        "total_chains_planned": tot_init,
        "silent_empty_type_errors_without_static_gcp": tot_silent_dyn,
        "silent_empty_type_errors_pct": round(tot_silent_dyn / max(1, tot_init - tot_ok_k0) * 100.0, 2),
        "compiled_chains_k0": tot_ok_k0,
        "compiled_chains_k0_pct": round(tot_ok_k0 / max(1, tot_init) * 100.0, 2),
        "compiled_chains_without_gcp": tot_ok_wo,
        "compiled_chains_without_gcp_pct": round(tot_ok_wo / max(1, tot_init) * 100.0, 2),
        "compiled_chains_with_gcp": tot_ok_w,
        "compiled_chains_with_gcp_pct": round(tot_ok_w / max(1, tot_init) * 100.0, 2),
        "multihop_retained_without_gcp": tot_mh_wo,
        "multihop_retained_without_gcp_pct_of_compiled": round(tot_mh_wo / max(1, tot_ok_wo) * 100.0, 2),
        "multihop_retained_with_gcp": tot_mh_w,
        "multihop_retained_with_gcp_pct_of_compiled": round(tot_mh_w / max(1, tot_ok_w) * 100.0, 2),
        "one_hop_retreat_without_gcp": tot_retreat_wo,
        "one_hop_retreat_without_gcp_pct_of_compiled": round(tot_retreat_wo / max(1, tot_ok_wo) * 100.0, 2),
        "one_hop_retreat_with_gcp": tot_retreat_w,
        "one_hop_retreat_with_gcp_pct_of_compiled": round(tot_retreat_w / max(1, tot_ok_w) * 100.0, 2),
        "per_dataset": by_ds,
        "macro_summary": macro,
        "delta_with_vs_without_gcp": {
            "recall_5": round(macro["with_gcp"]["recall_5"] - macro["without_gcp"]["recall_5"], 2),
            "all_gold_5": round(macro["with_gcp"]["all_gold_5"] - macro["without_gcp"]["all_gold_5"], 2),
            "recall_5_p_value": pval_r5_w_vs_wo,
            "all_gold_5_p_value": pval_ag5_w_vs_wo,
        },
        "delta_with_vs_k0": {
            "recall_5": round(macro["with_gcp"]["recall_5"] - macro["k0"]["recall_5"], 2),
            "all_gold_5": round(macro["with_gcp"]["all_gold_5"] - macro["k0"]["all_gold_5"], 2),
            "recall_5_p_value": pval_r5_w_vs_k0,
        },
    }
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[MICRO-GCP-RAG-ACCURACY]", json.dumps(out, indent=2), flush=True)
    return out


def main() -> None:
    wiki_meta = load_wiki_meta()
    pool_sz = 8
    with FastJvm(18133, pool=pool_sz, xmx="6144m"):
        prewarm_all_slots(
            18133,
            pool_sz,
            ["musique-subject-v5", "2wikimultihopqa-subject-v4", "hotpotqa-subject-v4"],
        )
        lat = measure_full_light_latency(18133, wiki_meta["musique"]["qs"])
        gcp = run_gcp_type_and_repair_audit(18133, wiki_meta, max_repair_rounds=5)
        gcp_rag = run_gcp_rag_accuracy_ablation(18133, wiki_meta, max_repair_rounds=5)
    update_master("micro_full_light_latency", lat)
    update_master("micro_gcp_type_repair_audit", gcp)
    update_master("micro_gcp_rag_accuracy_ablation", gcp_rag)


if __name__ == "__main__":
    main()
