#!/usr/bin/env python3
"""
Ontology-RAG production-tool benchmark harness (`run_ontology_rag_tool_bench.py`)
===============================================================================
Evaluates Light / Heavy Mode by calling ONLY the production `ontology-rag` tool
`ontology_rag_bench_retrieve`. This script contains no retrieval expression, weights,
or prompts: the single source of truth is `OntologyRagRetriever.java` in `ones/ontology-rag`.
Every result records the exact expression(s) the server executed, so the artifact proves
which code produced the numbers.

Supported datasets (`--dataset`):
  - multihop : MultiHop-RAG (N=2,255 answerable; paper scorer `score_multihop_tuples`)
  - musique  : MuSiQue (N=1,000 Light / 334 Heavy; paper scorer R@2/R@5/R@10/AllGold@5 + EM/F1)
  - 2wiki    : 2WikiMultiHopQA (N=1,000 Light / 333 Heavy; paper scorer R@2/R@5/R@10/AllGold@5 + EM/F1)
  - hotpot   : HotpotQA (N=1,000 Light / 333 Heavy; paper scorer R@2/R@5/R@10/AllGold@5 + EM/F1)

`--workers` must be 1. Two concurrent calls contend on entitir-server / bge-embedder.
`--resume` appends one JSON object per finished query to `<out-stem>.ckpt.jsonl` and
skips those queries on the next launch, so a dropped SSH tunnel does not lose the run.
After a new jar is deployed, use a new `--out` (or delete the checkpoint) so old rows
are not mixed in.

Environment:
    ONTOLOGY_RAG_URL          e.g. http://127.0.0.1:18106 (an SSH tunnel to the server's ontology-rag)
    ONTOLOGY_RAG_BENCH_TOKEN  value of `knowledge.bench.token` on the server (never logged)

Examples:
    python3 artifact/scripts/run_ontology_rag_tool_bench.py --kb-key multihop-benchmark \\
        --mode light --n 0 --workers 1 --resume \\
        --compare-summary artifact/results/live_ccfa_e2_multihop_2255.json \\
        --compare-variant light_mode \\
        --out artifact/results/live_v3_h2w65_light_multihop_2255.json

    python3 artifact/scripts/run_ontology_rag_tool_bench.py --dataset musique \\
        --mode light --n 1000 --workers 1 --resume \\
        --compare-summary artifact/results/live_pure_light_3000.json \\
        --out artifact/results/live_v3_light_musique_1000.json

    python3 artifact/scripts/run_ontology_rag_tool_bench.py --dataset musique \\
        --mode heavy --n 334 --workers 1 --resume \\
        --compare-summary artifact/results/live_pure_heavy_1000.json \\
        --out artifact/results/live_v3_heavy_musique_334.json
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ART_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

DEFAULT_KB_BY_DATASET = {
    "multihop": "multihop-benchmark",
    "musique": "musique-benchmark",
    "2wiki": "2wiki-benchmark",
    "hotpot": "hotpotqa-benchmark",
}

WIKI_DATASETS = ("musique", "2wiki", "hotpot")

METRIC_KEYS = (
    "doc_hits_4",
    "doc_hits_10",
    "hits_4",
    "hits_10",
    "strict_fact_4",
    "strict_fact_10",
    "all_docs_4",
    "all_docs_10",
    "all_facts_10",
    "map_10",
)

WIKI_METRIC_KEYS = (
    "recall_2",
    "recall_5",
    "recall_10",
    "all_gold_5",
    "held_out_recall_5",
    "em",
    "f1",
    "avg_rounds",
)


def _paper_scorer():
    # Imported lazily so `--help` works without the heavy harness module dependencies.
    from run_ccfa_upgrade_suite import score_multihop_tuples  # noqa: WPS433
    return score_multihop_tuples


def _wiki_helpers():
    from reproduce_from_raw_trajectories import (  # noqa: WPS433
        all_gold_at_k,
        best_em_f1,
        load_benchmark_queries,
        load_gold_maps,
        recall_at_k,
    )
    return load_benchmark_queries, load_gold_maps, recall_at_k, all_gold_at_k, best_em_f1


def norm_title(s: str) -> str:
    return " ".join((s or "").replace("\u2019", "'").replace("\u2018", "'").split()).strip().lower()


def parse_wiki_pred_indices(chunks: list[dict]) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for ch in chunks or []:
        ck = str(ch.get("chunk_key") or "")
        if ":" not in ck:
            continue
        tail = ck.split(":", 1)[1].split("#", 1)[0]
        try:
            idx = int(tail)
        except ValueError:
            continue
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def resolve_existing(path_text: str) -> Path:
    raw = Path(path_text).expanduser()
    candidates = [raw]
    if not raw.is_absolute():
        candidates.extend([Path.cwd() / raw, ART_DIR.parent / raw, ART_DIR / raw])
    for cand in candidates:
        if cand.is_file():
            return cand
    sys.exit(f"file not found: {path_text}")


def load_dataset(dataset: str) -> list[dict]:
    if dataset == "multihop":
        path = ART_DIR / "benchmarks" / "MultiHopRAG_2255.json.gz"
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            rows = json.load(fh)
        for i, row in enumerate(rows):
            row["_idx"] = i
        return rows
    load_benchmark_queries, load_gold_maps, _, _, _ = _wiki_helpers()
    bench_qs = load_benchmark_queries()
    gold_maps = load_gold_maps(bench_qs)
    raw_rows = bench_qs[dataset]
    golds = gold_maps[dataset]
    rows: list[dict] = []
    for i, row in enumerate(raw_rows):
        copy = dict(row)
        copy["_idx"] = i
        copy["query"] = copy.get("question", "")
        copy["_gold"] = list(golds[i])
        qtype = copy.get("type") or (
            str(copy.get("id", "")).split("__")[0] if "__" in str(copy.get("id", "")) else "all"
        )
        copy["question_type"] = qtype
        rows.append(copy)
    return rows


def select_samples(
    dataset: str,
    rows: list[dict],
    n: int,
    seed: int,
    qtypes: list[str],
    indices_from: str,
) -> list[dict]:
    if indices_from:
        spec_path = resolve_existing(indices_from)
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        per = spec.get("per_query")
        if isinstance(per, dict) and dataset in per:
            per = per[dataset]
        if not isinstance(per, list) or not per:
            sys.exit(f"{spec_path} has no per_query list for dataset={dataset}")
        seen: set[int] = set()
        picked: list[dict] = []
        for rec in per:
            key = "orig_idx" if "orig_idx" in rec else ("idx" if "idx" in rec else None)
            if key is None:
                sys.exit(f"{spec_path} per_query entry missing orig_idx/idx")
            idx = int(rec[key])
            if idx in seen:
                continue
            seen.add(idx)
            if idx < 0 or idx >= len(rows):
                sys.exit(f"idx {idx} is outside dataset length {len(rows)}")
            picked.append(rows[idx])
        return picked
    if dataset in WIKI_DATASETS:
        if n <= 0 or n >= len(rows):
            return rows
        return rows[:n]
    answerable = [r for r in rows if r.get("question_type") != "null_query" and r.get("evidence_list")]
    if n <= 0 or n >= len(answerable):
        return answerable
    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = collections.defaultdict(list)
    for row in answerable:
        by_type[row["question_type"]].append(row)
    picked = []
    per = max(1, n // len(qtypes))
    for qt in qtypes:
        pool = by_type[qt][:]
        rng.shuffle(pool)
        picked.extend(pool[:per])
    rest = [r for r in answerable if r not in picked]
    rng.shuffle(rest)
    picked.extend(rest[: max(0, n - len(picked))])
    return sorted(picked, key=lambda r: r["_idx"])


def checkpoint_path(out: str) -> Path:
    path = Path(out)
    return path.with_name(path.stem + ".ckpt.jsonl")


def run_fingerprint(args: argparse.Namespace) -> dict:
    fp = {
        "kb_key": args.kb_key,
        "mode": args.mode,
        "top_k": args.top_k,
        "trace": bool(args.trace),
        "trace_depth": args.trace_depth if args.trace else None,
        "indices_from": Path(args.indices_from).name if args.indices_from else "",
        "n": 0 if args.indices_from else args.n,
        "seed": None if args.indices_from else args.seed,
        "qtypes": None if args.indices_from else args.qtypes,
    }
    if args.dataset != "multihop":
        fp["dataset"] = args.dataset
    if args.max_rounds:
        fp["max_rounds"] = args.max_rounds
    return fp


def load_checkpoint(path: Path, fingerprint: dict) -> dict[int, dict]:
    found: dict[int, dict] = {}
    if not path.exists():
        return found
    skipped = 0
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                print(f"[resume] skip corrupt checkpoint line {line_no}", flush=True)
                continue
            if obj.get("fingerprint") != fingerprint:
                skipped += 1
                continue
            rec = obj.get("record")
            if isinstance(rec, dict) and rec.get("idx") is not None:
                found[int(rec["idx"])] = rec
    if skipped:
        print(f"[resume] ignored {skipped} checkpoint lines from a different run", flush=True)
    return found


def append_checkpoint(path: Path, fingerprint: dict, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"fingerprint": fingerprint, "idx": rec["idx"], "record": rec}, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def call_tool(url: str, token: str, args: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url.rstrip("/") + "/api/tools/ontology_rag_bench_retrieve",
        data=json.dumps({"args": args}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Ontology-Rag-Bench-Token": token},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": f"http_{e.code}", "message": e.read().decode("utf-8", "replace")[:400]}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": "transport", "message": str(e)[:400]}


def unwrap(resp: dict) -> dict:
    nested = resp.get("result")
    return nested if isinstance(nested, dict) else resp


def is_link_down(resp: dict) -> bool:
    """Client never got a normal ontology-rag response (dropped tunnel or dead proxy)."""
    return str(resp.get("error") or "") in {"transport", "http_502", "http_503", "http_504"}


def should_retry(resp: dict) -> bool:
    if unwrap(resp).get("ok"):
        return False
    if is_link_down(resp):
        return True
    err = str(resp.get("error") or unwrap(resp).get("error") or "")
    if err in {"http_408", "http_429", "http_500", "unavailable"}:
        return True
    blob = f"{err} {unwrap(resp).get('message') or ''}".lower()
    return any(
        snippet in blob
        for snippet in (
            "timed out",
            "timeout",
            "temporarily unavailable",
            "connection reset",
            "connectexception",
            "header parser received no bytes",
            "broken pipe",
            "connection refused",
            "no app found for tool",
            "callback_tool_not_required",
            "http 429",
            "http 500",
            "http 502",
            "http 503",
            "http 504",
            "empty retrieval plan",
        )
    )


class TunnelDown(Exception):
    """The benchmark HTTP path is down; finished queries are already in the checkpoint."""


def stage_report(sample: dict, trace: dict) -> dict:
    """For each traced Light stage: rank of each gold document's first chunk (1-based, None if absent)."""
    gold = list(dict.fromkeys(norm_title(ev.get("title")) for ev in sample.get("evidence_list") or [] if ev.get("title")))
    out = {}
    for stage, payload in (trace or {}).items():
        items = payload.get("items") if isinstance(payload, dict) else None
        if items is None:
            out[stage] = {"error": (payload or {}).get("error", "missing")}
            continue
        titles = [norm_title(it[2]) for it in items]
        ranks = {g: (titles.index(g) + 1 if g in titles else None) for g in gold}
        out[stage] = {
            "ms": payload.get("ms"),
            "gold_ranks": ranks,
            "all_gold_in_10": all(r is not None and r <= 10 for r in ranks.values()),
            "all_gold_in_depth": all(r is not None for r in ranks.values()),
        }
    return out


def all_docs_flags(gold_titles: list[str], retrieved_titles: list[str]) -> tuple[float, float]:
    gold = list(dict.fromkeys(norm_title(t) for t in gold_titles if t))
    top4 = {norm_title(t) for t in retrieved_titles[:4]}
    top10 = {norm_title(t) for t in retrieved_titles[:10]}
    ad4 = 1.0 if gold and all(t in top4 for t in gold) else 0.0
    ad10 = 1.0 if gold and all(t in top10 for t in gold) else 0.0
    return ad4, ad10


def _latency_summary(recs: list[dict]) -> dict:
    lats = [r["latency_ms"] for r in recs if isinstance(r.get("latency_ms"), (int, float))]
    return {
        "median": statistics.median(lats) if lats else None,
        "mean": round(statistics.mean(lats), 1) if lats else None,
        "p90": sorted(lats)[int(0.9 * (len(lats) - 1))] if lats else None,
    }


def score_wiki_run(dataset: str, samples: list[dict], recs: list[dict], mode: str) -> dict:
    _, _, recall_at_k, all_gold_at_k, best_em_f1 = _wiki_helpers()
    r2_vals, r5_vals, r10_vals, ag5_vals, held_r5_vals = [], [], [], [], []
    em_vals, f1_vals, round_vals = [], [], []
    by_type: dict[str, list[float]] = collections.defaultdict(list)
    reranked_count = 0
    for sample, rec in zip(samples, recs):
        gold = sample.get("_gold") or rec.get("gold") or []
        if not gold:
            continue
        pred = rec.get("pred") or []
        r2 = recall_at_k(pred, gold, 2)
        r5 = recall_at_k(pred, gold, 5)
        r10 = recall_at_k(pred, gold, 10)
        ag5 = all_gold_at_k(pred, gold, 5)
        r2_vals.append(r2)
        r5_vals.append(r5)
        r10_vals.append(r10)
        ag5_vals.append(ag5)
        if int(sample["_idx"]) >= 50:
            held_r5_vals.append(r5)
        by_type[sample.get("question_type") or "all"].append(r5)
        if mode == "heavy":
            em, f1 = best_em_f1(rec.get("pred_ans") or "", sample)
            em_vals.append(em)
            f1_vals.append(f1)
            if isinstance(rec.get("rounds"), (int, float)):
                round_vals.append(float(rec["rounds"]))
            if rec.get("rerank_applied"):
                reranked_count += 1
    n = max(len(r5_vals), 1)
    metrics: dict = {
        "dataset": dataset,
        "count": len(r5_vals),
        "errors": sum(1 for r in recs if not r.get("ok")),
        "recall_2": round(100.0 * sum(r2_vals) / n, 2),
        "recall_5": round(100.0 * sum(r5_vals) / n, 2),
        "recall_10": round(100.0 * sum(r10_vals) / n, 2),
        "all_gold_5": round(100.0 * sum(ag5_vals) / n, 2),
        "held_out_recall_5": round(100.0 * sum(held_r5_vals) / len(held_r5_vals), 2) if held_r5_vals else None,
        "by_type_r5": {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_type.items())},
        "latency_ms": _latency_summary(recs),
        "branches": dict(collections.Counter(r.get("branch") for r in recs)),
        "routed_modes": dict(collections.Counter(r.get("routed_mode") for r in recs)),
    }
    if mode == "heavy" and em_vals:
        metrics["em"] = round(100.0 * sum(em_vals) / len(em_vals), 2)
        metrics["f1"] = round(100.0 * sum(f1_vals) / len(f1_vals), 2)
        metrics["avg_rounds"] = round(sum(round_vals) / len(round_vals), 2) if round_vals else None
        metrics["rerank_applied_pct"] = round(100.0 * reranked_count / n, 2)
    return metrics


def score_run(dataset: str, samples: list[dict], recs: list[dict], mode: str, trace: bool, trace_depth: int) -> dict:
    if dataset in WIKI_DATASETS:
        return score_wiki_run(dataset, samples, recs, mode)
    score = _paper_scorer()
    norm_samples = [{**s, "evidence_list": [{**ev, "title": norm_title(ev.get("title"))} for ev in s["evidence_list"]]}
                    for s in samples]
    norm_tups = [[[t[0], norm_title(t[1]), t[2]] for t in r["tuples"]] for r in recs]
    metrics = score(norm_samples, norm_tups)
    metrics["latency_ms"] = _latency_summary(recs)
    metrics["errors"] = sum(1 for r in recs if not r.get("ok"))
    metrics["branches"] = dict(collections.Counter(r.get("branch") for r in recs))
    if mode == "heavy":
        round_vals = [float(r["rounds"]) for r in recs if isinstance(r.get("rounds"), (int, float))]
        metrics["avg_rounds"] = round(sum(round_vals) / len(round_vals), 2) if round_vals else None
        metrics["rerank_applied_pct"] = round(
            100.0 * sum(1 for r in recs if r.get("rerank_applied")) / max(len(recs), 1), 2
        )
    if trace:
        stage_cov = collections.defaultdict(lambda: [0, 0])
        for rec in recs:
            for st, rep in (rec.get("trace") or {}).items():
                if "error" in rep:
                    continue
                stage_cov[st][0] += int(rep["all_gold_in_10"])
                stage_cov[st][1] += int(rep["all_gold_in_depth"])
        metrics["trace_all_gold"] = {st: {"in_top10": v[0], f"in_top{trace_depth}": v[1]}
                                     for st, v in stage_cov.items()}
    return metrics


def production_pool_check(recs: list[dict], mode: str, top_k: int) -> dict:
    pool_n = max(48, top_k * 4)
    ce_n = max(14, top_k + 4)
    needle = f"let cand = merged.take({pool_n}).mmr("
    ce_needle = f".take({ce_n});"
    checked = matched = fallback_count = 0
    mismatches: list[int] = []
    if mode == "light":
        for rec in recs:
            expr = rec.get("expression") or ""
            branch = str(rec.get("branch") or "")
            if "fallback" in branch:
                fallback_count += 1
            if not rec.get("ok") or not expr:
                if rec.get("ok"):
                    mismatches.append(int(rec["idx"]))
                continue
            if "let hop1_raw" not in expr and "let cand = merged.take(" not in expr:
                mismatches.append(int(rec["idx"]))
                continue
            checked += 1
            if needle in expr and ce_needle in expr:
                matched += 1
            else:
                mismatches.append(int(rec["idx"]))
    return {
        "pool": pool_n,
        "ce_pool": ce_n,
        "checked": checked,
        "matched": matched,
        "fallback_count": fallback_count,
        "mismatch_count": len(mismatches),
        "mismatch_idx_sample": mismatches[:12],
    }


def paired_all_docs(dataset: str, samples: list[dict], recs: list[dict], indices_from: str) -> dict | None:
    if dataset != "multihop" or not indices_from:
        return None
    spec = json.loads(resolve_existing(indices_from).read_text(encoding="utf-8"))
    per = spec.get("per_query")
    if not isinstance(per, list) or not per or "top_docs" not in per[0]:
        return None
    paper_by_idx = {int(row["orig_idx"]): row for row in per if "orig_idx" in row and "top_docs" in row}
    improved = regressed = tied = 0
    paper_flags = []
    new_flags = []
    for sample, rec in zip(samples, recs):
        paper = paper_by_idx.get(sample["_idx"])
        if paper is None:
            continue
        gold = [ev.get("title") for ev in sample.get("evidence_list") or []]
        p4, p10 = all_docs_flags(gold, paper.get("top_docs") or [])
        n4, n10 = all_docs_flags(gold, [t[1] for t in rec.get("tuples") or [] if len(t) >= 2])
        paper_flags.append((p4, p10))
        new_flags.append((n4, n10))
        if n10 > p10:
            improved += 1
        elif n10 < p10:
            regressed += 1
        else:
            tied += 1
    n = len(paper_flags)
    if n == 0:
        return None

    def pct(flags: list[tuple[float, float]], slot: int) -> float:
        return round(sum(item[slot] for item in flags) / n * 100.0, 2)

    published = spec.get("summary") if isinstance(spec.get("summary"), dict) else {}
    return {
        "n": n,
        "paper_recomputed_all_docs_4": pct(paper_flags, 0),
        "paper_recomputed_all_docs_10": pct(paper_flags, 1),
        "new_all_docs_4": pct(new_flags, 0),
        "new_all_docs_10": pct(new_flags, 1),
        "all_docs_10_improved": improved,
        "all_docs_10_regressed": regressed,
        "all_docs_10_tied": tied,
        "paper_summary_as_published": {k: published.get(k) for k in (
            "count", "strict_fact_4", "strict_fact_10", "fact_4", "fact_10",
            "all_docs_10", "all_facts_10", "map_10") if k in published},
    }


def published_comparison(dataset: str, metrics: dict, summary_path: str, variant: str) -> dict:
    data = json.loads(resolve_existing(summary_path).read_text(encoding="utf-8"))
    base = data
    if dataset in WIKI_DATASETS and isinstance(data.get("summaries"), dict) and dataset in data["summaries"]:
        base = data["summaries"][dataset]
    elif variant and isinstance(data.get("variants"), dict) and variant in data["variants"]:
        base = data["variants"][variant]
    elif isinstance(data.get("summary"), dict):
        base = data["summary"]
    keys = WIKI_METRIC_KEYS if dataset in WIKI_DATASETS else METRIC_KEYS
    rows = {}
    for key in keys:
        if key in metrics and isinstance(metrics.get(key), (int, float)) and isinstance(base.get(key), (int, float)):
            rows[key] = {
                "paper": base[key],
                "new": metrics[key],
                "delta": round(float(metrics[key]) - float(base[key]), 2),
            }
    return {"variant": variant or dataset, "metrics": rows}


def write_result(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def print_metrics(metrics: dict) -> None:
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("by_type", "by_type_r5")}, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["multihop", "musique", "2wiki", "hotpot"], default="multihop")
    ap.add_argument("--kb-key", default="")
    ap.add_argument("--mode", choices=["light", "heavy"], default="light")
    ap.add_argument("--n", type=int, default=30, help="0 = full dataset. Ignored with --indices-from.")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--qtypes", default="inference_query,comparison_query,temporal_query")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--max-rounds", type=int, default=0, help="Heavy only: override max_rounds (0 = server default 5)")
    ap.add_argument("--trace", action="store_true", help="Light only: per-stage gold-document ranks")
    ap.add_argument("--trace-depth", type=int, default=30)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--retries", type=int, default=3, help="Attempts per query before a transport failure stops the run")
    ap.add_argument("--resume", action="store_true", help="Skip queries already in <out-stem>.ckpt.jsonl and keep appending")
    ap.add_argument("--indices-from", default="", help="JSON with per_query[].orig_idx or per_query[dataset][].idx")
    ap.add_argument("--compare-summary", default="", help="Paper JSON to diff aggregate metrics against")
    ap.add_argument("--compare-variant", default="light_mode")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if not args.kb_key:
        args.kb_key = DEFAULT_KB_BY_DATASET[args.dataset]
    if args.workers != 1:
        sys.exit("--workers must be 1 (workers>1 contends on entitir-server / bge-embedder)")
    if args.retries < 1:
        sys.exit("--retries must be >= 1")

    rows = load_dataset(args.dataset)
    samples = select_samples(args.dataset, rows, args.n, args.seed, args.qtypes.split(","), args.indices_from)
    fingerprint = run_fingerprint(args)
    ckpt = checkpoint_path(args.out)
    done_by_idx = load_checkpoint(ckpt, fingerprint) if args.resume else {}
    if not args.resume and ckpt.exists():
        print(f"[bench] {ckpt.name} exists but --resume was not set; this run will append a new generation", flush=True)
    pending = [s for s in samples if s["_idx"] not in done_by_idx]
    url = os.environ.get("ONTOLOGY_RAG_URL", "http://127.0.0.1:18106")
    token = os.environ.get("ONTOLOGY_RAG_BENCH_TOKEN", "")
    if pending and len(token) < 32:
        sys.exit("ONTOLOGY_RAG_BENCH_TOKEN is missing or too short")
    print(
        f"[bench] dataset={args.dataset} {len(samples)} queries ({len(done_by_idx)} resumed, {len(pending)} pending), "
        f"mode={args.mode}, kb={args.kb_key}, workers=1, trace={args.trace}, ckpt={ckpt.name}",
        flush=True,
    )

    is_wiki = args.dataset in WIKI_DATASETS
    wiki_scorers = _wiki_helpers() if is_wiki else None

    def build_record(sample: dict, ok: bool, res: dict, last: dict, wall: float) -> dict:
        chunks = res.get("chunks") or []
        rec: dict = {
            "idx": sample["_idx"],
            "orig_idx": sample["_idx"],
            "qtype": sample["question_type"],
            "query": sample["query"],
            "ok": ok,
            "error": None if ok else (res.get("error") or last.get("error")),
            "message": None if ok else ((res.get("message") or last.get("message") or "")[:400] or None),
            "routed_mode": res.get("routed_mode") or res.get("mode"),
            "branch": (chunks[0].get("branch") if (ok and chunks) else None),
            "latency_ms": res.get("bench_latency_ms"),
            "wall_s": round(wall, 3),
            "expression": res.get("expression"),
            "rounds": res.get("rounds"),
        }
        if args.mode == "heavy":
            rec["pred_ans"] = res.get("answer") or ""
            rec["expressions"] = res.get("expressions") or []
            rec["infer_repairs"] = res.get("infer_repairs")
            rec["rerank_applied"] = bool(res.get("rerank_applied"))
        else:
            rec["confidence"] = res.get("confidence")
            rec["recommend_heavy"] = res.get("recommend_heavy")
        if is_wiki:
            _, _, recall_at_k, all_gold_at_k, best_em_f1 = wiki_scorers
            pred = parse_wiki_pred_indices(chunks)
            gold = sample.get("_gold") or []
            rec["id"] = sample.get("id") or sample.get("_id") or str(sample["_idx"])
            rec["gold"] = gold
            rec["pred"] = pred[: args.top_k]
            rec["r2"] = round(recall_at_k(pred, gold, 2), 4)
            rec["r5"] = round(recall_at_k(pred, gold, 5), 4)
            rec["r10"] = round(recall_at_k(pred, gold, 10), 4)
            rec["ag5"] = round(all_gold_at_k(pred, gold, 5), 4)
            if args.mode == "heavy":
                rec["gold_ans"] = sample.get("answer", "")
                em, f1 = best_em_f1(rec["pred_ans"], sample)
                rec["em"] = round(em, 4)
                rec["f1"] = round(f1, 4)
            rec["tuples"] = [[c.get("chunk_key"), c.get("title")] for c in chunks]
        else:
            rec["tuples"] = [[c.get("chunk_key"), c.get("title"), c.get("content", "")] for c in chunks]
            rec["trace"] = stage_report(sample, res.get("light_trace")) if (ok and args.trace) else None
        return rec

    def run_one(sample: dict) -> dict:
        tool_args: dict = {"kb_key": args.kb_key, "query": sample["query"], "mode": args.mode, "top_k": args.top_k}
        if args.max_rounds and args.mode == "heavy":
            tool_args["max_rounds"] = args.max_rounds
        if args.trace and args.mode == "light":
            tool_args.update({"trace": True, "trace_depth": args.trace_depth})
        delays = (5.0, 15.0, 30.0)
        last: dict = {"ok": False, "error": "transport", "message": "no attempt"}
        wall = 0.0
        for attempt in range(args.retries):
            t0 = time.time()
            last = call_tool(url, token, tool_args, args.timeout)
            wall = time.time() - t0
            res = unwrap(last)
            if res.get("ok"):
                return build_record(sample, True, res, last, wall)
            if should_retry(last) and attempt + 1 < args.retries:
                delay = delays[min(attempt, len(delays) - 1)]
                print(
                    f"[retry] idx={sample['_idx']} attempt {attempt + 1}/{args.retries} "
                    f"{last.get('error') or res.get('error')}: {str(last.get('message') or res.get('message') or '')[:160]} "
                    f"(sleep {delay:.0f}s)",
                    flush=True,
                )
                time.sleep(delay)
                continue
            break
        if is_link_down(last):
            raise TunnelDown(
                f"idx={sample['_idx']} still failing after {args.retries} attempts: "
                f"{last.get('error')}: {str(last.get('message') or '')[:200]}. "
                f"Checkpoint kept at {ckpt}. Re-run the same command with --resume after the tunnel is back."
            )
        return build_record(sample, False, unwrap(last), last, wall)

    finished = 0
    try:
        for sample in samples:
            idx = sample["_idx"]
            if idx in done_by_idx:
                finished += 1
                continue
            rec = run_one(sample)
            append_checkpoint(ckpt, fingerprint, rec)
            done_by_idx[idx] = rec
            finished += 1
            extra = ""
            if is_wiki:
                extra = f" r5={rec['r5']:.2f} ag5={rec['ag5']:.0f}"
                if args.mode == "heavy":
                    extra += f" f1={rec.get('f1', 0):.2f} rds={rec.get('rounds')}"
            elif args.mode == "heavy":
                extra = f" rds={rec.get('rounds')}"
            print(
                f"[{finished}/{len(samples)}] idx={rec['idx']} ok={rec['ok']} {rec['latency_ms']}ms "
                f"chunks={len(rec['tuples'])}{extra} {rec['error'] or ''}",
                flush=True,
            )
            if finished % 50 == 0 and finished < len(samples):
                partial = score_run(
                    args.dataset, samples[:finished], [done_by_idx[s["_idx"]] for s in samples[:finished]],
                    args.mode, args.trace, args.trace_depth,
                )
                if is_wiki:
                    print(
                        f"[partial] n={finished} r2={partial.get('recall_2')} r5={partial.get('recall_5')} "
                        f"ag5={partial.get('all_gold_5')} f1={partial.get('f1')} errors={partial.get('errors')}",
                        flush=True,
                    )
                else:
                    print(
                        f"[partial] n={finished} hits_4={partial.get('hits_4')} hits_10={partial.get('hits_10')} "
                        f"all_docs_10={partial.get('all_docs_10')} errors={partial.get('errors')}",
                        flush=True,
                    )
    except TunnelDown as stopped:
        print(f"[bench] stopped: {stopped}", flush=True)
        sys.exit(2)

    recs = [done_by_idx[s["_idx"]] for s in samples]
    metrics = score_run(args.dataset, samples, recs, args.mode, args.trace, args.trace_depth)
    pool = production_pool_check(recs, args.mode, args.top_k)
    metrics["production_light_expression"] = pool
    paired = paired_all_docs(args.dataset, samples, recs, args.indices_from)
    compared = published_comparison(args.dataset, metrics, args.compare_summary, args.compare_variant) if args.compare_summary else None
    expressions = {r.get("expression") for r in recs if r.get("expression")}
    out = {
        "config": {**{k: v for k, v in vars(args).items() if k != "out"}, "url": "<redacted>",
                   "n_queries": len(samples), "fingerprint": fingerprint},
        "complete": True,
        "metrics": metrics,
        "distinct_expressions": len(expressions),
        "paired_all_docs": paired,
        "published_comparison": compared,
        "per_query": recs,
    }
    write_result(Path(args.out), out)
    if pool["checked"] and (pool["mismatch_count"] or pool["fallback_count"]):
        print(
            f"[bench] warning: {pool['mismatch_count']} mismatches, {pool['fallback_count']} fallbacks "
            f"for merged.take({pool['pool']}) with CE take({pool['ce_pool']}).",
            flush=True,
        )
    print_metrics(metrics)
    if paired:
        print(json.dumps({"paired_all_docs": paired}, indent=2), flush=True)
    if compared:
        print(json.dumps({"published_comparison": compared}, indent=2), flush=True)


if __name__ == "__main__":
    main()
