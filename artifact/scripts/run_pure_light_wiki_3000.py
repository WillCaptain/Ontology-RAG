#!/usr/bin/env python3
"""
Full 3,000-query Pure-Entitir Light Mode runner across MuSiQue, 2WikiMultiHopQA, and HotpotQA.
- Executes 1,000 queries per benchmark across isolated Entitir JVMs with incremental JSONL checkpoints.
- Zero external Python scoring: sends the fixed generic Light Mode Outline+VirtualSet expression to Entitir.
"""
import collections
import concurrent.futures
import json
import os
import queue
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(os.environ.get("PURE_ONTOLOGY_DIR") or os.environ.get("ENTITIR_HOME") or Path(__file__).resolve().parents[1] / "benchmarks")
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pure_entitir_post_eval import light_rerank_body
from eval_live_option_a import esc_outline_str, gold_indices, load_json_any, parse_batch_chunk_keys, parse_chunk_keys

PORTS = [int(x) for x in os.environ.get("ENTITIR_PORTS", "18111,18112,18113,18114,18115").split(",") if x.strip()]
BATCH_SIZE = int(os.environ.get("LIGHT_BATCH_SIZE", "16"))
BODY_EXPR = light_rerank_body(10)

STOPWORDS = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "the", "and", "for", "with", "from", "that", "this", "these", "those",
    "was", "were", "are", "is", "been", "being", "have", "has", "had", "did",
    "does", "into", "about", "after", "before", "between", "under", "over",
    "same", "both", "first", "second", "other", "than", "then", "their", "there",
}


def zero_oracle_confidence(query: str, top_texts: list[str], top_titles: list[str]) -> float:
    toks = [t for t in re.findall(r"[a-z0-9]{3,}", (query or "").lower()) if t not in STOPWORDS]
    if not toks or not top_texts:
        return 0.0
    top2 = " ".join(top_texts[:2]).lower()
    top5 = " ".join(top_texts[:5]).lower()
    cov2 = sum(1 for t in set(toks) if t in top2) / len(set(toks))
    cov5 = sum(1 for t in set(toks) if t in top5) / len(set(toks))
    uniq_docs = len(set(t.lower() for t in top_titles[:5] if t))
    div_bonus = min(1.0, uniq_docs / 2.0)
    hops_hint = 1.0 if len(toks) <= 8 else max(0.65, 1.0 - 0.03 * (len(toks) - 8))
    return round(min(1.0, (0.45 * cov2 + 0.35 * cov5 + 0.20 * div_bonus) * hops_hint), 4)


def call_eval_port(port: int, world_id: str, expr: str, timeout: float = 240.0) -> dict:
    body = json.dumps({"expression": expr, "mode": "outline"}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/worlds/{world_id}/eval",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    configs = [
        ("musique", "musique-subject-v5", "musique_corpus_11656.json.gz", "musique_1000.json.gz"),
        ("2wiki", "2wikimultihopqa-subject-v4", "2wikimultihopqa_corpus.json.gz", "2wikimultihopqa.json.gz"),
        ("hotpot", "hotpotqa-subject-v4", "hotpotqa_corpus.json.gz", "hotpotqa.json.gz"),
    ]
    prev_seed_path = BASE_DIR / "live_pure_light_seed_30x3.json"
    prev_30 = json.loads(prev_seed_path.read_text())["per_query"] if prev_seed_path.exists() else {}

    datasets = {}
    ckpt_files = {}
    ckpt_locks = {}
    done_idx = {}

    for ds, wid, cf, qf in configs:
        corpus = load_json_any(str(BASE_DIR / cf))
        qs = load_json_any(str(BASE_DIR / qf))[:1000]
        title2idxs = collections.defaultdict(list)
        chunk_key_map = {}
        idx2title = {}
        idx2text = {}
        for idx, item in enumerate(corpus):
            t = (item.get("title") or "").strip()
            txt = (item.get("text") or item.get("paragraph_text") or "").strip()
            body = txt[len(t) + 1 :].strip() if txt.startswith(t + "\n") else txt
            title2idxs[t].append(idx)
            chunk_key_map[(t, body[:120])] = idx
            chunk_key_map[(t, txt[:120])] = idx
            idx2title[idx] = t
            idx2text[idx] = f"{t}\n{body}"

        ckpt_path = BASE_DIR / f"ckpt_light_{ds}_1000.jsonl"
        existing = {}
        if ckpt_path.exists():
            for line in ckpt_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("pred"):
                        existing[rec["idx"]] = rec

        seeded = 0
        with open(ckpt_path, "a", encoding="utf-8") as f:
            for rec in prev_30.get(ds, []):
                i = rec["idx"]
                if i not in existing:
                    g = set(rec["gold"])
                    p = rec["pred"]
                    r10_i = round(len(g & set(p[:10])) / len(g), 4) if g else 1.0
                    conf = zero_oracle_confidence(
                        qs[i]["question"],
                        [idx2text.get(x, "") for x in p[:5]],
                        [idx2title.get(x, "") for x in p[:5]],
                    )
                    full_rec = {
                        "idx": i,
                        "id": rec["id"],
                        "gold": rec["gold"],
                        "pred": p,
                        "r2": rec["r2"],
                        "r5": rec["r5"],
                        "r10": r10_i,
                        "ag5": rec["ag5"],
                        "confidence": conf,
                        "reused_from_30x3": True,
                    }
                    f.write(json.dumps(full_rec) + "\n")
                    existing[i] = full_rec
                    seeded += 1
        print(f"[{ds}] Initialized checkpoint: {len(existing)}/1000 ready (seeded {seeded} from 30x3)", flush=True)

        datasets[ds] = {
            "wid": wid,
            "qs": qs,
            "title2idxs": title2idxs,
            "chunk_key_map": chunk_key_map,
            "idx2title": idx2title,
            "idx2text": idx2text,
            "records": existing,
        }
        ckpt_files[ds] = ckpt_path
        ckpt_locks[ds] = threading.Lock()
        done_idx[ds] = set(existing.keys())

    work_q = queue.Queue()
    per_ds_batches = {}
    for ds, *_ in configs:
        rem = [i for i in range(1000) if i not in done_idx[ds]]
        per_ds_batches[ds] = [rem[k : k + BATCH_SIZE] for k in range(0, len(rem), BATCH_SIZE)]
    max_b = max((len(v) for v in per_ds_batches.values()), default=0)
    for bi in range(max_b):
        for ds, *_ in configs:
            if bi < len(per_ds_batches[ds]):
                work_q.put((ds, per_ds_batches[ds][bi]))

    total_todo = sum(1000 - len(done_idx[d]) for d, *_ in configs)
    print(f"[LIGHT-3000] Total remaining queries to execute: {total_todo} across {len(PORTS)} JVMs (batch_size={BATCH_SIZE})", flush=True)
    t_start = time.time()
    completed_new = [0]
    prog_lock = threading.Lock()

    def worker_loop(port: int):
        while True:
            try:
                ds, idxs = work_q.get_nowait()
            except queue.Empty:
                return
            info = datasets[ds]
            wid = info["wid"]
            qs = info["qs"]
            b_qs = [qs[i] for i in idxs]
            tb = time.time()
            preds_batch = None
            if len(b_qs) >= 2:
                arr = "[" + ", ".join(f'"{esc_outline_str(s["question"])}"' for s in b_qs) + "]"
                expr = f"{arr}.map(q -> {{ {BODY_EXPR} }})"
                try:
                    res = call_eval_port(port, wid, expr, timeout=540.0)
                    if res.get("ok", True) and not res.get("error"):
                        parsed = parse_batch_chunk_keys(res, len(b_qs))
                        if len(parsed) == len(b_qs) and all(len(x) > 0 for x in parsed):
                            preds_batch = [[int(k.split(":")[1]) for k in ks if ":" in k] for ks in parsed]
                except Exception as e:
                    print(f"  [WARN batch {ds} {idxs[:2]}..({len(idxs)}) port={port}] {e}", flush=True)

            if preds_batch is None:
                preds_batch = []
                for s in b_qs:
                    ok_p = []
                    for attempt in range(2):
                        try:
                            r1 = call_eval_port(port, wid, f'let q = "{esc_outline_str(s["question"])}"; {BODY_EXPR}', timeout=180.0)
                            ks = parse_chunk_keys(r1)
                            ok_p = [int(k.split(":")[1]) for k in ks if ":" in k]
                            if ok_p:
                                break
                        except Exception as e:
                            print(f"  [RETRY {ds} port={port} att={attempt}] {e}", flush=True)
                            time.sleep(2.0)
                    preds_batch.append(ok_p)

            ms_each = round((time.time() - tb) * 1000.0 / len(idxs), 1)
            with ckpt_locks[ds]:
                with open(ckpt_files[ds], "a", encoding="utf-8") as f:
                    for i, p in zip(idxs, preds_batch):
                        s = qs[i]
                        g = gold_indices(s, info["title2idxs"], info["chunk_key_map"])
                        r2_i = round(len(g & set(p[:2])) / len(g), 4) if g else 1.0
                        r5_i = round(len(g & set(p[:5])) / len(g), 4) if g else 1.0
                        r10_i = round(len(g & set(p[:10])) / len(g), 4) if g else 1.0
                        ag5_i = 1.0 if g.issubset(set(p[:5])) else 0.0
                        conf = zero_oracle_confidence(
                            s["question"],
                            [info["idx2text"].get(x, "") for x in p[:5]],
                            [info["idx2title"].get(x, "") for x in p[:5]],
                        )
                        rec = {
                            "idx": i,
                            "id": s.get("id", str(i)),
                            "gold": sorted(g),
                            "pred": p,
                            "r2": r2_i,
                            "r5": r5_i,
                            "r10": r10_i,
                            "ag5": ag5_i,
                            "confidence": conf,
                            "elapsed_ms": ms_each,
                        }
                        f.write(json.dumps(rec) + "\n")
                        info["records"][i] = rec

            with prog_lock:
                completed_new[0] += len(idxs)
                done_n = completed_new[0]
                if done_n % 16 == 0 or done_n >= total_todo - 16 or done_n <= 80:
                    elapsed = time.time() - t_start
                    rate = elapsed / max(1, done_n)
                    eta_m = (total_todo - done_n) * rate / 60.0
                    stat_parts = []
                    for d_name, *_ in configs:
                        recs = list(datasets[d_name]["records"].values())
                        if recs:
                            r5_avg = sum(r["r5"] for r in recs) / len(recs) * 100.0
                            stat_parts.append(f"{d_name}:{len(recs)}/1000(R@5={r5_avg:.2f}%)")
                    print(f"[LIGHT-3000] +{done_n}/{total_todo} ({elapsed/60:.1f}m elapsed, {rate:.2f}s/q, ETA {eta_m:.1f}m) | " + " | ".join(stat_parts), flush=True)
            work_q.task_done()

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(PORTS)) as ex:
        futs = [ex.submit(worker_loop, p) for p in PORTS]
        for fut in futs:
            fut.result()

    out = {"mode": "light", "n_per_benchmark": 1000, "summaries": {}, "per_query": {}}
    for ds, *_ in configs:
        recs = [datasets[ds]["records"][i] for i in sorted(datasets[ds]["records"].keys())]
        n = len(recs)
        errs = sum(1 for r in recs if not r.get("pred"))
        out["summaries"][ds] = {
            "dataset": ds,
            "count": n,
            "errors": errs,
            "recall_2": round(sum(r["r2"] for r in recs) / n * 100.0, 2),
            "recall_5": round(sum(r["r5"] for r in recs) / n * 100.0, 2),
            "recall_10": round(sum(r["r10"] for r in recs) / n * 100.0, 2),
            "all_gold_5": round(sum(r["ag5"] for r in recs) / n * 100.0, 2),
        }
        out["per_query"][ds] = recs
    out["macro"] = {
        "recall_2": round(sum(out["summaries"][d]["recall_2"] for d, *_ in configs) / 3.0, 2),
        "recall_5": round(sum(out["summaries"][d]["recall_5"] for d, *_ in configs) / 3.0, 2),
        "recall_10": round(sum(out["summaries"][d]["recall_10"] for d, *_ in configs) / 3.0, 2),
        "all_gold_5": round(sum(out["summaries"][d]["all_gold_5"] for d, *_ in configs) / 3.0, 2),
    }
    (BASE_DIR / "live_pure_light_3000.json").write_text(json.dumps(out, indent=2))
    print("LIGHT_3000_COMPLETE", json.dumps(out["summaries"]), "MACRO:", json.dumps(out["macro"]), flush=True)


if __name__ == "__main__":
    main()
