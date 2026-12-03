#!/usr/bin/env python3
"""Live Ontology-RAG benchmark harness for declarative VirtualSet Light execution.
Evaluates the fixed Option A VirtualSet Light expression against the ontology server HTTP endpoint.
Zero Python scoring — every ranking is produced inside the VirtualSet runtime!
"""
import argparse, collections, concurrent.futures, gzip, json, os, re, time, urllib.request
from pathlib import Path

ENTITIR_TOOL_URL = os.environ.get("ONTOLOGY_EVAL_URL", "http://127.0.0.1:8093/api/tools/entitir_data_eval")


def call_eval(world_id: str, expr: str, timeout: float = 120.0):
    body = json.dumps({
        "world_id": world_id,
        "env": "production",
        "mode": "outline",
        "expression": expr,
        "_context": {"userId": "system"},
    }).encode("utf-8")
    req = urllib.request.Request(
        ENTITIR_TOOL_URL, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def esc_outline_str(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ")


def option_a_body(top_k: int = 10) -> str:
    """The one fixed Light VirtualSet expression over pure Entitir ontology nodes and edges.
    Zero stored doc_freq or idf — uses dynamic edge degree `m.subject().mentions().count()`.
    """
    pool_n = max(32, top_k * 3)
    spec_expr = (
        "(if (m.subject().mentions().count() <= 3) { 1.05 } else { "
        "if (m.subject().mentions().count() <= 10) { 0.88 } else { "
        "if (m.subject().mentions().count() <= 35) { 0.72 } else { 0.52 } } })"
    )
    return (
        "let ql = q.to_lower(); "
        "let zc = chunks.take(0); "
        "let s_vec = chunks.nearest(c -> c.chunk_vector)(q); "
        "let s_lex = chunks.fts(c -> [c.section_path, c.content])(q); "
        "let q_subjs = subjects.fts(s -> [s.canonical_name, s.aliases])(q).take(150)"
        "  .filter(s -> s.mentions().count() <= 160 && ql.contains(s.canonical_name.to_lower())).take(12); "
        "let q_edges = subjectMentions.gather(q_subjs)(m -> m.subject_id)(0.0)"
        f"  .reweight(m -> if (m.salience >= 1.9) {{ 0.90 * {spec_expr} }} else {{ "
        f"    if (m.subject().mentions().count() <= 28) {{ 0.18 * m.salience * {spec_expr} }} else {{ 0.0 }} "
        "  }); "
        "let q_chunk = chunks.scatter(q_edges)(m -> m.chunk_id)(0.0); "
        "let hop1 = zc.blend(s_vec)(0.75).blend(s_lex)(0.25).blend(q_chunk)(0.32); "
        "let seeds4 = hop1.take(4); "
        "let s1_edges = subjectMentions.gather(seeds4)(m -> m.chunk_id)(1.0)"
        "  .reweight(m -> if (m.subject().mentions().count() >= 2 && m.subject().mentions().count() <= 160) { "
        "    if (ql.contains(m.subject().canonical_name.to_lower())) { "
        f"      if (m.salience >= 1.9) {{ 0.15 * 1.15 * {spec_expr} }} else {{ 0.15 * m.salience * {spec_expr} }} "
        "    } else { "
        f"      if (m.salience >= 1.9) {{ 1.15 * {spec_expr} }} else {{ m.salience * {spec_expr} }} "
        "    } "
        "  } else { 0.0 }); "
        "let subjs1 = subjects.scatter(s1_edges)(m -> m.subject_id)(1.0).take(48); "
        "let h2_edges = subjectMentions.gather(subjs1)(m -> m.subject_id)(0.0)"
        "  .reweight(m -> if (m.salience >= 1.9) { 0.78 } else { "
        f"    if (m.subject().mentions().count() <= 38) {{ 0.055 * m.salience * {spec_expr} }} else {{ 0.0 }} "
        "  }); "
        "let hop2_sat = chunks.scatter(h2_edges)(m -> m.chunk_id)(0.0); "
        "let orth2 = hop2_sat.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)); "
        "let rbm2 = hop2_sat.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2)); "
        "let sig2 = zc.blend(orth2)(0.85).blend(rbm2)(0.95); "
        "let hop2 = hop2_sat.gate(sig2)(0.20); "
        "let h2_win = hop2.except(seeds4.take(2)).take(2); "
        "let s2_edges = subjectMentions.gather(h2_win)(m -> m.chunk_id)(1.0)"
        "  .reweight(m -> if (m.subject().mentions().count() >= 2 && m.subject().mentions().count() <= 160 && m.salience < 1.9) { "
        f"    m.salience * {spec_expr} "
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
        "let merged = hop1.blend(hop2)(1.0).blend(hop3)(0.50).blend(lat)(0.18); "
        f"merged.take({pool_n}).mmr(c -> c.chunk_vector)(c -> [c.section_path, c.content])(c -> c.document_id)(q)"
        f"  .take({top_k}).map(c -> c.chunk_key).to_list()"
    )


def build_option_a_expr(question: str, top_k: int = 10) -> str:
    q = esc_outline_str(question)
    return f'let q = "{q}"; ' + option_a_body(top_k)


def build_option_a_batch_expr(questions: list[str], top_k: int = 10) -> str:
    arr = "[" + ", ".join(f'"{esc_outline_str(q)}"' for q in questions) + "]"
    return f"{arr}.map(q -> {{ {option_a_body(top_k)} }})"


def parse_chunk_keys(res: dict) -> list[str]:
    rows = res.get("rows")
    if isinstance(rows, list) and rows and isinstance(rows[0], dict) and "value" in rows[0]:
        if isinstance(rows[0]["value"], str):
            return [str(r["value"]) for r in rows]
    val = res.get("result")
    if isinstance(val, list):
        return [str(x) for x in val]
    disp = str(res.get("display") or "")
    return re.findall(r"[pc]:\d+", disp)


def parse_batch_chunk_keys(res: dict, expected_n: int) -> list[list[str]]:
    rows = res.get("rows")
    if isinstance(rows, list) and len(rows) == expected_n:
        out = []
        for r in rows:
            v = r.get("value", []) if isinstance(r, dict) else r
            if isinstance(v, list):
                out.append([str(x) for x in v])
            else:
                out.append(re.findall(r"[pc]:\d+", str(v)))
        return out
    return []


def gold_indices(sample: dict, title2idxs: dict, chunk_key_map: dict) -> set[int]:
    if "paragraphs" in sample:
        gold = set()
        for p in sample.get("paragraphs", []):
            if p.get("is_supporting"):
                t = p.get("title", "").strip()
                txt = p.get("paragraph_text", "").strip()
                hit = chunk_key_map.get((t, txt[:120]))
                if hit is not None:
                    gold.add(hit)
                elif t in title2idxs:
                    gold.update(title2idxs[t])
        if gold:
            return gold
    sf = sample.get("supporting_facts", [])
    titles = set()
    if isinstance(sf, dict) and "title" in sf:
        titles.update(t.strip() for t in sf["title"])
    elif isinstance(sf, list):
        for item in sf:
            if isinstance(item, (list, tuple)) and item:
                titles.add(str(item[0]).strip())
            elif isinstance(item, dict) and "title" in item:
                titles.add(str(item["title"]).strip())
    gold = set()
    for t in titles:
        gold.update(title2idxs.get(t, []))
    return gold


def load_json_any(path: str):
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(p.read_text(encoding="utf-8"))


def run_benchmark(dataset: str, world_id: str, corpus_path: str, questions_path: str,
                  start: int, count: int, workers: int, out_path: str, batch_size: int = 20):
    corpus = load_json_any(corpus_path)
    questions_all = load_json_any(questions_path)
    qs = questions_all[start : start + count]

    title2idxs = collections.defaultdict(list)
    chunk_key_map = {}
    for idx, item in enumerate(corpus):
        t = (item.get("title") or "").strip()
        txt = (item.get("text") or item.get("paragraph_text") or "").strip()
        if txt.startswith(t + "\n"):
            body = txt[len(t) + 1 :].strip()
        else:
            body = txt
        title2idxs[t].append(idx)
        chunk_key_map[(t, body[:120])] = idx
        chunk_key_map[(t, txt[:120])] = idx

    t0 = time.time()
    results = [None] * len(qs)
    latencies = []
    errors = []
    ckpt_path = Path(out_path + ".ckpt.jsonl") if out_path else None
    if ckpt_path and ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            i = int(rec["i"])
            if 0 <= i < len(results) and results[i] is None:
                results[i] = rec["pred"]
        print(f"  [{dataset}] resumed {sum(r is not None for r in results)}/{len(qs)}", flush=True)

    batches = [
        (b, qs[b : b + batch_size])
        for b in range(0, len(qs), batch_size)
        if any(results[i] is None for i in range(b, min(b + batch_size, len(qs))))
    ]

    def eval_batch(batch_info):
        b_start, b_qs = batch_info
        t_b = time.time()
        expr = build_option_a_batch_expr([s["question"] for s in b_qs], top_k=10)
        for attempt in range(2):
            try:
                res = call_eval(world_id, expr, timeout=75.0)
                if res.get("ok", True) and not res.get("error"):
                    parsed = parse_batch_chunk_keys(res, len(b_qs))
                    if len(parsed) == len(b_qs):
                        per_q_ms = (time.time() - t_b) * 1000.0 / max(len(b_qs), 1)
                        idxs_list = [[int(k.split(":")[1]) for k in ks if ":" in k] for ks in parsed]
                        return b_start, idxs_list, per_q_ms, None
                err = str(res)[:240]
            except Exception as e:
                err = repr(e)
            # The host drops the HTTP call at 60s while the server may still be
            # finishing that evaluation. Wait for it to drain before another call.
            time.sleep(20.0)
        # Fallback per-query if batch failed
        idxs_list = []
        errs = []
        for j, s in enumerate(b_qs):
            try:
                r1 = call_eval(world_id, build_option_a_expr(s["question"], top_k=10), timeout=90.0)
                ks = parse_chunk_keys(r1)
                idxs_list.append([int(k.split(":")[1]) for k in ks if ":" in k])
            except Exception as e2:
                idxs_list.append([])
                errs.append((start + b_start + j, repr(e2)[:200]))
                time.sleep(15.0)
        per_q_ms = (time.time() - t_b) * 1000.0 / max(len(b_qs), 1)
        return b_start, idxs_list, per_q_ms, (errs[0][1] if errs else None)

    done_q = sum(r is not None for r in results)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(eval_batch, b) for b in batches]
        for fut in concurrent.futures.as_completed(futs):
            b_start, idxs_list, per_q_ms, err = fut.result()
            ckpt_lines = []
            for j, c_idxs in enumerate(idxs_list):
                results[b_start + j] = c_idxs
                latencies.append(per_q_ms)
                ckpt_lines.append(json.dumps({"i": b_start + j, "pred": c_idxs}))
            if err:
                errors.append((start + b_start, err))
            elif ckpt_path and ckpt_lines:
                with ckpt_path.open("a", encoding="utf-8") as fh:
                    fh.write("\n".join(ckpt_lines) + "\n")
            done_q = sum(r is not None for r in results)
            print(f"  [{dataset}] {done_q}/{len(qs)} done ({time.time()-t0:.1f}s, ~{per_q_ms:.0f}ms/q)", flush=True)

    r2_sum = r5_sum = r10_sum = ag5_sum = valid_q = 0
    by_type = collections.defaultdict(list)
    per_query = []
    for i, sample in enumerate(qs):
        g = gold_indices(sample, title2idxs, chunk_key_map)
        if not g:
            continue
        valid_q += 1
        pred = results[i] or []
        r2 = len(g & set(pred[:2])) / len(g)
        r5 = len(g & set(pred[:5])) / len(g)
        r10 = len(g & set(pred[:10])) / len(g)
        ag5 = 1.0 if g.issubset(set(pred[:5])) else 0.0
        r2_sum += r2
        r5_sum += r5
        r10_sum += r10
        ag5_sum += ag5
        qtype = sample.get("type") or (sample.get("id", "").split("__")[0] if "__" in str(sample.get("id", "")) else "all")
        by_type[qtype].append(r5)
        per_query.append({
            "idx": start + i,
            "id": sample.get("id", str(start + i)),
            "type": qtype,
            "gold": sorted(g),
            "pred": pred[:10],
            "r2": round(r2, 4),
            "r5": round(r5, 4),
            "r10": round(r10, 4),
            "ag5": int(ag5),
        })

    summary = {
        "dataset": dataset,
        "slice": [start, start + len(qs)],
        "valid_queries": valid_q,
        "errors": len(errors),
        "recall_2": round(100.0 * r2_sum / max(valid_q, 1), 2),
        "recall_5": round(100.0 * r5_sum / max(valid_q, 1), 2),
        "recall_10": round(100.0 * r10_sum / max(valid_q, 1), 2),
        "all_gold_5": round(100.0 * ag5_sum / max(valid_q, 1), 2),
        "median_ms_per_query": round(sorted(latencies)[len(latencies) // 2], 1) if latencies else 0.0,
        "by_type_r5": {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_type.items())},
    }
    print(f"RESULT {dataset}: {json.dumps(summary)}", flush=True)
    if errors:
        print(f"  Sample error: {errors[0]}", flush=True)
    if out_path:
        Path(out_path).write_text(json.dumps({"summary": summary, "per_query": per_query}, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--world-id", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    run_benchmark(args.dataset, args.world_id, args.corpus, args.questions,
                  args.start, args.count, args.workers, args.out, args.batch_size)
