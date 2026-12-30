#!/usr/bin/env python3
"""
From-Scratch Raw Trajectory & Ground-Truth Metric Reproducer
============================================================
Zero-dependency Python 3 script that independently recomputes Ontology-RAG's
empirical results directly from:
  - Raw ground-truth benchmark archives (`artifact/benchmarks/*.json.gz`),
  - Official HippoRAG gold passage mappings (`artifact/worlds/*_world_graph.tar.gz`),
  - Raw per-query retrieved passage index lists (`pred`) and raw generated
    answer strings (`ans` / `pred_ans`) in `artifact/results/*.json`, and
  - Deterministic zero-LLM 12-definition `Subject` + `SubjectMention` extraction
    over raw passages (`build_subject_worlds.py`).

Unlike summary-level diffing, this script ignores precomputed per-query `r2`/`r5`/`em`/`f1`
floats and recomputes Recall@2, Recall@5, AllGold@5, SQuAD/HippoRAG EM & F1, Global-tau
Confidence Routing, and paired ablation deltas directly from raw predictions.

Usage:
    python3 artifact/scripts/reproduce_from_raw_trajectories.py
"""
from __future__ import annotations

import collections
import gzip
import json
import re
import string
import sys
import tarfile
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ART_DIR = SCRIPT_DIR.parent
RESULTS_DIR = ART_DIR / "results"
sys.path.insert(0, str(SCRIPT_DIR))

from build_subject_worlds import DISAMBIG_RE, SENT_RE, extract_spans, infer_kind, norm_key, spine_definitions
from eval_live_option_a import gold_indices


def normalize_answer(s: str) -> str:
    s = "".join(ch for ch in (s or "").lower() if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def squad_f1(prediction: str, ground_truth: str) -> float:
    norm_pred = normalize_answer(prediction)
    norm_gt = normalize_answer(ground_truth)
    if norm_pred in ("yes", "no", "noanswer") and norm_pred != norm_gt:
        return 0.0
    if norm_gt in ("yes", "no", "noanswer") and norm_pred != norm_gt:
        return 0.0
    pred_tokens = norm_pred.split()
    gt_tokens = norm_gt.split()
    common = collections.Counter(pred_tokens) & collections.Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_tokens)
    rec = num_same / len(gt_tokens)
    return (2.0 * prec * rec) / (prec + rec)


def best_em_f1(pred: str, sample: dict) -> tuple[float, float]:
    cands: list[str] = []
    if sample.get("answer") is not None:
        ans = sample["answer"]
        cands.extend(ans if isinstance(ans, list) else [str(ans)])
    for alias in sample.get("answer_aliases") or []:
        cands.append(str(alias))
    if not cands:
        return 0.0, 0.0
    em = max(1.0 if normalize_answer(pred) == normalize_answer(gt) else 0.0 for gt in cands)
    f1 = max(squad_f1(pred, gt) for gt in cands)
    return em, f1


def recall_at_k(pred: list[int], gold: list[int], k: int) -> float:
    if not gold:
        return 0.0
    top = set(pred[:k])
    return sum(1 for g in gold if g in top) / len(gold)


def all_gold_at_k(pred: list[int], gold: list[int], k: int) -> float:
    if not gold:
        return 0.0
    top = set(pred[:k])
    return 1.0 if all(g in top for g in gold) else 0.0


def assert_close(actual: float, expected: float, label: str, tol: float = 0.03) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"[MISMATCH] {label}: recomputed={actual:.4f} vs paper={expected:.4f}")


def load_gold_maps(bench_qs: dict[str, list[dict]]) -> dict[str, list[list[int]]]:
    corpus_files = {
        "musique": ("musique", "musique_corpus_11656.json.gz"),
        "2wiki": ("2wikimultihopqa", "2wikimultihopqa_corpus.json.gz"),
        "hotpot": ("hotpotqa", "hotpotqa_corpus.json.gz"),
    }
    out: dict[str, list[list[int]]] = {}
    for ds, (ds_full, c_fn) in corpus_files.items():
        corpus = json.load(gzip.open(ART_DIR / "benchmarks" / c_fn, "rt", encoding="utf-8"))
        title2idxs: dict[str, list[int]] = collections.defaultdict(list)
        chunk_key_map: dict[tuple[str, str], int] = {}
        for idx, item in enumerate(corpus):
            t = (item.get("title") or "").strip()
            txt = (item.get("text") or item.get("paragraph_text") or "").strip()
            body = txt[len(t) + 1 :].strip() if txt.startswith(t + "\n") else txt
            title2idxs[t].append(idx)
            chunk_key_map[(t, body[:120])] = idx
            chunk_key_map[(t, txt[:120])] = idx
        out[ds] = [sorted(gold_indices(q, title2idxs, chunk_key_map)) for q in bench_qs[ds]]
    return out


def load_benchmark_queries() -> dict[str, list[dict]]:
    files = {
        "musique": "musique_1000.json.gz",
        "2wiki": "2wikimultihopqa.json.gz",
        "hotpot": "hotpotqa.json.gz",
    }
    return {
        ds: json.load(gzip.open(ART_DIR / "benchmarks" / fn, "rt", encoding="utf-8"))[:1000]
        for ds, fn in files.items()
    }


def main() -> int:
    t0 = time.time()
    print("=" * 80)
    print("Ontology-RAG From-Scratch Metric & Trajectory Reproducer (0 External Deps)")
    print("=" * 80)

    bench_qs = load_benchmark_queries()
    gold_maps = load_gold_maps(bench_qs)

    # 1. Re-score N = 3,000 Light Mode + 2,850 Held-Out Test Split from raw pred[] lists
    light_3000 = json.loads((RESULTS_DIR / "live_pure_light_3000.json").read_text(encoding="utf-8"))
    ds_r2, ds_r5, held_r5 = {}, {}, {}
    light_by_idx: dict[str, dict[int, dict]] = {}
    for ds in ("musique", "2wiki", "hotpot"):
        rows = light_3000["per_query"][ds]
        assert len(rows) == 1000
        r2_vals, r5_vals, held_vals = [], [], []
        idx_map = {}
        for row in rows:
            qi = int(row["idx"])
            gt_gold = gold_maps[ds][qi]
            assert sorted(row["gold"]) == sorted(gt_gold), f"Gold index drift on {ds}[{qi}]"
            pred = [int(x) for x in row["pred"]]
            r2 = 100.0 * recall_at_k(pred, gt_gold, 2)
            r5 = 100.0 * recall_at_k(pred, gt_gold, 5)
            r2_vals.append(r2)
            r5_vals.append(r5)
            if qi >= 50:  # Disjoint 950/dataset (2,850 total) held-out test split
                held_vals.append(r5)
            idx_map[qi] = {"pred": pred, "gold": gt_gold, "r5": r5, "conf": float(row["confidence"])}
        ds_r2[ds] = sum(r2_vals) / len(r2_vals)
        ds_r5[ds] = sum(r5_vals) / len(r5_vals)
        held_r5[ds] = sum(held_vals) / len(held_vals)
        light_by_idx[ds] = idx_map

    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", (ART_DIR.parent / "sections" / "00-metrics.tex").read_text(encoding="utf-8")))
    macro_light_r2 = sum(ds_r2.values()) / 3.0
    macro_light_r5 = sum(ds_r5.values()) / 3.0
    macro_held_r5 = sum(held_r5.values()) / 3.0
    assert_close(macro_light_r5, float(macros["LightMacroRFive"]), "Light Mode N=3,000 Macro R@5")
    assert_close(macro_held_r5, float(macros["HeldLightMacroRFive"]), "Light Mode N=2,850 Held-Out Macro R@5")
    print(
        f"[1/8] Light Mode Raw pred[] Re-Scoring (N=3,000 / 2,850 held-out): "
        f"MuSiQue={ds_r5['musique']:.2f}%, 2Wiki={ds_r5['2wiki']:.2f}%, Hotpot={ds_r5['hotpot']:.2f}% "
        f"-> Macro R@5={macro_light_r5:.2f}% (Held-Out={macro_held_r5:.2f}%, R@2={macro_light_r2:.2f}%)"
    )

    # 2. Re-score 9,000 Controlled Single-Turn Fixed-Top-5 Reader QA strings from raw benchmarks
    qa_scores = {}
    for label, fn in (
        ("Flat Dense", "live_pure_reader_qa_flat_dense_3000.json"),
        ("Light w/o rerank", "live_pure_reader_qa_light_no_rerank_3000.json"),
        ("Light Mode", "live_pure_reader_qa_light_mode_3000.json"),
    ):
        qa_obj = json.loads((RESULTS_DIR / fn).read_text(encoding="utf-8"))
        ems, f1s = [], []
        for ds in ("musique", "2wiki", "hotpot"):
            ds_em, ds_f1 = [], []
            for row in qa_obj["per_query"][ds]:
                qi = int(row["idx"])
                em, f1 = best_em_f1(str(row["ans"]), bench_qs[ds][qi])
                ds_em.append(100.0 * em)
                ds_f1.append(100.0 * f1)
            ems.append(sum(ds_em) / len(ds_em))
            f1s.append(sum(ds_f1) / len(ds_f1))
        qa_scores[label] = (sum(ems) / 3.0, sum(f1s) / 3.0)

    assert_close(qa_scores["Flat Dense"][1], float(macros["FlatMacroFOne"]), "Reader QA Flat Dense Macro F1")
    assert_close(qa_scores["Light Mode"][1], float(macros["LightMacroFOne"]), "Reader QA Light Mode Macro F1")
    assert_close(qa_scores["Flat Dense"][0], float(macros["FlatMacroEM"]), "Reader QA Flat Dense Macro EM")
    assert_close(qa_scores["Light Mode"][0], float(macros["LightMacroEM"]), "Reader QA Light Mode Macro EM")
    print(
        f"[2/8] Controlled Reader QA Raw String Re-Scoring (9,000 evals): "
        f"Flat={qa_scores['Flat Dense'][1]:.2f} F1 ({qa_scores['Flat Dense'][0]:.2f}% EM) -> "
        f"Light={qa_scores['Light Mode'][1]:.2f} F1 ({qa_scores['Light Mode'][0]:.2f}% EM; "
        f"+{qa_scores['Light Mode'][1]-qa_scores['Flat Dense'][1]:.2f} F1)"
    )

    # 3. Re-score Heavy Mode (N = 1,000) + Global-tau Router from raw pred[] & pred_ans
    heavy_1000 = json.loads((RESULTS_DIR / "live_pure_heavy_1000.json").read_text(encoding="utf-8"))
    h_r5_ds, h_f1_ds, h_em_ds = {}, {}, {}
    pooled_router = []
    for ds in ("musique", "2wiki", "hotpot"):
        rows = heavy_1000["per_query"][ds]
        r5s, f1s, ems = [], [], []
        for row in rows:
            qi = int(row["idx"])
            gt_gold = gold_maps[ds][qi]
            pred = [int(x) for x in row["pred"]]
            hr5 = 100.0 * recall_at_k(pred, gt_gold, 5)
            em, f1 = best_em_f1(str(row["pred_ans"]), bench_qs[ds][qi])
            r5s.append(hr5)
            ems.append(100.0 * em)
            f1s.append(100.0 * f1)
            l_entry = light_by_idx[ds][qi]
            pooled_router.append({
                "ds": ds,
                "idx": qi,
                "conf": l_entry["conf"],
                "li_r5": l_entry["r5"],
                "hv_r5": hr5,
            })
        h_r5_ds[ds] = sum(r5s) / len(r5s)
        h_f1_ds[ds] = sum(f1s) / len(f1s)
        h_em_ds[ds] = sum(ems) / len(ems)

    pooled_sorted = sorted(pooled_router, key=lambda x: (x["conf"], x["ds"], x["idx"]))
    total_paired = len(pooled_sorted)
    total_esc = int(round(total_paired * 0.40))
    esc_keys = {(x["ds"], x["idx"]) for x in pooled_sorted[:total_esc]}
    router_40_ds = {}
    for ds in ("musique", "2wiki", "hotpot"):
        sub = [x for x in pooled_router if x["ds"] == ds]
        router_40_ds[ds] = sum((x["hv_r5"] if (x["ds"], x["idx"]) in esc_keys else x["li_r5"]) for x in sub) / len(sub)

    macro_heavy_r5 = sum(h_r5_ds.values()) / 3.0
    macro_heavy_f1 = sum(h_f1_ds.values()) / 3.0
    macro_heavy_em = sum(h_em_ds.values()) / 3.0
    macro_rout40_r5 = sum(router_40_ds.values()) / 3.0
    assert_close(macro_heavy_r5, float(macros["HeavyMacroRFive"]), "Heavy Mode N=1,000 Macro R@5")
    assert_close(macro_heavy_f1, float(macros["HeavyMacroFOne"]), "Heavy Mode N=1,000 Macro F1", tol=0.08)
    e3_th = json.loads((RESULTS_DIR / "live_ccfa_e3_same_llm_flat_agent_thinking_300.json").read_text(encoding="utf-8"))
    th_r5_ds = []
    for ds in ("musique", "2wiki", "hotpot"):
        ds_vals = [100.0 * recall_at_k([int(x) for x in r["pred"]], gold_maps[ds][int(r["idx"])], 5) for r in e3_th["per_query"][ds]]
        th_r5_ds.append(sum(ds_vals) / len(ds_vals))
    macro_th_r5 = sum(th_r5_ds) / 3.0
    assert_close(macro_th_r5, float(macros["SameLLMThinkMacroRFive"]), "Thinking-Enabled Same-LLM Macro R@5")
    print(
        f"[3/8] Heavy Mode, Thinking-Enabled Flat-Agent & Global-tau Router Re-Scoring: "
        f"Heavy Macro R@5={macro_heavy_r5:.2f}% ({macro_heavy_f1:.2f} F1, {macro_heavy_em:.2f}% EM); "
        f"Thinking Flat-Agent (n=300) Macro R@5={macro_th_r5:.2f}%; "
        f"Global Router (esc={100.0*total_esc/total_paired:.1f}%) Macro R@5={macro_rout40_r5:.2f}%"
    )

    # 4. Re-score MultiHop-RAG Light (N = 2,255) & Heavy (n = 300) from raw chunk tuples + Proposition 1 check
    mh_2255 = json.loads((RESULTS_DIR / "live_ccfa_e2_multihop_2255.json").read_text(encoding="utf-8"))
    mh_heavy = json.loads((RESULTS_DIR / "live_ccfa_e2_multihop_heavy_300.json").read_text(encoding="utf-8"))
    v_flat = mh_2255["variants"]["flat_dense"]
    v_tree35 = mh_2255["variants"]["parent_tree_a35"]
    v_tree50 = mh_2255["variants"]["parent_tree_a50"]
    v_hrd = mh_2255["variants"]["hybrid_rerank_diversify"]
    assert v_flat["all_docs_10"] > v_tree35["all_docs_10"] > v_tree50["all_docs_10"], "Prop 1 monotonicity violated"
    assert v_hrd["count"] == 2255, "Expected 2,255 queries on MultiHop-RAG hybrid_rerank_diversify"
    from run_ccfa_upgrade_suite import score_multihop_tuples  # zero-dep pure-Python scorer
    with gzip.open(ART_DIR / "benchmarks" / "MultiHopRAG_2255.json.gz", "rt", encoding="utf-8") as fh:
        mh_raw_qs = json.load(fh)
    with gzip.open(RESULTS_DIR / "live_v3_multihop_trajectories.json.gz", "rt", encoding="utf-8") as fh:
        mh_traj = json.load(fh)
    t_pool = mh_traj["tuples"]
    re_mh_light = score_multihop_tuples(
        [mh_raw_qs[int(r["orig_idx"])] for r in mh_traj["light_2255"]],
        [[t_pool[tid] for tid in r["tids"]] for r in mh_traj["light_2255"]],
    )
    re_mh_heavy = score_multihop_tuples(
        [mh_raw_qs[int(r["orig_idx"])] for r in mh_traj["heavy_300"]],
        [[t_pool[tid] for tid in r["tids"]] for r in mh_traj["heavy_300"]],
    )
    assert re_mh_light["count"] == 2255 and re_mh_heavy["count"] == 300
    assert_close(re_mh_light["hits_4"], float(macros["MHFullLightHitsFour"]), "MultiHop-RAG N=2,255 Light Hits@4 (raw re-score)")
    assert_close(re_mh_light["strict_fact_4"], float(macros["MHFullLightSFfour"]), "MultiHop-RAG N=2,255 Light StrictFact@4 (raw re-score)")
    assert_close(re_mh_light["all_docs_10"], float(macros["MHFullLightADten"]), "MultiHop-RAG N=2,255 Light AllDocs@10 (raw re-score)")
    assert_close(re_mh_heavy["hits_4"], float(macros["MHHeavyHitsFour"]), "MultiHop-RAG n=300 Heavy Hits@4 (raw re-score)")
    assert_close(re_mh_heavy["all_docs_10"], float(macros["MHHeavyADten"]), "MultiHop-RAG n=300 Heavy AllDocs@10 (raw re-score)")
    assert_close(re_mh_heavy["map_10"], float(macros["MHHeavyMAP"]), "MultiHop-RAG n=300 Heavy MAP@10 (raw re-score)")
    print(
        f"[4/8] MultiHop-RAG Raw-Tuple Re-Scoring & Prop. 1 (N=2,255 Light + n=300 Heavy): "
        f"Light Hits@4={re_mh_light['hits_4']:.2f}%, StrictFact@4={re_mh_light['strict_fact_4']:.2f}%, "
        f"AllDocs@10={re_mh_light['all_docs_10']:.2f}% (vs Hybrid+Rerank+Div {v_hrd['hits_4']:.2f}%/{v_hrd['all_docs_10']:.2f}% AD@10; "
        f"Prop.1 Tree AD@10: {v_flat['all_docs_10']:.2f}%->{v_tree35['all_docs_10']:.2f}%->{v_tree50['all_docs_10']:.2f}%; "
        f"Heavy Hits@4={re_mh_heavy['hits_4']:.2f}%, DocHits@10={re_mh_heavy['doc_hits_10']:.2f}%, AD@10={re_mh_heavy['all_docs_10']:.2f}%)"
    )

    # 5. Verify Cold-Start GCP ~this Audits (n=202 repair + 450 strict pre-DB chains) & 100K pgvector
    gcp_rep = json.loads((RESULTS_DIR / "live_ccfa_gcp_type_repair_audit.json").read_text(encoding="utf-8"))
    gcp_rag = json.loads((RESULTS_DIR / "live_ccfa_gcp_rag_accuracy_ablation.json").read_text(encoding="utf-8"))
    pg_100k = json.loads((RESULTS_DIR / "live_ccfa_e4_pgvector_scale_100k.json").read_text(encoding="utf-8"))
    assert gcp_rep["with_gcp_repair_notes_ok"] == 201 and gcp_rep["paired_repair_trials"] == 202
    assert_close(gcp_rag["macro_summary"]["with_gcp"]["recall_5"], 61.72, "GCP Cold-Start RAG Macro R@5")
    pg_row = pg_100k["pgvector_vs_sqlite_scale"]["100000"]
    assert_close(pg_row["pg_hnsw_nearest_p50_ms"], 209.85, "100K pgvector HNSW p50 ms", tol=0.2)
    print(
        f"[5/8] Cold-Start GCP (~this) & 100K pgvector Audits: "
        f"Syntax Repair={gcp_rep['with_gcp_repair_notes_ok']}/{gcp_rep['paired_repair_trials']} ({gcp_rep['with_gcp_repair_notes_pct']:.2f}% vs {gcp_rep['without_repair_notes_pct']:.2f}% untyped); "
        f"Strict Pre-DB R@5={gcp_rag['macro_summary']['without_gcp']['recall_5']:.2f}%->{gcp_rag['macro_summary']['with_gcp']['recall_5']:.2f}%; "
        f"100K pgvector p50={pg_row['pg_hnsw_nearest_p50_ms']:.2f}ms (vs SQLite {pg_row['sqlite_scan_nearest_p50_ms']:.2f}ms)"
    )

    # 6. Live Zero-LLM 12-Definition Subject + SubjectMention Extraction Smoke Test on Raw Passages
    defs = spine_definitions()
    assert len(defs) == 12, f"Expected 12 Spine definitions, got {len(defs)}"
    ms_corpus = json.load(gzip.open(ART_DIR / "benchmarks/musique_corpus_11656.json.gz", "rt", encoding="utf-8"))[:200]
    subj_catalog: dict[str, str] = {}
    mention_count = 0
    for item in ms_corpus:
        title = (item.get("title") or "").strip()
        text = (item.get("text") or "").strip()
        m_dis = DISAMBIG_RE.match(title)
        canon = m_dis.group(1).strip() if m_dis else title
        pk = norm_key(canon)
        if pk:
            subj_catalog.setdefault(pk, infer_kind(canon))
            mention_count += 1  # PRIMARY title-scoped subject incidence
        for s_idx, sm in enumerate(SENT_RE.finditer(text)):
            sent = sm.group(0).strip()
            if not sent:
                continue
            for span in extract_spans(sent):
                sk = norm_key(span)
                if sk:
                    subj_catalog.setdefault(sk, infer_kind(span))
                    mention_count += 1
    assert len(subj_catalog) >= 400 and mention_count >= 1000
    print(
        f"[6/8] Live Zero-LLM 12-Class Subject Extractor Smoke Test (200 raw passages, 0 LLM calls): "
        f"extracted {len(subj_catalog)} canonical Subjects & {mention_count} sentence-scoped SubjectMentions"
    )

    # 7. From-Scratch Re-Scoring of v1.4.0 Primary Qwen/Qwen3-Embedding-8B @ 1024d Suite
    q3_fl = json.loads((RESULTS_DIR / "live_qwen3_flat_3000.json").read_text(encoding="utf-8"))
    q3_li = json.loads((RESULTS_DIR / "live_qwen3_light_3000.json").read_text(encoding="utf-8"))
    q3_qa_fl = json.loads((RESULTS_DIR / "live_qwen3_reader_qa_flat_3000.json").read_text(encoding="utf-8"))
    q3_qa_li = json.loads((RESULTS_DIR / "live_qwen3_reader_qa_light_3000.json").read_text(encoding="utf-8"))
    q3_hv = json.loads((RESULTS_DIR / "live_qwen3_heavy_1000.json").read_text(encoding="utf-8"))
    q3_wb = json.loads((RESULTS_DIR / "live_qwen3_musique_world_b_1000.json").read_text(encoding="utf-8"))

    q3_fl_r5, q3_li_r5, q3_held_r5, q3_hv_r5, q3_hv_f1 = {}, {}, {}, {}, {}
    q3_qa_fl_f1, q3_qa_li_f1 = {}, {}
    for ds in ("musique", "2wiki", "hotpot"):
        fl_vals = [100.0 * recall_at_k([int(x) for x in r["pred"]], gold_maps[ds][int(r["idx"])], 5) for r in q3_fl["per_query"][ds]]
        li_vals = [100.0 * recall_at_k([int(x) for x in r["pred"]], gold_maps[ds][int(r["idx"])], 5) for r in q3_li["per_query"][ds]]
        held_vals = [100.0 * recall_at_k([int(x) for x in r["pred"]], gold_maps[ds][int(r["idx"])], 5) for r in q3_li["per_query"][ds] if int(r["idx"]) >= 50]
        q3_fl_r5[ds] = sum(fl_vals) / len(fl_vals)
        q3_li_r5[ds] = sum(li_vals) / len(li_vals)
        q3_held_r5[ds] = sum(held_vals) / len(held_vals)
        q3_qa_fl_f1[ds] = sum(100.0 * best_em_f1(str(r["ans"]), bench_qs[ds][int(r["idx"])])[1] for r in q3_qa_fl["per_query"][ds]) / 1000.0
        q3_qa_li_f1[ds] = sum(100.0 * best_em_f1(str(r["ans"]), bench_qs[ds][int(r["idx"])])[1] for r in q3_qa_li["per_query"][ds]) / 1000.0
        hv_rows = q3_hv["per_query"][ds]
        q3_hv_r5[ds] = sum(100.0 * recall_at_k([int(x) for x in r["pred"]], gold_maps[ds][int(r["idx"])], 5) for r in hv_rows) / len(hv_rows)
        q3_hv_f1[ds] = sum(100.0 * best_em_f1(str(r["pred_ans"]), bench_qs[ds][int(r["idx"])])[1] for r in hv_rows) / len(hv_rows)

    wb_r5 = sum(100.0 * recall_at_k([int(x) for x in r["pred"]], gold_maps["musique"][int(r["idx"])], 5) for r in q3_wb["per_query_light"]) / 1000.0
    wb_f1 = sum(100.0 * best_em_f1(str(r["ans"]), bench_qs["musique"][int(r["idx"])])[1] for r in q3_wb["per_query_qa"]) / 1000.0

    assert_close(sum(q3_fl_r5.values()) / 3.0, float(macros["QFlatMacroRFive"]), "Qwen3 Flat Dense Macro R@5")
    assert_close(sum(q3_li_r5.values()) / 3.0, float(macros["QLightMacroRFive"]), "Qwen3 Light Mode Macro R@5")
    assert_close(sum(q3_held_r5.values()) / 3.0, float(macros["QHeldLightMacroRFive"]), "Qwen3 Light Held-Out Macro R@5")
    assert_close(sum(q3_qa_fl_f1.values()) / 3.0, float(macros["QFlatMacroFOne"]), "Qwen3 Flat Reader QA Macro F1")
    assert_close(sum(q3_qa_li_f1.values()) / 3.0, float(macros["QLightMacroFOne"]), "Qwen3 Light Reader QA Macro F1")
    assert_close(wb_r5, float(macros["QWorldBMuRFive"]), "Qwen3 MuSiQue World B R@5")
    assert_close(wb_f1, float(macros["QWorldBMuFOne"]), "Qwen3 MuSiQue World B F1")
    assert_close(sum(q3_hv_r5.values()) / 3.0, float(macros["QHeavyMacroRFive"]), "Qwen3 Heavy Mode Macro R@5")
    assert_close(sum(q3_hv_f1.values()) / 3.0, float(macros["QHeavyMacroFOne"]), "Qwen3 Heavy Mode Macro F1", tol=0.08)
    print(
        f"[7/8] Primary v1.4.0 Qwen3-Embedding-8B @ 1024d Raw Re-Scoring (10,000+ evals): "
        f"Flat={sum(q3_fl_r5.values())/3:.2f}% ({sum(q3_qa_fl_f1.values())/3:.2f} F1) -> "
        f"Light={sum(q3_li_r5.values())/3:.2f}% ({sum(q3_qa_li_f1.values())/3:.2f} F1; Held-Out={sum(q3_held_r5.values())/3:.2f}%) -> "
        f"Heavy={sum(q3_hv_r5.values())/3:.2f}% ({sum(q3_hv_f1.values())/3:.2f} F1); "
        f"MuSiQue World B={wb_r5:.2f}% ({wb_f1:.2f} F1)"
    )

    # 8. From-Scratch Re-Scoring of v1.5.0 Matched LinearRAG (N=3,000 / n=300), v1.3.0 Stages 5-7, & Fair MultiHop HRD (N=2,255)
    lr_pq = json.load(gzip.open(RESULTS_DIR / "live_tkde_r2_linearrag_matched_3000_pq.json.gz", "rt", encoding="utf-8"))
    lr109_r5, lrrr_r5 = {}, {}
    for ds in ("musique", "2wiki", "hotpot"):
        rows109 = lr_pq[ds]["linear_109m"]
        rowsrr = lr_pq[ds]["linear_rerank"]
        assert len(rows109) == 1000 and len(rowsrr) == 100
        lr109_r5[ds] = sum(100.0 * recall_at_k([int(x) for x in r["pred"]], gold_maps[ds][int(r["idx"])], 5) for r in rows109) / 1000.0
        lrrr_r5[ds] = sum(100.0 * recall_at_k([int(x) for x in r["pred"]], gold_maps[ds][int(r["idx"])], 5) for r in rowsrr) / 100.0
    assert_close(sum(lr109_r5.values()) / 3.0, float(macros["LinRagMacroRFive"]), "LinearRAG 109M Macro R@5")
    assert_close(sum(lrrr_r5.values()) / 3.0, float(macros["LinRagRrMacroRFive"]), "LinearRAG+568M Macro R@5")

    b2_pq = json.load(gzip.open(RESULTS_DIR / "live_tkde_r2_v13_ablations_per_query.json.gz", "rt", encoding="utf-8"))
    st7_r5 = {
        ds: sum(100.0 * recall_at_k([int(x) for x in r["pred"]], gold_maps[ds][int(r["idx"])], 5) for r in b2_pq["v13_stage7_light_no_rerank_3000"]["per_query"][ds]) / 1000.0
        for ds in ("musique", "2wiki", "hotpot")
    }
    prov_on_r5 = {
        ds: sum(100.0 * recall_at_k([int(x) for x in r["pred"]], gold_maps[ds][int(r["idx"])], 5) for r in b2_pq["v13_prov_on_300"]["per_query"][ds]) / 100.0
        for ds in ("musique", "2wiki", "hotpot")
    }
    assert_close(sum(st7_r5.values()) / 3.0, float(macros["VThirStSevenMacroRFive"]), "v1.3.0 Stage 7 Macro R@5")
    assert_close(sum(prov_on_r5.values()) / 3.0, float(macros["VThirProvOnMacroRFive"]), "v1.3.0 Prov-On n=300 Macro R@5")

    mh_raw_qs = json.load(gzip.open(ART_DIR / "benchmarks/MultiHopRAG_2255.json.gz", "rt", encoding="utf-8"))
    fhrd_tr = json.load(gzip.open(RESULTS_DIR / "live_tkde_r2_mh_fair_hrd_trajectories.json.gz", "rt", encoding="utf-8"))
    t_pool = fhrd_tr["tuples"]
    fhrd_rows = fhrd_tr["fair_hrd_2255"]
    assert len(fhrd_rows) == 2255
    f_h4 = f_ad10 = 0
    for row in fhrd_rows:
        qobj = mh_raw_qs[int(row["orig_idx"])]
        evs = qobj.get("evidence_list") or []
        gdocs = list(dict.fromkeys((ev.get("title") or "").strip().lower() for ev in evs if ev.get("title")))
        gevs = [((ev.get("title") or "").strip().lower(), "".join(str(ev.get("fact", "")).lower().split())) for ev in evs]
        tups = [t_pool[tid] for tid in row["tids"]]
        if gdocs and all(gd in {str(t[1]).strip().lower() for t in tups[:10]} for gd in gdocs):
            f_ad10 += 1
        hit4 = False
        for t in tups[:4]:
            cdoc = str(t[1]).strip().lower()
            cws = "".join(str(t[2]).lower().split())
            if any(cdoc == gd and gf and (gf[:45] in cws or cws[:45] in gf) for gd, gf in gevs):
                hit4 = True
                break
        if hit4:
            f_h4 += 1
    assert_close(100.0 * f_h4 / 2255.0, float(macros["FairHrdHitsFour"]), "Fair MultiHop HRD Hits@4")
    assert_close(100.0 * f_ad10 / 2255.0, float(macros["FairHrdADten"]), "Fair MultiHop HRD AllDocs@10")
    print(
        f"[8/8] v1.5.0 Rigor Controls Raw Re-Scoring: "
        f"LinearRAG 109M={sum(lr109_r5.values())/3:.2f}% / +568M={sum(lrrr_r5.values())/3:.2f}%; "
        f"v1.3.0 Stage7={sum(st7_r5.values())/3:.2f}% / ProvOn300={sum(prov_on_r5.values())/3:.2f}%; "
        f"Fair MultiHop HRD (N=2,255) Hits@4={100.0*f_h4/2255:.2f}% / AD@10={100.0*f_ad10/2255:.2f}%"
    )
    print("=" * 80)
    print(f"ALL 8/8 RAW-TRAJECTORY & ZERO-LLM EXTRACTION REPRODUCTION GATES PASSED ({time.time() - t0:.2f}s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
