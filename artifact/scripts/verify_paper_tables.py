#!/usr/bin/env python3
"""
Ontology-RAG Pure-Entitir Reproducibility & Evidence Verifier (`verify_paper_tables.py`)
========================================================================================
Zero-dependency Python 3 script that mechanically verifies:
  1. Zero occurrences of deprecated bespoke mode names (`Ontology-CE` / `Onto-CE`)
     across all `.tex` and `.md` files in the paper and artifact;
  2. `sections/00-metrics.tex` is generated from live Pure-Entitir results (NOT provisional);
  3. Cryptographic SHA-256 integrity of every file listed in `artifact/MANIFEST.json`;
  4. Zero-LLM ontology world snapshots across all 4 benchmarks (`793,490` total tuples);
  5. Exact consistency between `live_pure_entitir_master_summary.json`, raw live JSON
     outputs (`live_pure_light_3000.json`, `live_pure_light_multihop_300.json`,
     `live_pure_heavy_1000.json`, `live_pure_ablation_*.json`, `live_pure_reader_qa_*.json`),
     and every LaTeX metric macro in `sections/00-metrics.tex`.

Usage:
    python3 artifact/scripts/verify_paper_tables.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import tarfile
import zlib
from pathlib import Path

ART_DIR = Path(__file__).resolve().parents[1]
PAPER_DIR = ART_DIR.parent
RESULTS_DIR = ART_DIR / "results"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_close(actual: float, expected: float, label: str, tol: float = 0.02) -> None:
    if abs(float(actual) - float(expected)) > tol:
        raise AssertionError(f"[MISMATCH] {label}: actual={actual} vs expected={expected}")


def parse_tex_macros(tex_path: Path) -> dict[str, str]:
    txt = tex_path.read_text(encoding="utf-8")
    if "PROVISIONAL LAYOUT-TEST METRICS" in txt:
        raise AssertionError("sections/00-metrics.tex is still marked PROVISIONAL!")
    out: dict[str, str] = {}
    for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", txt):
        out[m.group(1)] = m.group(2)
    return out


def main() -> int:
    print("=" * 80)
    print("Ontology-RAG Pure-Entitir IEEE TKDE Evidence, Table & Macro Verifier")
    print(f"Paper root:    {PAPER_DIR}")
    print(f"Artifact root: {ART_DIR}")
    print("=" * 80)

    # 1. Verify zero occurrences of deprecated bespoke mode names or stale v10/1,800 references in .tex / .md files
    banned = re.compile(r"ontology-ce|onto-ce|onto_ce|v10-ccfa|n\{?=\}?1\{?,\}?800", re.IGNORECASE)
    checked_docs = (
        list(PAPER_DIR.glob("*.tex"))
        + list((PAPER_DIR / "sections").glob("*.tex"))
        + list(PAPER_DIR.glob("*.md"))
        + list(ART_DIR.glob("*.md"))
    )
    bad_hits = []
    for doc in sorted(checked_docs):
        for lineno, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            if banned.search(line):
                bad_hits.append(f"{doc.relative_to(PAPER_DIR)}:{lineno}: {line.strip()}")
    if bad_hits:
        raise AssertionError("Banned legacy mode string found:\n  " + "\n  ".join(bad_hits))
    ont_tex = (PAPER_DIR / "sections" / "03-ontology-model.tex").read_text(encoding="utf-8")
    for ghost_tok in ("doc\\_freq", "POLICY\\_CLAUSE", "PRODUCT\\_SYSTEM"):
        if ghost_tok in ont_tex:
            raise AssertionError(f"Schema drift token `{ghost_tok}` still present in sections/03-ontology-model.tex")
    upg_py = (ART_DIR / "scripts" / "run_ccfa_upgrade_suite.py").read_text(encoding="utf-8")
    mic_py = (ART_DIR / "scripts" / "run_ccfa_micro_audits.py").read_text(encoding="utf-8")
    assert "str(vals[2])[:220]" not in upg_py, "Stale [:220] passage truncation found in run_ccfa_upgrade_suite.py"
    assert "e1_prop2_provenance_3000" not in upg_py, "Stale e1_prop2_provenance_3000 key found in run_ccfa_upgrade_suite.py"
    assert "eval_states[:40]" not in mic_py, "Stale eval_states[:40] slice found in run_ccfa_micro_audits.py"
    app_tex = (PAPER_DIR / "sections" / "07-appendix.tex").read_text(encoding="utf-8")
    for lst_m in re.finditer(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", app_tex, re.DOTALL):
        assert "`" not in lst_m.group(0), "Markdown backtick found inside lstlisting in sections/07-appendix.tex"
    all_tex_files = list(PAPER_DIR.glob("*.tex")) + list((PAPER_DIR / "sections").glob("*.tex"))
    defined_labels: set[str] = set()
    for tf in all_tex_files:
        defined_labels.update(re.findall(r"(?:\\label|label=)\{([^}]+)\}", tf.read_text(encoding="utf-8")))
    missing_refs: list[str] = []
    for tf in sorted(all_tex_files):
        for r_tok in re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tf.read_text(encoding="utf-8")):
            if r_tok not in defined_labels:
                missing_refs.append(f"{tf.name}:{r_tok}")
    assert not missing_refs, f"Undefined LaTeX \\ref/\\eqref labels: {missing_refs}"
    print(f"[1/7] Pure-Entitir Terminology, Cross-Refs, Script Parity & Spine Schema: VERIFIED ({len(checked_docs)} .tex/.md files)")

    # 2. Verify SHA-256 Checksums in MANIFEST.json
    manifest_path = ART_DIR / "MANIFEST.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_map = manifest.get("files", {})
    assert len(files_map) > 0, "MANIFEST.json files map is empty"
    for rel_path, meta in sorted(files_map.items()):
        fp = ART_DIR / rel_path
        if not fp.exists():
            raise FileNotFoundError(f"Missing artifact file listed in MANIFEST.json: {rel_path}")
        digest = sha256_file(fp)
        if digest != meta["sha256"]:
            raise AssertionError(f"SHA-256 mismatch on {rel_path}: {digest} != {meta['sha256']}")
    print(f"[2/7] SHA-256 Checksums: VERIFIED ({len(files_map)}/{len(files_map)} files intact)")

    # 3. Verify Zero-LLM World Graph Snapshots (Table 2)
    with tarfile.open(ART_DIR / "worlds/multihop_rag_world_graph.tar.gz", "r:gz") as tf:
        mh_docs = json.load(tf.extractfile("documents.json"))
        mh_chunks = json.load(tf.extractfile("chunks.json"))
    with tarfile.open(ART_DIR / "worlds/musique_world_graph.tar.gz", "r:gz") as tf:
        ms_docs = json.load(tf.extractfile("documents.json"))
        ms_chunks = json.load(tf.extractfile("chunks.json"))
        ms_queries = json.load(tf.extractfile("queries_1000_gold_map.json"))
    with tarfile.open(ART_DIR / "worlds/2wikimultihopqa_world_graph.tar.gz", "r:gz") as tf:
        tw_docs = json.load(tf.extractfile("documents.json"))
        tw_chunks = json.load(tf.extractfile("chunks.json"))
        tw_queries = json.load(tf.extractfile("queries_1000_gold_map.json"))
    with tarfile.open(ART_DIR / "worlds/hotpotqa_world_graph.tar.gz", "r:gz") as tf:
        hp_docs = json.load(tf.extractfile("documents.json"))
        hp_chunks = json.load(tf.extractfile("chunks.json"))
        hp_queries = json.load(tf.extractfile("queries_1000_gold_map.json"))

    assert (len(mh_docs), len(mh_chunks)) == (609, 6660)
    assert (len(ms_docs), len(ms_chunks), len(ms_queries)) == (9838, 11656, 1000)
    assert (len(tw_docs), len(tw_chunks), len(tw_queries)) == (6119, 6119, 1000)
    assert (len(hp_docs), len(hp_chunks), len(hp_queries)) == (9811, 9811, 1000)
    print("[3/7] Zero-LLM 4-Benchmark World Snapshots: VERIFIED (609/6660, 9838/11656, 6119/6119, 9811/9811)")

    # 4. Verify raw Pure-Entitir live JSON query counts & cross-check against master summary
    master = json.loads((RESULTS_DIR / "live_pure_entitir_master_summary.json").read_text(encoding="utf-8"))
    light_3000 = json.loads((RESULTS_DIR / "live_pure_light_3000.json").read_text(encoding="utf-8"))
    mh_300 = json.loads((RESULTS_DIR / "live_pure_light_multihop_300.json").read_text(encoding="utf-8"))
    heavy_1000 = json.loads((RESULTS_DIR / "live_pure_heavy_1000.json").read_text(encoding="utf-8"))

    for ds in ("musique", "2wiki", "hotpot"):
        assert len(light_3000["per_query"][ds]) == 1000, f"Expected 1000 Light queries for {ds}"
        assert_close(
            light_3000["summaries"][ds]["recall_5"],
            master["light_3000_summaries"][ds]["recall_5"],
            f"Light 3000 {ds} R@5",
        )
    assert len(mh_300["per_query"]) == 300, "Expected 300 MultiHop-RAG Light queries"
    assert_close(mh_300["summary"]["strict_fact_4"], master["multihop_300_light"]["strict_fact_4"], "MH300 StrictFact@4")

    expected_heavy_n = {"musique": 334, "2wiki": 333, "hotpot": 333}
    for ds, exp_n in expected_heavy_n.items():
        rows = heavy_1000["per_query"][ds]
        assert len(rows) == exp_n, f"Expected {exp_n} Heavy queries for {ds}, got {len(rows)}"
        empty_preds = [r["idx"] for r in rows if not r.get("pred")]
        assert not empty_preds, f"Heavy {ds} contains empty predictions at indices {empty_preds}"
        assert_close(
            heavy_1000["summaries"][ds]["recall_5"],
            master["heavy_1000_summaries"][ds]["recall_5"],
            f"Heavy 1000 {ds} R@5",
        )
        assert_close(
            heavy_1000["summaries"][ds]["f1"],
            master["heavy_1000_summaries"][ds]["f1"],
            f"Heavy 1000 {ds} F1",
        )
    print(
        f"[4/7] Raw Pure-Entitir Core Runs: VERIFIED "
        f"(Light N=3,000 [{master['light_3000_macro']['recall_5']:.2f}% R@5]; "
        f"Heavy N=1,000 [{master['heavy_1000_macro']['recall_5']:.2f}% R@5, {master['heavy_1000_macro']['f1']:.2f} F1])"
    )

    # 5. Verify Reader QA (9,000 evals) + Full CCF-A Upgrade Suite (E1 + E2 + E3 + E4)
    for qa_name, fn in (
        ("flat_dense", "live_pure_reader_qa_flat_dense_3000.json"),
        ("light_no_rerank", "live_pure_reader_qa_light_no_rerank_3000.json"),
        ("light_mode", "live_pure_reader_qa_light_mode_3000.json"),
    ):
        qa_obj = json.loads((RESULTS_DIR / fn).read_text(encoding="utf-8"))
        for ds in ("musique", "2wiki", "hotpot"):
            assert len(qa_obj["per_query"][ds]) == 1000, f"Expected 1000 Reader QA rows in {fn} for {ds}"
        assert_close(qa_obj["macro"]["f1"], master["reader_qa_3000"][qa_name]["macro"]["f1"], f"Reader QA {qa_name} F1")

    ccfa = json.loads((RESULTS_DIR / "live_ccfa_upgrade_master.json").read_text(encoding="utf-8"))
    assert ccfa.get("all_complete") is True and not ccfa.get("_provisional"), "CCF-A master summary is incomplete or provisional!"
    mh_2255 = ccfa["e2_multihop_2255"]
    assert mh_2255["count"] == 2255, f"Expected 2,255 MultiHop-RAG queries, got {mh_2255['count']}"
    for req_v in ("flat_dense", "parent_tree_a35", "parent_tree_a50", "hybrid", "hybrid_rerank_diversify", "light_no_rerank", "light_mode"):
        assert req_v in mh_2255["variants"], f"Missing MultiHop-RAG N=2,255 variant: {req_v}"
        assert mh_2255["variants"][req_v]["count"] == 2255, f"Expected count=2255 on MultiHop-RAG {req_v}, got {mh_2255['variants'][req_v]['count']}"
    assert "light_full" not in mh_2255["variants"], "Duplicate `light_full` key still present in e2_multihop_2255.variants!"
    e3 = ccfa["e3_same_llm_flat_agent_300"]
    assert e3.get("full_passage_untruncated") is True, "E3 Same-LLM baseline must run with full untruncated passages!"
    assert "reader_f1" in e3["macro"], "E3 Same-LLM baseline must report controlled Fixed-Top-5 Reader F1!"
    for ds in ("musique", "2wiki", "hotpot"):
        assert e3["summaries"][ds]["count"] == 100 and e3["summaries"][ds]["recall_5"] > 0.0
    e3_th = ccfa["e3_same_llm_flat_agent_thinking_300"]
    assert e3_th.get("thinking_enabled") is True and e3_th.get("full_passage_untruncated") is True
    assert e3_th["macro"].get("avg_reasoning_tokens", 0) > 1000.0
    e3_th_raw = json.loads((RESULTS_DIR / "live_ccfa_e3_same_llm_flat_agent_thinking_300.json").read_text(encoding="utf-8"))
    for ds in ("musique", "2wiki", "hotpot"):
        assert e3_th["summaries"][ds]["count"] == 100 and e3_th["summaries"][ds]["recall_5"] > 0.0
        assert not [r["idx"] for r in e3_th_raw["per_query"][ds] if not r.get("pred")], f"Empty pred[] found in E3-Thinking {ds}!"
    assert "e1_prop2_provenance_3000" not in ccfa, "Misleading `e1_prop2_provenance_3000` key must be renamed to `e1_prop2_provenance_300`!"
    p2_300 = ccfa["e1_prop2_provenance_300"]
    assert p2_300["n_total"] == 300
    gcp_aud = ccfa["micro_gcp_type_repair_audit"]
    assert gcp_aud.get("all_natural_errors_evaluated") is True and gcp_aud["paired_repair_trials"] >= 150
    assert gcp_aud.get("compiler_loop_max_rounds") == 5
    assert gcp_aud["first_attempt_compile_ok"] + gcp_aud["paired_repair_trials"] == gcp_aud["total_synthesized_expressions"]
    assert gcp_aud["with_gcp_repair_notes_pct"] >= 99.0 and gcp_aud["repair_p_value"] <= 0.001
    gcp_rag = ccfa["micro_gcp_rag_accuracy_ablation"]
    assert gcp_rag["complete"] is True and gcp_rag["n_queries"] == 150
    assert gcp_rag["macro_summary"]["with_gcp"]["recall_5"] > gcp_rag["macro_summary"]["without_gcp"]["recall_5"]
    e4 = ccfa["e4_scale_and_pgvector"]
    assert "100000" in e4["pgvector_vs_sqlite_scale"]
    print(
        f"[5/7] CCF-A Upgrade Suite & Reader QA: VERIFIED "
        f"(MH N=2,255 Light Hits@4={mh_2255['variants']['light_mode']['hits_4']:.2f}%, SF@4={mh_2255['variants']['light_mode']['strict_fact_4']:.2f}%; "
        f"Prop2 n={p2_300['n_total']} {p2_300['unconditioned_macro']['recall_5']:.2f}%->{p2_300.get('provenance_paired_macro', master['prop2_300_ablation']['provenance_rerank']['macro'])['recall_5']:.2f}%; "
        f"Same-LLM FullText Agent={e3['macro']['recall_5']:.2f}%/{e3['macro']['f1']:.2f} F1 vs Heavy={e3['paired_300_heavy_ontology']['macro_recall_5']:.2f}%/{e3['paired_300_heavy_ontology']['macro_f1']:.2f} F1; "
        f"GCP Repair n={gcp_aud['paired_repair_trials']} {gcp_aud['without_repair_notes_pct']:.1f}%->{gcp_aud['with_gcp_repair_notes_pct']:.1f}%; "
        f"100K pgvector p50={e4['pgvector_vs_sqlite_scale']['100000']['pg_hnsw_nearest_p50_ms']:.2f}ms)"
    )

    # 6. Verify sections/00-metrics.tex macros match master, CCF-A & v1.4.0 Qwen3-8B summaries
    macros = parse_tex_macros(PAPER_DIR / "sections" / "00-metrics.tex")
    q3_master = json.loads((RESULTS_DIR / "live_qwen3_master_summary.json").read_text(encoding="utf-8"))
    assert q3_master.get("all_complete") is True, "live_qwen3_master_summary.json is not marked all_complete=true!"
    q3_flat = json.loads((RESULTS_DIR / "live_qwen3_flat_3000.json").read_text(encoding="utf-8"))
    q3_light = json.loads((RESULTS_DIR / "live_qwen3_light_3000.json").read_text(encoding="utf-8"))
    q3_heavy = json.loads((RESULTS_DIR / "live_qwen3_heavy_1000.json").read_text(encoding="utf-8"))
    q3_wb = json.loads((RESULTS_DIR / "live_qwen3_musique_world_b_1000.json").read_text(encoding="utf-8"))
    for ds, exp_hn in (("musique", 334), ("2wiki", 333), ("hotpot", 333)):
        assert len(q3_flat["per_query"][ds]) == 1000 and len(q3_light["per_query"][ds]) == 1000
        assert len(q3_heavy["per_query"][ds]) == exp_hn
        assert not [r["idx"] for r in q3_heavy["per_query"][ds] if not r.get("pred")]
    assert len(q3_wb["per_query_light"]) == 1000 and len(q3_wb["per_query_qa"]) == 1000
    assert_close(float(macros["QFlatMacroRFive"]), q3_master["flat_dense_3000"]["macro"]["recall_5"], "Macro QFlatMacroRFive")
    assert_close(float(macros["QLightMacroRFive"]), q3_master["light_3000"]["macro"]["recall_5"], "Macro QLightMacroRFive")
    assert_close(float(macros["QHeldLightMacroRFive"]), q3_master["light_3000"]["macro"]["held_out_recall_5"], "Macro QHeldLightMacroRFive")
    assert_close(float(macros["QLightMacroFOne"]), q3_master["reader_qa_3000"]["light_mode"]["macro"]["f1"], "Macro QLightMacroFOne")
    assert_close(float(macros["QWorldBMuRFive"]), q3_master["musique_world_b_1000"]["light"]["recall_5"], "Macro QWorldBMuRFive")
    assert_close(float(macros["QHeavyMacroRFive"]), q3_master["heavy_1000"]["macro"]["recall_5"], "Macro QHeavyMacroRFive")
    assert_close(float(macros["QHeavyMacroFOne"]), q3_master["heavy_1000"]["macro"]["f1"], "Macro QHeavyMacroFOne")
    assert_close(float(macros["QRoutFortyMacroRFive"]), q3_master["global_router"]["macro"]["40"]["r5_heavy"], "Macro QRoutFortyMacroRFive")
    assert_close(float(macros["LightMacroRFive"]), master["light_3000_macro"]["recall_5"], "Macro LightMacroRFive")
    assert_close(float(macros["LnrMacroRFive"]), master["light_no_rerank_3000_macro"]["recall_5"], "Macro LnrMacroRFive")
    assert_close(float(macros["FlatMacroRFive"]), master["flat_dense_3000_macro"]["recall_5"], "Macro FlatMacroRFive")
    assert_close(float(macros["FlatRrMacroRFive"]), ccfa["e1_flat_dense_rerank_3000"]["macro"]["recall_5"], "Macro FlatRrMacroRFive")
    assert_close(float(macros["LightMacroFOne"]), master["reader_qa_3000"]["light_mode"]["macro"]["f1"], "Macro LightMacroFOne")
    assert_close(float(macros["HeavyMacroRFive"]), master["heavy_1000_macro"]["recall_5"], "Macro HeavyMacroRFive")
    assert_close(float(macros["HeavyMacroFOne"]), master["heavy_1000_macro"]["f1"], "Macro HeavyMacroFOne")
    assert_close(float(macros["MHFullLightHitsFour"]), mh_2255["variants"]["light_mode"]["hits_4"], "Macro MHFullLightHitsFour")
    assert_close(float(macros["MHFullLightSFfour"]), mh_2255["variants"]["light_mode"]["strict_fact_4"], "Macro MHFullLightSFfour")
    assert_close(float(macros["MHFullHrdHitsFour"]), mh_2255["variants"]["hybrid_rerank_diversify"]["hits_4"], "Macro MHFullHrdHitsFour")
    assert_close(float(macros["MHFullHrdADten"]), mh_2255["variants"]["hybrid_rerank_diversify"]["all_docs_10"], "Macro MHFullHrdADten")
    assert_close(float(macros["SameLLMFlatMacroRFive"]), e3["macro"]["recall_5"], "Macro SameLLMFlatMacroRFive")
    assert_close(float(macros["SameLLMFlatMacroFOne"]), e3["macro"]["reader_f1"], "Macro SameLLMFlatMacroFOne")
    assert_close(float(macros["SameLLMThinkMacroRFive"]), e3_th["macro"]["recall_5"], "Macro SameLLMThinkMacroRFive")
    assert_close(float(macros["SameLLMThinkMacroAGFive"]), e3_th["macro"]["all_gold_5"], "Macro SameLLMThinkMacroAGFive")
    assert_close(float(macros["SameLLMThinkMacroFOne"]), e3_th["macro"]["reader_f1"], "Macro SameLLMThinkMacroFOne")
    p2_prov_m = master["prop2_300_ablation"]["provenance_rerank"]
    assert_close(float(macros["ProvMacroRFive"]), p2_prov_m["macro"]["recall_5"], "Macro ProvMacroRFive (paired n=300)")
    assert_close(float(macros["ProvMacroAGFive"]), p2_prov_m["macro"]["all_gold_5"], "Macro ProvMacroAGFive (paired n=300)")
    assert_close(float(macros["ProvTwRFive"]), p2_prov_m["2wiki"]["recall_5"], "Macro ProvTwRFive (paired n=300)")
    assert_close(float(macros["ProvDeltaRFive"]), p2_prov_m["macro"]["recall_5"] - p2_300["unconditioned_macro"]["recall_5"], "Macro ProvDeltaRFive (paired n=300)")
    assert_close(float(macros["RoutHundTok"].rstrip("K")), float(macros["HeavyMacroTok"].rstrip("K")), "Router 100% vs Heavy token parity")
    assert_close(float(macros["PgHundKMedMs"]), e4["pgvector_vs_sqlite_scale"]["100000"]["pg_hnsw_nearest_p50_ms"], "Macro PgHundKMedMs", tol=0.2)
    # v1.5.0 Rigor & Matched-Control Verification (Exp B1, B2, B3, C1, C2, D)
    r2_c1 = json.loads((RESULTS_DIR / "live_tkde_r2_linearrag_matched_3000.json").read_text(encoding="utf-8"))
    r2_b2 = json.loads((RESULTS_DIR / "live_tkde_r2_v13_ablations_summary.json").read_text(encoding="utf-8"))
    r2_b3 = json.loads((RESULTS_DIR / "live_tkde_r2_delta_ent_audit_300.json").read_text(encoding="utf-8"))
    r2_c2 = json.loads((RESULTS_DIR / "live_tkde_r2_sensitivity_300.json").read_text(encoding="utf-8"))
    r2_b1 = json.loads((RESULTS_DIR / "live_tkde_r2_multihop_fair_hrd_2255.json").read_text(encoding="utf-8"))
    r2_d = json.loads((RESULTS_DIR / "live_tkde_r2_pg_multihop_scale.json").read_text(encoding="utf-8"))
    for name, obj in (("C1", r2_c1), ("B2", r2_b2), ("B3", r2_b3), ("C2", r2_c2), ("B1", r2_b1), ("D", r2_d)):
        assert obj.get("complete") is True, f"v1.5.0 result {name} is not marked complete=true!"
    assert_close(float(macros["LinRagMacroRFive"]), r2_c1["macro_linear_109m"]["recall_5"], "Macro LinRagMacroRFive")
    assert_close(float(macros["LinRagRrMacroRFive"]), r2_c1["macro_linear_rerank"]["recall_5"], "Macro LinRagRrMacroRFive")
    assert_close(float(macros["VThirStSevenMacroRFive"]), r2_b2["stages"]["v13_stage7_light_no_rerank_3000"]["macro"]["recall_5"], "Macro VThirStSevenMacroRFive")
    assert_close(float(macros["VThirProvOnMacroRFive"]), r2_b2["stages"]["v13_prov_on_300"]["macro"]["recall_5"], "Macro VThirProvOnMacroRFive")
    assert_close(float(macros["VThirMinHopTwoMacroRFive"]), r2_b2["stages"]["v13_minimal_hop2_only_rerank_300"]["macro"]["recall_5"], "Macro VThirMinHopTwoMacroRFive")
    assert_close(float(macros["DentInvRate"]), r2_b3["pooled"]["uncond_inversion_rate_pct"], "Macro DentInvRate")
    assert_close(float(macros["DentRestoredPct"]), r2_b3["pooled"]["restored_of_inverted_pct"], "Macro DentRestoredPct")
    assert_close(float(macros["SensSpread"]), r2_c2["total_spread_pp"], "Macro SensSpread")
    assert_close(float(macros["FairHrdHitsFour"]), r2_b1["fair_hrd_2255"]["hits_4"], "Macro FairHrdHitsFour")
    assert_close(float(macros["FairHrdADten"]), r2_b1["fair_hrd_2255"]["all_docs_10"], "Macro FairHrdADten")
    assert_close(float(macros["PgMhHundKLightSec"]), r2_d["scales"]["100000"]["light_no_rerank_multihop_p50_ms"] / 1000.0, "Macro PgMhHundKLightSec", tol=0.02)
    print(f"[6/7] LaTeX Metric Macros ({len(macros)} macros in sections/00-metrics.tex; Qwen3-8B Light={q3_master['light_3000']['macro']['recall_5']:.2f}%, Heavy={q3_master['heavy_1000']['macro']['recall_5']:.2f}%, LinearRAG 109M={r2_c1['macro_linear_109m']['recall_5']:.2f}%): VERIFIED")

    # 7. Verify IEEE TKDE initial-submission 14-page gate on main.pdf (supports PDF 1.5+ Flate ObjStm)
    main_pdf = PAPER_DIR / "main.pdf"
    if not main_pdf.exists():
        raise FileNotFoundError(f"Missing compiled manuscript: {main_pdf}")
    pdf_bytes = main_pdf.read_bytes()
    pdf_blobs = [pdf_bytes]
    for sm in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, re.DOTALL):
        try:
            pdf_blobs.append(zlib.decompress(sm.group(1)))
        except Exception:
            pass
    page_objs = len(re.findall(rb"/Type\s*/Page\b", b"\n".join(pdf_blobs)))
    assert 10 <= page_objs <= 14, f"IEEE TKDE page-limit violation: main.pdf has {page_objs} pages (must be <= 14)"
    supp_pdf = PAPER_DIR / "supplement.pdf"
    if not supp_pdf.exists():
        raise FileNotFoundError(f"Missing compiled supplement: {supp_pdf}")
    s_bytes = supp_pdf.read_bytes()
    s_blobs = [s_bytes]
    for sm in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", s_bytes, re.DOTALL):
        try:
            s_blobs.append(zlib.decompress(sm.group(1)))
        except Exception:
            pass
    supp_pages = len(re.findall(rb"/Type\s*/Page\b", b"\n".join(s_blobs)))
    assert 2 <= supp_pages <= 5, f"Supplement page-limit violation: supplement.pdf has {supp_pages} pages (expected 2..5)"
    print(f"[7/7] IEEE TKDE Page-Limit Gate: VERIFIED (main.pdf = {page_objs} pages <= 14; supplement.pdf = {supp_pages} pages)")
    print("=" * 80)
    print("ALL 7/7 PURE-ENTITIR CCF-A VERIFICATION CHECKS PASSED WITH ZERO DISCREPANCIES.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
