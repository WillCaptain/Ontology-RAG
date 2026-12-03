# Subject Heavy design (2026-11-27)

Adopt `v4_clean_final`. Heavy shows the published Entity-Ontology Light Top-5 as its seed, then runs the 4-round Subject agent. Do not switch to the deferred-Light rule.

On the stratified 200, that run is exact match 67.0 / 77.0 / 74.5 and Recall@5 87.71 / 99.75 / 98.75 on MuSiQue, 2WikiMultiHopQA, and HotpotQA. November 25 on the same questions is 63.5 / 78.5 / 74.0 and 84.46 / 99.50 / 98.75. The gain is on MuSiQue. 2Wiki is 1.5 exact-match points lower, and HotpotQA is tied. The 50-question deferred-Light smoke, which hides Light and opens one extra round only on a disagreement, scored MuSiQue exact match 60.0 against 62.0 for this mode on the same 50. It is rejected.

This is the protocol for the run tagged `v4_clean_final`. It replaces the old paired Flat-versus-Subject Heavy comparison for any new measurement.

## What each mode is for

1. Light is the SOTA system. Entity-Ontology Light (LODO, 109M bi-encoder, 0 query LLM) is the ranking we put against other retrievers. The published Light numbers stay the paper table: macro Recall@5 82.72 on MuSiQue + 2WikiMultiHopQA + HotpotQA, and MuSiQue Recall@5 63.01 / exact match 47.0 on all 1,000 questions. Do not re-measure Light to make a new SOTA claim.

2. Heavy is not a SOTA entry. There is no Heavy-mode competitor to beat. The adopted Heavy starts from the published Light Top-5 and spends up to 4 Subject-agent rounds on top of that seed. The number is how far this architecture reaches from Light, not a leaderboard row.

3. The architecture is Subject. Flat is the previous solution and is expired for this test. Do not launch a `flat` or `graph` arm. Do not describe a new Heavy result as a Flat-versus-Subject comparison.

## Loop (`v4_clean_final`)

1. Take the question.
2. Load the published Entity-Ontology Light LODO Top-5 (0 LLM calls).
3. Run the fixed Subject seed (`live_round0_rrf_seed`: Hop-1 hybrid RRF + 2-hop `Subject -> PRIMARY` bridges, 0 LLM calls), enrich all Light Top-5 passages with inline `bridges=[subj_key(Name)]` and full `1,600`-char text (avoiding the earlier `420`-char truncation), and **deduplicate by `chunk_key`** so no passage appears twice.
4. Hand the question and the deduplicated Light + Subject seeds directly to the 4-round tool-calling agent (`outline_eval`, at most 4 rounds of 3 calls, with conversation kept between rounds — **no noisy pre-judge call** and no unconditional `"did not cover every hop"` steering).
5. Newly discovered passages from the agent's `outline_eval` calls take priority ahead of unused Round-0 tail seeds in fallback key padding.
6. A failed expression returns its GCP diagnostic and legal members to the agent. Only successful results are evidence.
7. If the agent returns no answer, synthesis answers from the full deduplicated seeds and gathered evidence (`SYNTH_ATTEMPTS = 3`).

A missing Light Top-5 file, or a wiki dataset with no Light rows, aborts the run. Do not fall back to `build_pure_vs_light_expr` for MuSiQue, 2WikiMultiHopQA, or HotpotQA. That function is a different retriever.

Earlier loops on this date:
- `v4_lodo_heavy` / `v4_verified_heavy` / `v4_light_agent`: rejected (early judge stops or stateless JSON).
- `v4_agent_final` (preserved in `artifact/results/matched_v4_agent_final_*`): MuSiQue EM `67.0` / F1 `75.13` / R@5 `86.04`, 2Wiki EM `80.0` / F1 `86.14` / R@5 `99.75`, HotpotQA EM `73.5` / F1 `84.42` / R@5 `99.0` — still had `420`-char seed truncation, unmerged duplicate seeds, and the extra `judge(1)` call.

## This run

- Runner: `artifact/scripts/run_pure_virtualset_v4.py`, SHA-256 `4f01604d6fa661576be409b5e81878bb0ca16bbe744b577a26cd512191bf7b05`. The remote copy must match before any arm starts.
- Light cache: `artifact/.cache/tkde_all_top5_for_qa_3000.json.gz`, tier `base`, method `Entity_Ontology_Light_LODO`. Passage ids in the cache are integers; the runner maps them to `p:NNNNN`.
- Arm: `subject_graph` only.
- Datasets: MuSiQue, 2WikiMultiHopQA, HotpotQA. MultiHop-RAG stays out until a published Light Top-5 exists for it.
- Sample: stratified 200, seed 42, then sorted by query index. Same sample as the November 25 Heavy summaries.
- Reader: `deepseek-v4.1-flash-1017`, temperature 0. 8 workers.
- Tag: `v4_clean_final`. Files are `artifact/results/matched_v4_clean_final_<dataset>_s200_subject_graph_{ckpt.jsonl,summary.json}`.
- Leave `matched_v4_ccfa_*` untouched. Those November 25 rows are the old engine at budgets 0, 1, and 4. Do not put `v4_agent_final` numbers into the paper until a summary file exists for each dataset.
- Order: MuSiQue subject, then 2WikiMultiHopQA subject, then HotpotQA subject.

Round 1 matches the published Light cache on every query checked so far (10-query smoke and 40-query pilot).

## Ablation: Heavy without the Light peek

The tuned Heavy run stays `v4_clean_final`. A 50-question MuSiQue smoke, tag `v4_defer_smoke`, runs Heavy without showing Light, reads Light separately, and opens one resolve round only when the two answers differ. That smoke decides whether this rule replaces `v4_clean_final`. The full `v4_no_light_peek` suite was stopped for this smoke.
