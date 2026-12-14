# Ontology-RAG Pure-Entitir Reproducibility Artifact (`v1.3.0`)

Self-contained benchmark reproducibility archive accompanying *Ontology-RAG: Zero-LLM-Index Subject--Document Ontologies and Receiver-Typed `VirtualSet` Traversal for Multi-Hop Reasoning* ([`https://github.com/WillCaptain/Ontology-RAG`](https://github.com/WillCaptain/Ontology-RAG), Zenodo DOI [`10.5281/zenodo.24768576`](https://doi.org/10.5281/zenodo.24768576)).

## Key Pure-Entitir Results (`artifact/results/`)

- `live_pure_light_3000.json` — `3,000`-query Wikipedia Light Mode (**`87.32%` Macro R@5**; **`87.32%`** on the disjoint `2,850` held-out test split).
- `live_ccfa_e2_multihop_2255.json` & `live_ccfa_e2_multihop_heavy_300.json` — MultiHop-RAG evaluation across all `N = 2,255` answerable queries including production Light Mode (**`82.66%` `Hits@4`**, **`92.24%` `Hits@10`**, **`82.66%` `StrictFact@4`**, **`57.83%` `AllDocs@10`**), ontology-free `Hybrid + Rerank + Diversify` (`80.71%` `Hits@4`, `80.58%` `StrictFact@4`, `66.34%` `AllDocs@10`), `n = 300` Heavy Mode (**`93.00%` `Hits@4`**, **`100.00%` `DocHits@10`**), and Proposition 1 `Parent-Boosted Tree` validation.
- `live_ccfa_upgrade_master.json`, `live_ccfa_e3_same_llm_flat_agent_thinking_300.json` & `live_ccfa_gcp_rag_accuracy_ablation.json` — Consolidated 8-stage `VirtualSet` ablations (`N = 3,000`), `Flat Dense + Rerank` (`73.42%` R@5), paired `n = 300` Lemma 1 (`85.75% -> 87.97%` R@5, $p = 0.0016$; held-out `idx 50..99`: `+3.06 pp` R@5), untruncated Same-LLM `Iterative Hybrid + Rerank` agents in **both** non-thinking (`85.67%` R@5 / `73.28` Reader F1) and **thinking-enabled** (`91.94%` R@5 / `82.33%` `AllGold@5` / `67.16` raw / `74.93` Reader F1 at `8.4K` tok/q vs. `94.42%` R@5 / `86.33%` `AllGold@5` / `75.51` planner F1 at `28.2K` tok/q paired Heavy, R@5 $p = 0.0032$, raw F1 $p = 0.0003$, Reader F1 $p = 0.7664$), schema-blind cold-start GCP `ExpressionDiagnosis` stress audits (`202` natural error states: `87.6% -> 99.5%`, $p = 0.0001$; 3-arm paired cold-start RAG R@5: `0.0%` [$k=0$] / `0.0%` [opaque error] -> **`61.7%`** [`+61.7 pp`, $p = 0.0001$]), and `100K`-chunk `PostgreSQL + pgvector` HNSW scale benchmark (`209.8 ms` vs. `8179.6 ms`).

## Zero-Dependency Reproduction & Verification (`< 10s`)

```bash
./reproduce.sh
```
