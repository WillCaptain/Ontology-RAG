# Ontology-RAG Pure-Entitir Reproducibility Artifact (`v1.0.0`)

Self-contained benchmark reproducibility archive accompanying *Ontology-RAG: Zero-LLM-Index Subject--Document Ontologies and Receiver-Typed `VirtualSet` Traversal for Multi-Hop Reasoning* ([`https://github.com/WillCaptain/Ontology-RAG`](https://github.com/WillCaptain/Ontology-RAG), Zenodo DOI [`10.5281/zenodo.24768577`](https://doi.org/10.5281/zenodo.24768577)).

## Key Pure-Entitir Results (`artifact/results/`)

- `live_pure_light_3000.json` — `3,000`-query Wikipedia Light Mode (**`86.48%` Macro R@5**; **`86.39%`** on the disjoint `2,850` held-out test split).
- `live_ccfa_e2_multihop_2255.json` & `live_ccfa_e2_multihop_heavy_300.json` — MultiHop-RAG evaluation across all `N = 2,255` answerable queries including Light Mode (**`78.45%` `Hits@4`**, **`78.23%` `StrictFact@4`**) + `n = 300` Heavy + Dual-RRF (**`77.33%` `Hits@4`**) + Proposition 1 `Parent-Boosted Tree` validation.
- `live_ccfa_upgrade_master.json` & `live_ccfa_gcp_rag_accuracy_ablation.json` — Consolidated 8-stage `VirtualSet` ablations (`N = 3,000`), `Flat Dense + Rerank` (`73.42%` R@5), paired `n = 300` Proposition 2 (`85.75% -> 87.97%` R@5, $p = 0.0016$), untruncated Same-LLM `Iterative Hybrid + Rerank` agent (`85.67%` R@5 / `73.28` F1 vs. `94.61%` R@5 / `78.26` F1 paired Heavy), GCP `ExpressionDiagnosis` compile-and-RAG-accuracy audits (`202` natural error states: `87.6% -> 99.5%`, $p = 0.0001`; 3-arm paired zero-schema RAG R@5: `0.0%` [$k=0$] / `0.0%` [untyped loop] -> **`61.7%`** [`+61.7 pp`, $p = 0.0001$]), and `100K`-chunk `PostgreSQL + pgvector` HNSW scale benchmark (`209.8 ms` vs. `8179.6 ms`).

## Zero-Dependency Reproduction & Verification (`< 10s`)

```bash
python3 artifact/scripts/verify_paper_tables.py
python3 artifact/scripts/reproduce_zero_llm_graphs.py
python3 artifact/scripts/reproduce_from_raw_trajectories.py
```
