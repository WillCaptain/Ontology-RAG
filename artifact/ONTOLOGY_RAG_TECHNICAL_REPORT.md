# Ontology-RAG Reproducibility Artifact (`v1.5.0`)

Self-contained benchmark reproducibility archive accompanying *Ontology-RAG: Zero-LLM-Index Subject--Document Ontologies and Receiver-Typed `VirtualSet` Traversal for Multi-Hop Reasoning* ([`https://github.com/WillCaptain/Ontology-RAG`](https://github.com/WillCaptain/Ontology-RAG), arXiv `2612.05414`, Zenodo Concept DOI [`10.5281/zenodo.24768576`](https://doi.org/10.5281/zenodo.24768576)).

## Key Verified Results (`artifact/results/`)

- **Primary `Qwen/Qwen3-Embedding-8B` (1024d) + 568M Reranker (`live_qwen3_*.json`):** Light Mode **`87.98%`** Macro R@5 (`87.93%` held-out 2,850; `+13.89 pp` over Flat Dense, $p=0.0001$), **`69.45` F1 (`59.57%` EM)**; Heavy Mode **`94.98%`** R@5 / **`74.06` F1** (`1,000` Q); Auto Router (40%, $\tau=0.74$) **`92.54%`** R@5 / `71.88` F1; MuSiQue World A (0 LLM) vs. World B (10.3M LLM tokens): `71.55%` vs. `72.07%` R@5 ($p=0.2192$).
- **Matched-Backbone `LinearRAG` (`live_tkde_r2_linearrag_matched_3000.json`):** `109M` ($N=3,000$): `83.41%` vs. `67.59%` (`+15.82 pp`, $p=0.0001$, `10.7x` fewer index vectors); `109M+568M` ($n=300$ paired): `86.39%` vs. `75.94%` (`+10.44 pp`, $p=0.0001$; held-out $n=150$: `+7.33 pp`, $p=0.0004$).
- **`v1.3.0`-Aligned Ablations, Provenance Logits, Pruning & Sensitivity (`live_tkde_r2_v13_ablations_summary.json`, `live_tkde_r2_delta_ent_audit_300.json`, `live_tkde_r2_sensitivity_300.json`):** Stages 5--8 (`83.30% -> 83.46% -> 83.41% -> 87.32%`, `+3.91 pp`, $p=0.0001$); paired $\rho=0 \to 1$ ($n=300$): `81.33% -> 86.08%` (`+4.75 pp` R@5, `+9.67 pp` AG@5, $p=0.0001$); direct $\Delta_{\mathrm{ent}}$ logit audit (`235` pairs): `39.57%` inversion, `76.34%` restored (`+4.42` logit lift, $p=0.0001$); Minimal Hop-2 pruning retains `86.08%` ($p=0.9879$); $\pm 20\%$ held-out weight sweep stays within `0.86 pp` (`2.25 pp` total).
- **Matched MultiHop-RAG `HRD` (`live_tkde_r2_multihop_fair_hrd_2255.json`) & Live 100K PG Multi-Hop Scale (`live_tkde_r2_pg_multihop_scale.json`):** `N = 2,255` Fair `HRD` `81.46%` `Hits@4` / `69.98%` `AD@10` vs. Light `82.66%` `Hits@4` ($p=0.0842$) / `92.24%` `Hits@10` ($p=0.0001$) / `57.83%` `AD@10` ($p=0.0001$); PostgreSQL `HNSW` + `GIN` + 2--3-hop `Light w/o rerank` scales `3.16 s -> 3.58 s -> 4.93 s` (`1.56x` across `11.7K -> 100K` chunks / `2.76M` tuples).

## Zero-Dependency Reproduction & Verification (`< 10s`)

```bash
./reproduce.sh
```
