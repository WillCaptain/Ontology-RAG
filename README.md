# Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed `VirtualSet` Traversal for Multi-Hop Reasoning

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24768577.svg)](https://doi.org/10.5281/zenodo.24768577)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF_(14p)-b31b1b.svg)](main.pdf)
[![Supplement PDF](https://img.shields.io/badge/Supplement-PDF_(2p)-0284c7.svg)](supplement.pdf)
[![Artifact Verified](https://img.shields.io/badge/Artifact-7%2F7_SHA--256_Verified-059669.svg)](artifact/MANIFEST.json)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Official code, 12-definition executable schema, zero-LLM world snapshots (`793,490` tuples), trajectory logs (`N = 5,255` Light Mode + `N = 1,300` Heavy Mode), and cryptographic verifier for **Ontology-RAG** (`2026-12-02.v11-ccfa`).

<p align="center">
  <img src="assets/pareto-frontier.svg" alt="Ontology-RAG Multi-Hop Recall@5 vs Offline Indexing Cost" width="100%"/>
</p>

<p align="center">
  <img src="assets/architecture-overview.svg" alt="Ontology-RAG Architecture Overview" width="100%"/>
</p>

---

## Why Ontology-RAG?

Multi-hop retrieval-augmented generation (RAG) confronts four coupled failure modes across existing systems:

1. **OpenIE Graph-RAG Indexing Tax**: Systems such as HippoRAG, HippoRAG 2, GraphRAG, and LightRAG invoke tens of thousands of offline LLM calls (`26M–52M` tokens per corpus) to extract entity-relation triples before a single query can be answered.
2. **Parent-Boosted Tree Monopolization (Proposition 1)**: Adding an ancestor document bonus $\alpha s_p$ to sibling chunks inside a $b$-chunk parent document causes top-$k$ sibling monopolization whenever $\alpha s_p > s_{(k)}^{-p} - s_{(k)}^{(p)}$, collapsing cross-document diversity (`AllDocs@10`: `24.75% -> 16.76% -> 13.84%` across all `2,255` MultiHop-RAG queries).
3. **Cross-Encoder Hidden-Bridge Inversion (Proposition 2)**: Standard query-passage cross-encoders demote second-hop target passages whose bridge entity $e^*$ is unstated in the surface query $q$. Lazy edge-sentence provenance conditioning inside `VirtualSet.rerank` restores bridge relevance (`+2.22 pp` paired Recall@5, $p = 0.0016$, and `+2.99 pp` across `N = 3,000` queries).
4. **Silent Dynamic Empty Projections in Agentic Graph Queries**: In untyped / dynamically evaluated query DSLs, hallucinated lambda projections (e.g., `chunks.fts(x -> x.text)(q)`) evaluate missing properties to empty strings and silently return `[]` (`60.44%` silent empties, `0.00%` Recall@5) or collapse into unfiltered 1-hop `chunks.take(10)` scans (`68.0%`). Pre-execution **Generic Constraints Projection (GCP)** self-type (`~this`) inference and zero-annotation lambda projection intercept `100%` of type errors in `< 10 ms` (`0` SQL queries), converging to **`99.5%` (`201/202`, $p < 0.0001$)** within $\le 5$ static rounds and recovering **`61.72%` cold-start Macro Recall@5** ($p < 0.0001$).

---

## Headline Empirical Results (`v11-ccfa`)

### 1. Wikipedia Multi-Hop Benchmark Trio (`MuSiQue`, `2WikiMultiHopQA`, `HotpotQA`)

Evaluated under the official `OSU-NLP-Group/HippoRAG` corpus and `get_gold_docs` protocol (`N = 3,000` Light Mode queries [`150` dev / `2,850` disjoint held-out test]; `N = 1,000` Heavy Mode queries):

| System / Pipeline | Index LLM Tokens | Query LLM Calls | MuSiQue R@5 | 2Wiki R@5 | HotpotQA R@5 | **3-Bench Macro R@5** | Controlled Reader QA (EM / F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LightRAG` (published) | ~52M | 1 | 41.5% | 71.9% | 86.3% | 66.6% | — |
| `Entitir Flat Dense` (`bge-base-en-v1.5`, 109M) | **0** | **0** | 51.48% | 72.12% | 83.35% | 68.98% | 42.10% / 53.72 |
| `Flat Dense + 568M Cross-Encoder Rerank` | **0** | **0** | 56.83% | 76.43% | 87.00% | 73.42% | — |
| `HippoRAG` (published) | ~26M | 0 | 53.2% | 89.0% | 82.2% | 74.8% | — |
| `HippoRAG 2` (published) | ~26M | 0 | 61.9% | 86.8% | 89.8% | 79.5% | — |
| **`Ontology-RAG Light Mode` (1 fixed `VirtualSet` expr.)** | **0** | **0** | **71.63%** | **93.62%** | **94.19%** | **86.48%** (`86.39%` held-out) | **54.74% / 67.70** (`+12.64 EM / +13.98 F1`) |
| `IRCoT + HippoRAG` (published) | ~26M | $\le 5$ | 64.9% | 94.9% | 97.9% | 85.9% | — |
| `Same-LLM Untruncated Hybrid + Rerank Agent` ($n=300$) | **0** | $\le 5$ | 75.50% | 87.33% | 94.17% | 85.67% | 64.67% / 73.28 |
| **`Ontology-RAG Confidence Router` ($\tau = 0.75$, 40% budget)** | **0** | **0.4x** | **88.97%** | **93.34%** | **95.07%** | **92.46%** | **59.40% / 71.75** |
| **`Ontology-RAG Heavy Mode` (Compiler-guided `VirtualSet`)** | **0** | $\le 5$ | **94.39%** | **93.90%** | **96.15%** | **94.81%** (`94.61%` paired) | **61.30% / 74.36** (`68.67% / 78.26` paired) |

### 2. Full `MultiHop-RAG` News Corpus (`N = 2,255` Answerable Queries)

| System / Pipeline | Index / Query LLM | `Hits@4` | Verbatim `StrictFact@4` | `AllDocs@10` | `MAP@10` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LlamaIndex Flat Vector` (published) | 0 / 0 | 56.00% | — | — | — |
| `Parent-Boosted Tree` ($\alpha = 0.35$, Prop. 1) | 0 / 0 | 56.36% | 55.92% | 13.84% | 0.2201 |
| `SAG2` (published) | 0 / 0 | 69.43% | — | — | — |
| **`Ontology-RAG Light Mode` (`N = 2,255`)** | **0 / 0** | **78.45%** | **78.23%** | **53.57%** | **0.4271** |
| **`Ontology-RAG Heavy + Dual RRF` ($n = 300$ stratified)** | **0 / $\le 5$** | **82.00%** | **82.00%** | **63.67%** | — |

### 3. Static GCP (`~this`) Compiler-in-the-Loop & `pgvector` Scale-Up

- **Pre-Execution Static Repair (`n = 202` natural error states)**: Receiver-typed `ExpressionDiagnosis` (`diagnostics` + receiver `members` + `can_chain`) converges to **`99.50%` (`201/202`, mean `1.59` rounds)** vs. `87.62%` under generic untyped errors ($p = 0.0001$).
- **Cold-Start Zero-Field/Edge Multi-Hop RAG Ablation (`n = 150`, `450` chains)**: Given only root collection names, $k=0$ dynamic execution (`60.44%` silent `[]`) and $\le 5$-round untyped repair (`68.0%` 1-hop retreat) both score `0.00%` Recall@5, whereas static GCP `ExpressionDiagnosis` recovers **`61.72%` Macro Recall@5** and **`32.00%` AllGold@5** ($p = 0.0001$).
- **`PostgreSQL 15 + pgvector` HNSW Scale-Up (`11.7K -> 100,000` chunks)**: `LazySetValue` SQL/HNSW pushdown sustains **`209.85 ms` `p50`** at `100,000` 768-d chunks (`39.0x` faster than uncached SQLite linear scan `8,179.59 ms` with exact `48.83%` R@5 parity).

---

## 30-Second Quickstart: Cryptographic & Metric Verification

Every table cell, p-value, Spine schema definition, world tuple count, and cross-reference in `main.pdf` and `supplement.pdf` is mechanically verified from raw JSON outputs with **zero external Python dependencies**:

```bash
git clone https://github.com/WillCaptain/Ontology-RAG.git
cd Ontology-RAG
python3 artifact/scripts/verify_paper_tables.py
```

Expected output:

```text
[1/7] Pure-Entitir Terminology, Cross-Refs, Script Parity & Spine Schema: VERIFIED
[2/7] SHA-256 Checksums: VERIFIED (61/61 files intact)
[3/7] Zero-LLM 4-Benchmark World Snapshots: VERIFIED (609/6660, 9838/11656, 6119/6119, 9811/9811)
[4/7] Raw Pure-Entitir Core Runs: VERIFIED (Light N=3,000 [86.48% R@5]; Heavy N=1,000 [94.81% R@5, 74.36 F1])
[5/7] CCF-A Upgrade Suite & Reader QA: VERIFIED (MH N=2,255 Light Hits@4=78.45%, SF@4=78.23%; ...)
[6/7] LaTeX Metric Macros (509 macros in sections/00-metrics.tex): VERIFIED
[7/7] IEEE TKDE Page-Limit Gate: VERIFIED (main.pdf = 14 pages <= 14; supplement.pdf = 2 pages)
ALL 7/7 PURE-ENTITIR CCF-A VERIFICATION CHECKS PASSED WITH ZERO DISCREPANCIES.
```

To regenerate all `509` LaTeX macros in `sections/00-metrics.tex` directly from `artifact/results/*.json`:

```bash
python3 artifact/scripts/render_metrics_tex.py
```

---

## Generic Light Mode `Outline` `VirtualSet` Expression (`Listing 1`)

One identical `Outline` `VirtualSet` expression executes unchanged across **MuSiQue**, **2WikiMultiHopQA**, **HotpotQA**, and **MultiHop-RAG** with zero query-time LLM calls:

```javascript
let v = chunks.nearest(c -> c.chunk_vector)(query);
let l = chunks.fts(c -> [c.section_path, c.content])(query);
let seed = chunks.take(0).blend(v)(0.65).blend(l)(0.35).take(20);
let s1 = seed.subject_mentions().filter(m -> m.salience < 1.9).subject()
             .filter(s -> s.mentions().count() <= 80);
let h2 = s1.mentions().filter(m -> m.salience >= 1.9).chunk()
           .nearest_residual(c -> c.chunk_vector)(query)(seed)(0.55)
           .fts_residual(c -> [c.section_path, c.content])(query)(seed)(0.30);
let pool = seed.blend(h2)(0.55).mmr(c -> c.chunk_vector)(0.70)(24);
pool.rerank(c -> [c.document().title, c.section_path, c.content])(query)(0.30)(1.00).take(10)
```

---

## Repository Structure

```text
Ontology-RAG/
├── main.pdf / main.tex                 # 14-page IEEE TKDE compsoc manuscript
├── supplement.pdf / supplement.tex     # 2-page Electronic Supplemental Material (Appendix A)
├── sections/                           # Modular LaTeX sections + 509 auto-generated macros (00-metrics.tex)
├── assets/                             # Vector SVG architecture & Pareto frontier figures
└── artifact/
    ├── MANIFEST.json                   # SHA-256 checksums for all 61 artifact files
    ├── schema/
    │   └── spine_v3_subject_definitions.json   # 12-definition zero-LLM Subject-Document Ontology
    ├── benchmarks/                     # Compressed corpora & query sets (MuSiQue, 2Wiki, HotpotQA, MultiHop-RAG)
    ├── worlds/                         # Compiled zero-LLM OntologyWorld snapshots (793,490 tuples)
    ├── results/                        # Complete Light, Heavy, Reader QA, GCP repair, & 100K pgvector JSON logs
    └── scripts/
        ├── verify_paper_tables.py      # 7-gate cryptographic & statistical table verifier
        ├── render_metrics_tex.py       # Macro generator from raw JSON results -> sections/00-metrics.tex
        ├── run_ccfa_upgrade_suite.py   # Live Xeon Entitir driver (RQ2 ladder, MultiHop-RAG, Same-LLM E3, pgvector)
        └── run_ccfa_micro_audits.py    # Live 5-round GCP ExpressionDiagnosis & 3-arm causal RAG ablation driver
```

---

## Archival Artifacts & Companion Papers

- **Zenodo Reproducibility Dataset (`v11-ccfa`)**: [`10.5281/zenodo.24768577`](https://doi.org/10.5281/zenodo.24768577) (Concept DOI: [`10.5281/zenodo.24768576`](https://doi.org/10.5281/zenodo.24768576))
- **Generic Constraints Projection (GCP) & Self-Type (`~this`) Theory**: [`arXiv:2607.19693`](https://doi.org/10.48550/arXiv.2607.19693)
- **`VirtualSet` Executable Ontology Algebra**: [`arXiv:2607.18821`](https://doi.org/10.48550/arXiv.2607.18821)

---

## Citation

```bibtex
@misc{zhang2026ontologyrag,
  author       = {Zhang, Qunhui},
  title        = {{Ontology-RAG}: Zero-{LLM}-Index Subject--Document Ontologies and Receiver-Typed {VirtualSet} Traversal for Multi-Hop Reasoning},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24768577},
  url          = {https://github.com/WillCaptain/Ontology-RAG}
}
```

## License

Released under the [Apache License 2.0](LICENSE).
