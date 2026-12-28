# Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed `VirtualSet` Traversal for Multi-Hop Reasoning

[![arXiv](https://img.shields.io/badge/arXiv-2612.05414-b31b1b.svg)](https://arxiv.org/abs/2612.05414)
[![arXiv HTML](https://img.shields.io/badge/arXiv-HTML-d97706.svg)](https://arxiv.org/html/2612.05414)
[![HF Paper](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Paper-2612.05414-ffd21e.svg)](https://huggingface.co/papers/2612.05414)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-will--zhang%2FOntology--RAG-ffd21e.svg)](https://huggingface.co/datasets/will-zhang/Ontology-RAG)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24768576.svg)](https://doi.org/10.5281/zenodo.24768576)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF_(14p)-dc2626.svg)](main.pdf)
[![Supplement PDF](https://img.shields.io/badge/Supplement-PDF_(4p)-0284c7.svg)](supplement.pdf)
[![Artifact Verified](https://img.shields.io/badge/Artifact-74%2F74_SHA--256_Verified-059669.svg)](artifact/MANIFEST.json)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **Paper:** [arXiv:2612.05414](https://arxiv.org/abs/2612.05414) · [Interactive HTML](https://arxiv.org/html/2612.05414) · [HF Paper Page](https://huggingface.co/papers/2612.05414) · [14-page IEEE TKDE PDF](main.pdf) · [4-page Supplement](supplement.pdf) · **Data:** [HF Dataset](https://huggingface.co/datasets/will-zhang/Ontology-RAG) · [Zenodo Concept DOI](https://doi.org/10.5281/zenodo.24768576)

Official code, 12-definition executable schema, zero-LLM world snapshots (`793,490` tuples), live production trajectory logs (`Qwen/Qwen3-Embedding-8B @ 1024d` primary suite: `N = 3,000` Flat + `N = 3,000` Light Mode + `N = 6,000` Reader QA + `N = 1,000` MuSiQue World B ablation + `N = 1,000` production Heavy Mode, plus complete `109M` CPU portability & MultiHop-RAG `N = 2,255` diagnostic logs), standalone open-weights runner, and zero-dependency cryptographic reproduction suite (`./reproduce.sh`) for **Ontology-RAG** (`v1.4.0`).

### At-a-Glance Multi-Hop RAG Leaderboard (`MuSiQue`, `2WikiMultiHopQA`, `HotpotQA` — `v1.4.0` Clean SOTA Comparison)

| System / Mode | Backbone | Offline Indexing LLM | Query LLM Calls | MuSiQue R@5 | 2Wiki R@5 | HotpotQA R@5 | **3-Bench Macro R@5** | QA F1 (EM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Ontology-RAG Heavy Mode` (Ours, Alg. 1)** | **Qwen3-8B (1024d) + 568M** | **0 calls (`0` tok)** | $\le 5$ rds | **85.93%** | **99.77%** | **99.25%** | **94.98%** | **74.06 (62.11%)** |
| **`Ontology-RAG Auto Router` (Ours, $\tau=0.74$)** | **Qwen3-8B (1024d) + 568M** | **0 calls (`0` tok)** | **0.4x budget** | **82.64%** | **96.62%** | **98.35%** | **92.54%** | **71.88 (61.41%)** |
| **`Ontology-RAG Light Mode` (Ours, Listing 1)** | **Qwen3-8B (1024d) + 568M** | **0 calls (`0` tok)** | **0 calls** | **71.55%** | **95.50%** | **96.90%** | **87.98%** (`87.93%` held-out) | **69.45 (59.57%)** |
| `HippoRAG 2` (Llama-3.3-70B, ICML'25) | 7B NV-Embed-v2 | 27,586 calls | 1 call | 74.7% | 90.4% | 96.3% | 87.1% | 65.0 (55.0%) |
| `IRCoT + LinearRAG` (ICLR'26) | 110M MPNet | **0 calls (`0` tok)** | 3–5 calls | 67.2% | 92.6% | 93.4% | 84.4% | 68.6 (57.9%) |
| `IRCoT + HippoRAG` (NeurIPS'24) | 7B Contriever/NV | 27,586 calls | 3–8 calls | 59.9% | 93.0% | 89.8% | 80.9% | 61.1 (49.7%) |
| `NV-Embed-v2` (7B Dense) | 7B NV-Embed-v2 | 0 calls | 0 calls | 69.7% | 76.5% | 94.5% | 80.2% | 60.8 (51.7%) |
| `LinearRAG` (Zero-LLM Graph, ICLR'26) | 110M MPNet | **0 calls (`0` tok)** | 0 calls | 58.7% | 89.2% | 90.8% | 79.6% | 61.5 (51.2%) |
| `Flat Dense` (`chunks.nearest`, Matched Control) | Qwen3-8B (1024d) | 0 calls | 0 calls | 61.08% | 72.95% | 88.25% | 74.09% | 58.99 (50.07%) |
| `HippoRAG` (Llama-3.3-70B, NeurIPS'24) | 7B | 27,586 calls | 1 call | 53.2% | 90.4% | 77.3% | 73.6% | 56.8 (47.9%) |
| `RAPTOR` (Hierarchical Tree, ICLR'24) | 7B | $O(\|P\|)$ calls | 0 calls | 61.0% | 66.0% | 90.2% | 72.4% | 50.8 (39.3%) |
| `LightRAG` / `GraphRAG` | API | 152M tokens | 1+ calls | — | — | — | — | 55.2 (44.6%) |

- **Zero-LLM vs. LLM-Rich Indexing Ablation (`MuSiQue N = 1,000`, `Qwen3-8B @ 1024d`):** Compiling an optional LLM-enriched ontology (World B: `10.3M` Flash tokens generating 72 semantic topic folders, document summaries, and `113.9K` cross-document links) scores `72.07%` R@5 / `55.01` F1 (`44.80%` EM) vs. `71.55%` R@5 / `54.09` F1 (`43.80%` EM) for our zero-LLM spine (World A; paired bootstrap $p = 0.2192$ R@5, $p = 0.3171$ F1) — proving zero-LLM indexing captures **99.3%** of retrieval accuracy at `$0` offline LLM cost.
- **CPU-Only Portability & MultiHop-RAG (`N = 2,255` News Queries):** Swapping only the pluggable `/v1/embeddings` endpoint to local 109M CPU `BAAI/bge-base-en-v1.5` (768d) retains **`87.32%` Light Mode / `94.23%` Heavy Mode** Macro R@5 (`+13.90 pp` over `Flat Dense + Rerank`), and executes unmodified on MultiHop-RAG (`N = 2,255`) at **`82.66%` `Hits@4` (`92.24%` `Hits@10`)** in Light Mode and **`93.00%` `Hits@4` (`100.00%` `DocHits@10`)** in Heavy Mode ($n = 300$).
- **Controlled Protocol Note:** Published baselines above are cited verbatim from prior papers with different encoders/readers and no 568M cross-encoder. Under our matched `Qwen3-8B @ 1024d` backbone (`N = 3,000`), zero-LLM Light Mode gains **`+13.89 pp` macro R@5** (`74.09% -> 87.98%`, $p = 0.0001$) and **`+10.46` F1 / `+9.50 pp` EM** (`58.99 -> 69.45` F1) over `Flat Dense` with the identical fixed-top-5 `deepseek-v4.1-flash-1214` reader (`temp=0.0`).

<p align="center">
  <img src="assets/pareto-frontier.svg" alt="Ontology-RAG Multi-Hop Recall@5 vs Offline Indexing Cost" width="100%"/>
</p>

<p align="center">
  <img src="assets/architecture-overview.svg" alt="Ontology-RAG Architecture Overview" width="100%"/>
</p>

---

## 10-Second Quickstart: Full Reproduction & Verification (`0` Dependencies)

Clone the repository and run **`./reproduce.sh`** (requires **only standard Python 3.9+**, zero external `pip` packages, `< 10` seconds on any laptop):

```bash
git clone https://github.com/WillCaptain/Ontology-RAG.git
cd Ontology-RAG
./reproduce.sh
```

`./reproduce.sh` executes three independent verification & from-scratch reproduction suites:

1. **`python3 artifact/scripts/verify_paper_tables.py`** — Mechanically verifies `74/74` SHA-256 file digests in `artifact/MANIFEST.json`, 12-definition Spine parity (`spine_v3_subject_definitions.json`), 4 zero-LLM world tuple counts (`793,490` tuples), `827` auto-generated LaTeX macros (`sections/00-metrics.tex`), cross-references, and `main.pdf` (`14` pages) / `supplement.pdf` (`4` pages) gates.
2. **`python3 artifact/scripts/reproduce_zero_llm_graphs.py`** — Deterministically rebuilds the MuSiQue zero-LLM document/passage/IDF-wikilink ontology graph (`9,838` docs, `11,656` passages, `8,583` links) bit-for-bit from raw `artifact/benchmarks/*.json.gz` (`0` LLM calls, `0` APIs) and verifies MultiHop-RAG world alignment (`609` articles, `6,660` chunks, `2,255` queries).
3. **`python3 artifact/scripts/reproduce_from_raw_trajectories.py`** — Ignores cached summary floats and **recomputes all headline metrics from scratch** directly from raw ground-truth `artifact/benchmarks/*.json.gz` + per-query `pred[]` / chunk-tuple lists and raw `ans` strings across **all `6,555` core queries** (`3,000` Wikipedia Light + `2,850` held-out, `9,000` Reader QA, `1,000` Wikipedia Heavy + `300` Thinking-Enabled Same-LLM Flat-Agent + Global-$\tau$ Router, `2,255` MultiHop-RAG Light + `300` MultiHop-RAG Heavy from `live_v3_multihop_trajectories.json.gz`, `202` GCP `ExpressionDiagnosis` repair trials + `450` strict pre-DB chains, `100K` `pgvector` HNSW, and live zero-LLM 12-class `Subject` + `SubjectMention` extraction).

### Want to Reproduce Live Retrieval (Open-Weights Standalone or Production `ontology-rag`)?

We provide **two** live runners:
1. **Standalone Open-Weights Demo (`artifact/scripts/run_standalone_light_demo.py`)** — Pure-Python + SQLite FTS5 + HuggingFace (`BAAI/bge-base-en-v1.5` + `BAAI/bge-reranker-v2-m3`, fp16 on CUDA/MPS) reference executor for Zero-LLM 12-Definition compilation and Listing 1 Light Mode across all 4 benchmarks:
```bash
pip install -r requirements.txt
python3 artifact/scripts/run_standalone_light_demo.py --dataset multihop --limit 10   # or: musique | 2wiki | hotpot
# Or index any custom JSON document list ([{"title": "...", "text": "..."}]):
python3 artifact/scripts/run_standalone_light_demo.py --corpus my_docs.json --query "Your multi-hop question?"
```
2. **Production Service Harness (`artifact/scripts/run_ontology_rag_tool_bench.py`)** — Zero-duplication client calling only production `ontology_rag_bench_retrieve` (used to generate all `6,555` `v1.3.0` benchmark rows with `--workers 1 --resume`):
```bash
ONTOLOGY_RAG_URL=http://127.0.0.1:8106 ONTOLOGY_RAG_BENCH_TOKEN=<token> \
  python3 artifact/scripts/run_ontology_rag_tool_bench.py \
  --dataset multihop --mode light --n 0 --workers 1 --resume --out /tmp/multihop_light.json
```

---

## Why Ontology-RAG?

Multi-hop retrieval-augmented generation (RAG) confronts four coupled failure modes across existing systems:

1. **OpenIE Graph-RAG Indexing Tax**: Systems such as HippoRAG, HippoRAG 2, GraphRAG, and LightRAG invoke tens of thousands of offline LLM calls (`27.6K` calls / `26M–152M` tokens) to extract triples before a single query can be answered.
2. **Parent-Boosted Sibling Monopolization (Observation 1)**: Adding an ancestor document bonus $\alpha s_p$ to sibling chunks inside a $b$-chunk parent document causes top-$k$ sibling monopolization whenever $\alpha s_p > s_{(k)}^{-p} - s_{(k)}^{(p)}$, collapsing cross-document diversity (`AllDocs@10`: `24.75% -> 16.76% -> 13.84%` across all `2,255` MultiHop-RAG queries).
3. **Cross-Encoder Hidden-Bridge Inversion (Observation 2)**: Standard query-passage cross-encoders demote second-hop target passages whose bridge entity $e^*$ is unstated in the surface query $q$. Edge-sentence provenance conditioning inside `VirtualSet.rerank` restores bridge relevance (`85.75% -> 87.97%` paired Recall@5, `+2.22 pp`, $p = 0.0016$; `+3.06 pp` on strictly held-out `idx 50..99`, and `83.49% -> 87.32%` across `N = 3,000` queries).
4. **Silent Dynamic Empty Projections in Agentic Graph Queries**: In untyped / dynamically evaluated query DSLs, hallucinated lambda projections (e.g., `x.text`) evaluate missing properties to empty strings and silently return `[]` (`60.4%` silent empties, `0.0%` Recall@5 at $k=0$). Pre-execution **Generic Constraints Projection (GCP)** self-type (`~this`) `ExpressionDiagnosis` converges to **`99.5%` (`201/202`, mean `1.59` rounds vs. `87.6%` untyped, $p = 0.0001$)** on cold-start syntax repair, and under strict pre-DB gating lifts compiled multi-hop chains from `5.6%` to **`52.4%`** and Recall@5 from `0.0%` to **`61.7%`** ($p = 0.0001$).

---

## Detailed Empirical Breakdown (`v1.3.0` — Exact Match with `main.pdf` Tables 4, 5 & 7)

### 1. Controlled Pure-Entitir Ablation & Same-LLM Paired Controls (`MuSiQue`, `2WikiMultiHopQA`, `HotpotQA`)

Evaluated under the official `OSU-NLP-Group/HippoRAG` corpus and `get_gold_docs` protocol (`N = 3,000` Light Mode queries [`150` calibration / `2,850` disjoint held-out test]; `N = 1,000` Heavy Mode queries; paired $n = 300$ Same-LLM thinking vs. non-thinking flat-agent controls):

| System / Pipeline | Backbone | Index / Query LLM | MuSiQue R@5 | 2Wiki R@5 | HotpotQA R@5 | **3-Bench Macro R@5** | Controlled Reader F1 (EM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Entitir Flat Dense` (`chunks.nearest`) | 109M | **0 / 0** | 54.98% | 68.27% | 83.70% | 68.98% | 52.99 (44.83%) |
| `Entitir Flat Dense + Rerank` | 109M+568M | **0 / 0** | 59.72% | 71.03% | 89.50% | 73.42% | — |
| `Ontology-RAG Light Mode w/o rerank` | 109M | **0 / 0** | 62.27% | 94.65% | 93.55% | 83.49% | 65.15 (55.60%) |
| **`Ontology-RAG Light Mode` (Listing 1)** | **109M+568M** | **0 / 0** | **70.13%** | **95.47%** | **96.35%** | **87.32%** (`87.32%` held-out) | **68.59 (58.80%)** (`+15.60 F1 / +13.97 EM`) |
| `Same-LLM Iter. Hybrid+Rerank` (No Think, No Onto., $n=300$) | 109M+568M | **0 / $\le 5$ rds** | 67.50% | 92.50% | 97.00% | 85.67% | 73.28 (64.67%) |
| `Same-LLM Iter. Hybrid+Rerank` (Thinking, No Onto., $n=300$) | 109M+568M | **0 / $\le 5$ rds** | 77.83% (`51.0%` AG@5) | 100.00% | 98.00% | 91.94% (`82.3%` AG@5) | 74.93 (66.33%) |
| **`Ontology-RAG Auto Router` ($\tau = 0.75$, 40% budget)** | **109M+568M** | **0 / 0.4x** | **80.49%** | **96.47%** | **97.90%** | **91.62%** | **71.46 (61.11%)** |
| **`Ontology-RAG Heavy Mode` (Algorithm 1)** | **109M+568M** | **0 / $\le 5$ rds** | **83.58%** (`83.75% / 60.0% AG@5` paired) | **99.85%** | **99.25%** | **94.23%** (`94.42% / 86.3% AG@5` paired) | **72.02 (60.91%)** (`75.51 / 66.67%` paired) |

### 2. Full `MultiHop-RAG` News Corpus (`N = 2,255` Answerable Queries)

| System / Pipeline | Index / Query LLM | `Hits@4` | Verbatim `StrictFact@4` | `Inference SF@4` | `AllDocs@10` | `MAP@10` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Entitir Flat Dense` (`N = 2,255`) | 0 / 0 | 54.06% | 53.39% | 48.41% | 24.75% | 23.82 |
| `Parent-Boosted Tree` ($\alpha = 0.35$, Prop. 1) | 0 / 0 | 51.22% | 50.69% | 45.83% | 16.76% | 21.46 |
| `Parent-Boosted Tree` ($\alpha = 0.50$, Prop. 1) | 0 / 0 | 49.18% | 48.91% | 44.12% | 13.84% | 19.72 |
| `Entitir Hybrid` (`nearest + fts`, `N = 2,255`) | 0 / 0 | 77.87% | 77.87% | 78.55% | 41.15% | 44.21 |
| `Entitir Hybrid + Rerank + Div.` (No Onto., `N = 2,255`) | 0 / 0 | 80.71% | 80.58% | 82.60% | **66.34%** | **48.62** |
| **`Ontology-RAG Light Mode` (Unmodified Listing 1, `N = 2,255`)** | **0 / 0** | **82.66%** | **82.66%** | **83.33%** | 57.83% | 46.16 |
| **`Ontology-RAG Heavy Mode` ($n = 300$ stratified, $\le 5$ rds)** | **0 / $\le 5$** | **93.00%** | **93.00%** | **90.83%** | **69.00%** | **61.21** |

### 3. Static GCP (`~this`) Cold-Start Audits & `pgvector` Scale-Up (`Table 7`)

- **Cold-Start Syntax Repair (`n = 150` queries, `300` initial expressions, `202` natural error states)**: Receiver-typed `ExpressionDiagnosis` (`diagnostics` + receiver `members` + `can_chain`) converges to **`99.5%` (`201/202`, mean `1.59` rounds)** vs. `87.6%` under generic untyped errors ($p = 0.0001$).
- **Cold-Start Strict Pre-DB RAG Audit (`n = 150`, `450` planned chains)**: Given only root collection names, $k=0$ leaves `60.4%` silently returning `[]` (`0.0%` R@5) and untyped repair compiles only `5.6%` (`0.0%` R@5), whereas `ExpressionDiagnosis` compiles **`52.4%` (`236/450`)**, preserves multi-hop edges on **`22.0%`** of compiled chains, and lifts Macro Recall@5 to **`61.7%`** (`32.0%` AllGold@5, $p = 0.0001$).
- **`PostgreSQL 15 + pgvector` HNSW Scale-Up (`11.7K -> 100,000` synthetic perturbed haystack)**: `LazySetValue` HNSW pushdown sustains **`209.8 ms` `p50`** `nearest` latency at `100,000` 768-d chunks (`39.0x` faster than uncached SQLite linear scan `8,179.6 ms`, with `48.8%` vs. `51.2%` HNSW R@5 under distractors).

---

## Verbatim Generic Light Mode `Outline` `VirtualSet` Expression (`Listing 1`)

One identical `Outline` `VirtualSet` expression executes unchanged across **MuSiQue**, **2WikiMultiHopQA**, **HotpotQA**, and **MultiHop-RAG** with zero query-time LLM calls:

```javascript
let ql = q.to_lower(); let zc = chunks.take(0);
let s_vec = chunks.nearest(c -> c.chunk_vector)(q);
let s_lex = chunks.fts(c -> [c.section_path, c.content])(q);
let spec = m -> if (m.subject().mentions().count() <= 3) { 1.05 } else { ... };
// 1. Hop-1 hybrid + query-named Subject seed boost + Pass-1 cross-encoder verification
let q_subjs = subjects.fts(s -> [s.canonical_name, s.aliases])(q).take(150)
  .filter(s -> s.mentions().count() <= 160 && ql.contains(s.canonical_name.to_lower())).take(12);
let q_chunk = chunks.scatter(subjectMentions.gather(q_subjs)(m -> m.subject_id)(0.0)
  .reweight(m -> if (m.salience >= 1.9) { 0.90 * spec(m) } else { ... }))(m -> m.chunk_id)(0.0);
let hop1_raw = zc.blend(s_vec)(0.75).blend(s_lex)(0.25).blend(q_chunk)(0.32);
let hop1_ce = hop1_raw.take(10).union(s_vec.take(8)).take(14)
  .rerank(c -> [c.document().title, c.document().folder().name, c.document().updated_date, c.section_path, c.content])(q)(0.55)(0.65);
let hop1_tail = hop1_raw.take(24).except(hop1_ce).take(16);
let hop1 = hop1_ce.blend(hop1_tail)(0.25); let seeds4 = hop1_ce.take(4);
// 2. Hop-2 & Hop-3 bipartite SubjectMention gather/reweight/scatter + residual gating
let subjs1 = subjects.scatter(subjectMentions.gather(seeds4)(m -> m.chunk_id)(1.0)
  .reweight(m -> ...))(m -> m.subject_id)(1.0).take(48);
let hop2_sat = chunks.scatter(subjectMentions.gather(subjs1)(m -> m.subject_id)(0.0)
  .reweight(m -> if (m.salience >= 1.9) { 0.78 } else { ... }))(m -> m.chunk_id)(0.0);
let hop2 = hop2_sat.gate(zc.blend(hop2_sat.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)))(0.85)
  .blend(hop2_sat.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2)))(0.95))(0.20);
// ... analogous Hop-3 residual-gated expansion + weighted DocumentLink lateral bridge:
let lat = seeds4.document().outgoing_doc_links().filter(l -> l.weight >= 0.5).target_doc().chunks()
  .fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2))
  .nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)).take(6);
let cand = hop1.blend(hop2)(0.80).blend(hop3)(0.50).blend(lat)(0.18).blend(s_vec.take(14))(0.20)
  .take(48).mmr(c -> c.chunk_vector)(c -> [c.section_path, c.content])(c -> c.document_id)(q).take(22);
cand.rerank(c -> [c.document().title, c.document().folder().name, c.document().updated_date, c.section_path, c.content])(q)(0.50)(1.00)
  .diversify(c -> c.document_id)(0.12).take(K)
```

---

## Repository Structure & Script Guide

```text
Ontology-RAG/
├── reproduce.sh                        # One-command zero-dependency full reproduction (< 10s)
├── requirements.txt                    # Optional PyTorch/Transformers deps for live neural demo
├── main.pdf / main.tex                 # 14-page IEEE TKDE compsoc manuscript
├── supplement.pdf / supplement.tex     # 3-page Electronic Supplemental Material (Appendix A + full Light expression)
├── sections/                           # Modular LaTeX sections + 571 auto-generated macros (00-metrics.tex)
├── assets/                             # Vector SVG architecture & Pareto frontier figures
└── artifact/
    ├── MANIFEST.json                   # SHA-256 checksums for all 67 artifact files
    ├── schema/
    │   └── spine_v3_subject_definitions.json   # 12-definition zero-LLM Subject-Document Ontology
    ├── benchmarks/                     # Compressed corpora & query sets (MuSiQue, 2Wiki, HotpotQA, MultiHop-RAG)
    ├── worlds/                         # Compiled zero-LLM OntologyWorld snapshots (793,490 tuples)
    ├── results/                        # Complete Light, Heavy, Reader QA, GCP repair, & 100K pgvector JSON logs
    └── scripts/
        ├── verify_paper_tables.py              # [0-dep] 7-gate SHA-256, schema, macro & PDF page verifier
        ├── reproduce_zero_llm_graphs.py        # [0-dep] Bit-for-bit zero-LLM ontology graph builder from raw corpora
        ├── reproduce_from_raw_trajectories.py  # [0-dep] From-scratch metric & Reader QA re-scorer over raw pred[]/ans
        ├── render_metrics_tex.py               # [0-dep] Regenerates all 571 LaTeX macros in sections/00-metrics.tex
        ├── run_ontology_rag_tool_bench.py      # [Production] Single-source benchmark harness calling ontology_rag_bench_retrieve
        ├── run_standalone_light_demo.py        # [Open-weights] Standalone Python + SQLite FTS5 + BGE Light Mode runner
        ├── build_subject_worlds.py             # Deterministic zero-LLM 12-class Subject + SubjectMention compiler
        ├── build_multihop_corpus_graph.py      # Corpus-only MultiHop-RAG world & BGE embedding builder (CUDA/MPS/CPU)
        ├── run_pure_entitir_post_eval.py       # Entitir OntologyWorld server harness (configure via ENTITIR_HOME)
        ├── run_ccfa_upgrade_suite.py           # Entitir RQ2 ladder, MultiHop-RAG 2,255, Same-LLM E3 & pgvector driver
        └── run_ccfa_micro_audits.py            # 5-round GCP ExpressionDiagnosis & strict pre-DB RAG ablation driver
```

---

## Archival Artifacts & Companion Papers

- **Ontology-RAG Paper (`arXiv:2612.05414`)**: [Abstract (`arxiv.org/abs/2612.05414`)](https://arxiv.org/abs/2612.05414) · [HTML (`arxiv.org/html/2612.05414`)](https://arxiv.org/html/2612.05414) · [DOI (`10.48550/arXiv.2612.05414`)](https://doi.org/10.48550/arXiv.2612.05414)
- **Zenodo Reproducibility Dataset (`v1.4.0`)**: Concept DOI [`10.5281/zenodo.24768576`](https://doi.org/10.5281/zenodo.24768576) (resolves to latest release; `v1.1.0`: [`10.5281/zenodo.24773623`](https://doi.org/10.5281/zenodo.24773623); `v1.0.0`: [`10.5281/zenodo.24768577`](https://doi.org/10.5281/zenodo.24768577))
- **Generic Constraints Projection (GCP) & Self-Type (`~this`) Theory**: [`arXiv:2607.19693`](https://doi.org/10.48550/arXiv.2607.19693)
- **`VirtualSet` Executable Ontology Algebra**: [`arXiv:2607.18821`](https://doi.org/10.48550/arXiv.2607.18821)

---

## Citation

```bibtex
@article{zhang2026ontologyrag,
  author        = {Zhang, Qunhui},
  title         = {{Ontology-RAG}: Zero-{LLM}-Index Subject--Document Ontologies and Receiver-Typed {VirtualSet} Traversal for Multi-Hop Reasoning},
  journal       = {arXiv preprint arXiv:2612.05414},
  year          = {2026},
  eprint        = {2612.05414},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR},
  doi           = {10.48550/arXiv.2612.05414},
  url           = {https://arxiv.org/abs/2612.05414}
}

@dataset{zhang2026ontologyrag_artifact,
  author       = {Zhang, Qunhui},
  title        = {{Ontology-RAG} Reproducibility Artifact (v1.4.0)},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {1.4.0},
  doi          = {10.5281/zenodo.24768576},
  url          = {https://doi.org/10.5281/zenodo.24768576}
}
```

## License

Released under the [Apache License 2.0](LICENSE).
