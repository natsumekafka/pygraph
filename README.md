# PyGraph: Intent-Conditioned, Relation-Aware Code GraphRAG for AI Research Repositories

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Local GPU](https://img.shields.io/badge/Hardware-Local%204%20GB%20VRAM%20(Ollama)-0B5582)
![Benchmark](https://img.shields.io/badge/PyGraph--Bench--v1-240%20Verified%20Qs-0F766E)
![Tests](https://img.shields.io/badge/Tests-133%20Passed%20%7C%200%20Mypy%2FRuff%20Errors-16A34A)
![License: MIT](https://img.shields.io/badge/License-MIT-0284C7)

**PyGraph** is a 100% local, zero-cloud Code Knowledge Graph Retrieval-Augmented Generation (**Code GraphRAG**) framework for Python AI research repositories (`.py` + `.ipynb`). It combines static AST/notebook code graph construction, graph-aware symbol linking, and intent-conditioned typed BFS with target-hop affinity and weighted Reciprocal Rank Fusion (RRF) to answer structural, multi-hop, semantic, and notebook-grounded repository questions with verifiable line/cell citations and fair abstention gating.

All indexing, retrieval, end-to-end generation, and interactive 2D/3D visualization run completely locally on consumer hardware (**NVIDIA RTX 3050 Ti 4 GB VRAM**) via Ollama (`qwen3-embedding:0.6b` 1024-d embeddings + `qwen2.5-coder:3b` Q4_K_M generation) — keeping proprietary or unpublished research code strictly private.

---

## Key Contributions

1. **Unified `.py` + `.ipynb` Code Knowledge Graph**
   - Parses Python modules and Jupyter Notebook code cells into a single NetworkX `MultiDiGraph` containing `MODULE`, `NOTEBOOK`, `CELL`, `CLASS`, `FUNCTION`, and `METHOD` entities linked by typed directed relations (`CONTAINS`, `IMPORTS`, `INHERITS`, `CALLS`) with explicit static-resolution provenance (`RESOLVED`, `AMBIGUOUS`, `UNRESOLVED`).
   - Synchronized SQLite (WAL) chunk store and ChromaDB dense vector index under symbol-aware chunking (`max_lines=200`, `overlap=20`).

2. **`P1` — Relation-Aware GraphRAG (Proposed)**
   - **Rule-Based Intent Classification & Graph-Aware Symbol Linking** (`src/pygraph/retrieval/query_intent.py`): Maps natural-language English code queries into structured `QueryPlan`s (`CALLS_OUT`, `CALLED_BY`, `IMPORTS_OUT`, `IMPORTED_BY`, `INHERITS_FROM`, `SUBCLASSES`, `CONTAINS`, `CONTAINER_OF`, `MULTI_HOP`, `GLOBAL`, `SEMANTIC`, `UNKNOWN`) with file-scope disambiguation and prose-token false-linking guards.
   - **Intent-Conditioned Typed BFS + Target-Hop Affinity**: Traverses only the planned relation types and directions (`out` / `in` / step-wise multi-hop plans) instead of flooding context with untyped ego-graph neighbors.
   - **Confidence-Modulated Weighted RRF**: Fuses dense vector rank $r_{\text{vec}}(c)$ with graph-traversed rank $r_{\text{graph}}(c)$ modulated by resolution confidence $w_{\text{res}}(c)$ and target-hop affinity $\lambda^{|\text{hop}(c) - k^*|}$:
     $$S(c, q) = (K + 1)\left[\frac{1 - w_g(q)}{K + r_{\text{vec}}(c)} + \frac{w_g(q)\,\phi(c, \pi)}{K + r_{\text{graph}}(c)}\right], \quad w_g(q) = w_{\max}\cdot\text{conf}(\pi)$$
   - Safe semantic fallback on `SEMANTIC`/`UNKNOWN` queries (no forced graph noise).

3. **Standardized Controlled Evaluation Suite & `PyGraph-Bench-v1`**
   - Evaluates **4 baselines + `P1` + 4 ablations** under identical chunking, embeddings, `top_k=10`, `context_token_budget=4500`, generation prompt, citation validator, and pre-generation abstention gate:
     - **`B1` (`b1_vector_rag.py`)**: Standard Dense Vector RAG.
     - **`B2` (`b2_hybrid_rag.py`)**: Hybrid Okapi BM25 + Dense Vector RRF ($K=60$).
     - **`B3` (`b3_ego_graphrag.py`)**: Vanilla $k$-hop Untyped Ego-Graph RAG (`parent_score / (1 + hop)`).
     - **`B4` (`b4_hipporag_ppr.py`)**: HippoRAG-adapted Personalized PageRank (Gutiérrez et al., NeurIPS 2024: damping $d=0.5$, Node Specificity $s_i = 1/|P_i|$, direct stationary PPR passage scoring).
     - **`P1` (`p1_relation_aware.py`)**: Proposed Relation-Aware GraphRAG.
     - **Ablations**: `P1_no_vector`, `P1_no_symbol_seed`, `P1_no_relation`, `P1_no_direction`.

4. **Interactive Local 2D/3D Code Knowledge Graph & Streaming Q&A App (`pygraph web`)**
   - Zero-build `FastAPI` local web studio featuring switchable **2D force-directed** and rotatable **3D Fibonacci Sphere (WebGL)** graph views, entity/relation filters, File Explorer (`Ctrl+B`), Command Palette (`Ctrl+K`), `+ Index Repo` (GitHub URL indexing), real-time LLM token streaming (SSE), live **Query Subgraph** highlighting (`Seed`, `Evidence`, `Traversed`), `Fast Trace` retrieval-only mode, and click-to-inspect `file:line` / `notebook#cell` source code verification.

---

## Benchmark Corpus: `PyGraph-Bench-v1` (240 Questions = 80 `dev` / 160 `test`)

Constructed across **4 flagship open-source AI research repositories** spanning 4 distinct domains, 4 labs, and both **PyTorch** and **JAX/Haiku** (unit tests uniformly excluded via `exclude_dirs=["tests", "test"]` and `exclude_test_files=true`), independently verified by a 5-layer validator ([`experiments/validate_benchmark.py`](experiments/validate_benchmark.py)) with **0 errors**:

| Repository | Lab & Domain | Framework | Pinned Commit | `.py` / `.ipynb` (cells) | Entities | Edges | Chunks | `dev` / `test` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dinov3`** | Meta FAIR — Computer Vision (SSL) | PyTorch | `6876159` | 172 / 8 (92) | 1,684 | 9,913 | 1,725 | 20 / 40 |
| **`CogVideo`** | Tsinghua — Video Diffusion | PyTorch | `7a1af71` | 128 / 0 (0) | 1,718 | 10,338 | 1,817 | 20 / 40 |
| **`alphafold3`** | Google DeepMind — Structural Biology | JAX / Haiku | `b66c713` | 86 / 0 (0) | 1,156 | 6,405 | 1,252 | 20 / 40 |
| **`dspy`** | Stanford NLP — LLM Systems | Python | `7137cc4` | 281 / 19 (229) | 5,364 | 29,799 | 5,662 | 20 / 40 |
| **Total** | **4 Domains, 4 Labs** | **PyTorch + JAX** | — | **667 / 27 (321)** | **9,922** | **56,455** | **10,456** | **80 / 160** |

Each repository has **60 balanced English questions** across 10 query types: `SEMANTIC` (7), `CALLS_OUT` (7), `CALLED_BY` (7), `IMPLICIT_STRUCTURAL` (6), `IMPORTS` (6), `INHERITS` (6), `CONTAINS` (5), `MULTI_HOP` (6), `GLOBAL` (3), and `OUT_OF_DOMAIN` hard negatives (7; verified 0 occurrences in source).

---

## Held-Out `test` Results (`n = 160`: 144 Answerable + 16 Hard-Negative OOD)

All hyperparameters (`max_graph_weight = 0.90`, `hop_decay = 0.45`) and abstention thresholds (`min_vector_similarity = 0.65`, `out_of_scope_vector_threshold = 0.58`) were calibrated **strictly on the 80-question `dev` split** ([`experiments/results/dev/`](experiments/results/dev/)); the 160-question `test` split remained untouched until final evaluation.

### 1. Main Retrieval & Efficiency Comparison (`n = 144` answerable)

| Strategy | Recall@5 | Recall@10 | Precision@5 | F1@5 | MRR | nDCG@5 | Nodes Visited | Edges Traversed | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B1`** (Dense RAG) | `0.487` | `0.590` | `0.225` | `0.292` | `0.499` | `0.423` | `9.3` | `0.0` | `549.5 ms` |
| **`B2`** (Hybrid BM25+Dense RRF) | `0.489` | `0.628` | `0.229` | `0.297` | `0.490` | `0.420` | `8.9` | `0.0` | `567.4 ms` |
| **`B3`** (Vanilla $k$-hop Ego-Graph) | `0.487` | `0.613` | `0.225` | `0.292` | `0.501` | `0.423` | `28.5` | `116.5` | `553.4 ms` |
| **`B4`** (HippoRAG-adapted PPR) | `0.392` | `0.539` | `0.192` | `0.242` | `0.376` | `0.314` | `29.7` | `50.4` | `580.3 ms` |
| **`P1`** (**Relation-Aware GraphRAG**) | **`0.810`** | **`0.865`** | **`0.444`** | **`0.548`** | **`0.842`** | **`0.787`** | **`9.1`** | **`11.1`** | **`553.8 ms`** |

- **Paired Bootstrap 95% CI & Permutation Test (`P1` vs every baseline)**:
  - `P1 vs B1`: $\Delta\text{R@5}=+0.323$, $\Delta\text{MRR}=+0.343$, $\Delta\text{nDCG@5}=+0.363$ (**`p < 0.001`**)
  - `P1 vs B2`: $\Delta\text{R@5}=+0.321$, $\Delta\text{MRR}=+0.352$, $\Delta\text{nDCG@5}=+0.367$ (**`p < 0.001`**)
  - `P1 vs B3`: $\Delta\text{R@5}=+0.323$, $\Delta\text{MRR}=+0.341$, $\Delta\text{nDCG@5}=+0.363$ (**`p < 0.001`**)
  - `P1 vs B4`: $\Delta\text{R@5}=+0.418$, $\Delta\text{MRR}=+0.466$, $\Delta\text{nDCG@5}=+0.473$ (**`p < 0.001`**)

### 2. Per-Repository Consistency (`n = 36` answerable each; all 16 repo×baseline comparisons `p < 0.001`)

| Repository | `B1` R@5 / MRR | `B2` R@5 / MRR | `B3` R@5 / MRR | `B4` R@5 / MRR | **`P1` R@5 / MRR / nDCG@5** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`dinov3`** | `0.558 / 0.562` | `0.582 / 0.588` | `0.558 / 0.564` | `0.479 / 0.411` | **`0.849 / 0.864 / 0.821`** |
| **`CogVideo`** | `0.414 / 0.490` | `0.392 / 0.471` | `0.414 / 0.494` | `0.355 / 0.429` | **`0.759 / 0.774 / 0.712`** |
| **`alphafold3`** | `0.503 / 0.531` | `0.535 / 0.468` | `0.503 / 0.531` | `0.416 / 0.329` | **`0.851 / 0.889 / 0.851`** |
| **`dspy`** | `0.473 / 0.413` | `0.447 / 0.433` | `0.473 / 0.415` | `0.318 / 0.335` | **`0.782 / 0.841 / 0.763`** |
| **`.ipynb` subset (`n = 10`)** | `0.917 / 0.858` | `0.917 / 0.800` | `0.917 / 0.858` | `0.967 / 0.808` | **`0.950 / 0.925 / 0.926`** |

### 3. Ablation Study (`n = 144` answerable; every ablated component `p < 0.001`)

| Variant | Recall@5 (`95% CI`) | Recall@10 | MRR | nDCG@5 | $\Delta$ Recall@5 vs `P1` | Nodes / Edges |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P1` (Full)** | **`0.810`** `[0.757, 0.862]` | **`0.865`** | **`0.842`** | **`0.787`** | — | **`9.1 / 11.1`** |
| `P1_no_direction` (`− Edge Direction`) | `0.719` `[0.659, 0.777]` | `0.816` | `0.739` | `0.670` | `-0.091` (`p < 0.001`) | `11.6 / 23.5` |
| `P1_no_relation` (`− Relation Typing`) | `0.685` `[0.622, 0.746]` | `0.814` | `0.701` | `0.635` | `-0.125` (`p < 0.001`) | `11.4 / 16.7` |
| `P1_no_vector` (`− Vector Seeds`) | `0.655` `[0.582, 0.725]` | `0.705` | `0.683` | `0.633` | `-0.155` (`p < 0.001`) | `5.2 / 10.3` |
| `P1_no_symbol_seed` (`− KG Symbol Link`) | `0.548` `[0.486, 0.613]` | `0.712` | `0.586` | `0.497` | `-0.262` (`p < 0.001`) | `15.1 / 25.8` |

### 4. End-to-End Generation, Grounding & Abstention (`qwen2.5-coder:3b`, `n = 160`)

| Strategy | Answer Symbol Recall | Answers ≥50% Gold Symbols | Gold-File Citation Hit | Token F1 | Citation Validity | Abstention F1 (TP/16, FP/144) | E2E Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B1`** | `0.752` | `80.6%` | `53.5%` | `0.199` | `89.4%` | `0.812` (13/16, FP=3) | `9.56 s` |
| **`B2`** | `0.743` | `79.9%` | `56.9%` | `0.215` | **`98.1%`** | `0.849` (14/16, FP=3) | `8.56 s` |
| **`B3`** | `0.797` | `82.6%` | `61.8%` | `0.185` | `87.2%` | `0.849` (14/16, FP=3) | `10.79 s` |
| **`B4`** | `0.705` | `77.1%` | `63.2%` | `0.187` | `90.0%` | `0.743` (13/16, FP=6) | `10.78 s` |
| **`P1`** | **`0.865`** | **`89.6%`** | **`63.9%`** | **`0.265`** | `91.6%` | **`0.938`** (**15/16, FP=1**) | **`7.71 s`** |

`P1` significantly outperforms every baseline in Answer Symbol Recall (`p ≤ 0.034`) and Answer Token F1 (`p ≤ 0.0004`), achieves the highest Gold-File Citation Hit (`63.9%`) and Abstention F1 (`0.938`), and is **10–29% faster end-to-end** due to tighter, less noisy retrieved context.

---

## Repository Structure

```text
pygraph/
├── src/pygraph/
│   ├── cli.py                        # Click CLI: index, search, ask, visualize, eval, web
│   ├── config.py                     # Pydantic settings (.env)
│   ├── models.py                     # Entity, Relation, CodeChunk, ResolutionStatus
│   ├── parsers/                      # Python AST parser + Jupyter Notebook parser
│   ├── graph/                        # KnowledgeGraph, GraphBuilder, GraphCache v2
│   ├── indexing/                     # Embedder (Ollama), SQLite MetadataStore, ChromaDB VectorStore
│   ├── retrieval/
│   │   ├── b1_vector_rag.py          # B1: Dense Vector RAG
│   │   ├── b2_hybrid_rag.py          # B2: Hybrid BM25 + Dense RRF
│   │   ├── b3_ego_graphrag.py        # B3: Vanilla k-hop Ego-Graph RAG
│   │   ├── b4_hipporag_ppr.py        # B4: HippoRAG-adapted PPR (d=0.5, Node Specificity)
│   │   ├── p1_relation_aware.py      # P1: Relation-Aware GraphRAG (Proposed)
│   │   └── query_intent.py           # QueryIntentClassifier & Graph-Aware Symbol Linking
│   ├── generation/                   # Standardized prompt, Ollama LLM client (sync + streaming), Citation & Abstention gate
│   ├── evaluation/                   # Retrieval/Grounding metrics, Bootstrap/Permutation tests, Runner
│   ├── visualization/                # Interactive PyVis HTML graph export
│   └── web/                          # Local FastAPI server + 2D/3D WebGL Graph & Streaming Q&A UI
├── experiments/
│   ├── configs/baseline_experiment.yaml
│   ├── datasets/                     # 4 per-repo benchmarks + unified pygraph_benchmark_v1.json (240 Qs)
│   ├── results/
│   │   ├── dev/                      # Dev-only sensitivity grid, abstention calibration & locked dev run
│   │   ├── test_retrieval/           # Held-out test main retrieval + per-repo analysis
│   │   ├── test_ablation/            # Held-out test ablation study
│   │   └── test_generation/          # Held-out test generation (800 runs) + error analysis cases
│   ├── validate_benchmark.py         # Independent 5-layer benchmark integrity validator
│   ├── merge_benchmarks.py           # Reproducible dataset merger
│   ├── dev_calibration.py            # Dev-only 4x4 hyperparameter & abstention sweep
│   ├── analyze_test_results.py       # Per-repo & notebook-subset retrieval analyzer
│   └── analyze_test_generation.py    # Generation report merger, answer metrics & error analysis
├── figures/                          # Publication-ready self-contained SVG/HTML figures + generator script
└── tests/                            # 133 unit & integration tests (pytest)
```

---

## Publication Figures (`figures/`)

All paper/presentation figures are stored as crisp, self-contained HTML/SVG artifacts reproducible directly from `experiments/results/`:

- [`figures/fig1_pipeline.html`](figures/fig1_pipeline.html) — Two-phase Offline & Online PyGraph architecture.
- [`figures/fig2_overall_summary.html`](figures/fig2_overall_summary.html) — Multi-metric overall comparison matrix (`n = 144`).
- [`figures/fig3_query_types.html`](figures/fig3_query_types.html) — Diagnostic `Recall@5` heatmap across 9 answerable query types.
- [`figures/fig4_repos_and_ablation.html`](figures/fig4_repos_and_ablation.html) — Per-repository consistency (`n = 36` each) & Ablation Study with 95% Bootstrap CIs.
- [`figures/fig5_dev_calibration.html`](figures/fig5_dev_calibration.html) — Dev-split $4 \times 4$ hyperparameter grid & abstention threshold calibration (`n = 80`).
- [`figures/fig6_e2e_tradeoff.html`](figures/fig6_e2e_tradeoff.html) — End-to-end Accuracy vs. Latency Pareto frontier & graph traversal overhead (`n = 160`).
- [`figures/build_html_figures.py`](figures/build_html_figures.py) — Script to regenerate figures directly from JSON experiment artifacts.

---

## Installation & Setup

### Prerequisites
- Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally (`http://localhost:11434`)

```bash
# 1. Install dependencies
uv sync

# 2. Pull local embedding and LLM models
ollama pull qwen3-embedding:0.6b
ollama pull qwen2.5-coder:3b

# 3. Configure environment
cp .env.example .env
```

---

## Usage & Reproducibility

### Launch the Interactive Local 2D/3D Web Studio
```bash
# Start local FastAPI server at http://127.0.0.1:8000
uv run pygraph web
```

### Index a Repository & Query via CLI
```bash
# Index a Python/.ipynb repository (excludes unit tests uniformly)
uv run pygraph index --repo-path repos/dinov3 --repo-name dinov3

# Retrieve ranked code evidence
uv run pygraph search --repo dinov3 --strategy P1 "Which methods call SSLMetaArch.compute_losses?"

# Ask an end-to-end grounded question with verified citations
uv run pygraph ask --repo dinov3 --strategy P1 "What internal layer modules does dinov3/models/vision_transformer.py import?"

# Export standalone interactive PyVis HTML graph
uv run pygraph visualize --repo dinov3 --output visualize/graph_dinov3.html
```

### Reproduce Full Benchmark Experiments
```bash
# 1. Verify benchmark integrity (0 errors across 240 questions)
uv run python experiments/validate_benchmark.py experiments/datasets/pygraph_benchmark_v1.json

# 2. Dev-split hyperparameter sensitivity & abstention calibration (n=80)
uv run python experiments/dev_calibration.py

# 3. Held-out test main retrieval (B1–B4, P1; n=160)
uv run pygraph eval --dataset experiments/datasets/pygraph_benchmark_v1.json \
  --split test --config experiments/configs/baseline_experiment.yaml \
  --output experiments/results/test_retrieval/test_main_retrieval.json

# 4. Held-out test ablation study (n=160)
uv run pygraph eval --dataset experiments/datasets/pygraph_benchmark_v1.json \
  --split test --strategies P1,P1_no_vector,P1_no_symbol_seed,P1_no_relation,P1_no_direction \
  --config experiments/configs/baseline_experiment.yaml \
  --output experiments/results/test_ablation/test_ablation_retrieval.json

# 5. Per-repo & notebook retrieval breakdown
uv run python experiments/analyze_test_results.py

# 6. Held-out test end-to-end generation (run per strategy for checkpointing)
uv run pygraph eval --dataset experiments/datasets/pygraph_benchmark_v1.json \
  --split test --strategies P1 --config experiments/configs/baseline_experiment.yaml \
  --with-generation --output experiments/results/test_generation/gen_P1.json
# (repeat for B1, B2, B3, B4, then merge & analyze:)
uv run python experiments/analyze_test_generation.py
```

---

## Testing & Code Quality

```bash
uv run pytest -q             # 133 passed
uv run ruff check src tests  # 0 errors
uv run mypy src              # 0 errors across 37 source files
```

---

## Citation

If you use **PyGraph** or **PyGraph-Bench-v1** in your research, please cite:

```bibtex
@misc{dang2026pygraph,
  title  = {PyGraph: Intent-Conditioned, Relation-Aware Code GraphRAG for AI Research Repositories},
  author = {Dang, Van Long},
  year   = {2026},
  url    = {https://github.com/natsumekafka/pygraph}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
