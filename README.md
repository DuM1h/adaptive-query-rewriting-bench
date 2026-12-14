# Adaptive Query Rewriting & Context Retrieval Benchmark for Multi-Turn RAG

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/release/python-31317/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: In Progress](https://img.shields.io/badge/Status-Active_Research-orange.svg)]()

An experimental framework for evaluating and dynamically routing query reformulation strategies in Retrieval-Augmented Generation (RAG) pipelines.

---

## Research Motivation

In multi-turn conversational search and multi-hop question answering, retrieving documents directly with a raw user query frequently fails due to unresolved coreferences, ellipsis, or multi-step reasoning requirements. Conversely, applying heavy LLM-based query reformulation (such as **HyDE** or **Query Decomposition**) uniformly across all incoming queries introduces substantial **end-to-end latency**, unnecessary **token consumption**, and occasional semantic drift on straightforward factoid queries.

**Core Hypothesis:** By combining pre-retrieval linguistic cues with lightweight post-retrieval confidence signals (initial retrieval score distributions), an **Adaptive Complexity Router** can route self-contained queries directly to fast hybrid retrieval while reserving LLM-driven reformulation for ambiguous or multi-hop queries—preserving **95%+ of peak Recall@5** while reducing average latency and token overhead by **40–60%**.

---

## Pipeline Architecture

```mermaid
flowchart LR
    Q[User Query + Dialogue History] --> R{Adaptive Complexity Router}
    R -- Simple / Self-Contained --> F[Fast Path: Raw Query]
    R -- Context-Dependent --> C[Context Path: Context-Aware Rewrite]
    R -- Multi-Hop / Ambiguous --> D[Heavy Path: Query Decomposition / HyDE]
    F & C & D --> RET[Hybrid Retriever: BM25s + FAISS]
    RET --> RANK[Cross-Encoder Reranker]
    RANK --> EVAL[Evaluation: Recall@5, MRR, NDCG@10, Latency P95]
```

### System Components

1. **Hybrid Retrieval & Reranking (`src/retrieval/`):**
   - **Sparse Retrieval:** Lexical search via `bm25s` for exact keyword and entity matching.
   - **Dense Retrieval:** Semantic vector search via `faiss-cpu` using `BAAI/bge-base-en-v1.5`.
   - **Fusion & Reranking:** Reciprocal Rank Fusion (RRF) over top candidates followed by Cross-Encoder reranking (`BAAI/bge-reranker-base` / `ms-marco-MiniLM-L-6-v2`) to produce final top-$k$ passages.
2. **Query Reformulation Baselines (`src/baselines/`):**
   - **Raw Query:** Direct retrieval without query modification.
   - **Context-Aware Rewrite:** Single-pass LLM coreference resolution conditioned on dialogue history.
   - **Query Decomposition:** Breaking complex multi-hop questions into atomic sub-queries with RRF result aggregation.
   - **HyDE (Hypothetical Document Embeddings):** Generating a zero-shot hypothetical answer to guide dense vector lookup.
3. **Adaptive Complexity Router (`src/router/`):**
   - **Stage 1 (Heuristic + LightGBM):** Fast CPU classifier utilizing pre-retrieval features (query length, dialogue turn depth, pronoun/ellipsis markers) and post-retrieval confidence features (top-$k$ score gap and entropy).
   - **Stage 2 (Transformer Classifier):** Fine-tuned `microsoft/deberta-v3-small` trained on oracle strategy labels derived from baseline runs.
4. **LLM Client & Disk Cache (`src/llm/`):**
   - Unified wrapper supporting free-tier inference APIs (**Google AI Studio** `gemini-2.5-flash` and **Groq** `llama-3.3-70b-versatile`) with exponential backoff (`tenacity`) and deterministic `.jsonl` disk caching (`data/cache/`) for reproducible, zero-cost re-runs.

---

## Project Structure

```text
adaptive-query-rewriting-bench/
├── configs/                 # YAML configurations for datasets, models, and router thresholds
├── data/
│   ├── raw/                 # Subsets of QReCC and HotpotQA datasets
│   ├── indices/             # Persisted local BM25 and FAISS vector indices
│   └── cache/               # Cached LLM reformulations (.jsonl) with latency & token logs
├── notebooks/               # Jupyter notebooks for Pareto frontier & error analysis plots
├── results/                 # Exported benchmark metrics (.csv / .json) and figures
├── src/
│   ├── baselines/           # Raw, Context Rewrite, Query Decomposition, and HyDE strategies
│   ├── evaluation/          # Metric computation (ranx) and latency benchmarking harness
│   ├── llm/                 # API clients, rate-limit handling, and disk caching
│   ├── retrieval/           # Hybrid BM25s + FAISS engine and Cross-Encoder reranker
│   └── router/              # Feature extraction and Adaptive Complexity Router models
├── .gitignore
├── LICENSE
└── README.md
```

---

## Benchmark Results (Preliminary)

Evaluated on **QReCC** (multi-turn conversational QA) and **HotpotQA** (multi-hop reasoning) subsets using `ranx`:

| Strategy | Recall@5 | MRR@10 | NDCG@10 | Latency P50 (ms) | Latency P95 (ms) | Avg. Extra Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw Query (Baseline) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | 0 |
| Context-Aware Rewrite (LLM) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| Query Decomposition (LLM) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| HyDE (LLM) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **Adaptive Router (Ours)** | ***TBD*** | ***TBD*** | ***TBD*** | ***TBD*** | ***TBD*** | ***TBD*** |

---

## Quickstart

### 1. Clone and Setup Environment (Python 3.13)
```bash
git clone https://github.com/DuM1h/adaptive-query-rewriting-bench.git
cd adaptive-query-rewriting-bench

python -m venv .venv
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure API Keys
Create a `.env` file in the root directory (excluded from Git) with free-tier API keys for LLM baselines:
```env
GEMINI_API_KEY=your_google_ai_studio_key
GROQ_API_KEY=your_groq_api_key
```

### 3. Run Benchmark Evaluation *(Coming in v0.1)*
```bash
python -m src.evaluation.run_benchmark --config configs/qrecc_eval.yaml
```

---

## Roadmap

- [x] Initialize repository structure and research specification
- [ ] Implement Hybrid Retriever (`bm25s` + `faiss-cpu`) and Cross-Encoder reranker
- [ ] Implement LLM client with `.jsonl` response caching and 4 reformulation baselines
- [ ] Build Heuristic + `LightGBM` Adaptive Complexity Router and run evaluation on QReCC & HotpotQA
- [ ] Fine-tune `DeBERTa-v3-small` router and publish Quality vs. Latency Pareto frontier analysis

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.