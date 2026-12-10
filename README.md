# PostgreSQL Documentation Retrieval System

A modular and clean RAG (Retrieval-Augmented Generation) pipeline for querying PostgreSQL 18 documentation. It features hybrid retrieval (dense vector + sparse full-text search) combined with cross-encoder reranking, a React frontend, and a FastAPI backend.

Pipeline quality is evaluated end-to-end and per stage using retrieval ceiling and ranking metrics (**`Recall@20`**, **`Recall@5`**, **`HitRate@5`**, **`NDCG@5`**, **`MRR@5`**, **`Precision@1`**, and **`HardNegSuppression@5`**), stage-isolated ablations (query rewriter recall gain/drift, hybrid fusion vs. `wRRF`, and paired reranker lift with 95% cluster bootstrap CIs and Fisher randomization tests), and generation/reliability checks (PostgreSQL 18 `PREPARE` SQL syntax validity, context groundedness, refusal/version-trap compliance, `0%` silent fallback rate, and `p50`/`p95` stage latency).

---

## System Architecture

```mermaid
graph TD
    subgraph Client
        F[Frontend: React + Vite]
        CLI1[retreiver.py CLI]
        CLI2[rag_chat.py CLI]
    end
    subgraph Server [FastAPI Backend]
        B[API App]
        R[RAG Service]
        M[Session Memory]
    end
    subgraph Models
        O[Ollama: qwen3-embedding:8b]
        C[Cross-Encoder: bge-reranker-base]
        LLM[Gemini: 2.5-flash]
    end
    subgraph Storage
        DB[(PostgreSQL + pgvector)]
    end

    F <-->|HTTP JSON / API| B
    CLI1 <-->|Direct Code Import| R
    CLI2 <-->|Direct Code Import| R
    B <--> R
    B <--> M
    M <--> DB
    R <--> DB
    R -->|Generate Embeddings| O
    R -->|Compute Rerank Scores| C
    R -->|Rewrite & Answer| LLM
```

---

## RAG Pipeline Flow

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CLI as CLI / Frontend
    participant RS as RAG Service
    participant DB as PostgreSQL (pgvector + FTS)
    participant RE as Reranker (bge-reranker)
    participant LLM as LLM (Gemini)

    User->>CLI: Input query
    CLI->>RS: Query string
    RS->>LLM: Rewrite Query (intent, keywords, rerank target)
    LLM-->>RS: intent + search_queries + rerank_query
    par Parallel Search
        RS->>DB: Dense Vector Search
        RS->>DB: Sparse Full-Text Search (FTS)
    end
    DB-->>RS: Candidate documents
    RS->>RS: Weighted Reciprocal Rank Fusion (wRRF)
    RS->>RE: Predict rerank scores for top candidates
    RE-->>RS: Top K documents + relevance scores
    RS->>LLM: Generate Answer (Context + History + Query)
    LLM-->>RS: Structured JSON response
    RS-->>CLI: ChatResponse
    CLI-->>User: Display answer and source documents
```

---

## Tech Stack & Key Pipeline Components

1. **Semantic Chunking** — Topic-wise semantic outline chunking of the official PostgreSQL PDF documentation into semantic sections.
2. **Dense Vector Store** — Ollama `qwen3-embedding:8b` generating `1024` dimension embeddings stored in PostgreSQL using `pgvector`.
3. **Sparse Search** — GIN-indexed Postgres Full-Text Search (FTS) matching exact tokens.
4. **Weighted Reciprocal Rank Fusion (wRRF)** — Blends Dense and Sparse results using dynamic fusion weights calculated on the query intent (e.g., higher Sparse weight for code/syntax lookup, higher Vector weight for conceptual questions).
5. **Reranker** — `BAAI/bge-reranker-base` cross-encoder (default; configurable via `RERANKER_MODEL`, e.g. `BAAI/bge-reranker-large`) for compute-intensive scoring of candidates.
6. **Query Rewriter & Generator** — Gemini `2.5-flash` model executing structured multi-query expansions and answering queries using context and history.

---

## Evaluation Results

All benchmark runs below were executed on the **`ci_regression` split (`28` queries)** of [`backend/evals/datasets/golden_v1.jsonl`](backend/evals/datasets/golden_v1.jsonl) (`42` grounded PG18 queries across 6 strata; `14` `heldout_calibration` kept isolated) against the live `PostgreSQL 18.6` corpus (`4,017` TOC rows in `pg_docs_topicwise`), with `51/51` unit & API contract tests passing (`backend/tests/`). Full traces and logs are stored in [`backend/evals/reports/EVAL_RUN_LOG.md`](backend/evals/reports/EVAL_RUN_LOG.md).

### Gate 1: Retrieval & Reranking (`run_retrieval_eval`)

| Stage | Cutoff | P@k (strict) | P@k (lenient) | Recall@k | HitRate@k | MRR@k | MAP@k | NDCG@k | HardNegSupp@5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vector_only` | `@5` | 0.2462 | 0.3538 | 0.8462 | 1.0000 | 0.7962 | 0.6929 | 0.7518 | 0.6111 |
| `vector_only` | `@20` | 0.0769 | 0.1558 | 1.0000 | 1.0000 | 0.7962 | 0.7336 | 0.7972 | — |
| `fts_only` | `@5` / `@20` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — |
| `fusion` (pre-rerank) | `@5` | 0.1769 | 0.2308 | 0.5962 | 0.6923 | 0.5833 | 0.5064 | 0.5470 | 0.6250 |
| `fusion` (pre-rerank) | `@20` | 0.0769 | 0.1500 | 1.0000 | 1.0000 | 0.6277 | 0.5799 | 0.6748 | — |
| `bge` (`BAAI/bge-reranker-base`) | `@1` | 0.5385 | 0.5385 | 0.4038 | 0.5385 | 0.5385 | 0.5385 | 0.5165 | — |
| `bge` (`BAAI/bge-reranker-base`) | `@3` | 0.3846 | 0.4487 | 0.8077 | 0.9615 | 0.7436 | 0.6410 | 0.6899 | — |
| `bge` (`BAAI/bge-reranker-base`) | `@5` | **0.2538** | **0.3385** | **0.8654** | **1.0000** | **0.7513** | **0.6622** | **0.7044** | **0.9375** |

- **Reliability & Latency**: `0` rewrite/rerank/vector/FTS fallbacks (`Gate 1: PASSED`); CPU retrieval+rerank `p50 = 9.18s`, `p95 = 18.06s`.
- **Paired Reranker Lift (`run_compare_eval`)**: `BGE` improved `Recall@5` by **`+0.2692`** (`0.5962 → 0.8654`, 95% CI `[+0.0870, +0.4423]`, Fisher `p = 0.0183`), `MRR@5` by `+0.1679`, and `NDCG@5` by `+0.1574` over fusion. (`Jev` `jev-1.13-free` returned `401 Unauthorized` on `28/28` calls and fell back to fusion.)
- **Offline Fusion Ablation (`fusion_ablation_ci.json`)**: `fts_only` scored `0.000` because `websearch_to_tsquery` AND-mode returned `0` rows on `17/28` queries and hit 5 multi-MB container chunks on the remaining `11/28`. Replaying **`wrrf_70_30_k60`** over the full union pool recovers `Recall@5 = 0.8462` and `NDCG@5 = 0.7325` (`+0.1855` over current min-max fusion).
- **Query Rewriter (`run_rewriter_eval`)**: Multi-turn coreference cosine reached `0.9250` (`standalone = 0.8917`, constraint retention `0.8442`, 7-class intent macro-F1 `0.6045`); `subquery_2` added `+7.857` candidates and `0.000` unique relevant groups.

### Gate 2: End-to-End Evaluation (`run_e2e_eval --skip-judge`)

| Metric | Baseline (`e2e_eval_ci.json`) | Post-Fix (`e2e_eval_ci_postfix.json`) |
|---|---:|---:|
| Runtime fallbacks / parse errors | `0 / 0` | `0 / 0` |
| Post-rerank `P@1` / `MRR@5` | `0.6538` / `0.7853` | **`0.6923` / `0.8218`** |
| Post-rerank `Recall@5` / `HitRate@5` | `0.8269` / `0.9615` | **`0.9038` / `1.0000`** |
| Post-rerank `MAP@5` / `NDCG@5` | `0.6644` / `0.7059` | **`0.7205` / `0.7223`** |
| `deterministic_groundedness_mean` | `0.8988` | **`0.9702`** |
| `required_entity_coverage_mean` | `0.8655` | **`0.8851`** |
| Raw SQL syntax/empty `is_valid` (all 28) | `17/28` (`9` literal `"None"` strings) | **`28/28 (100%)`** |
| End-to-end `/chat` latency (`p50` / `p95`) | `26.02s` / `30.76s` | `23.04s` / `27.27s` |

*(Note: Automated cross-family LLM judging was skipped because `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `EVAL_JUDGE_API_KEY` were unset; remaining Gate 2 items—`Stratum 2` strict SQL prompt phrasing `0.60` and `Stratum 6` compliance `0.20`—are documented in [`EVAL_RUN_LOG.md`](backend/evals/reports/EVAL_RUN_LOG.md).)*

### Running Tests & Evals

The end-to-end runner uses Ragas Faithfulness to score each answer against the documentation shown to the generator. The first local replay scored all 28 saved regression answers with Qwen2.5 3B (16K context) and produced a mean of 0.3104. This evaluator has yet to be calibrated against human judgments. [Per-query Ragas report](backend/evals/reports/e2e_ragas_ci.json) · [Evaluation setup and commands](backend/evals/README.md#5-end-to-end-evaluation-nightly--release-gate-2)
```bash
# Unit & API contract tests (51/51)
./venv/bin/python -m unittest discover -s backend/tests -v

# Validate dataset & leakage gates
./venv/bin/python backend/evals/build_starter_dataset.py --validate

# Run Gate 1 retrieval evaluation (and save traces)
./venv/bin/python -m backend.evals.runners.run_retrieval_eval --split ci_regression --save-traces backend/evals/reports/retrieval_traces_ci.jsonl
```

---

## Setup & Installation

### Backend
1. Create a Python virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r backend/requirements.txt
   ```
2. Set up environment variables:
   Copy `.env.example` to `.env` in the root directory and in `backend/` directory:
   ```bash
   cp .env.example .env
   cp backend/.env.example backend/.env
   ```
   Add your database credentials and `GEMINI_API_KEY` to `backend/.env`.

### Frontend
1. Navigate to the frontend directory:
   ```bash
   cd Frontend/psql-generator
   npm install
   ```

---

## Run the Application

### 1. Ingest Documentation (One-time)
Run the chunking and embedding scripts to populate PostgreSQL:
```bash
python topicwise_chunking.py    # chunk PDF into semantic outline sections
python embed_process.py         # generate & store embeddings in PG
```

### 2. Start the Backend
Start the FastAPI server (reloads on code changes):
```bash
uvicorn backend.app.main:app --reload --port 8000
```

### 3. Start the Frontend
Run the Vite React development server:
```bash
cd Frontend/psql-generator
npm run dev
```
Open `http://localhost:5173` (or the printed port) in your browser.

### 4. Direct CLI Alternatives
Query the system interactively or inspect retrieved chunks without web servers:
```bash
python retreiver.py             # Single query retrieval & answering console
python rag_chat.py              # Multi-turn interactive chat CLI
```
