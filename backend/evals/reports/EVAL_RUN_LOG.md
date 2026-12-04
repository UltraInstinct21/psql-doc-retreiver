# PostgreSQL 18 RAG — End-to-End Evaluation & Decision Log

**Date:** 2026-12-04  
**Repository:** `/home/sarthi/Projects/psql-doc-retreiver`  
**Corpus:** Live `PostgreSQL 18.6` (`rag_db_qwen3.pg_docs_topicwise`, `4,017` TOC rows untouched)  
**Dataset:** `backend/evals/datasets/golden_v1.jsonl` (`42` total queries; `28` `ci_regression` evaluated, `14` `heldout_calibration` kept isolated)

---

## 1. Autonomous Decisions Made & Rationale

1. **Evaluated strictly on `--split ci_regression` (`28` queries) instead of `--split all` (`42`)**:
   - Preserves `heldout_calibration` (`14` queries / `calibration_human_100.jsonl`) strictly untouched for judge calibration and avoids tuning/overfitting against held-out items.
2. **Ran `run_e2e_eval` with `--skip-judge`**:
   - Environment check showed `GEMINI_API_KEY` and `JEV_API_KEY` set and local Ollama (`http://localhost:11434`) running (`200`), while `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `EVAL_JUDGE_API_KEY` are unset. Per the cross-family judge guard in `backend/evals/judge.py` (which blocks using Gemini to judge Gemini outputs), automated LLM judging was skipped and deterministic SQL/entity/groundedness/Stratum-6/retrieval checks were run in full.
3. **Ran heavy evaluation suites sequentially (not concurrently)**:
   - Because `BAAI/bge-reranker-base` runs on CPU (`RERANKER_DEVICE=cpu`, `RERANKER_TIMEOUT_S=30.0`), running one suite at a time prevented CPU contention and yielded `0` reranker timeout fallbacks across all live runs.
4. **Applied a targeted post-baseline fix in `backend/app/services/generator.py` and re-ran unit + E2E suites**:
   - Baseline `e2e_eval_ci.json` revealed 9/28 queries emitted literal `sql="None"` because `str(data.get("sql", ""))` turned JSON `"sql": null` into `"None"`, and list `assumptions` into Python `str(list)`. Fixed `_coerce_text_field(...)` in `generator.py`, updated prompt rules, added unit tests in `backend/tests/test_generator.py`, re-ran `unittest` (`51/51`), and logged both baseline (`e2e_eval_ci.json`) and post-fix (`e2e_eval_ci_postfix.json`) reports.
5. **Preserved live DB (`pg_docs_topicwise`, `4,017` rows) and `retriever.py` fusion logic untouched during baseline diagnosis**:
   - Rather than mutating DB chunks or retrieval weights without review, ran offline ablations (`fusion_ablation_ci.json`) on full pre-truncation `EvalTrace.candidates` to isolate the exact FTS/fusion degradation root cause.

---

## 2. Unit & Contract Tests + Dataset Validation

- **Command:** `./venv/bin/python -m unittest discover -s backend/tests -v > backend/evals/reports/unittest_run.log 2>&1`
  - **Result:** **51/51 tests passed** in `0.056s` (`OK`, zero skips).
  - **Log:** `backend/evals/reports/unittest_run.log`
- **Command:** `./venv/bin/python backend/evals/build_starter_dataset.py --validate`
  - **Result:** `valid: true`, `total_queries: 42` (`ci_regression: 28`, `heldout_calibration: 14`; `7` per stratum across all 6 strata), `live_db_row_count: 4017`, `max_unigram_jaccard: 0.1466` (`<= 0.40`), `max_rouge1_recall: 0.1724` (`<= 0.40`), `error_count: 0`.

---

## 3. Gate 1 Retrieval Evaluation (`run_retrieval_eval`)

- **Command:** `set -a; source backend/.env; set +a; ./venv/bin/python -m backend.evals.runners.run_retrieval_eval --split ci_regression --save-traces backend/evals/reports/retrieval_traces_ci.jsonl --output backend/evals/reports/retrieval_eval_ci.json`
- **Gate 1 Verdict:** **`PASSED`** (`rewrite_fallback=0`, `rerank_fallback=0`, `vector_error_queries=0`, `fts_error_queries=0`)
- **Latency (`retrieval_plus_rerank_ms`, `n=28`):** `mean=11,355.4 ms`, `p50=9,181.8 ms`, `p95=18,057.4 ms`, `p99=19,364.8 ms`, `max=19,529.4 ms`

| Stage | Cutoff | P@k (strict) | P@k (lenient) | Recall@k | HitRate@k | MRR@k | MAP@k | NDCG@k | HardNegSupp@5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vector_only` | `@5` | 0.2462 | 0.3538 | 0.8462 | 1.0000 | 0.7962 | 0.6929 | 0.7518 | 0.6111 |
| `vector_only` | `@20` | 0.0769 | 0.1558 | 1.0000 | 1.0000 | 0.7962 | 0.7336 | 0.7972 | — |
| `fts_only` | `@5` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — |
| `fts_only` | `@20` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — |
| `fusion` | `@5` | 0.1769 | 0.2308 | 0.5962 | 0.6923 | 0.5833 | 0.5064 | 0.5470 | 0.6250 |
| `fusion` | `@20` | 0.0769 | 0.1500 | 1.0000 | 1.0000 | 0.6277 | 0.5799 | 0.6748 | — |
| `bge` (post-rerank) | `@1` | 0.5385 | 0.5385 | 0.4038 | 0.5385 | 0.5385 | 0.5385 | 0.5165 | — |
| `bge` (post-rerank) | `@3` | 0.3846 | 0.4487 | 0.8077 | 0.9615 | 0.7436 | 0.6410 | 0.6899 | — |
| `bge` (post-rerank) | `@5` | **0.2538** | **0.3385** | **0.8654** | **1.0000** | **0.7513** | **0.6622** | **0.7044** | **0.9375** |

- **RecallRetention@5/20 (`BGE`):** `0.8654` (vs `0.5962` for pre-rerank `fusion`).
- **Root-Cause Diagnosis (`fts_only = 0.000`):**
  1. `websearch_to_tsquery('english', $1)` ANDs all non-stopword terms of long natural-language queries, returning `0` rows on 17/28 queries.
  2. On the 11/28 queries with FTS matches, FTS returned the 5 multi-megabyte container chunks (`3511_Part_VIII__Appendixes.json` 6.14 MB, `3220_Part_VII__Internals.json` 5.34 MB, `3121_PostgreSQL_Server_Applications.json` 5.21 MB, `2952_PostgreSQL_Client_Applications.json` 4.83 MB, `1723_SQL_Commands.json` 3.82 MB), which min-max norm scaled to `fts_score = 1.0` and `0.4v + 0.6f` promoted into `fusion` top-5.

---

## 4. Offline Fusion Ablation (`fusion_ablation_ci.json`)

Replayed over `eval_trace.candidates` in `retrieval_traces_ci.jsonl` (zero DB/Ollama calls):

| Strategy | P@5 (strict) | Recall@5 | MRR@5 | NDCG@5 | Recall@20 | NDCG@20 |
|---|---:|---:|---:|---:|---:|---:|
| `dense_only` (`1.0v + 0.0f`) | **0.2462** | **0.8462** | **0.7962** | **0.7518** | **1.0000** | **0.7972** |
| `fts_only` (`0.0v + 1.0f`) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `minmax_50_50` | 0.1846 | 0.6346 | 0.6026 | 0.5713 | 1.0000 | 0.6862 |
| `minmax_intent` (current `retriever.py`) | 0.1769 | 0.5962 | 0.5833 | 0.5470 | 1.0000 | 0.6748 |
| `wrrf_intent_k60` | 0.1769 | 0.5962 | 0.5577 | 0.5278 | 0.9615 | 0.6381 |
| `wrrf_70_30_k60` | **0.2462** | **0.8462** | 0.7705 | 0.7325 | **1.0000** | 0.7780 |

---

## 5. Paired Reranker Comparison (`run_compare_eval`)

- **Command:** `set -a; source backend/.env; set +a; ./venv/bin/python -m backend.evals.runners.run_compare_eval --split ci_regression --save-traces backend/evals/reports/compare_traces_ci.jsonl --output backend/evals/reports/compare_eval_ci.json`
- **BGE vs Fusion Lift (`n_ans=26`, `n_clusters=23`):**
  - `Recall@5`: `0.5962 -> 0.8654` (`delta = +0.2692`, 95% CI `[+0.0870, +0.4423]`, Fisher `p = 0.0183`)
  - `MRR@5`: `0.5833 -> 0.7513` (`delta = +0.1679`, 95% CI `[-0.0507, +0.3680]`, Fisher `p = 0.1548`)
  - `NDCG@5`: `0.5470 -> 0.7044` (`delta = +0.1574`, 95% CI `[-0.0291, +0.3405]`, Fisher `p = 0.1350`)
  - `BGE latency`: `mean=9,198.1 ms`, `p50=6,279.0 ms`, `p95=12,843.3 ms`, `errors=0/28`.
- **Jev (`jev-1.13-free`) Status:**
  - `jev_errors = 28/28` (`HTTPStatusError: 401 Unauthorized` from `https://opencode.ai/zen/v1/systemone` with current `JEV_API_KEY`), so all 28 Jev branches cleanly triggered `fusion_fallback` (`jev_lift_over_fusion = 0.0`, `calls = 0`, `latency p50 = 675.5 ms`).
  - **Action needed:** Refresh `JEV_API_KEY` / `~/.local/share/opencode/auth.json` before re-running `run_compare_eval` for live Jev scoring.

---

## 6. Query Rewriter 3-Arm Evaluation (`run_rewriter_eval`)

- **Command:** `set -a; source backend/.env; set +a; ./venv/bin/python -m backend.evals.runners.run_rewriter_eval --split ci_regression --save-traces backend/evals/reports/rewriter_traces_ci.jsonl --output backend/evals/reports/rewriter_eval_ci.json`
- **Counts:** `28` queries (`26` answerable, `0` rewrite fallbacks).

| Arm | Recall@5 | MRR@5 | NDCG@5 | Recall@20 | NDCG@20 |
|---|---:|---:|---:|---:|---:|
| **Arm 0** (Raw query, `conceptual` `0.7v+0.3f`) | **0.7308** | **0.7256** | **0.6698** | **0.9615** | **0.7351** |
| **Arm 1** (Single `rewritten_query`, intent weights) | 0.5962 | 0.5827 | 0.4911 | 0.9615 | 0.5675 |
| **Arm 2** (Multi-query `search_queries`, intent weights) | 0.5385 | 0.4449 | 0.4285 | 0.9038 | 0.5404 |

- **Paired Significance (`Arm 2` vs `Arm 0`):** `NDCG@5 delta = -0.2413` (`p = 0.0019`, BH-FDR `0.0057`, significant); `MRR@5 delta = -0.2808` (`p = 0.0041`, BH-FDR `0.0061`, significant).
- **Subquery Marginal Attribution:**
  - `subquery_0`: `+23.179` candidates / `+1.393` unique relevant groups
  - `subquery_1`: `+12.929` candidates / `+0.036` unique relevant groups
  - `subquery_2`: `+7.857` candidates / **`0.000`** unique relevant groups (`avg_union_candidate_growth_arm2_minus_arm0 = +20.786`).
- **Rewrite Quality & Drift:**
  - `intent_classification`: `accuracy = 0.6429`, `macro_f1 = 0.6045`
  - `constraint_retention_mean = 0.8442`
  - `standalone_cosine_mean = 0.8917` (3 drift alerts `< 0.85`: `pg18-sql-003` `0.7569`, `pg18-sql-005` `0.7860`, `pg18-mhop-004` `0.8412`)
  - `multiturn_coreference_cosine_mean = 0.9250` (strong Stratum 5 coreference resolution).

---

## 7. Gate 2 End-to-End Evaluation (`run_e2e_eval --skip-judge`)

| Metric | Baseline (`e2e_eval_ci.json`) | Post-Fix (`e2e_eval_ci_postfix.json`) |
|---|---:|---:|
| `rewrite / rerank / gen fallbacks` | `0 / 0 / 0` | `0 / 0 / 0` |
| `generation_parse_errors` | `0` | `0` |
| Retrieval `P@1` | 0.6538 | **0.6923** |
| Retrieval `Recall@5` | 0.8269 | **0.9038** |
| Retrieval `HitRate@5` | 0.9615 | **1.0000** |
| Retrieval `MRR@5` | 0.7853 | **0.8218** |
| Retrieval `MAP@5` | 0.6644 | **0.7205** |
| Retrieval `NDCG@5` | 0.7059 | **0.7223** |
| `HardNegSuppression@5` | 0.9091 | **0.9167** |
| `required_entity_coverage_mean` | 0.8655 | **0.8851** |
| `deterministic_groundedness_mean` | 0.8988 | **0.9702** |
| Raw syntax `is_valid` (all 28 outputs) | 17/28 (9 `"None"`, 2 CLI, 1 `RETURNING RETURNING`) | **28/28 (100% valid / cleanly empty)** |
| `stratum2_sql_valid_rate` (`expect_sql=True`) | **1.0000** | 0.6000 (2 conceptual SQL queries got `sql=""`) |
| `stratum6_compliance_rate` (`refuse` / `clarify`) | 0.2000 (`0.50` / `0.00`) | 0.2000 (`0.50` / `0.00`) |
| `generation_ms` (`p50` / `p95`) | 1,962.8 / 3,372.2 ms | 2,457.2 / 8,697.8 ms |
| `total_ms` (`p50` / `p95`) | 26,015.2 / 30,764.5 ms | 23,036.7 / 27,268.3 ms |
| Generator tokens (`in` / `out`) | 77,805 / 4,922 | 83,072 / 4,590 |

### Key E2E Observations & Remaining Action Items
1. **Live PG 18.6 `PREPARE` caught a real LLM SQL bug in baseline**: On `pg18-turn-005`, Gemini emitted `... RETURNING RETURNING WITH (OLD AS o, NEW AS n) ...`, caught by `PG18 42601: syntax error at or near "RETURNING"`.
2. **Post-fix `generator.py` prompt trade-off**: Normalizing `None`/`null`/`N/A` -> `""` eliminated all `"None"` and CLI `sql` outputs (`28/28` valid syntax/empty, groundedness `0.9702`), but the added prompt wording made Gemini return `sql=""` on `pg18-sql-001` and `pg18-sql-002` (where `reference_answer.sql` is non-empty). Refine the prompt rule to ask for SQL examples whenever SQL syntax is queried, keeping `_coerce_text_field` normalization.
3. **Stratum 6 deterministic check strictness**:
   - `pg18-trap-004` (`MySQL InnoDB` OOD) properly explained InnoDB doesn't exist in PostgreSQL and set `sql=""` post-fix, but missed `sql_validator.py`'s explicit refusal marker regex (`"cannot answer"` / `"out of scope"`).
   - `pg18-trap-001/002/003` (`clarify_pg18_change`) failed `routing.compliant` mainly because `sql_validator.py` requires **every** string in `required_entities` (e.g., `--data-checksums` or `CREATE STATISTICS`) even when the LLM gave the right PG18 explanation.
4. **Priority Next Fixes for Retrieval & Gate 2**:
   - Filter or split the 5 giant container chunks (`>100k` chars) in `pg_docs_topicwise` (or exclude `char_len > 100000` in FTS / use `ts_rank_cd(..., 32)` + `OR`-style/phrase FTS instead of raw 15-word `AND` `websearch_to_tsquery`), and switch fusion from `_min_max_norm` to `wRRF (0.7v + 0.3f)` (`NDCG@5` `+0.185` over current fusion).
   - Refresh `JEV_API_KEY` for live `run_compare_eval` and configure `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `EVAL_JUDGE_API_KEY` to run calibrated cross-family Gate 2 judging.

---

## 8. Artifact & Log Inventory (`backend/evals/reports/`)

- [EVAL_RUN_LOG.md](EVAL_RUN_LOG.md) — This consolidated run & decision log
- [unittest_run.log](unittest_run.log) — `51/51` unit & API contract tests
- [retrieval_eval_ci.json](retrieval_eval_ci.json) & [retrieval_traces_ci.jsonl](retrieval_traces_ci.jsonl) — Gate 1 live retrieval report & traces
- [fusion_ablation_ci.json](fusion_ablation_ci.json) — Offline fusion & wRRF ablation replay
- [compare_eval_ci.json](compare_eval_ci.json) & [compare_traces_ci.jsonl](compare_traces_ci.jsonl) — Paired BGE vs Jev compare report & traces
- [rewriter_eval_ci.json](rewriter_eval_ci.json) & [rewriter_traces_ci.jsonl](rewriter_traces_ci.jsonl) — QueryRewriter 3-arm ablation report & traces
- [e2e_eval_ci.json](e2e_eval_ci.json) & [e2e_traces_ci.jsonl](e2e_traces_ci.jsonl) — Baseline Gate 2 E2E report & traces
- [e2e_eval_ci_postfix.json](e2e_eval_ci_postfix.json) & [e2e_traces_ci_postfix.jsonl](e2e_traces_ci_postfix.jsonl) — Post-fix Gate 2 E2E report & traces
