# PostgreSQL 18 RAG Evaluation Suite

Stage-isolated and end-to-end evaluation toolkit for the PostgreSQL 18 Documentation RAG pipeline (`backend/app/`).

## Components

- `config.py`: Paths (`corpus_manifest.json`, `golden_v1.jsonl`, `calibration_human_100.jsonl`, `reports/`) and Gate 1/2 thresholds (`RERANKER_TIMEOUT_S >= 30.0`, bootstrap resamples, leakage bounds, judge calibration kappa gates).
- `corpus_audit.py`: Read-only audit of live `rag_db_qwen3.pg_docs_topicwise` + `chunks_final/` parity and frozen `corpus_manifest.json` exporter.
- `matching.py`: Canonical PG18 section parser, TOC breadcrumb stack matcher, OR/AND `RelevantGroup` matching, mega-chunk parent-promotion guard, and fixed-rank group deduplication.
- `retrieval_metrics.py`: `Precision@k` (`strict_penalize_dup` & `lenient_p`), `Recall@k`, `HitRate@k`, `MRR@k`, `MAP@k`, `NDCG@k`, `RecallRetention@5/20`, `HardNegSuppression@5`, Kendall's tau, and Jaccard `overlap@k`.
- `sql_validator.py`: Deterministic SQL syntax validation (`pglast` -> `sqlglot` -> read-only PG 18.6 `PREPARE` in a rolled-back tx -> offline structural fallback), AST/identifier extraction, `required_entities` groundedness against `rendered_context`, and Stratum 6 `refuse` vs `clarify_pg18_change` routing check.
- `stats.py`: 95% paired cluster bootstrap CIs (clustered by `session_group_id`), Fisher paired randomization tests, McNemar tests, and Benjamini-Hochberg FDR correction.
- `judge.py`: Cross-family (non-Gemini enforced) LLM judge with `temperature=0.0`, 5 atomic binary criteria + quote evidence, pairwise `(A,B)/(B,A)` position swapping (`TIE` on flip), per-criterion Cohen's kappa calibration, and optional RAGAS/DeepEval adapters (`eval_trace.rendered_context`).
- `leakage_check.py`: Automated lexical Jaccard/ROUGE-1 (`<= 0.40`), verbatim heading/5-token span, embedding cosine (`<= 0.88`), and split/prompt isolation checks.

## Running Evaluations

Run all commands from the repository root using `./venv/bin/python`:

### 1. Corpus Audit & Manifest Export (Read-Only)
```bash
./venv/bin/python -m backend.evals.corpus_audit
```

### 2. Retrieval Evaluation (CI Gate 1)
Live evaluation using `resolved_query` (deterministic, zero Gemini calls) and saving traces for offline CI replay:
```bash
./venv/bin/python -m backend.evals.runners.run_retrieval_eval \
  --split ci_regression \
  --save-traces backend/evals/reports/retrieval_traces.jsonl
```
Offline replay against a saved baseline (zero DB/Ollama calls, fails if Gate 1 regresses):
```bash
./venv/bin/python -m backend.evals.runners.run_retrieval_eval \
  --split ci_regression \
  --offline-traces backend/evals/reports/retrieval_traces.jsonl \
  --baseline backend/evals/reports/retrieval_baseline.json \
  --fail-on-gate
```

### 3. Paired BGE vs Jev Reranker Comparison
Requires `JEV_API_KEY` / `OPENCODE_API_KEY` (or `~/.local/share/opencode/auth.json`) for live runs; gracefully skips if unconfigured. Supports `--offline-traces` replay:
```bash
./venv/bin/python -m backend.evals.runners.run_compare_eval \
  --split ci_regression \
  --candidate-k 20 --top-k 5
```

### 4. Query Rewriter Ablation (Arm 0 Raw vs Arm 1 Rewritten vs Arm 2 Multi-Query)
```bash
./venv/bin/python -m backend.evals.runners.run_rewriter_eval \
  --split ci_regression \
  --save-traces backend/evals/reports/rewriter_traces.jsonl
```

### 5. End-to-End Evaluation (Nightly / Release Gate 2)
Configure a non-Gemini judge (`EVAL_JUDGE_PROVIDER`, `EVAL_JUDGE_MODEL`, and `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `EVAL_JUDGE_API_KEY`) or pass `--skip-judge` for deterministic SQL + Stratum 6 + retrieval checks:
```bash
./venv/bin/python -m backend.evals.runners.run_e2e_eval \
  --split ci_regression \
  --calibration-file backend/evals/datasets/calibration_human_100.jsonl \
  --fail-on-gate
```

### 6. Unit & Contract Tests (CI Gate 1)
```bash
./venv/bin/python -m unittest discover -s backend/tests -v
```
