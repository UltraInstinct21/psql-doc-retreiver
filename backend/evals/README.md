# PostgreSQL 18 RAG Evaluation Suite

Stage-isolated and end-to-end evaluation toolkit for the PostgreSQL 18 Documentation RAG pipeline (`backend/app/`).

## Components

- `config.py`: Paths (`corpus_manifest.json`, `golden_v1.jsonl`, `calibration_human_100.jsonl`, `reports/`) and Gate 1/2 thresholds (`RERANKER_TIMEOUT_S >= 30.0`, bootstrap resamples, leakage bounds).
- `corpus_audit.py`: Read-only audit of live `rag_db_qwen3.pg_docs_topicwise` + `chunks_final/` parity and frozen `corpus_manifest.json` exporter.
- `matching.py`: Canonical PG18 section parser, TOC breadcrumb stack matcher, OR/AND `RelevantGroup` matching, mega-chunk parent-promotion guard, and fixed-rank group deduplication.
- `retrieval_metrics.py`: `Precision@k` (`strict_penalize_dup` & `lenient_p`), `Recall@k`, `HitRate@k`, `MRR@k`, `MAP@k`, `NDCG@k`, `RecallRetention@5/20`, `HardNegSuppression@5`, Kendall's tau, and Jaccard `overlap@k`.
- `sql_validator.py`: Deterministic SQL syntax validation (`pglast` -> `sqlglot` -> read-only PG 18.6 `PREPARE` in a rolled-back tx -> offline structural fallback), AST/identifier extraction, `required_entities` groundedness against `rendered_context`, and Stratum 6 `refuse` vs `clarify_pg18_change` routing check.
- `stats.py`: 95% paired cluster bootstrap CIs (clustered by `session_group_id`), Fisher paired randomization tests, McNemar tests, and Benjamini-Hochberg FDR correction.
- `ragas_eval.py` scores answers with Ragas and records per-query scores, means, coverage, and errors. Context-based metrics use the exact `eval_trace.rendered_context` shown to the generator.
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
Install the application and evaluation dependencies in the same environment.

```bash
./venv/bin/python -m pip install -r backend/requirements.txt -r backend/requirements-eval.txt
```

The runner scores Faithfulness by default. Set `EVAL_JUDGE_MODEL` to a non-Gemini evaluator model. Use `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` for hosted evaluators. Set `EVAL_JUDGE_PROVIDER` and `EVAL_JUDGE_BASE_URL` for a compatible endpoint, and `EVAL_JUDGE_API_KEY` if it requires authentication.

For example, with a local Ollama chat model installed, replay the checked-in answers and score them against their saved contexts. Choose a model context window large enough for the full rendered documentation and the judging prompts.

```bash
./venv/bin/python -m backend.evals.runners.run_e2e_eval \
  --offline-traces backend/evals/reports/e2e_traces_ci_postfix.jsonl \
  --judge-provider openai --judge-base-url http://localhost:11434/v1 \
  --judge-model qwen2.5:3b --no-pg-fallback --fail-on-gate
```

Omit `--offline-traces` to generate fresh answers. Use `--ragas-metrics faithfulness context_recall factual_correctness` to score selected metrics. The existing `--run-ragas` flag requests all four metrics, including noise sensitivity. Each context is one rendered document block, so noise sensitivity is measured at block granularity. For a run without retrieval, use `--ragas-metrics factual_correctness`. Use `--skip-ragas` (alias `--skip-judge`) for deterministic checks only.

The JSON report records the evaluator model and provider, valid counts, per-query scores and errors under `ragas`. A missing trace or incomplete metric run returns a nonzero exit code. With `--fail-on-gate`, the runner also fails for mean Faithfulness below 0.90 or a failed deterministic gate. The Faithfulness threshold carries forward the earlier grounding target and needs calibration against human judgments. The old binary judge, pairwise judgments, and `--calibration-file` belonged to a different rubric. Historical reports retain their original schema.

### 6. Unit & Contract Tests (CI Gate 1)
```bash
./venv/bin/python -m unittest discover -s backend/tests -v
```
