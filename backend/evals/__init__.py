"""Evaluation library for the PostgreSQL 18 Documentation RAG pipeline."""

from backend.evals.config import (
    CALIBRATION_DATASET_PATH,
    CHUNKS_FINAL_DIR,
    CORPUS_MANIFEST_PATH,
    DATASETS_DIR,
    EVALS_DIR,
    GOLDEN_DATASET_PATH,
    REPORTS_DIR,
    EvalConfig,
    eval_config,
)

__all__ = [
    "CALIBRATION_DATASET_PATH",
    "CHUNKS_FINAL_DIR",
    "CORPUS_MANIFEST_PATH",
    "DATASETS_DIR",
    "EVALS_DIR",
    "GOLDEN_DATASET_PATH",
    "REPORTS_DIR",
    "EvalConfig",
    "eval_config",
]
