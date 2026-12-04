"""Central configuration, paths, and gate thresholds for PG18 RAG evaluations."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

EVALS_DIR: Path = Path(__file__).resolve().parent
BACKEND_DIR: Path = EVALS_DIR.parent
REPO_ROOT: Path = BACKEND_DIR.parent

DATASETS_DIR: Path = EVALS_DIR / "datasets"
REPORTS_DIR: Path = EVALS_DIR / "reports"

CORPUS_MANIFEST_PATH: Path = DATASETS_DIR / "corpus_manifest.json"
GOLDEN_DATASET_PATH: Path = DATASETS_DIR / "golden_v1.jsonl"
CALIBRATION_DATASET_PATH: Path = DATASETS_DIR / "calibration_human_100.jsonl"
CHUNKS_FINAL_DIR: Path = REPO_ROOT / "chunks_final"


@dataclass(frozen=True)
class EvalConfig:
    """Immutable evaluation thresholds, seeds, and model identifiers."""

    # Corpus audit & length classification thresholds (eval_plan.md §1.1)
    expected_live_row_count: int = 4017
    mega_chunk_char_threshold: int = 100_000
    huge_chunk_char_threshold: int = 10_000
    micro_chunk_char_threshold: int = 50

    # Retrieval & reranker evaluation defaults (eval_plan.md §3.2, §6.3)
    default_candidate_k: int = 20
    default_top_k: int = 5
    reranker_timeout_s: float = float(os.getenv("EVAL_RERANKER_TIMEOUT_S", "30.0"))
    embedding_model: str = os.getenv("EVAL_EMBEDDING_MODEL", "qwen3-embedding:8b")

    # Cross-family judge configuration (eval_plan.md §4.5C)
    judge_model: str = os.getenv("EVAL_JUDGE_MODEL", "claude-sonnet-4-20250514")
    judge_temperature: float = 0.0
    judge_min_macro_kappa: float = 0.75
    judge_min_criterion_kappa: float = 0.70

    # Statistical rigor parameters (eval_plan.md §6.1)
    bootstrap_resamples: int = 5000
    bootstrap_seed: int = 42
    randomization_resamples: int = 10000
    fdr_q: float = 0.05
    mcnemar_exact_threshold: int = 25
    ci_alpha: float = 0.05

    # Automated leakage gates (eval_plan.md §5.3)
    leakage_max_unigram_jaccard: float = 0.40
    leakage_max_rouge1_recall: float = 0.40
    leakage_min_verbatim_heading_words: int = 4
    leakage_max_verbatim_body_tokens: int = 5
    leakage_max_embedding_cosine: float = 0.88


eval_config = EvalConfig()
