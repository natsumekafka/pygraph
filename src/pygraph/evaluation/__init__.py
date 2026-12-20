"""Evaluation package — retrieval/abstention metrics and automated experiment runner."""

from .metrics import (
    BenchmarkQuestion,
    GoldEvidenceSpan,
    RetrievedSpan,
    aggregate_strategy_records,
    compute_abstention_metrics,
    compute_retrieval_metrics,
    paired_significance_test,
    span_matches_gold,
)
from .runner import load_experiment_config, run_benchmark

__all__ = [
    "BenchmarkQuestion",
    "GoldEvidenceSpan",
    "RetrievedSpan",
    "aggregate_strategy_records",
    "compute_abstention_metrics",
    "compute_retrieval_metrics",
    "load_experiment_config",
    "paired_significance_test",
    "run_benchmark",
    "span_matches_gold",
]
