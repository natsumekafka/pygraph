"""Unit tests for Phase 6 evaluation metrics and dataset schema."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.metrics import (
    BenchmarkQuestion,
    GoldEvidenceSpan,
    RetrievedSpan,
    aggregate_strategy_records,
    compute_abstention_metrics,
    compute_retrieval_metrics,
    span_matches_gold,
)


def test_span_matching_handles_windows_paths_and_notebook_cells():
    gold_py = GoldEvidenceSpan(file="mingpt/trainer.py", start_line=61, end_line=109)
    ret_py = RetrievedSpan(
        chunk_id="c1",
        entity_id="e1",
        file_path=r"mingpt\trainer.py",
        start_line=70,
        end_line=80,
    )
    assert span_matches_gold(ret_py, gold_py)

    gold_nb = GoldEvidenceSpan(file="demo.ipynb", start_line=1, end_line=6, cell_index=6)
    ret_nb_ok = RetrievedSpan(
        chunk_id="c2",
        entity_id="e2",
        file_path="demo.ipynb",
        start_line=1,
        end_line=6,
        cell_index=6,
    )
    ret_nb_wrong_cell = RetrievedSpan(
        chunk_id="c3",
        entity_id="e3",
        file_path="demo.ipynb",
        start_line=1,
        end_line=6,
        cell_index=5,
    )
    assert span_matches_gold(ret_nb_ok, gold_nb)
    assert not span_matches_gold(ret_nb_wrong_cell, gold_nb)


def test_retrieval_metrics_deduplicate_gold_spans_and_compute_mrr_ndcg():
    gold = [
        GoldEvidenceSpan(file="a.py", start_line=10, end_line=30),
        GoldEvidenceSpan(file="b.py", start_line=1, end_line=20),
    ]
    # Rank 1: irrelevant; Rank 2 & 3: both match gold[0]; Rank 6: matches gold[1]
    retrieved = [
        RetrievedSpan("c0", "e0", "other.py", 1, 5),
        RetrievedSpan("c1", "e1", "a.py", 10, 20),
        RetrievedSpan("c2", "e2", "a.py", 21, 30),
        RetrievedSpan("c3", "e3", "x.py", 1, 5),
        RetrievedSpan("c4", "e4", "y.py", 1, 5),
        RetrievedSpan("c5", "e5", "b.py", 5, 15),
    ]
    m = compute_retrieval_metrics(retrieved, gold)
    assert m["recall@5"] == 0.5  # only gold[0] covered in top 5 (not inflated to 1.0!)
    assert m["recall@10"] == 1.0
    assert m["precision@5"] == 0.4  # 2 of top 5 match a gold span
    assert m["mrr"] == 0.5  # first relevant at rank 2
    assert 0.0 < m["ndcg@5"] < 1.0


def test_abstention_metrics_precision_recall_f1():
    records = [
        {"answerable": False, "answer_category": "OUT_OF_SCOPE"},  # TP
        {"answerable": False, "answer_category": "ANSWERED"},  # FN
        {"answerable": True, "answer_category": "INSUFFICIENT_EVIDENCE"},  # FP
        {"answerable": True, "answer_category": "ANSWERED"},  # TN
    ]
    m = compute_abstention_metrics(records)
    assert m["abstention_precision"] == 0.5
    assert m["abstention_recall"] == 0.5
    assert m["abstention_f1"] == 0.5


def test_mingpt_benchmark_dataset_valid_and_split_ratio():
    ds_path = Path("evaluation/datasets/mingpt_benchmark.json")
    raw = json.loads(ds_path.read_text(encoding="utf-8"))
    questions = [BenchmarkQuestion.from_dict(item) for item in raw["questions"]]
    assert len(questions) == 30
    ids = [q.id for q in questions]
    assert len(ids) == len(set(ids))
    dev_count = sum(1 for q in questions if q.split == "dev")
    test_count = sum(1 for q in questions if q.split == "test")
    assert dev_count == 18
    assert test_count == 12
    for q in questions:
        if q.answerable:
            assert len(q.evidence) >= 1
        else:
            assert q.expected_abstention in ("OUT_OF_SCOPE", "INSUFFICIENT_EVIDENCE")


def test_aggregate_strategy_records_groups_by_query_type():
    recs = [
        {
            "query_type": "CALLED_BY",
            "answerable": True,
            "retrieval_metrics": {
                "recall@5": 1.0,
                "recall@10": 1.0,
                "precision@5": 0.6,
                "f1@5": 0.75,
                "mrr": 1.0,
                "ndcg@5": 1.0,
            },
            "efficiency": {
                "retrieval_latency_ms": 12.0,
                "end_to_end_latency_ms": 12.0,
                "nodes_visited": 8,
                "edges_traversed": 6,
                "chunks_sent": 5,
                "context_tokens": 1500,
            },
        }
    ]
    agg = aggregate_strategy_records(recs)
    assert agg["retrieval"]["recall@5"] == 1.0
    assert "CALLED_BY" in agg["by_query_type"]
    assert agg["by_query_type"]["CALLED_BY"]["count"] == 1
