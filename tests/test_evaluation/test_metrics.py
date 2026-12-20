"""Unit tests for evaluation metrics and benchmark dataset schema."""

from __future__ import annotations

from pygraph.evaluation.metrics import (
    BenchmarkQuestion,
    GoldEvidenceSpan,
    RetrievedSpan,
    aggregate_strategy_records,
    compute_abstention_metrics,
    compute_retrieval_metrics,
    paired_significance_test,
    span_matches_gold,
)
from pygraph.evaluation.runner import load_experiment_config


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


def test_benchmark_question_from_dict_parses_answerable_and_unanswerable():
    raw_items = [
        {
            "id": "q_ans_01",
            "repository": "minGPT",
            "split": "dev",
            "question": "Where is Trainer.run called?",
            "language": "en",
            "query_type": "CALLED_BY",
            "expected_answer": "Called in demo.ipynb#cell6.",
            "relevant_files": [r"demo.ipynb"],
            "relevant_symbols": ["Trainer.run"],
            "evidence": [
                {"file": r"demo.ipynb", "start_line": 1, "end_line": 6, "cell_index": 6}
            ],
            "is_in_domain": True,
            "answerable": True,
        },
        {
            "id": "q_ood_01",
            "repository": "minGPT",
            "split": "test",
            "question": "Unanswerable out-of-domain question?",
            "language": "en",
            "query_type": "OUT_OF_DOMAIN",
            "expected_answer": "Abstain.",
            "relevant_files": [],
            "relevant_symbols": [],
            "evidence": [],
            "is_in_domain": False,
            "answerable": False,
            "expected_abstention": "OUT_OF_SCOPE",
        },
    ]
    questions = [BenchmarkQuestion.from_dict(item) for item in raw_items]
    assert len(questions) == 2
    assert questions[0].answerable is True
    assert questions[0].evidence[0].cell_index == 6
    assert questions[1].answerable is False
    assert questions[1].expected_abstention == "OUT_OF_SCOPE"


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


def test_span_matches_gold_blocks_enclosing_class_from_eating_small_methods():
    """A 100-line Class chunk must NOT automatically satisfy small Method gold spans inside it."""
    small_method_gold = GoldEvidenceSpan(file="mingpt/trainer.py", start_line=51, end_line=55)
    whole_class_chunk = RetrievedSpan(
        chunk_id="c_cls",
        entity_id="minGPT::mingpt/trainer.py::Trainer",
        file_path="mingpt/trainer.py",
        start_line=11,
        end_line=109,
    )
    exact_method_chunk = RetrievedSpan(
        chunk_id="c_meth",
        entity_id="minGPT::mingpt/trainer.py::Trainer::add_callback",
        file_path="mingpt/trainer.py",
        start_line=51,
        end_line=55,
    )
    assert not span_matches_gold(whole_class_chunk, small_method_gold)
    assert span_matches_gold(exact_method_chunk, small_method_gold)


def test_precision_at_5_fixed_denominator_and_ndcg_achieves_one():
    gold = [
        GoldEvidenceSpan(file="a.py", start_line=1, end_line=10),
        GoldEvidenceSpan(file="b.py", start_line=1, end_line=10),
    ]
    # Only 1 chunk retrieved and it's relevant -> Precision@5 = 1/5 = 0.2 (not inflated to 1.0)
    m_one = compute_retrieval_metrics(
        [RetrievedSpan("c1", "e1", "a.py", 1, 10)],
        gold,
    )
    assert m_one["precision@5"] == 0.2
    assert m_one["recall@5"] == 0.5

    # Optimal ranking of both gold spans -> nDCG@5 must equal exactly 1.0
    m_opt = compute_retrieval_metrics(
        [
            RetrievedSpan("c1", "e1", "a.py", 1, 10),
            RetrievedSpan("c2", "e2", "b.py", 1, 10),
        ],
        gold,
    )
    assert m_opt["recall@5"] == 1.0
    assert m_opt["mrr"] == 1.0
    assert m_opt["ndcg@5"] == 1.0


def test_paired_significance_test_detects_clear_improvement_and_null_tie():
    base = [0.2, 0.3, 0.2, 0.4, 0.1, 0.3, 0.2, 0.3, 0.1, 0.2]
    prop = [0.9, 1.0, 0.8, 1.0, 0.9, 0.9, 1.0, 0.8, 0.9, 1.0]
    sig = paired_significance_test(base, prop, seed=42)
    assert sig["mean_diff"] > 0.5
    assert sig["ci95_low"] > 0.0
    assert sig["p_value"] < 0.01

    tie = paired_significance_test(base, base, seed=42)
    assert tie["mean_diff"] == 0.0
    assert tie["p_value"] == 1.0


def test_load_experiment_yaml_config():
    cfg = load_experiment_config("experiments/configs/baseline_experiment.yaml")
    assert cfg["retrieval"]["strategies"] == ["B1", "B2", "B3", "B4", "P1"]
    assert cfg["retrieval"]["context_token_budget"] == 4500
    assert cfg["generation"]["num_ctx"] == 8192
