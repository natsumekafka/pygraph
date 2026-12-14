"""Evaluation metrics for retrieval, efficiency, citation validity, and abstention (SKILL.md §12)."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GoldEvidenceSpan:
    """A manually verified gold source span (Python file or Jupyter notebook cell)."""

    file: str
    start_line: int
    end_line: int
    cell_index: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoldEvidenceSpan:
        return cls(
            file=str(data["file"]).replace("\\", "/"),
            start_line=int(data["start_line"]),
            end_line=int(data["end_line"]),
            cell_index=data.get("cell_index"),
        )


@dataclass(frozen=True)
class RetrievedSpan:
    """Minimal projection of a retrieved EvidenceChunk for deterministic metric computation."""

    chunk_id: str
    entity_id: str
    file_path: str
    start_line: int
    end_line: int
    cell_index: int | None = None
    qualified_name: str = ""
    score: float = 0.0
    hop_distance: int = 0


@dataclass
class BenchmarkQuestion:
    """Ground-truth benchmark item following SKILL.md §11.3."""

    id: str
    repository: str
    split: str
    question: str
    language: str
    query_type: str
    expected_answer: str
    relevant_files: list[str] = field(default_factory=list)
    relevant_symbols: list[str] = field(default_factory=list)
    evidence: list[GoldEvidenceSpan] = field(default_factory=list)
    is_in_domain: bool = True
    answerable: bool = True
    expected_abstention: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkQuestion:
        return cls(
            id=str(data["id"]),
            repository=str(data["repository"]),
            split=str(data.get("split", "dev")),
            question=str(data["question"]),
            language=str(data.get("language", "en")),
            query_type=str(data["query_type"]),
            expected_answer=str(data.get("expected_answer", "")),
            relevant_files=[str(f).replace("\\", "/") for f in data.get("relevant_files", [])],
            relevant_symbols=[str(s) for s in data.get("relevant_symbols", [])],
            evidence=[GoldEvidenceSpan.from_dict(e) for e in data.get("evidence", [])],
            is_in_domain=bool(data.get("is_in_domain", True)),
            answerable=bool(data.get("answerable", True)),
            expected_abstention=data.get("expected_abstention"),
        )


def _norm_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def span_matches_gold(retrieved: RetrievedSpan, gold: GoldEvidenceSpan) -> bool:
    """Return True if *retrieved* matches *gold* by file path, cell index, and line overlap."""
    if _norm_path(retrieved.file_path) != _norm_path(gold.file):
        return False
    if gold.cell_index is not None and retrieved.cell_index != gold.cell_index:
        return False
    return retrieved.start_line <= gold.end_line and retrieved.end_line >= gold.start_line


def compute_retrieval_metrics(
    retrieved: Sequence[RetrievedSpan],
    gold_evidence: Sequence[GoldEvidenceSpan],
) -> dict[str, float]:
    """
    Compute standard IR retrieval metrics against gold source spans.

    Definition (constant across B0, B1, B2, P1, and ablations):
    - A retrieved item is *relevant* if it overlaps at least one gold span
      (matching normalized file_path, notebook cell_index, and line range).
    - **Recall@k**: fraction of unique gold spans covered by the top-k retrieved items.
    - **Precision@5**: fraction of top-5 retrieved items that match at least one gold span.
    - **F1@5**: harmonic mean of Precision@5 and Recall@5.
    - **MRR**: reciprocal rank (`1 / rank`) of the first relevant retrieved item.
    - **nDCG@5**: binary-relevance normalized Discounted Cumulative Gain at k=5,
      counting each unique gold span at most once (prevents subchunk inflation).
    """
    n_gold = len(gold_evidence)
    if n_gold == 0:
        return {
            "recall@5": 0.0,
            "recall@10": 0.0,
            "precision@5": 0.0,
            "f1@5": 0.0,
            "mrr": 0.0,
            "ndcg@5": 0.0,
        }

    def _matched_gold_indices(item: RetrievedSpan) -> list[int]:
        return [idx for idx, g in enumerate(gold_evidence) if span_matches_gold(item, g)]

    # Recall@5 and Recall@10 (unique gold spans covered)
    covered_5: set[int] = set()
    covered_10: set[int] = set()
    relevant_in_5 = 0
    first_rel_rank = 0

    for rank, item in enumerate(retrieved, 1):
        hits = _matched_gold_indices(item)
        if hits:
            if first_rel_rank == 0:
                first_rel_rank = rank
            if rank <= 5:
                relevant_in_5 += 1
                covered_5.update(hits)
            if rank <= 10:
                covered_10.update(hits)

    recall_5 = len(covered_5) / n_gold
    recall_10 = len(covered_10) / n_gold
    top5_denom = min(5, len(retrieved))
    precision_5 = (relevant_in_5 / top5_denom) if top5_denom > 0 else 0.0
    f1_5 = (
        (2.0 * precision_5 * recall_5) / (precision_5 + recall_5)
        if (precision_5 + recall_5) > 0
        else 0.0
    )
    mrr = (1.0 / first_rel_rank) if first_rel_rank > 0 else 0.0

    # nDCG@5 (each unique gold span gains credit once at its earliest rank)
    dcg = 0.0
    credited: set[int] = set()
    for rank, item in enumerate(retrieved[:5], 1):
        new_hits = [idx for idx in _matched_gold_indices(item) if idx not in credited]
        if new_hits:
            dcg += 1.0 / math.log2(rank + 1)
            credited.update(new_hits)

    ideal_hits = min(5, n_gold)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    ndcg_5 = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "recall@5": round(recall_5, 4),
        "recall@10": round(recall_10, 4),
        "precision@5": round(precision_5, 4),
        "f1@5": round(f1_5, 4),
        "mrr": round(mrr, 4),
        "ndcg@5": round(ndcg_5, 4),
    }


def compute_abstention_metrics(
    records: Sequence[dict[str, Any]],
) -> dict[str, float]:
    """
    Compute abstention precision, recall, and F1 across all evaluated questions.

    Positive class = question SHOULD abstain (`answerable == False`) and
    system DID abstain (`answer_category != "ANSWERED"`).
    """
    tp = fp = fn = tn = 0
    for rec in records:
        cat = rec.get("answer_category")
        if cat is None:
            continue
        should_abstain = not bool(rec.get("answerable", True))
        did_abstain = str(cat) != "ANSWERED"
        if should_abstain and did_abstain:
            tp += 1
        elif not should_abstain and did_abstain:
            fp += 1
        elif should_abstain and not did_abstain:
            fn += 1
        else:
            tn += 1

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec_val) / (prec + rec_val) if (prec + rec_val) > 0 else 0.0
    return {
        "abstention_precision": round(prec, 4),
        "abstention_recall": round(rec_val, 4),
        "abstention_f1": round(f1, 4),
        "abstention_tp": float(tp),
        "abstention_fp": float(fp),
        "abstention_fn": float(fn),
        "abstention_tn": float(tn),
    }


def _mean(vals: Sequence[float]) -> float:
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def aggregate_strategy_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate retrieval, efficiency, citation, and abstention metrics for one strategy."""
    answerable_recs = [r for r in records if r.get("answerable", True)]

    retrieval_keys = ("recall@5", "recall@10", "precision@5", "f1@5", "mrr", "ndcg@5")
    eff_keys = (
        "retrieval_latency_ms",
        "end_to_end_latency_ms",
        "nodes_visited",
        "edges_traversed",
        "chunks_sent",
        "context_tokens",
    )

    overall_ret = {
        k: _mean([float(r["retrieval_metrics"][k]) for r in answerable_recs])
        for k in retrieval_keys
    }
    overall_eff = {
        k: _mean([float(r["efficiency"][k]) for r in records])
        for k in eff_keys
    }

    # Group retrieval metrics by query_type
    by_qtype_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in answerable_recs:
        by_qtype_raw[str(r["query_type"])].append(r)

    by_query_type: dict[str, dict[str, Any]] = {}
    for qtype, group in sorted(by_qtype_raw.items()):
        by_query_type[qtype] = {
            "count": len(group),
            **{
                k: _mean([float(r["retrieval_metrics"][k]) for r in group])
                for k in retrieval_keys
            },
            "nodes_visited": _mean([float(r["efficiency"]["nodes_visited"]) for r in group]),
            "edges_traversed": _mean([float(r["efficiency"]["edges_traversed"]) for r in group]),
        }

    # Citation & abstention summary (when generation was executed)
    gen_recs = [r for r in records if r.get("answer_category") is not None]
    grounding: dict[str, float] = {}
    if gen_recs:
        answered_recs = [r for r in gen_recs if r.get("answer_category") == "ANSWERED"]
        cited_recs = [r for r in answered_recs if int(r.get("citations_total", 0)) > 0]
        total_valid_cites = sum(int(r.get("citations_valid", 0)) for r in answered_recs)
        total_cites = sum(int(r.get("citations_total", 0)) for r in answered_recs)
        grounding = {
            "answered_count": float(len(answered_recs)),
            "citation_validity_rate": round(total_valid_cites / total_cites, 4)
            if total_cites > 0
            else 0.0,
            "citation_coverage": round(len(cited_recs) / len(answered_recs), 4)
            if answered_recs
            else 0.0,
            **compute_abstention_metrics(gen_recs),
        }

    return {
        "total_questions": len(records),
        "answerable_questions": len(answerable_recs),
        "retrieval": overall_ret,
        "efficiency": overall_eff,
        "by_query_type": by_query_type,
        "grounding": grounding,
    }
