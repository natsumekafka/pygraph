"""Evaluation metrics, IR-standard span matching, and paired statistical tests (Module 7)."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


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
    """Ground-truth benchmark item with verified gold evidence spans."""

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
    """Return True if *retrieved* accurately matches *gold* without enclosing-class inflation.

    Match criteria (matching normalized `file_path` and `cell_index`):
    1. Line IoU >= 0.35 (exact/near-exact symbol match), OR
    2. Retrieved chunk is a valid sub-slice inside gold (`ret_cov >= 0.80` and `gold_cov >= 0.20`), OR
    3. Retrieved chunk covers >= 80% of gold and is not grossly wider than gold
       (`ret_len <= max(3 * gold_len, gold_len + 15)`), preventing a 100-line enclosing
       `ClassEntity` chunk from automatically claiming credit for every small `Method` inside it.
    """
    if _norm_path(retrieved.file_path) != _norm_path(gold.file):
        return False
    if gold.cell_index is not None and retrieved.cell_index != gold.cell_index:
        return False

    ov_start = max(retrieved.start_line, gold.start_line)
    ov_end = min(retrieved.end_line, gold.end_line)
    if ov_start > ov_end:
        return False

    overlap = ov_end - ov_start + 1
    ret_len = max(1, retrieved.end_line - retrieved.start_line + 1)
    gold_len = max(1, gold.end_line - gold.start_line + 1)
    union = ret_len + gold_len - overlap

    iou = overlap / union
    if iou >= 0.35:
        return True

    ret_cov = overlap / ret_len
    gold_cov = overlap / gold_len
    if ret_cov >= 0.80 and gold_cov >= 0.20:
        return True
    if gold_cov >= 0.80 and ret_len <= max(gold_len * 3, gold_len + 15):
        return True
    return False


def compute_retrieval_metrics(
    retrieved: Sequence[RetrievedSpan],
    gold_evidence: Sequence[GoldEvidenceSpan],
) -> dict[str, float]:
    """
    Compute standard IR retrieval metrics against gold source spans.

    Definition (constant across B1, B2, B3, B4, P1, and ablations):
    - **Recall@k**: fraction of unique gold spans matched by the top-k retrieved items.
    - **Precision@5**: fraction of top-5 ranks (`relevant_in_5 / 5`) that match a gold span.
    - **F1@5**: harmonic mean of Precision@5 and Recall@5.
    - **MRR**: reciprocal rank (`1 / rank`) of the first relevant retrieved item.
    - **nDCG@5**: binary-relevance nDCG at k=5 with strict 1-to-1 gold credit per rank,
      guaranteeing `nDCG@5 in [0, 1]` and `1.0` for optimal ranking.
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
    precision_5 = relevant_in_5 / 5.0
    f1_5 = (
        (2.0 * precision_5 * recall_5) / (precision_5 + recall_5)
        if (precision_5 + recall_5) > 0
        else 0.0
    )
    mrr = (1.0 / first_rel_rank) if first_rel_rank > 0 else 0.0

    # Strict 1-to-1 nDCG@5: each rank claims at most one uncredited gold span
    dcg = 0.0
    credited: set[int] = set()
    for rank, item in enumerate(retrieved[:5], 1):
        new_hits = [idx for idx in _matched_gold_indices(item) if idx not in credited]
        if new_hits:
            dcg += 1.0 / math.log2(rank + 1)
            credited.add(new_hits[0])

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


def paired_significance_test(
    baseline_scores: Sequence[float],
    proposed_scores: Sequence[float],
    *,
    n_bootstrap: int = 2000,
    n_permutations: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """
    Non-parametric paired statistical comparison (`proposed - baseline`) using NumPy.

    Computes:
    - `mean_diff`: mean paired improvement (`proposed - baseline`).
    - `ci95_low`, `ci95_high`: paired bootstrap 95% confidence interval.
    - `p_value`: two-sided paired sign-flip permutation test p-value (Smucker et al., CIKM 2007).
    """
    x = np.asarray(baseline_scores, dtype=np.float64)
    y = np.asarray(proposed_scores, dtype=np.float64)
    if x.shape != y.shape or x.size == 0:
        return {
            "n_pairs": 0.0,
            "mean_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "p_value": 1.0,
        }

    diffs = y - x
    n = diffs.size
    obs_diff = float(np.mean(diffs))
    rng = np.random.default_rng(seed)

    # 1. Paired Bootstrap 95% CI
    boot_indices = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = diffs[boot_indices].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    # 2. Two-sided Paired Sign-Flip Permutation Test
    if np.all(diffs == 0.0):
        p_val = 1.0
    else:
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, n))
        perm_means = np.abs((signs * diffs).mean(axis=1))
        exceed = int(np.sum(perm_means >= abs(obs_diff) - 1e-12))
        p_val = (exceed + 1.0) / (n_permutations + 1.0)

    return {
        "n_pairs": float(n),
        "mean_diff": round(obs_diff, 4),
        "ci95_low": round(float(ci_low), 4),
        "ci95_high": round(float(ci_high), 4),
        "p_value": round(float(p_val), 4),
    }


def _mean(vals: Sequence[float]) -> float:
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def aggregate_strategy_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate retrieval, efficiency, citation, abstention, and answer quality metrics."""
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

    # Citation, abstention & optional human/judge answer quality summary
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
        correctness_vals = [
            float(r["answer_correctness"])
            for r in gen_recs
            if r.get("answer_correctness") is not None
        ]
        faithfulness_vals = [
            float(r["faithfulness"])
            for r in gen_recs
            if r.get("faithfulness") is not None
        ]
        if correctness_vals:
            grounding["mean_answer_correctness"] = _mean(correctness_vals)
        if faithfulness_vals:
            grounding["mean_faithfulness"] = _mean(faithfulness_vals)

    return {
        "total_questions": len(records),
        "answerable_questions": len(answerable_recs),
        "retrieval": overall_ret,
        "efficiency": overall_eff,
        "by_query_type": by_query_type,
        "grounding": grounding,
    }
