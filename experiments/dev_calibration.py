"""Dev-split-only Sensitivity Analysis (P1 hyperparameters) & Abstention Threshold Calibration.

Strictly operates on `split == "dev"` (n=80) to guarantee zero test-set leakage.

Outputs:
    - experiments/results/dev_sensitivity_grid.json
    - experiments/results/dev_abstention_calibration.json
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from loguru import logger

from pygraph.config import get_settings
from pygraph.evaluation.metrics import (
    BenchmarkQuestion,
    RetrievedSpan,
    compute_retrieval_metrics,
)
from pygraph.generation.answerer import (
    AbstentionConfig,
    AnswerCategory,
    evaluate_abstention_gate,
)
from pygraph.graph.storage import load_graph_cache
from pygraph.indexing.embedder import EmbeddingService
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.indexing.vector_store import VectorStore
from pygraph.retrieval.b1_vector_rag import VectorRetriever
from pygraph.retrieval.p1_relation_aware import RelationAwareGraphRetriever
from pygraph.retrieval.query_intent import QueryIntentClassifier

DATASET_PATH = Path("experiments/datasets/pygraph_benchmark_v1.json")
RESULTS_DIR = Path("experiments/results/dev")

WEIGHT_GRID = [0.50, 0.65, 0.80, 0.90]
DECAY_GRID = [0.25, 0.45, 0.65, 0.85]


def _to_spans(res: Any) -> list[RetrievedSpan]:
    return [
        RetrievedSpan(
            chunk_id=ev.chunk_id,
            entity_id=ev.entity_id,
            file_path=ev.file_path,
            start_line=ev.start_line,
            end_line=ev.end_line,
            cell_index=ev.cell_index,
            qualified_name=str(ev.chunk.metadata.get("qualified_name", "")),
            score=ev.score,
            hop_distance=ev.hop_distance,
        )
        for ev in res.evidence
    ]


async def main() -> None:
    logger.remove()
    cfg = get_settings()
    raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    dev_questions = [
        BenchmarkQuestion.from_dict(x)
        for x in raw["questions"]
        if x.get("split") == "dev"
    ]
    assert len(dev_questions) == 80, f"Expected 80 dev questions, got {len(dev_questions)}"
    answerable = [q for q in dev_questions if q.answerable]
    unanswerable = [q for q in dev_questions if not q.answerable]
    print(f"Loaded dev split: total={len(dev_questions)} (answerable={len(answerable)}, unanswerable={len(unanswerable)})")

    embedder = EmbeddingService()
    classifier = QueryIntentClassifier()
    store = MetadataStore(cfg.index.sqlite_path)

    repo_graphs: dict[str, Any] = {}
    repo_b1: dict[str, VectorRetriever] = {}
    for q in dev_questions:
        if q.repository not in repo_graphs:
            graph, _ = load_graph_cache(q.repository)
            repo_graphs[q.repository] = graph
            vec = VectorStore(
                repo_name=q.repository,
                path=cfg.index.chroma_path,
                embedding_model=cfg.embedding.model,
            )
            repo_b1[q.repository] = VectorRetriever(
                repo_name=q.repository,
                vec=vec,
                store=store,
                embedder=embedder,
            )

    # Precompute B1 seeds & B1 results once across all 80 dev questions
    print("Precomputing dense seeds on dev split (n=80)...")
    cached_seeds: dict[str, list[Any]] = {}
    cached_plans: dict[str, Any] = {}
    cached_b1_results: dict[str, Any] = {}
    for q in dev_questions:
        seeds = await repo_b1[q.repository].retrieve_seeds(q.question, top_k=cfg.retrieval.top_k)
        cached_seeds[q.id] = seeds
        cached_plans[q.id] = classifier.classify(q.question, graph=repo_graphs[q.repository])
        cached_b1_results[q.id] = await repo_b1[q.repository].retrieve(
            q.question,
            seed_chunks=seeds,
            top_k=cfg.retrieval.top_k,
            context_token_budget=cfg.retrieval.context_token_budget,
        )

    # -----------------------------------------------------------------------
    # 1. 4x4 Sensitivity Analysis Sweep for P1 (max_graph_weight x hop_decay)
    # -----------------------------------------------------------------------
    print("\n=== 1. P1 HYPERPARAMETER SENSITIVITY GRID (dev answerable, n=68) ===")
    grid_rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None

    for w in WEIGHT_GRID:
        for lam in DECAY_GRID:
            r5s, r10s, mrrs, ndcg5s = [], [], [], []
            by_qtype: dict[str, list[float]] = {}
            for q in answerable:
                p1 = RelationAwareGraphRetriever(
                    repo_name=q.repository,
                    graph=repo_graphs[q.repository],
                    store=store,
                    classifier=classifier,
                    max_graph_weight=w,
                    hop_decay=lam,
                )
                res = await p1.retrieve(
                    q.question,
                    seed_chunks=cached_seeds[q.id],
                    plan=cached_plans[q.id],
                    top_k=cfg.retrieval.top_k,
                    context_token_budget=cfg.retrieval.context_token_budget,
                )
                m = compute_retrieval_metrics(_to_spans(res), q.evidence)
                r5s.append(m["recall@5"])
                r10s.append(m["recall@10"])
                mrrs.append(m["mrr"])
                ndcg5s.append(m["ndcg@5"])
                by_qtype.setdefault(q.query_type, []).append(m["recall@5"])

            row = {
                "max_graph_weight": w,
                "hop_decay": lam,
                "recall@5": round(sum(r5s) / len(r5s), 4),
                "recall@10": round(sum(r10s) / len(r10s), 4),
                "mrr": round(sum(mrrs) / len(mrrs), 4),
                "ndcg@5": round(sum(ndcg5s) / len(ndcg5s), 4),
                "by_query_type_recall@5": {
                    k: round(sum(v) / len(v), 4) for k, v in sorted(by_qtype.items())
                },
            }
            grid_rows.append(row)
            print(
                f"  w_max={w:.2f}  lambda={lam:.2f}  ->  "
                f"R@5={row['recall@5']:.4f}  R@10={row['recall@10']:.4f}  "
                f"MRR={row['mrr']:.4f}  NDCG@5={row['ndcg@5']:.4f}  "
                f"(IMPORTS={row['by_query_type_recall@5']['IMPORTS']:.2f}, "
                f"MULTI_HOP={row['by_query_type_recall@5']['MULTI_HOP']:.2f})"
            )
            if best_row is None or (row["ndcg@5"], row["recall@5"], row["mrr"]) > (
                best_row["ndcg@5"],
                best_row["recall@5"],
                best_row["mrr"],
            ):
                best_row = row

    assert best_row is not None
    print(
        f"\nBest dev point: max_graph_weight={best_row['max_graph_weight']}, "
        f"hop_decay={best_row['hop_decay']} "
        f"(R@5={best_row['recall@5']:.4f}, MRR={best_row['mrr']:.4f}, NDCG@5={best_row['ndcg@5']:.4f})"
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sens_path = RESULTS_DIR / "dev_sensitivity_grid.json"
    sens_path.write_text(
        json.dumps(
            {
                "split": "dev",
                "n_answerable": len(answerable),
                "weight_grid": WEIGHT_GRID,
                "decay_grid": DECAY_GRID,
                "best": best_row,
                "grid": grid_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # -----------------------------------------------------------------------
    # 2. Abstention Threshold Calibration on dev (68 answerable vs 12 OOD)
    # -----------------------------------------------------------------------
    print("\n=== 2. ABSTENTION THRESHOLD CALIBRATION (dev, 68 answerable vs 12 OOD) ===")
    p1_results_best: dict[str, Any] = {}
    for q in dev_questions:
        p1 = RelationAwareGraphRetriever(
            repo_name=q.repository,
            graph=repo_graphs[q.repository],
            store=store,
            classifier=classifier,
            max_graph_weight=best_row["max_graph_weight"],
            hop_decay=best_row["hop_decay"],
        )
        p1_results_best[q.id] = await p1.retrieve(
            q.question,
            seed_chunks=cached_seeds[q.id],
            plan=cached_plans[q.id],
            top_k=cfg.retrieval.top_k,
            context_token_budget=cfg.retrieval.context_token_budget,
        )

    # Inspect raw max_seed_vec distribution on dev
    ans_vecs = sorted(max((ev.vector_score for ev in cached_b1_results[q.id].evidence), default=0.0) for q in answerable)
    ood_vecs = sorted(max((ev.vector_score for ev in cached_b1_results[q.id].evidence), default=0.0) for q in unanswerable)
    print(f"  Answerable max_seed_vec (n=68): min={ans_vecs[0]:.3f}, p10={ans_vecs[6]:.3f}, median={ans_vecs[34]:.3f}, max={ans_vecs[-1]:.3f}")
    print(f"  OOD        max_seed_vec (n=12): min={ood_vecs[0]:.3f}, median={ood_vecs[6]:.3f}, max={ood_vecs[-1]:.3f}")
    print("  OOD per-question details:")
    for q in unanswerable:
        mx = max((ev.vector_score for ev in cached_b1_results[q.id].evidence), default=0.0)
        plan = cached_plans[q.id]
        cat_default, reason_default = evaluate_abstention_gate(
            q.question, p1_results_best[q.id], graph=repo_graphs[q.repository]
        )
        print(
            f"    {q.id:14s} max_vec={mx:.3f} target_sym={str(plan.target_symbol):42s} "
            f"default_P1_gate={cat_default.value:21s} ({reason_default[:55]})"
        )

    thresholds = [round(0.25 + 0.025 * i, 3) for i in range(19)]  # 0.250 .. 0.700
    sweep_results: list[dict[str, Any]] = []
    for tau in thresholds:
        oos_tau = round(max(0.15, tau - 0.07), 3)
        acfg = AbstentionConfig(
            min_vector_similarity=tau,
            out_of_scope_vector_threshold=oos_tau,
        )
        row_t: dict[str, Any] = {
            "min_vector_similarity": tau,
            "out_of_scope_vector_threshold": oos_tau,
        }
        for strat_name, res_map in (("B1", cached_b1_results), ("P1", p1_results_best)):
            tp = fp = fn = tn = 0
            for q in dev_questions:
                cat, _ = evaluate_abstention_gate(
                    q.question,
                    res_map[q.id],
                    graph=repo_graphs[q.repository],
                    config=acfg,
                )
                abstained = cat != AnswerCategory.ANSWERED
                if not q.answerable:
                    if abstained:
                        tp += 1
                    else:
                        fn += 1
                else:
                    if abstained:
                        fp += 1
                    else:
                        tn += 1
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            far = fp / len(answerable)
            row_t[strat_name] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "false_abstention_rate": round(far, 4),
            }
        sweep_results.append(row_t)
        print(
            f"  tau={tau:.3f} (oos={oos_tau:.3f}) | "
            f"B1: P={row_t['B1']['precision']:.3f} R={row_t['B1']['recall']:.3f} F1={row_t['B1']['f1']:.3f} FP={row_t['B1']['fp']:2d} | "
            f"P1: P={row_t['P1']['precision']:.3f} R={row_t['P1']['recall']:.3f} F1={row_t['P1']['f1']:.3f} FP={row_t['P1']['fp']:2d}"
        )

    cal_path = RESULTS_DIR / "dev_abstention_calibration.json"
    cal_path.write_text(
        json.dumps(
            {
                "split": "dev",
                "n_answerable": len(answerable),
                "n_unanswerable": len(unanswerable),
                "answerable_max_seed_vec_summary": {
                    "min": round(ans_vecs[0], 4),
                    "p10": round(ans_vecs[6], 4),
                    "median": round(ans_vecs[34], 4),
                    "max": round(ans_vecs[-1], 4),
                },
                "ood_max_seed_vec_summary": {
                    "min": round(ood_vecs[0], 4),
                    "median": round(ood_vecs[6], 4),
                    "max": round(ood_vecs[-1], 4),
                },
                "sweep": sweep_results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    store.close()
    print(f"\nSaved {sens_path} and {cal_path}")


if __name__ == "__main__":
    asyncio.run(main())
