"""Analyze held-out test retrieval & ablation JSON reports.

Produces:
  1. Overall main & ablation summary tables (n=144 answerable)
  2. Per-repository breakdown (dinov3, CogVideo, alphafold3, dspy; n=36 answerable each)
     with paired bootstrap 95% CI & permutation p-values per repo
  3. Notebook-grounded subset breakdown (.ipynb evidence questions in test)
  4. Saves structured summary to experiments/results/test_retrieval_analysis.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pygraph.evaluation.metrics import paired_significance_test

MAIN_PATH = Path("experiments/results/test_retrieval/test_main_retrieval.json")
ABL_PATH = Path("experiments/results/test_ablation/test_ablation_retrieval.json")
DS_PATH = Path("experiments/datasets/pygraph_benchmark_v1.json")
OUT_PATH = Path("experiments/results/test_retrieval/test_retrieval_analysis.json")


def _avg(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def main() -> None:
    main_rep = json.loads(MAIN_PATH.read_text(encoding="utf-8"))
    abl_rep = json.loads(ABL_PATH.read_text(encoding="utf-8"))
    ds = {
        q["id"]: q
        for q in json.loads(DS_PATH.read_text(encoding="utf-8"))["questions"]
    }

    main_strats = list(main_rep["summary"].keys())
    abl_strats = list(abl_rep["summary"].keys())

    print("=== 1. OVERALL HELD-OUT TEST MAIN RESULTS (n=144 answerable / 160 total) ===")
    for s in main_strats:
        ret = main_rep["summary"][s]["retrieval"]
        eff = main_rep["summary"][s]["efficiency"]
        print(
            f"  {s:4s}  R@5={ret['recall@5']:.4f}  R@10={ret['recall@10']:.4f}  "
            f"P@5={ret['precision@5']:.4f}  F1@5={ret['f1@5']:.4f}  "
            f"MRR={ret['mrr']:.4f}  NDCG@5={ret['ndcg@5']:.4f}  "
            f"Nodes={eff['nodes_visited']:4.1f}  Edges={eff['edges_traversed']:4.1f}  "
            f"Lat={eff['retrieval_latency_ms']:5.1f}ms  Tok={eff['context_tokens']:4.0f}"
        )

    print("\n=== 2. OVERALL HELD-OUT TEST ABLATION RESULTS (n=144 answerable) ===")
    for s in abl_strats:
        ret = abl_rep["summary"][s]["retrieval"]
        eff = abl_rep["summary"][s]["efficiency"]
        print(
            f"  {s:18s}  R@5={ret['recall@5']:.4f}  R@10={ret['recall@10']:.4f}  "
            f"MRR={ret['mrr']:.4f}  NDCG@5={ret['ndcg@5']:.4f}  "
            f"Nodes={eff['nodes_visited']:4.1f}  Edges={eff['edges_traversed']:4.1f}  "
            f"Lat={eff['retrieval_latency_ms']:5.1f}ms"
        )

    # Per-repository breakdown
    repos = ["dinov3", "CogVideo", "alphafold3", "dspy"]
    per_repo_out: dict[str, Any] = {}
    print("\n=== 3. PER-REPOSITORY HELD-OUT TEST BREAKDOWN (n=36 answerable each) ===")
    for repo in repos:
        print(f"\n--- Repository: {repo} ---")
        per_repo_out[repo] = {"strategies": {}, "p1_vs_baselines": {}}
        p1_recs = [
            r
            for r in main_rep["per_strategy_results"]["P1"]
            if r.get("answerable", True) and r["repository"] == repo
        ]
        for s in main_strats:
            recs = [
                r
                for r in main_rep["per_strategy_results"][s]
                if r.get("answerable", True) and r["repository"] == repo
            ]
            r5 = _avg([r["retrieval_metrics"]["recall@5"] for r in recs])
            r10 = _avg([r["retrieval_metrics"]["recall@10"] for r in recs])
            mrr = _avg([r["retrieval_metrics"]["mrr"] for r in recs])
            ndcg = _avg([r["retrieval_metrics"]["ndcg@5"] for r in recs])
            per_repo_out[repo]["strategies"][s] = {
                "n": len(recs),
                "recall@5": round(r5, 4),
                "recall@10": round(r10, 4),
                "mrr": round(mrr, 4),
                "ndcg@5": round(ndcg, 4),
            }
            print(f"  {s:4s} (n={len(recs)})  R@5={r5:.4f}  R@10={r10:.4f}  MRR={mrr:.4f}  NDCG@5={ndcg:.4f}")
            if s != "P1":
                sig = {
                    m: paired_significance_test(
                        [float(r["retrieval_metrics"][m]) for r in recs],
                        [float(r["retrieval_metrics"][m]) for r in p1_recs],
                        seed=42,
                    )
                    for m in ("recall@5", "mrr", "ndcg@5")
                }
                per_repo_out[repo]["p1_vs_baselines"][f"P1_vs_{s}"] = sig
        for comp, mdict in per_repo_out[repo]["p1_vs_baselines"].items():
            sr5 = mdict["recall@5"]
            smrr = mdict["mrr"]
            print(
                f"    {comp:10s}: dR@5={sr5['mean_diff']:+.3f} (p={sr5['p_value']:.4f})  "
                f"dMRR={smrr['mean_diff']:+.3f} (p={smrr['p_value']:.4f})"
            )

    # Notebook-grounded subset in test
    nb_qids = {
        qid
        for qid, q in ds.items()
        if q.get("split") == "test"
        and q.get("answerable", True)
        and any(str(e.get("file", "")).endswith(".ipynb") for e in q.get("evidence", []))
    }
    nb_out: dict[str, Any] = {"n": len(nb_qids), "strategies": {}}
    print(f"\n=== 4. NOTEBOOK-GROUNDED (.ipynb) SUBSET IN TEST (n={len(nb_qids)}) ===")
    for s in main_strats:
        recs = [r for r in main_rep["per_strategy_results"][s] if r["question_id"] in nb_qids]
        r5 = _avg([r["retrieval_metrics"]["recall@5"] for r in recs])
        mrr = _avg([r["retrieval_metrics"]["mrr"] for r in recs])
        ndcg = _avg([r["retrieval_metrics"]["ndcg@5"] for r in recs])
        nb_out["strategies"][s] = {
            "recall@5": round(r5, 4),
            "mrr": round(mrr, 4),
            "ndcg@5": round(ndcg, 4),
        }
        print(f"  {s:4s}  R@5={r5:.4f}  MRR={mrr:.4f}  NDCG@5={ndcg:.4f}")

    OUT_PATH.write_text(
        json.dumps(
            {
                "overall_main": {s: main_rep["summary"][s] for s in main_strats},
                "overall_ablation": {s: abl_rep["summary"][s] for s in abl_strats},
                "statistical_main": main_rep.get("statistical_comparisons", {}),
                "statistical_ablation": abl_rep.get("statistical_comparisons", {}),
                "per_repository": per_repo_out,
                "notebook_subset": nb_out,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved structured analysis to {OUT_PATH}")


if __name__ == "__main__":
    main()
