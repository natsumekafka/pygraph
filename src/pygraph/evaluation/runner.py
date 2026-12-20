"""Automated evaluation runner for B1-B4, P1, and P1 ablations."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console
from rich.table import Table

from pygraph.config import get_settings
from pygraph.evaluation.metrics import (
    BenchmarkQuestion,
    RetrievedSpan,
    aggregate_strategy_records,
    compute_retrieval_metrics,
    paired_significance_test,
)
from pygraph.generation.answerer import AnswerGenerator
from pygraph.graph.storage import load_graph_cache
from pygraph.indexing.embedder import EmbeddingService
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.indexing.vector_store import VectorStore
from pygraph.retrieval.b1_vector_rag import VectorRetriever
from pygraph.retrieval.b2_hybrid_rag import HybridRetriever
from pygraph.retrieval.b3_ego_graphrag import BasicGraphRetriever
from pygraph.retrieval.b4_hipporag_ppr import PPRGraphRetriever
from pygraph.retrieval.base import RetrievalResult
from pygraph.retrieval.p1_relation_aware import RelationAwareGraphRetriever
from pygraph.retrieval.query_intent import QueryIntent, QueryIntentClassifier, QueryPlan

console = Console()

ALL_RELATION_TYPES = ["calls", "imports", "inherits", "contains"]
DEFAULT_RESULTS_DIR = Path("experiments/results")


def load_experiment_config(config_path: str | Path) -> dict[str, Any]:
    """Load an experiment YAML config (e.g. `experiments/configs/baseline_experiment.yaml`)."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid experiment YAML config: {config_path}")
    return raw


def _compute_statistical_comparisons(
    per_strategy_records: dict[str, list[dict[str, Any]]],
    *,
    reference: str = "P1",
    seed: int = 42,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute paired bootstrap 95% CI and permutation p-value for *reference* vs each baseline."""
    if reference not in per_strategy_records:
        return {}
    ref_ans = [r for r in per_strategy_records[reference] if r.get("answerable", True)]
    if not ref_ans:
        return {}

    metrics_to_test = ("recall@5", "mrr", "ndcg@5")
    comparisons: dict[str, dict[str, dict[str, float]]] = {}
    for strat, recs in per_strategy_records.items():
        if strat == reference:
            continue
        base_ans = [r for r in recs if r.get("answerable", True)]
        if len(base_ans) != len(ref_ans):
            continue
        comparisons[f"{reference}_vs_{strat}"] = {
            m: paired_significance_test(
                [float(r["retrieval_metrics"][m]) for r in base_ans],
                [float(r["retrieval_metrics"][m]) for r in ref_ans],
                seed=seed,
            )
            for m in metrics_to_test
        }
    return comparisons


def _to_retrieved_spans(res: RetrievalResult) -> list[RetrievedSpan]:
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


def _ablate_plan(plan: QueryPlan, mode: str) -> QueryPlan:
    """Create diagnostic ablation QueryPlans by relaxing relation or direction filters."""
    if (
        plan.intent in (QueryIntent.SEMANTIC, QueryIntent.GLOBAL, QueryIntent.UNKNOWN)
        or not plan.relation_types
        or plan.max_hops <= 0
    ):
        return plan
    if mode == "P1_no_relation":
        return replace(
            plan,
            relation_types=list(ALL_RELATION_TYPES),
            directions=list(plan.directions) if plan.directions else ["both"],
        )
    if mode == "P1_no_direction":
        return replace(
            plan,
            directions=["both" for _ in plan.relation_types],
        )
    return plan


async def run_benchmark(
    questions: list[BenchmarkQuestion],
    strategies: list[str],
    *,
    top_k: int | None = None,
    max_hops: int | None = None,
    context_token_budget: int | None = None,
    with_generation: bool = False,
) -> dict[str, Any]:
    """Execute benchmark strategies across *questions* and return a structured report."""
    cfg = get_settings()
    eff_top_k = top_k if top_k is not None else cfg.retrieval.top_k
    eff_max_hops = max_hops if max_hops is not None else cfg.retrieval.max_hops
    eff_budget = (
        context_token_budget
        if context_token_budget is not None
        else cfg.retrieval.context_token_budget
    )
    classifier = QueryIntentClassifier()
    embedder = EmbeddingService()
    generator = AnswerGenerator() if with_generation else None

    repo_graphs: dict[str, Any] = {}
    repo_vecs: dict[str, VectorStore] = {}

    for q in questions:
        if q.repository not in repo_graphs:
            graph, _ = load_graph_cache(q.repository)
            repo_graphs[q.repository] = graph
            vec = VectorStore(
                repo_name=q.repository,
                path=cfg.index.chroma_path,
                embedding_model=cfg.embedding.model,
            )
            if vec.count() == 0:
                raise RuntimeError(
                    f"ChromaDB collection for '{q.repository}' is empty. "
                    f"Run `pygraph index repos/{q.repository}` first."
                )
            repo_vecs[q.repository] = vec

    per_strategy_records: dict[str, list[dict[str, Any]]] = {s: [] for s in strategies}
    needs_vector = any(s != "P1_no_vector" for s in strategies)

    # Stage 1: Execute retrieval for all questions before loading the generation model
    pending_gen: list[tuple[str, BenchmarkQuestion, RetrievalResult, dict[str, Any]]] = []

    with MetadataStore(db_path=cfg.index.sqlite_path) as store:
        hybrid_cache: dict[str, HybridRetriever] = {}
        ppr_cache: dict[str, PPRGraphRetriever] = {}

        for idx, q in enumerate(questions, 1):
            graph = repo_graphs[q.repository]
            vec = repo_vecs[q.repository]
            plan = classifier.classify(q.question, graph=graph)

            b1 = VectorRetriever(
                repo_name=q.repository, vec=vec, store=store, embedder=embedder
            )
            seeds = None
            seed_ms = 0.0
            if needs_vector:
                t_seed = time.perf_counter()
                seeds = await b1.retrieve_seeds(q.question, top_k=eff_top_k)
                seed_ms = (time.perf_counter() - t_seed) * 1000.0

            console.print(
                f"  [dim][{idx:02d}/{len(questions):02d}][/dim] "
                f"[cyan]{q.id}[/cyan] ({q.query_type}, {q.split}) — {q.question}"
            )

            for strat in strategies:
                t0 = time.perf_counter()
                if strat == "P1_no_vector":
                    p1_nv = RelationAwareGraphRetriever(
                        repo_name=q.repository,
                        graph=graph,
                        store=store,
                        use_vector_seed=False,
                    )
                    res = await p1_nv.retrieve(
                        q.question,
                        plan=plan,
                        top_k=eff_top_k,
                        context_token_budget=eff_budget,
                    )
                    res.strategy = strat
                    ret_ms = (time.perf_counter() - t0) * 1000.0
                elif strat == "B1":
                    res = await b1.retrieve(
                        q.question,
                        top_k=eff_top_k,
                        context_token_budget=eff_budget,
                        seed_chunks=seeds,
                    )
                    ret_ms = seed_ms + (time.perf_counter() - t0) * 1000.0
                elif strat == "B2":
                    b2 = hybrid_cache.get(q.repository)
                    if b2 is None:
                        b2 = HybridRetriever(
                            repo_name=q.repository, store=store, vector_retriever=b1
                        )
                        hybrid_cache[q.repository] = b2
                    res = await b2.retrieve(
                        q.question,
                        seed_chunks=seeds,
                        top_k=eff_top_k,
                        context_token_budget=eff_budget,
                    )
                    ret_ms = seed_ms + (time.perf_counter() - t0) * 1000.0
                elif strat == "B3":
                    b3 = BasicGraphRetriever(
                        repo_name=q.repository,
                        graph=graph,
                        store=store,
                        vector_retriever=b1,
                    )
                    res = await b3.retrieve(
                        q.question,
                        seed_chunks=seeds,
                        max_hops=eff_max_hops,
                        top_k=eff_top_k,
                        context_token_budget=eff_budget,
                    )
                    ret_ms = seed_ms + (time.perf_counter() - t0) * 1000.0
                elif strat == "B4":
                    b4 = ppr_cache.get(q.repository)
                    if b4 is None:
                        b4 = PPRGraphRetriever(
                            repo_name=q.repository,
                            graph=graph,
                            store=store,
                            vector_retriever=b1,
                        )
                        ppr_cache[q.repository] = b4
                    res = await b4.retrieve(
                        q.question,
                        seed_chunks=seeds,
                        top_k=eff_top_k,
                        context_token_budget=eff_budget,
                    )
                    ret_ms = seed_ms + (time.perf_counter() - t0) * 1000.0
                elif strat in ("P1", "P1_no_symbol_seed", "P1_no_relation", "P1_no_direction"):
                    p1 = RelationAwareGraphRetriever(
                        repo_name=q.repository,
                        graph=graph,
                        store=store,
                        vector_retriever=b1,
                        use_symbol_seed=(strat != "P1_no_symbol_seed"),
                    )
                    eff_plan = _ablate_plan(plan, strat)
                    res = await p1.retrieve(
                        q.question,
                        seed_chunks=seeds,
                        plan=eff_plan,
                        top_k=eff_top_k,
                        context_token_budget=eff_budget,
                    )
                    res.strategy = strat
                    ret_ms = seed_ms + (time.perf_counter() - t0) * 1000.0
                else:
                    raise ValueError(f"Unknown strategy: {strat}")

                spans = _to_retrieved_spans(res)
                ret_metrics = compute_retrieval_metrics(spans, q.evidence)
                rec: dict[str, Any] = {
                    "question_id": q.id,
                    "repository": q.repository,
                    "split": q.split,
                    "query_type": q.query_type,
                    "question": q.question,
                    "is_in_domain": q.is_in_domain,
                    "answerable": q.answerable,
                    "expected_abstention": q.expected_abstention,
                    "predicted_intent": plan.intent.value,
                    "target_symbol": plan.target_symbol,
                    "fallback_reason": res.fallback_reason,
                    "retrieval_metrics": ret_metrics,
                    "efficiency": {
                        "retrieval_latency_ms": round(ret_ms, 2),
                        "end_to_end_latency_ms": round(ret_ms, 2),
                        "nodes_visited": len(res.traversed_nodes),
                        "edges_traversed": len(res.traversed_edges),
                        "chunks_sent": len(res.evidence),
                        "context_tokens": res.total_tokens,
                    },
                    "retrieved_spans": [
                        {
                            "file": s.file_path,
                            "start_line": s.start_line,
                            "end_line": s.end_line,
                            "cell_index": s.cell_index,
                            "symbol": s.qualified_name,
                            "score": round(s.score, 4),
                            "hop": s.hop_distance,
                        }
                        for s in spans
                    ],
                }
                per_strategy_records[strat].append(rec)
                if generator is not None:
                    pending_gen.append((strat, q, res, rec))

    # Stage 2: Unload the embedding model, then execute LLM answer generation
    if generator is not None and pending_gen:
        await embedder.unload()
        console.print(
            f"\n[bold cyan]Running LLM generation ({cfg.llm.model}) "
            f"for {len(pending_gen)} strategy-question pairs…[/bold cyan]"
        )
        for idx, (_strat, q, res, rec) in enumerate(pending_gen, 1):
            graph = repo_graphs[q.repository]
            ans = await generator.generate(
                q.question,
                res,
                graph=graph,
                repo_name=q.repository,
            )
            rec["answer_category"] = ans.category.value
            rec["answer"] = ans.answer
            rec["abstention_reason"] = ans.abstention_reason
            rec["citations_valid"] = ans.citation_report.valid_count
            rec["citations_total"] = len(ans.citation_report.citations)
            rec["citation_validity_rate"] = round(ans.citation_report.validity_rate, 4)
            rec["efficiency"]["end_to_end_latency_ms"] = round(
                rec["efficiency"]["retrieval_latency_ms"] + ans.latency_ms, 2
            )
            if idx % 10 == 0 or idx == len(pending_gen):
                console.print(f"  [dim]Generated {idx}/{len(pending_gen)} answers[/dim]")

    summary = {
        strat: aggregate_strategy_records(recs)
        for strat, recs in per_strategy_records.items()
    }
    stat_comparisons = _compute_statistical_comparisons(
        per_strategy_records,
        reference="P1",
        seed=cfg.llm.seed,
    )
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "config": {
            "strategies": strategies,
            "top_k": eff_top_k,
            "max_hops": eff_max_hops,
            "context_token_budget": eff_budget,
            "with_generation": with_generation,
            "embedding_model": cfg.embedding.model,
            "llm_model": cfg.llm.model if with_generation else None,
            "llm_num_ctx": cfg.llm.num_ctx if with_generation else None,
            "llm_temperature": cfg.llm.temperature if with_generation else None,
            "llm_seed": cfg.llm.seed if with_generation else None,
        },
        "summary": summary,
        "statistical_comparisons": stat_comparisons,
        "per_strategy_results": per_strategy_records,
    }


def print_summary_tables(report: dict[str, Any]) -> None:
    """Render formatted Rich summary tables for retrieval, query-type, and grounding metrics."""
    summary = report["summary"]
    strategies = list(summary.keys())

    t1 = Table(title="Overall Retrieval & Efficiency Comparison", header_style="bold magenta")
    t1.add_column("Strategy", style="cyan", no_wrap=True)
    t1.add_column("Recall@5", justify="right", style="green")
    t1.add_column("Recall@10", justify="right", style="green")
    t1.add_column("Prec@5", justify="right", style="yellow")
    t1.add_column("F1@5", justify="right", style="yellow")
    t1.add_column("MRR", justify="right", style="cyan")
    t1.add_column("nDCG@5", justify="right", style="cyan")
    t1.add_column("Nodes", justify="right", style="dim")
    t1.add_column("Edges", justify="right", style="dim")
    t1.add_column("Tokens", justify="right", style="dim")

    for s in strategies:
        r = summary[s]["retrieval"]
        e = summary[s]["efficiency"]
        t1.add_row(
            s,
            f"{r['recall@5']:.3f}",
            f"{r['recall@10']:.3f}",
            f"{r['precision@5']:.3f}",
            f"{r['f1@5']:.3f}",
            f"{r['mrr']:.3f}",
            f"{r['ndcg@5']:.3f}",
            f"{e['nodes_visited']:.1f}",
            f"{e['edges_traversed']:.1f}",
            f"{e['context_tokens']:.0f}",
        )
    console.print()
    console.print(t1)

    qtypes = sorted({qt for s in strategies for qt in summary[s]["by_query_type"].keys()})
    if qtypes:
        t2 = Table(title="Recall@5 / MRR Breakdown by Query Type", header_style="bold magenta")
        t2.add_column("Query Type", style="white", no_wrap=True)
        t2.add_column("N", justify="right", style="dim")
        for s in strategies:
            t2.add_column(s, justify="right", style="green" if s == "P1" else "cyan")

        for qt in qtypes:
            n_q = next(
                (
                    summary[s]["by_query_type"][qt]["count"]
                    for s in strategies
                    if qt in summary[s]["by_query_type"]
                ),
                0,
            )
            row = [qt, str(n_q)]
            for s in strategies:
                m = summary[s]["by_query_type"].get(qt)
                row.append(f"{m['recall@5']:.2f} / {m['mrr']:.2f}" if m else "-")
            t2.add_row(*row)
        console.print()
        console.print(t2)

    if any(summary[s]["grounding"] for s in strategies):
        t3 = Table(title="Grounding, Citations & Abstention", header_style="bold magenta")
        t3.add_column("Strategy", style="cyan", no_wrap=True)
        t3.add_column("Cite Valid%", justify="right", style="green")
        t3.add_column("Cite Cover%", justify="right", style="green")
        t3.add_column("Abst Prec", justify="right", style="yellow")
        t3.add_column("Abst Rec", justify="right", style="yellow")
        t3.add_column("Abst F1", justify="right", style="yellow")
        t3.add_column("E2E Latency", justify="right", style="dim")
        for s in strategies:
            g = summary[s]["grounding"]
            e = summary[s]["efficiency"]
            t3.add_row(
                s,
                f"{g.get('citation_validity_rate', 0.0):.1%}",
                f"{g.get('citation_coverage', 0.0):.1%}",
                f"{g.get('abstention_precision', 0.0):.3f}",
                f"{g.get('abstention_recall', 0.0):.3f}",
                f"{g.get('abstention_f1', 0.0):.3f}",
                f"{e['end_to_end_latency_ms']:.0f}ms",
            )
        console.print()
        console.print(t3)

    stat_comps = report.get("statistical_comparisons") or {}
    if stat_comps:
        t4 = Table(
            title="Paired Statistical Significance (P1 vs Baselines — Bootstrap 95% CI & Permutation p)",
            header_style="bold magenta",
        )
        t4.add_column("Comparison", style="cyan", no_wrap=True)
        for m in ("recall@5", "mrr", "ndcg@5"):
            t4.add_column(f"Δ {m.upper()} [95% CI] (p)", justify="right", style="green")
        for comp_name, metrics_map in stat_comps.items():
            row = [comp_name]
            for m in ("recall@5", "mrr", "ndcg@5"):
                st = metrics_map.get(m, {})
                sig = "*" if float(st.get("p_value", 1.0)) < 0.05 else ""
                row.append(
                    f"{st.get('mean_diff', 0.0):+.3f} "
                    f"[{st.get('ci95_low', 0.0):+.3f}, {st.get('ci95_high', 0.0):+.3f}] "
                    f"(p={st.get('p_value', 1.0):.3f}{sig})"
                )
            t4.add_row(*row)
        console.print()
        console.print(t4)


def run_experiment_cli(
    *,
    dataset: str | Path,
    split: str = "all",
    strategies: list[str] | None = None,
    top_k: int | None = None,
    max_hops: int | None = None,
    context_token_budget: int | None = None,
    config_path: str | Path | None = None,
    with_generation: bool = False,
    output: str | Path | None = None,
) -> Path:
    """Load dataset (and optional YAML config), run benchmark, print tables, and write JSON report."""
    exp_cfg: dict[str, Any] = load_experiment_config(config_path) if config_path else {}
    ret_yaml = exp_cfg.get("retrieval", {}) if isinstance(exp_cfg.get("retrieval"), dict) else {}

    eff_strategies = strategies or list(ret_yaml.get("strategies", ["B1", "B2", "B3", "B4", "P1"]))
    eff_top_k = top_k if top_k is not None else ret_yaml.get("vector_top_k")
    eff_hops = max_hops if max_hops is not None else ret_yaml.get("graph_max_hops")
    eff_budget = (
        context_token_budget
        if context_token_budget is not None
        else ret_yaml.get("context_token_budget")
    )

    dataset_path = Path(dataset)
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    all_questions = [BenchmarkQuestion.from_dict(item) for item in raw["questions"]]
    questions = all_questions if split == "all" else [q for q in all_questions if q.split == split]

    console.print(
        f"[bold cyan]PyGraph Benchmark[/bold cyan]  dataset=[green]{dataset_path.name}[/green]  "
        f"split=[yellow]{split}[/yellow] ({len(questions)} questions)  "
        f"strategies={eff_strategies}  generation={with_generation}\n"
    )

    report = asyncio.run(
        run_benchmark(
            questions,
            eff_strategies,
            top_k=eff_top_k,
            max_hops=eff_hops,
            context_token_budget=eff_budget,
            with_generation=with_generation,
        )
    )
    report["dataset"] = {
        "name": raw.get("dataset_name", dataset_path.stem),
        "path": str(dataset_path),
        "split": split,
        "commit": raw.get("commit", ""),
    }

    print_summary_tables(report)

    out_path = (
        Path(output)
        if output
        else DEFAULT_RESULTS_DIR / f"{dataset_path.stem}_{split}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"\n[green]✓ Saved machine-readable results to:[/green] [bold]{out_path}[/bold]")
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Automated evaluation runner for B1–B4, P1, and P1 ablations."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to benchmark JSON dataset",
    )
    parser.add_argument(
        "--split",
        choices=["all", "dev", "test"],
        default="all",
        help="Dataset split to evaluate (default: all)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional experiment YAML config path (e.g. experiments/configs/baseline_experiment.yaml)",
    )
    parser.add_argument(
        "--strategies",
        default=None,
        help="Comma-separated strategies (overrides YAML config)",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Top-k retrieval limit")
    parser.add_argument("--hops", type=int, default=None, help="Max graph hops for B3/P1_no_vector")
    parser.add_argument(
        "--with-generation",
        action="store_true",
        help="Also run LLM answer generation, citation validation, and abstention metrics",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path (default: experiments/results/<dataset>_<split>.json)",
    )
    args = parser.parse_args(argv)
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()] if args.strategies else None
    run_experiment_cli(
        dataset=args.dataset,
        split=args.split,
        strategies=strategies,
        top_k=args.top_k,
        max_hops=args.hops,
        config_path=args.config,
        with_generation=args.with_generation,
        output=args.output,
    )
