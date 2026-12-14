"""Automated evaluation runner for B0, B1, B2, P1, and P1 ablations (Phase 6).

Usage:
    # Fast retrieval + efficiency benchmark on minGPT (all 30 questions, ~15s):
    uv run python evaluation/run_experiment.py --dataset evaluation/datasets/mingpt_benchmark.json

    # Run only the held-out test split (40%):
    uv run python evaluation/run_experiment.py --dataset evaluation/datasets/mingpt_benchmark.json --split test

    # Include P1 ablations (no-relation, no-direction):
    uv run python evaluation/run_experiment.py --dataset evaluation/datasets/mingpt_benchmark.json --strategies B0,B1,B2,P1,P1_no_relation,P1_no_direction

    # Full end-to-end benchmark WITH qwen2.5-coder:3b answer generation + citation + abstention:
    uv run python evaluation/run_experiment.py --dataset evaluation/datasets/mingpt_benchmark.json --split test --with-generation
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pickle
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from evaluation.metrics import (  # noqa: E402
    BenchmarkQuestion,
    RetrievedSpan,
    aggregate_strategy_records,
    compute_retrieval_metrics,
)
from pygraph.config import get_settings  # noqa: E402
from pygraph.generation.answerer import AnswerGenerator  # noqa: E402
from pygraph.indexing.embedder import EmbeddingService  # noqa: E402
from pygraph.indexing.metadata_store import MetadataStore  # noqa: E402
from pygraph.indexing.vector_store import VectorStore  # noqa: E402
from pygraph.retrieval.base import RetrievalResult  # noqa: E402
from pygraph.retrieval.basic_graphrag import BasicGraphRetriever  # noqa: E402
from pygraph.retrieval.direct_graph import DirectGraphRetriever  # noqa: E402
from pygraph.retrieval.query_intent import QueryIntent, QueryIntentClassifier, QueryPlan  # noqa: E402
from pygraph.retrieval.relation_aware import RelationAwareGraphRetriever  # noqa: E402
from pygraph.retrieval.vector_rag import VectorRetriever  # noqa: E402

console = Console()

ALL_RELATION_TYPES = ["calls", "imports", "inherits", "contains"]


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
    """Create diagnostic ablation QueryPlans (SKILL.md §13)."""
    if (
        plan.intent in (QueryIntent.SEMANTIC, QueryIntent.GLOBAL, QueryIntent.UNKNOWN)
        or not plan.relation_types
        or plan.max_hops <= 0
    ):
        return plan
    if mode == "P1_no_relation":
        # Keep direction & hop budget, allow all 4 relation types
        direction = plan.directions[0] if plan.directions else "both"
        return replace(
            plan,
            relation_types=list(ALL_RELATION_TYPES),
            directions=[direction],
        )
    if mode == "P1_no_direction":
        # Keep relation types, remove direction filter ("both")
        return replace(
            plan,
            directions=["both" for _ in plan.relation_types],
        )
    return plan


async def _run_benchmark(
    questions: list[BenchmarkQuestion],
    strategies: list[str],
    *,
    top_k: int = 10,
    max_hops: int = 1,
    context_token_budget: int = 6000,
    with_generation: bool = False,
) -> dict[str, Any]:
    cfg = get_settings()
    classifier = QueryIntentClassifier()
    embedder = EmbeddingService()
    generator = AnswerGenerator() if with_generation else None

    # Cache loaded graphs and vector stores per repository
    repo_graphs: dict[str, Any] = {}
    repo_vecs: dict[str, VectorStore] = {}

    for q in questions:
        if q.repository not in repo_graphs:
            cache_file = _ROOT / "data" / "cache" / f"graph_{q.repository}.pkl"
            if not cache_file.exists():
                raise FileNotFoundError(
                    f"Graph cache not found: {cache_file}. Run step1_parse.py first."
                )
            with open(cache_file, "rb") as fh:
                graph, _ = pickle.load(fh)
            repo_graphs[q.repository] = graph
            vec = VectorStore(repo_name=q.repository, path=cfg.index.chroma_path)
            if vec.count() == 0:
                raise RuntimeError(
                    f"ChromaDB collection for '{q.repository}' is empty. Run step2_index.py first."
                )
            repo_vecs[q.repository] = vec

    per_strategy_records: dict[str, list[dict[str, Any]]] = {s: [] for s in strategies}
    needs_vector = any(s != "B0" for s in strategies)

    # Phase A: Run retrieval for all questions (keeps embedding model hot in VRAM!)
    pending_gen: list[tuple[str, BenchmarkQuestion, RetrievalResult, dict[str, Any]]] = []

    with MetadataStore(db_path=cfg.index.sqlite_path) as store:
        for idx, q in enumerate(questions, 1):
            graph = repo_graphs[q.repository]
            vec = repo_vecs[q.repository]
            plan = classifier.classify(q.question)

            b1 = VectorRetriever(
                repo_name=q.repository, vec=vec, store=store, embedder=embedder
            )
            seeds = None
            seed_ms = 0.0
            if needs_vector:
                t_seed = time.perf_counter()
                seeds = await b1.retrieve_seeds(q.question, top_k=top_k)
                seed_ms = (time.perf_counter() - t_seed) * 1000.0

            console.print(
                f"  [dim][{idx:02d}/{len(questions):02d}][/dim] "
                f"[cyan]{q.id}[/cyan] ({q.query_type}, {q.split}) — {q.question}"
            )

            for strat in strategies:
                t0 = time.perf_counter()
                if strat == "B0":
                    b0 = DirectGraphRetriever(
                        repo_name=q.repository, graph=graph, store=store
                    )
                    res = b0.retrieve(
                        q.question,
                        plan=plan,
                        top_k=top_k,
                        max_hops=max_hops,
                        context_token_budget=context_token_budget,
                    )
                    ret_ms = (time.perf_counter() - t0) * 1000.0
                elif strat == "B1":
                    res = await b1.retrieve(
                        q.question,
                        top_k=top_k,
                        context_token_budget=context_token_budget,
                        seed_chunks=seeds,
                    )
                    ret_ms = seed_ms + (time.perf_counter() - t0) * 1000.0
                elif strat == "B2":
                    b2 = BasicGraphRetriever(
                        repo_name=q.repository,
                        graph=graph,
                        store=store,
                        vector_retriever=b1,
                    )
                    res = await b2.retrieve(
                        q.question,
                        seed_chunks=seeds,
                        max_hops=max_hops,
                        top_k=top_k,
                        context_token_budget=context_token_budget,
                    )
                    ret_ms = seed_ms + (time.perf_counter() - t0) * 1000.0
                elif strat in ("P1", "P1_no_relation", "P1_no_direction"):
                    p1 = RelationAwareGraphRetriever(
                        repo_name=q.repository,
                        graph=graph,
                        store=store,
                        vector_retriever=b1,
                    )
                    eff_plan = _ablate_plan(plan, strat)
                    res = await p1.retrieve(
                        q.question,
                        seed_chunks=seeds,
                        plan=eff_plan,
                        top_k=top_k,
                        context_token_budget=context_token_budget,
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

    # Phase B: Unload embedding model once, then run all LLM generations at 100% GPU!
    if generator is not None and pending_gen:
        await embedder.unload()
        console.print(
            f"\n[bold cyan]Running LLM generation ({cfg.llm.model}) "
            f"for {len(pending_gen)} strategy-question pairs…[/bold cyan]"
        )
        for idx, (strat, q, res, rec) in enumerate(pending_gen, 1):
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
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "config": {
            "strategies": strategies,
            "top_k": top_k,
            "max_hops": max_hops,
            "context_token_budget": context_token_budget,
            "with_generation": with_generation,
            "embedding_model": cfg.embedding.model,
            "llm_model": cfg.llm.model if with_generation else None,
            "llm_temperature": cfg.llm.temperature if with_generation else None,
            "llm_seed": cfg.llm.seed if with_generation else None,
        },
        "summary": summary,
        "per_strategy_results": per_strategy_records,
    }


def _print_summary_tables(report: dict[str, Any]) -> None:
    summary = report["summary"]
    strategies = list(summary.keys())

    # 1. Overall Retrieval & Efficiency Table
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

    # 2. Breakdown by Query Type (Recall@5 / MRR)
    qtypes = sorted(
        {qt for s in strategies for qt in summary[s]["by_query_type"].keys()}
    )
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
                if m:
                    row.append(f"{m['recall@5']:.2f} / {m['mrr']:.2f}")
                else:
                    row.append("-")
            t2.add_row(*row)
        console.print()
        console.print(t2)

    # 3. Grounding & Abstention Table (if --with-generation)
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dataset",
        default="evaluation/datasets/mingpt_benchmark.json",
        help="Path to benchmark JSON dataset",
    )
    parser.add_argument(
        "--split",
        choices=["all", "dev", "test"],
        default="all",
        help="Dataset split to evaluate (default: all)",
    )
    parser.add_argument(
        "--strategies",
        default="B0,B1,B2,P1",
        help="Comma-separated strategies (default: B0,B1,B2,P1; optional: P1_no_relation,P1_no_direction)",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Top-k retrieval limit (default: 10)")
    parser.add_argument("--hops", type=int, default=1, help="Max graph hops for B0/B2 (default: 1)")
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
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    all_questions = [BenchmarkQuestion.from_dict(item) for item in raw["questions"]]
    if args.split != "all":
        questions = [q for q in all_questions if q.split == args.split]
    else:
        questions = all_questions

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    console.print(
        f"[bold cyan]PyGraph Benchmark[/bold cyan]  dataset=[green]{dataset_path.name}[/green]  "
        f"split=[yellow]{args.split}[/yellow] ({len(questions)} questions)  "
        f"strategies={strategies}  generation={args.with_generation}\n"
    )

    report = asyncio.run(
        _run_benchmark(
            questions,
            strategies,
            top_k=args.top_k,
            max_hops=args.hops,
            with_generation=args.with_generation,
        )
    )
    report["dataset"] = {
        "name": raw.get("dataset_name", dataset_path.stem),
        "path": str(dataset_path),
        "split": args.split,
        "commit": raw.get("commit", ""),
    }

    _print_summary_tables(report)

    out_path = (
        Path(args.output)
        if args.output
        else _ROOT / "experiments" / "results" / f"{dataset_path.stem}_{args.split}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"\n[green]✓ Saved machine-readable results to:[/green] [bold]{out_path}[/bold]")


if __name__ == "__main__":
    main()
