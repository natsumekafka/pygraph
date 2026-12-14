"""Step 3: Interactive & CLI retrieval tester for B0, B1, B2, and P1.

Usage:
    # Compare B0, B1, B2, P1 side-by-side on a single question:
    uv run python scripts/step3_search.py minGPT -q "What functions does Trainer.run call?"

    # Run only one strategy (B0 | B1 | B2 | P1 | ALL):
    uv run python scripts/step3_search.py minGPT -q "What functions does Trainer.run call?" --strategy P1

    # Interactive mode (prompt loop):
    uv run python scripts/step3_search.py minGPT

    # Generate grounded answer + citation validation using qwen3:4b:
    uv run python scripts/step3_search.py minGPT -q "Where is the training loop called?" -s P1 --answer
"""

from __future__ import annotations

import asyncio
import os
import pickle
import sys
from pathlib import Path

from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

console = Console()


def _print_retrieval_result(res) -> None:
    """Render a single RetrievalResult table with provenance and graph trace."""
    plan_str = ""
    if res.query_plan is not None:
        p = res.query_plan
        rels = ",".join(f"{r}:{d}" for r, d in zip(p.relation_types, p.directions)) or "none"
        plan_str = f"  |  Intent: [magenta]{p.intent.value}[/magenta] ({rels}, target={p.target_symbol!r})"

    header = (
        f"[bold cyan]Strategy {res.strategy}[/bold cyan]{plan_str}  |  "
        f"Seeds: [yellow]{len(res.seed_entities)}[/yellow]  |  "
        f"Visited: [yellow]{len(res.traversed_nodes)}[/yellow]  |  "
        f"Edges: [yellow]{len(res.traversed_edges)}[/yellow]  |  "
        f"Tokens: [green]{res.total_tokens}[/green]"
    )
    if res.fallback_reason:
        header += f"  |  [dim]{res.fallback_reason}[/dim]"

    if not res.evidence:
        console.print(Panel("[yellow]No evidence chunks retrieved.[/yellow]", title=header, expand=False))
        return

    table = Table(title=header, show_header=True, header_style="bold magenta")
    table.add_column("#", justify="right", style="cyan", width=3, no_wrap=True)
    table.add_column("Entity / Symbol", style="green", overflow="fold")
    table.add_column("File & Lines", style="white", overflow="fold")
    table.add_column("Hop", justify="right", style="yellow", no_wrap=True)
    table.add_column("VecSim", justify="right", style="dim", no_wrap=True)
    table.add_column("Score", justify="right", style="cyan", no_wrap=True)
    table.add_column("Via", style="blue", overflow="fold")

    for idx, ev in enumerate(res.evidence, 1):
        ch = ev.chunk
        sym = ch.metadata.get("qualified_name") or ch.entity_id.split("::")[-1]
        cell_note = f" (cell {ch.cell_index})" if ch.cell_index is not None else ""
        loc = f"{ch.file_path}{cell_note}:L{ch.line_start}–{ch.line_end}"
        table.add_row(
            str(idx),
            sym,
            loc,
            str(ev.hop_distance),
            f"{ev.vector_score:.3f}",
            f"{ev.score:.3f}",
            ev.reached_via,
        )

    console.print(table)

    if res.traversed_edges:
        max_show = 15
        edge_lines: list[str] = []
        seen_edges: set[tuple[str, str, str]] = set()
        for e in res.traversed_edges:
            src = str(e.get("source_id") or e.get("source", ""))
            tgt = str(e.get("target_id") or e.get("target", ""))
            rtype = str(e.get("relation_type", "")).upper()
            rstatus = str(e.get("resolution_status", ""))
            hop = e.get("hop", "")
            # Strip leading "<repo>::" prefix for readability
            src_short = src.split("::", 1)[1] if "::" in src else src
            tgt_short = tgt.split("::", 1)[1] if "::" in tgt else tgt
            key = (src_short, rtype, tgt_short)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            status_tag = f" [dim]({rstatus}, hop {hop})[/dim]" if rstatus else ""
            edge_lines.append(
                f"  [green]{rich_escape(src_short)}[/green] "
                f"[cyan]--{rich_escape(rtype)}-->[/cyan] "
                f"[yellow]{rich_escape(tgt_short)}[/yellow]{status_tag}"
            )
        shown = edge_lines[:max_show]
        extra = len(edge_lines) - len(shown)
        if extra > 0:
            shown.append(f"  [dim]... (+{extra} more edges)[/dim]")
        console.print(
            Panel(
                "\n".join(shown),
                title=f"[cyan]Traversed Graph Edges ({res.strategy}: {len(edge_lines)} unique)[/cyan]",
                border_style="dim",
                expand=False,
            )
        )


def _print_answer_result(ans) -> None:
    """Render an AnswerResult panel with category, citation validity, and grounded text."""
    cat_colors = {
        "ANSWERED": "green",
        "INSUFFICIENT_EVIDENCE": "yellow",
        "OUT_OF_SCOPE": "red",
        "AMBIGUOUS": "magenta",
    }
    color = cat_colors.get(ans.category.value, "white")
    rep = ans.citation_report
    cite_str = (
        f"{rep.valid_count}/{len(rep.citations)} valid ({rep.validity_rate:.0%})"
        if rep.citations
        else "0 citations"
    )
    title = (
        f"[bold {color}]Answer ({ans.strategy}) — {ans.category.value}[/bold {color}]  |  "
        f"Citations: [cyan]{cite_str}[/cyan]  |  "
        f"Model: [dim]{ans.model or 'gate'}[/dim]  |  "
        f"{ans.latency_ms:.0f}ms"
    )
    console.print(Panel(rich_escape(ans.answer), title=title, border_style=color, expand=False))


def run_query_sync(
    repo_name: str,
    graph,
    question: str,
    strategy: str = "ALL",
    top_k: int = 5,
    max_hops: int = 1,
    generate_answer: bool = False,
) -> None:
    from pygraph.config import get_settings
    from pygraph.generation.answerer import AnswerGenerator
    from pygraph.indexing.metadata_store import MetadataStore
    from pygraph.indexing.vector_store import VectorStore
    from pygraph.retrieval.direct_graph import DirectGraphRetriever
    from pygraph.retrieval.query_intent import QueryIntentClassifier

    cfg = get_settings()
    strategy = strategy.upper()
    classifier = QueryIntentClassifier()
    plan = classifier.classify(question)

    # 1. B0 — Direct Graph Lookup (100% synchronous unless --answer invokes Ollama)
    if strategy in ("B0", "ALL"):
        with MetadataStore(db_path=cfg.index.sqlite_path) as store:
            b0 = DirectGraphRetriever(repo_name=repo_name, graph=graph, store=store)
            res_b0 = b0.retrieve(question, plan=plan, top_k=top_k, max_hops=max_hops)
            _print_retrieval_result(res_b0)
            if generate_answer:
                with console.status(f"[cyan]Generating answer for B0 ({cfg.llm.model})…"):
                    ans_b0 = asyncio.run(
                        AnswerGenerator().generate(
                            question, res_b0, graph=graph, repo_name=repo_name
                        )
                    )
                _print_answer_result(ans_b0)

    # 2. B1, B2, P1 — Require ChromaDB vector index + Ollama embedding
    if strategy in ("B1", "B2", "P1", "ALL"):
        vec = VectorStore(repo_name=repo_name, path=cfg.index.chroma_path)
        if vec.count() == 0:
            console.print(
                f"[yellow]⚠ ChromaDB collection for '{repo_name}' is empty (0 vectors).[/yellow]\n"
                f"  Run [bold]uv run python scripts/step2_index.py {repo_name} --reset[/bold] "
                "first to test B1, B2, and P1."
            )
            return
        asyncio.run(
            _run_vector_strategies(
                repo_name=repo_name,
                graph=graph,
                question=question,
                plan=plan,
                strategy=strategy,
                top_k=top_k,
                max_hops=max_hops,
                generate_answer=generate_answer,
            )
        )


async def _run_vector_strategies(
    repo_name: str,
    graph,
    question: str,
    plan,
    strategy: str,
    top_k: int,
    max_hops: int,
    generate_answer: bool = False,
) -> None:
    from pygraph.config import get_settings
    from pygraph.generation.answerer import AnswerGenerator
    from pygraph.indexing.embedder import EmbeddingService
    from pygraph.indexing.metadata_store import MetadataStore
    from pygraph.indexing.vector_store import VectorStore
    from pygraph.retrieval.basic_graphrag import BasicGraphRetriever
    from pygraph.retrieval.relation_aware import RelationAwareGraphRetriever
    from pygraph.retrieval.vector_rag import VectorRetriever

    cfg = get_settings()
    vec = VectorStore(repo_name=repo_name, path=cfg.index.chroma_path)
    generator = AnswerGenerator() if generate_answer else None
    with MetadataStore(db_path=cfg.index.sqlite_path) as store:
        embedder = EmbeddingService()
        b1 = VectorRetriever(repo_name=repo_name, vec=vec, store=store, embedder=embedder)
        seeds = await b1.retrieve_seeds(question, top_k=top_k)

        # Free embedding model VRAM before loading qwen3:4b so the LLM runs 100% on GPU
        if generator is not None:
            await embedder.unload()

        if strategy in ("B1", "ALL"):
            res_b1 = await b1.retrieve(question, top_k=top_k, seed_chunks=seeds)
            _print_retrieval_result(res_b1)
            if generator is not None:
                with console.status(f"[cyan]Generating answer for B1 ({cfg.llm.model})…"):
                    ans_b1 = await generator.generate(
                        question, res_b1, graph=graph, repo_name=repo_name
                    )
                _print_answer_result(ans_b1)

        if strategy in ("B2", "ALL"):
            b2 = BasicGraphRetriever(
                repo_name=repo_name,
                graph=graph,
                store=store,
                vector_retriever=b1,
            )
            res_b2 = await b2.retrieve(
                question,
                seed_chunks=seeds,
                max_hops=max_hops,
                top_k=top_k,
            )
            _print_retrieval_result(res_b2)
            if generator is not None:
                with console.status(f"[cyan]Generating answer for B2 ({cfg.llm.model})…"):
                    ans_b2 = await generator.generate(
                        question, res_b2, graph=graph, repo_name=repo_name
                    )
                _print_answer_result(ans_b2)

        if strategy in ("P1", "ALL"):
            p1 = RelationAwareGraphRetriever(
                repo_name=repo_name,
                graph=graph,
                store=store,
                vector_retriever=b1,
            )
            res_p1 = await p1.retrieve(
                question,
                seed_chunks=seeds,
                plan=plan,
                top_k=top_k,
            )
            _print_retrieval_result(res_p1)
            if generator is not None:
                with console.status(f"[cyan]Generating answer for P1 ({cfg.llm.model})…"):
                    ans_p1 = await generator.generate(
                        question, res_p1, graph=graph, repo_name=repo_name
                    )
                _print_answer_result(ans_p1)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo_name", nargs="?", default=None, help="Repository name (default: minGPT)")
    parser.add_argument("-q", "--query", default=None, help="Single question to run and exit")
    parser.add_argument(
        "-s",
        "--strategy",
        choices=["B0", "B1", "B2", "P1", "ALL", "b0", "b1", "b2", "p1", "all"],
        default="ALL",
        help="Strategy to test (default: ALL)",
    )
    parser.add_argument("-k", "--top-k", type=int, default=5, help="Max evidence chunks (default: 5)")
    parser.add_argument("--hops", type=int, default=1, help="Max graph hops for B0/B2 (default: 1)")
    parser.add_argument(
        "--answer",
        action="store_true",
        help="Generate grounded answer + citation validation via Ollama (qwen3:4b)",
    )
    args = parser.parse_args()

    repo_name = args.repo_name or os.environ.get("PYGRAPH_REPO_NAME", "minGPT")
    cache_file = Path("data/cache") / f"graph_{repo_name}.pkl"
    if not cache_file.exists():
        console.print(
            f"[red]✗ Graph cache not found:[/red] {cache_file}\n"
            f"Run: [bold]uv run python scripts/step1_parse.py repos/{repo_name}[/bold]"
        )
        sys.exit(1)

    with open(cache_file, "rb") as fh:
        graph, chunks = pickle.load(fh)

    from pygraph.config import get_settings
    from pygraph.indexing.metadata_store import MetadataStore

    cfg = get_settings()
    with MetadataStore(db_path=cfg.index.sqlite_path) as store:
        if not store.get_indexed_chunk_ids(repo_name):
            store.upsert_chunks(chunks)

    if args.query:
        run_query_sync(
            repo_name=repo_name,
            graph=graph,
            question=args.query,
            strategy=args.strategy,
            top_k=args.top_k,
            max_hops=args.hops,
            generate_answer=args.answer,
        )
        return

    console.print(
        Panel(
            f"[bold]Repo:[/bold] {repo_name} ({len(graph.entities)} entities, "
            f"{graph.nx_graph.number_of_edges()} edges)\n"
            f"[bold]Strategy:[/bold] {args.strategy.upper()}  |  [bold]top_k:[/bold] {args.top_k}"
            f"  |  [bold]Answer:[/bold] {args.answer}\n"
            "Type a question and press Enter, or type [bold]exit[/bold] to quit.",
            title="[cyan]Step 3 — Compare Strategies (B0 / B1 / B2 / P1)[/cyan]",
            expand=False,
        )
    )

    while True:
        try:
            q = console.input("\n[bold magenta]Question>[/bold magenta] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit", "q"):
            break
        run_query_sync(
            repo_name=repo_name,
            graph=graph,
            question=q,
            strategy=args.strategy,
            top_k=args.top_k,
            max_hops=args.hops,
            generate_answer=args.answer,
        )


if __name__ == "__main__":
    main()
