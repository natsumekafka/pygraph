"""Unified CLI entry point for PyGraph (parse, index, search, eval, visualize)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import click
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table

console = Console()


# ---------------------------------------------------------------------------
# Rendering helpers for interactive/CLI search
# ---------------------------------------------------------------------------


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
        console.print(
            Panel("[yellow]No evidence chunks retrieved.[/yellow]", title=header, expand=False)
        )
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


async def run_search_query(
    *,
    repo_name: str,
    graph,
    store,
    vec,
    embedder,
    question: str,
    strategy: str = "ALL",
    top_k: int = 5,
    max_hops: int = 1,
    generate_answer: bool = False,
) -> None:
    """Run one or all retrieval strategies (Phase A) then optional LLM generation (Phase B)."""
    from pygraph.config import get_settings
    from pygraph.generation.answerer import AnswerGenerator
    from pygraph.retrieval.b1_vector_rag import VectorRetriever
    from pygraph.retrieval.b2_hybrid_rag import HybridRetriever
    from pygraph.retrieval.b3_ego_graphrag import BasicGraphRetriever
    from pygraph.retrieval.b4_hipporag_ppr import PPRGraphRetriever
    from pygraph.retrieval.p1_relation_aware import RelationAwareGraphRetriever
    from pygraph.retrieval.query_intent import QueryIntentClassifier

    cfg = get_settings()
    strat_upper = strategy.upper()
    classifier = QueryIntentClassifier()
    plan = classifier.classify(question, graph=graph)

    results = []

    # Phase A: Retrieval (all vector queries happen before loading the LLM)
    if strat_upper == "P1_NO_VECTOR":
        p1_nv = RelationAwareGraphRetriever(
            repo_name=repo_name, graph=graph, store=store, use_vector_seed=False
        )
        res_nv = await p1_nv.retrieve(question, plan=plan, top_k=top_k)
        _print_retrieval_result(res_nv)
        results.append(res_nv)

    if strat_upper in ("B1", "B2", "B3", "B4", "P1", "ALL"):
        if vec.count() == 0:
            console.print(
                f"[yellow]⚠ ChromaDB collection for '{repo_name}' is empty (0 vectors).[/yellow]\n"
                f"  Run [bold]uv run pygraph index {repo_name} --reset[/bold] first."
            )
        else:
            b1 = VectorRetriever(repo_name=repo_name, vec=vec, store=store, embedder=embedder)
            seeds = await b1.retrieve_seeds(question, top_k=top_k)

            if strat_upper in ("B1", "ALL"):
                res_b1 = await b1.retrieve(question, top_k=top_k, seed_chunks=seeds)
                _print_retrieval_result(res_b1)
                results.append(res_b1)

            if strat_upper in ("B2", "ALL"):
                b2 = HybridRetriever(repo_name=repo_name, store=store, vector_retriever=b1)
                res_b2 = await b2.retrieve(question, seed_chunks=seeds, top_k=top_k)
                _print_retrieval_result(res_b2)
                results.append(res_b2)

            if strat_upper in ("B3", "ALL"):
                b3 = BasicGraphRetriever(
                    repo_name=repo_name, graph=graph, store=store, vector_retriever=b1
                )
                res_b3 = await b3.retrieve(
                    question, seed_chunks=seeds, max_hops=max_hops, top_k=top_k
                )
                _print_retrieval_result(res_b3)
                results.append(res_b3)

            if strat_upper in ("B4", "ALL"):
                b4 = PPRGraphRetriever(
                    repo_name=repo_name, graph=graph, store=store, vector_retriever=b1
                )
                res_b4 = await b4.retrieve(question, seed_chunks=seeds, top_k=top_k)
                _print_retrieval_result(res_b4)
                results.append(res_b4)

            if strat_upper in ("P1", "ALL"):
                p1 = RelationAwareGraphRetriever(
                    repo_name=repo_name, graph=graph, store=store, vector_retriever=b1
                )
                res_p1 = await p1.retrieve(question, seed_chunks=seeds, plan=plan, top_k=top_k)
                _print_retrieval_result(res_p1)
                results.append(res_p1)

    # Phase B: Unload embedding model once, then generate answers on GPU
    if generate_answer and results:
        if strat_upper in ("B1", "B2", "B3", "B4", "P1", "ALL"):
            await embedder.unload()
        generator = AnswerGenerator()
        for res in results:
            with console.status(
                f"[cyan]Generating answer for {res.strategy} ({cfg.llm.model})…"
            ):
                ans = await generator.generate(
                    question, res, graph=graph, repo_name=repo_name
                )
            _print_answer_result(ans)


# ---------------------------------------------------------------------------
# Click CLI Application
# ---------------------------------------------------------------------------


@click.group()
@click.version_option()
def app() -> None:
    """PyGraph — Relation-Aware GraphRAG Q&A system for Python repositories."""
    from pygraph.config import configure_logging

    configure_logging()


@app.command()
@click.argument("repo_path")
@click.option("--name", "-n", default=None, help="Repository name key (default: folder name).")
def parse(repo_path: str, name: str | None) -> None:
    """Parse a repository and save its KnowledgeGraph + chunks to cache."""
    from pygraph.graph.builder import GraphBuilder
    from pygraph.graph.storage import save_graph_cache

    repo = Path(repo_path).resolve()
    if not repo.exists():
        console.print(f"[bold red]Error:[/] path not found: {repo}")
        raise SystemExit(1)

    repo_name = name or repo.name
    with console.status(f"[cyan]Parsing {repo_name}…"):
        builder = GraphBuilder(repo_name=repo_name)
        graph, chunks = builder.build(repo)

    cache_file = save_graph_cache(repo_name, graph, chunks)
    table = Table(title=f"Graph Summary — {repo_name}", header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")
    table.add_row("Entities", str(len(graph.entities)))
    table.add_row("Relations (edges)", str(graph.nx_graph.number_of_edges()))
    table.add_row("Code chunks", str(len(chunks)))
    console.print(table)
    console.print(f"[green]✓[/green] Saved graph cache to [bold]{cache_file}[/bold]")


@app.command()
@click.argument("target")
@click.option("--name", "-n", default=None, help="Repository name key (default: folder/target name).")
@click.option("--reset", is_flag=True, default=False, help="Delete existing index before re-indexing.")
def index(target: str, name: str | None, reset: bool) -> None:
    """Index a repository into ChromaDB + SQLite.

    TARGET may be a path to a repository root (will parse & cache first) or
    an already-parsed repository name in `data/cache/`.
    """
    from pygraph.graph.builder import GraphBuilder
    from pygraph.graph.storage import load_graph_cache, save_graph_cache
    from pygraph.indexing.pipeline import IndexingPipeline

    target_path = Path(target)
    if target_path.exists() and target_path.is_dir():
        repo = target_path.resolve()
        repo_name = name or repo.name
        with console.status(f"[cyan]Parsing {repo_name}…"):
            builder = GraphBuilder(repo_name=repo_name)
            graph, chunks = builder.build(repo)
        cache_file = save_graph_cache(repo_name, graph, chunks)
        console.print(
            f"  [green]✓[/] Parsed & cached ({len(graph.entities)} entities, "
            f"{len(chunks)} chunks) → {cache_file}"
        )
    else:
        repo_name = name or target
        try:
            graph, chunks = load_graph_cache(repo_name)
        except FileNotFoundError as exc:
            console.print(f"[bold red]Error:[/] {exc}")
            raise SystemExit(1) from exc
        console.print(
            f"  [green]✓[/] Loaded cached graph for [cyan]{repo_name}[/] "
            f"({len(graph.entities)} entities, {len(chunks)} chunks)"
        )

    pipeline = IndexingPipeline()

    async def _run() -> None:
        result = await pipeline.run(graph, chunks, repo_name=repo_name, reset=reset)
        for err in result.errors:
            console.print(f"  [yellow]⚠[/]  {err}")
        console.print(f"\n[bold green]Done![/] {result}")

    asyncio.run(_run())


@app.command()
@click.argument("repo_name")
@click.option("-q", "--query", default=None, help="Single question to run and exit.")
@click.option(
    "-s",
    "--strategy",
    type=click.Choice(["B1", "B2", "B3", "B4", "P1", "P1_no_vector", "ALL"], case_sensitive=False),
    default="ALL",
    help="Retrieval strategy (B1=Dense, B2=Hybrid, B3=Ego-Graph, B4=HippoRAG, P1=Relation-Aware).",
)
@click.option("-k", "--top-k", type=int, default=5, help="Maximum evidence chunks.")
@click.option("--hops", type=int, default=1, help="Max graph hops for B3.")
@click.option("--answer", is_flag=True, default=False, help="Generate grounded answer via Ollama.")
def search(
    repo_name: str,
    query: str | None,
    strategy: str,
    top_k: int,
    hops: int,
    answer: bool,
) -> None:
    """Query a repository interactively or with a single question (B1–B4 / P1)."""
    from pygraph.config import get_settings
    from pygraph.graph.storage import load_graph_cache
    from pygraph.indexing.embedder import EmbeddingService
    from pygraph.indexing.metadata_store import MetadataStore
    from pygraph.indexing.vector_store import VectorStore

    try:
        graph, _ = load_graph_cache(repo_name)
    except FileNotFoundError as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        raise SystemExit(1) from exc

    cfg = get_settings()
    embedder = EmbeddingService()
    vec = VectorStore(
        repo_name=repo_name,
        path=cfg.index.chroma_path,
        embedding_model=cfg.embedding.model,
    )

    with MetadataStore(db_path=cfg.index.sqlite_path) as store:
        if query:
            asyncio.run(
                run_search_query(
                    repo_name=repo_name,
                    graph=graph,
                    store=store,
                    vec=vec,
                    embedder=embedder,
                    question=query,
                    strategy=strategy,
                    top_k=top_k,
                    max_hops=hops,
                    generate_answer=answer,
                )
            )
            return

        console.print(
            Panel(
                f"[bold]Repo:[/bold] {repo_name} ({len(graph.entities)} entities, "
                f"{graph.nx_graph.number_of_edges()} edges)\n"
                f"[bold]Strategy:[/bold] {strategy.upper()}  |  [bold]top_k:[/bold] {top_k}"
                f"  |  [bold]Answer:[/bold] {answer}\n"
                "Type a question and press Enter, or type [bold]exit[/bold] to quit.",
                title="[cyan]PyGraph Interactive Search (B1–B4 / P1)[/cyan]",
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
            asyncio.run(
                run_search_query(
                    repo_name=repo_name,
                    graph=graph,
                    store=store,
                    vec=vec,
                    embedder=embedder,
                    question=q,
                    strategy=strategy,
                    top_k=top_k,
                    max_hops=hops,
                    generate_answer=answer,
                )
            )


@app.command(name="eval")
@click.option(
    "--dataset",
    required=True,
    help="Path to benchmark JSON dataset.",
)
@click.option(
    "--split",
    type=click.Choice(["all", "dev", "test"]),
    default="all",
    help="Dataset split to evaluate.",
)
@click.option(
    "--config",
    "config_path",
    default=None,
    help="Optional experiment YAML config (e.g. experiments/configs/baseline_experiment.yaml).",
)
@click.option(
    "--strategies",
    default=None,
    help="Comma-separated strategies (default from YAML or B1,B2,B3,B4,P1 + ablations).",
)
@click.option("--top-k", type=int, default=None, help="Top-k retrieval limit.")
@click.option("--hops", type=int, default=None, help="Max graph hops for B3.")
@click.option(
    "--with-generation",
    is_flag=True,
    default=False,
    help="Also run LLM answer generation, citation validation, and abstention metrics.",
)
@click.option("--output", default=None, help="Output JSON report path.")
def eval_cmd(
    dataset: str,
    split: str,
    config_path: str | None,
    strategies: str | None,
    top_k: int | None,
    hops: int | None,
    with_generation: bool,
    output: str | None,
) -> None:
    """Run automated retrieval, efficiency, and grounding benchmark experiments."""
    from pygraph.evaluation.runner import run_experiment_cli

    strat_list = [s.strip() for s in strategies.split(",") if s.strip()] if strategies else None
    run_experiment_cli(
        dataset=dataset,
        split=split,
        strategies=strat_list,
        top_k=top_k,
        max_hops=hops,
        config_path=config_path,
        with_generation=with_generation,
        output=output,
    )


@app.command()
@click.argument("repo_name")
@click.option("--physics/--no-physics", default=True, help="Enable/disable physics simulation.")
@click.option(
    "--include-external/--no-external",
    default=True,
    help="Include/exclude external/unresolved stub nodes.",
)
def visualize(repo_name: str, physics: bool, include_external: bool) -> None:
    """Export an interactive HTML Knowledge Graph to `visualize/graph_<repo>.html`."""
    from pygraph.visualization.graph_html import load_or_build_graph, visualize_graph_html

    graph, _ = load_or_build_graph(repo_name)
    visualize_graph_html(
        graph,
        repo_name,
        physics=physics,
        include_external=include_external,
    )


@app.command()
@click.option("--host", default="127.0.0.1", show_default=True, help="Host interface to bind.")
@click.option("--port", "-p", type=int, default=8000, show_default=True, help="Port to listen on.")
def web(host: str, port: int) -> None:
    """Launch the PyGraph interactive web demo (KG Explorer + Relation-Aware Q&A)."""
    import uvicorn

    from pygraph.web.server import create_app

    console.print(
        Panel(
            f"[bold cyan]PyGraph Interactive Web Demo[/bold cyan]\n"
            f"URL: [bold green]http://{host}:{port}[/bold green]\n"
            "Paste any GitHub Python repo URL or pick an indexed repo to explore its Code KG & Q&A.",
            border_style="cyan",
            expand=False,
        )
    )
    uvicorn.run(create_app(), host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
