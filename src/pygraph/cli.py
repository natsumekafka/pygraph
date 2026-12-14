"""CLI entry point for PyGraph."""

from __future__ import annotations

import asyncio

import click
from rich.console import Console

console = Console()


@click.group()
@click.version_option()
def app() -> None:
    """PyGraph — GraphRAG Q&A system for Python AI/research repositories."""
    pass


# ---------------------------------------------------------------------------
# index
# ---------------------------------------------------------------------------

@app.command()
@click.argument("repo_path")
@click.option("--name", "-n", default=None,
              help="Repo name used as index key (default: folder name).")
@click.option("--reset", is_flag=True, default=False,
              help="Delete existing index for this repo before re-indexing.")
def index(
    repo_path: str,
    name: str | None,
    reset: bool,
) -> None:
    """Index a Python repository for Q&A.

    REPO_PATH  Path to the repository root to index.
    """
    from pathlib import Path

    from pygraph.graph.builder import GraphBuilder
    from pygraph.indexing.pipeline import IndexingPipeline

    repo = Path(repo_path).resolve()
    if not repo.exists():
        console.print(f"[bold red]Error:[/] path not found: {repo}")
        raise SystemExit(1)

    repo_name = name or repo.name

    console.print("[bold green]PyGraph index[/]")
    console.print(f"  repo      : {repo}")
    console.print(f"  name      : [cyan]{repo_name}[/]")
    console.print(f"  reset     : {reset}")
    console.print()

    # 1. Parse repo → graph + chunks
    with console.status("Parsing repository…"):
        builder = GraphBuilder(repo_name=repo_name)
        graph, chunks = builder.build(repo)

    console.print(
        f"  [green]✓[/] Parsed: "
        f"{len(graph.entities)} entities, {len(chunks)} chunks"
    )

    # 2. Indexing pipeline (embed + store)
    pipeline = IndexingPipeline()

    async def _run() -> None:
        result = await pipeline.run(
            graph,
            chunks,
            repo_name=repo_name,
            reset=reset,
        )
        if result.errors:
            for err in result.errors:
                console.print(f"  [yellow]⚠[/]  {err}")
        console.print(f"\n[bold green]Done![/] {result}")

    asyncio.run(_run())


if __name__ == "__main__":
    app()
