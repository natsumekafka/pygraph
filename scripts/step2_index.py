"""Step 2: Embed code chunks and store them in ChromaDB + SQLite.

Usage:
    uv run python scripts/step2_index.py [repo_name] [--reset]

Reads:
    data/cache/graph_{repo_name}.pkl  — written by step1_parse.py

Output:
    data/chroma/           — vector embeddings (ChromaDB)
    data/metadata.db       — chunk metadata (SQLite)
"""

from __future__ import annotations

import asyncio
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, "src")

from rich.console import Console
from rich.panel import Panel

console = Console()


def run(
    repo_name: str | None = None,
    reset: bool = False,
) -> None:
    """Load graph from cache → run IndexingPipeline → store embeddings."""
    from pygraph.indexing.pipeline import IndexingPipeline

    repo_name = repo_name or os.environ.get("PYGRAPH_REPO_NAME", "minGPT")

    cache_file = Path("data/cache") / f"graph_{repo_name}.pkl"
    if not cache_file.exists():
        console.print(
            f"[red]✗ Cache file not found:[/red] {cache_file}\n"
            "Run step1_parse.py first."
        )
        sys.exit(1)

    console.print(
        Panel(
            f"[bold]Repo:[/bold] {repo_name}\n"
            f"[bold]Reset index:[/bold] {reset}",
            title="[cyan]Step 2 — Index (Embed + Store)[/cyan]",
            expand=False,
        )
    )

    with console.status("[cyan]Loading graph from cache…"):
        with open(cache_file, "rb") as fh:
            graph, chunks = pickle.load(fh)

    console.print(
        f"Loaded graph: [green]{len(graph.entities)}[/green] entities, "
        f"[green]{len(chunks)}[/green] chunks"
    )

    pipeline = IndexingPipeline()
    with console.status("[cyan]Indexing…"):
        result = asyncio.run(
            pipeline.run(
                graph,
                chunks,
                repo_name=repo_name,
                reset=reset,
            )
        )

    console.print(f"[green]✓[/green] {result}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_name", nargs="?", default=None, help="Repository name (e.g. minGPT)")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing index before re-indexing",
    )
    args = parser.parse_args()

    run(
        repo_name=args.repo_name,
        reset=args.reset,
    )


if __name__ == "__main__":
    main()
