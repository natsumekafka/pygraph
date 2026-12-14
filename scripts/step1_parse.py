"""Step 1: Parse a repository and build the knowledge graph.

Usage:
    uv run python scripts/step1_parse.py [repo_path]

Output:
    data/cache/graph_{repo_name}.pkl  — pickled (graph, chunks) tuple
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, "src")

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


def run(repo_path: str | None = None) -> tuple:
    """Parse repo → build graph → save to cache.

    Returns:
        (graph, chunks) tuple (also persisted to data/cache/).
    """
    from pygraph.graph.builder import GraphBuilder

    repo_path = repo_path or os.environ.get("PYGRAPH_REPO", "repos/minGPT")
    repo_path_obj = Path(repo_path).resolve()
    repo_name = repo_path_obj.name

    console.print(
        Panel(
            f"[bold]Repo:[/bold] {repo_path_obj}",
            title="[cyan]Step 1 — Parse & Build Graph[/cyan]",
            expand=False,
        )
    )

    builder = GraphBuilder(repo_name=repo_name)
    with console.status("[cyan]Building graph…"):
        graph, chunks = builder.build(repo_path_obj)

    table = Table(title="Graph Summary", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")
    table.add_row("Entities", str(len(graph.entities)))
    table.add_row("Relations (edges)", str(graph.nx_graph.number_of_edges()))
    table.add_row("Code chunks", str(len(chunks)))
    console.print(table)

    cache_dir = Path("data/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"graph_{repo_name}.pkl"

    with open(cache_file, "wb") as fh:
        pickle.dump((graph, chunks), fh)

    console.print(f"[green]✓[/green] Saved to [bold]{cache_file}[/bold]")
    return graph, chunks


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_path", nargs="?", default=None, help="Path to the repository")
    args = parser.parse_args()

    run(repo_path=args.repo_path)


if __name__ == "__main__":
    main()
