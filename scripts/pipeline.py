"""Run pipeline steps in order.

Usage:
    uv run python scripts/pipeline.py [repo_path] [--reset]
    uv run python scripts/pipeline.py [repo_path] --steps 1,2
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from rich.console import Console
from rich.rule import Rule

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

console = Console()

STEP_NAMES = {
    1: "Parse & build graph",
    2: "Index (embed + store)",
}


def _header(step: int, total: int) -> None:
    console.print()
    console.print(Rule(f"[bold cyan]=== Step {step}/{total}: {STEP_NAMES[step]} ===[/bold cyan]"))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo_path", nargs="?", default=None, help="Path to the repository (default: repos/minGPT)")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing index before re-indexing (step 2)",
    )
    parser.add_argument(
        "--steps",
        default="1,2",
        help="Comma-separated list of steps to run (default: 1,2)",
    )
    args = parser.parse_args()

    try:
        steps = [int(s.strip()) for s in args.steps.split(",")]
    except ValueError:
        console.print(f"[red]✗ Invalid --steps value:[/red] {args.steps!r}")
        sys.exit(1)

    invalid = [s for s in steps if s not in STEP_NAMES]
    if invalid:
        console.print(f"[red]✗ Unknown steps:[/red] {invalid}. Valid: {list(STEP_NAMES.keys())}")
        sys.exit(1)

    repo_path = args.repo_path or os.environ.get("PYGRAPH_REPO", "repos/minGPT")
    repo_path_obj = Path(repo_path).resolve()
    repo_name = repo_path_obj.name

    os.environ["PYGRAPH_REPO"] = str(repo_path_obj)
    os.environ["PYGRAPH_REPO_NAME"] = repo_name

    total_steps = len(steps)
    console.print(
        f"\n[bold]pygraph pipeline[/bold]  repo=[cyan]{repo_name}[/cyan]  "
        f"steps=[cyan]{steps}[/cyan]\n"
    )

    for idx, step in enumerate(steps, 1):
        _header(idx, total_steps)

        try:
            if step == 1:
                import scripts.step1_parse as step1
                step1.run(repo_path=str(repo_path_obj))

            elif step == 2:
                import scripts.step2_index as step2
                step2.run(
                    repo_name=repo_name,
                    reset=args.reset,
                )

        except Exception as exc:
            console.print(f"\n[red bold]✗ Step {step} failed:[/red bold] {exc}")
            console.print_exception(show_locals=False)
            console.print("[red]Pipeline aborted.[/red]")
            sys.exit(1)

    console.print()
    console.print(Rule("[bold green]Pipeline complete[/bold green]"))


if __name__ == "__main__":
    main()
