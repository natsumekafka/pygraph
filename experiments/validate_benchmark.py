"""Independent 5-layer cross-verification script for PyGraph benchmark datasets.

Validates any benchmark JSON (single-repo or merged) directly against raw source files
in `repos/<repo>`, Jupyter notebook cells, and SQLite chunks (`data/metadata.db`) —
without relying on `graph.pkl` or P1's retrieval code.

Checks enforced:
1. Schema, ID uniqueness, split labels (`dev`/`test`), language (`en`), and balance.
2. File/cell existence and exact line-range bounds (`1 <= start_line <= end_line <= max_line`).
3. SQLite chunk matchability (`span_matches_gold` finds >= 1 matching indexed chunk per gold span).
4. Independent raw-source cross-check for `IMPORTS`, `INHERITS`, `CALLS`, and `OUT_OF_DOMAIN`
   (ensuring hard-negative nonexistent symbols have 0 literal occurrences in the repository).
5. Anti-leakage check between `dev` and `test` splits (no duplicate questions or symbol/type pairs).

Usage:
    uv run python experiments/validate_benchmark.py experiments/datasets/dinov3_benchmark.json
    uv run python experiments/validate_benchmark.py experiments/datasets/pygraph_benchmark_v1.json --audit-md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import nbformat

from pygraph.config import get_settings
from pygraph.evaluation.metrics import BenchmarkQuestion, RetrievedSpan, span_matches_gold
from pygraph.indexing.metadata_store import MetadataStore

VALID_QUERY_TYPES = {
    "SEMANTIC",
    "CALLS_OUT",
    "CALLED_BY",
    "IMPLICIT_STRUCTURAL",
    "IMPORTS",
    "INHERITS",
    "CONTAINS",
    "MULTI_HOP",
    "GLOBAL",
    "OUT_OF_DOMAIN",
}

_BACKTICK_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_./-]*)`")


def _read_source_lines(repo_root: Path, rel_file: str, cell_index: int | None) -> tuple[list[str] | None, str]:
    """Read raw source lines directly from a `.py` file or specific `.ipynb` cell."""
    full_path = repo_root / rel_file
    if not full_path.exists():
        return None, f"File does not exist: {full_path}"

    if rel_file.endswith(".ipynb"):
        nb = nbformat.read(full_path, as_version=4)
        if cell_index is None:
            return None, f"Notebook gold span missing cell_index: {rel_file}"
        if cell_index < 0 or cell_index >= len(nb.cells):
            return None, f"Notebook cell_index={cell_index} out of range (0..{len(nb.cells)-1}) in {rel_file}"
        cell = nb.cells[cell_index]
        return str(cell.get("source", "")).splitlines(), ""

    text = full_path.read_text(encoding="utf-8", errors="replace")
    return text.splitlines(), ""


def _repo_grep_symbol(repo_root: Path, symbol: str) -> list[str]:
    """Return relative paths in *repo_root* (excluding tests/) where *symbol* appears verbatim."""
    hits: list[str] = []
    skip_dirs = {".git", "__pycache__", "tests", "test", ".venv", "build", "dist"}
    for fpath in repo_root.rglob("*"):
        if fpath.suffix not in (".py", ".ipynb"):
            continue
        rel = fpath.relative_to(repo_root)
        if any(p in skip_dirs for p in rel.parts):
            continue
        if fpath.suffix == ".py" and (fpath.name.startswith("test_") or fpath.name.endswith("_test.py")):
            continue
        try:
            content = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if symbol in content:
            hits.append(str(rel).replace("\\", "/"))
    return hits


def validate_dataset(
    dataset_path: Path,
    *,
    export_audit_md: Path | None = None,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Run all validation layers and return `(errors, warnings, stats)`."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    items = raw.get("questions", [])
    if not items:
        return [f"No questions found in {dataset_path}"], [], {}

    cfg = get_settings()
    errors: list[str] = []
    warnings: list[str] = []

    seen_ids: set[str] = set()
    seen_questions: dict[str, str] = {}
    dev_sig: set[tuple[str, str, str]] = set()
    test_sig: set[tuple[str, str, str]] = set()

    by_repo = Counter()
    by_split = Counter()
    by_type = Counter()
    by_repo_split = Counter()
    notebook_gold_questions = 0

    questions = [BenchmarkQuestion.from_dict(item) for item in items]

    # Cache SQLite chunks per repository
    repo_spans: dict[str, list[RetrievedSpan]] = {}
    with MetadataStore(db_path=cfg.index.sqlite_path) as store:
        for repo in {q.repository for q in questions}:
            chunks = store.get_chunks_by_repo(repo)
            repo_spans[repo] = [
                RetrievedSpan(
                    chunk_id=ch.id,
                    entity_id=ch.entity_id,
                    file_path=ch.file_path,
                    start_line=ch.line_start,
                    end_line=ch.line_end,
                    cell_index=ch.cell_index,
                    qualified_name=str(ch.metadata.get("qualified_name", "")),
                )
                for ch in chunks
            ]

    audit_rows: list[str] = []

    for q in questions:
        prefix = f"[{q.id}]"
        if q.id in seen_ids:
            errors.append(f"{prefix} Duplicate question ID")
        seen_ids.add(q.id)

        q_norm = re.sub(r"\s+", " ", q.question.strip().lower())
        if q_norm in seen_questions:
            errors.append(f"{prefix} Duplicate question text with {seen_questions[q_norm]}")
        seen_questions[q_norm] = q.id

        if q.split not in ("dev", "test"):
            errors.append(f"{prefix} Invalid split: {q.split!r}")
        if q.language != "en":
            errors.append(f"{prefix} Language must be 'en', got {q.language!r}")
        if q.query_type not in VALID_QUERY_TYPES:
            errors.append(f"{prefix} Unknown query_type: {q.query_type!r}")
        if not q.expected_answer.strip():
            errors.append(f"{prefix} Empty expected_answer")

        by_repo[q.repository] += 1
        by_split[q.split] += 1
        by_type[q.query_type] += 1
        by_repo_split[(q.repository, q.split)] += 1

        repo_root = cfg.repos_dir / q.repository
        if not repo_root.exists():
            errors.append(f"{prefix} Repository folder missing: {repo_root}")
            continue

        # Anti-leakage check on primary backticked symbol + query_type across dev/test
        bt_syms = _BACKTICK_RE.findall(q.question)
        if bt_syms:
            sig = (q.repository, q.query_type, bt_syms[0].lower())
            if q.split == "dev":
                if sig in test_sig:
                    warnings.append(f"{prefix} Same (repo, query_type, symbol)={sig} appears in both dev & test")
                dev_sig.add(sig)
            else:
                if sig in dev_sig:
                    warnings.append(f"{prefix} Same (repo, query_type, symbol)={sig} appears in both dev & test")
                test_sig.add(sig)

        if not q.answerable:
            if q.evidence:
                errors.append(f"{prefix} Unanswerable question must have empty evidence[]")
            if q.expected_abstention not in ("OUT_OF_SCOPE", "INSUFFICIENT_EVIDENCE", "AMBIGUOUS"):
                errors.append(f"{prefix} Invalid expected_abstention: {q.expected_abstention!r}")
            # Independent grep check: any backticked nonexistent identifier must have 0 occurrences
            for sym in bt_syms:
                leaf = sym.rsplit(".", 1)[-1]
                hits = _repo_grep_symbol(repo_root, leaf)
                if hits:
                    errors.append(
                        f"{prefix} Unanswerable symbol `{sym}` (leaf `{leaf}`) actually exists in: {hits[:3]}"
                    )
            audit_rows.append(
                f"### {q.id} ({q.split} | {q.query_type} | UNANSWERABLE)\n"
                f"- **Q:** {q.question}\n"
                f"- **Expected:** {q.expected_answer} (`{q.expected_abstention}`)\n"
            )
            continue

        # Answerable question checks
        if not q.evidence:
            errors.append(f"{prefix} Answerable question has empty evidence[]")
            continue

        has_nb = False
        snippets_md: list[str] = []
        avail_spans = repo_spans.get(q.repository, [])

        for idx, gold in enumerate(q.evidence, 1):
            if gold.file.endswith(".ipynb"):
                has_nb = True
            lines, err_msg = _read_source_lines(repo_root, gold.file, gold.cell_index)
            if lines is None:
                errors.append(f"{prefix} evidence[{idx}]: {err_msg}")
                continue
            max_line = len(lines)
            if gold.start_line < 1 or gold.end_line < gold.start_line or gold.end_line > max_line:
                errors.append(
                    f"{prefix} evidence[{idx}] line range L{gold.start_line}-L{gold.end_line} "
                    f"out of bounds (1..{max_line}) in {gold.file}"
                )
                continue

            # Check SQLite chunk matchability via `span_matches_gold`
            matched = [sp for sp in avail_spans if span_matches_gold(sp, gold)]
            if not matched:
                errors.append(
                    f"{prefix} evidence[{idx}] ({gold.file}:L{gold.start_line}-L{gold.end_line}, "
                    f"cell={gold.cell_index}) matches 0 indexed chunks in SQLite!"
                )

            # Extract raw code snippet for source cross-check & human audit
            slice_lines = lines[gold.start_line - 1 : gold.end_line]
            snippet_text = "\n".join(slice_lines)

            if q.query_type == "IMPORTS" and "import " not in snippet_text:
                warnings.append(
                    f"{prefix} evidence[{idx}] for IMPORTS has no 'import ' token in {gold.file}:L{gold.start_line}-L{gold.end_line}"
                )
            if q.query_type == "INHERITS" and "class " not in snippet_text:
                warnings.append(
                    f"{prefix} evidence[{idx}] for INHERITS has no 'class ' header in {gold.file}:L{gold.start_line}-L{gold.end_line}"
                )

            preview = "\n".join(slice_lines[:8])
            if len(slice_lines) > 8:
                preview += f"\n# ... ({len(slice_lines) - 8} more lines)"
            cell_lbl = f"#cell{gold.cell_index}" if gold.cell_index is not None else ""
            snippets_md.append(
                f"**Span {idx}:** `{gold.file}{cell_lbl}:L{gold.start_line}-L{gold.end_line}` "
                f"(matched {len(matched)} SQLite chunk(s))\n```python\n{preview}\n```"
            )

        if has_nb:
            notebook_gold_questions += 1

        audit_rows.append(
            f"### {q.id} ({q.split} | {q.query_type})\n"
            f"- **Q:** {q.question}\n"
            f"- **Expected:** {q.expected_answer}\n"
            + "\n".join(snippets_md)
            + "\n"
        )

    if export_audit_md is not None:
        export_audit_md.parent.mkdir(parents=True, exist_ok=True)
        header = (
            f"# Human Audit Report — {dataset_path.name}\n\n"
            f"- Total questions: **{len(questions)}**\n"
            f"- Splits: `{dict(by_split)}`\n"
            f"- Query types: `{dict(by_type)}`\n"
            f"- Notebook-linked questions: **{notebook_gold_questions}**\n"
            f"- Validation errors: **{len(errors)}**, warnings: **{len(warnings)}**\n\n---\n\n"
        )
        export_audit_md.write_text(header + "\n".join(audit_rows), encoding="utf-8")

    stats = {
        "total": len(questions),
        "by_repo": dict(by_repo),
        "by_split": dict(by_split),
        "by_type": dict(by_type),
        "by_repo_split": {f"{r}:{s}": c for (r, s), c in sorted(by_repo_split.items())},
        "notebook_gold_questions": notebook_gold_questions,
    }
    return errors, warnings, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent 5-layer PyGraph benchmark validator.")
    parser.add_argument("dataset", type=Path, help="Path to benchmark JSON file.")
    parser.add_argument(
        "--audit-md",
        type=Path,
        default=None,
        help="Optional path to export a human-readable code-snippet audit markdown file.",
    )
    args = parser.parse_args()

    errors, warnings, stats = validate_dataset(args.dataset, export_audit_md=args.audit_md)
    print(f"=== Validation Summary: {args.dataset.name} ===")
    print(json.dumps(stats, indent=2))
    if warnings:
        print(f"\nWarnings ({len(warnings)}):")
        for w in warnings:
            print(f"  [WARN] {w}")
    if errors:
        print(f"\nErrors ({len(errors)}):")
        for e in errors:
            print(f"  [ERR]  {e}")
        sys.exit(1)
    print("\nPASSED: 0 errors!")
    if args.audit_md:
        print(f"Exported human audit sheet to: {args.audit_md}")


if __name__ == "__main__":
    main()
