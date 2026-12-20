"""Jupyter Notebook parser for .ipynb files."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import nbformat
from loguru import logger

from pygraph.config import get_settings
from pygraph.models import (
    CellEntity,
    CodeChunk,
    Entity,
    EntityType,
    NotebookEntity,
    Relation,
    RelationType,
    ResolutionStatus,
)
from pygraph.parsers.python_parser import (
    PythonParser,
    _collect_type_bindings,
    normalize_rel_path,
)

# Cell magics whose body is still valid Python code after commenting out the `%%...` header
_PYTHON_CELL_MAGICS = frozenset(
    {"time", "timeit", "capture", "prun", "debug", "python", "python3"}
)

# Trailing IPython introspection syntax on a standalone expression line, e.g. `model.forward?`
_TRAILING_HELP_RE = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_.]*\?{1,2}\s*$")


def _sanitize_ipython_cell(source: str) -> tuple[str, bool]:
    """Sanitize IPython magic/shell/help lines while preserving line numbers.

    Returns:
        ``(sanitized_source, is_python)`` where ``is_python`` is False when the cell
        begins with a non-Python cell magic (e.g. ``%%bash``, ``%%html``, ``%%writefile``).
    """
    lines = source.splitlines()

    # Check if the first non-empty line is a cell magic (`%%name ...`)
    for line in lines:
        stripped = line.lstrip()
        if not stripped:
            continue
        if stripped.startswith("%%"):
            magic_name = stripped[2:].split(None, 1)[0].strip().lower()
            if magic_name not in _PYTHON_CELL_MAGICS:
                return "", False
        break

    out_lines: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith(("%", "!", "?")) or _TRAILING_HELP_RE.match(line):
            out_lines.append(f"# [ipython-magic] {line}")
        else:
            out_lines.append(line)
    return "\n".join(out_lines), True


class NotebookParser:
    """
    Parse a Jupyter Notebook `.ipynb` file into entities, relations, and chunks.

    Strategy:
    - Notebook → NotebookEntity (`<repo>::<rel_path>`)
    - Each non-empty code cell → CellEntity (`<repo>::<rel_path>::cell::<idx>`)
    - Consecutive preceding markdown cells are concatenated as `narrative_context`.
    - Sub-parse Python code cell AST once under `container_id=cell_id` with
      `create_module_entity=False` so symbols never collide across cells.
    """

    def __init__(
        self,
        repo_name: str = "",
        repo_root: str | Path | None = None,
        *,
        chunk_max_lines: int | None = None,
        chunk_overlap_lines: int | None = None,
    ) -> None:
        idx_cfg = get_settings().index
        self.repo_name = repo_name
        self.repo_root = Path(repo_root).resolve() if repo_root else None
        self.chunk_max_lines = max(
            10,
            chunk_max_lines if chunk_max_lines is not None else idx_cfg.chunk_max_lines,
        )
        overlap = (
            chunk_overlap_lines
            if chunk_overlap_lines is not None
            else idx_cfg.chunk_overlap_lines
        )
        self.chunk_overlap_lines = max(0, min(overlap, self.chunk_max_lines // 2))
        self._py_parser = PythonParser(
            repo_name=repo_name,
            repo_root=self.repo_root,
            chunk_max_lines=self.chunk_max_lines,
            chunk_overlap_lines=self.chunk_overlap_lines,
        )

    def _emit_cell_chunks(
        self,
        *,
        cell_id: str,
        cell_source: str,
        description: str,
        rel_path: str,
        stem: str,
        cell_index: int,
    ) -> list[CodeChunk]:
        """Emit one or more bounded CodeChunks for a code cell, preserving exact lines."""
        lines = cell_source.splitlines()
        if not lines:
            return []
        base_meta = {"symbol_name": f"{stem}_cell_{cell_index}", "qualified_name": f"cell.{cell_index}"}
        if len(lines) <= self.chunk_max_lines:
            return [
                CodeChunk(
                    id=f"chunk::{cell_id}",
                    entity_id=cell_id,
                    entity_type=EntityType.CELL,
                    content=cell_source,
                    description=description,
                    file_path=rel_path,
                    line_start=1,
                    line_end=len(lines),
                    repo_name=self.repo_name,
                    context=stem,
                    cell_index=cell_index,
                    entity_ids=[cell_id],
                    metadata=dict(base_meta),
                )
            ]

        out: list[CodeChunk] = []
        step = max(1, self.chunk_max_lines - self.chunk_overlap_lines)
        part_idx = 0
        for start_offset in range(0, len(lines), step):
            sub_lines = lines[start_offset : start_offset + self.chunk_max_lines]
            if not sub_lines:
                break
            sub_start = 1 + start_offset
            sub_end = sub_start + len(sub_lines) - 1
            sub_meta = {**base_meta, "part_index": part_idx}
            chunk_id = (
                f"chunk::{cell_id}"
                if part_idx == 0
                else f"chunk::{cell_id}::part::{part_idx}"
            )
            out.append(
                CodeChunk(
                    id=chunk_id,
                    entity_id=cell_id,
                    entity_type=EntityType.CELL,
                    content="\n".join(sub_lines),
                    description=description if part_idx == 0 else "",
                    file_path=rel_path,
                    line_start=sub_start,
                    line_end=sub_end,
                    repo_name=self.repo_name,
                    context=stem,
                    cell_index=cell_index,
                    entity_ids=[cell_id],
                    metadata=sub_meta,
                )
            )
            part_idx += 1
            if start_offset + self.chunk_max_lines >= len(lines):
                break
        return out

    def parse(
        self,
        file_path: str | Path,
        *,
        repo_root: str | Path | None = None,
    ) -> tuple[list[Entity], list[Relation], list[CodeChunk]]:
        """Parse a notebook file and return entities, relations, and code chunks."""
        file_path = Path(file_path)
        effective_root = repo_root or self.repo_root
        rel_path = normalize_rel_path(file_path, effective_root)

        try:
            nb = nbformat.read(str(file_path), as_version=4)
        except Exception as exc:
            logger.warning(f"Failed to read notebook {rel_path}: {exc}")
            return [], [], []

        # Sync child parser settings in case attributes were updated after init
        self._py_parser.repo_name = self.repo_name
        self._py_parser.chunk_max_lines = self.chunk_max_lines
        self._py_parser.chunk_overlap_lines = self.chunk_overlap_lines
        if effective_root is not None:
            self._py_parser.repo_root = Path(effective_root).resolve()

        entities: list[Entity] = []
        relations: list[Relation] = []
        chunks: list[CodeChunk] = []

        kernel = nb.metadata.get("kernelspec", {}).get("name", "python3")
        nb_id = f"{self.repo_name}::{rel_path}" if self.repo_name else rel_path
        nb_entity = NotebookEntity(
            id=nb_id,
            name=file_path.stem,
            entity_type=EntityType.NOTEBOOK,
            file_path=rel_path,
            kernel=kernel,
            cell_count=len(nb.cells),
            repo_name=self.repo_name,
            qualified_name=file_path.stem,
        )
        entities.append(nb_entity)

        pending_markdown_parts: list[str] = []
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type == "markdown":
                md_text = (cell.source or "").strip()
                if md_text:
                    pending_markdown_parts.append(md_text)
                continue

            if cell.cell_type == "code":
                cell_source: str = cell.source or ""
                if not cell_source.strip():
                    # Skip empty code cells without discarding preceding markdown narrative
                    continue

                pending_markdown = "\n\n".join(pending_markdown_parts)
                cell_lines = cell_source.splitlines()
                line_start = 1
                line_end = len(cell_lines)

                cell_id = f"{nb_id}::cell::{idx}"
                cell_entity = CellEntity(
                    id=cell_id,
                    name=f"{file_path.stem}_cell_{idx}",
                    entity_type=EntityType.CELL,
                    file_path=rel_path,
                    line_start=line_start,
                    line_end=line_end,
                    source_code=cell_source,
                    repo_name=self.repo_name,
                    qualified_name=f"cell.{idx}",
                    cell_index=idx,
                    cell_type="code",
                    execution_count=cell.get("execution_count"),
                    notebook_id=nb_id,
                    narrative_context=pending_markdown,
                )
                entities.append(cell_entity)
                relations.append(
                    Relation(
                        source_id=nb_id,
                        target_id=cell_id,
                        relation_type=RelationType.CONTAINS,
                        resolution_status=ResolutionStatus.RESOLVED,
                    )
                )

                description = pending_markdown[:500] if pending_markdown else ""
                chunks.extend(
                    self._emit_cell_chunks(
                        cell_id=cell_id,
                        cell_source=cell_source,
                        description=description,
                        rel_path=rel_path,
                        stem=file_path.stem,
                        cell_index=idx,
                    )
                )

                # Sub-parse Python code cell AST ONCE under cell_id container
                sanitized_source, is_python = _sanitize_ipython_cell(cell_source)
                if is_python and sanitized_source.strip():
                    try:
                        cell_tree = ast.parse(sanitized_source, filename=rel_path)
                    except SyntaxError as exc:
                        logger.warning(
                            f"Syntax error in notebook cell {rel_path}#cell{idx}: {exc}"
                        )
                        cell_tree = None

                    if cell_tree is not None:
                        cell_bindings = _collect_type_bindings(cell_tree.body)
                        if cell_bindings:
                            cell_entity.metadata["type_bindings"] = cell_bindings
                        try:
                            sub_entities, sub_relations, sub_chunks = (
                                self._py_parser.parse_source(
                                    source=sanitized_source,
                                    file_path=file_path,
                                    line_offset=0,
                                    repo_root=effective_root,
                                    container_id=cell_id,
                                    create_module_entity=False,
                                    cell_index=idx,
                                    tree=cell_tree,
                                )
                            )
                            entities.extend(sub_entities)
                            relations.extend(sub_relations)
                            chunks.extend(sub_chunks)
                        except Exception as exc:
                            logger.warning(
                                f"Failed to sub-parse notebook cell {cell_id}: {exc}"
                            )

                pending_markdown_parts.clear()

        return entities, relations, chunks
