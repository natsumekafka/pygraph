"""Jupyter Notebook parser for .ipynb files."""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat
from loguru import logger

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


def _sanitize_ipython_cell(source: str) -> str:
    """Replace IPython magic/shell lines (`%`, `%%`, `!`, `?`) with comments to preserve line numbers."""
    out_lines: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("%", "!", "?")):
            out_lines.append(f"# [ipython-magic] {line}")
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


class NotebookParser:
    """
    Parse a Jupyter Notebook `.ipynb` file into entities, relations, and chunks.

    Strategy:
    - Notebook → NotebookEntity (`<repo>::<rel_path>`)
    - Each code cell → CellEntity (`<repo>::<rel_path>::cell::<idx>`)
    - Sub-parse code cell AST under `container_id=cell_id` with `create_module_entity=False`
      so symbols defined in cells never collide with `NotebookEntity` or across cells.
    """

    def __init__(
        self,
        repo_name: str = "",
        repo_root: str | Path | None = None,
    ) -> None:
        self.repo_name = repo_name
        self.repo_root = Path(repo_root).resolve() if repo_root else None
        self._py_parser = PythonParser(repo_name=repo_name, repo_root=self.repo_root)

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

        # Sync child parser repo_name / repo_root in case they were updated
        self._py_parser.repo_name = self.repo_name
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

        pending_markdown: str = ""
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type == "markdown":
                pending_markdown = cell.source
                continue

            if cell.cell_type == "code":
                cell_source: str = cell.source or ""
                cell_lines = cell_source.splitlines()
                line_start = 1 if cell_lines else 0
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

                description = pending_markdown.strip()[:500] if pending_markdown else ""
                chunks.append(
                    CodeChunk(
                        id=f"chunk::{cell_id}",
                        entity_id=cell_id,
                        entity_type=EntityType.CELL,
                        content=cell_source,
                        description=description,
                        file_path=rel_path,
                        line_start=line_start,
                        line_end=line_end,
                        repo_name=self.repo_name,
                        context=file_path.stem,
                        cell_index=idx,
                        entity_ids=[cell_id],
                    )
                )

                # Sub-parse code cell as Python AST under cell_id container
                sanitized_source = _sanitize_ipython_cell(cell_source)
                if sanitized_source.strip():
                    try:
                        cell_tree = ast.parse(sanitized_source, filename=rel_path)
                        cell_bindings = _collect_type_bindings(cell_tree.body)
                        if cell_bindings:
                            cell_entity.metadata["type_bindings"] = cell_bindings
                    except SyntaxError:
                        pass
                    try:
                        sub_entities, sub_relations, sub_chunks = self._py_parser.parse_source(
                            source=sanitized_source,
                            file_path=file_path,
                            line_offset=0,
                            repo_root=effective_root,
                            container_id=cell_id,
                            create_module_entity=False,
                            cell_index=idx,
                        )
                        entities.extend(sub_entities)
                        relations.extend(sub_relations)
                        chunks.extend(sub_chunks)
                    except Exception as exc:
                        logger.warning(
                            f"Failed to sub-parse notebook cell {cell_id}: {exc}"
                        )

                pending_markdown = ""

        return entities, relations, chunks
