"""Python source file parser using AST."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from pygraph.models import (
    ClassEntity,
    CodeChunk,
    Entity,
    EntityType,
    FunctionEntity,
    ModuleEntity,
    Relation,
    RelationType,
    ResolutionStatus,
)


def normalize_rel_path(
    file_path: str | Path,
    repo_root: str | Path | None = None,
) -> str:
    """Return a stable forward-slash repository-relative path."""
    p = Path(file_path)
    if repo_root is not None:
        try:
            return p.resolve().relative_to(Path(repo_root).resolve()).as_posix()
        except ValueError:
            pass
    if not p.is_absolute():
        return p.as_posix()
    return p.name


class PythonParser:
    """
    Parse a Python `.py` file or code cell into entities, relations, and chunks using AST.
    """

    def __init__(
        self,
        repo_name: str = "",
        repo_root: str | Path | None = None,
        *,
        chunk_max_lines: int = 200,
        chunk_overlap_lines: int = 20,
    ) -> None:
        self.repo_name = repo_name
        self.repo_root = Path(repo_root).resolve() if repo_root else None
        self.chunk_max_lines = chunk_max_lines
        self.chunk_overlap_lines = chunk_overlap_lines

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(
        self,
        file_path: str | Path,
        *,
        repo_root: str | Path | None = None,
    ) -> tuple[list[Entity], list[Relation], list[CodeChunk]]:
        """Parse a Python file and return extracted entities, relations, and chunks."""
        file_path = Path(file_path)
        source = file_path.read_text(encoding="utf-8", errors="replace")
        return self.parse_source(
            source,
            file_path,
            repo_root=repo_root or self.repo_root,
        )

    def parse_source(
        self,
        source: str,
        file_path: str | Path,
        line_offset: int = 0,
        *,
        repo_root: str | Path | None = None,
        container_id: str | None = None,
        create_module_entity: bool = True,
        cell_index: int | None = None,
    ) -> tuple[list[Entity], list[Relation], list[CodeChunk]]:
        """Parse Python source code from a string.

        Args:
            source: Python source code as a string.
            file_path: Path associated with the source.
            line_offset: Optional line offset added to AST line numbers.
            repo_root: Repository root directory for computing relative paths.
            container_id: Optional parent container entity ID (e.g. a notebook cell ID).
            create_module_entity: Whether to emit a top-level ModuleEntity. Set False
                when parsing a notebook cell so it does not collide with NotebookEntity.
            cell_index: Optional notebook cell index for provenance.

        Returns:
            Tuple of (entities, relations, chunks).
        """
        rel_path = normalize_rel_path(file_path, repo_root or self.repo_root)
        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError as exc:
            logger.warning(f"Syntax error in {rel_path} (cell={cell_index}): {exc}")
            return [], [], []

        visitor = _ASTVisitor(
            rel_path=rel_path,
            source=source,
            repo_name=self.repo_name,
            line_offset=line_offset,
            container_id=container_id,
            create_module_entity=create_module_entity,
            cell_index=cell_index,
            chunk_max_lines=self.chunk_max_lines,
            chunk_overlap_lines=self.chunk_overlap_lines,
        )
        visitor.visit(tree)

        return visitor.entities, visitor.relations, visitor.chunks


# ---------------------------------------------------------------------------
# Internal AST Visitor
# ---------------------------------------------------------------------------


class _ASTVisitor(ast.NodeVisitor):
    """Scope-aware AST visitor collecting entities, typed relations, and code chunks."""

    def __init__(
        self,
        rel_path: str,
        source: str,
        repo_name: str,
        *,
        line_offset: int = 0,
        container_id: str | None = None,
        create_module_entity: bool = True,
        cell_index: int | None = None,
        chunk_max_lines: int = 200,
        chunk_overlap_lines: int = 20,
    ) -> None:
        self.rel_path = rel_path
        self.source = source
        self.source_lines = source.splitlines()
        self.repo_name = repo_name
        self.line_offset = line_offset
        self.cell_index = cell_index
        self.chunk_max_lines = max(10, chunk_max_lines)
        self.chunk_overlap_lines = max(0, min(chunk_overlap_lines, self.chunk_max_lines // 2))

        self.entities: list[Entity] = []
        self.relations: list[Relation] = []
        self.chunks: list[CodeChunk] = []
        self._seen_relations: set[tuple[str, str, str, str]] = set()

        # Stack tracks (short_name, entity_type)
        self._scope_stack: list[tuple[str, EntityType]] = []

        if container_id is not None:
            self._container_id = container_id
        elif repo_name:
            self._container_id = f"{repo_name}::{rel_path}"
        else:
            self._container_id = rel_path

        self._module_entity: ModuleEntity | None = None
        if create_module_entity:
            total_lines = len(self.source_lines)
            self._module_entity = ModuleEntity(
                id=self._container_id,
                name=Path(rel_path).stem,
                entity_type=EntityType.MODULE,
                file_path=rel_path,
                line_start=1 if total_lines > 0 else 0,
                line_end=total_lines,
                repo_name=repo_name,
                qualified_name=Path(rel_path).stem,
                cell_index=cell_index,
            )
            self.entities.append(self._module_entity)
        self._seen_entity_ids: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_id(self, name: str) -> str:
        """Build a stable, unique qualified entity ID: ``<container_id>::ScopeName::name``.

        If the same symbol name is conditionally redefined in the same scope
        (e.g. inside ``if/else`` branches or ``@overload`` stubs), subsequent
        definitions are deterministically disambiguated with ``#2``, ``#3``, etc.
        """
        parts = [self._container_id]
        for scope_name, _ in self._scope_stack:
            parts.append(scope_name)
        if name:
            parts.append(name)
        base_id = "::".join(parts)
        if not name:
            return base_id
        count = self._seen_entity_ids.get(base_id, 0) + 1
        self._seen_entity_ids[base_id] = count
        return base_id if count == 1 else f"{base_id}#{count}"

    def _make_qualified_name(self, name: str) -> str:
        """Build dotted symbol path within the module/cell (e.g. ``GPT.forward``)."""
        parts = [scope_name for scope_name, _ in self._scope_stack]
        if name:
            parts.append(name)
        return ".".join(parts)

    def _add_relation(self, rel: Relation) -> None:
        raw_key = str(rel.metadata.get("raw_target", rel.target_id))
        key = (rel.source_id, rel.target_id, rel.relation_type.value, raw_key)
        if key not in self._seen_relations:
            self._seen_relations.add(key)
            self.relations.append(rel)

    def _get_source_segment(self, node: ast.AST) -> str:
        if hasattr(node, "lineno") and hasattr(node, "end_lineno"):
            return "\n".join(
                self.source_lines[node.lineno - 1 : node.end_lineno]  # type: ignore[attr-defined]
            )
        return ""

    def _get_decorators(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
    ) -> list[str]:
        return [ast.unparse(d) for d in node.decorator_list]

    def _add_chunk(self, entity: Entity) -> None:
        if not entity.source_code or not entity.source_code.strip():
            return
        context_name = self._scope_stack[-1][0] if self._scope_stack else ""
        base_meta: dict = {
            "symbol_name": entity.name,
            "qualified_name": entity.qualified_name,
        }
        if self.cell_index is not None:
            base_meta["cell_index"] = self.cell_index

        lines = entity.source_code.splitlines()
        if len(lines) <= self.chunk_max_lines:
            chunk = CodeChunk(
                id=f"chunk::{entity.id}",
                entity_id=entity.id,
                entity_type=entity.entity_type,
                content=entity.source_code,
                description=entity.docstring,
                file_path=entity.file_path,
                line_start=entity.line_start,
                line_end=entity.line_end,
                repo_name=self.repo_name,
                context=context_name,
                cell_index=self.cell_index,
                entity_ids=[entity.id],
                metadata=dict(base_meta),
            )
            self.chunks.append(chunk)
            return

        # Oversized symbol: split into bounded subchunks while retaining parent entity ID
        step = max(1, self.chunk_max_lines - self.chunk_overlap_lines)
        part_idx = 0
        for start_offset in range(0, len(lines), step):
            sub_lines = lines[start_offset : start_offset + self.chunk_max_lines]
            if not sub_lines:
                break
            sub_content = "\n".join(sub_lines)
            sub_start = entity.line_start + start_offset
            sub_end = sub_start + len(sub_lines) - 1
            sub_meta = dict(base_meta)
            sub_meta["part_index"] = part_idx
            chunk_id = (
                f"chunk::{entity.id}"
                if part_idx == 0
                else f"chunk::{entity.id}::part::{part_idx}"
            )
            self.chunks.append(
                CodeChunk(
                    id=chunk_id,
                    entity_id=entity.id,
                    entity_type=entity.entity_type,
                    content=sub_content,
                    description=entity.docstring if part_idx == 0 else "",
                    file_path=entity.file_path,
                    line_start=sub_start,
                    line_end=sub_end,
                    repo_name=self.repo_name,
                    context=context_name,
                    cell_index=self.cell_index,
                    entity_ids=[entity.id],
                    metadata=sub_meta,
                )
            )
            part_idx += 1
            if start_offset + self.chunk_max_lines >= len(lines):
                break

    def _collect_direct_calls(self, source_id: str, stmts: list[ast.stmt]) -> None:
        """Collect syntactic calls executed directly in *stmts* (excluding nested defs/lambdas)."""
        for child in _iter_direct_scope_nodes(stmts):
            if isinstance(child, ast.Call):
                info = _extract_call_info(child)
                if info is not None:
                    callee_name, raw_target, receiver = info
                    lineno = getattr(child, "lineno", 0) + self.line_offset
                    self._add_relation(
                        Relation(
                            source_id=source_id,
                            target_id=callee_name,
                            relation_type=RelationType.CALLS,
                            resolution_status=ResolutionStatus.UNRESOLVED,
                            metadata={
                                "raw_target": raw_target,
                                "receiver": receiver,
                                "lineno": lineno,
                            },
                        )
                    )

    # ------------------------------------------------------------------
    # Visitors
    # ------------------------------------------------------------------

    def _add_module_exec_chunk(self, node: ast.Module) -> None:
        """Emit a bounded CodeChunk for top-level executable code in a .py script.

        Covers script entrypoints (e.g. ``if __name__ == "__main__":``) and top-level
        calls that live outside any class/function so graph edges originating from
        a ``MODULE`` entity resolve to retrievable evidence chunks without duplicating
        class/function bodies or polluting the index with import-only ``__init__.py`` files.
        """
        if self._module_entity is None:
            return
        top_exec_stmts = [
            stmt
            for idx, stmt in enumerate(node.body)
            if not isinstance(
                stmt,
                (
                    ast.ClassDef,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.Import,
                    ast.ImportFrom,
                ),
            )
            and not (
                idx == 0
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            )
        ]
        if not top_exec_stmts:
            return

        has_control_or_call = any(
            isinstance(
                s,
                (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try),
            )
            for s in top_exec_stmts
        ) or any(
            isinstance(child, ast.Call)
            for child in _iter_direct_scope_nodes(top_exec_stmts)
        )
        if not has_control_or_call:
            return

        segments = [seg for s in top_exec_stmts if (seg := self._get_source_segment(s))]
        content = "\n\n".join(segments).strip()
        if not content:
            return

        start_line = top_exec_stmts[0].lineno + self.line_offset
        end_line = (top_exec_stmts[-1].end_lineno or top_exec_stmts[-1].lineno) + self.line_offset
        mod_chunk_entity = Entity(
            id=self._module_entity.id,
            name=self._module_entity.name,
            entity_type=EntityType.MODULE,
            file_path=self._module_entity.file_path,
            line_start=start_line,
            line_end=end_line,
            docstring=self._module_entity.docstring,
            source_code=content,
            repo_name=self.repo_name,
            qualified_name=self._module_entity.qualified_name or self._module_entity.name,
            cell_index=self.cell_index,
        )
        self._add_chunk(mod_chunk_entity)

    def visit_Module(self, node: ast.Module) -> None:
        if self._module_entity is not None:
            self._module_entity.docstring = ast.get_docstring(node) or ""
            bindings = _collect_type_bindings(node.body)
            if bindings:
                self._module_entity.metadata["type_bindings"] = bindings
            self._add_module_exec_chunk(node)
        # Collect top-level calls in module / notebook cell body
        self._collect_direct_calls(self._container_id, node.body)
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        lineno = getattr(node, "lineno", 0) + self.line_offset
        for alias in node.names:
            if self._module_entity is not None:
                self._module_entity.dependencies.append(alias.name)
            self._add_relation(
                Relation(
                    source_id=self._container_id,
                    target_id=alias.name,
                    relation_type=RelationType.IMPORTS,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    metadata={
                        "raw_target": alias.name,
                        "module": alias.name,
                        "imported_name": "",
                        "alias": alias.asname or "",
                        "level": 0,
                        "lineno": lineno,
                    },
                )
            )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        level = node.level or 0
        module_name = node.module or ""
        lineno = getattr(node, "lineno", 0) + self.line_offset
        dots = "." * level

        for alias in node.names:
            if module_name:
                raw_target = f"{dots}{module_name}.{alias.name}"
            else:
                raw_target = f"{dots}{alias.name}"

            if self._module_entity is not None:
                self._module_entity.dependencies.append(raw_target)

            self._add_relation(
                Relation(
                    source_id=self._container_id,
                    target_id=raw_target,
                    relation_type=RelationType.IMPORTS,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    metadata={
                        "raw_target": raw_target,
                        "module": module_name,
                        "imported_name": alias.name,
                        "alias": alias.asname or "",
                        "level": level,
                        "lineno": lineno,
                    },
                )
            )
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        class_id = self._make_id(node.name)
        qname = self._make_qualified_name(node.name)
        bases = [ast.unparse(b) for b in node.bases]
        start_line = node.lineno + self.line_offset
        end_line = (node.end_lineno or node.lineno) + self.line_offset

        entity = ClassEntity(
            id=class_id,
            name=node.name,
            entity_type=EntityType.CLASS,
            file_path=self.rel_path,
            line_start=start_line,
            line_end=end_line,
            docstring=ast.get_docstring(node) or "",
            source_code=self._get_source_segment(node),
            repo_name=self.repo_name,
            qualified_name=qname,
            cell_index=self.cell_index,
            bases=bases,
            decorators=self._get_decorators(node),
            is_abstract=any(b in ("ABC", "abc.ABC", "ABCMeta", "abc.ABCMeta") for b in bases),
        )
        self.entities.append(entity)
        self._add_chunk(entity)

        parent_id = self._make_id("") if self._scope_stack else self._container_id
        self._add_relation(
            Relation(
                source_id=parent_id,
                target_id=class_id,
                relation_type=RelationType.CONTAINS,
                resolution_status=ResolutionStatus.RESOLVED,
            )
        )

        for base in bases:
            self._add_relation(
                Relation(
                    source_id=class_id,
                    target_id=base,
                    relation_type=RelationType.INHERITS,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    metadata={
                        "raw_target": base,
                        "lineno": start_line,
                    },
                )
            )

        # Direct calls and class-level type bindings in class body
        cls_bindings = _collect_type_bindings(node.body)
        if cls_bindings:
            entity.metadata["type_bindings"] = cls_bindings
        self._collect_direct_calls(class_id, node.body)

        self._scope_stack.append((node.name, EntityType.CLASS))
        self.generic_visit(node)
        self._scope_stack.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        _, parent_type = (
            self._scope_stack[-1] if self._scope_stack else ("", EntityType.MODULE)
        )
        func_id = self._make_id(node.name)
        qname = self._make_qualified_name(node.name)
        is_method = parent_type == EntityType.CLASS
        parent_full_id = self._make_id("") if self._scope_stack else self._container_id

        params = []
        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            annotation = ast.unparse(arg.annotation) if arg.annotation else ""
            params.append({"name": arg.arg, "type": annotation})
        if node.args.vararg:
            ann = ast.unparse(node.args.vararg.annotation) if node.args.vararg.annotation else ""
            params.append({"name": f"*{node.args.vararg.arg}", "type": ann})
        if node.args.kwarg:
            ann = ast.unparse(node.args.kwarg.annotation) if node.args.kwarg.annotation else ""
            params.append({"name": f"**{node.args.kwarg.arg}", "type": ann})

        return_type = ast.unparse(node.returns) if node.returns else ""
        start_line = node.lineno + self.line_offset
        end_line = (node.end_lineno or node.lineno) + self.line_offset

        entity = FunctionEntity(
            id=func_id,
            name=node.name,
            entity_type=EntityType.METHOD if is_method else EntityType.FUNCTION,
            file_path=self.rel_path,
            line_start=start_line,
            line_end=end_line,
            docstring=ast.get_docstring(node) or "",
            source_code=self._get_source_segment(node),
            repo_name=self.repo_name,
            qualified_name=qname,
            cell_index=self.cell_index,
            parameters=params,
            return_type=return_type,
            decorators=self._get_decorators(node),
            is_async=isinstance(node, ast.AsyncFunctionDef),
            parent_class=parent_full_id if is_method else None,
        )
        self.entities.append(entity)
        self._add_chunk(entity)

        self._add_relation(
            Relation(
                source_id=parent_full_id,
                target_id=func_id,
                relation_type=RelationType.CONTAINS,
                resolution_status=ResolutionStatus.RESOLVED,
            )
        )

        # Collect direct calls and local constructor type bindings ONLY in this function's body
        fn_bindings = _collect_type_bindings(node.body)
        if fn_bindings:
            entity.metadata["type_bindings"] = fn_bindings
        self._collect_direct_calls(func_id, node.body)

        self._scope_stack.append((node.name, EntityType.METHOD if is_method else EntityType.FUNCTION))
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)


# ---------------------------------------------------------------------------
# AST Call Helpers
# ---------------------------------------------------------------------------


def _iter_direct_scope_nodes(stmts: list[ast.stmt]) -> Iterator[ast.AST]:
    """Yield AST nodes within *stmts* without entering nested function, class, or lambda bodies."""
    stack: list[ast.AST] = list(reversed(stmts))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Decorators and default arg expressions run in the enclosing scope; body does not.
            children: list[ast.AST] = []
            children.extend(node.decorator_list)
            children.extend(node.args.defaults)
            children.extend(d for d in node.args.kw_defaults if d is not None)
            if node.returns is not None:
                children.append(node.returns)
            stack.extend(reversed(children))
        elif isinstance(node, ast.ClassDef):
            children = []
            children.extend(node.decorator_list)
            children.extend(node.bases)
            children.extend(node.keywords)
            stack.extend(reversed(children))
        elif isinstance(node, ast.Lambda):
            children = []
            children.extend(node.args.defaults)
            children.extend(d for d in node.args.kw_defaults if d is not None)
            stack.extend(reversed(children))
        else:
            stack.extend(reversed(list(ast.iter_child_nodes(node))))


def _collect_type_bindings(stmts: list[ast.stmt]) -> dict[str, str]:
    """
    Conservatively extract static local/attribute constructor and annotated type bindings.

    Examples:
        - ``trainer = Trainer(...)`` -> ``{"trainer": "Trainer"}``
        - ``self.attn = CausalSelfAttention(...)`` -> ``{"self.attn": "CausalSelfAttention"}``
        - ``model: GPT = ...`` -> ``{"model": "GPT"}``
    """
    bindings: dict[str, str] = {}
    for node in _iter_direct_scope_nodes(stmts):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if isinstance(node.value.func, (ast.Name, ast.Attribute)):
                ctor_expr = ast.unparse(node.value.func)
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        bindings[target.id] = ctor_expr
                    elif (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                    ):
                        bindings[f"self.{target.attr}"] = ctor_expr
        elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
            ann = ast.unparse(node.annotation).split("[", 1)[0].split("|", 1)[0].strip()
            if ann:
                if isinstance(node.target, ast.Name):
                    bindings[node.target.id] = ann
                elif (
                    isinstance(node.target, ast.Attribute)
                    and isinstance(node.target.value, ast.Name)
                    and node.target.value.id == "self"
                ):
                    bindings[f"self.{node.target.attr}"] = ann
    return bindings


def _extract_call_info(node: ast.Call) -> tuple[str, str, str] | None:
    """Return ``(callee_name, raw_target, receiver)`` for a Call node, or None."""
    if isinstance(node.func, ast.Name):
        name = node.func.id
        return name, name, ""
    if isinstance(node.func, ast.Attribute):
        callee_name = node.func.attr
        raw_target = ast.unparse(node.func)
        receiver = ast.unparse(node.func.value)
        return callee_name, raw_target, receiver
    return None
