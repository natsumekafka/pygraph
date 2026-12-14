"""Graph construction pipeline — discovers files, parses AST/notebooks, and resolves relations."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

from loguru import logger
from tqdm import tqdm

from pygraph.graph.schema import KnowledgeGraph
from pygraph.models import (
    CodeChunk,
    Entity,
    EntityType,
    FunctionEntity,
    Relation,
    RelationType,
    ResolutionStatus,
)
from pygraph.parsers.notebook_parser import NotebookParser
from pygraph.parsers.python_parser import PythonParser


class GraphBuilder:
    """
    Orchestrates the full graph construction pipeline for a repository.

    Steps:
    1. Discover `.py` and `.ipynb` files.
    2. Parse each file with repository-relative paths → entities, relations, chunks.
    3. Run Two-Pass Symbol & Import Resolution (`IMPORTS`, `INHERITS`, `CALLS`).
    4. Populate a `KnowledgeGraph` (`MultiDiGraph`).
    """

    SUPPORTED_EXTENSIONS = {".py", ".ipynb"}

    def __init__(self, repo_name: str = "", exclude_patterns: list[str] | None = None) -> None:
        self.repo_name = repo_name
        self.exclude_patterns = exclude_patterns or [
            "__pycache__",
            ".git",
            ".venv",
            "venv",
            "env",
            "node_modules",
            "dist",
            "build",
            ".eggs",
        ]
        self._py_parser = PythonParser(repo_name=repo_name)
        self._nb_parser = NotebookParser(repo_name=repo_name)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self, repo_path: str | Path) -> tuple[KnowledgeGraph, list[CodeChunk]]:
        """
        Build a KnowledgeGraph from all Python and Notebook files in `repo_path`.

        Returns:
            (KnowledgeGraph, list[CodeChunk]) — graph and all extracted chunks.
        """
        repo_path = Path(repo_path).resolve()
        if not repo_path.exists():
            raise FileNotFoundError(f"Repository path does not exist: {repo_path}")

        self.repo_name = self.repo_name or repo_path.name
        # Ensure parsers always have the finalized repo_name and repo_root before parsing
        self._py_parser.repo_name = self.repo_name
        self._py_parser.repo_root = repo_path
        self._nb_parser.repo_name = self.repo_name
        self._nb_parser.repo_root = repo_path

        files = self._discover_files(repo_path)
        logger.info(f"Found {len(files)} Python/Notebook files in '{self.repo_name}'")

        graph = KnowledgeGraph()
        all_entities: list[Entity] = []
        all_relations: list[Relation] = []
        all_chunks: list[CodeChunk] = []

        for file_path in tqdm(files, desc="Parsing files"):
            entities, relations, chunks = self._parse_file(file_path, repo_root=repo_path)
            all_entities.extend(entities)
            all_relations.extend(relations)
            all_chunks.extend(chunks)

        graph.add_entities(all_entities)

        stats = self._resolve_relations(graph, all_relations)
        graph.add_relations(all_relations)

        logger.info(
            f"Resolution summary — "
            f"IMPORTS: {stats['imports_resolved']} resolved / {stats['imports_total']} total | "
            f"INHERITS: {stats['inherits_resolved']} resolved / {stats['inherits_total']} total | "
            f"CALLS: {stats['calls_resolved']} resolved, {stats['calls_ambiguous']} ambiguous / "
            f"{stats['calls_total']} total"
        )
        logger.success(f"Graph built: {graph}")
        return graph, all_chunks

    # ------------------------------------------------------------------
    # Pass 1 & Pass 2: Two-Pass Scope & Import Resolution
    # ------------------------------------------------------------------

    def _resolve_relations(
        self,
        graph: KnowledgeGraph,
        relations: list[Relation],
    ) -> dict[str, int]:
        """Resolve `IMPORTS`, `INHERITS`, and `CALLS` conservatively using module/scope tables."""
        entities = graph.entities

        # 1. Build module dotted-path index and container symbol tables
        module_by_dotted: dict[str, list[str]] = defaultdict(list)
        file_to_module_id: dict[str, str] = {}
        notebook_cells_by_file: dict[str, list[str]] = defaultdict(list)

        for eid, ent in entities.items():
            if ent.entity_type == EntityType.MODULE:
                file_to_module_id[ent.file_path] = eid
                for dotted in _dotted_module_variants(ent.file_path):
                    if eid not in module_by_dotted[dotted]:
                        module_by_dotted[dotted].append(eid)
            elif ent.entity_type == EntityType.CELL:
                notebook_cells_by_file[ent.file_path].append(eid)

        # Parent -> {short_name -> [child_entity_id]} from CONTAINS relations
        scope_symbols: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        parent_of: dict[str, str] = {}
        for rel in relations:
            if rel.relation_type == RelationType.CONTAINS:
                child = entities.get(rel.target_id)
                if child is not None:
                    if child.id not in scope_symbols[rel.source_id][child.name]:
                        scope_symbols[rel.source_id][child.name].append(child.id)
                    parent_of[child.id] = rel.source_id

        # Notebook-wide symbol index (across code cells of the same notebook)
        notebook_symbols: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for nb_file, cell_ids in notebook_cells_by_file.items():
            for cid in cell_ids:
                for sym_name, child_ids in scope_symbols.get(cid, {}).items():
                    for ch_id in child_ids:
                        if ch_id not in notebook_symbols[nb_file][sym_name]:
                            notebook_symbols[nb_file][sym_name].append(ch_id)

        # 2a. Resolve IMPORTS and populate per-container import bindings
        # import_bindings[container_id][bound_name] -> list[target_entity_id]
        import_bindings: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        imports_total = 0
        imports_resolved = 0

        for rel in relations:
            if rel.relation_type != RelationType.IMPORTS:
                continue
            imports_total += 1
            src_ent = entities.get(rel.source_id)
            src_file = src_ent.file_path if src_ent else ""

            level = int(rel.metadata.get("level", 0) or 0)
            mod_name = str(rel.metadata.get("module", "") or "")
            imp_name = str(rel.metadata.get("imported_name", "") or "")
            alias = str(rel.metadata.get("alias", "") or "")

            eff_dotted = _resolve_relative_module_path(src_file, level, mod_name)
            candidates: list[str] = []

            if not imp_name:
                # `import pkg.mod [as alias]`
                if eff_dotted:
                    candidates = list(module_by_dotted.get(eff_dotted, []))
                bound_name = alias or mod_name.split(".")[0]
            elif imp_name == "*":
                # `from pkg.mod import *`
                if eff_dotted:
                    mod_cands = list(module_by_dotted.get(eff_dotted, []))
                    candidates = mod_cands
                    if len(mod_cands) == 1:
                        for sym, sym_ids in scope_symbols.get(mod_cands[0], {}).items():
                            for sid in sym_ids:
                                if sid not in import_bindings[rel.source_id][sym]:
                                    import_bindings[rel.source_id][sym].append(sid)
                bound_name = ""
            else:
                # `from pkg.mod import sym [as alias]`
                bound_name = alias or imp_name
                if eff_dotted:
                    # First check if `imp_name` is a top-level symbol in `eff_dotted`
                    for mod_id in module_by_dotted.get(eff_dotted, []):
                        for sid in scope_symbols.get(mod_id, {}).get(imp_name, []):
                            if sid not in candidates:
                                candidates.append(sid)
                    # Second, check if `eff_dotted.imp_name` is a submodule
                    if not candidates:
                        sub_dotted = f"{eff_dotted}.{imp_name}"
                        for sub_id in module_by_dotted.get(sub_dotted, []):
                            if sub_id not in candidates:
                                candidates.append(sub_id)
                elif level > 0:
                    # `from . import submodule`
                    sub_dotted = _resolve_relative_module_path(src_file, level, imp_name)
                    if sub_dotted:
                        candidates = list(module_by_dotted.get(sub_dotted, []))

            if len(candidates) == 1:
                rel.target_id = candidates[0]
                rel.resolution_status = ResolutionStatus.RESOLVED
                imports_resolved += 1
                if bound_name:
                    if candidates[0] not in import_bindings[rel.source_id][bound_name]:
                        import_bindings[rel.source_id][bound_name].append(candidates[0])
                if not imp_name and not alias and eff_dotted:
                    # Also bind full dotted name for `import pkg.mod; pkg.mod.fn()`
                    if candidates[0] not in import_bindings[rel.source_id][eff_dotted]:
                        import_bindings[rel.source_id][eff_dotted].append(candidates[0])
            elif len(candidates) > 1:
                rel.resolution_status = ResolutionStatus.AMBIGUOUS
                rel.metadata["candidates"] = sorted(candidates)
                if bound_name:
                    for c_id in candidates:
                        if c_id not in import_bindings[rel.source_id][bound_name]:
                            import_bindings[rel.source_id][bound_name].append(c_id)
            else:
                rel.resolution_status = ResolutionStatus.UNRESOLVED

        # Share import bindings across cells of the same notebook
        notebook_imports: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for nb_file, cell_ids in notebook_cells_by_file.items():
            for cid in cell_ids:
                for bname, target_ids in import_bindings.get(cid, {}).items():
                    for tid in target_ids:
                        if tid not in notebook_imports[nb_file][bname]:
                            notebook_imports[nb_file][bname].append(tid)

        # Helper to look up a name in the lexical/module/notebook/import scope of `origin_id`
        def resolve_name_in_scope(
            origin_id: str,
            expr: str,
            *,
            allowed_types: set[EntityType] | None = None,
        ) -> list[str]:
            """Resolve a bare name or dotted `alias.attr` expression relative to `origin_id`."""
            ent = entities.get(origin_id)
            file_path = ent.file_path if ent else ""
            top_container = _find_top_container(origin_id, parent_of)

            def _filter(ids: list[str]) -> list[str]:
                if allowed_types is None:
                    return ids
                return [
                    i for i in ids if i in entities and entities[i].entity_type in allowed_types
                ]

            # Dotted expression: e.g. `mod_alias.ClassName` or `OuterClass.InnerClass`
            if "." in expr:
                head, _, tail = expr.partition(".")
                head_cands = resolve_name_in_scope(origin_id, head)
                out: list[str] = []
                for hc in head_cands:
                    if "." in tail:
                        # Multi-segment attribute access
                        sub = resolve_name_in_scope(hc, tail, allowed_types=allowed_types)
                        for s in sub:
                            if s not in out:
                                out.append(s)
                    else:
                        for child_id in scope_symbols.get(hc, {}).get(tail, []):
                            if child_id not in out:
                                out.append(child_id)
                return _filter(out)

            # Bare identifier: walk lexical scope chain from `origin_id` up to `top_container`
            curr: str | None = origin_id
            visited_scopes: set[str] = set()
            while curr is not None and curr not in visited_scopes:
                visited_scopes.add(curr)
                # Do not resolve a class's own bare base name `class Foo(Foo)` to itself
                local_hits = [
                    cid
                    for cid in scope_symbols.get(curr, {}).get(expr, [])
                    if cid != origin_id
                ]
                filtered = _filter(local_hits)
                if filtered:
                    return filtered
                curr = parent_of.get(curr)

            # Check notebook-wide symbols if inside a notebook
            if file_path in notebook_symbols:
                nb_hits = [
                    cid
                    for cid in notebook_symbols[file_path].get(expr, [])
                    if cid != origin_id
                ]
                filtered = _filter(nb_hits)
                if filtered:
                    return filtered

            # Check imports in top_container (or notebook-wide imports)
            imp_hits = list(import_bindings.get(top_container, {}).get(expr, []))
            if not imp_hits and file_path in notebook_imports:
                imp_hits = list(notebook_imports[file_path].get(expr, []))
            return _filter(imp_hits)

        # 2b. Resolve INHERITS relations
        inherits_total = 0
        inherits_resolved = 0
        resolved_bases: dict[str, list[str]] = defaultdict(list)

        for rel in relations:
            if rel.relation_type != RelationType.INHERITS:
                continue
            inherits_total += 1
            raw_base = str(rel.metadata.get("raw_target", rel.target_id))
            # Strip generic subscripts like `Generic[T]` -> `Generic`
            base_lookup = raw_base.split("[", 1)[0].strip()
            parent_scope = parent_of.get(rel.source_id, rel.source_id)

            cands = resolve_name_in_scope(
                parent_scope,
                base_lookup,
                allowed_types={EntityType.CLASS},
            )
            cands = [c for c in cands if c != rel.source_id]

            if len(cands) == 1:
                rel.target_id = cands[0]
                rel.resolution_status = ResolutionStatus.RESOLVED
                resolved_bases[rel.source_id].append(cands[0])
                inherits_resolved += 1
            elif len(cands) > 1:
                rel.resolution_status = ResolutionStatus.AMBIGUOUS
                rel.metadata["candidates"] = sorted(cands)
            else:
                rel.resolution_status = ResolutionStatus.UNRESOLVED

        # Helper to look up a method on a class or its resolved base hierarchy (BFS MRO)
        def find_method_in_class_hierarchy(
            class_id: str,
            method_name: str,
            *,
            skip_self: bool = False,
        ) -> list[str]:
            queue: deque[str] = deque(
                resolved_bases.get(class_id, []) if skip_self else [class_id]
            )
            seen_classes: set[str] = set()
            while queue:
                cid = queue.popleft()
                if cid in seen_classes:
                    continue
                seen_classes.add(cid)
                methods = scope_symbols.get(cid, {}).get(method_name, [])
                if methods:
                    return list(methods)
                for base_id in resolved_bases.get(cid, []):
                    if base_id not in seen_classes:
                        queue.append(base_id)
            return []

        # Collect static local/attribute constructor & annotated type bindings
        local_type_bindings: dict[str, dict[str, str]] = {}
        class_attr_bindings: dict[str, dict[str, str]] = defaultdict(dict)
        notebook_type_bindings: dict[str, dict[str, str]] = defaultdict(dict)

        for eid, ent in entities.items():
            tb = ent.metadata.get("type_bindings")
            if not isinstance(tb, dict) or not tb:
                continue
            local_type_bindings[eid] = dict(tb)
            if isinstance(ent, FunctionEntity) and ent.parent_class:
                for k, v in tb.items():
                    if k.startswith("self."):
                        class_attr_bindings[ent.parent_class][k] = v
            elif ent.entity_type == EntityType.CELL:
                for k, v in tb.items():
                    notebook_type_bindings[ent.file_path][k] = v

        # 2c. Resolve CALLS relations
        calls_total = 0
        calls_resolved = 0
        calls_ambiguous = 0

        for rel in relations:
            if rel.relation_type != RelationType.CALLS:
                continue
            calls_total += 1
            src_ent = entities.get(rel.source_id)
            callee_name = rel.target_id
            receiver = str(rel.metadata.get("receiver", "") or "")
            cands = []

            if receiver in ("self", "cls") and isinstance(src_ent, FunctionEntity) and src_ent.parent_class:
                cands = find_method_in_class_hierarchy(src_ent.parent_class, callee_name)
                if not cands and callee_name == "__init__":
                    cands = [src_ent.parent_class]
            elif receiver == "super()" and isinstance(src_ent, FunctionEntity) and src_ent.parent_class:
                cands = find_method_in_class_hierarchy(
                    src_ent.parent_class,
                    callee_name,
                    skip_self=True,
                )
            elif receiver:
                # 1. Check if receiver is a typed parameter of the current function/method
                if isinstance(src_ent, FunctionEntity):
                    for param in src_ent.parameters:
                        if param.get("name") == receiver and param.get("type"):
                            ann_type = param["type"].split("[", 1)[0].split("|", 1)[0].strip()
                            class_cands = resolve_name_in_scope(
                                rel.source_id,
                                ann_type,
                                allowed_types={EntityType.CLASS},
                            )
                            if len(class_cands) == 1:
                                cands = find_method_in_class_hierarchy(class_cands[0], callee_name)
                            break

                # 2. Check static local/attribute/notebook constructor bindings
                #    e.g., `trainer = Trainer(...)` -> `trainer.run()`
                #    or `self.attn = CausalSelfAttention(...)` -> `self.attn.forward(...)`
                if not cands:
                    bound_type: str | None = local_type_bindings.get(rel.source_id, {}).get(receiver)
                    if not bound_type and receiver.startswith("self.") and isinstance(src_ent, FunctionEntity) and src_ent.parent_class:
                        bound_type = class_attr_bindings.get(src_ent.parent_class, {}).get(receiver)
                    if not bound_type:
                        top_cont = _find_top_container(rel.source_id, parent_of)
                        bound_type = local_type_bindings.get(top_cont, {}).get(receiver)
                    if not bound_type and src_ent is not None and src_ent.file_path in notebook_type_bindings:
                        bound_type = notebook_type_bindings[src_ent.file_path].get(receiver)

                    if bound_type:
                        class_cands = resolve_name_in_scope(
                            rel.source_id,
                            bound_type,
                            allowed_types={EntityType.CLASS},
                        )
                        if len(class_cands) == 1:
                            cands = find_method_in_class_hierarchy(class_cands[0], callee_name)

                # 3. Check if receiver resolves directly to a module or class in scope
                if not cands:
                    recv_cands = resolve_name_in_scope(rel.source_id, receiver)
                    for rc in recv_cands:
                        rc_ent = entities.get(rc)
                        if rc_ent is None:
                            continue
                        if rc_ent.entity_type == EntityType.CLASS:
                            for m_id in find_method_in_class_hierarchy(rc, callee_name):
                                if m_id not in cands:
                                    cands.append(m_id)
                        elif rc_ent.entity_type == EntityType.MODULE:
                            for s_id in scope_symbols.get(rc, {}).get(callee_name, []):
                                if s_id not in cands:
                                    cands.append(s_id)
            else:
                # Bare call: resolve strictly within lexical, module/notebook, or imported scope
                cands = resolve_name_in_scope(
                    rel.source_id,
                    callee_name,
                    allowed_types={EntityType.FUNCTION, EntityType.CLASS, EntityType.METHOD},
                )

            if len(cands) == 1:
                rel.target_id = cands[0]
                rel.resolution_status = ResolutionStatus.RESOLVED
                calls_resolved += 1
            elif len(cands) > 1:
                rel.resolution_status = ResolutionStatus.AMBIGUOUS
                rel.metadata["candidates"] = sorted(cands)
                calls_ambiguous += 1
            else:
                rel.resolution_status = ResolutionStatus.UNRESOLVED

        return {
            "imports_total": imports_total,
            "imports_resolved": imports_resolved,
            "inherits_total": inherits_total,
            "inherits_resolved": inherits_resolved,
            "calls_total": calls_total,
            "calls_resolved": calls_resolved,
            "calls_ambiguous": calls_ambiguous,
        }

    # ------------------------------------------------------------------
    # File discovery & dispatch
    # ------------------------------------------------------------------

    def _discover_files(self, repo_path: Path) -> list[Path]:
        """Recursively find all supported files, excluding common noise dirs."""
        files: list[Path] = []
        for file in repo_path.rglob("*"):
            if file.suffix not in self.SUPPORTED_EXTENSIONS:
                continue
            rel_parts = file.relative_to(repo_path).parts
            if any(pattern in rel_parts for pattern in self.exclude_patterns):
                continue
            files.append(file)
        return sorted(files)

    def _parse_file(
        self,
        file_path: Path,
        *,
        repo_root: Path,
    ) -> tuple[list[Entity], list[Relation], list[CodeChunk]]:
        """Dispatch to the correct parser based on file extension."""
        try:
            if file_path.suffix == ".ipynb":
                return self._nb_parser.parse(file_path, repo_root=repo_root)
            return self._py_parser.parse(file_path, repo_root=repo_root)
        except Exception as exc:
            logger.error(f"Failed to parse {file_path}: {exc}")
            return [], [], []


# ---------------------------------------------------------------------------
# Resolution Helpers
# ---------------------------------------------------------------------------


def _dotted_module_variants(rel_path: str) -> list[str]:
    """Return dotted module names corresponding to a repository-relative `.py` file path."""
    p = Path(rel_path)
    if p.suffix != ".py":
        return []
    parts = list(p.with_suffix("").parts)
    variants: list[str] = []

    def _add(pts: list[str]) -> None:
        if not pts:
            return
        dotted = ".".join(pts)
        if dotted not in variants:
            variants.append(dotted)
        if pts[-1] == "__init__" and len(pts) > 1:
            pkg_dotted = ".".join(pts[:-1])
            if pkg_dotted not in variants:
                variants.append(pkg_dotted)

    _add(parts)
    if parts and parts[0] == "src" and len(parts) > 1:
        _add(parts[1:])
    return variants


def _resolve_relative_module_path(src_rel_path: str, level: int, module_name: str) -> str:
    """Resolve a relative or absolute import into a dotted module string."""
    if level <= 0:
        return module_name
    if not src_rel_path:
        return ""
    pkg_parts = list(Path(src_rel_path).parent.parts)
    if pkg_parts and pkg_parts[0] == "src" and len(pkg_parts) > 1:
        pkg_parts = pkg_parts[1:]
    up = level - 1
    if up > len(pkg_parts):
        return ""
    base_parts = pkg_parts[: len(pkg_parts) - up]
    if module_name:
        base_parts.extend(module_name.split("."))
    return ".".join(base_parts)


def _find_top_container(entity_id: str, parent_of: dict[str, str]) -> str:
    """Walk `parent_of` pointers up to the root module or notebook cell."""
    curr = entity_id
    visited: set[str] = set()
    while curr in parent_of and curr not in visited:
        visited.add(curr)
        nxt = parent_of[curr]
        # Stop at cell level if inside a notebook so cell-level imports work,
        # while notebook-wide fallback is handled separately.
        if "::cell::" in curr and "::cell::" not in nxt:
            break
        curr = nxt
    return curr
