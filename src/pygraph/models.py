"""Shared domain models (dataclasses) for entities, relations, and chunks in the knowledge graph."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import StrEnum

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class EntityType(StrEnum):
    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    VARIABLE = "variable"
    TYPE = "type"
    NOTEBOOK = "notebook"
    CELL = "cell"


class RelationType(StrEnum):
    CONTAINS = "contains"
    INHERITS = "inherits"
    CALLS = "calls"
    IMPORTS = "imports"
    USES = "uses"
    RETURNS = "returns"
    DECORATES = "decorates"
    OVERRIDES = "overrides"
    IMPLEMENTS = "implements"
    DEFINES = "defines"
    DEPENDS_ON = "depends_on"


class ResolutionStatus(StrEnum):
    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"
    AMBIGUOUS = "ambiguous"


# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------


@dataclass
class Entity:
    """Base entity in the knowledge graph."""

    id: str                          # Unique: "<repo>::<rel_path>::<QualifiedSymbol>"
    name: str
    entity_type: EntityType
    file_path: str
    line_start: int = 0
    line_end: int = 0
    docstring: str = ""
    source_code: str = ""
    repo_name: str = ""              # Repository identifier
    qualified_name: str = ""         # Dotted symbol name within module/cell
    cell_index: int | None = None    # For notebook cells and symbols defined inside cells
    metadata: dict = field(default_factory=dict)

    @property
    def repo_id(self) -> str:
        return self.repo_name

    @property
    def start_line(self) -> int:
        return self.line_start

    @property
    def end_line(self) -> int:
        return self.line_end

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Entity) and self.id == other.id


@dataclass
class ModuleEntity(Entity):
    dependencies: list[str] = field(default_factory=list)   # raw import names


@dataclass
class ClassEntity(Entity):
    bases: list[str] = field(default_factory=list)
    decorators: list[str] = field(default_factory=list)
    is_abstract: bool = False


@dataclass
class FunctionEntity(Entity):
    parameters: list[dict] = field(default_factory=list)    # [{"name": "x", "type": "int"}]
    return_type: str = ""
    decorators: list[str] = field(default_factory=list)
    is_async: bool = False
    complexity: int = 0              # Cyclomatic complexity
    parent_class: str | None = None  # Full ID of enclosing class for methods


@dataclass
class VariableEntity(Entity):
    var_type: str = ""
    scope: str = "module"            # module | class | function
    value_repr: str = ""


@dataclass
class NotebookEntity(Entity):
    language: str = "python"
    kernel: str = ""
    cell_count: int = 0


@dataclass
class CellEntity(Entity):
    cell_type: str = "code"          # code | markdown | raw
    execution_count: int | None = None
    notebook_id: str = ""
    narrative_context: str = ""      # Adjacent markdown cell content


# ---------------------------------------------------------------------------
# Relations
# ---------------------------------------------------------------------------


@dataclass
class Relation:
    """Directed relation between two entities."""

    source_id: str
    target_id: str
    relation_type: RelationType
    resolution_status: ResolutionStatus = ResolutionStatus.UNRESOLVED
    metadata: dict = field(default_factory=dict)

    def __hash__(self) -> int:
        raw_target = self.metadata.get("raw_target", "")
        return hash((self.source_id, self.target_id, self.relation_type, raw_target))

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Relation)
            and self.source_id == other.source_id
            and self.target_id == other.target_id
            and self.relation_type == other.relation_type
            and self.metadata.get("raw_target", "") == other.metadata.get("raw_target", "")
        )


# ---------------------------------------------------------------------------
# Code Chunk (for vector indexing)
# ---------------------------------------------------------------------------


@dataclass
class CodeChunk:
    """A semantic chunk of code for embedding and retrieval."""

    id: str
    entity_id: str
    entity_type: EntityType
    content: str                     # Raw source code
    description: str                 # Docstring or narrative context
    file_path: str
    line_start: int
    line_end: int
    repo_name: str
    context: str = ""                # Parent class/module context
    cell_index: int | None = None
    entity_ids: list[str] = field(default_factory=list)
    content_hash: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.entity_ids and self.entity_id:
            self.entity_ids = [self.entity_id]
        if self.cell_index is None and "cell_index" in self.metadata:
            val = self.metadata["cell_index"]
            if isinstance(val, int):
                self.cell_index = val
        elif self.cell_index is not None and "cell_index" not in self.metadata:
            self.metadata["cell_index"] = self.cell_index
        if not self.content_hash and self.content:
            self.content_hash = hashlib.md5(
                self.content.encode("utf-8", errors="replace"),
                usedforsecurity=False,
            ).hexdigest()

    @property
    def repo_id(self) -> str:
        return self.repo_name

    @property
    def start_line(self) -> int:
        return self.line_start

    @property
    def end_line(self) -> int:
        return self.line_end
