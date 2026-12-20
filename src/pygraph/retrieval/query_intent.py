"""Rule-based English Query Intent Classifier and Graph-Aware Symbol Linker (Module 4)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum

from loguru import logger

from pygraph.graph.schema import KnowledgeGraph
from pygraph.models import Entity, EntityType, RelationType


class QueryIntent(StrEnum):
    CALLS_OUT = "CALLS_OUT"
    CALLED_BY = "CALLED_BY"
    IMPORTS_OUT = "IMPORTS_OUT"
    IMPORTED_BY = "IMPORTED_BY"
    INHERITS_FROM = "INHERITS_FROM"
    SUBCLASSES = "SUBCLASSES"
    CONTAINS = "CONTAINS"
    CONTAINER_OF = "CONTAINER_OF"
    MULTI_HOP = "MULTI_HOP"
    GLOBAL = "GLOBAL"
    SEMANTIC = "SEMANTIC"
    UNKNOWN = "UNKNOWN"


@dataclass
class QueryPlan:
    """Structured retrieval plan produced by `QueryIntentClassifier`."""

    intent: QueryIntent
    relation_types: list[str] = field(default_factory=list)
    directions: list[str] = field(default_factory=list)
    max_hops: int = 0
    confidence: float = 0.5
    target_symbol: str | None = None
    target_symbols: list[str] = field(default_factory=list)
    matched_rule: str = ""


_BACKTICK_RE = re.compile(r"`([^`]+)`")
_DOTTED_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:[./][A-Za-z0-9_]+)+)\b")
_CAMEL_OR_SNAKE_RE = re.compile(
    r"\b([A-Z]+[a-z0-9]+[A-Z][a-zA-Z0-9]*|[A-Z]{2,}[a-zA-Z0-9]*|[a-zA-Z_][a-zA-Z0-9_]*_[a-zA-Z0-9_]+)\b"
)
_QUOTED_RE = re.compile(r"['\"]([A-Za-z_][A-Za-z0-9_./]*)['\"]")
_KEYWORD_SYMBOL_RE = re.compile(
    r"\b(?:class|function|method|module|file|symbol)\s+([A-Za-z_][A-Za-z0-9_./]*)",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_./]*\b")

_QUERY_STOPWORDS = frozenset(
    {
        "what",
        "which",
        "where",
        "when",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "does",
        "do",
        "did",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "can",
        "the",
        "this",
        "that",
        "these",
        "those",
        "and",
        "or",
        "for",
        "from",
        "in",
        "inside",
        "within",
        "into",
        "of",
        "on",
        "to",
        "with",
        "by",
        "at",
        "as",
        "an",
        "all",
        "list",
        "show",
        "find",
        "explain",
        "describe",
        "call",
        "calls",
        "called",
        "calling",
        "caller",
        "callers",
        "invoke",
        "invokes",
        "invoked",
        "import",
        "imports",
        "imported",
        "importer",
        "importers",
        "inherit",
        "inherits",
        "inherited",
        "subclass",
        "subclasses",
        "extend",
        "extends",
        "derive",
        "derives",
        "implement",
        "implements",
        "implemented",
        "contain",
        "contains",
        "contained",
        "define",
        "defines",
        "defined",
        "declare",
        "declares",
        "declared",
        "located",
        "used",
        "use",
        "base",
        "parent",
        "super",
        "class",
        "classes",
        "function",
        "functions",
        "method",
        "methods",
        "attribute",
        "attributes",
        "member",
        "members",
        "symbol",
        "symbols",
        "module",
        "modules",
        "file",
        "files",
        "package",
        "packages",
        "notebook",
        "notebooks",
        "cell",
        "cells",
        "repo",
        "repository",
        "codebase",
        "project",
        "overall",
        "architecture",
        "summary",
        "summarize",
        "overview",
        "structure",
        "work",
        "works",
        "purpose",
    }
)


# ---------------------------------------------------------------------------
# Symbol Candidate Extraction & Graph-Aware Entity Linking
# ---------------------------------------------------------------------------


def _clean_symbol_token(tok: str) -> str:
    clean = tok.strip().strip("`'\"()[]{}:,;?").rstrip(".")
    if clean.endswith("()"):
        clean = clean[:-2]
    return clean


def _extract_symbol_candidates(question: str) -> list[str]:
    """Extract ordered explicit code symbol or file-path candidates from *question*."""
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        cand = _clean_symbol_token(raw)
        if not cand or cand.lower() in _QUERY_STOPWORDS or cand in seen:
            return
        seen.add(cand)
        candidates.append(cand)

    # 1. Backtick-quoted identifiers (`MyClass.method`, `pkg/module.py`, `MyClass`)
    for m in _BACKTICK_RE.finditer(question):
        _add(m.group(1))

    # 2. Dotted symbols or file paths (`MyClass.method`, `module.py`, `pkg/module.py`)
    for dm in _DOTTED_RE.finditer(question):
        _add(dm.group(1))

    # 3. CamelCase, ALLCAPS, or snake_case identifiers (`MyComponent`, `helper_func`)
    for cm in _CAMEL_OR_SNAKE_RE.finditer(question):
        _add(cm.group(1))

    # 4. Quoted identifiers ("MyClass" or 'MyClass')
    for qm in _QUOTED_RE.finditer(question):
        _add(qm.group(1))

    # 5. Token immediately following `class `, `function `, `method `, `module `, `file `
    for km in _KEYWORD_SYMBOL_RE.finditer(question):
        _add(km.group(1))

    return candidates


def _extract_explicit_code_candidates(question: str) -> list[str]:
    """Return high-confidence code-formatted candidates (backticks, dotted, or snake_case)."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        cand = _clean_symbol_token(raw)
        if not cand or cand.lower() in _QUERY_STOPWORDS or cand in seen:
            return
        seen.add(cand)
        out.append(cand)

    for m in _BACKTICK_RE.finditer(question):
        _add(m.group(1))
    for dm in _DOTTED_RE.finditer(question):
        _add(dm.group(1))
    for tok in _TOKEN_RE.findall(question):
        if "_" in tok and len(tok) >= 3:
            _add(tok)
    return out


def extract_symbol_mentions(
    question: str,
    graph: KnowledgeGraph,
    *,
    target_symbol: str | None = None,
    target_symbols: list[str] | None = None,
) -> list[Entity]:
    """
    Resolve explicit symbol or file names mentioned in *question* against *graph*.

    Priority:
    1. Explicit `target_symbols` / `target_symbol` from `QueryPlan` (if provided).
    2. Backtick-quoted spans (e.g. `` `MyClass.method` `` or `` `pkg/module.py` ``).
    3. Dotted identifiers/file paths, then code-like tokens matching graph entities.
    """
    matched: list[Entity] = []
    seen_ids: set[str] = set()

    def _add_entities(ents: list[Entity]) -> None:
        for e in ents:
            if e.id not in seen_ids:
                seen_ids.add(e.id)
                matched.append(e)

    def _lookup_token(tok: str, *, allow_bare_module: bool = True) -> list[Entity]:
        clean = _clean_symbol_token(tok)
        if not clean:
            return []
        hits = graph.get_entity_by_name(clean)
        if hits:
            if not allow_bare_module:
                hits = [
                    e
                    for e in hits
                    if e.entity_type not in (EntityType.MODULE, EntityType.NOTEBOOK)
                ]
            if hits:
                return hits
        norm_clean = clean.replace("\\", "/")
        if norm_clean.endswith((".py", ".ipynb")):
            return [
                e
                for e in graph.entities.values()
                if (e.file_path == norm_clean or e.file_path.endswith(f"/{norm_clean}"))
                and e.entity_type in (EntityType.MODULE, EntityType.NOTEBOOK)
            ]
        return []

    # 1. Explicit target_symbols / target_symbol
    explicit_targets: list[str] = []
    if target_symbols:
        explicit_targets.extend(target_symbols)
    elif target_symbol:
        explicit_targets.append(target_symbol)

    for sym in explicit_targets:
        _add_entities(_lookup_token(sym))
    if matched:
        return _disambiguate_with_file_scope(matched)

    # 2. Backticked identifiers
    backtick_matches = list(_BACKTICK_RE.finditer(question))
    for m in backtick_matches:
        _add_entities(_lookup_token(m.group(1)))
    if matched:
        return _disambiguate_with_file_scope(matched)

    # If the user explicitly backticked code identifier(s) and none exist in the graph,
    # do NOT fall back to matching arbitrary prose tokens (e.g. verb "run" -> method `run`).
    if backtick_matches:
        return []

    # 3. Dotted tokens first (e.g. `MyClass.method`, `module.py`), then code-like identifiers
    tokens = _TOKEN_RE.findall(question)
    dotted_tokens = [t for t in tokens if "." in t or "/" in t]
    for tok in dotted_tokens:
        _add_entities(_lookup_token(tok))
    if matched:
        return _disambiguate_with_file_scope(matched)

    for tok in tokens:
        if len(tok) < 2:
            continue
        if tok.lower() in _QUERY_STOPWORDS and not any(c.isupper() for c in tok):
            continue
        # Only match code-like bare tokens (snake_case or containing uppercase) so
        # ordinary lowercase English prose verbs/nouns ("run", "step", "train") never
        # false-link against identically named methods in large repositories.
        is_code_like = ("_" in tok) or any(c.isupper() for c in tok)
        if is_code_like:
            _add_entities(_lookup_token(tok, allow_bare_module=True))

    return _disambiguate_with_file_scope(matched)


def _disambiguate_with_file_scope(entities: list[Entity]) -> list[Entity]:
    """Disambiguate code symbols using any co-mentioned containing module/notebook file.

    When a query mentions both a symbol and its containing file path (e.g.
    `` `Trainer` in `finetune/trainer.py` ``), keep only the symbol entities located in
    that file and drop the redundant container module so BFS seeds stay focused on the
    intended symbol rather than expanding the entire file.
    """
    containers = [
        e for e in entities if e.entity_type in (EntityType.MODULE, EntityType.NOTEBOOK)
    ]
    symbols = [
        e for e in entities if e.entity_type not in (EntityType.MODULE, EntityType.NOTEBOOK)
    ]
    if not containers or not symbols:
        return entities
    container_paths = {c.file_path for c in containers}
    scoped_symbols = [s for s in symbols if s.file_path in container_paths]
    return scoped_symbols if scoped_symbols else entities


# ---------------------------------------------------------------------------
# English Intent Classification Rules
# ---------------------------------------------------------------------------

# Multi-hop explicit two-step patterns (checked first)
_MULTI_HOP_RULES: list[tuple[list[str], list[str], float, str, re.Pattern[str]]] = [
    # Subclasses of X -> methods they contain
    (
        [RelationType.INHERITS.value, RelationType.CONTAINS.value],
        ["in", "out"],
        0.90,
        "multihop_subclasses_methods",
        re.compile(
            r"(?:subclasses\s+of|classes\s+(?:that\s+)?(?:inherit\s+from|extend|derive\s+from))"
            r".+\b(?:methods?|functions?|members?)\b",
            re.I,
        ),
    ),
    # Class X -> methods it contains -> functions those methods call
    (
        [RelationType.CONTAINS.value, RelationType.CALLS.value],
        ["out", "out"],
        0.90,
        "multihop_class_methods_calls",
        re.compile(
            r"(?:methods?\s+(?:of|in|inside|defined\s+(?:in|inside))\s+(?:class\s+)?.+\b(?:call|invoke)\b)",
            re.I,
        ),
    ),
    # Functions called by functions that X calls (2-hop CALLS out)
    (
        [RelationType.CALLS.value, RelationType.CALLS.value],
        ["out", "out"],
        0.88,
        "multihop_two_step_calls_out",
        re.compile(
            r"\b(?:transitively\s+call|2-hop\s+calls?(?:\s+(?:chain|path|graph|sequence))?|"
            r"two[- ]hop\s+calls?(?:\s+(?:chain|path|graph|sequence))?|indirectly\s+call|"
            r"call\s+(?:chain|path)\s+from\b|"
            r"functions?\s+called\s+by\s+(?:the\s+)?functions?\s+that.+call)\b",
            re.I,
        ),
    ),
    # Modules/files that import the module/file defining X
    (
        [RelationType.CONTAINS.value, RelationType.IMPORTS.value],
        ["in", "in"],
        0.88,
        "multihop_container_imported_by",
        re.compile(
            r"\b(?:which|what)\s+(?:modules?|files?)\s+import\s+the\s+(?:module|file)\s+that\s+(?:defines?|contains?)\b",
            re.I,
        ),
    ),
]

_GLOBAL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:overall\s+architecture|architectural\s+overview|"
        r"high[- ]level\s+(?:overview|architecture|structure)|"
        r"summarize\s+(?:this|the)\s+(?:repo|repository|codebase|project)|"
        r"what\s+is\s+(?:this|the)\s+(?:repo|repository|codebase|project)\s+about|"
        r"main\s+components\s+of\s+(?:this|the)\s+(?:repo|repository|codebase|project))\b",
        re.I,
    ),
]

# Single-step rule table: (intent, relation_type, direction, confidence, rule_name, patterns)
_SINGLE_HOP_RULES: list[tuple[QueryIntent, str, str, float, str, list[re.Pattern[str]]]] = [
    # --- CALLS_OUT (outgoing CALLS: caller -> callee) ---
    (
        QueryIntent.CALLS_OUT,
        RelationType.CALLS.value,
        "out",
        0.92,
        "calls_out_rule",
        [
            re.compile(
                r"\b(?:what|which)\b[^?]{0,80}\bdoes\b.+\b(?:call|invoke)\b",
                re.I,
            ),
            re.compile(
                r"\b(?:what|which)\s+(?:functions?|methods?)\s+(?:are|is)\s+(?:called|invoked)\s+(?:by|in|inside|within)\b",
                re.I,
            ),
            re.compile(
                r"\b(?:list|show|find)\s+(?:all\s+)?(?:the\s+)?(?:functions?|methods?|calls?)\s+(?:called|invoked|made)\s+(?:by|in|inside|within)\b",
                re.I,
            ),
            re.compile(r"^\s*does\s+.+\b(?:call|invoke)\b", re.I),
        ],
    ),
    # --- CALLED_BY (incoming CALLS: caller <- callee) ---
    (
        QueryIntent.CALLED_BY,
        RelationType.CALLS.value,
        "in",
        0.92,
        "called_by_rule",
        [
            re.compile(
                r"\b(?:what|which|who)\b(?![^?]*\bdoes\b)(?:(?!\bthat\b)[^?,.;]){0,80}\b(?:calls?|invokes?)\b",
                re.I,
            ),
            re.compile(r"\bwhere\s+is\b.+\b(?:called|invoked)\b", re.I),
            re.compile(r"\b(?:find|list|show)\s+(?:all\s+)?(?:the\s+)?callers?\s+of\b", re.I),
        ],
    ),
    # --- IMPORTS_OUT (outgoing IMPORTS: importer -> imported) ---
    (
        QueryIntent.IMPORTS_OUT,
        RelationType.IMPORTS.value,
        "out",
        0.92,
        "imports_out_rule",
        [
            re.compile(
                r"\b(?:what|which)\b[^?]{0,80}\bdoes\b.+\bimport\b",
                re.I,
            ),
            re.compile(
                r"\b(?:what|which)\s+(?:modules?|packages?|symbols?)\s+(?:are|is)\s+imported\s+(?:by|in|inside|within)\b",
                re.I,
            ),
            re.compile(
                r"\b(?:list|show|find)\s+(?:all\s+)?(?:the\s+)?imports?\s+(?:of|in|inside)\b",
                re.I,
            ),
            re.compile(r"^\s*does\s+.+\bimport\b", re.I),
        ],
    ),
    # --- IMPORTED_BY (incoming IMPORTS: importer <- imported) ---
    (
        QueryIntent.IMPORTED_BY,
        RelationType.IMPORTS.value,
        "in",
        0.92,
        "imported_by_rule",
        [
            re.compile(
                r"\b(?:what|which|who)\b(?![^?]*\bdoes\b)[^?,.;]{0,80}\bimports?\b",
                re.I,
            ),
            re.compile(r"\bwhere\s+is\b.+\bimported\b", re.I),
            re.compile(r"\b(?:find|list|show)\s+(?:all\s+)?(?:the\s+)?importers?\s+of\b", re.I),
        ],
    ),
    # --- SUBCLASSES (incoming INHERITS: child -> base) ---
    (
        QueryIntent.SUBCLASSES,
        RelationType.INHERITS.value,
        "in",
        0.93,
        "subclasses_rule",
        [
            re.compile(
                r"\b(?:what|which|who)\b(?![^?]*\bdoes\b)[^?,.;]{0,80}\b(?:inherits?\s+from|derives?\s+from|extends?|subclass(?:es)?)\b",
                re.I,
            ),
            re.compile(
                r"\b(?:what|which)\s+(?:are\s+the\s+)?(?:subclasses|child\s+classes|derived\s+classes)\s+of\b",
                re.I,
            ),
            re.compile(r"\b(?:list|show|find)\s+(?:all\s+)?(?:the\s+)?subclasses\s+of\b", re.I),
        ],
    ),
    # --- INHERITS_FROM (outgoing INHERITS: child -> base) ---
    (
        QueryIntent.INHERITS_FROM,
        RelationType.INHERITS.value,
        "out",
        0.93,
        "inherits_from_rule",
        [
            re.compile(
                r"\b(?:what|which)\b[^?]{0,80}\bdoes\b.+\b(?:inherit\s+from|derive\s+from|extend|subclass)\b",
                re.I,
            ),
            re.compile(
                r"\b(?:what|which)\s+(?:is|are)\s+the\s+(?:base|parent|super)\s*class(?:es)?\s+of\b",
                re.I,
            ),
            re.compile(r"\bfrom\s+(?:what|which)\s+class\s+does\b.+\b(?:inherit|derive)\b", re.I),
            re.compile(r"^\s*does\s+.+\b(?:inherit\s+from|derive\s+from|extend|subclass)\b", re.I),
        ],
    ),
    # --- CONTAINS (outgoing CONTAINS: container -> member) ---
    (
        QueryIntent.CONTAINS,
        RelationType.CONTAINS.value,
        "out",
        0.90,
        "contains_out_rule",
        [
            re.compile(
                r"\b(?:what|which)\s+(?:methods?|functions?|classes|attributes?|members?|symbols?|cells?)\s+"
                r"(?:are\s+(?:(?:defined|contained|declared|implemented|located)\s+)?(?:in|inside|by|within)"
                r"|does\s+.+\s+(?:contain|define|have|declare|implement))\b",
                re.I,
            ),
            re.compile(
                r"\b(?:list|show|find)\s+(?:all\s+)?(?:the\s+)?(?:methods?|functions?|classes|attributes?|members?|symbols?|cells?)\s+"
                r"(?:(?:defined|contained|declared|implemented|located)\s+)?(?:in|of|inside|within|by)\b",
                re.I,
            ),
        ],
    ),
    # --- CONTAINER_OF (incoming CONTAINS: container <- member) ---
    (
        QueryIntent.CONTAINER_OF,
        RelationType.CONTAINS.value,
        "in",
        0.90,
        "container_of_rule",
        [
            re.compile(
                r"\b(?:which|what)\s+(?:class|module|file|notebook)\s+(?:contains|defines|declares|owns|has|implements)\b",
                re.I,
            ),
            re.compile(
                r"\bwhere\s+is\s+(?:the\s+)?(?:class|function|method|symbol)?\s*`?[A-Za-z_][A-Za-z0-9_.]*`?\s+(?:defined|declared|located|implemented)\b",
                re.I,
            ),
        ],
    ),
]

# Guarded usage pattern: only trigger CALLED_BY on "where is X used" when X is a code symbol
_WHERE_USED_RE = re.compile(r"\bwhere\s+is\b.+\bused\b", re.I)

_SEMANTIC_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:how\s+(?:does|do|is|are)|why\s+(?:does|do|is|are)|"
        r"explain(?:\s+how|\s+why|\s+what)?|describe(?:\s+how)?|"
        r"what\s+is\s+the\s+purpose\s+of|what\s+does\s+.+\s+do\b|"
        r"where\s+is\s+(?:the\s+)?.+\s+(?:calculated|computed|handled|configured|initialized|applied|used))\b",
        re.I,
    ),
]


class QueryIntentClassifier:
    """
    Rule-based English query intent classifier with optional Graph-Aware Symbol Linking.

    Maps natural-language English code questions into a structured `QueryPlan`
    specifying `intent`, `relation_types`, `directions`, `max_hops`, `confidence`,
    `target_symbol`, and `target_symbols`.
    """

    def classify(
        self,
        question: str,
        *,
        graph: KnowledgeGraph | None = None,
    ) -> QueryPlan:
        q = (question or "").strip()
        if not q:
            return QueryPlan(
                intent=QueryIntent.UNKNOWN,
                confidence=0.0,
                matched_rule="empty_query",
            )

        raw_candidates = _extract_symbol_candidates(q)
        explicit_code_cands = _extract_explicit_code_candidates(q)
        matched_graph_entities: list[Entity] = []

        if graph is not None:
            matched_graph_entities = extract_symbol_mentions(
                q, graph, target_symbols=raw_candidates or None
            )
            if matched_graph_entities:
                target_symbols = list(
                    dict.fromkeys(
                        e.file_path
                        if e.entity_type in (EntityType.MODULE, EntityType.NOTEBOOK)
                        else (e.qualified_name or e.name)
                        for e in matched_graph_entities
                    )
                )
            else:
                # Preserve only explicit code-formatted identifiers (e.g. `NonExistent.foo`)
                # so downstream abstention can detect nonexistent symbol queries, while
                # dropping unlinked tech nouns like "HuggingFace" or "PyTorch".
                target_symbols = explicit_code_cands
        else:
            target_symbols = raw_candidates

        primary_symbol = target_symbols[0] if target_symbols else None

        # 1. Check explicit multi-hop patterns first
        for rel_seq, dir_seq, conf, rule_name, pattern in _MULTI_HOP_RULES:
            if pattern.search(q):
                plan = QueryPlan(
                    intent=QueryIntent.MULTI_HOP,
                    relation_types=list(rel_seq),
                    directions=list(dir_seq),
                    max_hops=len(rel_seq),
                    confidence=conf,
                    target_symbol=primary_symbol,
                    target_symbols=target_symbols,
                    matched_rule=rule_name,
                )
                logger.debug(f"QueryIntentClassifier: {plan}")
                return plan

        # 2. Check GLOBAL repository/architecture overview patterns
        for idx, pat in enumerate(_GLOBAL_PATTERNS):
            if pat.search(q):
                plan = QueryPlan(
                    intent=QueryIntent.GLOBAL,
                    relation_types=[],
                    directions=[],
                    max_hops=0,
                    confidence=0.90,
                    target_symbol=primary_symbol,
                    target_symbols=target_symbols,
                    matched_rule=f"global_overview_{idx}",
                )
                logger.debug(f"QueryIntentClassifier: {plan}")
                return plan

        # 3. Check single-hop explicit relation patterns
        for intent, rel_type, direction, conf, rule_name, patterns in _SINGLE_HOP_RULES:
            for pat in patterns:
                if pat.search(q):
                    plan = QueryPlan(
                        intent=intent,
                        relation_types=[rel_type],
                        directions=[direction],
                        max_hops=1,
                        confidence=conf,
                        target_symbol=primary_symbol,
                        target_symbols=target_symbols,
                        matched_rule=rule_name,
                    )
                    logger.debug(f"QueryIntentClassifier: {plan}")
                    return plan

        # 3b. Guarded "where is <code_symbol> used?" -> CALLED_BY only if a real code symbol is named
        if _WHERE_USED_RE.search(q) and (matched_graph_entities or explicit_code_cands):
            plan = QueryPlan(
                intent=QueryIntent.CALLED_BY,
                relation_types=[RelationType.CALLS.value],
                directions=["in"],
                max_hops=1,
                confidence=0.85,
                target_symbol=primary_symbol,
                target_symbols=target_symbols,
                matched_rule="called_by_where_used_symbol",
            )
            logger.debug(f"QueryIntentClassifier: {plan}")
            return plan

        # 4. Check semantic code-explanation patterns
        for idx, pat in enumerate(_SEMANTIC_PATTERNS):
            if pat.search(q):
                plan = QueryPlan(
                    intent=QueryIntent.SEMANTIC,
                    relation_types=[],
                    directions=[],
                    max_hops=0,
                    confidence=0.80,
                    target_symbol=primary_symbol,
                    target_symbols=target_symbols,
                    matched_rule=f"semantic_rule_{idx}",
                )
                logger.debug(f"QueryIntentClassifier: {plan}")
                return plan

        # 5. Fallback: UNKNOWN (no forced relation restriction)
        plan = QueryPlan(
            intent=QueryIntent.UNKNOWN,
            relation_types=[],
            directions=[],
            max_hops=0,
            confidence=0.40,
            target_symbol=primary_symbol,
            target_symbols=target_symbols,
            matched_rule="fallback_unknown",
        )
        logger.debug(f"QueryIntentClassifier: {plan}")
        return plan
