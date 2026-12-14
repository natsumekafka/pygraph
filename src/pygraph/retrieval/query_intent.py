"""Rule-based Query Intent Classifier and QueryPlan for Relation-Aware GraphRAG (P1)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum

from loguru import logger

from pygraph.models import RelationType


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
    """
    Structured retrieval plan produced by `QueryIntentClassifier` (SKILL.md §9.2).
    """

    intent: QueryIntent
    relation_types: list[str] = field(default_factory=list)
    directions: list[str] = field(default_factory=list)
    max_hops: int = 0
    confidence: float = 0.5
    target_symbol: str | None = None
    matched_rule: str = ""


_BACKTICK_RE = re.compile(r"`([^`]+)`")
_DOTTED_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:[./][A-Za-z0-9_]+)+)\b")
_CAMEL_OR_SNAKE_RE = re.compile(
    r"\b([A-Z]+[a-z0-9]+[A-Z][a-zA-Z0-9]*|[A-Z]{2,}[a-zA-Z0-9]*|[a-zA-Z_][a-zA-Z0-9_]*_[a-zA-Z0-9_]+)\b"
)

_NON_SYMBOL_WORDS = frozenset(
    {
        "what",
        "which",
        "where",
        "when",
        "who",
        "why",
        "how",
        "does",
        "do",
        "is",
        "are",
        "can",
        "the",
        "this",
        "that",
        "these",
        "those",
        "from",
        "into",
        "with",
        "for",
        "and",
        "or",
        "in",
        "of",
        "to",
        "by",
        "on",
        "at",
        "call",
        "calls",
        "called",
        "calling",
        "invoke",
        "invokes",
        "invoked",
        "import",
        "imports",
        "imported",
        "inherit",
        "inherits",
        "inherited",
        "subclass",
        "subclasses",
        "extend",
        "extends",
        "derive",
        "derives",
        "contain",
        "contains",
        "contained",
        "define",
        "defines",
        "defined",
        "function",
        "functions",
        "method",
        "methods",
        "class",
        "classes",
        "module",
        "modules",
        "file",
        "files",
        "package",
        "packages",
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
    }
)


def _extract_target_symbol(question: str) -> str | None:
    """Extract the most likely explicit code symbol or file path mentioned in *question*."""
    # 1. Backtick-quoted identifier: `Trainer.run`, `mingpt/model.py`, `LoRALayer`
    m = _BACKTICK_RE.search(question)
    if m:
        cand = m.group(1).strip().rstrip("()")
        if cand:
            return cand

    # 2. Dotted symbol or file path: `Trainer.run`, `trainer.py`, `mingpt/trainer.py`
    for dm in _DOTTED_RE.finditer(question):
        cand = dm.group(1).strip().rstrip(".")
        if cand.lower() not in _NON_SYMBOL_WORDS:
            return cand

    # 3. CamelCase or snake_case identifier: `CausalSelfAttention`, `trigger_callbacks`
    for cm in _CAMEL_OR_SNAKE_RE.finditer(question):
        cand = cm.group(1).strip()
        if cand.lower() not in _NON_SYMBOL_WORDS:
            return cand

    # 4. Quoted string ("Trainer" or 'Trainer')
    qm = re.search(r"['\"]([A-Za-z_][A-Za-z0-9_.]*)['\"]", question)
    if qm:
        cand = qm.group(1).strip()
        if cand.lower() not in _NON_SYMBOL_WORDS:
            return cand

    # 5. Token immediately following `class `, `function `, `method `, `module `, `file `, `hàm `, `lớp `
    kw_m = re.search(
        r"\b(?:class|function|method|module|file|hàm|lớp|phương thức)\s+([A-Za-z_][A-Za-z0-9_.]*)",
        question,
    )
    if kw_m:
        cand = kw_m.group(1).strip()
        if cand.lower() not in _NON_SYMBOL_WORDS:
            return cand

    return None


# Single-step rule table: (intent, relation_type, direction, confidence, rule_name, regex_patterns)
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
                r"\b(?:what|which)\s+(?:functions?|methods?|callables?|routines?|symbols?|things?)\s+does\b.+\b(?:call|invoke)\b",
                re.I,
            ),
            re.compile(r"\bwhat\s+does\b.+\b(?:call|invoke)\b", re.I),
            re.compile(
                r"\b(?:what|which)\s+(?:functions?|methods?)\s+(?:are|is)\s+(?:called|invoked)\s+(?:by|in|inside|within)\b",
                re.I,
            ),
            re.compile(
                r"\b(?:list|show|find)\s+(?:all\s+)?(?:functions?|methods?|calls?)\s+(?:called|invoked|made)\s+(?:by|in|inside)\b",
                re.I,
            ),
            re.compile(
                r"(?:gọi\s+(?:những|các)?\s*(?:hàm|phương thức)\s+nào|gọi\s+tới\s+(?:hàm|phương thức)\s+nào)",
                re.I,
            ),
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
                r"\b(?:what|which|who)\s+(?:(?:functions?|methods?|classes|modules?|files?|places?)\s+)?(?:calls?|invokes?)\b",
                re.I,
            ),
            re.compile(
                r"\bwhere\s+is\b.+\b(?:called|invoked|used)\b",
                re.I,
            ),
            re.compile(
                r"\b(?:find|list|show)\s+(?:all\s+)?callers?\s+of\b",
                re.I,
            ),
            re.compile(
                r"(?:(?:hàm|phương thức|lớp|file|nơi)\s+nào\s+gọi\b|được\s+gọi\s+(?:bởi|ở\s+đâu|trong\s+hàm\s+nào))",
                re.I,
            ),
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
                r"\b(?:what|which)\s+(?:(?:modules?|packages?|libraries|symbols?|files?|dependencies)\s+)?does\b.+\bimport\b",
                re.I,
            ),
            re.compile(
                r"\b(?:what|which)\s+(?:modules?|packages?|symbols?)\s+(?:are|is)\s+imported\s+(?:by|in|inside)\b",
                re.I,
            ),
            re.compile(
                r"(?:import\s+(?:những|các)?\s*(?:module|thư viện|file|gói|symbol)\s+nào|import\s+những\s+gì)",
                re.I,
            ),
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
                r"\b(?:what|which|who)\s+(?:(?:modules?|files?|packages?|scripts?|notebooks?)\s+)?imports?\b",
                re.I,
            ),
            re.compile(
                r"\bwhere\s+is\b.+\bimported\b",
                re.I,
            ),
            re.compile(
                r"(?:(?:module|file|tệp)\s+nào\s+import\b|được\s+import\s+(?:ở\s+đâu|bởi\s+file\s+nào))",
                re.I,
            ),
        ],
    ),
    # --- SUBCLASSES (incoming INHERITS: child -> base, so from base we follow incoming INHERITS) ---
    (
        QueryIntent.SUBCLASSES,
        RelationType.INHERITS.value,
        "in",
        0.93,
        "subclasses_rule",
        [
            re.compile(
                r"\b(?:what|which)\s+classes\s+(?:inherit\s+from|derive\s+from|extend|subclass|implement)\b",
                re.I,
            ),
            re.compile(
                r"\b(?:what|which)\s+(?:are\s+the\s+)?(?:subclasses|child\s+classes|derived\s+classes)\s+of\b",
                re.I,
            ),
            re.compile(
                r"\bwho\s+(?:inherits\s+from|extends|subclasses)\b",
                re.I,
            ),
            re.compile(
                r"(?:(?:những|các)?\s*(?:lớp|class)\s+nào\s+kế\s+thừa\s+từ|lớp\s+con\s+của)",
                re.I,
            ),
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
                r"\b(?:what|which)\s+(?:base\s+|parent\s+|super\s*)?(?:class(?:es)?|types?)?\s*does\b.+\b(?:inherit\s+from|derive\s+from|extend|subclass)\b",
                re.I,
            ),
            re.compile(
                r"\b(?:what|which)\s+(?:is|are)\s+the\s+(?:base|parent|super)\s*class(?:es)?\s+of\b",
                re.I,
            ),
            re.compile(
                r"\bfrom\s+(?:what|which)\s+class\s+does\b.+\b(?:inherit|derive)\b",
                re.I,
            ),
            re.compile(
                r"(?:kế\s+thừa\s+từ\s+(?:lớp|class)\s+nào|lớp\s+cha\s+của)",
                re.I,
            ),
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
                r"\b(?:what|which)\s+(?:methods?|functions?|classes|attributes?|members?|symbols?|cells?)\s+(?:are\s+(?:defined|contained|declared|implemented|inside)\s+(?:in|by|within)|does\s+.+\s+(?:contain|define|have|declare))\b",
                re.I,
            ),
            re.compile(
                r"\b(?:list|show)\s+(?:all\s+)?(?:methods?|functions?|classes)\s+(?:in|of|inside)\b",
                re.I,
            ),
            re.compile(
                r"(?:(?:chứa|định\s+nghĩa|có)\s+(?:những|các)?\s*(?:hàm|phương\s+thức|lớp|class|method)\s+nào|(?:hàm|phương\s+thức|lớp)\s+nào\s+được\s+định\s+nghĩa\s+trong)",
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
                r"\b(?:which|what)\s+(?:class|module|file|notebook)\s+(?:contains|defines|declares|owns|has)\b",
                re.I,
            ),
            re.compile(
                r"\bwhere\s+is\s+(?:the\s+)?(?:class|function|method)?\s*`?[A-Za-z_][A-Za-z0-9_.]*`?\s+(?:defined|declared|located|implemented)\b",
                re.I,
            ),
            re.compile(
                r"(?:(?:lớp|class|module|file)\s+nào\s+(?:chứa|định\s+nghĩa)|được\s+định\s+nghĩa\s+ở\s+(?:lớp|file|module|đâu))",
                re.I,
            ),
        ],
    ),
]

# Multi-hop explicit two-step patterns
_MULTI_HOP_RULES: list[tuple[list[str], list[str], float, str, re.Pattern[str]]] = [
    # Subclasses of X -> methods they contain
    (
        [RelationType.INHERITS.value, RelationType.CONTAINS.value],
        ["in", "out"],
        0.90,
        "multihop_subclasses_methods",
        re.compile(
            r"(?:subclasses\s+of|classes\s+that\s+inherit\s+from).+(?:what\s+methods|methods\s+defined|contain)",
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
            r"(?:methods\s+(?:of|in)\s+class|methods\s+defined\s+in).+\b(?:call|invoke)\b",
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
            r"\b(?:transitively\s+call|2-hop\s+calls|functions\s+called\s+by\s+the\s+functions\s+that.+call)\b",
            re.I,
        ),
    ),
    # Modules that import the module/file containing X
    (
        [RelationType.CONTAINS.value, RelationType.IMPORTS.value],
        ["in", "in"],
        0.88,
        "multihop_container_imported_by",
        re.compile(
            r"\b(?:which|what)\s+(?:modules?|files?)\s+import\s+the\s+(?:module|file)\s+that\s+(?:defines|contains)\b",
            re.I,
        ),
    ),
]

_GLOBAL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:overall\s+architecture|high[- ]level\s+(?:overview|architecture|structure)|summarize\s+(?:this|the)\s+(?:repo|repository|codebase|project)|what\s+is\s+(?:this|the)\s+(?:repo|repository|project)\s+about|main\s+components\s+of\s+(?:this|the)\s+(?:repo|repository))\b",
        re.I,
    ),
    re.compile(
        r"(?:tổng\s+quan\s+(?:kiến\s+trúc|dự\s+án|repo)|kiến\s+trúc\s+tổng\s+thể|repo\s+này\s+làm\s+gì|tóm\s+tắt\s+toàn\s+bộ\s+repo)",
        re.I,
    ),
]

_SEMANTIC_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:how\s+does|how\s+is|why\s+does|why\s+is|explain\s+how|what\s+is\s+the\s+purpose\s+of|where\s+is\s+the\s+.+\s+(?:calculated|computed|handled))\b", re.I),
    re.compile(r"(?:hoạt\s+động\s+như\s+thế\s+nào|tại\s+sao|giải\s+thích\s+cơ\s+chế|được\s+tính\s+toán\s+như\s+thế\s+nào)", re.I),
]


class QueryIntentClassifier:
    """
    Transparent rule-based query intent classifier (SKILL.md §9.1–§9.2).

    Maps natural-language code questions (English or Vietnamese) into a
    structured `QueryPlan` specifying `intent`, `relation_types`,
    `directions`, `max_hops`, `confidence`, and `target_symbol`.
    """

    def classify(self, question: str) -> QueryPlan:
        q = (question or "").strip()
        if not q:
            return QueryPlan(
                intent=QueryIntent.UNKNOWN,
                confidence=0.0,
                matched_rule="empty_query",
            )

        target_symbol = _extract_target_symbol(q)

        # 1. Check explicit multi-hop patterns first
        for rel_seq, dir_seq, conf, rule_name, pattern in _MULTI_HOP_RULES:
            if pattern.search(q):
                plan = QueryPlan(
                    intent=QueryIntent.MULTI_HOP,
                    relation_types=list(rel_seq),
                    directions=list(dir_seq),
                    max_hops=len(rel_seq),
                    confidence=conf,
                    target_symbol=target_symbol,
                    matched_rule=rule_name,
                )
                logger.debug(f"QueryIntentClassifier: {plan}")
                return plan

        # 2. Check GLOBAL repository/architecture overview patterns (Option B hook)
        for idx, pat in enumerate(_GLOBAL_PATTERNS):
            if pat.search(q):
                plan = QueryPlan(
                    intent=QueryIntent.GLOBAL,
                    relation_types=[],
                    directions=[],
                    max_hops=0,
                    confidence=0.90,
                    target_symbol=target_symbol,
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
                        target_symbol=target_symbol,
                        matched_rule=rule_name,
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
                    target_symbol=target_symbol,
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
            target_symbol=target_symbol,
            matched_rule="fallback_unknown",
        )
        logger.debug(f"QueryIntentClassifier: {plan}")
        return plan
