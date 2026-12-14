"""B0 — Direct Graph Lookup baseline (deterministic symbol lookup + traversal without vector seeds)."""

from __future__ import annotations

import re
from typing import Any

from pygraph.graph.schema import KnowledgeGraph
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.models import Entity, EntityType
from pygraph.retrieval.base import EvidenceChunk, RetrievalResult, assemble_evidence

_BACKTICK_RE = re.compile(r"`([^`]+)`")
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
        "the",
        "and",
        "or",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "to",
        "with",
        "by",
        "at",
        "as",
        "an",
        "call",
        "calls",
        "called",
        "import",
        "imports",
        "imported",
        "inherit",
        "inherits",
        "inherited",
        "subclass",
        "subclasses",
        "base",
        "class",
        "classes",
        "function",
        "functions",
        "method",
        "methods",
        "module",
        "modules",
        "file",
        "files",
        "contain",
        "contains",
        "defined",
        "define",
        "used",
        "use",
        "repo",
        "repository",
        # Vietnamese query words
        "ham",
        "lop",
        "nao",
        "goi",
        "duoc",
        "ke",
        "thua",
        "chua",
        "trong",
        "cua",
        "nhung",
        "cac",
        "gi",
        "tai",
        "sao",
        "o",
        "dau",
    }
)


def extract_symbol_mentions(
    question: str,
    graph: KnowledgeGraph,
    *,
    target_symbol: str | None = None,
) -> list[Entity]:
    """
    Resolve explicit symbol or file names mentioned in *question* against *graph*.

    Priority:
    1. Explicit `target_symbol` from `QueryPlan` (if provided).
    2. Backtick-quoted spans (e.g. `` `Trainer.train` `` or `` `mingpt/model.py` ``).
    3. Dotted identifiers or code tokens matching entity `qualified_name`, `name`, or `file_path`.
    """
    matched: list[Entity] = []
    seen_ids: set[str] = set()

    def _add_entities(ents: list[Entity]) -> None:
        for e in ents:
            if e.id not in seen_ids:
                seen_ids.add(e.id)
                matched.append(e)

    def _lookup_token(tok: str, *, allow_bare_module: bool = True) -> list[Entity]:
        clean = tok.strip().strip("`'\"()[]{}:,;?").rstrip(".")
        if not clean:
            return []
        if clean.endswith("()"):
            clean = clean[:-2]
        # 1. Direct entity name / qualified_name lookup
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
        # 2. File path match (e.g. `trainer.py` or `mingpt/trainer.py`)
        norm_clean = clean.replace("\\", "/")
        if norm_clean.endswith((".py", ".ipynb")):
            return [
                e
                for e in graph.entities.values()
                if (e.file_path == norm_clean or e.file_path.endswith(f"/{norm_clean}"))
                and e.id.endswith(e.file_path)
            ]
        return []

    # 1. Explicit target_symbol
    if target_symbol:
        _add_entities(_lookup_token(target_symbol))
        if matched:
            return matched

    # 2. Backticked identifiers
    for m in _BACKTICK_RE.finditer(question):
        _add_entities(_lookup_token(m.group(1)))
    if matched:
        return matched

    # 3. Dotted tokens first (e.g. `Trainer.train`, `trainer.py`), then single identifiers
    tokens = _TOKEN_RE.findall(question)
    dotted_tokens = [t for t in tokens if "." in t or "/" in t]
    for tok in dotted_tokens:
        _add_entities(_lookup_token(tok))
    if matched:
        return matched

    for tok in tokens:
        if len(tok) < 2:
            continue
        if tok.lower() in _QUERY_STOPWORDS and not any(c.isupper() for c in tok):
            continue
        # Avoid matching common lowercase English prose words (e.g. "setup", "model",
        # "data") against bare module/notebook stems (setup.py, model.py).
        is_code_like = ("_" in tok) or any(c.isupper() for c in tok)
        _add_entities(_lookup_token(tok, allow_bare_module=is_code_like))

    return matched


class DirectGraphRetriever:
    """
    B0 — Direct Graph Lookup baseline (SKILL.md §3.3 & §9.3).

    Resolves explicit symbol names in the question directly to graph nodes
    and traverses the requested relation edges without calling vector search.
    If no entity name in the question matches the graph, returns an empty
    result (`fallback_reason="no_symbol_match"`).
    """

    def __init__(
        self,
        repo_name: str,
        graph: KnowledgeGraph,
        store: MetadataStore,
        *,
        hop_decay: float = 0.15,
    ) -> None:
        self.repo_name = repo_name
        self.graph = graph
        self._store = store
        self.hop_decay = hop_decay

    def retrieve(
        self,
        question: str,
        plan: Any | None = None,
        *,
        top_k: int = 10,
        max_hops: int = 1,
        max_graph_nodes: int = 30,
        context_token_budget: int = 6000,
    ) -> RetrievalResult:
        """Run deterministic symbol lookup + graph traversal without vector embeddings."""
        target_symbol = getattr(plan, "target_symbol", None) if plan is not None else None
        seed_entities_objs = extract_symbol_mentions(
            question,
            self.graph,
            target_symbol=target_symbol,
        )

        if not seed_entities_objs:
            return RetrievalResult(
                strategy="B0",
                question=question,
                query_plan=plan,
                fallback_reason="no_symbol_match",
            )

        seed_ids = [e.id for e in seed_entities_objs]

        # Determine traversal parameters from QueryPlan if provided, else 1-hop unfiltered
        rel_types = getattr(plan, "relation_types", None) if plan is not None else None
        directions = getattr(plan, "directions", None) if plan is not None else None
        eff_hops = getattr(plan, "max_hops", max_hops) if plan is not None else max_hops

        step_plan: list[tuple[str, str]] | None = None
        direction = "both"
        if rel_types and directions:
            if len(rel_types) > 1 and len(rel_types) == len(directions):
                step_plan = list(zip(rel_types, directions))
            else:
                direction = directions[0]

        hop_distances, traversed_edges = self.graph.bfs_traverse(
            seed_ids,
            max_hops=eff_hops,
            relation_types=rel_types if rel_types else None,
            direction=direction,
            step_plan=step_plan,
            resolved_only=False,
            max_nodes=max_graph_nodes,
        )

        reached_ids = [eid for eid in hop_distances if eid in self.graph.entities]
        chunks = self._store.get_chunks_by_entity_ids(self.repo_name, reached_ids)

        candidates: list[EvidenceChunk] = []
        for ch in chunks:
            hop = hop_distances.get(ch.entity_id, 0)
            score = max(0.1, 1.0 - self.hop_decay * hop)
            candidates.append(
                EvidenceChunk(
                    chunk=ch,
                    score=score,
                    vector_score=0.0,
                    hop_distance=hop,
                    source_strategy="B0",
                    reached_via="symbol_seed" if hop == 0 else "direct_graph_bfs",
                )
            )

        selected, total_tokens = assemble_evidence(
            candidates,
            top_k=top_k,
            context_token_budget=context_token_budget,
        )

        return RetrievalResult(
            strategy="B0",
            question=question,
            evidence=selected,
            seed_entities=seed_ids,
            query_plan=plan,
            traversed_nodes=list(hop_distances.keys()),
            traversed_edges=traversed_edges,
            hop_distances=hop_distances,
            retrieval_scores={c.chunk_id: c.score for c in selected},
            total_tokens=total_tokens,
        )
