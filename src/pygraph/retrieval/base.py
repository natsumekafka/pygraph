"""Shared retrieval data structures, token budgeting, and evidence deduplication."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from pygraph.models import CodeChunk


def estimate_tokens(text: str) -> int:
    """
    Deterministic token count approximation for code and prose.

    Uses ~4 characters per token (minimum 1 for non-empty strings) so that
    B0, B1, B2, and P1 enforce the exact same context budget deterministically.
    """
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


@dataclass
class EvidenceChunk:
    """A retrieved code chunk annotated with relevance score and graph provenance."""

    chunk: CodeChunk
    score: float
    vector_score: float = 0.0
    hop_distance: int = 0
    source_strategy: str = ""
    reached_via: str = "vector_seed"

    @property
    def chunk_id(self) -> str:
        return self.chunk.id

    @property
    def entity_id(self) -> str:
        return self.chunk.entity_id

    @property
    def file_path(self) -> str:
        return self.chunk.file_path

    @property
    def start_line(self) -> int:
        return self.chunk.line_start

    @property
    def end_line(self) -> int:
        return self.chunk.line_end

    @property
    def cell_index(self) -> int | None:
        return self.chunk.cell_index

    @property
    def content(self) -> str:
        return self.chunk.content

    @property
    def estimated_tokens(self) -> int:
        return estimate_tokens(self.chunk.content)


@dataclass
class RetrievalResult:
    """
    Unified retrieval output contract across B0, B1, B2, and P1.

    Exposes selected evidence chunks alongside the full retrieval trace
    (seed entities, query plan, traversed nodes/edges, true BFS hop distances,
    and per-chunk scores) for evaluation and visualization.
    """

    strategy: str
    question: str
    evidence: list[EvidenceChunk] = field(default_factory=list)
    seed_entities: list[str] = field(default_factory=list)
    query_plan: Any | None = None
    traversed_nodes: list[str] = field(default_factory=list)
    traversed_edges: list[dict] = field(default_factory=list)
    hop_distances: dict[str, int] = field(default_factory=dict)
    retrieval_scores: dict[str, float] = field(default_factory=dict)
    total_tokens: int = 0
    fallback_reason: str = ""


def assemble_evidence(
    candidates: list[EvidenceChunk],
    *,
    top_k: int = 10,
    context_token_budget: int = 6000,
) -> tuple[list[EvidenceChunk], int]:
    """
    Deduplicate, rank, and select evidence chunks under a fixed context token budget.

    Rules:
    1. Deduplicate by `chunk_id` and by exact `(file_path, cell_index, start_line, end_line)`
       or `content_hash`, keeping the highest-scoring (and closest-hop) instance.
    2. Sort deterministically by `(-score, hop_distance, chunk_id)`.
    3. Greedily select up to `top_k` chunks without exceeding `context_token_budget`.
    """
    if not candidates:
        return [], 0

    # 1. Deduplicate keeping the best candidate per chunk_id and source span
    by_id: dict[str, EvidenceChunk] = {}
    for cand in candidates:
        existing = by_id.get(cand.chunk_id)
        if existing is None or (cand.score, -cand.hop_distance) > (
            existing.score,
            -existing.hop_distance,
        ):
            by_id[cand.chunk_id] = cand

    unique_candidates = list(by_id.values())
    unique_candidates.sort(
        key=lambda c: (-round(c.score, 8), c.hop_distance, c.chunk_id)
    )

    selected: list[EvidenceChunk] = []
    seen_spans: set[tuple[str, int | None, int, int]] = set()
    seen_hashes: set[tuple[str, str]] = set()
    used_tokens = 0

    for cand in unique_candidates:
        if len(selected) >= top_k:
            break

        span_key = (cand.file_path, cand.cell_index, cand.start_line, cand.end_line)
        hash_key = (cand.file_path, cand.chunk.content_hash)
        if span_key in seen_spans or (cand.chunk.content_hash and hash_key in seen_hashes):
            continue

        chunk_tokens = cand.estimated_tokens
        if used_tokens + chunk_tokens > context_token_budget and selected:
            continue
        if chunk_tokens > context_token_budget and not selected:
            # Truncate single oversized chunk only if it alone exceeds the entire budget
            max_chars = max(100, context_token_budget * 4)
            truncated_chunk = CodeChunk(
                id=cand.chunk.id,
                entity_id=cand.chunk.entity_id,
                entity_type=cand.chunk.entity_type,
                content=cand.chunk.content[:max_chars],
                description=cand.chunk.description,
                file_path=cand.chunk.file_path,
                line_start=cand.chunk.line_start,
                line_end=cand.chunk.line_end,
                repo_name=cand.chunk.repo_name,
                context=cand.chunk.context,
                cell_index=cand.chunk.cell_index,
                entity_ids=list(cand.chunk.entity_ids),
                content_hash=cand.chunk.content_hash,
                metadata=dict(cand.chunk.metadata),
            )
            cand = EvidenceChunk(
                chunk=truncated_chunk,
                score=cand.score,
                vector_score=cand.vector_score,
                hop_distance=cand.hop_distance,
                source_strategy=cand.source_strategy,
                reached_via=cand.reached_via,
            )
            chunk_tokens = cand.estimated_tokens

        seen_spans.add(span_key)
        if cand.chunk.content_hash:
            seen_hashes.add(hash_key)
        selected.append(cand)
        used_tokens += chunk_tokens

    return selected, used_tokens
