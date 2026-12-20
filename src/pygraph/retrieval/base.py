"""Shared retrieval data structures, token budgeting, and evidence deduplication."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from pygraph.config import get_settings
from pygraph.models import CodeChunk

# Approximate fixed formatting overhead per chunk in `prompt.py`
# (`### Evidence N [file:Lstart-Lend]\nSymbol: ... | Hop: ... | Via: ...\n```python\n...``` `)
HEADER_TOKEN_OVERHEAD = 20


def estimate_tokens(text: str) -> int:
    """
    Deterministic token count approximation for code and prose.

    Uses ~4 characters per token (minimum 1 for non-empty strings) so that
    all retrieval strategies enforce the exact same context budget deterministically.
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
        """Total token estimate including source content, description, and prompt header."""
        return (
            estimate_tokens(self.chunk.content)
            + estimate_tokens(self.chunk.description)
            + HEADER_TOKEN_OVERHEAD
        )


@dataclass
class RetrievalResult:
    """
    Unified retrieval output contract across B1, B2, B3, B4, P1, and ablations.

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


def _truncate_chunk_on_lines(chunk: CodeChunk, max_content_chars: int) -> CodeChunk:
    """Truncate *chunk* cleanly on line boundaries and update `line_end` to match."""
    lines = chunk.content.splitlines()
    kept: list[str] = []
    used_chars = 0
    for line in lines:
        add_len = len(line) + (1 if kept else 0)
        if kept and used_chars + add_len > max_content_chars:
            break
        if not kept and len(line) > max_content_chars:
            kept.append(line[:max_content_chars])
            break
        kept.append(line)
        used_chars += add_len

    new_content = "\n".join(kept)
    new_line_end = (
        chunk.line_start + len(kept) - 1
        if chunk.line_start > 0 and kept
        else chunk.line_end
    )
    meta = dict(chunk.metadata)
    meta["truncated"] = True
    return CodeChunk(
        id=chunk.id,
        entity_id=chunk.entity_id,
        entity_type=chunk.entity_type,
        content=new_content,
        description=chunk.description,
        file_path=chunk.file_path,
        line_start=chunk.line_start,
        line_end=new_line_end,
        repo_name=chunk.repo_name,
        context=chunk.context,
        cell_index=chunk.cell_index,
        entity_ids=list(chunk.entity_ids),
        content_hash="",  # Recompute hash for truncated content
        metadata=meta,
    )


def assemble_evidence(
    candidates: list[EvidenceChunk],
    *,
    top_k: int | None = None,
    context_token_budget: int | None = None,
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

    ret_cfg = get_settings().retrieval
    eff_top_k = top_k if top_k is not None else ret_cfg.top_k
    eff_budget = (
        context_token_budget
        if context_token_budget is not None
        else ret_cfg.context_token_budget
    )

    # 1. Deduplicate keeping the best candidate per chunk_id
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
        if len(selected) >= eff_top_k:
            break

        span_key = (cand.file_path, cand.cell_index, cand.start_line, cand.end_line)
        hash_key = (cand.file_path, cand.chunk.content_hash)
        if span_key in seen_spans or (cand.chunk.content_hash and hash_key in seen_hashes):
            continue

        chunk_tokens = cand.estimated_tokens
        if used_tokens + chunk_tokens > eff_budget and selected:
            continue
        if chunk_tokens > eff_budget and not selected:
            # Truncate single oversized chunk cleanly on line boundaries with updated line_end
            desc_tokens = estimate_tokens(cand.chunk.description)
            avail_content_tokens = max(25, eff_budget - HEADER_TOKEN_OVERHEAD - desc_tokens)
            truncated_chunk = _truncate_chunk_on_lines(
                cand.chunk, max_content_chars=avail_content_tokens * 4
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
