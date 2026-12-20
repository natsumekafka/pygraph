"""B1 — Vector RAG retriever (pure vector similarity baseline)."""

from __future__ import annotations

from loguru import logger

from pygraph.config import get_settings
from pygraph.indexing.embedder import EmbeddingService
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.indexing.vector_store import VectorResult, VectorStore
from pygraph.models import CodeChunk, EntityType
from pygraph.retrieval.base import EvidenceChunk, RetrievalResult, assemble_evidence


class VectorRetriever:
    """
    B1 — Standard Vector RAG baseline.

    Embeds the natural-language question, retrieves top-k chunks by cosine
    similarity from ChromaDB, maps them to `CodeChunk` records from SQLite,
    and applies the shared context token budget.
    """

    def __init__(
        self,
        repo_name: str,
        vec: VectorStore,
        store: MetadataStore,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self.repo_name = repo_name
        self._vec = vec
        self._store = store
        self._embedder = embedder or EmbeddingService()

    async def retrieve_seeds(
        self,
        question: str,
        top_k: int = 10,
    ) -> list[EvidenceChunk]:
        """
        Embed *question* and return the top-k vector seed chunks (`hop_distance=0`).

        Shared identically across B1, B2, and P1 so the initial vector seed set is
        controlled across all vector-seeded strategies.
        """
        if not question or not question.strip():
            return []

        if hasattr(self._embedder, "embed_query"):
            query_vec = await self._embedder.embed_query(question)
            if not query_vec:
                return []
        else:
            vecs = await self._embedder.embed_texts([question])
            if not vecs:
                return []
            query_vec = vecs[0]

        hits = await self._vec.query(query_vec, n_results=top_k)
        seeds: list[EvidenceChunk] = []

        for hit in hits:
            # ChromaDB cosine distance is in [0, 2]; convert to similarity in [0, 1]
            sim = max(0.0, min(1.0, 1.0 - float(hit.score)))
            chunk = self._store.get_chunk(hit.chunk_id)
            if chunk is None:
                chunk = _chunk_from_vector_hit(hit, self.repo_name)
            seeds.append(
                EvidenceChunk(
                    chunk=chunk,
                    score=sim,
                    vector_score=sim,
                    hop_distance=0,
                    source_strategy="B1",
                    reached_via="vector_seed",
                )
            )

        logger.debug(f"VectorRetriever.retrieve_seeds: {len(seeds)} seed chunks")
        return seeds

    async def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        *,
        context_token_budget: int | None = None,
        seed_chunks: list[EvidenceChunk] | None = None,
    ) -> RetrievalResult:
        """Run B1 (Vector-only RAG) and return a structured `RetrievalResult`."""
        ret_cfg = get_settings().retrieval
        eff_top_k = top_k if top_k is not None else ret_cfg.top_k
        eff_budget = (
            context_token_budget
            if context_token_budget is not None
            else ret_cfg.context_token_budget
        )
        seeds = (
            list(seed_chunks)
            if seed_chunks is not None
            else await self.retrieve_seeds(question, top_k=eff_top_k)
        )

        selected, total_tokens = assemble_evidence(
            seeds,
            top_k=eff_top_k,
            context_token_budget=eff_budget,
        )
        seed_entities = list(dict.fromkeys(c.entity_id for c in seeds if c.entity_id))

        return RetrievalResult(
            strategy="B1",
            question=question,
            evidence=selected,
            seed_entities=seed_entities,
            traversed_nodes=seed_entities,
            traversed_edges=[],
            hop_distances={eid: 0 for eid in seed_entities},
            retrieval_scores={c.chunk_id: c.score for c in selected},
            total_tokens=total_tokens,
            fallback_reason="empty_vector_index" if not seeds else "",
        )


def _chunk_from_vector_hit(hit: VectorResult, default_repo: str) -> CodeChunk:
    """Fallback reconstruction if a chunk exists in ChromaDB but not in SQLite."""
    meta = hit.metadata or {}
    etype_str = str(meta.get("entity_type", EntityType.FUNCTION.value))
    try:
        etype = EntityType(etype_str)
    except ValueError:
        etype = EntityType.FUNCTION
    raw_cell = meta.get("cell_index")
    cell_idx = (
        raw_cell
        if isinstance(raw_cell, int) and not isinstance(raw_cell, bool)
        else None
    )
    return CodeChunk(
        id=hit.chunk_id,
        entity_id=str(meta.get("entity_id", hit.chunk_id)),
        entity_type=etype,
        content=hit.document or "",
        description="",
        file_path=str(meta.get("file_path", "")),
        line_start=int(meta.get("start_line", 0)),
        line_end=int(meta.get("end_line", 0)),
        repo_name=str(meta.get("repo_name", default_repo)),
        context=str(meta.get("context", "")),
        cell_index=cell_idx,
        content_hash=str(meta.get("content_hash", "")),
        metadata=dict(meta),
    )
