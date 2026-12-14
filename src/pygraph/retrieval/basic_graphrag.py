"""B2 — Basic GraphRAG baseline (unfiltered graph expansion from vector seeds)."""

from __future__ import annotations

from loguru import logger

from pygraph.graph.schema import KnowledgeGraph
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.retrieval.base import EvidenceChunk, RetrievalResult, assemble_evidence
from pygraph.retrieval.vector_rag import VectorRetriever


class BasicGraphRetriever:
    """
    B2 — Basic GraphRAG baseline (SKILL.md §9.4).

    Starts from the same vector seed chunks as B1, maps the top seeds to graph
    entities, and expands k-hop neighbors across ALL relation types and BOTH
    directions (`direction="both"`, `relation_types=None`), subject to the
    same `max_graph_nodes` and `context_token_budget` as P1.
    """

    def __init__(
        self,
        repo_name: str,
        graph: KnowledgeGraph,
        store: MetadataStore,
        vector_retriever: VectorRetriever | None = None,
        *,
        hop_decay: float = 0.02,
    ) -> None:
        self.repo_name = repo_name
        self.graph = graph
        self._store = store
        self._vector_retriever = vector_retriever
        self.hop_decay = hop_decay

    async def retrieve(
        self,
        question: str,
        seed_chunks: list[EvidenceChunk] | None = None,
        max_hops: int = 1,
        *,
        top_k: int = 10,
        max_graph_nodes: int = 30,
        context_token_budget: int = 6000,
    ) -> RetrievalResult:
        """
        Expand unfiltered graph neighbors around *seed_chunks* and return a `RetrievalResult`.
        """
        if seed_chunks is None:
            if self._vector_retriever is None:
                raise ValueError("seed_chunks must be provided when vector_retriever is None")
            seed_chunks = await self._vector_retriever.retrieve_seeds(question, top_k=top_k)

        if not seed_chunks:
            return RetrievalResult(
                strategy="B2",
                question=question,
                fallback_reason="no_vector_seeds",
            )

        # Map seed entities to their best initial vector score
        seed_entity_scores: dict[str, float] = {}
        seed_entities: list[str] = []
        for sc in seed_chunks:
            eid = sc.entity_id
            if not eid:
                continue
            if eid not in seed_entity_scores:
                seed_entities.append(eid)
                seed_entity_scores[eid] = sc.vector_score
            else:
                seed_entity_scores[eid] = max(seed_entity_scores[eid], sc.vector_score)

        # Perform unfiltered BFS across all relation types and both directions
        hop_distances, traversed_edges = self.graph.bfs_traverse(
            seed_entities,
            max_hops=max_hops,
            relation_types=None,
            direction="both",
            resolved_only=False,
            max_nodes=max_graph_nodes,
        )

        # Compute parent-seed score for each expanded node so 1-hop neighbors of top seeds
        # rank immediately after their parent seed rather than behind all low-ranked seeds.
        parent_seed_score: dict[str, float] = dict(seed_entity_scores)
        for edge in traversed_edges:
            u = edge["source_id"]
            v = edge["target_id"]
            if u in parent_seed_score and v not in seed_entity_scores:
                parent_seed_score[v] = max(
                    parent_seed_score.get(v, 0.0), parent_seed_score[u]
                )
            if v in parent_seed_score and u not in seed_entity_scores:
                parent_seed_score[u] = max(
                    parent_seed_score.get(u, 0.0), parent_seed_score[v]
                )

        max_seed_score = max(seed_entity_scores.values(), default=0.5)
        entity_scores: dict[str, float] = {}
        for eid, hop in hop_distances.items():
            if hop == 0:
                entity_scores[eid] = seed_entity_scores.get(eid, max_seed_score)
            else:
                base_s = parent_seed_score.get(eid, max_seed_score)
                entity_scores[eid] = max(0.05, base_s - self.hop_decay * hop)

        candidates: list[EvidenceChunk] = [
            EvidenceChunk(
                chunk=sc.chunk,
                score=sc.vector_score,
                vector_score=sc.vector_score,
                hop_distance=0,
                source_strategy="B2",
                reached_via="vector_seed",
            )
            for sc in seed_chunks
        ]

        expanded_eids = [
            eid for eid, h in hop_distances.items() if h > 0 and eid in self.graph.entities
        ]
        if expanded_eids:
            expanded_chunks = self._store.get_chunks_by_entity_ids(self.repo_name, expanded_eids)
            for ch in expanded_chunks:
                hop = hop_distances.get(ch.entity_id, 1)
                score = entity_scores.get(ch.entity_id, 0.1)
                candidates.append(
                    EvidenceChunk(
                        chunk=ch,
                        score=score,
                        vector_score=0.0,
                        hop_distance=hop,
                        source_strategy="B2",
                        reached_via="unfiltered_bfs",
                    )
                )

        selected, total_tokens = assemble_evidence(
            candidates,
            top_k=top_k,
            context_token_budget=context_token_budget,
        )

        logger.debug(
            f"BasicGraphRetriever (B2): seeds={len(seed_entities)}, "
            f"visited_nodes={len(hop_distances)}, selected_chunks={len(selected)}"
        )

        return RetrievalResult(
            strategy="B2",
            question=question,
            evidence=selected,
            seed_entities=seed_entities,
            traversed_nodes=list(hop_distances.keys()),
            traversed_edges=traversed_edges,
            hop_distances=hop_distances,
            retrieval_scores={c.chunk_id: c.score for c in selected},
            total_tokens=total_tokens,
        )
