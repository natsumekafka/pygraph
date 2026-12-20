"""B3 — Vanilla k-hop Ego-Graph RAG baseline (unfiltered BFS subgraph expansion)."""

from __future__ import annotations

from loguru import logger

from pygraph.config import get_settings
from pygraph.graph.schema import KnowledgeGraph
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.retrieval.b1_vector_rag import VectorRetriever
from pygraph.retrieval.base import EvidenceChunk, RetrievalResult, assemble_evidence


class BasicGraphRetriever:
    """
    B3 — Vanilla k-hop Ego-Graph RAG baseline (canonical unfiltered subgraph GraphRAG;
    Peng et al., 2024; Han et al., 2025, arXiv:2501.00309).

    Starts from the same dense vector seed chunks as B1, maps seeds to graph entities,
    and expands unfiltered `k`-hop neighbors across ALL relation types and BOTH
    directions (`direction="both"`, `relation_types=None`), excluding external stubs.
    Expanded candidates are scored parameter-free by inverse hop distance
    `parent_seed_score / (1 + hop)`, subject to the shared `max_graph_nodes` and
    `context_token_budget`.
    """

    def __init__(
        self,
        repo_name: str,
        graph: KnowledgeGraph,
        store: MetadataStore,
        vector_retriever: VectorRetriever | None = None,
    ) -> None:
        self.repo_name = repo_name
        self.graph = graph
        self._store = store
        self._vector_retriever = vector_retriever

    async def retrieve(
        self,
        question: str,
        seed_chunks: list[EvidenceChunk] | None = None,
        max_hops: int | None = None,
        *,
        top_k: int | None = None,
        max_graph_nodes: int | None = None,
        context_token_budget: int | None = None,
    ) -> RetrievalResult:
        """Expand unfiltered graph neighbors around *seed_chunks* and return a `RetrievalResult`."""
        ret_cfg = get_settings().retrieval
        eff_top_k = top_k if top_k is not None else ret_cfg.top_k
        eff_hops = max_hops if max_hops is not None else ret_cfg.max_hops
        eff_max_nodes = (
            max_graph_nodes if max_graph_nodes is not None else ret_cfg.max_graph_nodes
        )
        eff_budget = (
            context_token_budget
            if context_token_budget is not None
            else ret_cfg.context_token_budget
        )

        if seed_chunks is None:
            if self._vector_retriever is None:
                raise ValueError("seed_chunks must be provided when vector_retriever is None")
            seed_chunks = await self._vector_retriever.retrieve_seeds(question, top_k=eff_top_k)

        if not seed_chunks:
            return RetrievalResult(
                strategy="B3",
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
            max_hops=eff_hops,
            relation_types=None,
            direction="both",
            resolved_only=False,
            max_nodes=eff_max_nodes,
        )

        # Propagate parent-seed score strictly in ascending BFS level order
        parent_seed_score: dict[str, float] = dict(seed_entity_scores)
        edges_by_hop = sorted(traversed_edges, key=lambda e: int(e.get("hop", 1)))
        for edge in edges_by_hop:
            u = edge["source_id"]
            v = edge["target_id"]
            hop_u = hop_distances.get(u)
            hop_v = hop_distances.get(v)
            if hop_u is not None and hop_v is not None:
                if hop_u < hop_v and u in parent_seed_score:
                    parent_seed_score[v] = max(
                        parent_seed_score.get(v, 0.0), parent_seed_score[u]
                    )
                elif hop_v < hop_u and v in parent_seed_score:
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
                entity_scores[eid] = base_s / (1.0 + hop)

        candidates: list[EvidenceChunk] = [
            EvidenceChunk(
                chunk=sc.chunk,
                score=sc.vector_score,
                vector_score=sc.vector_score,
                hop_distance=0,
                source_strategy="B3",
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
                        source_strategy="B3",
                        reached_via="unfiltered_bfs",
                    )
                )

        selected, total_tokens = assemble_evidence(
            candidates,
            top_k=eff_top_k,
            context_token_budget=eff_budget,
        )

        logger.debug(
            f"BasicGraphRetriever (B3): seeds={len(seed_entities)}, "
            f"visited_nodes={len(hop_distances)}, selected_chunks={len(selected)}"
        )

        return RetrievalResult(
            strategy="B3",
            question=question,
            evidence=selected,
            seed_entities=seed_entities,
            traversed_nodes=list(hop_distances.keys()),
            traversed_edges=traversed_edges,
            hop_distances=hop_distances,
            retrieval_scores={c.chunk_id: c.score for c in selected},
            total_tokens=total_tokens,
        )
