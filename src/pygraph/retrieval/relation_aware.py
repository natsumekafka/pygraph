"""P1 — Relation-Aware GraphRAG retriever (query-intent-conditioned graph expansion)."""

from __future__ import annotations

from loguru import logger

from pygraph.graph.schema import KnowledgeGraph
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.models import CodeChunk
from pygraph.retrieval.base import EvidenceChunk, RetrievalResult, assemble_evidence
from pygraph.retrieval.direct_graph import extract_symbol_mentions
from pygraph.retrieval.query_intent import QueryIntent, QueryIntentClassifier, QueryPlan
from pygraph.retrieval.vector_rag import VectorRetriever


class RelationAwareGraphRetriever:
    """
    P1 — Proposed Relation-Aware GraphRAG strategy (SKILL.md §9.5–§9.7).

    Steps:
    1. Classify the question into a structured `QueryPlan`.
    2. Retrieve vector seed chunks using the shared `VectorRetriever`.
    3. For `SEMANTIC`, `GLOBAL` (current scope), and `UNKNOWN` intents, use semantic
       vector retrieval without forcing an invalid relation traversal.
    4. For relation intents, expand from seed entities strictly along edges allowed
       by `(plan.relation_types, plan.directions, plan.max_hops)`.
    5. Score candidate chunks using the linear evidence ranking formula (§9.7):
           S(c, q) = alpha * S_vector(c, q) + beta * S_symbol(c, q)
                     + gamma * S_relation(c, q) - delta * d(c)
    6. Enforce the exact same deduplication and `context_token_budget` as B1 and B2.
    """

    def __init__(
        self,
        repo_name: str,
        graph: KnowledgeGraph,
        store: MetadataStore,
        vector_retriever: VectorRetriever | None = None,
        classifier: QueryIntentClassifier | None = None,
        *,
        alpha: float = 0.45, # Trọng số độ tương đồng Vector (S_vector)
        beta: float = 0.45,  # Trọng số khớp tên thực thể (S_symbol)
        gamma: float = 0.50,  # Trọng số đi đúng cạnh quan hệ kế hoạch (S_relation)
        delta: float = 0.10, # Hệ số phạt khoảng cách hop (-delta * hop)
    ) -> None:
        self.repo_name = repo_name
        self.graph = graph
        self._store = store
        self._vector_retriever = vector_retriever
        self._classifier = classifier or QueryIntentClassifier()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

    async def retrieve(
        self,
        question: str,
        seed_chunks: list[EvidenceChunk] | None = None,
        plan: QueryPlan | None = None,
        *,
        top_k: int = 10,
        max_graph_nodes: int = 30,
        context_token_budget: int = 6000,
    ) -> RetrievalResult:
        """Run P1 (Relation-Aware GraphRAG) and return a `RetrievalResult` with full trace."""
        if plan is None:
            plan = self._classifier.classify(question)

        if seed_chunks is None:
            if self._vector_retriever is None:
                raise ValueError("seed_chunks must be provided when vector_retriever is None")
            seed_chunks = await self._vector_retriever.retrieve_seeds(question, top_k=top_k)

        # Map vector seed scores by chunk_id and entity_id
        vec_score_by_chunk: dict[str, float] = {}
        vec_score_by_entity: dict[str, float] = {}
        for sc in seed_chunks:
            vec_score_by_chunk[sc.chunk_id] = max(
                vec_score_by_chunk.get(sc.chunk_id, 0.0), sc.vector_score
            )
            if sc.entity_id:
                vec_score_by_entity[sc.entity_id] = max(
                    vec_score_by_entity.get(sc.entity_id, 0.0), sc.vector_score
                )

        # Resolve any explicit symbol named in the query against the graph
        symbol_entities = extract_symbol_mentions(
            question,
            self.graph,
            target_symbol=plan.target_symbol,
        )
        symbol_entity_ids = {e.id for e in symbol_entities}

        # Fallback for SEMANTIC, GLOBAL (in current scope), or UNKNOWN intents:
        # do NOT force a graph relation constraint when no relation is implied (§9.5)
        if (
            plan.intent in (QueryIntent.SEMANTIC, QueryIntent.GLOBAL, QueryIntent.UNKNOWN)
            or not plan.relation_types
            or plan.max_hops <= 0
        ):
            candidates: list[EvidenceChunk] = []
            seen_cids: set[str] = set()

            for sc in seed_chunks:
                s_vec = sc.vector_score
                s_sym = 1.0 if sc.entity_id in symbol_entity_ids else 0.0
                score = self.alpha * s_vec + self.beta * s_sym if symbol_entity_ids else s_vec
                candidates.append(
                    EvidenceChunk(
                        chunk=sc.chunk,
                        score=score,
                        vector_score=s_vec,
                        hop_distance=0,
                        source_strategy="P1",
                        reached_via=f"semantic_fallback:{plan.intent.value}",
                    )
                )
                seen_cids.add(sc.chunk_id)

            # Also include chunks for explicitly named symbols if not already in vector top-k
            if symbol_entity_ids:
                sym_chunks = self._store.get_chunks_by_entity_ids(
                    self.repo_name, symbol_entity_ids
                )
                for ch in sym_chunks:
                    if ch.id in seen_cids:
                        continue
                    s_vec = vec_score_by_chunk.get(ch.id, 0.0)
                    score = self.alpha * s_vec + self.beta * 1.0
                    candidates.append(
                        EvidenceChunk(
                            chunk=ch,
                            score=score,
                            vector_score=s_vec,
                            hop_distance=0,
                            source_strategy="P1",
                            reached_via="symbol_seed",
                        )
                    )

            selected, total_tokens = assemble_evidence(
                candidates,
                top_k=top_k,
                context_token_budget=context_token_budget,
            )
            seed_eids = list(
                dict.fromkeys(
                    [*symbol_entity_ids, *(sc.entity_id for sc in seed_chunks if sc.entity_id)]
                )
            )
            return RetrievalResult(
                strategy="P1",
                question=question,
                evidence=selected,
                seed_entities=seed_eids,
                query_plan=plan,
                traversed_nodes=seed_eids,
                traversed_edges=[],
                hop_distances={eid: 0 for eid in seed_eids},
                retrieval_scores={c.chunk_id: c.score for c in selected},
                total_tokens=total_tokens,
                fallback_reason=f"intent_{plan.intent.value.lower()}_no_graph_expansion",
            )

        # Relation-conditioned graph expansion:
        # If explicit symbols in the query matched graph entities, use those as the
        # primary expansion seeds so relation edges start from the queried target;
        # otherwise expand from the vector seed entities.
        if symbol_entity_ids:
            bfs_seeds = [e.id for e in symbol_entities]
        else:
            bfs_seeds = list(
                dict.fromkeys(sc.entity_id for sc in seed_chunks if sc.entity_id)
            )

        step_plan: list[tuple[str, str]] | None = None
        direction = plan.directions[0] if plan.directions else "both"
        if len(plan.relation_types) > 1 and len(plan.relation_types) == len(plan.directions):
            step_plan = list(zip(plan.relation_types, plan.directions))

        hop_distances, traversed_edges = self.graph.bfs_traverse(
            bfs_seeds,
            max_hops=plan.max_hops,
            relation_types=plan.relation_types,
            direction=direction,
            step_plan=step_plan,
            resolved_only=False,
            max_nodes=max_graph_nodes,
        )

        # Entities reached via planned relation edges at hop >= 1
        relation_reached_ids = {eid for eid, h in hop_distances.items() if h >= 1}

        # Collect candidate chunks from BFS-reached entities (seeds + planned relation neighbors).
        # Only fall back to including raw vector seeds if no internal graph entities were reached.
        reached_internal_ids = [
            eid for eid in hop_distances if eid in self.graph.entities
        ]
        graph_chunks = self._store.get_chunks_by_entity_ids(
            self.repo_name, reached_internal_ids
        )

        if graph_chunks:
            all_chunk_map: dict[str, CodeChunk] = {ch.id: ch for ch in graph_chunks}
        else:
            all_chunk_map = {sc.chunk_id: sc.chunk for sc in seed_chunks}

        plan_edge_label = (
            "->".join(f"{r}:{d}" for r, d in step_plan)
            if step_plan
            else f"{plan.relation_types[0]}:{direction}"
        )

        candidates = []
        for cid, ch in all_chunk_map.items():
            eid = ch.entity_id
            s_vec = vec_score_by_chunk.get(cid, vec_score_by_entity.get(eid, 0.0))
            s_sym = 1.0 if eid in symbol_entity_ids else 0.0
            s_rel = 1.0 if eid in relation_reached_ids else 0.0

            if eid in hop_distances:
                hop = hop_distances[eid]
            else:
                hop = 0

            # Scoring formula:
            # S(c, q) = alpha * S_vector + beta * S_symbol + gamma * S_relation - delta * d(c)
            score = (
                self.alpha * s_vec
                + self.beta * s_sym
                + self.gamma * s_rel
                - self.delta * hop
            )

            if hop > 0 and s_rel > 0:
                via = plan_edge_label
            elif s_sym > 0:
                via = "symbol_seed"
            else:
                via = "vector_seed"

            candidates.append(
                EvidenceChunk(
                    chunk=ch,
                    score=score,
                    vector_score=s_vec,
                    hop_distance=hop,
                    source_strategy="P1",
                    reached_via=via,
                )
            )

        selected, total_tokens = assemble_evidence(
            candidates,
            top_k=top_k,
            context_token_budget=context_token_budget,
        )

        logger.debug(
            f"RelationAwareGraphRetriever (P1): intent={plan.intent.value}, "
            f"seeds={len(bfs_seeds)}, visited={len(hop_distances)}, selected={len(selected)}"
        )

        return RetrievalResult(
            strategy="P1",
            question=question,
            evidence=selected,
            seed_entities=bfs_seeds,
            query_plan=plan,
            traversed_nodes=list(hop_distances.keys()),
            traversed_edges=traversed_edges,
            hop_distances=hop_distances,
            retrieval_scores={c.chunk_id: c.score for c in selected},
            total_tokens=total_tokens,
        )
