"""P1 — Relation-Aware GraphRAG retriever (Intent-Conditioned Typed BFS + Weighted RRF)."""

from __future__ import annotations

import networkx as nx
from loguru import logger

from pygraph.config import get_settings
from pygraph.graph.schema import KnowledgeGraph
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.models import CodeChunk, EntityType, ResolutionStatus
from pygraph.retrieval.b1_vector_rag import VectorRetriever
from pygraph.retrieval.b4_hipporag_ppr import compute_pagerank
from pygraph.retrieval.base import EvidenceChunk, RetrievalResult, assemble_evidence
from pygraph.retrieval.query_intent import (
    QueryIntent,
    QueryIntentClassifier,
    QueryPlan,
    extract_symbol_mentions,
)


def _has_specific_symbol_mention(question: str, plan: QueryPlan) -> bool:
    """Return True if *question* explicitly pinpoints a qualified/file/backticked symbol."""
    if "`" in question:
        return True
    for sym in plan.target_symbols:
        if "." in sym or "/" in sym or "_" in sym:
            return True
    return False


class RelationAwareGraphRetriever:
    """
    P1 — Relation-Aware GraphRAG strategy (Proposed).

    Pipeline:
    1. Classify the question into a structured `QueryPlan` with Graph-Aware Symbol Linking.
    2. Retrieve shared dense vector seeds via `VectorRetriever`.
    3. Route by intent:
       - `GLOBAL`: Run PageRank over RESOLVED graph structure to surface central
         modules/classes fused with vector seeds via Weighted RRF.
       - `SEMANTIC` / `UNKNOWN`: Safe semantic fallback without forcing graph expansion.
       - Relation intents (`CALLS`, `IMPORTS`, `INHERITS`, `CONTAINS`, `MULTI_HOP`):
         Perform Hybrid Seed Fusion + Internal-Entity Typed BFS strictly along
         `(plan.relation_types, plan.directions, plan.max_hops)`.
    4. Rank candidates using **Intent-Aware Weighted Reciprocal Rank Fusion (RRF)**
       (Cormack et al., SIGIR 2009) modulated by **Target-Hop Affinity**:
           phi(c, pi) = plan.confidence * w_res(c) * lambda^|hop(c) - k*|
           S(c, q)    = (K + 1) * [ (1 - w_g(q)) / (K + r_vec(c))
                                  + w_g(q) * phi(c, pi) / (K + r_graph(c)) ]
       where `w_g(q) = max_graph_weight * plan.confidence` and `k* = plan.max_hops`.
    5. Assemble under the exact same deduplication and `context_token_budget` as B1–B4.
    """

    def __init__(
        self,
        repo_name: str,
        graph: KnowledgeGraph,
        store: MetadataStore,
        vector_retriever: VectorRetriever | None = None,
        classifier: QueryIntentClassifier | None = None,
        *,
        rrf_k: int = 60,
        max_graph_weight: float = 0.90,
        hop_decay: float = 0.45,
        use_vector_seed: bool = True,
        use_symbol_seed: bool = True,
        hybrid_seed_vec_threshold: float = 0.45,
        hybrid_seed_vec_top_m: int = 3,
    ) -> None:
        self.repo_name = repo_name
        self.graph = graph
        self._store = store
        self._vector_retriever = vector_retriever
        self._classifier = classifier or QueryIntentClassifier()
        self.rrf_k = rrf_k
        self.max_graph_weight = max_graph_weight
        self.hop_decay = hop_decay
        self.use_vector_seed = use_vector_seed
        self.use_symbol_seed = use_symbol_seed
        self.hybrid_seed_vec_threshold = hybrid_seed_vec_threshold
        self.hybrid_seed_vec_top_m = hybrid_seed_vec_top_m
        self._strategy_name = "P1" if use_vector_seed else "P1_no_vector"

    def _retrieve_global_pagerank(
        self,
        question: str,
        plan: QueryPlan,
        seed_chunks: list[EvidenceChunk],
        *,
        top_k: int,
        max_graph_nodes: int,
        context_token_budget: int,
    ) -> RetrievalResult:
        """Surface architecturally central modules & classes via graph PageRank + RRF."""
        und = nx.Graph()
        for eid in self.graph.entities:
            und.add_node(eid)
        for u, v, data in self.graph.nx_graph.edges(data=True):
            if u != v and u in self.graph.entities and v in self.graph.entities:
                if data.get("resolution_status") == ResolutionStatus.RESOLVED.value:
                    und.add_edge(u, v)

        pr_scores = compute_pagerank(und, alpha=0.85) if und.number_of_edges() > 0 else {}
        structural_types = {EntityType.MODULE, EntityType.CLASS, EntityType.NOTEBOOK}
        central_eids = sorted(
            (eid for eid, ent in self.graph.entities.items() if ent.entity_type in structural_types),
            key=lambda eid: (-pr_scores.get(eid, 0.0), eid),
        )[:max_graph_nodes]

        chunk_map: dict[str, CodeChunk] = {sc.chunk_id: sc.chunk for sc in seed_chunks}
        vec_rank = {sc.chunk_id: r for r, sc in enumerate(seed_chunks, 1)}
        vec_sim = {sc.chunk_id: sc.vector_score for sc in seed_chunks}

        central_chunks = self._store.get_chunks_by_entity_ids(self.repo_name, central_eids)
        for ch in central_chunks:
            chunk_map.setdefault(ch.id, ch)

        central_set = set(central_eids)
        pr_ranked_cids = sorted(
            (cid for cid, ch in chunk_map.items() if ch.entity_id in central_set),
            key=lambda cid: (-pr_scores.get(chunk_map[cid].entity_id, 0.0), cid),
        )
        pr_rank = {cid: r for r, cid in enumerate(pr_ranked_cids, 1)}

        # Standard unweighted RRF (Cormack et al., SIGIR 2009): equal 1:1 fusion
        norm = float(self.rrf_k + 1)

        candidates: list[EvidenceChunk] = []
        for cid, ch in chunk_map.items():
            rrf = 0.0
            if cid in vec_rank:
                rrf += 0.5 / (self.rrf_k + vec_rank[cid])
            if cid in pr_rank:
                rrf += 0.5 / (self.rrf_k + pr_rank[cid])
            candidates.append(
                EvidenceChunk(
                    chunk=ch,
                    score=min(1.0, norm * rrf),
                    vector_score=vec_sim.get(cid, 0.0),
                    hop_distance=0,
                    source_strategy=self._strategy_name,
                    reached_via="global_pagerank" if cid in pr_rank else "vector_seed",
                )
            )

        selected, total_tokens = assemble_evidence(
            candidates,
            top_k=top_k,
            context_token_budget=context_token_budget,
        )
        traversed = list(dict.fromkeys([*central_eids, *(sc.entity_id for sc in seed_chunks if sc.entity_id)]))
        return RetrievalResult(
            strategy=self._strategy_name,
            question=question,
            evidence=selected,
            seed_entities=central_eids[:top_k],
            query_plan=plan,
            traversed_nodes=traversed,
            traversed_edges=[],
            hop_distances={eid: 0 for eid in traversed},
            retrieval_scores={c.chunk_id: c.score for c in selected},
            total_tokens=total_tokens,
            fallback_reason="intent_global_pagerank",
        )

    async def retrieve(
        self,
        question: str,
        seed_chunks: list[EvidenceChunk] | None = None,
        plan: QueryPlan | None = None,
        *,
        top_k: int | None = None,
        max_graph_nodes: int | None = None,
        context_token_budget: int | None = None,
    ) -> RetrievalResult:
        """Run P1 (Relation-Aware GraphRAG) and return a `RetrievalResult` with full trace."""
        ret_cfg = get_settings().retrieval
        eff_top_k = top_k if top_k is not None else ret_cfg.top_k
        eff_max_nodes = (
            max_graph_nodes if max_graph_nodes is not None else ret_cfg.max_graph_nodes
        )
        eff_budget = (
            context_token_budget
            if context_token_budget is not None
            else ret_cfg.context_token_budget
        )

        if plan is None:
            plan = self._classifier.classify(question, graph=self.graph)

        if not self.use_vector_seed:
            seed_chunks = []
        elif seed_chunks is None:
            if self._vector_retriever is None:
                raise ValueError("seed_chunks must be provided when vector_retriever is None")
            seed_chunks = await self._vector_retriever.retrieve_seeds(question, top_k=eff_top_k)

        # Global architectural overview -> PageRank + Vector RRF
        if plan.intent == QueryIntent.GLOBAL:
            return self._retrieve_global_pagerank(
                question,
                plan,
                seed_chunks,
                top_k=eff_top_k,
                max_graph_nodes=eff_max_nodes,
                context_token_budget=eff_budget,
            )

        # Map vector seed scores & ranks
        vec_rank_by_chunk: dict[str, int] = {}
        vec_score_by_chunk: dict[str, float] = {}
        vec_score_by_entity: dict[str, float] = {}
        for rank, sc in enumerate(seed_chunks, 1):
            if sc.chunk_id not in vec_rank_by_chunk:
                vec_rank_by_chunk[sc.chunk_id] = rank
            vec_score_by_chunk[sc.chunk_id] = max(
                vec_score_by_chunk.get(sc.chunk_id, 0.0), sc.vector_score
            )
            if sc.entity_id:
                vec_score_by_entity[sc.entity_id] = max(
                    vec_score_by_entity.get(sc.entity_id, 0.0), sc.vector_score
                )

        # Resolve explicit symbols mentioned in the query (disabled in `P1_no_symbol_seed` ablation)
        symbol_entities = (
            extract_symbol_mentions(
                question,
                self.graph,
                target_symbol=plan.target_symbol,
                target_symbols=plan.target_symbols or None,
            )
            if self.use_symbol_seed
            else []
        )
        symbol_entity_ids = {e.id for e in symbol_entities}

        # Safe fallback for SEMANTIC or UNKNOWN intents (no forced graph expansion)
        if (
            plan.intent in (QueryIntent.SEMANTIC, QueryIntent.UNKNOWN)
            or not plan.relation_types
            or plan.max_hops <= 0
        ):
            if not self.use_vector_seed and not symbol_entity_ids:
                return RetrievalResult(
                    strategy=self._strategy_name,
                    question=question,
                    query_plan=plan,
                    fallback_reason="no_symbol_match",
                )

            chunk_map: dict[str, CodeChunk] = {sc.chunk_id: sc.chunk for sc in seed_chunks}
            if symbol_entity_ids:
                for ch in self._store.get_chunks_by_entity_ids(self.repo_name, symbol_entity_ids):
                    chunk_map.setdefault(ch.id, ch)

            norm = float(self.rrf_k + 1)
            candidates: list[EvidenceChunk] = []
            for cid, ch in chunk_map.items():
                r_v = vec_rank_by_chunk.get(cid)
                is_sym = ch.entity_id in symbol_entity_ids
                if symbol_entity_ids:
                    # Standard unweighted RRF (1:1) between dense rank and exact symbol match
                    rrf = 0.0
                    if r_v is not None:
                        rrf += 0.5 / (self.rrf_k + r_v)
                    if is_sym:
                        rrf += 0.5 / (self.rrf_k + 1)
                    score = min(1.0, norm * rrf)
                else:
                    score = vec_score_by_chunk.get(cid, 0.0)
                candidates.append(
                    EvidenceChunk(
                        chunk=ch,
                        score=score,
                        vector_score=vec_score_by_chunk.get(cid, 0.0),
                        hop_distance=0,
                        source_strategy=self._strategy_name,
                        reached_via=(
                            "symbol_seed"
                            if is_sym and r_v is None
                            else f"semantic_fallback:{plan.intent.value}"
                        ),
                    )
                )

            selected, total_tokens = assemble_evidence(
                candidates,
                top_k=eff_top_k,
                context_token_budget=eff_budget,
            )
            seed_eids = list(
                dict.fromkeys(
                    [*symbol_entity_ids, *(sc.entity_id for sc in seed_chunks if sc.entity_id)]
                )
            )
            return RetrievalResult(
                strategy=self._strategy_name,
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

        # Hybrid Seed Fusion for relation-conditioned traversal:
        # - Specific qualified/file/backticked symbols anchor BFS directly.
        # - Broad single-word symbol matches combine with top high-similarity vector seeds
        #   so implicit-symbol queries (e.g. mentioning a parent class name) never lose recall.
        # - If no symbol matched (or `use_symbol_seed=False`), expand from vector seeds.
        vec_seed_eids = list(dict.fromkeys(sc.entity_id for sc in seed_chunks if sc.entity_id))
        if symbol_entities:
            bfs_seeds = [e.id for e in symbol_entities]
            if not _has_specific_symbol_mention(question, plan):
                extra_vec = [
                    sc.entity_id
                    for sc in seed_chunks
                    if sc.entity_id
                    and sc.entity_id not in symbol_entity_ids
                    and sc.vector_score >= self.hybrid_seed_vec_threshold
                ][: self.hybrid_seed_vec_top_m]
                bfs_seeds = list(dict.fromkeys([*bfs_seeds, *extra_vec]))
        else:
            bfs_seeds = vec_seed_eids

        if not bfs_seeds:
            return RetrievalResult(
                strategy=self._strategy_name,
                question=question,
                query_plan=plan,
                fallback_reason="no_symbol_match" if not self.use_vector_seed else "no_seeds",
            )

        step_plan: list[tuple[str | list[str], str]] | None = None
        direction = plan.directions[0] if plan.directions else "both"
        if plan.max_hops > 1 and len(plan.directions) == plan.max_hops:
            if len(plan.relation_types) == plan.max_hops:
                step_plan = list(zip(plan.relation_types, plan.directions))
            else:
                # Supports `P1_no_relation` ablation on multi-hop plans (all relations per step)
                step_plan = [(list(plan.relation_types), d) for d in plan.directions]

        hop_distances, traversed_edges = self.graph.bfs_traverse(
            bfs_seeds,
            max_hops=plan.max_hops,
            relation_types=plan.relation_types,
            direction=direction,
            step_plan=step_plan,
            resolved_only=False,
            max_nodes=eff_max_nodes,
        )

        # Entities reached via planned relation edges at hop >= 1
        relation_reached_ids = {eid for eid, h in hop_distances.items() if h >= 1}

        # Resolution confidence weight per reached entity (RESOLVED=1.0, AMBIGUOUS=0.5)
        entity_res_weight: dict[str, float] = {eid: 1.0 for eid in bfs_seeds}
        for edge in traversed_edges:
            status = str(edge.get("resolution_status", "")).lower()
            w_edge = 1.0 if status == ResolutionStatus.RESOLVED.value else 0.5
            for endpoint in (edge.get("source_id"), edge.get("target_id")):
                if isinstance(endpoint, str) and endpoint in relation_reached_ids:
                    entity_res_weight[endpoint] = max(
                        entity_res_weight.get(endpoint, 0.0), w_edge
                    )

        reached_internal_ids = [eid for eid in hop_distances if eid in self.graph.entities]
        graph_chunks = self._store.get_chunks_by_entity_ids(self.repo_name, reached_internal_ids)

        # Candidate assembly: always include graph chunks; merge vector seeds whenever
        # no relation neighbors were reached (safe fallback) or when room remains.
        all_chunk_map: dict[str, CodeChunk] = {ch.id: ch for ch in graph_chunks}
        fallback_reason = ""
        if not relation_reached_ids:
            fallback_reason = "no_relation_neighbors_vector_fallback"
            for sc in seed_chunks:
                all_chunk_map.setdefault(sc.chunk_id, sc.chunk)
        else:
            for sc in seed_chunks:
                all_chunk_map.setdefault(sc.chunk_id, sc.chunk)

        if step_plan:
            plan_edge_label = "->".join(
                f"{r if isinstance(r, str) else '*'}:{d}" for r, d in step_plan
            )
        else:
            rel_lbl = plan.relation_types[0] if len(plan.relation_types) == 1 else "*"
            plan_edge_label = f"{rel_lbl}:{direction}"

        # Target-Hop Affinity + Intent-Confidence-Modulated RRF
        # (falls back to unweighted 0.5/0.5 RRF when no relation neighbors were reached)
        # For outgoing IMPORTS_OUT ("What does module M import?"), the literal import
        # statements reside in M's module header (hop = 0), with imported targets at hop = 1.
        k_star = 0 if plan.intent == QueryIntent.IMPORTS_OUT else plan.max_hops
        conf = max(0.1, min(1.0, plan.confidence))
        w_g = (self.max_graph_weight * conf) if relation_reached_ids else 0.5
        w_v = 1.0 - w_g
        norm = float(self.rrf_k + 1)

        # Compute target-hop affinity and rank graph-reached chunks cleanly
        graph_affinity: dict[str, float] = {}
        for cid, ch in all_chunk_map.items():
            eid = ch.entity_id
            if eid in hop_distances:
                hop = hop_distances[eid]
                w_res = entity_res_weight.get(eid, 1.0)
                hop_aff = self.hop_decay ** abs(hop - k_star)
                graph_affinity[cid] = conf * w_res * hop_aff

        graph_ranked_cids = sorted(
            graph_affinity.keys(),
            key=lambda cid: (
                -round(graph_affinity[cid], 8),
                abs(hop_distances[all_chunk_map[cid].entity_id] - k_star),
                -vec_score_by_chunk.get(cid, 0.0),
                cid,
            ),
        )
        graph_rank_by_chunk = {cid: r for r, cid in enumerate(graph_ranked_cids, 1)}

        candidates = []
        for cid, ch in all_chunk_map.items():
            eid = ch.entity_id
            s_vec = vec_score_by_chunk.get(cid, vec_score_by_entity.get(eid, 0.0))
            r_v = vec_rank_by_chunk.get(cid)
            r_g = graph_rank_by_chunk.get(cid)
            hop = hop_distances.get(eid, 0)

            rrf = 0.0
            if r_v is not None:
                rrf += w_v / (self.rrf_k + r_v)
            if r_g is not None:
                phi = graph_affinity[cid]
                rrf += (w_g * phi) / (self.rrf_k + r_g)
            score = min(1.0, norm * rrf)

            if hop > 0 and eid in relation_reached_ids:
                via = plan_edge_label
            elif eid in symbol_entity_ids:
                via = "symbol_seed"
            else:
                via = "vector_seed"

            candidates.append(
                EvidenceChunk(
                    chunk=ch,
                    score=score,
                    vector_score=s_vec,
                    hop_distance=hop,
                    source_strategy=self._strategy_name,
                    reached_via=via,
                )
            )

        selected, total_tokens = assemble_evidence(
            candidates,
            top_k=eff_top_k,
            context_token_budget=eff_budget,
        )

        logger.debug(
            f"RelationAwareGraphRetriever ({self._strategy_name}): intent={plan.intent.value}, "
            f"seeds={len(bfs_seeds)}, visited={len(hop_distances)}, selected={len(selected)}"
        )

        return RetrievalResult(
            strategy=self._strategy_name,
            question=question,
            evidence=selected,
            seed_entities=bfs_seeds,
            query_plan=plan,
            traversed_nodes=list(hop_distances.keys()),
            traversed_edges=traversed_edges,
            hop_distances=hop_distances,
            retrieval_scores={c.chunk_id: c.score for c in selected},
            total_tokens=total_tokens,
            fallback_reason=fallback_reason,
        )
