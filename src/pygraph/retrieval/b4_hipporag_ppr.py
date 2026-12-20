"""B4 — PPR-GraphRAG baseline (HippoRAG-adapted Personalized PageRank, Gutiérrez et al., NeurIPS 2024)."""

from __future__ import annotations

from collections import Counter, deque

import networkx as nx
from loguru import logger

from pygraph.config import get_settings
from pygraph.graph.schema import KnowledgeGraph
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.models import CodeChunk, RelationType, ResolutionStatus
from pygraph.retrieval.b1_vector_rag import VectorRetriever
from pygraph.retrieval.base import EvidenceChunk, RetrievalResult, assemble_evidence

_REFERENCE_RELATIONS = frozenset(
    {
        RelationType.CALLS.value,
        RelationType.IMPORTS.value,
        RelationType.INHERITS.value,
    }
)


def compute_pagerank(
    und: nx.Graph,
    *,
    alpha: float = 0.85,
    personalization: dict[str, float] | None = None,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Deterministic pure-Python power-iteration Personalized PageRank (zero scipy dependency)."""
    nodes = list(und.nodes())
    n = len(nodes)
    if n == 0:
        return {}

    if personalization:
        total_p = sum(max(0.0, v) for v in personalization.values())
        if total_p > 0.0:
            p = {node: max(0.0, personalization.get(node, 0.0)) / total_p for node in nodes}
        else:
            p = {node: 1.0 / n for node in nodes}
    else:
        p = {node: 1.0 / n for node in nodes}

    # Precompute weighted adjacency and out-strength per node
    adj: dict[str, list[tuple[str, float]]] = {}
    out_strength: dict[str, float] = {}
    dangling: list[str] = []
    for node in nodes:
        nbrs = [(nbr, float(data.get("weight", 1.0))) for nbr, data in und[node].items()]
        s = sum(w for _, w in nbrs)
        adj[node] = nbrs
        out_strength[node] = s
        if s <= 0.0:
            dangling.append(node)

    ranks = dict(p)
    for _ in range(max_iter):
        next_ranks = {node: (1.0 - alpha) * p[node] for node in nodes}
        dangling_sum = alpha * sum(ranks[d] for d in dangling)
        if dangling_sum > 0.0:
            for node in nodes:
                next_ranks[node] += dangling_sum * p[node]

        for u in nodes:
            strength = out_strength[u]
            if strength <= 0.0:
                continue
            share = alpha * ranks[u] / strength
            for v, w in adj[u]:
                next_ranks[v] += share * w

        err = sum(abs(next_ranks[node] - ranks[node]) for node in nodes)
        ranks = next_ranks
        if err < n * tol:
            break

    return ranks


def _build_internal_undirected_graph(graph: KnowledgeGraph) -> nx.Graph:
    """Build an undirected graph over internal entities connected by RESOLVED edges.

    Restricting to internal RESOLVED edges prevents PageRank probability mass from
    leaking into external unresolved stubs or getting trapped in directed sinks.
    """
    und = nx.Graph()
    for eid in graph.entities:
        und.add_node(eid)
    for u, v, data in graph.nx_graph.edges(data=True):
        if u == v or u not in graph.entities or v not in graph.entities:
            continue
        if data.get("resolution_status") != ResolutionStatus.RESOLVED.value:
            continue
        if und.has_edge(u, v):
            und[u][v]["weight"] += 1.0
        else:
            und.add_edge(u, v, weight=1.0)
    return und


def _compute_node_specificity(
    graph: KnowledgeGraph,
    chunks: list[CodeChunk],
) -> dict[str, float]:
    """Compute HippoRAG Node Specificity `s_i = 1 / |P_i|` over the Code Knowledge Graph.

    In HippoRAG (Gutiérrez et al., NeurIPS 2024), `|P_i|` is the number of corpus
    passages in which node `i` occurs. For a Code Knowledge Graph, an entity `i`
    occurs in its own defining chunk(s) plus every distinct internal code unit `u`
    that explicitly references `i` via a RESOLVED `CALLS`, `IMPORTS`, or `INHERITS`
    edge. Rare entities get `s_i -> 1.0`; ubiquitous hubs get down-weighted.
    """
    def_chunks: Counter[str] = Counter()
    for ch in chunks:
        if ch.entity_id:
            def_chunks[ch.entity_id] += 1

    referrers: dict[str, set[str]] = {eid: set() for eid in graph.entities}
    for u, v, data in graph.nx_graph.edges(data=True):
        if u == v or u not in graph.entities or v not in graph.entities:
            continue
        if data.get("resolution_status") != ResolutionStatus.RESOLVED.value:
            continue
        if data.get("relation_type") in _REFERENCE_RELATIONS:
            referrers[v].add(u)

    specificity: dict[str, float] = {}
    for eid in graph.entities:
        occ = max(1, def_chunks.get(eid, 0) + len(referrers[eid]))
        specificity[eid] = 1.0 / float(occ)
    return specificity


def _shortest_hops_from_seeds(
    und: nx.Graph, seeds: list[str], targets: set[str], max_depth: int = 3
) -> dict[str, int]:
    """Compute shortest undirected hop distances from *seeds* up to *max_depth*."""
    dists: dict[str, int] = {}
    q: deque[str] = deque()
    for s in seeds:
        if s in und and s not in dists:
            dists[s] = 0
            q.append(s)
    while q:
        curr = q.popleft()
        d = dists[curr]
        if d >= max_depth:
            continue
        for nbr in und.neighbors(curr):
            if nbr not in dists:
                dists[nbr] = d + 1
                q.append(nbr)
    return {nid: dists.get(nid, max_depth) for nid in targets}


class PPRGraphRetriever:
    """
    B4 — HippoRAG-adapted Personalized PageRank GraphRAG baseline
    (Gutiérrez et al., NeurIPS 2024).

    Faithfully implements HippoRAG's core associative retrieval mechanism over the
    shared AST Code Knowledge Graph and shared dense seed retriever (controlled
    comparison without extra LLM OpenIE extraction):
    1. **Node Specificity** (`s_i = 1 / |P_i|`): modulates seed reset weights to
       suppress ubiquitous high-reference hub entities.
    2. **Localized PPR (`damping = 0.5`)**: runs Personalized PageRank over the
       undirected RESOLVED entity graph with reset vector `v_i ∝ w_i * s_i`.
    3. **Direct Passage Scoring (`p = P^T n'`)**: ranks code chunks directly by
       their stationary PPR probability mass (no post-hoc RRF with vector rank),
       under the exact same `max_graph_nodes` and `context_token_budget` as B1–B3, P1.
    """

    def __init__(
        self,
        repo_name: str,
        graph: KnowledgeGraph,
        store: MetadataStore,
        vector_retriever: VectorRetriever | None = None,
        *,
        damping: float = 0.5,
    ) -> None:
        self.repo_name = repo_name
        self.graph = graph
        self._store = store
        self._vector_retriever = vector_retriever
        self.damping = damping
        self._undirected: nx.Graph | None = None
        self._node_specificity: dict[str, float] | None = None

    def _get_undirected_graph(self) -> nx.Graph:
        if self._undirected is None:
            self._undirected = _build_internal_undirected_graph(self.graph)
        return self._undirected

    def _get_node_specificity(self) -> dict[str, float]:
        if self._node_specificity is None:
            repo_chunks = self._store.get_chunks_by_repo(self.repo_name)
            self._node_specificity = _compute_node_specificity(self.graph, repo_chunks)
        return self._node_specificity

    async def retrieve(
        self,
        question: str,
        seed_chunks: list[EvidenceChunk] | None = None,
        *,
        top_k: int | None = None,
        max_graph_nodes: int | None = None,
        context_token_budget: int | None = None,
    ) -> RetrievalResult:
        """Run B4 (HippoRAG-adapted PPR GraphRAG) and return a `RetrievalResult`."""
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

        if seed_chunks is None:
            if self._vector_retriever is None:
                raise ValueError("seed_chunks must be provided when vector_retriever is None")
            seed_chunks = await self._vector_retriever.retrieve_seeds(question, top_k=eff_top_k)

        if not seed_chunks:
            return RetrievalResult(
                strategy="B4",
                question=question,
                fallback_reason="no_vector_seeds",
            )

        und = self._get_undirected_graph()
        specificity = self._get_node_specificity()
        seed_weights: dict[str, float] = {}
        seed_entities: list[str] = []
        vec_sim_by_chunk: dict[str, float] = {}
        chunk_map: dict[str, CodeChunk] = {}

        for sc in seed_chunks:
            if sc.chunk_id not in vec_sim_by_chunk:
                vec_sim_by_chunk[sc.chunk_id] = sc.vector_score
                chunk_map[sc.chunk_id] = sc.chunk
            eid = sc.entity_id
            if eid and eid in und:
                sim = max(sc.vector_score, 1e-4)
                if eid not in seed_weights:
                    seed_entities.append(eid)
                    seed_weights[eid] = sim
                else:
                    seed_weights[eid] = max(seed_weights[eid], sim)

        if not seed_weights or und.number_of_edges() == 0:
            # Degenerate graph fallback: return vector seeds directly
            selected, total_tokens = assemble_evidence(
                [
                    EvidenceChunk(
                        chunk=sc.chunk,
                        score=sc.vector_score,
                        vector_score=sc.vector_score,
                        hop_distance=0,
                        source_strategy="B4",
                        reached_via="ppr_vector_fallback",
                    )
                    for sc in seed_chunks
                ],
                top_k=eff_top_k,
                context_token_budget=eff_budget,
            )
            return RetrievalResult(
                strategy="B4",
                question=question,
                evidence=selected,
                seed_entities=seed_entities,
                traversed_nodes=seed_entities,
                traversed_edges=[],
                hop_distances={eid: 0 for eid in seed_entities},
                retrieval_scores={c.chunk_id: c.score for c in selected},
                total_tokens=total_tokens,
                fallback_reason="empty_graph_for_ppr",
            )

        # HippoRAG personalization: modulate query-seed weights by Node Specificity s_i = 1 / |P_i|
        modulated = {eid: w * specificity.get(eid, 1.0) for eid, w in seed_weights.items()}
        total_w = sum(modulated.values())
        personalization = {eid: w / total_w for eid, w in modulated.items()}

        ppr_scores = compute_pagerank(
            und,
            alpha=self.damping,
            personalization=personalization,
            max_iter=100,
            tol=1e-6,
        )

        # Keep top `eff_max_nodes` entities with non-trivial PPR mass
        ranked_eids = sorted(
            (eid for eid, sc in ppr_scores.items() if sc > 0.0),
            key=lambda eid: (-ppr_scores[eid], eid),
        )[:eff_max_nodes]
        ranked_eid_set = set(ranked_eids)

        hop_distances = _shortest_hops_from_seeds(und, seed_entities, ranked_eid_set)
        ppr_chunks = self._store.get_chunks_by_entity_ids(self.repo_name, ranked_eids)
        for ch in ppr_chunks:
            chunk_map.setdefault(ch.id, ch)

        # Collect resolved edges induced by top PPR subgraph for trace/prompt notes
        traversed_edges: list[dict] = []
        for u, v, data in self.graph.nx_graph.edges(data=True):
            if u in ranked_eid_set and v in ranked_eid_set:
                if data.get("resolution_status") == ResolutionStatus.RESOLVED.value:
                    traversed_edges.append(
                        {
                            "source_id": u,
                            "target_id": v,
                            "relation_type": data.get("relation_type", ""),
                            "resolution_status": data.get("resolution_status", ""),
                            "direction": "both",
                            "hop": max(hop_distances.get(u, 1), hop_distances.get(v, 1)),
                        }
                    )

        # Direct HippoRAG passage scoring: p_c = (P^T n')_c = n'[entity(c)]
        candidates: list[EvidenceChunk] = []
        for cid, ch in chunk_map.items():
            if ch.entity_id not in ranked_eid_set:
                continue
            ppr_mass = ppr_scores.get(ch.entity_id, 0.0)
            hop = hop_distances.get(ch.entity_id, 1)
            candidates.append(
                EvidenceChunk(
                    chunk=ch,
                    score=ppr_mass,
                    vector_score=vec_sim_by_chunk.get(cid, 0.0),
                    hop_distance=hop,
                    source_strategy="B4",
                    reached_via="ppr_seed" if hop == 0 else "ppr_diffusion",
                )
            )

        selected, total_tokens = assemble_evidence(
            candidates,
            top_k=eff_top_k,
            context_token_budget=eff_budget,
        )

        logger.debug(
            f"PPRGraphRetriever (B4, HippoRAG-adapted d={self.damping}): "
            f"seeds={len(seed_entities)}, ppr_nodes={len(ranked_eids)}, selected={len(selected)}"
        )

        return RetrievalResult(
            strategy="B4",
            question=question,
            evidence=selected,
            seed_entities=seed_entities,
            traversed_nodes=ranked_eids,
            traversed_edges=traversed_edges,
            hop_distances=hop_distances,
            retrieval_scores={c.chunk_id: c.score for c in selected},
            total_tokens=total_tokens,
        )
