"""Knowledge Graph schema using NetworkX MultiDiGraph."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Sequence

import networkx as nx

from pygraph.models import Entity, Relation, RelationType, ResolutionStatus


class KnowledgeGraph:
    """
    In-memory Knowledge Graph backed by NetworkX MultiDiGraph.

    Nodes represent entities; directed multi-edges represent typed relations so
    multiple relation types between the same ordered pair of nodes never overwrite
    each other.
    """

    def __init__(self) -> None:
        self._graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._entities: dict[str, Entity] = {}
        # O(1) reverse lookup indices (maintained by add_entity)
        self._by_name: dict[str, list[str]] = defaultdict(list)
        self._by_qname: dict[str, list[str]] = defaultdict(list)

    # ------------------------------------------------------------------
    # Entity management
    # ------------------------------------------------------------------

    def add_entity(self, entity: Entity) -> None:
        """Add or update an entity node and maintain reverse lookup indices."""
        prev = self._entities.get(entity.id)
        if prev is not None:
            if prev.name != entity.name and entity.id in self._by_name.get(prev.name, []):
                self._by_name[prev.name].remove(entity.id)
            if prev.qualified_name != entity.qualified_name and entity.id in self._by_qname.get(
                prev.qualified_name, []
            ):
                self._by_qname[prev.qualified_name].remove(entity.id)

        self._entities[entity.id] = entity
        if entity.id not in self._by_name[entity.name]:
            self._by_name[entity.name].append(entity.id)
        if entity.qualified_name and entity.id not in self._by_qname[entity.qualified_name]:
            self._by_qname[entity.qualified_name].append(entity.id)

        self._graph.add_node(
            entity.id,
            name=entity.name,
            entity_type=entity.entity_type.value,
            file_path=entity.file_path,
            qualified_name=entity.qualified_name,
            cell_index=entity.cell_index,
            docstring=entity.docstring[:200],
        )

    def add_entities(self, entities: list[Entity]) -> None:
        for e in entities:
            self.add_entity(e)

    def get_entity(self, entity_id: str) -> Entity | None:
        return self._entities.get(entity_id)

    def get_entity_by_name(self, name: str) -> list[Entity]:
        """Return entities matching short `name`, `qualified_name`, or `id` suffix in O(1)."""
        if not name:
            return []

        hit_ids: list[str] = []
        seen: set[str] = set()

        def _collect(eids: Iterable[str]) -> None:
            for eid in eids:
                if eid not in seen and eid in self._entities:
                    seen.add(eid)
                    hit_ids.append(eid)

        if name in self._entities:
            _collect([name])
        _collect(self._by_qname.get(name, ()))
        _collect(self._by_name.get(name, ()))

        if hit_ids:
            return [self._entities[eid] for eid in hit_ids]

        # Fallback: query uses `ClassName.method` while entity ID uses `ClassName::method`
        norm_colons = name.replace(".", "::")
        suffix = f"::{norm_colons}"
        return [e for e in self._entities.values() if e.id.endswith(suffix)]

    # ------------------------------------------------------------------
    # Relation management
    # ------------------------------------------------------------------

    def add_relation(self, relation: Relation) -> None:
        """Add a directed typed edge between entities."""
        if relation.source_id not in self._graph:
            self._graph.add_node(relation.source_id)
        if relation.target_id not in self._graph:
            self._graph.add_node(relation.target_id)

        raw_target = str(relation.metadata.get("raw_target", relation.target_id))
        edge_key = f"{relation.relation_type.value}::{raw_target}"

        self._graph.add_edge(
            relation.source_id,
            relation.target_id,
            key=edge_key,
            relation_type=relation.relation_type.value,
            resolution_status=relation.resolution_status.value,
            **relation.metadata,
        )

    def add_relations(self, relations: list[Relation]) -> None:
        for r in relations:
            self.add_relation(r)

    # ------------------------------------------------------------------
    # Traversal (Internal-Entity Bounded BFS with relation, direction & step_plan)
    # ------------------------------------------------------------------

    def bfs_traverse(
        self,
        seed_ids: list[str],
        *,
        max_hops: int = 1,
        relation_types: list[RelationType | str] | None = None,
        direction: str = "both",
        step_plan: Sequence[tuple[RelationType | str | Iterable[RelationType | str] | None, str]]
        | None = None,
        resolved_only: bool = False,
        max_nodes: int | None = None,
    ) -> tuple[dict[str, int], list[dict]]:
        """
        Perform bounded BFS from *seed_ids*.

        Guarantees:
        - Only **internal repository entities** (`nid in self._entities`) are added to
          `distances`, counted toward `max_nodes`, and enqueued for further hops.
          External/unresolved stub nodes (`"len"`, `"print"`, `"forward"`) never
          consume `max_nodes` slots or act as multi-hop bridges.
        - When `resolved_only=False`, 1-hop `UNRESOLVED`/`AMBIGUOUS` edges touching
          an expanded internal node are still logged in `traversed_edges` as metadata
          for static-analysis caveats.

        Args:
            seed_ids: Starting entity IDs (assigned hop distance 0).
            max_hops: Maximum BFS depth.
            relation_types: Allowed relation types (None = allow all).
            direction: ``"out"``, ``"in"``, or ``"both"``.
            step_plan: Optional per-hop ``[(relation_spec, direction), ...]`` for
                multi-hop queries. When provided, overrides ``relation_types`` and
                ``direction`` at each hop step and expands frontier level-by-level.
            resolved_only: If True, only traverse edges with ``resolution_status == "resolved"``.
            max_nodes: Optional cap on total visited internal entity nodes.

        Returns:
            ``(hop_distances, traversed_edges)`` where ``hop_distances`` maps
            ``internal_entity_id -> true_bfs_hop_distance`` and ``traversed_edges``
            lists traversed edge dicts.
        """
        allowed_global = _normalize_rel_spec(relation_types)

        if step_plan is not None:
            return self._bfs_step_plan(
                seed_ids,
                step_plan=step_plan,
                resolved_only=resolved_only,
                max_nodes=max_nodes,
            )

        distances: dict[str, int] = {}
        traversed_edges: list[dict] = []
        queue: deque[str] = deque()

        for sid in seed_ids:
            if sid in self._entities and sid in self._graph and sid not in distances:
                distances[sid] = 0
                queue.append(sid)

        curr_dir = direction.lower()
        while queue:
            curr = queue.popleft()
            curr_hop = distances[curr]
            if curr_hop >= max_hops:
                continue

            # Outgoing edges: curr -> nbr
            if curr_dir in ("out", "outgoing", "both"):
                for _, nbr, _key, data in self._graph.out_edges(curr, keys=True, data=True):
                    if not self._edge_allowed(data, allowed_global, resolved_only):
                        continue
                    traversed_edges.append(
                        _make_edge_record(curr, nbr, data, "out", curr_hop + 1)
                    )
                    if nbr not in self._entities:
                        # Do not enqueue or spend max_nodes budget on external/unresolved stubs
                        continue
                    if nbr not in distances:
                        if max_nodes is not None and len(distances) >= max_nodes:
                            continue
                        distances[nbr] = curr_hop + 1
                        queue.append(nbr)

            # Incoming edges: pred -> curr
            if curr_dir in ("in", "incoming", "both"):
                for pred, _, _key, data in self._graph.in_edges(curr, keys=True, data=True):
                    if not self._edge_allowed(data, allowed_global, resolved_only):
                        continue
                    traversed_edges.append(
                        _make_edge_record(pred, curr, data, "in", curr_hop + 1)
                    )
                    if pred not in self._entities:
                        continue
                    if pred not in distances:
                        if max_nodes is not None and len(distances) >= max_nodes:
                            continue
                        distances[pred] = curr_hop + 1
                        queue.append(pred)

        return distances, traversed_edges

    def _bfs_step_plan(
        self,
        seed_ids: list[str],
        *,
        step_plan: Sequence[tuple[RelationType | str | Iterable[RelationType | str] | None, str]],
        resolved_only: bool,
        max_nodes: int | None,
    ) -> tuple[dict[str, int], list[dict]]:
        """Level-by-level typed BFS for multi-hop `step_plan` queries."""
        distances: dict[str, int] = {}
        traversed_edges: list[dict] = []
        frontier: list[str] = []

        for sid in seed_ids:
            if sid in self._entities and sid in self._graph and sid not in distances:
                distances[sid] = 0
                frontier.append(sid)

        for step_idx, (step_rel, step_dir) in enumerate(step_plan):
            if not frontier:
                break
            next_hop = step_idx + 1
            allowed_rels = _normalize_rel_spec(step_rel)
            curr_dir = step_dir.lower()
            next_frontier: list[str] = []
            seen_in_step: set[str] = set()

            for curr in frontier:
                if curr_dir in ("out", "outgoing", "both"):
                    for _, nbr, _key, data in self._graph.out_edges(curr, keys=True, data=True):
                        if not self._edge_allowed(data, allowed_rels, resolved_only):
                            continue
                        traversed_edges.append(
                            _make_edge_record(curr, nbr, data, "out", next_hop)
                        )
                        if nbr not in self._entities:
                            continue
                        if nbr not in distances:
                            if max_nodes is not None and len(distances) >= max_nodes:
                                continue
                            distances[nbr] = next_hop
                        if nbr not in seen_in_step:
                            seen_in_step.add(nbr)
                            next_frontier.append(nbr)

                if curr_dir in ("in", "incoming", "both"):
                    for pred, _, _key, data in self._graph.in_edges(curr, keys=True, data=True):
                        if not self._edge_allowed(data, allowed_rels, resolved_only):
                            continue
                        traversed_edges.append(
                            _make_edge_record(pred, curr, data, "in", next_hop)
                        )
                        if pred not in self._entities:
                            continue
                        if pred not in distances:
                            if max_nodes is not None and len(distances) >= max_nodes:
                                continue
                            distances[pred] = next_hop
                        if pred not in seen_in_step:
                            seen_in_step.add(pred)
                            next_frontier.append(pred)

            frontier = next_frontier

        return distances, traversed_edges

    @staticmethod
    def _edge_allowed(
        data: dict,
        allowed_rels: set[str] | None,
        resolved_only: bool,
    ) -> bool:
        if allowed_rels is not None:
            if data.get("relation_type") not in allowed_rels:
                return False
        if resolved_only:
            if data.get("resolution_status") != ResolutionStatus.RESOLVED.value:
                return False
        return True

    def neighbors(
        self,
        entity_id: str,
        depth: int = 1,
        *,
        relation_types: list[RelationType | str] | None = None,
        direction: str = "both",
        resolved_only: bool = False,
    ) -> list[Entity]:
        """Return all entities reachable from *entity_id* within *depth* hops ordered by BFS distance."""
        if entity_id not in self._graph:
            return []
        distances, _ = self.bfs_traverse(
            [entity_id],
            max_hops=depth,
            relation_types=relation_types,
            direction=direction,
            resolved_only=resolved_only,
        )
        reached = [
            (nid, hop)
            for nid, hop in distances.items()
            if nid != entity_id and nid in self._entities
        ]
        reached.sort(key=lambda item: (item[1], item[0]))
        return [self._entities[nid] for nid, _ in reached]

    def subgraph(self, entity_ids: list[str]) -> KnowledgeGraph:
        """Return a new KnowledgeGraph containing only the given entity IDs."""
        id_set = set(entity_ids)
        sub = KnowledgeGraph()
        for eid in entity_ids:
            if eid in self._entities:
                sub.add_entity(self._entities[eid])
        for u, v, key, data in self._graph.edges(keys=True, data=True):
            if u in id_set and v in id_set:
                sub._graph.add_edge(u, v, key=key, **data)
        return sub

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def nx_graph(self) -> nx.MultiDiGraph:
        return self._graph

    @property
    def entities(self) -> dict[str, Entity]:
        return self._entities

    def __len__(self) -> int:
        return len(self._entities)

    def __repr__(self) -> str:
        return (
            f"KnowledgeGraph(entities={len(self._entities)}, "
            f"edges={self._graph.number_of_edges()})"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize_rel_spec(
    rel_spec: RelationType | str | Iterable[RelationType | str] | None,
) -> set[str] | None:
    """Normalize a single relation type or iterable of relation types into lowercase strings."""
    if rel_spec is None:
        return None
    if isinstance(rel_spec, RelationType):
        return {rel_spec.value}
    if isinstance(rel_spec, str):
        return {rel_spec.lower()}
    out = {
        rt.value if isinstance(rt, RelationType) else str(rt).lower()
        for rt in rel_spec
    }
    return out or None


def _make_edge_record(
    source_id: str,
    target_id: str,
    data: dict,
    direction: str,
    hop: int,
) -> dict:
    """Construct a standardized edge trace dictionary."""
    rec = {
        "source_id": source_id,
        "target_id": target_id,
        "relation_type": data.get("relation_type", ""),
        "resolution_status": data.get("resolution_status", ""),
        "direction": direction,
        "hop": hop,
    }
    if "raw_target" in data:
        rec["raw_target"] = data["raw_target"]
    return rec
