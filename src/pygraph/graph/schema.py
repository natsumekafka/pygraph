"""Knowledge Graph schema using NetworkX MultiDiGraph."""

from __future__ import annotations

from collections import deque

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

    # ------------------------------------------------------------------
    # Entity management
    # ------------------------------------------------------------------

    def add_entity(self, entity: Entity) -> None:
        """Add or update an entity node."""
        self._entities[entity.id] = entity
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
        """Return entities matching short `name`, `qualified_name`, or `id` suffix."""
        exact = [
            e
            for e in self._entities.values()
            if e.name == name or e.qualified_name == name or e.id == name
        ]
        if exact:
            return exact
        # Check if query uses `ClassName.method` while entity ID uses `ClassName::method`
        norm_colons = name.replace(".", "::")
        return [
            e
            for e in self._entities.values()
            if e.id.endswith(f"::{norm_colons}") or e.qualified_name == name
        ]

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
    # Traversal (True BFS with relation, direction, and distance tracking)
    # ------------------------------------------------------------------

    def bfs_traverse(
        self,
        seed_ids: list[str],
        *,
        max_hops: int = 1,
        relation_types: list[RelationType | str] | None = None,
        direction: str = "both",
        step_plan: list[tuple[RelationType | str, str]] | None = None,
        resolved_only: bool = False,
        max_nodes: int | None = None,
    ) -> tuple[dict[str, int], list[dict]]:
        """
        Perform bounded BFS from *seed_ids*.

        Args:
            seed_ids: Starting entity IDs (assigned hop distance 0).
            max_hops: Maximum BFS depth.
            relation_types: Allowed relation types (None = allow all).
            direction: ``"out"``, ``"in"``, or ``"both"``.
            step_plan: Optional per-hop ``[(relation_type, direction), ...]`` for
                multi-hop queries. When provided, overrides ``relation_types`` and
                ``direction`` at each hop step.
            resolved_only: If True, only traverse edges with ``resolution_status == "resolved"``.
            max_nodes: Optional cap on total visited entity nodes.

        Returns:
            ``(hop_distances, traversed_edges)`` where ``hop_distances`` maps
            ``entity_id -> true_bfs_hop_distance`` and ``traversed_edges`` lists
            edge dicts traversed along shortest discovery paths.
        """
        allowed_global: set[str] | None = None
        if relation_types is not None:
            allowed_global = {
                rt.value if isinstance(rt, RelationType) else str(rt).lower()
                for rt in relation_types
            }

        if step_plan is not None:
            max_hops = len(step_plan)

        distances: dict[str, int] = {}
        traversed_edges: list[dict] = []
        queue: deque[str] = deque()

        for sid in seed_ids:
            if sid in self._graph and sid not in distances:
                distances[sid] = 0
                queue.append(sid)

        while queue:
            curr = queue.popleft()
            curr_hop = distances[curr]
            if curr_hop >= max_hops:
                continue

            allowed_rels: set[str] | None
            if step_plan is not None:
                step_rel, step_dir = step_plan[curr_hop]
                allowed_rels = {
                    step_rel.value if isinstance(step_rel, RelationType) else str(step_rel).lower()
                }
                curr_dir = step_dir.lower()
            else:
                allowed_rels = allowed_global
                curr_dir = direction.lower()

            # Outgoing edges: curr -> nbr
            if curr_dir in ("out", "outgoing", "both"):
                for _, nbr, _key, data in self._graph.out_edges(curr, keys=True, data=True):
                    if not self._edge_allowed(data, allowed_rels, resolved_only):
                        continue
                    traversed_edges.append(
                        {
                            "source_id": curr,
                            "target_id": nbr,
                            "relation_type": data.get("relation_type", ""),
                            "resolution_status": data.get("resolution_status", ""),
                            "direction": "out",
                            "hop": curr_hop + 1,
                        }
                    )
                    if nbr not in distances:
                        if max_nodes is not None and len(distances) >= max_nodes:
                            continue
                        distances[nbr] = curr_hop + 1
                        queue.append(nbr)

            # Incoming edges: pred -> curr
            if curr_dir in ("in", "incoming", "both"):
                for pred, _, _key, data in self._graph.in_edges(curr, keys=True, data=True):
                    if not self._edge_allowed(data, allowed_rels, resolved_only):
                        continue
                    traversed_edges.append(
                        {
                            "source_id": pred,
                            "target_id": curr,
                            "relation_type": data.get("relation_type", ""),
                            "resolution_status": data.get("resolution_status", ""),
                            "direction": "in",
                            "hop": curr_hop + 1,
                        }
                    )
                    if pred not in distances:
                        if max_nodes is not None and len(distances) >= max_nodes:
                            continue
                        distances[pred] = curr_hop + 1
                        queue.append(pred)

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
