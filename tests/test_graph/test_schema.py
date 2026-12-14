"""Tests for KnowledgeGraph schema (MultiDiGraph, multi-edges, and directional/typed BFS)."""

import pytest

from pygraph.graph.schema import KnowledgeGraph
from pygraph.models import Entity, EntityType, Relation, RelationType, ResolutionStatus


@pytest.fixture
def graph() -> KnowledgeGraph:
    return KnowledgeGraph()


@pytest.fixture
def sample_entities() -> list[Entity]:
    return [
        Entity(id="mod::A", name="A", entity_type=EntityType.MODULE, file_path="a.py"),
        Entity(id="mod::B", name="B", entity_type=EntityType.CLASS, file_path="a.py"),
        Entity(id="mod::C", name="C", entity_type=EntityType.FUNCTION, file_path="a.py"),
        Entity(id="mod::D", name="D", entity_type=EntityType.FUNCTION, file_path="a.py"),
    ]


def test_add_entity(graph, sample_entities):
    graph.add_entities(sample_entities)
    assert len(graph) == 4


def test_get_entity(graph, sample_entities):
    graph.add_entities(sample_entities)
    e = graph.get_entity("mod::A")
    assert e is not None
    assert e.name == "A"


def test_get_entity_by_name(graph, sample_entities):
    graph.add_entities(sample_entities)
    results = graph.get_entity_by_name("B")
    assert len(results) == 1


def test_add_relation_and_multidigraph_coexistence(graph, sample_entities):
    """Multiple relation types between the same ordered pair of nodes must coexist."""
    graph.add_entities(sample_entities)
    r_contains = Relation(
        source_id="mod::A",
        target_id="mod::C",
        relation_type=RelationType.CONTAINS,
        resolution_status=ResolutionStatus.RESOLVED,
    )
    r_calls = Relation(
        source_id="mod::A",
        target_id="mod::C",
        relation_type=RelationType.CALLS,
        resolution_status=ResolutionStatus.RESOLVED,
        metadata={"raw_target": "C"},
    )
    graph.add_relations([r_contains, r_calls])

    edge_data = graph.nx_graph.get_edge_data("mod::A", "mod::C")
    assert edge_data is not None
    rel_types = {d["relation_type"] for d in edge_data.values()}
    assert rel_types == {RelationType.CONTAINS.value, RelationType.CALLS.value}


def test_bfs_traverse_direction_relation_and_true_hop_distance(graph, sample_entities):
    graph.add_entities(sample_entities)
    # A --CONTAINS--> B --CALLS--> C --CALLS--> D
    graph.add_relation(
        Relation("mod::A", "mod::B", RelationType.CONTAINS, ResolutionStatus.RESOLVED)
    )
    graph.add_relation(
        Relation("mod::B", "mod::C", RelationType.CALLS, ResolutionStatus.RESOLVED)
    )
    graph.add_relation(
        Relation("mod::C", "mod::D", RelationType.CALLS, ResolutionStatus.RESOLVED)
    )

    # 1. Outgoing CALLS from B (2 hops) -> reaches C at hop 1, D at hop 2, does NOT reach A
    distances, _ = graph.bfs_traverse(
        ["mod::B"],
        max_hops=2,
        relation_types=[RelationType.CALLS],
        direction="out",
        resolved_only=True,
    )
    assert distances == {"mod::B": 0, "mod::C": 1, "mod::D": 2}

    # 2. Incoming CALLS to C (1 hop) -> reaches B at hop 1, does NOT reach D
    in_distances, _ = graph.bfs_traverse(
        ["mod::C"],
        max_hops=1,
        relation_types=[RelationType.CALLS],
        direction="in",
        resolved_only=True,
    )
    assert in_distances == {"mod::C": 0, "mod::B": 1}


def test_neighbors(graph, sample_entities):
    graph.add_entities(sample_entities)
    graph.add_relation(Relation("mod::A", "mod::B", RelationType.CONTAINS))
    graph.add_relation(Relation("mod::B", "mod::C", RelationType.CALLS))
    neighbors = graph.neighbors("mod::A", depth=2)
    names = {e.name for e in neighbors}
    assert "B" in names
    assert "C" in names


def test_repr(graph, sample_entities):
    graph.add_entities(sample_entities)
    r = repr(graph)
    assert "KnowledgeGraph" in r
