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


def test_bfs_excludes_external_stubs_from_max_nodes_and_multihop_bridging(graph):
    """External/unresolved nodes like `len` must NEVER consume `max_nodes` or bridge hops."""
    e_a = Entity(id="mod::A", name="A", entity_type=EntityType.FUNCTION, file_path="a.py")
    e_b = Entity(id="mod::B", name="B", entity_type=EntityType.FUNCTION, file_path="a.py")
    e_c = Entity(id="mod::C", name="C", entity_type=EntityType.FUNCTION, file_path="b.py")
    graph.add_entities([e_a, e_b, e_c])

    # A calls 5 external builtins AND calls internal B
    for ext in ("len", "print", "range", "isinstance", "str"):
        graph.add_relation(
            Relation("mod::A", ext, RelationType.CALLS, ResolutionStatus.UNRESOLVED)
        )
    # C ALSO calls external `len` — 2-hop BFS from A must NOT bridge A -> len <- C!
    graph.add_relation(
        Relation("mod::C", "len", RelationType.CALLS, ResolutionStatus.UNRESOLVED)
    )
    graph.add_relation(
        Relation("mod::A", "mod::B", RelationType.CALLS, ResolutionStatus.RESOLVED)
    )

    distances, edges = graph.bfs_traverse(
        ["mod::A"],
        max_hops=2,
        relation_types=[RelationType.CALLS],
        direction="both",
        resolved_only=False,
        max_nodes=2,  # Tight cap: only A and internal B should fit!
    )

    assert distances == {"mod::A": 0, "mod::B": 1}
    assert "len" not in distances
    assert "mod::C" not in distances
    # 1-hop unresolved edges from A are still preserved as caveat metadata
    assert any(e["target_id"] == "len" and e["resolution_status"] == "unresolved" for e in edges)


def test_bfs_step_plan_multi_hop_and_rel_set(graph):
    """Test 2-hop typed traversal: Base <-INHERITS- Child -CONTAINS-> method."""
    base = Entity(id="r::base", name="Base", entity_type=EntityType.CLASS, file_path="a.py")
    child = Entity(id="r::child", name="Child", entity_type=EntityType.CLASS, file_path="b.py")
    meth = Entity(id="r::child::run", name="run", entity_type=EntityType.METHOD, file_path="b.py")
    other = Entity(id="r::other", name="other", entity_type=EntityType.FUNCTION, file_path="b.py")
    graph.add_entities([base, child, meth, other])

    graph.add_relation(Relation("r::child", "r::base", RelationType.INHERITS, ResolutionStatus.RESOLVED))
    graph.add_relation(Relation("r::child", "r::child::run", RelationType.CONTAINS, ResolutionStatus.RESOLVED))
    graph.add_relation(Relation("r::child", "r::other", RelationType.CALLS, ResolutionStatus.RESOLVED))

    distances, _ = graph.bfs_traverse(
        ["r::base"],
        step_plan=[(RelationType.INHERITS, "in"), (RelationType.CONTAINS, "out")],
        resolved_only=True,
    )
    assert distances == {"r::base": 0, "r::child": 1, "r::child::run": 2}
    assert "r::other" not in distances


def test_get_entity_by_name_o1_index_updates_cleanly(graph):
    e1 = Entity(
        id="r::a.py::Foo::bar",
        name="bar",
        qualified_name="Foo.bar",
        entity_type=EntityType.METHOD,
        file_path="a.py",
    )
    graph.add_entity(e1)
    assert [e.id for e in graph.get_entity_by_name("Foo.bar")] == ["r::a.py::Foo::bar"]
    assert [e.id for e in graph.get_entity_by_name("bar")] == ["r::a.py::Foo::bar"]
    assert [e.id for e in graph.get_entity_by_name("r::a.py::Foo::bar")] == ["r::a.py::Foo::bar"]
