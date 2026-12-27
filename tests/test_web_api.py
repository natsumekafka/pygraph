"""Unit and FastAPI integration tests for the PyGraph interactive web demo."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from pygraph.generation.answerer import AnswerGenerator
from pygraph.graph.schema import KnowledgeGraph
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.models import CodeChunk, Entity, EntityType, Relation, RelationType, ResolutionStatus
from pygraph.retrieval.base import EvidenceChunk, RetrievalResult
from pygraph.web.graph_serializer import (
    generate_starter_questions,
    get_node_detail,
    list_repo_files,
    search_symbols,
    serialize_graph,
    serialize_query_subgraph,
)
from pygraph.web.repo_manager import RepoManager, RepoSummary, parse_github_url, validate_repo_name
from pygraph.web.server import create_app


def _make_sample_graph() -> tuple[KnowledgeGraph, list[CodeChunk]]:
    g = KnowledgeGraph()
    entities = [
        Entity(
            id="demo::pkg/core.py",
            name="core",
            entity_type=EntityType.MODULE,
            file_path="pkg/core.py",
            line_start=1,
            line_end=40,
            qualified_name="pkg.core",
            repo_name="demo",
            source_code="from pkg import utils\n",
        ),
        Entity(
            id="demo::pkg/utils.py",
            name="utils",
            entity_type=EntityType.MODULE,
            file_path="pkg/utils.py",
            line_start=1,
            line_end=20,
            qualified_name="pkg.utils",
            repo_name="demo",
            source_code="def helper():\n    return 1\n",
        ),
        Entity(
            id="demo::pkg/core.py::BaseModel",
            name="BaseModel",
            entity_type=EntityType.CLASS,
            file_path="pkg/core.py",
            line_start=5,
            line_end=15,
            qualified_name="BaseModel",
            repo_name="demo",
            source_code="class BaseModel:\n    pass\n",
        ),
        Entity(
            id="demo::pkg/core.py::VisionModel",
            name="VisionModel",
            entity_type=EntityType.CLASS,
            file_path="pkg/core.py",
            line_start=17,
            line_end=35,
            qualified_name="VisionModel",
            repo_name="demo",
            source_code="class VisionModel(BaseModel):\n    pass\n",
        ),
        Entity(
            id="demo::pkg/core.py::train_step",
            name="train_step",
            entity_type=EntityType.FUNCTION,
            file_path="pkg/core.py",
            line_start=36,
            line_end=45,
            qualified_name="train_step",
            repo_name="demo",
            source_code="def train_step():\n    return helper() + compute_loss()\n",
        ),
        Entity(
            id="demo::pkg/utils.py::helper",
            name="helper",
            entity_type=EntityType.FUNCTION,
            file_path="pkg/utils.py",
            line_start=1,
            line_end=5,
            qualified_name="helper",
            repo_name="demo",
            source_code="def helper():\n    return 1\n",
        ),
        Entity(
            id="demo::pkg/utils.py::compute_loss",
            name="compute_loss",
            entity_type=EntityType.FUNCTION,
            file_path="pkg/utils.py",
            line_start=7,
            line_end=12,
            qualified_name="compute_loss",
            repo_name="demo",
            source_code="def compute_loss():\n    return 0.5\n",
        ),
    ]
    g.add_entities(entities)
    g.add_relations(
        [
            Relation(
                source_id="demo::pkg/core.py",
                target_id="demo::pkg/utils.py",
                relation_type=RelationType.IMPORTS,
                resolution_status=ResolutionStatus.RESOLVED,
            ),
            Relation(
                source_id="demo::pkg/core.py::VisionModel",
                target_id="demo::pkg/core.py::BaseModel",
                relation_type=RelationType.INHERITS,
                resolution_status=ResolutionStatus.RESOLVED,
            ),
            Relation(
                source_id="demo::pkg/core.py::train_step",
                target_id="demo::pkg/utils.py::helper",
                relation_type=RelationType.CALLS,
                resolution_status=ResolutionStatus.RESOLVED,
            ),
            Relation(
                source_id="demo::pkg/core.py::train_step",
                target_id="demo::pkg/utils.py::compute_loss",
                relation_type=RelationType.CALLS,
                resolution_status=ResolutionStatus.RESOLVED,
            ),
        ]
    )
    chunks = [
        CodeChunk(
            id=f"ch::{e.id}",
            entity_id=e.id,
            content=e.source_code,
            description=e.qualified_name or e.name,
            file_path=e.file_path,
            line_start=e.line_start,
            line_end=e.line_end,
            entity_type=e.entity_type,
            repo_name="demo",
            metadata={"qualified_name": e.qualified_name},
        )
        for e in entities
    ]
    return g, chunks


def test_parse_github_url_valid_and_invalid() -> None:
    url, owner, repo = parse_github_url("https://github.com/facebookresearch/dinov3/")
    assert url == "https://github.com/facebookresearch/dinov3.git"
    assert owner == "facebookresearch"
    assert repo == "dinov3"

    url2, owner2, repo2 = parse_github_url("https://github.com/stanfordnlp/dspy.git")
    assert url2 == "https://github.com/stanfordnlp/dspy.git"
    assert (owner2, repo2) == ("stanfordnlp", "dspy")

    for bad in (
        "https://evil.com/owner/repo",
        "git@github.com:owner/repo.git",
        "https://github.com/owner/repo; rm -rf /",
        "https://github.com/../etc",
        "not-a-url",
    ):
        with pytest.raises(ValueError):
            parse_github_url(bad)


def test_validate_repo_name_blocks_traversal() -> None:
    assert validate_repo_name("dinov3") == "dinov3"
    for bad in ("", ".", "..", "../secret", "a/b", "repo;ls"):
        with pytest.raises(ValueError):
            validate_repo_name(bad)


def test_graph_serialization_search_and_suggestions(tmp_path: Path) -> None:
    g, chunks = _make_sample_graph()
    payload = serialize_graph(g, max_nodes=50)
    assert payload["stats"]["total_entities"] == 7
    assert payload["stats"]["shown_nodes"] == 7
    assert payload["stats"]["shown_edges"] == 4
    assert payload["stats"]["truncated"] is False

    # Filter to classes + inherits only
    cls_only = serialize_graph(g, entity_types={"class"}, relation_types={"inherits"})
    assert cls_only["stats"]["shown_nodes"] == 2
    assert cls_only["stats"]["shown_edges"] == 1

    # Focus neighborhood around train_step (including max_nodes=0 "All nodes" mode!)
    focused = serialize_graph(g, max_nodes=0, focus_node_id="demo::pkg/core.py::train_step", focus_hops=1)
    focus_ids = {n["data"]["id"] for n in focused["nodes"]}
    assert "demo::pkg/core.py::train_step" in focus_ids
    assert "demo::pkg/utils.py::helper" in focus_ids
    assert "demo::pkg/utils.py::compute_loss" in focus_ids

    # Search
    hits = search_symbols(g, "train")
    assert hits and hits[0]["name"] == "train_step"

    # Node detail with SQLite chunks
    db_path = tmp_path / "meta.db"
    with MetadataStore(db_path=str(db_path)) as store:
        store.upsert_chunks(chunks)
        detail = get_node_detail(g, store, "demo", "demo::pkg/core.py::train_step")
    assert detail is not None
    assert "def train_step" in detail["source_code"]
    assert len(detail["outgoing"]) == 2

    # Starter questions include CALLS_OUT, INHERITS, and UNANSWERABLE
    suggs = generate_starter_questions(g, "demo")
    types = {s["type"] for s in suggs}
    assert "CALLS_OUT" in types
    assert "INHERITS" in types
    assert "UNANSWERABLE" in types

    # Query subgraph serialization
    ev = EvidenceChunk(
        chunk=chunks[5],  # helper
        score=0.92,
        vector_score=0.71,
        hop_distance=1,
        source_strategy="P1",
        reached_via="calls:out",
    )
    res = RetrievalResult(
        strategy="P1",
        question="What does train_step call?",
        evidence=[ev],
        seed_entities=["demo::pkg/core.py::train_step"],
        traversed_nodes=["demo::pkg/core.py::train_step", "demo::pkg/utils.py::helper"],
        traversed_edges=[
            {
                "source_id": "demo::pkg/core.py::train_step",
                "target_id": "demo::pkg/utils.py::helper",
                "relation_type": "calls",
            }
        ],
        hop_distances={"demo::pkg/core.py::train_step": 0, "demo::pkg/utils.py::helper": 1},
    )
    sub = serialize_query_subgraph(g, res)
    roles = {n["data"]["id"]: n["data"]["role"] for n in sub["nodes"]}
    assert roles["demo::pkg/core.py::train_step"] == "seed"
    assert roles["demo::pkg/utils.py::helper"] == "evidence"
    assert any(e["data"]["role"] == "traversed" for e in sub["edges"])


def test_fastapi_endpoints_with_mock_repo_manager() -> None:
    g, chunks = _make_sample_graph()

    class FakeRepoManager(RepoManager):
        def list_repos(self) -> list[RepoSummary]:
            return [
                RepoSummary(
                    repo_name="demo",
                    entities=len(g.entities),
                    edges=g.nx_graph.number_of_edges(),
                    chunks=len(chunks),
                    vectors=len(chunks),
                    has_graph=True,
                    is_indexed=True,
                )
            ]

        def get_graph_and_chunks(self, repo_name: str):
            if repo_name != "demo":
                raise FileNotFoundError(f"Unknown repo {repo_name}")
            return g, chunks

    app = create_app(repo_manager=FakeRepoManager())
    client = TestClient(app)

    # Homepage serves HTML
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "PyGraph" in r_home.text

    # List repos
    r_repos = client.get("/api/repos")
    assert r_repos.status_code == 200
    assert r_repos.json()["repos"][0]["repo_name"] == "demo"

    # Graph endpoint
    r_graph = client.get("/api/repos/demo/graph?max_nodes=50")
    assert r_graph.status_code == 200
    assert r_graph.json()["stats"]["shown_nodes"] == 7

    # Search & Suggestions
    r_search = client.get("/api/repos/demo/search?q=Vision")
    assert r_search.status_code == 200
    assert r_search.json()["results"][0]["name"] == "VisionModel"

    r_sugg = client.get("/api/repos/demo/suggestions")
    assert r_sugg.status_code == 200
    assert len(r_sugg.json()["suggestions"]) >= 3

    # Invalid GitHub URL rejected cleanly with 400
    r_bad_url = client.post("/api/repos/index", json={"github_url": "https://evil.com/x/y"})
    assert r_bad_url.status_code == 400

    # Invalid strategy rejected cleanly with 400
    r_bad_strat = client.post(
        "/api/repos/demo/ask",
        json={"question": "What calls helper?", "strategy": "INVALID"},
    )
    assert r_bad_strat.status_code == 400

    # Files endpoint for Explorer sidebar
    files_direct = list_repo_files(g)
    assert len(files_direct) == 2
    assert files_direct[0]["file_path"] == "pkg/core.py"

    r_files = client.get("/api/repos/demo/files")
    assert r_files.status_code == 200
    assert r_files.json()["total_files"] == 2
    assert r_files.json()["files"][0]["primary_id"] == "demo::pkg/core.py"

    # Delete endpoint blocks core benchmark repos (403), invalid names (400), and missing repos (404)
    r_del_protected = client.delete("/api/repos/dinov3")
    assert r_del_protected.status_code == 403
    r_del_bad = client.delete("/api/repos/..bad")
    assert r_del_bad.status_code == 400
    r_del_missing = client.delete("/api/repos/nonexistent_repo_xyz")
    assert r_del_missing.status_code == 404


def test_ask_stream_sse_answered_and_abstained(tmp_path: Path) -> None:
    """Verify SSE /ask/stream streams retrieval, tokens, and verified citations (and abstains cleanly)."""
    g, chunks = _make_sample_graph()

    class FakeRepoManager(RepoManager):
        def get_graph_and_chunks(self, repo_name: str):
            return g, chunks

    class FakeEmbedder:
        async def embed_query(self, text: str) -> list[float]:
            return [0.1] * 8

        async def unload(self) -> None:
            return None

    class FakeStreamLLM:
        model = "fake-coder:3b"

        async def complete(self, prompt: str, system: str = "") -> str:
            return "`train_step` calls `helper` [pkg/utils.py:L1-L5]."

        async def stream_complete(
            self, prompt: str, system: str = ""
        ) -> AsyncIterator[str]:
            for tok in ("`train_step` ", "calls ", "`helper` ", "[pkg/utils.py:L1-L5]."):
                yield tok

    class FakeVecStore:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def count(self) -> int:
            return len(chunks)

        def query(self, *args, **kwargs) -> list[dict]:
            return []

    app = create_app(
        repo_manager=FakeRepoManager(),
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        answer_generator=AnswerGenerator(llm_client=FakeStreamLLM()),  # type: ignore[arg-type]
    )
    client = TestClient(app)

    # 1. Answered streaming path
    ev_seed = EvidenceChunk(
        chunk=chunks[4],  # train_step
        score=0.95,
        vector_score=0.88,
        hop_distance=0,
        source_strategy="P1",
    )
    ev_hop = EvidenceChunk(
        chunk=chunks[5],  # helper
        score=0.91,
        vector_score=0.72,
        hop_distance=1,
        source_strategy="P1",
        reached_via="calls:out",
    )
    mock_res = RetrievalResult(
        strategy="P1",
        question="What does train_step call?",
        evidence=[ev_seed, ev_hop],
        seed_entities=["demo::pkg/core.py::train_step"],
        traversed_nodes=["demo::pkg/core.py::train_step", "demo::pkg/utils.py::helper"],
        traversed_edges=[
            {
                "source_id": "demo::pkg/core.py::train_step",
                "target_id": "demo::pkg/utils.py::helper",
                "relation_type": "calls",
            }
        ],
        hop_distances={"demo::pkg/core.py::train_step": 0, "demo::pkg/utils.py::helper": 1},
    )

    async def _fake_seeds(self, question: str, top_k: int = 10):
        return [ev_seed]

    async def _fake_p1_retrieve(self, question: str, **kwargs):
        return mock_res

    with (
        patch("pygraph.web.server.VectorStore", FakeVecStore),
        patch("pygraph.web.server.VectorRetriever.retrieve_seeds", _fake_seeds),
        patch("pygraph.web.server.RelationAwareGraphRetriever.retrieve", _fake_p1_retrieve),
    ):
        resp = client.post(
            "/api/repos/demo/ask/stream",
            json={"question": "What does train_step call?", "strategy": "P1"},
        )
        assert resp.status_code == 200
        events = [
            json.loads(line[5:].strip())
            for line in resp.text.splitlines()
            if line.startswith("data:")
        ]
        event_names = [e["event"] for e in events]
        assert "retrieval" in event_names
        assert event_names.count("token") == 4
        done_evt = [e for e in events if e["event"] == "done"][-1]
        assert done_evt["category"] == "ANSWERED"
        assert done_evt["citation_valid_count"] == 1
        assert done_evt["query_subgraph"] is not None

    # 2. Abstained OOD streaming path (skips LLM completely)
    low_ev = EvidenceChunk(
        chunk=chunks[0],
        score=0.40,
        vector_score=0.40,
        hop_distance=0,
        source_strategy="P1",
    )
    ood_res = RetrievalResult(
        strategy="P1",
        question="Hello there",
        evidence=[low_ev],
        seed_entities=["demo::pkg/core.py"],
    )

    async def _fake_ood_retrieve(self, question: str, **kwargs):
        return ood_res

    with (
        patch("pygraph.web.server.VectorStore", FakeVecStore),
        patch("pygraph.web.server.VectorRetriever.retrieve_seeds", _fake_seeds),
        patch("pygraph.web.server.RelationAwareGraphRetriever.retrieve", _fake_ood_retrieve),
    ):
        resp2 = client.post(
            "/api/repos/demo/ask/stream",
            json={"question": "Hello there", "strategy": "P1"},
        )
        assert resp2.status_code == 200
        events2 = [
            json.loads(line[5:].strip())
            for line in resp2.text.splitlines()
            if line.startswith("data:")
        ]
        assert not any(e["event"] == "token" for e in events2)
        done2 = [e for e in events2 if e["event"] == "done"][-1]
        assert done2["category"] == "OUT_OF_SCOPE"
        assert done2["llm_skipped"] is True
        assert done2["query_subgraph"] is None


def test_ask_stream_breaks_repetition_loop() -> None:
    """Verify the live repetition guard halts looping 3B LLM output and deduplicates lines."""
    g, chunks = _make_sample_graph()

    class FakeRepoManager(RepoManager):
        def get_graph_and_chunks(self, repo_name: str):
            return g, chunks

    class FakeEmbedder:
        async def embed_query(self, text: str) -> list[float]:
            return [0.1] * 8

        async def unload(self) -> None:
            return None

    class LoopingLLM:
        model = "looping-3b"

        async def complete(self, prompt: str, system: str = "") -> str:
            return ""

        async def stream_complete(
            self, prompt: str, system: str = ""
        ) -> AsyncIterator[str]:
            lines = [
                "- `train_step` calls `helper` [pkg/utils.py:L1-L5].\n",
                "- `train_step` also calls `compute_loss` [pkg/utils.py:L7-L12].\n",
            ]
            # Simulate a 3B greedy repetition loop repeating the same 2 lines 20 times
            for _ in range(20):
                for ln in lines:
                    yield ln

    class FakeVecStore:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def count(self) -> int:
            return len(chunks)

    ev_seed = EvidenceChunk(
        chunk=chunks[4], score=0.95, vector_score=0.90, hop_distance=0, source_strategy="P1"
    )
    ev_h1 = EvidenceChunk(
        chunk=chunks[5], score=0.90, vector_score=0.75, hop_distance=1, source_strategy="P1"
    )
    ev_h2 = EvidenceChunk(
        chunk=chunks[6], score=0.88, vector_score=0.74, hop_distance=1, source_strategy="P1"
    )
    mock_res = RetrievalResult(
        strategy="P1",
        question="Explain train_step",
        evidence=[ev_seed, ev_h1, ev_h2],
        seed_entities=["demo::pkg/core.py::train_step"],
    )

    async def _fake_seeds(self, question: str, top_k: int = 10):
        return [ev_seed]

    async def _fake_p1(self, question: str, **kwargs):
        return mock_res

    app = create_app(
        repo_manager=FakeRepoManager(),
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        answer_generator=AnswerGenerator(llm_client=LoopingLLM()),  # type: ignore[arg-type]
    )
    client = TestClient(app)

    with (
        patch("pygraph.web.server.VectorStore", FakeVecStore),
        patch("pygraph.web.server.VectorRetriever.retrieve_seeds", _fake_seeds),
        patch("pygraph.web.server.RelationAwareGraphRetriever.retrieve", _fake_p1),
    ):
        resp = client.post(
            "/api/repos/demo/ask/stream",
            json={"question": "Explain train_step", "strategy": "P1"},
        )
        assert resp.status_code == 200
        events = [
            json.loads(line[5:].strip())
            for line in resp.text.splitlines()
            if line.startswith("data:")
        ]
        token_events = [e for e in events if e["event"] == "token"]
        # Loop must break early (far below 40 chunks!)
        assert len(token_events) <= 4
        done_evt = [e for e in events if e["event"] == "done"][-1]
        assert done_evt["answer"].count("calls `helper`") == 1
        assert done_evt["answer"].count("calls `compute_loss`") == 1


def test_prune_structural_evidence_filters_unresolved_imports_out() -> None:
    """IMPORTS_OUT in the web UI drops external UNRESOLVED stdlib edges when resolved internal imports exist."""
    from pygraph.retrieval.query_intent import QueryIntent, QueryPlan
    from pygraph.web.server import _prune_structural_evidence_for_web

    _, chunks = _make_sample_graph()
    ev_mod = EvidenceChunk(
        chunk=chunks[0],
        score=0.95,
        vector_score=0.80,
        hop_distance=0,
        source_strategy="P1",
        reached_via="symbol_seed",
    )
    ev_imp = EvidenceChunk(
        chunk=chunks[1],
        score=0.85,
        vector_score=0.60,
        hop_distance=1,
        source_strategy="P1",
        reached_via="imports:out",
    )
    res = RetrievalResult(
        strategy="P1",
        question="Which internal modules does `pkg/core.py` import?",
        evidence=[ev_mod, ev_imp],
        seed_entities=["demo::pkg/core.py"],
        traversed_nodes=["demo::pkg/core.py", "demo::pkg/utils.py"],
        traversed_edges=[
            {
                "source_id": "demo::pkg/core.py",
                "target_id": "math",
                "relation_type": "imports",
                "resolution_status": "unresolved",
                "raw_target": "math",
            },
            {
                "source_id": "demo::pkg/core.py",
                "target_id": "demo::pkg/utils.py",
                "relation_type": "imports",
                "resolution_status": "resolved",
                "raw_target": "pkg.utils",
            },
        ],
        query_plan=QueryPlan(
            intent=QueryIntent.IMPORTS_OUT,
            relation_types=["imports"],
            directions=["out"],
            max_hops=1,
            confidence=0.95,
            target_symbol="pkg/core.py",
        ),
    )

    pruned = _prune_structural_evidence_for_web(res)
    assert len(pruned.traversed_edges) == 1
    assert pruned.traversed_edges[0]["target_id"] == "demo::pkg/utils.py"
