"""Tests for Phase 3 retrieval baselines (B0 Direct Graph, B1 Vector RAG, B2 Basic GraphRAG)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pygraph.graph.schema import KnowledgeGraph
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.indexing.vector_store import VectorResult
from pygraph.models import CodeChunk, Entity, EntityType, Relation, RelationType, ResolutionStatus
from pygraph.retrieval.base import EvidenceChunk, assemble_evidence
from pygraph.retrieval.basic_graphrag import BasicGraphRetriever
from pygraph.retrieval.direct_graph import DirectGraphRetriever
from pygraph.retrieval.vector_rag import VectorRetriever


def _drive_coro(coro: Any) -> Any:
    """Drive a coroutine to completion synchronously without OS sockets."""
    try:
        coro.send(None)
        raise RuntimeError("Coroutine suspended unexpectedly")
    except StopIteration as exc:
        return exc.value


class _FakeEmbedder:
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts]


class _FakeVectorStore:
    def __init__(self, hits: list[VectorResult]) -> None:
        self._hits = hits

    async def query(self, embedding: list[float], n_results: int = 10, where: dict | None = None):
        return self._hits[:n_results]


def _setup_synthetic_repo(tmp_path: Path) -> tuple[KnowledgeGraph, MetadataStore]:
    """
    Build a small graph & SQLite store:
    - Module `trainer.py` CONTAINS Class `Trainer`
    - Class `Trainer` CONTAINS Method `Trainer.train`
    - Method `Trainer.train` CALLS Function `clip_grad`
    - Function `run_experiment` CALLS Method `Trainer.train`
    """
    graph = KnowledgeGraph()
    e_mod = Entity(
        id="repo::trainer.py",
        name="trainer",
        entity_type=EntityType.MODULE,
        file_path="trainer.py",
        line_start=1,
        line_end=40,
        repo_name="repo",
        qualified_name="trainer",
    )
    e_cls = Entity(
        id="repo::trainer.py::Trainer",
        name="Trainer",
        entity_type=EntityType.CLASS,
        file_path="trainer.py",
        line_start=5,
        line_end=25,
        repo_name="repo",
        qualified_name="Trainer",
    )
    e_train = Entity(
        id="repo::trainer.py::Trainer::train",
        name="train",
        entity_type=EntityType.METHOD,
        file_path="trainer.py",
        line_start=10,
        line_end=20,
        repo_name="repo",
        qualified_name="Trainer.train",
    )
    e_clip = Entity(
        id="repo::utils.py::clip_grad",
        name="clip_grad",
        entity_type=EntityType.FUNCTION,
        file_path="utils.py",
        line_start=1,
        line_end=8,
        repo_name="repo",
        qualified_name="clip_grad",
    )
    e_runner = Entity(
        id="repo::main.py::run_experiment",
        name="run_experiment",
        entity_type=EntityType.FUNCTION,
        file_path="main.py",
        line_start=1,
        line_end=12,
        repo_name="repo",
        qualified_name="run_experiment",
    )

    graph.add_entities([e_mod, e_cls, e_train, e_clip, e_runner])
    graph.add_relations(
        [
            Relation(e_mod.id, e_cls.id, RelationType.CONTAINS, ResolutionStatus.RESOLVED),
            Relation(e_cls.id, e_train.id, RelationType.CONTAINS, ResolutionStatus.RESOLVED),
            Relation(e_train.id, e_clip.id, RelationType.CALLS, ResolutionStatus.RESOLVED),
            Relation(e_runner.id, e_train.id, RelationType.CALLS, ResolutionStatus.RESOLVED),
        ]
    )

    store = MetadataStore(db_path=str(tmp_path / "meta.db"))
    chunks = [
        CodeChunk(
            id=f"chunk::{e_cls.id}",
            entity_id=e_cls.id,
            entity_type=EntityType.CLASS,
            content="class Trainer:\n    pass",
            description="Trainer class",
            file_path="trainer.py",
            line_start=5,
            line_end=25,
            repo_name="repo",
        ),
        CodeChunk(
            id=f"chunk::{e_train.id}",
            entity_id=e_train.id,
            entity_type=EntityType.METHOD,
            content="def train(self):\n    clip_grad()",
            description="Train loop",
            file_path="trainer.py",
            line_start=10,
            line_end=20,
            repo_name="repo",
        ),
        CodeChunk(
            id=f"chunk::{e_clip.id}",
            entity_id=e_clip.id,
            entity_type=EntityType.FUNCTION,
            content="def clip_grad():\n    return 1.0",
            description="Clip gradients",
            file_path="utils.py",
            line_start=1,
            line_end=8,
            repo_name="repo",
        ),
        CodeChunk(
            id=f"chunk::{e_runner.id}",
            entity_id=e_runner.id,
            entity_type=EntityType.FUNCTION,
            content="def run_experiment():\n    Trainer().train()",
            description="Entry point",
            file_path="main.py",
            line_start=1,
            line_end=12,
            repo_name="repo",
        ),
    ]
    store.upsert_chunks(chunks)
    return graph, store


def test_assemble_evidence_deduplicates_and_enforces_token_budget():
    c1 = CodeChunk(
        id="c1",
        entity_id="e1",
        entity_type=EntityType.FUNCTION,
        content="a" * 400,  # ~100 tokens
        description="",
        file_path="a.py",
        line_start=1,
        line_end=10,
        repo_name="r",
    )
    # Duplicate span and content with lower score
    c1_dup = CodeChunk(
        id="c1_dup",
        entity_id="e1",
        entity_type=EntityType.FUNCTION,
        content="a" * 400,
        description="",
        file_path="a.py",
        line_start=1,
        line_end=10,
        repo_name="r",
    )
    c2 = CodeChunk(
        id="c2",
        entity_id="e2",
        entity_type=EntityType.FUNCTION,
        content="b" * 400,  # ~100 tokens
        description="",
        file_path="b.py",
        line_start=1,
        line_end=10,
        repo_name="r",
    )

    candidates = [
        EvidenceChunk(chunk=c1, score=0.9),
        EvidenceChunk(chunk=c1_dup, score=0.7),
        EvidenceChunk(chunk=c2, score=0.8),
    ]

    # Budget = 150 tokens -> only c1 (~100 tokens) fits; c1_dup is deduplicated; c2 exceeds 150
    selected, used_tokens = assemble_evidence(candidates, top_k=5, context_token_budget=150)
    assert [e.chunk_id for e in selected] == ["c1"]
    assert used_tokens == 100


def test_b0_direct_graph_lookup_resolves_explicit_symbol_and_abstains_on_unknown(tmp_path: Path):
    graph, store = _setup_synthetic_repo(tmp_path)
    try:
        b0 = DirectGraphRetriever(repo_name="repo", graph=graph, store=store)

        # 1. Explicit symbol `Trainer.train` in question
        res = b0.retrieve("What functions does `Trainer.train` call?", max_hops=1)
        assert res.strategy == "B0"
        assert res.seed_entities == ["repo::trainer.py::Trainer::train"]
        retrieved_eids = {ev.entity_id for ev in res.evidence}
        assert "repo::trainer.py::Trainer::train" in retrieved_eids
        assert "repo::utils.py::clip_grad" in retrieved_eids

        # 2. Question without any known symbol -> returns empty with no_symbol_match
        res_empty = b0.retrieve("How is gradient clipping implemented conceptually?")
        assert res_empty.evidence == []
        assert res_empty.fallback_reason == "no_symbol_match"

        # 3. Common lowercase English prose word ("trainer", "utils") must NOT
        #    falsely match bare module stems (trainer.py / utils.py) unless written
        #    as `trainer.py` or backticked.
        res_prose = b0.retrieve("Where is the trainer utility called?")
        assert res_prose.seed_entities == []
        res_explicit_file = b0.retrieve("What does trainer.py import?")
        assert res_explicit_file.seed_entities == ["repo::trainer.py"]
    finally:
        store.close()


def test_b1_and_b2_share_vector_seeds_and_b2_expands_unfiltered_neighbors(tmp_path: Path):
    graph, store = _setup_synthetic_repo(tmp_path)
    try:
        train_chunk_id = "chunk::repo::trainer.py::Trainer::train"
        fake_vec = _FakeVectorStore(
            hits=[
                VectorResult(
                    chunk_id=train_chunk_id,
                    score=0.1,  # cosine distance 0.1 -> similarity 0.9
                    metadata={"entity_id": "repo::trainer.py::Trainer::train"},
                    document="def train(self):\n    clip_grad()",
                )
            ]
        )
        b1 = VectorRetriever(
            repo_name="repo",
            vec=fake_vec,  # type: ignore[arg-type]
            store=store,
            embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        )
        b2 = BasicGraphRetriever(
            repo_name="repo",
            graph=graph,
            store=store,
            vector_retriever=b1,
        )

        question = "Where does the training step happen?"
        seeds = _drive_coro(b1.retrieve_seeds(question, top_k=5))
        res_b1 = _drive_coro(b1.retrieve(question, seed_chunks=seeds, top_k=5))
        res_b2 = _drive_coro(b2.retrieve(question, seed_chunks=seeds, max_hops=1, top_k=5))

        # B1 returns only the vector seed (`Trainer.train`)
        assert [e.entity_id for e in res_b1.evidence] == ["repo::trainer.py::Trainer::train"]

        # B2 starts from the exact same seed (`hop=0`) and expands unfiltered 1-hop neighbors:
        # - `Trainer` (via incoming CONTAINS)
        # - `clip_grad` (via outgoing CALLS)
        # - `run_experiment` (via incoming CALLS)
        b2_eids = {e.entity_id for e in res_b2.evidence}
        assert b2_eids == {
            "repo::trainer.py::Trainer::train",
            "repo::trainer.py::Trainer",
            "repo::utils.py::clip_grad",
            "repo::main.py::run_experiment",
        }
        assert res_b2.hop_distances["repo::trainer.py::Trainer::train"] == 0
        assert res_b2.hop_distances["repo::utils.py::clip_grad"] == 1
        assert res_b2.hop_distances["repo::main.py::run_experiment"] == 1
        assert res_b2.hop_distances["repo::trainer.py::Trainer"] == 1
    finally:
        store.close()
