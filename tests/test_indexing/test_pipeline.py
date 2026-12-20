"""Tests for IndexingPipeline — idempotency, incremental updates, stale cleanup, and failure recovery."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from pygraph.graph.schema import KnowledgeGraph
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.indexing.pipeline import IndexingPipeline, IndexingResult, _chunk_metadata
from pygraph.models import CodeChunk, Entity, EntityType


def _drive_coro(coro: Any) -> Any:
    """Drive a coroutine to completion synchronously without opening Windows event-loop sockets."""
    try:
        coro.send(None)
        raise RuntimeError("Coroutine suspended on an unexpected OS future")
    except StopIteration as exc:
        return exc.value


def _make_chunk(
    name: str,
    content: str = "def fn(): return 1",
    file_path: str = "pkg/a.py",
    line_start: int = 1,
    line_end: int = 2,
    repo: str = "test_repo",
    cell_index: int | None = None,
) -> CodeChunk:
    eid = f"{repo}::{file_path}::{name}"
    return CodeChunk(
        id=f"chunk::{eid}",
        entity_id=eid,
        entity_type=EntityType.FUNCTION,
        content=content,
        description=f"Doc for {name}",
        file_path=file_path,
        line_start=line_start,
        line_end=line_end,
        repo_name=repo,
        context="",
        cell_index=cell_index,
        metadata={"symbol_name": name, "qualified_name": name},
    )


def _make_graph_for_chunks(chunks: list[CodeChunk]) -> KnowledgeGraph:
    g = KnowledgeGraph()
    for c in chunks:
        g.add_entity(
            Entity(
                id=c.entity_id,
                name=c.metadata.get("symbol_name", "fn"),
                entity_type=c.entity_type,
                file_path=c.file_path,
                line_start=c.line_start,
                line_end=c.line_end,
                repo_name=c.repo_name,
                cell_index=c.cell_index,
            )
        )
    return g


class _FakeEmbedder:
    """Deterministic in-memory embedder for testing IndexingPipeline."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.call_count = 0
        self.embedded_chunk_ids: list[str] = []

    async def embed_chunks(self, chunks: list[CodeChunk]) -> list[list[float]]:
        self.call_count += 1
        if self.fail:
            raise RuntimeError("Ollama timeout")
        self.embedded_chunk_ids.extend(c.id for c in chunks)
        return [[0.1, 0.2, 0.3, 0.4] for _ in chunks]


class _FakeVectorStore:
    """In-memory fake VectorStore to verify ChromaDB upserts and stale deletions."""

    def __init__(self) -> None:
        self.vectors: dict[str, tuple[list[float], dict, str]] = {}
        self.deleted_batches: list[list[str]] = []
        self.fail_on_upsert: bool = False

    async def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
        documents: list[str],
    ) -> None:
        if self.fail_on_upsert:
            raise RuntimeError("ChromaDB disk full")
        for cid, emb, meta, doc in zip(ids, embeddings, metadatas, documents):
            self.vectors[cid] = (emb, meta, doc)

    async def delete_ids(self, ids: list[str]) -> None:
        self.deleted_batches.append(list(ids))
        for cid in ids:
            self.vectors.pop(cid, None)

    def delete_collection(self) -> None:
        self.vectors.clear()

    def get_existing_ids(self) -> set[str]:
        return set(self.vectors.keys())


# ---------------------------------------------------------------------------
# Basic unit tests
# ---------------------------------------------------------------------------


def test_indexing_result_str_no_errors():
    r = IndexingResult(
        repo_name="myrepo",
        chunks_indexed=42,
        chunks_skipped=0,
        duration_seconds=3.7,
        errors=[],
    )
    s = str(r)
    assert "✅" in s
    assert "42" in s
    assert "myrepo" in s


def test_indexing_result_str_with_errors():
    r = IndexingResult(
        repo_name="myrepo",
        chunks_indexed=10,
        chunks_skipped=0,
        duration_seconds=1.0,
        errors=["Something went wrong"],
    )
    s = str(r)
    assert "⚠️" in s or "errors" in s.lower()


def test_pipeline_accepts_custom_embedder():
    with patch("pygraph.indexing.pipeline.get_settings"):
        emb = MagicMock()
        p = IndexingPipeline(embedder=emb)
        assert p._embedder is emb


def test_pipeline_run_is_coroutine():
    with patch("pygraph.indexing.pipeline.get_settings"):
        p = IndexingPipeline(embedder=MagicMock())
        coro = p.run(KnowledgeGraph(), [], repo_name="test")
        assert inspect.iscoroutine(coro)
        coro.close()


def test_chunk_metadata_preserves_provenance():
    chunk = _make_chunk(
        "train",
        file_path="notebooks/exp.ipynb",
        line_start=5,
        line_end=15,
        cell_index=3,
    )
    meta = _chunk_metadata(chunk)
    assert meta["entity_id"] == chunk.entity_id
    assert meta["file_path"] == "notebooks/exp.ipynb"
    assert meta["start_line"] == 5
    assert meta["end_line"] == 15
    assert meta["cell_index"] == 3
    assert meta["symbol_name"] == "train"
    assert meta["content_hash"] == chunk.content_hash


# ---------------------------------------------------------------------------
# Integration & Regression Tests: Idempotency, Changed/Deleted Files, Recovery
# ---------------------------------------------------------------------------


def test_idempotent_reindexing_skips_unchanged_chunks(tmp_path: Path):
    """Repeated indexing of unchanged source must not duplicate chunks or re-run embeddings."""
    db_path = str(tmp_path / "meta.db")
    cfg = MagicMock()
    cfg.index.sqlite_path = db_path
    cfg.index.chroma_path = str(tmp_path / "chroma")

    fake_vec = _FakeVectorStore()
    embedder = _FakeEmbedder()

    chunks = [
        _make_chunk("fn_a", "def fn_a(): return 1", file_path="pkg/a.py"),
        _make_chunk("fn_b", "def fn_b(): return 2", file_path="pkg/b.py"),
    ]
    graph = _make_graph_for_chunks(chunks)

    with (
        patch("pygraph.indexing.pipeline.get_settings", return_value=cfg),
        patch("pygraph.indexing.pipeline.VectorStore", return_value=fake_vec),
    ):
        pipeline = IndexingPipeline(embedder=embedder)  # type: ignore[arg-type]

        # First run: indexes both chunks
        res1 = _drive_coro(pipeline.run(graph, chunks, repo_name="test_repo"))
        assert res1.chunks_indexed == 2
        assert res1.chunks_skipped == 0
        assert embedder.call_count == 1
        assert len(fake_vec.vectors) == 2

        # Second run with identical chunks: 0 embedded, 2 skipped, no duplicates
        res2 = _drive_coro(pipeline.run(graph, chunks, repo_name="test_repo"))
        assert res2.chunks_indexed == 0
        assert res2.chunks_skipped == 2
        assert embedder.call_count == 1  # Not called again!

    with MetadataStore(db_path=db_path) as store:
        stored = store.get_chunks_by_repo("test_repo")
        assert len(stored) == 2


def test_changed_and_deleted_files_remove_stale_chunks_and_vectors(tmp_path: Path):
    """
    When a file is modified (a function is removed and another is added) or a file is
    deleted, stale chunks and vectors must be purged from both SQLite and ChromaDB.
    """
    db_path = str(tmp_path / "meta.db")
    cfg = MagicMock()
    cfg.index.sqlite_path = db_path
    cfg.index.chroma_path = str(tmp_path / "chroma")

    fake_vec = _FakeVectorStore()
    embedder = _FakeEmbedder()

    c_keep = _make_chunk("keep_fn", "def keep_fn(): return 1", file_path="pkg/a.py")
    c_old = _make_chunk("old_fn", "def old_fn(): return 2", file_path="pkg/a.py")
    c_gone = _make_chunk("gone_fn", "def gone_fn(): return 3", file_path="pkg/delete_me.py")
    initial_chunks = [c_keep, c_old, c_gone]

    with (
        patch("pygraph.indexing.pipeline.get_settings", return_value=cfg),
        patch("pygraph.indexing.pipeline.VectorStore", return_value=fake_vec),
    ):
        pipeline = IndexingPipeline(embedder=embedder)  # type: ignore[arg-type]
        _drive_coro(
            pipeline.run(
                _make_graph_for_chunks(initial_chunks),
                initial_chunks,
                repo_name="test_repo",
            )
        )
        assert set(fake_vec.vectors.keys()) == {c_keep.id, c_old.id, c_gone.id}

        # Updated snapshot:
        # - pkg/delete_me.py is deleted
        # - in pkg/a.py, old_fn is replaced by new_fn, while keep_fn is unchanged!
        c_new = _make_chunk("new_fn", "def new_fn(): return 99", file_path="pkg/a.py")
        updated_chunks = [c_keep, c_new]

        res2 = _drive_coro(
            pipeline.run(
                _make_graph_for_chunks(updated_chunks),
                updated_chunks,
                repo_name="test_repo",
            )
        )

        # Only `c_new` should be embedded (`c_keep` is cached by content_hash!)
        assert res2.chunks_indexed == 1
        assert res2.chunks_skipped == 1
        assert res2.chunks_deleted == 2  # c_old and c_gone deleted!
        assert set(fake_vec.vectors.keys()) == {c_keep.id, c_new.id}

    with MetadataStore(db_path=db_path) as store:
        remaining_ids = {c.id for c in store.get_chunks_by_repo("test_repo")}
        assert remaining_ids == {c_keep.id, c_new.id}
        file_hashes = store.get_indexed_file_hashes("test_repo")
        assert "pkg/delete_me.py" not in file_hashes
        assert "pkg/a.py" in file_hashes


def test_failed_embedding_or_upsert_does_not_mark_files_indexed(tmp_path: Path):
    """
    If embedding or vector upsert fails, SQLite file hashes must NOT be saved,
    allowing the next run to recover and index the failed files.
    """
    db_path = str(tmp_path / "meta.db")
    cfg = MagicMock()
    cfg.index.sqlite_path = db_path
    cfg.index.chroma_path = str(tmp_path / "chroma")

    fake_vec = _FakeVectorStore()
    failing_embedder = _FakeEmbedder(fail=True)

    chunks = [_make_chunk("fn_a", "def fn_a(): return 1", file_path="pkg/a.py")]
    graph = _make_graph_for_chunks(chunks)

    with (
        patch("pygraph.indexing.pipeline.get_settings", return_value=cfg),
        patch("pygraph.indexing.pipeline.VectorStore", return_value=fake_vec),
    ):
        # Run 1: embedding fails
        bad_pipeline = IndexingPipeline(embedder=failing_embedder)  # type: ignore[arg-type]
        res_fail = _drive_coro(bad_pipeline.run(graph, chunks, repo_name="test_repo"))
        assert res_fail.chunks_indexed == 0
        assert len(res_fail.errors) == 1

        # Verify file_hashes was NOT recorded as completed
        with MetadataStore(db_path=db_path) as store:
            assert store.get_indexed_file_hashes("test_repo") == {}
            assert store.get_chunks_by_repo("test_repo") == []

        # Run 2: embedder recovers -> file is indexed properly
        good_embedder = _FakeEmbedder(fail=False)
        good_pipeline = IndexingPipeline(embedder=good_embedder)  # type: ignore[arg-type]
        res_ok = _drive_coro(good_pipeline.run(graph, chunks, repo_name="test_repo"))
        assert res_ok.chunks_indexed == 1
        assert not res_ok.errors

        with MetadataStore(db_path=db_path) as store:
            assert "pkg/a.py" in store.get_indexed_file_hashes("test_repo")
            assert len(store.get_chunks_by_repo("test_repo")) == 1


def test_pipeline_reembeds_when_chromadb_missing_vectors(tmp_path: Path):
    """
    If SQLite already contains chunks/hashes (e.g., populated by an earlier pass or a
    previous desync) while ChromaDB is empty, IndexingPipeline must detect the
    missing vectors and embed all of them instead of skipping.
    """
    db_path = str(tmp_path / "meta.db")
    cfg = MagicMock()
    cfg.index.sqlite_path = db_path
    cfg.index.chroma_path = str(tmp_path / "chroma")

    chunks = [
        _make_chunk("fn_a", "def fn_a(): return 1", file_path="pkg/a.py"),
        _make_chunk("fn_b", "def fn_b(): return 2", file_path="pkg/b.py"),
    ]
    graph = _make_graph_for_chunks(chunks)

    # Pre-populate SQLite only (ChromaDB stays empty)
    with MetadataStore(db_path=db_path) as store:
        store.upsert_chunks(chunks)

    fake_vec = _FakeVectorStore()
    fake_embedder = _FakeEmbedder()

    with (
        patch("pygraph.indexing.pipeline.get_settings", return_value=cfg),
        patch("pygraph.indexing.pipeline.VectorStore", return_value=fake_vec),
    ):
        pipeline = IndexingPipeline(embedder=fake_embedder)  # type: ignore[arg-type]
        res = _drive_coro(pipeline.run(graph, chunks, repo_name="test_repo"))

    assert res.chunks_indexed == 2
    assert res.chunks_skipped == 0
    assert set(fake_vec.vectors.keys()) == {c.id for c in chunks}


def test_pipeline_purges_orphan_vectors_in_chromadb(tmp_path: Path):
    """Orphaned vector IDs present in ChromaDB but absent from current chunks must be purged."""
    db_path = str(tmp_path / "meta.db")
    cfg = MagicMock()
    cfg.index.sqlite_path = db_path
    cfg.index.chroma_path = str(tmp_path / "chroma")

    c_curr = _make_chunk("fn_a", "def fn_a(): return 1", file_path="pkg/a.py")
    graph = _make_graph_for_chunks([c_curr])

    fake_vec = _FakeVectorStore()
    fake_vec.vectors["chunk::orphan_legacy_id"] = ([0.1, 0.2, 0.3, 0.4], {}, "old")
    fake_embedder = _FakeEmbedder()

    with (
        patch("pygraph.indexing.pipeline.get_settings", return_value=cfg),
        patch("pygraph.indexing.pipeline.VectorStore", return_value=fake_vec),
    ):
        pipeline = IndexingPipeline(embedder=fake_embedder)  # type: ignore[arg-type]
        res = _drive_coro(pipeline.run(graph, [c_curr], repo_name="test_repo"))

    assert not res.errors
    assert res.chunks_deleted == 1
    assert "chunk::orphan_legacy_id" not in fake_vec.vectors
    assert set(fake_vec.vectors.keys()) == {c_curr.id}
