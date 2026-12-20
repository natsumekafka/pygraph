"""Tests for MetadataStore (SQLite)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from pygraph.models import CodeChunk, EntityType


def _make_chunk(i: int, repo: str = "test_repo") -> CodeChunk:
    return CodeChunk(
        id=f"chunk-{i}",
        entity_id=f"file.py::Func{i}",
        entity_type=EntityType.FUNCTION,
        content=f"def func_{i}(): pass",
        description=f"Function number {i}",
        file_path="file.py",
        line_start=i * 10,
        line_end=i * 10 + 5,
        repo_name=repo,
        context="module file.py",
        metadata={"key": i},
    )


@pytest.fixture
def store():
    """Return a MetadataStore backed by a temp SQLite file."""
    from pygraph.indexing.metadata_store import MetadataStore

    with tempfile.TemporaryDirectory() as tmpdir:
        with MetadataStore(db_path=str(Path(tmpdir) / "meta.db")) as s:
            yield s


# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------

def test_upsert_and_get_chunk(store):
    chunk = _make_chunk(1)
    store.upsert_chunks([chunk])
    fetched = store.get_chunk(chunk.id)

    assert fetched is not None
    assert fetched.id == chunk.id
    assert fetched.entity_id == chunk.entity_id
    assert fetched.entity_type == EntityType.FUNCTION
    assert fetched.content == chunk.content
    assert fetched.description == chunk.description
    assert fetched.file_path == chunk.file_path
    assert fetched.line_start == chunk.line_start
    assert fetched.line_end == chunk.line_end
    assert fetched.repo_name == chunk.repo_name
    assert fetched.context == chunk.context
    assert fetched.metadata == chunk.metadata


def test_get_chunk_not_found(store):
    assert store.get_chunk("nonexistent-id") is None


def test_upsert_multiple_chunks(store):
    chunks = [_make_chunk(i) for i in range(5)]
    store.upsert_chunks(chunks)

    for c in chunks:
        fetched = store.get_chunk(c.id)
        assert fetched is not None
        assert fetched.id == c.id


def test_upsert_is_idempotent(store):
    chunk = _make_chunk(1)
    store.upsert_chunks([chunk])
    store.upsert_chunks([chunk])  # second upsert same id
    assert store.stats()["chunks"] == 1


def test_upsert_replaces_existing(store):
    chunk = _make_chunk(1)
    store.upsert_chunks([chunk])

    updated = _make_chunk(1)
    updated.description = "Updated description"
    store.upsert_chunks([updated])

    fetched = store.get_chunk(chunk.id)
    assert fetched is not None
    assert fetched.description == "Updated description"


def test_get_chunks_by_repo(store):
    repo_a = [_make_chunk(i, repo="repo_a") for i in range(3)]
    repo_b = [_make_chunk(i + 100, repo="repo_b") for i in range(2)]
    store.upsert_chunks(repo_a + repo_b)

    result = store.get_chunks_by_repo("repo_a")
    assert len(result) == 3
    assert all(c.repo_name == "repo_a" for c in result)


def test_delete_chunks_by_repo(store):
    chunks = [_make_chunk(i) for i in range(4)]
    store.upsert_chunks(chunks)
    deleted = store.delete_chunks_by_repo("test_repo")
    assert deleted == 4
    assert store.stats()["chunks"] == 0


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def test_stats_empty(store):
    s = store.stats()
    assert s["chunks"] == 0
    assert s["entities"] == 0


def test_stats_after_inserts(store):
    store.upsert_chunks([_make_chunk(1), _make_chunk(2)])
    s = store.stats()
    assert s["chunks"] == 2


def test_large_in_clause_batching_exceeds_sqlite_999_limit(store):
    """Querying and deleting >1,000 IDs must batch cleanly below SQLITE_MAX_VARIABLE_NUMBER."""
    chunks = [_make_chunk(i) for i in range(1100)]
    store.upsert_chunks(chunks)

    eids = [c.entity_id for c in chunks]
    fetched = store.get_chunks_by_entity_ids("test_repo", eids)
    assert len(fetched) == 1100

    deleted = store.delete_chunks_by_ids([c.id for c in chunks])
    assert deleted == 1100
    assert store.stats()["chunks"] == 0


def test_atomic_transaction_rolls_back_on_error(store):
    store.upsert_chunks([_make_chunk(1)])
    try:
        with store.transaction():
            store.upsert_chunks([_make_chunk(2)])
            raise RuntimeError("Simulated disk error mid-transaction")
    except RuntimeError:
        pass
    # Chunk 2 must have been rolled back; only chunk 1 remains
    assert store.stats()["chunks"] == 1
    assert store.get_chunk("chunk-2") is None
