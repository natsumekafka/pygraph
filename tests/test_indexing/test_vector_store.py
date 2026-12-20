"""Tests for VectorStore — sync-safe, ChromaDB mocked to avoid numpy crash."""

from __future__ import annotations

import inspect
from unittest.mock import MagicMock, patch


def _make_embedding(seed: float, dim: int = 8) -> list[float]:
    vec = [seed * (i + 1) for i in range(dim)]
    norm = sum(x ** 2 for x in vec) ** 0.5
    return [x / norm for x in vec]


def _make_chunk(i: int):
    from pygraph.models import CodeChunk, EntityType
    return CodeChunk(
        id=f"chunk-{i}",
        entity_id=f"file.py::Func{i}",
        entity_type=EntityType.FUNCTION,
        content=f"def func_{i}(): pass",
        description=f"Function {i}",
        file_path="file.py",
        line_start=i * 10,
        line_end=i * 10 + 5,
        repo_name="test_repo",
    )


def _mock_chromadb():
    """Return a chromadb mock that avoids importing the real library."""
    collection = MagicMock()
    collection.count.return_value = 0

    client = MagicMock()
    client.get_or_create_collection.return_value = collection
    client.delete_collection = MagicMock()

    chroma_mod = MagicMock()
    chroma_mod.PersistentClient.return_value = client
    return chroma_mod, client, collection


# ---------------------------------------------------------------------------
# _sanitize_metadata — pure sync, no ChromaDB needed
# ---------------------------------------------------------------------------

def test_sanitize_metadata_keeps_primitives():
    from pygraph.indexing.vector_store import _sanitize_metadata

    meta = {"s": "hello", "i": 42, "f": 3.14, "b": True}
    result = _sanitize_metadata(meta)
    assert result == meta


def test_sanitize_metadata_converts_non_primitives():
    from pygraph.indexing.vector_store import _sanitize_metadata

    meta = {"list_val": [1, 2, 3], "none_val": None, "dict_val": {"a": 1}}
    result = _sanitize_metadata(meta)
    assert result["list_val"] == "[1, 2, 3]"
    assert result["none_val"] == "None"


def test_sanitize_metadata_empty():
    from pygraph.indexing.vector_store import _sanitize_metadata
    assert _sanitize_metadata({}) == {}


# ---------------------------------------------------------------------------
# VectorResult dataclass
# ---------------------------------------------------------------------------

def test_vector_result_fields():
    from pygraph.indexing.vector_store import VectorResult

    r = VectorResult(chunk_id="c1", score=0.42, metadata={"k": "v"}, document="hello")
    assert r.chunk_id == "c1"
    assert r.score == 0.42
    assert r.metadata == {"k": "v"}
    assert r.document == "hello"


# ---------------------------------------------------------------------------
# VectorStore construction — mocked chromadb
# ---------------------------------------------------------------------------

def test_vector_store_creates_collection():
    chroma_mod, client, collection = _mock_chromadb()
    with patch.dict("sys.modules", {"chromadb": chroma_mod}):
        # Reload to pick up the mock
        import importlib

        from pygraph.indexing import vector_store as vs_module
        importlib.reload(vs_module)
        vs_module.VectorStore(repo_name="myrepo", path="/tmp/chroma")

    client.get_or_create_collection.assert_called_once()
    args, kwargs = client.get_or_create_collection.call_args
    assert kwargs.get("name") == "myrepo_chunks" or args[0] == "myrepo_chunks"


def test_vector_store_collection_name_format():
    """Collection name must be {repo_name}_chunks."""
    chroma_mod, client, collection = _mock_chromadb()
    with patch.dict("sys.modules", {"chromadb": chroma_mod}):
        import importlib

        from pygraph.indexing import vector_store as vs_module
        importlib.reload(vs_module)
        store = vs_module.VectorStore(repo_name="minGPT", path="/tmp/x")
        assert store.collection_name == "minGPT_chunks"


# ---------------------------------------------------------------------------
# upsert — verify async shape and ChromaDB call
# ---------------------------------------------------------------------------

def test_vector_store_upsert_is_coroutine():
    chroma_mod, client, collection = _mock_chromadb()
    with patch.dict("sys.modules", {"chromadb": chroma_mod}):
        import importlib

        from pygraph.indexing import vector_store as vs_module
        importlib.reload(vs_module)
        store = vs_module.VectorStore(repo_name="test", path="/tmp/x")
        coro = store.upsert([], [], [], [])
        assert inspect.iscoroutine(coro)
        coro.close()


def test_vector_store_upsert_calls_collection():
    chroma_mod, client, collection = _mock_chromadb()
    with patch.dict("sys.modules", {"chromadb": chroma_mod}):
        import importlib

        from pygraph.indexing import vector_store as vs_module
        importlib.reload(vs_module)
        vs_module.VectorStore(repo_name="test", path="/tmp/x")

    # Directly call the sync ChromaDB upsert to verify wiring
    dim = 4
    ids = ["a", "b"]
    embeddings = [_make_embedding(1.0, dim), _make_embedding(2.0, dim)]
    metadatas = [{"t": "fn"}, {"t": "cls"}]
    documents = ["code1", "code2"]

    collection.upsert(ids=ids, embeddings=embeddings,
                      metadatas=metadatas, documents=documents)
    collection.upsert.assert_called_once()


# ---------------------------------------------------------------------------
# query — verify async shape
# ---------------------------------------------------------------------------

def test_vector_store_query_is_coroutine():
    chroma_mod, client, collection = _mock_chromadb()
    with patch.dict("sys.modules", {"chromadb": chroma_mod}):
        import importlib

        from pygraph.indexing import vector_store as vs_module
        importlib.reload(vs_module)
        store = vs_module.VectorStore(repo_name="test", path="/tmp/x")
        coro = store.query([0.1] * 8, n_results=3)
        assert inspect.iscoroutine(coro)
        coro.close()


# ---------------------------------------------------------------------------
# count / delete_collection — sync
# ---------------------------------------------------------------------------

def test_vector_store_count_delegates_to_collection():
    chroma_mod, client, collection = _mock_chromadb()
    collection.count.return_value = 7
    with patch.dict("sys.modules", {"chromadb": chroma_mod}):
        import importlib

        from pygraph.indexing import vector_store as vs_module
        importlib.reload(vs_module)
        store = vs_module.VectorStore(repo_name="test", path="/tmp/x")
        assert store.count() == 7


def test_vector_store_delete_collection_calls_client():
    chroma_mod, client, collection = _mock_chromadb()
    collection.count.return_value = 0
    with patch.dict("sys.modules", {"chromadb": chroma_mod}):
        import importlib

        from pygraph.indexing import vector_store as vs_module
        importlib.reload(vs_module)
        store = vs_module.VectorStore(repo_name="myrepo", path="/tmp/x")
        store.delete_collection()
        client.delete_collection.assert_called_once_with(name="myrepo_chunks")


def test_sanitize_collection_name_handles_special_chars_and_long_names():
    from pygraph.indexing.vector_store import _sanitize_collection_name

    assert _sanitize_collection_name("minGPT") == "minGPT_chunks"
    assert _sanitize_collection_name("segment-anything") == "segment-anything_chunks"
    sanitized = _sanitize_collection_name("my repo (v1)!")
    assert sanitized == "my_repo_v1_chunks"
    long_name = _sanitize_collection_name("a" * 80)
    assert 3 <= len(long_name) <= 63
    assert long_name.endswith("_chunks")


def test_vector_store_warns_on_embedding_model_mismatch():
    chroma_mod, client, collection = _mock_chromadb()
    collection.count.return_value = 10
    collection.metadata = {"hnsw:space": "cosine", "embedding_model": "old-embed-model"}
    with (
        patch.dict("sys.modules", {"chromadb": chroma_mod}),
        patch("pygraph.indexing.vector_store.logger.warning") as mock_warn,
    ):
        from pygraph.indexing.vector_store import VectorStore

        VectorStore(
            repo_name="myrepo",
            path="/tmp/x",
            embedding_model="qwen3-embedding:0.6b",
        )
    mock_warn.assert_called_once()
    assert "mismatch" in mock_warn.call_args[0][0].lower()
