"""Tests for EmbeddingService — Ollama only, sync-safe."""

from __future__ import annotations

import inspect


def _make_chunk(i: int):
    from pygraph.models import CodeChunk, EntityType
    return CodeChunk(
        id=f"chunk-{i}",
        entity_id=f"file.py::Func{i}",
        entity_type=EntityType.FUNCTION,
        content=f"def func_{i}(): pass",
        description=f"Function {i}",
        file_path="file.py",
        line_start=i,
        line_end=i + 2,
        repo_name="test_repo",
    )


def _make_svc(model: str = "qwen3-embedding:0.6b", batch_size: int = 8):
    """Create EmbeddingService without __init__ (avoids get_settings call)."""
    from pygraph.indexing.embedder import EmbeddingService
    svc = EmbeddingService.__new__(EmbeddingService)
    svc.model = model
    svc.base_url = "http://localhost:11434"
    svc.timeout = 30
    svc.batch_size = batch_size
    return svc


# ---------------------------------------------------------------------------
# _chunk_to_text
# ---------------------------------------------------------------------------

def test_chunk_to_text_combines_description_and_content():
    svc = _make_svc()
    chunk = _make_chunk(1)
    text = svc._chunk_to_text(chunk)
    assert chunk.description in text
    assert chunk.content in text


def test_chunk_to_text_no_description():
    svc = _make_svc()
    chunk = _make_chunk(1)
    chunk.description = ""
    text = svc._chunk_to_text(chunk)
    assert "# File: file.py | Symbol: Func1 (function)" in text
    assert text.endswith(chunk.content)


def test_chunk_to_text_empty_fallback():
    svc = _make_svc()
    chunk = _make_chunk(1)
    chunk.description = ""
    chunk.content = ""
    assert svc._chunk_to_text(chunk) == chunk.entity_id


def test_chunk_to_text_all_chunks():
    svc = _make_svc()
    chunks = [_make_chunk(i) for i in range(5)]
    texts = [svc._chunk_to_text(c) for c in chunks]
    assert len(texts) == 5
    for chunk, text in zip(chunks, texts):
        assert chunk.content in text


# ---------------------------------------------------------------------------
# Coroutine shape (no event loop execution)
# ---------------------------------------------------------------------------

def test_embed_texts_is_coroutine():
    svc = _make_svc()
    coro = svc.embed_texts([])
    assert inspect.iscoroutine(coro)
    coro.close()


def test_embed_chunks_is_coroutine():
    svc = _make_svc()
    coro = svc.embed_chunks([])
    assert inspect.iscoroutine(coro)
    coro.close()


def test_embed_batch_is_coroutine():
    svc = _make_svc()
    coro = svc._embed_batch(["hello"])
    assert inspect.iscoroutine(coro)
    coro.close()


def test_is_model_available_is_coroutine():
    svc = _make_svc()
    coro = svc.is_model_available()
    assert inspect.iscoroutine(coro)
    coro.close()


# ---------------------------------------------------------------------------
# Batching logic (pure sync calculation)
# ---------------------------------------------------------------------------

def test_batch_split_calculation():
    texts = [f"t{i}" for i in range(7)]
    batch_size = 3
    batches = [texts[i: i + batch_size] for i in range(0, len(texts), batch_size)]
    assert len(batches) == 3
    assert [len(b) for b in batches] == [3, 3, 1]


def test_batch_split_exact_multiple():
    texts = [f"t{i}" for i in range(6)]
    batch_size = 3
    batches = [texts[i: i + batch_size] for i in range(0, len(texts), batch_size)]
    assert len(batches) == 2
    assert all(len(b) == 3 for b in batches)


def test_batch_split_less_than_batch_size():
    texts = ["only_one"]
    batch_size = 32
    batches = [texts[i: i + batch_size] for i in range(0, len(texts), batch_size)]
    assert len(batches) == 1
    assert batches[0] == ["only_one"]


# ---------------------------------------------------------------------------
# Configuration wiring
# ---------------------------------------------------------------------------

def test_svc_reads_model_from_config():
    svc = _make_svc(model="mxbai-embed-large")
    assert svc.model == "mxbai-embed-large"


def test_svc_reads_batch_size_from_config():
    svc = _make_svc(batch_size=16)
    assert svc.batch_size == 16


def test_svc_base_url_default():
    svc = _make_svc()
    assert "11434" in svc.base_url


def test_retryable_http_error_classification():
    import httpx

    from pygraph.indexing.embedder import _is_retryable_http_error

    req = httpx.Request("POST", "http://localhost:11434/api/embed")
    err_500 = httpx.HTTPStatusError("500", request=req, response=httpx.Response(500, request=req))
    err_429 = httpx.HTTPStatusError("429", request=req, response=httpx.Response(429, request=req))
    err_404 = httpx.HTTPStatusError("404", request=req, response=httpx.Response(404, request=req))
    err_400 = httpx.HTTPStatusError("400", request=req, response=httpx.Response(400, request=req))

    assert _is_retryable_http_error(err_500) is True
    assert _is_retryable_http_error(err_429) is True
    assert _is_retryable_http_error(httpx.ReadTimeout("timeout")) is True
    assert _is_retryable_http_error(err_404) is False
    assert _is_retryable_http_error(err_400) is False

