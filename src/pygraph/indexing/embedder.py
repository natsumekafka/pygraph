"""Asynchronous batch embedding service backed by Ollama."""

from __future__ import annotations

import httpx
from loguru import logger
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from pygraph.config import get_settings
from pygraph.models import CodeChunk


def _is_retryable_http_error(exc: BaseException) -> bool:
    """Retry only on transient transport/timeout errors or HTTP 5xx / 429 responses."""
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500 or exc.response.status_code == 429
    return False


class EmbeddingService:
    """
    Async batch embedding service using Ollama.

    Usage::

        svc = EmbeddingService()
        vectors = await svc.embed_chunks(chunks)
    """

    def __init__(self) -> None:
        cfg = get_settings()
        self.model = cfg.embedding.model
        self.base_url = cfg.ollama.base_url
        self.timeout = cfg.ollama.timeout
        self.batch_size = cfg.embedding.batch_size
        self.dimensions = cfg.embedding.dimensions

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def embed_chunks(self, chunks: list[CodeChunk]) -> list[list[float]]:
        """Embed a list of CodeChunks. Returns vectors parallel to input."""
        if not chunks:
            return []
        texts = [self._chunk_to_text(c) for c in chunks]
        return await self.embed_texts(texts)

    async def embed_query(self, query: str) -> list[float]:
        """
        Embed a single search query.

        For instruction-tuned Qwen3-Embedding models, prepends the official
        code-retrieval task instruction (`Instruct: ...\\nQuery: ...`).
        """
        if not query or not query.strip():
            return []
        formatted = query
        if "qwen3-embedding" in self.model.lower():
            formatted = (
                "Instruct: Given a question about a Python code repository, retrieve "
                "relevant code definitions, functions, classes, or notebook cells\n"
                f"Query: {query}"
            )
        vecs = await self.embed_texts([formatted])
        return vecs[0] if vecs else []

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed arbitrary texts in batches reusing a single HTTP client."""
        if not texts:
            return []

        batches = [texts[i : i + self.batch_size] for i in range(0, len(texts), self.batch_size)]

        logger.info(
            f"Embedding {len(texts)} texts — model={self.model!r}, "
            f"batches={len(batches)}, batch_size={self.batch_size}"
        )

        all_vectors: list[list[float]] = []
        expected_dim = getattr(self, "dimensions", 0)
        dim_warned = False

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for i, batch in enumerate(batches):
                logger.debug(f"  Batch {i + 1}/{len(batches)} ({len(batch)} texts)")
                vectors = await self._embed_batch(batch, client=client)
                if len(vectors) != len(batch):
                    raise ValueError(
                        f"Ollama returned {len(vectors)} embeddings for batch of {len(batch)} texts"
                    )
                for vec in vectors:
                    if not vec:
                        raise ValueError("Ollama returned an empty embedding vector")
                    if expected_dim and not dim_warned and len(vec) != expected_dim:
                        logger.warning(
                            f"Embedding dimensionality mismatch: got {len(vec)}, "
                            f"configured dimensions={expected_dim} (model={self.model!r})"
                        )
                        dim_warned = True
                all_vectors.extend(vectors)

        return all_vectors

    # ------------------------------------------------------------------
    # Ollama embedding call
    # ------------------------------------------------------------------

    @retry(
        retry=retry_if_exception(_is_retryable_http_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    async def _post_batch_embed(
        self, client: httpx.AsyncClient, texts: list[str]
    ) -> list[list[float]]:
        resp = await client.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": texts},
        )
        resp.raise_for_status()
        data = resp.json()
        if "embeddings" not in data:
            raise KeyError("Missing 'embeddings' key in Ollama /api/embed response")
        return data["embeddings"]

    @retry(
        retry=retry_if_exception(_is_retryable_http_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    async def _post_legacy_embed(self, client: httpx.AsyncClient, text: str) -> list[float]:
        resp = await client.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
        )
        resp.raise_for_status()
        return resp.json()["embedding"]

    async def _embed_batch(
        self,
        texts: list[str],
        *,
        client: httpx.AsyncClient | None = None,
    ) -> list[list[float]]:
        """
        Call Ollama `/api/embed` (batch, Ollama >= 0.1.26).
        Falls back to sequential `/api/embeddings` ONLY if `/api/embed` returns HTTP 404.
        """
        if client is not None:
            return await self._embed_batch_with_client(client, texts)
        async with httpx.AsyncClient(timeout=self.timeout) as own_client:
            return await self._embed_batch_with_client(own_client, texts)

    async def _embed_batch_with_client(
        self, client: httpx.AsyncClient, texts: list[str]
    ) -> list[list[float]]:
        try:
            return await self._post_batch_embed(client, texts)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
            # Only fall back to legacy `/api/embeddings` when `/api/embed` endpoint is absent (404)
            logger.debug("Ollama /api/embed returned 404; falling back to /api/embeddings")
            vectors: list[list[float]] = []
            for text in texts:
                vectors.append(await self._post_legacy_embed(client, text))
            return vectors

    async def is_model_available(self) -> bool:
        """Check if the embedding model is pulled in Ollama."""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                models = [m["name"] for m in resp.json().get("models", [])]
                return any(
                    m == self.model or m.startswith(f"{self.model}:") or self.model in m
                    for m in models
                )
        except Exception:
            return False

    async def unload(self) -> None:
        """Release the embedding model from Ollama VRAM (`keep_alive=0`)."""
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                await client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": "", "keep_alive": 0},
                )
            logger.debug(f"Unloaded embedding model {self.model!r} from Ollama VRAM")
        except Exception as exc:
            logger.debug(f"Failed to unload embedding model {self.model!r}: {exc}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _chunk_to_text(self, chunk: CodeChunk) -> str:
        """Combine file/symbol provenance header + docstring + source code for embedding."""
        parts: list[str] = []
        if chunk.description:
            parts.append(chunk.description)
        if chunk.content:
            parts.append(chunk.content)
        if not parts:
            return chunk.entity_id

        qname = chunk.metadata.get("qualified_name") or (
            f"{chunk.context}.{chunk.entity_id.split('::')[-1]}"
            if chunk.context
            else chunk.entity_id.split("::")[-1]
        )
        header = f"# File: {chunk.file_path} | Symbol: {qname} ({chunk.entity_type.value})"
        return "\n\n".join([header, *parts])
