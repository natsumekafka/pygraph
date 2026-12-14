"""EmbeddingService — Ollama only (local, free)."""

from __future__ import annotations

import httpx
from loguru import logger

from pygraph.config import get_settings
from pygraph.models import CodeChunk


class EmbeddingService:
    """
    Async batch embedding service using local Ollama.

    Model mặc định: ``qwen3-embedding:0.6b`` (1024 dim).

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
        """Embed arbitrary texts in batches. Returns vectors in same order."""
        if not texts:
            return []

        batches = [texts[i: i + self.batch_size] for i in range(0, len(texts), self.batch_size)]

        logger.info(
            f"Embedding {len(texts)} texts — model={self.model!r}, "
            f"batches={len(batches)}, batch_size={self.batch_size}"
        )

        all_vectors: list[list[float]] = []
        for i, batch in enumerate(batches):
            logger.debug(f"  Batch {i + 1}/{len(batches)} ({len(batch)} texts)")
            vectors = await self._embed_batch(batch)
            all_vectors.extend(vectors)

        return all_vectors

    # ------------------------------------------------------------------
    # Ollama embedding call
    # ------------------------------------------------------------------

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Call Ollama /api/embed (batch, Ollama >= 0.1.26).
        Falls back to sequential /api/embeddings for older versions.
        """
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                # Batch API (Ollama >= 0.1.26)
                resp = await client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": texts},
                )
                resp.raise_for_status()
                return resp.json()["embeddings"]

            except (httpx.HTTPStatusError, KeyError):
                # Fallback: sequential /api/embeddings (older Ollama)
                logger.debug("Falling back to sequential /api/embeddings")
                vectors = []
                for text in texts:
                    r = await client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": self.model, "prompt": text},
                    )
                    r.raise_for_status()
                    vectors.append(r.json()["embedding"])
                return vectors

    async def is_model_available(self) -> bool:
        """Check if the embedding model is pulled in Ollama."""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                models = [m["name"] for m in resp.json().get("models", [])]
                return any(self.model in m for m in models)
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
