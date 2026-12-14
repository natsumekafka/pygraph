"""VectorStore — ChromaDB wrapper for chunk embeddings."""

from __future__ import annotations

import asyncio
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger


@dataclass
class VectorResult:
    """A single result from a vector similarity query."""

    chunk_id: str
    score: float          # Distance score (lower = more similar for ChromaDB cosine space)
    metadata: dict
    document: str         # The original text that was embedded


class VectorStore:
    """
    Persistent ChromaDB vector store for code chunk embeddings.

    Each repo gets its own collection: ``{repo_name}_chunks``.
    """

    def __init__(self, repo_name: str, path: str = "./data/chroma") -> None:
        import chromadb  # type: ignore

        self.repo_name = repo_name
        self._path = Path(path)
        self.collection_name = f"{repo_name}_chunks"
        self._client = chromadb.PersistentClient(path=path)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.debug(
            f"VectorStore ready: collection={self.collection_name!r}, "
            f"existing_count={self._collection.count()}"
        )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    async def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
        documents: list[str],
    ) -> None:
        """
        Insert or update embeddings in bulk.

        All four lists must have the same length.
        ChromaDB upsert is idempotent — safe to call multiple times.
        """
        if not ids:
            return

        sanitized: Any = [_sanitize_metadata(m) for m in metadatas]
        emb_arg: Any = embeddings

        await asyncio.to_thread(
            self._collection.upsert,
            ids=ids,
            embeddings=emb_arg,
            metadatas=sanitized,
            documents=documents,
        )
        logger.debug(f"Upserted {len(ids)} vectors into {self.collection_name!r}")

    async def delete_ids(self, ids: list[str]) -> None:
        """Delete specific chunk vectors by ID from the ChromaDB collection."""
        if not ids:
            return
        await asyncio.to_thread(self._collection.delete, ids=list(ids))
        logger.debug(f"Deleted {len(ids)} stale vectors from {self.collection_name!r}")

    def delete_collection(self) -> None:
        """Drop the entire collection and clean up orphaned HNSW segment directories."""
        self._client.delete_collection(name=self.collection_name)
        logger.info(f"Deleted ChromaDB collection {self.collection_name!r}")
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        _cleanup_orphan_segments(self._path)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def query(
        self,
        embedding: list[float],
        n_results: int = 10,
        where: dict | None = None,
    ) -> list[VectorResult]:
        """Find the *n_results* most similar chunks to *embedding*."""
        total = self._collection.count()
        if total == 0:
            return []

        kwargs: dict = {
            "query_embeddings": [embedding],
            "n_results": min(n_results, total),
            "include": ["embeddings", "metadatas", "documents", "distances"],
        }
        if where:
            kwargs["where"] = where

        result = await asyncio.to_thread(self._collection.query, **kwargs)

        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]

        return [
            VectorResult(
                chunk_id=cid,
                score=float(dist),
                metadata=dict(meta) if meta else {},
                document=doc or "",
            )
            for cid, dist, meta, doc in zip(ids, distances, metas, docs)
        ]

    async def query_by_text(
        self,
        text: str,
        embedder: EmbeddingService,  # type: ignore[name-defined]  # noqa: F821
        n_results: int = 10,
    ) -> list[VectorResult]:
        """Convenience: embed *text* then query."""
        from pygraph.indexing.embedder import EmbeddingService

        svc = embedder if isinstance(embedder, EmbeddingService) else EmbeddingService()
        vectors = await svc.embed_texts([text])
        return await self.query(vectors[0], n_results=n_results)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Return number of vectors in the collection."""
        return self._collection.count()

    def get_existing_ids(self) -> set[str]:
        """Return the set of chunk IDs currently stored in ChromaDB."""
        if self._collection.count() == 0:
            return set()
        result = self._collection.get(include=[])
        return set(result.get("ids") or [])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cleanup_orphan_segments(chroma_dir: Path) -> int:
    """
    Remove orphaned HNSW segment directories left behind on Windows after `delete_collection`.

    Checks `chroma.sqlite3` for all active segment IDs and removes any segment
    subdirectory in `chroma_dir` that is no longer referenced in `segments`.
    """
    sqlite_file = chroma_dir / "chroma.sqlite3"
    if not sqlite_file.exists():
        return 0

    try:
        with sqlite3.connect(str(sqlite_file)) as con:
            rows = con.execute("SELECT id FROM segments").fetchall()
            active_ids = {str(r[0]) for r in rows}
    except Exception as exc:
        logger.debug(f"Skipping orphan segment cleanup: {exc}")
        return 0

    removed = 0
    for child in chroma_dir.iterdir():
        if not child.is_dir():
            continue
        if child.name not in active_ids:
            shutil.rmtree(child, ignore_errors=True)
            if not child.exists():
                removed += 1
                logger.info(f"Removed orphaned ChromaDB segment folder: {child.name}")
    return removed


def _sanitize_metadata(meta: dict) -> dict:
    """
    ChromaDB only accepts str | int | float | bool values.
    Convert everything else to string.
    """
    out: dict = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            out[k] = v
        else:
            out[k] = str(v)
    return out
