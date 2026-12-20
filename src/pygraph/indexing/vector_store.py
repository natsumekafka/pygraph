"""VectorStore — ChromaDB wrapper for chunk embeddings."""

from __future__ import annotations

import asyncio
import hashlib
import re
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

_CHROMA_BATCH_SIZE = 500
_INVALID_COLL_CHARS_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _sanitize_collection_name(repo_name: str) -> str:
    """Return a ChromaDB-compliant collection name (3..63 chars, `[a-zA-Z0-9._-]`).

    Preserves clean repository names directly as `{repo_name}_chunks`.
    """
    cleaned = _INVALID_COLL_CHARS_RE.sub("_", repo_name.strip()).strip("._-")
    if not cleaned:
        cleaned = "repo"
    candidate = f"{cleaned}_chunks"
    if len(candidate) > 63:
        digest = hashlib.md5(repo_name.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
        prefix = cleaned[: 63 - len(f"_{digest}_chunks")].rstrip("._-")
        candidate = f"{prefix}_{digest}_chunks"
    if len(candidate) < 3:
        candidate = f"r_{candidate}"
    return candidate


@dataclass
class VectorResult:
    """A single result from a vector similarity query."""

    chunk_id: str
    score: float          # Distance score (lower = more similar for ChromaDB cosine space)
    metadata: dict[str, Any]
    document: str         # The original text that was stored


class VectorStore:
    """
    Persistent ChromaDB vector store for code chunk embeddings.

    Each repo gets its own collection: ``{repo_name}_chunks``.
    """

    def __init__(
        self,
        repo_name: str,
        path: str = "./data/chroma",
        *,
        embedding_model: str | None = None,
    ) -> None:
        import chromadb  # type: ignore

        self.repo_name = repo_name
        self._path = Path(path)
        self.embedding_model = embedding_model or ""
        self.collection_name = _sanitize_collection_name(repo_name)
        self._client = chromadb.PersistentClient(path=path)

        coll_meta: dict[str, Any] = {"hnsw:space": "cosine"}
        if self.embedding_model:
            coll_meta["embedding_model"] = self.embedding_model

        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata=coll_meta,
        )

        # Warn if an existing non-empty collection was indexed with a different embedding model
        existing_meta = getattr(self._collection, "metadata", None)
        if (
            self.embedding_model
            and isinstance(existing_meta, dict)
            and existing_meta.get("embedding_model")
            and existing_meta.get("embedding_model") != self.embedding_model
            and self._collection.count() > 0
        ):
            logger.warning(
                f"Embedding model mismatch for ChromaDB collection {self.collection_name!r}: "
                f"indexed with {existing_meta.get('embedding_model')!r}, "
                f"current config is {self.embedding_model!r}. "
                f"Run `uv run pygraph index repos/{repo_name} --reset` to avoid mixing vector spaces."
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
        metadatas: list[dict[str, Any]],
        documents: list[str],
    ) -> None:
        """
        Insert or update embeddings in bounded batches.

        All four lists must have the same length.
        ChromaDB upsert is idempotent — safe to call multiple times.
        """
        if not ids:
            return

        sanitized: list[dict[str, Any]] = [_sanitize_metadata(m) for m in metadatas]

        for start in range(0, len(ids), _CHROMA_BATCH_SIZE):
            end = start + _CHROMA_BATCH_SIZE
            emb_arg: Any = embeddings[start:end]
            meta_arg: Any = sanitized[start:end]
            await asyncio.to_thread(
                self._collection.upsert,
                ids=ids[start:end],
                embeddings=emb_arg,
                metadatas=meta_arg,
                documents=documents[start:end],
            )
        logger.debug(f"Upserted {len(ids)} vectors into {self.collection_name!r}")

    async def delete_ids(self, ids: list[str]) -> None:
        """Delete specific chunk vectors by ID in bounded batches."""
        if not ids:
            return
        id_list = list(ids)
        for start in range(0, len(id_list), _CHROMA_BATCH_SIZE):
            batch = id_list[start : start + _CHROMA_BATCH_SIZE]
            await asyncio.to_thread(self._collection.delete, ids=batch)
        logger.debug(f"Deleted {len(id_list)} stale vectors from {self.collection_name!r}")

    def delete_collection(self) -> None:
        """Drop the entire collection and clean up orphaned HNSW segment directories."""
        self._client.delete_collection(name=self.collection_name)
        logger.info(f"Deleted ChromaDB collection {self.collection_name!r}")
        coll_meta: dict[str, Any] = {"hnsw:space": "cosine"}
        if self.embedding_model:
            coll_meta["embedding_model"] = self.embedding_model
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata=coll_meta,
        )
        _cleanup_orphan_segments(self._path)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def query(
        self,
        embedding: list[float],
        n_results: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[VectorResult]:
        """Find the *n_results* most similar chunks to *embedding*."""
        total = self._collection.count()
        if total == 0:
            return []

        kwargs: dict[str, Any] = {
            "query_embeddings": [embedding],
            "n_results": min(n_results, total),
            # Omit raw embeddings to avoid transferring unused 1024-d float arrays
            "include": ["metadatas", "documents", "distances"],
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
        """Convenience: embed *text* with query instruction formatting then search."""
        from pygraph.indexing.embedder import EmbeddingService

        svc = embedder if isinstance(embedder, EmbeddingService) else EmbeddingService()
        query_vec = await svc.embed_query(text)
        if not query_vec:
            return []
        return await self.query(query_vec, n_results=n_results)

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


def _sanitize_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """
    ChromaDB only accepts str | int | float | bool values.
    Convert everything else to string.
    """
    out: dict[str, Any] = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            out[k] = v
        else:
            out[k] = str(v)
    return out
