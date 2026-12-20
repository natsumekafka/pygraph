"""Indexing pipeline — idempotent chunk embedding, provenance storage, and stale data cleanup."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

from loguru import logger

from pygraph.config import get_settings
from pygraph.graph.schema import KnowledgeGraph
from pygraph.indexing.embedder import EmbeddingService
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.indexing.vector_store import VectorStore
from pygraph.models import CodeChunk


@dataclass
class IndexingResult:
    """Summary of a completed indexing run."""

    repo_name: str
    chunks_indexed: int
    chunks_skipped: int
    duration_seconds: float
    chunks_deleted: int = 0
    errors: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        status = "✅" if not self.errors else f"⚠️  ({len(self.errors)} errors)"
        skip_note = f", {self.chunks_skipped} skipped (unchanged)" if self.chunks_skipped else ""
        del_note = f", {self.chunks_deleted} stale deleted" if self.chunks_deleted else ""
        return (
            f"{status} Indexed {self.chunks_indexed} chunks{skip_note}{del_note} "
            f"for repo={self.repo_name!r} in {self.duration_seconds:.1f}s"
        )


class IndexingPipeline:
    """
    Idempotent indexing pipeline that turns a KnowledgeGraph + CodeChunks into
    synchronized ChromaDB vectors and SQLite metadata.

    Guarantees:
    - Re-indexing unchanged files creates no duplicates and skips re-embedding.
    - Modified files replace stale chunks/vectors (including deleted/renamed symbols).
    - Deleted files and orphaned ChromaDB vectors are cleanly purged.
    - SQLite metadata synchronization runs inside a single atomic transaction.
    - Failed embedding or vector upsert never marks a file as successfully indexed.
    """

    def __init__(
        self,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self._settings = get_settings()
        self._embedder = embedder or EmbeddingService()

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    async def run(
        self,
        graph: KnowledgeGraph,
        chunks: list[CodeChunk],
        repo_name: str,
        *,
        reset: bool = False,
    ) -> IndexingResult:
        """
        Run the full indexing pipeline.

        Args:
            graph: Fully built KnowledgeGraph.
            chunks: CodeChunks produced by GraphBuilder.
            repo_name: Identifier for this repo (used as ChromaDB collection prefix).
            reset: If True, delete existing index for this repo before indexing.
        """
        t_start = time.perf_counter()
        errors: list[str] = []

        # Filter out empty/whitespace-only chunks and deduplicate by chunk ID
        seen_chunk_ids: set[str] = set()
        valid_chunks: list[CodeChunk] = []
        for c in chunks:
            if c.content and c.content.strip() and c.id not in seen_chunk_ids:
                seen_chunk_ids.add(c.id)
                valid_chunks.append(c)

        logger.info(f"=== IndexingPipeline: start (repo={repo_name!r}) ===")
        logger.info(f"  valid_chunks={len(valid_chunks)} (filtered from {len(chunks)})")

        idx_cfg = self._settings.index
        emb_model = getattr(self._embedder, "model", None)
        store = MetadataStore(db_path=idx_cfg.sqlite_path)
        vec = VectorStore(
            repo_name=repo_name,
            path=idx_cfg.chroma_path,
            embedding_model=emb_model if isinstance(emb_model, str) else None,
        )

        try:
            if reset:
                logger.info("  reset=True → clearing existing index")
                with store.transaction():
                    store.delete_chunks_by_repo(repo_name)
                    store.delete_entities_by_repo(repo_name)
                    store.delete_file_hashes_by_repo(repo_name)
                vec.delete_collection()

            # -- 1. Detect changed and deleted files ----------------------------
            current_hashes = _compute_file_hashes(valid_chunks)
            stored_hashes = store.get_indexed_file_hashes(repo_name)
            stored_chunk_hashes = store.get_chunk_hashes_by_repo(repo_name)
            existing_vector_ids: set[str] | None = (
                vec.get_existing_ids()
                if hasattr(vec, "get_existing_ids")
                else None
            )

            deleted_files = set(stored_hashes.keys()) - set(current_hashes.keys())
            changed_files = {
                fp
                for fp, fh in current_hashes.items()
                if stored_hashes.get(fp) != fh
            }

            # Also mark file as changed if any of its chunks is missing from SQLite
            # or missing from ChromaDB (handles SQLite/ChromaDB desync cleanly).
            for c in valid_chunks:
                if c.id not in stored_chunk_hashes or (
                    existing_vector_ids is not None and c.id not in existing_vector_ids
                ):
                    changed_files.add(c.file_path)

            # -- 2. Identify stale SQLite chunks and orphaned ChromaDB vectors --
            affected_files = deleted_files | changed_files
            stale_chunk_ids: set[str] = set()
            if affected_files and not reset:
                old_ids_in_affected = store.get_chunk_ids_by_files(repo_name, affected_files)
                current_ids_in_changed = {
                    c.id for c in valid_chunks if c.file_path in changed_files
                }
                stale_chunk_ids = old_ids_in_affected - current_ids_in_changed

            # Also purge any orphaned vector IDs in ChromaDB no longer present in valid_chunks
            orphan_vector_ids: set[str] = set()
            if existing_vector_ids is not None and not reset:
                orphan_vector_ids = existing_vector_ids - seen_chunk_ids
            all_stale_vector_ids = stale_chunk_ids | orphan_vector_ids

            # Chunks in changed_files whose content_hash changed OR whose vector is missing
            chunks_in_changed_files = [
                c for c in valid_chunks if c.file_path in changed_files
            ]
            chunks_to_embed = [
                c
                for c in chunks_in_changed_files
                if stored_chunk_hashes.get(c.id) != c.content_hash
                or (existing_vector_ids is not None and c.id not in existing_vector_ids)
            ]
            skipped = len(valid_chunks) - len(chunks_to_embed)

            if skipped:
                logger.info(
                    f"  Incremental: {skipped} chunks unchanged (cached), "
                    f"{len(chunks_to_embed)} to embed, {len(all_stale_vector_ids)} stale to delete"
                )

            # -- 3. Embed new/modified chunks -----------------------------------
            vectors: list[list[float]] = []
            embed_ok = True
            if chunks_to_embed:
                logger.info(f"Step 1/3: Embedding {len(chunks_to_embed)} chunks…")
                try:
                    vectors = await self._embedder.embed_chunks(chunks_to_embed)
                    if len(vectors) != len(chunks_to_embed):
                        embed_ok = False
                        msg = (
                            f"Vector count ({len(vectors)}) != chunk count "
                            f"({len(chunks_to_embed)}) — aborting upsert"
                        )
                        logger.error(msg)
                        errors.append(msg)
                except Exception as exc:
                    embed_ok = False
                    msg = f"Embedding failed: {exc}"
                    logger.error(msg)
                    errors.append(msg)
            else:
                logger.info("Step 1/3: No new chunks to embed — skipping")

            # -- 4. Update ChromaDB (delete stale/orphan + upsert new vectors) --
            upsert_ok = False
            if embed_ok:
                try:
                    if all_stale_vector_ids:
                        await vec.delete_ids(list(all_stale_vector_ids))
                    if chunks_to_embed:
                        logger.info(
                            f"Step 2/3: Upserting {len(chunks_to_embed)} vectors into ChromaDB…"
                        )
                        await vec.upsert(
                            ids=[c.id for c in chunks_to_embed],
                            embeddings=vectors,
                            metadatas=[_chunk_metadata(c) for c in chunks_to_embed],
                            documents=[c.content for c in chunks_to_embed],
                        )
                    else:
                        logger.info("Step 2/3: No new vectors — skipping ChromaDB upsert")
                    upsert_ok = True
                except Exception as exc:
                    msg = f"ChromaDB update failed: {exc}"
                    logger.error(msg)
                    errors.append(msg)

            # -- 5. Persist metadata & file hashes atomically in SQLite ---------
            if upsert_ok and not errors:
                logger.info("Step 3/3: Synchronizing metadata in SQLite…")
                try:
                    with store.transaction():
                        if stale_chunk_ids:
                            store.delete_chunks_by_ids(stale_chunk_ids)
                        if deleted_files:
                            store.delete_entities_by_files(repo_name, deleted_files)
                            store.delete_file_hashes(repo_name, deleted_files)
                        if changed_files:
                            store.delete_entities_by_files(repo_name, changed_files)
                            entities_in_changed = [
                                e
                                for e in getattr(graph, "entities", {}).values()
                                if e.file_path in changed_files
                            ]
                            if entities_in_changed:
                                store.upsert_entities(entities_in_changed)
                        if chunks_in_changed_files:
                            store.upsert_chunks(chunks_in_changed_files)
                        if changed_files:
                            changed_hashes = {
                                fp: fh for fp, fh in current_hashes.items() if fp in changed_files
                            }
                            store.upsert_file_hashes(repo_name, changed_hashes)
                except Exception as exc:
                    msg = f"SQLite persist failed: {exc}"
                    logger.error(msg)
                    errors.append(msg)
            else:
                logger.warning(
                    "Step 3/3: Skipping SQLite file-hash commit because previous step failed"
                )
        finally:
            store.close()

        duration = time.perf_counter() - t_start
        result = IndexingResult(
            repo_name=repo_name,
            chunks_indexed=len(chunks_to_embed) if (upsert_ok and not errors) else 0,
            chunks_skipped=skipped,
            chunks_deleted=len(all_stale_vector_ids) if (upsert_ok and not errors) else 0,
            duration_seconds=duration,
            errors=errors,
        )
        logger.info(f"=== IndexingPipeline: done — {result} ===")
        return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _chunk_metadata(chunk: CodeChunk) -> dict:
    """Build the ChromaDB metadata dict for a chunk with full provenance."""
    meta: dict = {
        "entity_id": chunk.entity_id,
        "entity_type": chunk.entity_type.value,
        "file_path": chunk.file_path,
        "start_line": chunk.line_start,
        "end_line": chunk.line_end,
        "repo_name": chunk.repo_name,
        "context": chunk.context,
        "content_hash": chunk.content_hash,
        "symbol_name": chunk.metadata.get("symbol_name", ""),
        "qualified_name": chunk.metadata.get("qualified_name", ""),
    }
    if chunk.cell_index is not None:
        meta["cell_index"] = chunk.cell_index
    return meta


def _compute_file_hashes(chunks: list[CodeChunk]) -> dict[str, str]:
    """
    Compute deterministic per-file content hashes from the extracted chunks.

    Using the sorted chunk content hashes per `file_path` ensures the hash works
    identically whether `file_path` is a repository-relative path, an in-memory
    test fixture, or a Jupyter notebook.
    """
    by_file: dict[str, list[str]] = {}
    for chunk in chunks:
        by_file.setdefault(chunk.file_path, []).append(
            f"{chunk.id}:{chunk.line_start}-{chunk.line_end}:{chunk.content_hash}"
        )

    out: dict[str, str] = {}
    for fp, items in by_file.items():
        joined = "\n".join(sorted(items))
        out[fp] = hashlib.md5(joined.encode("utf-8"), usedforsecurity=False).hexdigest()
    return out
