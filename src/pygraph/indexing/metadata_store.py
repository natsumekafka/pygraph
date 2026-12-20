"""MetadataStore — SQLite-backed store for CodeChunk and Entity metadata."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

from pygraph.models import CodeChunk, Entity, EntityType

_SQLITE_IN_BATCH_SIZE = 500

_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS chunks (
    id              TEXT PRIMARY KEY,
    entity_id       TEXT NOT NULL,
    file_path       TEXT NOT NULL,
    start_line      INTEGER NOT NULL,
    end_line        INTEGER NOT NULL,
    entity_type     TEXT NOT NULL,
    content         TEXT NOT NULL,
    description     TEXT NOT NULL DEFAULT '',
    context         TEXT NOT NULL DEFAULT '',
    repo_name       TEXT NOT NULL,
    metadata_json   TEXT NOT NULL DEFAULT '{}',
    file_hash       TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS indexed_files (
    file_path       TEXT NOT NULL,
    repo_name       TEXT NOT NULL,
    file_hash       TEXT NOT NULL,
    indexed_at      TEXT NOT NULL,
    PRIMARY KEY (repo_name, file_path)
);

CREATE TABLE IF NOT EXISTS entities (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    entity_type     TEXT NOT NULL,
    file_path       TEXT NOT NULL,
    line_start      INTEGER NOT NULL DEFAULT 0,
    line_end        INTEGER NOT NULL DEFAULT 0,
    docstring       TEXT NOT NULL DEFAULT '',
    source_code     TEXT NOT NULL DEFAULT '',
    repo_name       TEXT NOT NULL DEFAULT '',
    metadata_json   TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_entity_id  ON chunks  (entity_id);
CREATE INDEX IF NOT EXISTS idx_chunks_repo_name  ON chunks  (repo_name);
CREATE INDEX IF NOT EXISTS idx_chunks_file_path  ON chunks  (repo_name, file_path);
CREATE INDEX IF NOT EXISTS idx_entities_repo     ON entities(repo_name);
CREATE INDEX IF NOT EXISTS idx_entities_file     ON entities(repo_name, file_path);
"""


def _chunked[T](items: Sequence[T], size: int = _SQLITE_IN_BATCH_SIZE) -> Iterator[Sequence[T]]:
    """Yield slices of *items* sized safely below SQLite's variable limit (999)."""
    for start in range(0, len(items), size):
        yield items[start : start + size]


class MetadataStore:
    """
    Thin SQLite wrapper for storing chunk and entity metadata.

    All methods are **synchronous**; call from async code via ``asyncio.to_thread`` if needed.
    """

    def __init__(self, db_path: str = "./data/metadata.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._in_transaction = False
        self._init_schema()
        logger.debug(f"MetadataStore initialised at {self.db_path}")

    # ------------------------------------------------------------------
    # Schema & Transaction control
    # ------------------------------------------------------------------

    def _init_schema(self) -> None:
        try:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.OperationalError:
            pass
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def _maybe_commit(self) -> None:
        if not self._in_transaction:
            self._conn.commit()

    @contextmanager
    def transaction(self) -> Iterator[MetadataStore]:
        """Group multiple write calls into a single atomic SQLite transaction."""
        if self._in_transaction:
            yield self
            return
        self._in_transaction = True
        try:
            self._conn.execute("BEGIN")
            yield self
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        finally:
            self._in_transaction = False

    # ------------------------------------------------------------------
    # Chunks
    # ------------------------------------------------------------------

    def upsert_chunks(self, chunks: list[CodeChunk]) -> None:
        """Insert or replace a batch of CodeChunks."""
        if not chunks:
            return
        now = _now()
        rows = [
            (
                c.id,
                c.entity_id,
                c.file_path,
                c.line_start,
                c.line_end,
                c.entity_type.value,
                c.content,
                c.description,
                c.context,
                c.repo_name,
                json.dumps(c.metadata),
                c.content_hash,
                now,
            )
            for c in chunks
        ]
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO chunks
                (id, entity_id, file_path, start_line, end_line, entity_type,
                 content, description, context, repo_name, metadata_json, file_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._maybe_commit()
        logger.debug(f"Upserted {len(chunks)} chunks into SQLite")

    def get_chunk(self, chunk_id: str) -> CodeChunk | None:
        """Retrieve a single CodeChunk by ID, or None if not found."""
        row = self._conn.execute(
            "SELECT * FROM chunks WHERE id = ?", (chunk_id,)
        ).fetchone()
        return _row_to_chunk(row) if row else None

    def get_chunks_by_repo(self, repo_name: str) -> list[CodeChunk]:
        """Return all chunks for a given repo."""
        rows = self._conn.execute(
            "SELECT * FROM chunks WHERE repo_name = ? ORDER BY file_path, start_line, id",
            (repo_name,),
        ).fetchall()
        return [_row_to_chunk(r) for r in rows]

    def get_chunks_by_entity_ids(
        self, repo_name: str, entity_ids: list[str] | set[str]
    ) -> list[CodeChunk]:
        """Return all chunks associated with any of *entity_ids* in *repo_name*."""
        if not entity_ids:
            return []
        eid_list = list(dict.fromkeys(entity_ids))
        chunks: list[CodeChunk] = []
        for batch in _chunked(eid_list):
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT * FROM chunks WHERE repo_name = ? AND entity_id IN ({placeholders})",
                [repo_name, *batch],
            ).fetchall()
            chunks.extend(_row_to_chunk(r) for r in rows)
        chunks.sort(key=lambda c: (c.file_path, c.line_start, c.id))
        return chunks

    def get_chunk_ids_by_files(self, repo_name: str, file_paths: set[str]) -> set[str]:
        """Return chunk IDs belonging to *file_paths* in *repo_name*."""
        if not file_paths:
            return set()
        fp_list = list(file_paths)
        out: set[str] = set()
        for batch in _chunked(fp_list):
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT id FROM chunks WHERE repo_name = ? AND file_path IN ({placeholders})",
                [repo_name, *batch],
            ).fetchall()
            out.update(r["id"] for r in rows)
        return out

    def get_chunk_hashes_by_repo(self, repo_name: str) -> dict[str, str]:
        """Return ``{chunk_id: content_hash}`` for all chunks in *repo_name*."""
        rows = self._conn.execute(
            "SELECT id, file_hash FROM chunks WHERE repo_name = ?",
            (repo_name,),
        ).fetchall()
        return {r["id"]: r["file_hash"] for r in rows}

    def delete_chunks_by_ids(self, chunk_ids: list[str] | set[str]) -> int:
        """Delete specific chunks by ID in safe SQLite batches. Returns deleted row count."""
        if not chunk_ids:
            return 0
        id_list = list(chunk_ids)
        total_deleted = 0
        for batch in _chunked(id_list):
            placeholders = ",".join("?" for _ in batch)
            cur = self._conn.execute(
                f"DELETE FROM chunks WHERE id IN ({placeholders})",
                list(batch),
            )
            total_deleted += cur.rowcount
        self._maybe_commit()
        return total_deleted

    def delete_chunks_by_repo(self, repo_name: str) -> int:
        """Delete all chunks for a repo. Returns number of deleted rows."""
        cur = self._conn.execute(
            "DELETE FROM chunks WHERE repo_name = ?", (repo_name,)
        )
        self._maybe_commit()
        logger.info(f"Deleted {cur.rowcount} chunks for repo={repo_name!r}")
        return cur.rowcount

    # ------------------------------------------------------------------
    # Entities
    # ------------------------------------------------------------------

    def upsert_entities(self, entities: list[Entity]) -> None:
        """Insert or replace a batch of Entities."""
        if not entities:
            return
        now = _now()
        rows = []
        for e in entities:
            meta = dict(e.metadata)
            if e.qualified_name:
                meta["qualified_name"] = e.qualified_name
            if e.cell_index is not None:
                meta["cell_index"] = e.cell_index
            rows.append(
                (
                    e.id,
                    e.name,
                    e.entity_type.value,
                    e.file_path,
                    e.line_start,
                    e.line_end,
                    e.docstring,
                    "",  # Avoid duplicating full chunk source_code in write-only entities table
                    e.repo_name,
                    json.dumps(meta),
                    now,
                )
            )
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO entities
                (id, name, entity_type, file_path, line_start, line_end,
                 docstring, source_code, repo_name, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._maybe_commit()

    def delete_entities_by_files(self, repo_name: str, file_paths: set[str]) -> int:
        """Delete entities belonging to *file_paths* in *repo_name*."""
        if not file_paths:
            return 0
        fp_list = list(file_paths)
        total_deleted = 0
        for batch in _chunked(fp_list):
            placeholders = ",".join("?" for _ in batch)
            cur = self._conn.execute(
                f"DELETE FROM entities WHERE repo_name = ? AND file_path IN ({placeholders})",
                [repo_name, *batch],
            )
            total_deleted += cur.rowcount
        self._maybe_commit()
        return total_deleted

    def delete_entities_by_repo(self, repo_name: str) -> int:
        """Delete all entities for a repo."""
        cur = self._conn.execute(
            "DELETE FROM entities WHERE repo_name = ?", (repo_name,)
        )
        self._maybe_commit()
        return cur.rowcount

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, int]:
        """Return row counts for each table."""
        counts = {}
        for table in ("chunks", "entities"):
            row = self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            counts[table] = row[0] if row else 0
        return counts

    # ------------------------------------------------------------------
    # File hash tracking (incremental indexing)
    # ------------------------------------------------------------------

    def get_indexed_file_hashes(self, repo_name: str) -> dict[str, str]:
        """Return {file_path: file_hash} for all indexed files in a repo."""
        rows = self._conn.execute(
            "SELECT file_path, file_hash FROM indexed_files WHERE repo_name = ?",
            (repo_name,),
        ).fetchall()
        return {r["file_path"]: r["file_hash"] for r in rows}

    def upsert_file_hashes(self, repo_name: str, file_hashes: dict[str, str]) -> None:
        """Save file hash records so next run can skip unchanged files."""
        if not file_hashes:
            return
        now = _now()
        rows = [(fp, repo_name, fh, now) for fp, fh in file_hashes.items()]
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO indexed_files (file_path, repo_name, file_hash, indexed_at)
            VALUES (?, ?, ?, ?)
            """,
            rows,
        )
        self._maybe_commit()

    def delete_file_hashes(self, repo_name: str, file_paths: set[str]) -> int:
        """Delete file hash records for specific deleted files in a repo."""
        if not file_paths:
            return 0
        fp_list = list(file_paths)
        total_deleted = 0
        for batch in _chunked(fp_list):
            placeholders = ",".join("?" for _ in batch)
            cur = self._conn.execute(
                f"DELETE FROM indexed_files WHERE repo_name = ? AND file_path IN ({placeholders})",
                [repo_name, *batch],
            )
            total_deleted += cur.rowcount
        self._maybe_commit()
        return total_deleted

    def delete_file_hashes_by_repo(self, repo_name: str) -> None:
        """Clear file hash records for a repo (used on reset)."""
        self._conn.execute("DELETE FROM indexed_files WHERE repo_name = ?", (repo_name,))
        self._maybe_commit()

    def get_indexed_chunk_ids(self, repo_name: str) -> set[str]:
        """Return set of chunk IDs already indexed for a repo."""
        rows = self._conn.execute(
            "SELECT id FROM chunks WHERE repo_name = ?", (repo_name,)
        ).fetchall()
        return {r["id"] for r in rows}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> MetadataStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _row_to_chunk(row: sqlite3.Row) -> CodeChunk:
    meta = json.loads(row["metadata_json"])
    raw_cell = meta.get("cell_index")
    cell_index = raw_cell if isinstance(raw_cell, int) and not isinstance(raw_cell, bool) else None
    return CodeChunk(
        id=row["id"],
        entity_id=row["entity_id"],
        entity_type=EntityType(row["entity_type"]),
        content=row["content"],
        description=row["description"],
        file_path=row["file_path"],
        line_start=row["start_line"],
        line_end=row["end_line"],
        repo_name=row["repo_name"],
        context=row["context"],
        cell_index=cell_index,
        entity_ids=meta.get("entity_ids", [row["entity_id"]]),
        content_hash=row["file_hash"] or "",
        metadata=meta,
    )
