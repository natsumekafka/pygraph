"""Repository cloning, cache discovery, and async SSE indexing job manager."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import stat
import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from pygraph.config import get_settings
from pygraph.graph.builder import GraphBuilder
from pygraph.graph.schema import KnowledgeGraph
from pygraph.graph.storage import (
    CacheSchemaMismatchError,
    graph_cache_path,
    load_graph_cache,
    save_graph_cache,
)
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.indexing.pipeline import IndexingPipeline
from pygraph.indexing.vector_store import VectorStore, _cleanup_orphan_segments
from pygraph.models import CodeChunk

_GITHUB_URL_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/"
    r"(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+?)(?:\.git)?/?$"
)
_SAFE_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
PROTECTED_BENCHMARK_REPOS = frozenset({"dinov3", "CogVideo", "alphafold3", "dspy"})


def _rmtree_force(path: Path) -> None:
    """Remove a directory tree on Windows even when `.git/objects` contains read-only files."""
    if not path.exists():
        return

    def _on_exc(func: Callable[[str], Any], p: str, _exc: BaseException) -> None:
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
            func(p)
        except OSError:
            pass

    shutil.rmtree(path, onexc=_on_exc)


def parse_github_url(url: str) -> tuple[str, str, str]:
    """Validate and normalize a GitHub repository URL.

    Returns ``(canonical_clone_url, owner, repo_name)``.
    Raises ``ValueError`` for invalid or unsupported URLs.
    """
    cleaned = url.strip()
    m = _GITHUB_URL_RE.match(cleaned)
    if not m:
        raise ValueError(
            "Invalid GitHub URL. Expected format: https://github.com/<owner>/<repo>"
        )
    owner = m.group("owner")
    repo = m.group("repo")
    if repo in (".", "..") or owner in (".", ".."):
        raise ValueError("Invalid repository owner or name.")
    canonical = f"https://github.com/{owner}/{repo}.git"
    return canonical, owner, repo


def validate_repo_name(repo_name: str) -> str:
    """Validate a local repository name key to prevent path traversal."""
    name = repo_name.strip()
    if not name or name in (".", "..") or ".." in name or not _SAFE_REPO_NAME_RE.match(name):
        raise ValueError(f"Invalid repository name: {repo_name!r}")
    return name


@dataclass
class RepoSummary:
    """Metadata summary for an indexed or cached repository."""

    repo_name: str
    entities: int
    edges: int
    chunks: int
    vectors: int
    has_graph: bool
    is_indexed: bool
    source_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_name": self.repo_name,
            "entities": self.entities,
            "edges": self.edges,
            "chunks": self.chunks,
            "vectors": self.vectors,
            "has_graph": self.has_graph,
            "is_indexed": self.is_indexed,
            "source_path": self.source_path,
        }


@dataclass
class IndexingJob:
    """Live state of a background clone + parse + embed job."""

    job_id: str
    github_url: str
    repo_name: str
    status: str = "queued"  # queued | cloning | parsing | graph_ready | embedding | done | error
    progress: int = 0
    message: str = "Queued"
    graph_ready: bool = False
    is_indexed: bool = False
    entities: int = 0
    edges: int = 0
    chunks: int = 0
    error: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    _notify: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    def push_event(
        self,
        *,
        status: str,
        progress: int,
        message: str,
        graph_ready: bool | None = None,
        is_indexed: bool | None = None,
        entities: int | None = None,
        edges: int | None = None,
        chunks: int | None = None,
        error: str = "",
    ) -> None:
        self.status = status
        self.progress = progress
        self.message = message
        if graph_ready is not None:
            self.graph_ready = graph_ready
        if is_indexed is not None:
            self.is_indexed = is_indexed
        if entities is not None:
            self.entities = entities
        if edges is not None:
            self.edges = edges
        if chunks is not None:
            self.chunks = chunks
        if error:
            self.error = error
        if status in ("done", "error"):
            self.finished_at = time.time()

        payload = self.to_dict()
        self.events.append(payload)
        self._notify.set()
        self._notify = asyncio.Event()

    def to_dict(self) -> dict[str, Any]:
        elapsed = (self.finished_at or time.time()) - self.started_at
        return {
            "job_id": self.job_id,
            "github_url": self.github_url,
            "repo_name": self.repo_name,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "graph_ready": self.graph_ready,
            "is_indexed": self.is_indexed,
            "entities": self.entities,
            "edges": self.edges,
            "chunks": self.chunks,
            "error": self.error,
            "elapsed_s": round(elapsed, 1),
        }


class RepoManager:
    """Manages cached KnowledgeGraphs, repo discovery, and live GitHub indexing jobs."""

    def __init__(self) -> None:
        self._graph_cache: dict[str, tuple[KnowledgeGraph, list[CodeChunk]]] = {}
        self._jobs: dict[str, IndexingJob] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._summary_cache: dict[str, RepoSummary] = {}

    def invalidate_repo(self, repo_name: str) -> None:
        self._graph_cache.pop(repo_name, None)
        self._summary_cache.pop(repo_name, None)

    def delete_repo(self, repo_name: str, *, delete_source: bool = True) -> dict[str, Any]:
        """Remove a repository's graph cache, SQLite metadata, ChromaDB vectors, and cloned files."""
        safe_name = validate_repo_name(repo_name)
        if safe_name in PROTECTED_BENCHMARK_REPOS:
            raise PermissionError(
                f"Repository '{safe_name}' is a protected benchmark repository and cannot be deleted."
            )
        cfg = get_settings()

        cache_file = graph_cache_path(safe_name)
        repo_dir = cfg.repos_dir / safe_name
        existed = cache_file.exists() or safe_name in self._graph_cache or repo_dir.exists()
        if not existed:
            raise FileNotFoundError(f"Repository not found: {safe_name}")

        self.invalidate_repo(safe_name)

        # 1. Remove graph pickle cache
        cache_removed = False
        if cache_file.exists():
            cache_file.unlink(missing_ok=True)
            cache_removed = True

        # 2. Remove SQLite chunks, entities, and file hashes
        chunks_deleted = 0
        entities_deleted = 0
        with MetadataStore(db_path=cfg.index.sqlite_path) as store:
            chunks_deleted = store.delete_chunks_by_repo(safe_name)
            entities_deleted = store.delete_entities_by_repo(safe_name)
            store.delete_file_hashes_by_repo(safe_name)

        # 3. Drop ChromaDB vector collection cleanly
        vectors_removed = False
        try:
            vec = VectorStore(
                repo_name=safe_name,
                path=cfg.index.chroma_path,
                embedding_model=cfg.embedding.model,
            )
            vec._client.delete_collection(name=vec.collection_name)
            _cleanup_orphan_segments(Path(cfg.index.chroma_path))
            vectors_removed = True
        except Exception as exc:
            logger.debug(f"ChromaDB collection cleanup skipped for {safe_name!r}: {exc}")

        # 4. Remove cloned source folder (only if strictly inside cfg.repos_dir)
        source_removed = False
        if delete_source and repo_dir.exists():
            try:
                resolved_root = cfg.repos_dir.resolve()
                resolved_target = repo_dir.resolve()
                if resolved_target.parent == resolved_root:
                    _rmtree_force(resolved_target)
                    source_removed = not resolved_target.exists()
            except Exception as exc:
                logger.warning(f"Could not delete source folder for {safe_name!r}: {exc}")

        logger.info(
            f"Deleted repo={safe_name!r} (cache={cache_removed}, chunks={chunks_deleted}, "
            f"entities={entities_deleted}, vectors={vectors_removed}, source={source_removed})"
        )
        return {
            "repo_name": safe_name,
            "deleted": True,
            "cache_removed": cache_removed,
            "chunks_deleted": chunks_deleted,
            "entities_deleted": entities_deleted,
            "vectors_removed": vectors_removed,
            "source_removed": source_removed,
        }

    def get_graph_and_chunks(self, repo_name: str) -> tuple[KnowledgeGraph, list[CodeChunk]]:
        """Load and cache ``(KnowledgeGraph, chunks)`` in memory for fast requests."""
        safe_name = validate_repo_name(repo_name)
        if safe_name in self._graph_cache:
            return self._graph_cache[safe_name]
        graph, chunks = load_graph_cache(safe_name)
        self._graph_cache[safe_name] = (graph, chunks)
        return graph, chunks

    def list_repos(self) -> list[RepoSummary]:
        """Discover all cached/indexed repositories under ``data/cache/``."""
        cfg = get_settings()
        cache_dir = cfg.data_dir / "cache"
        if not cache_dir.exists():
            return []

        summaries: list[RepoSummary] = []
        for pkl_file in sorted(cache_dir.glob("graph_*.pkl")):
            repo_name = pkl_file.stem.removeprefix("graph_")
            if not repo_name:
                continue
            if repo_name in self._summary_cache:
                summaries.append(self._summary_cache[repo_name])
                continue
            try:
                graph, chunks = self.get_graph_and_chunks(repo_name)
                vec = VectorStore(
                    repo_name=repo_name,
                    path=cfg.index.chroma_path,
                    embedding_model=cfg.embedding.model,
                )
                vec_count = vec.count()
                src_dir = cfg.repos_dir / repo_name
                summary = RepoSummary(
                    repo_name=repo_name,
                    entities=len(graph.entities),
                    edges=graph.nx_graph.number_of_edges(),
                    chunks=len(chunks),
                    vectors=vec_count,
                    has_graph=True,
                    is_indexed=vec_count > 0,
                    source_path=str(src_dir) if src_dir.exists() else "",
                )
                self._summary_cache[repo_name] = summary
                summaries.append(summary)
            except (CacheSchemaMismatchError, Exception) as exc:
                logger.warning(f"Skipping cached repo {repo_name!r}: {exc}")

        # Show flagship benchmark repos first, then alphabetically
        priority = {"dinov3": 0, "CogVideo": 1, "alphafold3": 2, "dspy": 3}
        summaries.sort(key=lambda s: (priority.get(s.repo_name, 99), s.repo_name.lower()))
        return summaries

    def get_job(self, job_id: str) -> IndexingJob | None:
        return self._jobs.get(job_id)

    def start_github_index_job(
        self,
        github_url: str,
        *,
        reset: bool = False,
        custom_name: str | None = None,
    ) -> IndexingJob:
        """Validate *github_url* and launch an async background clone + parse + embed job."""
        canonical_url, _owner, default_name = parse_github_url(github_url)
        repo_name = validate_repo_name(custom_name or default_name)

        job_id = uuid.uuid4().hex[:12]
        job = IndexingJob(
            job_id=job_id,
            github_url=canonical_url,
            repo_name=repo_name,
        )
        job.push_event(status="queued", progress=2, message=f"Queued indexing for {repo_name}")
        self._jobs[job_id] = job

        task = asyncio.create_task(self._run_index_job(job, reset=reset))
        self._tasks[job_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(job_id, None))
        return job

    async def _run_index_job(self, job: IndexingJob, *, reset: bool) -> None:
        cfg = get_settings()
        repo_dir = cfg.repos_dir / job.repo_name
        cfg.repos_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Step 1: Clone repository (shallow --depth 1)
            has_python_sources = repo_dir.exists() and (
                any(repo_dir.rglob("*.py")) or any(repo_dir.rglob("*.ipynb"))
            )
            if repo_dir.exists() and (reset or not has_python_sources):
                job.push_event(
                    status="cloning",
                    progress=8,
                    message=f"Cleaning existing directory for {job.repo_name}...",
                )
                await asyncio.to_thread(_rmtree_force, repo_dir)

            if not repo_dir.exists() or not any(repo_dir.iterdir()):
                job.push_event(
                    status="cloning",
                    progress=12,
                    message=f"Cloning {job.github_url} (shallow depth=1)...",
                )
                await asyncio.to_thread(_git_clone_shallow, job.github_url, repo_dir)
                job.push_event(
                    status="cloning",
                    progress=30,
                    message=f"Cloned {job.repo_name} successfully.",
                )
            else:
                job.push_event(
                    status="cloning",
                    progress=30,
                    message=f"Using existing local repository at repos/{job.repo_name}.",
                )

            # Step 2: Parse AST + Notebooks and build Knowledge Graph
            job.push_event(
                status="parsing",
                progress=40,
                message="Parsing Python AST & Jupyter notebooks to build Code Knowledge Graph...",
            )

            def _build_and_cache() -> tuple[KnowledgeGraph, list[CodeChunk]]:
                builder = GraphBuilder(repo_name=job.repo_name)
                g, c = builder.build(repo_dir)
                save_graph_cache(job.repo_name, g, c)
                return g, c

            graph, chunks = await asyncio.to_thread(_build_and_cache)
            if len(graph.entities) == 0:
                raise RuntimeError(
                    f"No Python (.py) or Jupyter (.ipynb) files found in {job.repo_name}."
                )

            # Immediately publish the graph to memory so the user can explore the KG right away!
            self._graph_cache[job.repo_name] = (graph, chunks)
            self._summary_cache.pop(job.repo_name, None)

            # Save chunks & entities to SQLite immediately so Node Inspector works even before embeddings finish
            def _seed_sqlite() -> None:
                with MetadataStore(db_path=cfg.index.sqlite_path) as store:
                    with store.transaction():
                        store.upsert_entities(list(graph.entities.values()))
                        store.upsert_chunks(chunks)

            await asyncio.to_thread(_seed_sqlite)

            job.push_event(
                status="graph_ready",
                progress=60,
                message=(
                    f"Knowledge Graph ready ({len(graph.entities):,} entities, "
                    f"{graph.nx_graph.number_of_edges():,} edges). Embedding {len(chunks):,} chunks..."
                ),
                graph_ready=True,
                entities=len(graph.entities),
                edges=graph.nx_graph.number_of_edges(),
                chunks=len(chunks),
            )

            # Step 3: Embed chunks into ChromaDB + SQLite via Ollama
            job.push_event(
                status="embedding",
                progress=68,
                message=(
                    f"Generating local embeddings ({cfg.embedding.model}) for "
                    f"{len(chunks):,} code chunks..."
                ),
            )
            pipeline = IndexingPipeline()
            idx_res = await pipeline.run(graph, chunks, repo_name=job.repo_name, reset=reset)
            if idx_res.errors:
                raise RuntimeError("; ".join(idx_res.errors[:3]))

            self.invalidate_repo(job.repo_name)
            self._graph_cache[job.repo_name] = (graph, chunks)

            job.push_event(
                status="done",
                progress=100,
                message=(
                    f"Ready! Indexed {idx_res.chunks_indexed:,} chunks "
                    f"({idx_res.chunks_skipped:,} cached) in {idx_res.duration_seconds:.1f}s."
                ),
                graph_ready=True,
                is_indexed=True,
                entities=len(graph.entities),
                edges=graph.nx_graph.number_of_edges(),
                chunks=len(chunks),
            )
        except Exception as exc:
            logger.exception(f"Indexing job {job.job_id} ({job.repo_name}) failed: {exc}")
            job.push_event(
                status="error",
                progress=job.progress,
                message=f"Indexing failed: {exc}",
                error=str(exc),
            )


def _git_clone_shallow(clone_url: str, target_dir: Path) -> None:
    """Safely clone a public GitHub repo with depth=1 and no shell interpolation."""
    cmd = ["git", "clone", "--depth", "1", "--single-branch", clone_url, str(target_dir)]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "git clone failed").strip()
        raise RuntimeError(f"git clone failed: {err[:300]}")


def graph_cache_exists(repo_name: str) -> bool:
    return graph_cache_path(validate_repo_name(repo_name)).exists()
