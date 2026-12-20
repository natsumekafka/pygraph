"""Centralized KnowledgeGraph + CodeChunks cache persistence with schema versioning."""

from __future__ import annotations

import pickle
from pathlib import Path

from pygraph.config import get_settings
from pygraph.graph.schema import KnowledgeGraph
from pygraph.models import CodeChunk

# Bump whenever Entity/Relation/CodeChunk/Graph structure changes incompatibly
GRAPH_CACHE_SCHEMA_VERSION = 2


class CacheSchemaMismatchError(ValueError):
    """Raised when a cached graph file was built with an incompatible schema version."""


def graph_cache_path(repo_name: str, *, data_dir: Path | None = None) -> Path:
    """Return the canonical cache path for a repository's parsed graph and chunks."""
    base_dir = data_dir if data_dir is not None else get_settings().data_dir
    return Path(base_dir) / "cache" / f"graph_{repo_name}.pkl"


def save_graph_cache(
    repo_name: str,
    graph: KnowledgeGraph,
    chunks: list[CodeChunk],
    *,
    data_dir: Path | None = None,
) -> Path:
    """Persist versioned ``(graph, chunks)`` to the repository cache and return the saved path."""
    path = graph_cache_path(repo_name, data_dir=data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": GRAPH_CACHE_SCHEMA_VERSION,
        "repo_name": repo_name,
        "graph": graph,
        "chunks": chunks,
    }
    with open(path, "wb") as fh:
        pickle.dump(payload, fh)
    return path


def load_graph_cache(
    repo_name: str,
    *,
    data_dir: Path | None = None,
) -> tuple[KnowledgeGraph, list[CodeChunk]]:
    """Load ``(graph, chunks)`` from cache, validating the schema version."""
    path = graph_cache_path(repo_name, data_dir=data_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Graph cache not found: {path}. Run `pygraph parse repos/{repo_name}` first."
        )
    with open(path, "rb") as fh:
        payload = pickle.load(fh)

    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != GRAPH_CACHE_SCHEMA_VERSION
    ):
        found_ver = payload.get("schema_version") if isinstance(payload, dict) else 1
        raise CacheSchemaMismatchError(
            f"Graph cache {path} uses outdated schema v{found_ver} "
            f"(expected v{GRAPH_CACHE_SCHEMA_VERSION}). "
            f"Rebuild it with `uv run pygraph index repos/{repo_name} --reset`."
        )

    return payload["graph"], payload["chunks"]
