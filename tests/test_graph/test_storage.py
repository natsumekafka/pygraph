"""Unit tests for versioned KnowledgeGraph cache storage."""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from pygraph.graph.schema import KnowledgeGraph
from pygraph.graph.storage import (
    CacheSchemaMismatchError,
    graph_cache_path,
    load_graph_cache,
    save_graph_cache,
)
from pygraph.models import Entity, EntityType


def test_save_and_load_versioned_graph_cache(tmp_path: Path):
    graph = KnowledgeGraph()
    graph.add_entity(
        Entity(id="r::a.py::fn", name="fn", entity_type=EntityType.FUNCTION, file_path="a.py")
    )
    saved = save_graph_cache("demo", graph, [], data_dir=tmp_path)
    assert saved.exists()

    loaded_graph, loaded_chunks = load_graph_cache("demo", data_dir=tmp_path)
    assert len(loaded_graph) == 1
    assert loaded_chunks == []


def test_legacy_unversioned_cache_raises_schema_mismatch(tmp_path: Path):
    legacy_path = graph_cache_path("legacy_repo", data_dir=tmp_path)
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    with open(legacy_path, "wb") as fh:
        pickle.dump((KnowledgeGraph(), []), fh)

    with pytest.raises(CacheSchemaMismatchError, match="outdated schema"):
        load_graph_cache("legacy_repo", data_dir=tmp_path)
