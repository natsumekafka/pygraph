"""Unit tests for shared domain models."""

from __future__ import annotations

from pygraph.models import CodeChunk, EntityType


def test_code_chunk_content_hash_reflects_description_and_header():
    base = CodeChunk(
        id="c1",
        entity_id="repo::a.py::fn",
        entity_type=EntityType.FUNCTION,
        content="def fn():\n    return 1",
        description="Returns one.",
        file_path="a.py",
        line_start=1,
        line_end=2,
        repo_name="repo",
        metadata={"qualified_name": "fn"},
    )
    updated_doc = CodeChunk(
        id="c1",
        entity_id="repo::a.py::fn",
        entity_type=EntityType.FUNCTION,
        content="def fn():\n    return 1",
        description="Updated docstring description.",
        file_path="a.py",
        line_start=1,
        line_end=2,
        repo_name="repo",
        metadata={"qualified_name": "fn"},
    )
    assert base.content_hash
    assert base.content_hash != updated_doc.content_hash


def test_code_chunk_ignores_boolean_cell_index_in_metadata():
    chunk = CodeChunk(
        id="c2",
        entity_id="repo::nb.ipynb::cell::0",
        entity_type=EntityType.CELL,
        content="x = 1",
        description="",
        file_path="nb.ipynb",
        line_start=1,
        line_end=1,
        repo_name="repo",
        metadata={"cell_index": True},
    )
    assert chunk.cell_index is None
