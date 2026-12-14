"""Tests for PythonParser — entity extraction, scope-aware calls, imports, inheritance, and provenance."""

from pathlib import Path

import pytest

from pygraph.models import EntityType, RelationType, ResolutionStatus
from pygraph.parsers.python_parser import PythonParser

SAMPLE_CODE = '''
"""Sample module docstring."""
import os
from pathlib import Path


class MyModel(object):
    """A simple model class."""

    def __init__(self, name: str, size: int = 128) -> None:
        """Initialize the model."""
        self.name = name
        self.size = size

    def forward(self, x: list[float]) -> list[float]:
        """Run forward pass."""
        result = self._transform(x)
        return result

    def _transform(self, data: list) -> list:
        return [v * 2 for v in data]


def train(model: MyModel, epochs: int = 10) -> None:
    """Train the model."""
    for _ in range(epochs):
        model.forward([1.0, 2.0])
'''


@pytest.fixture
def parser() -> PythonParser:
    return PythonParser(repo_name="test_repo")


@pytest.fixture
def parsed(parser: PythonParser, tmp_path: Path):
    f = tmp_path / "sample.py"
    f.write_text(SAMPLE_CODE, encoding="utf-8")
    entities, relations, chunks = parser.parse(f, repo_root=tmp_path)
    return entities, relations, chunks


def test_module_entity_extracted(parsed):
    entities, _, _ = parsed
    modules = [e for e in entities if e.entity_type == EntityType.MODULE]
    assert len(modules) == 1
    assert modules[0].name == "sample"
    assert modules[0].id == "test_repo::sample.py"
    assert modules[0].file_path == "sample.py"


def test_class_entity_extracted(parsed):
    entities, _, _ = parsed
    classes = [e for e in entities if e.entity_type == EntityType.CLASS]
    assert len(classes) == 1
    assert classes[0].name == "MyModel"
    assert classes[0].id == "test_repo::sample.py::MyModel"
    assert classes[0].qualified_name == "MyModel"
    assert "object" in classes[0].bases


def test_methods_extracted(parsed):
    entities, _, _ = parsed
    methods = [e for e in entities if e.entity_type == EntityType.METHOD]
    method_names = {m.name for m in methods}
    assert {"__init__", "forward", "_transform"}.issubset(method_names)
    fwd = next(m for m in methods if m.name == "forward")
    assert fwd.id == "test_repo::sample.py::MyModel::forward"
    assert fwd.qualified_name == "MyModel.forward"


def test_function_extracted(parsed):
    entities, _, _ = parsed
    functions = [e for e in entities if e.entity_type == EntityType.FUNCTION]
    assert any(f.name == "train" for f in functions)


def test_import_relations(parsed):
    _, relations, _ = parsed
    import_rels = [r for r in relations if r.relation_type == RelationType.IMPORTS]
    targets = {r.target_id for r in import_rels}
    assert "os" in targets
    assert "pathlib.Path" in targets
    assert all(r.resolution_status == ResolutionStatus.UNRESOLVED for r in import_rels)


def test_contains_relations(parsed):
    _, relations, _ = parsed
    contains = [r for r in relations if r.relation_type == RelationType.CONTAINS]
    assert len(contains) > 0
    assert all(r.resolution_status == ResolutionStatus.RESOLVED for r in contains)


def test_chunks_generated(parsed):
    _, _, chunks = parsed
    assert len(chunks) > 0
    assert all(c.content for c in chunks)
    assert all(c.content_hash for c in chunks)
    assert all(c.entity_ids == [c.entity_id] for c in chunks)


def test_call_relations_and_attribute_receiver_preserved(parsed):
    _, relations, _ = parsed
    call_rels = [r for r in relations if r.relation_type == RelationType.CALLS]
    transform_call = next(r for r in call_rels if r.target_id == "_transform")
    assert transform_call.source_id == "test_repo::sample.py::MyModel::forward"
    assert transform_call.metadata["raw_target"] == "self._transform"
    assert transform_call.metadata["receiver"] == "self"
    assert transform_call.metadata["lineno"] > 0


def test_nested_functions_classes_and_lambdas_do_not_pollute_enclosing_calls(parser: PythonParser):
    code = '''
def outer():
    direct_helper()
    fn = lambda x: lambda_callee(x)

    def inner():
        nested_func_callee()

    class LocalClass:
        def method(self):
            nested_method_callee()
'''
    _, relations, _ = parser.parse_source(code, "pkg/mod.py")
    outer_id = "test_repo::pkg/mod.py::outer"
    inner_id = "test_repo::pkg/mod.py::outer::inner"
    method_id = "test_repo::pkg/mod.py::outer::LocalClass::method"

    outer_calls = {
        r.target_id
        for r in relations
        if r.relation_type == RelationType.CALLS and r.source_id == outer_id
    }
    inner_calls = {
        r.target_id
        for r in relations
        if r.relation_type == RelationType.CALLS and r.source_id == inner_id
    }
    method_calls = {
        r.target_id
        for r in relations
        if r.relation_type == RelationType.CALLS and r.source_id == method_id
    }

    assert outer_calls == {"direct_helper"}
    assert inner_calls == {"nested_func_callee"}
    assert method_calls == {"nested_method_callee"}


def test_relative_import_levels_preserved(parser: PythonParser):
    code = '''
from . import sibling
from ..common import LayerNorm2d as LN
'''
    _, relations, _ = parser.parse_source(code, "pkg/sub/layer.py")
    imports = [r for r in relations if r.relation_type == RelationType.IMPORTS]
    assert len(imports) == 2

    rel1 = next(r for r in imports if r.metadata["imported_name"] == "sibling")
    assert rel1.metadata["level"] == 1
    assert rel1.metadata["module"] == ""
    assert rel1.target_id == ".sibling"

    rel2 = next(r for r in imports if r.metadata["imported_name"] == "LayerNorm2d")
    assert rel2.metadata["level"] == 2
    assert rel2.metadata["module"] == "common"
    assert rel2.metadata["alias"] == "LN"
    assert rel2.target_id == "..common.LayerNorm2d"


def test_chained_attribute_call_expression_preserved(parser: PythonParser):
    code = '''
class Trainer:
    def step(self, x):
        return self.model.encoder.forward(x)
'''
    _, relations, _ = parser.parse_source(code, "trainer.py")
    calls = [r for r in relations if r.relation_type == RelationType.CALLS]
    assert len(calls) == 1
    assert calls[0].target_id == "forward"
    assert calls[0].metadata["raw_target"] == "self.model.encoder.forward"
    assert calls[0].metadata["receiver"] == "self.model.encoder"


def test_oversized_symbol_splits_into_bounded_subchunks():
    parser = PythonParser(repo_name="test_repo", chunk_max_lines=15, chunk_overlap_lines=3)
    body = "\n".join(f"    x_{i} = {i}" for i in range(30))
    code = f"def big_func():\n{body}\n    return x_0\n"

    _, _, chunks = parser.parse_source(code, "big.py")
    func_chunks = [c for c in chunks if c.entity_id == "test_repo::big.py::big_func"]
    assert len(func_chunks) >= 2
    assert func_chunks[0].id == "test_repo::big.py::big_func".replace(
        "test_repo::", "chunk::test_repo::"
    )
    assert func_chunks[1].id == "chunk::test_repo::big.py::big_func::part::1"
    for c in func_chunks:
        assert (c.line_end - c.line_start + 1) <= 15
        assert c.entity_ids == ["test_repo::big.py::big_func"]


def test_module_exec_chunk_emitted_for_top_level_script_only():
    parser = PythonParser(repo_name="test_repo")

    script_code = (
        '"""Training entrypoint."""\n'
        "from pkg import Trainer\n\n"
        "def helper():\n"
        "    return 1\n\n"
        'if __name__ == "__main__":\n'
        "    trainer = Trainer()\n"
        "    trainer.run()\n"
    )
    _, _, script_chunks = parser.parse_source(script_code, "scripts/train.py")
    mod_chunks = [c for c in script_chunks if c.entity_type == EntityType.MODULE]
    assert len(mod_chunks) == 1
    assert mod_chunks[0].entity_id == "test_repo::scripts/train.py"
    assert "trainer.run()" in mod_chunks[0].content
    assert "def helper" not in mod_chunks[0].content

    # Import/constant-only file should NOT emit a module chunk
    init_code = '"""Pkg init."""\nfrom .a import Foo\n__all__ = ["Foo"]\n'
    _, _, init_chunks = parser.parse_source(init_code, "pkg/__init__.py")
    assert [c for c in init_chunks if c.entity_type == EntityType.MODULE] == []


def test_conditional_redefinition_produces_unique_entity_and_chunk_ids():
    """Conditional if/else redefinitions in the same scope must get unique IDs (dinov2 regression)."""
    parser = PythonParser(repo_name="test_repo")
    code = (
        "def outer(flag):\n"
        "    if flag:\n"
        "        def helper(x):\n"
        "            return x + 1\n"
        "    else:\n"
        "        def helper(x):\n"
        "            return x - 1\n"
        "    return helper(1)\n"
    )
    entities, _, chunks = parser.parse_source(code, "block.py")
    helper_eids = [e.id for e in entities if e.name == "helper"]
    assert helper_eids == [
        "test_repo::block.py::outer::helper",
        "test_repo::block.py::outer::helper#2",
    ]
    chunk_ids = [c.id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))



