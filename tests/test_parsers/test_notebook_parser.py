"""Tests for NotebookParser — cell provenance, ID uniqueness, and IPython magic handling."""

from pathlib import Path

import nbformat

from pygraph.models import EntityType, RelationType
from pygraph.parsers.notebook_parser import NotebookParser


def _create_sample_notebook(path: Path) -> None:
    nb = nbformat.v4.new_notebook()
    nb.cells = [
        nbformat.v4.new_markdown_cell("# Experiment setup\nLoad and run model."),
        nbformat.v4.new_code_cell(
            "%matplotlib inline\n"
            "def setup():\n"
            "    return 42\n"
        ),
        nbformat.v4.new_code_cell(
            "def setup():\n"
            "    return 99\n"
            "\n"
            "val = setup()\n"
        ),
    ]
    nbformat.write(nb, str(path))


def test_notebook_parser_preserves_notebook_entity_and_unique_cell_symbols(tmp_path: Path):
    nb_path = tmp_path / "demo.ipynb"
    _create_sample_notebook(nb_path)

    parser = NotebookParser(repo_name="myrepo", repo_root=tmp_path)
    entities, relations, chunks = parser.parse(nb_path)

    by_id = {e.id: e for e in entities}

    # 1. NotebookEntity must exist and not be overwritten by a ModuleEntity
    assert "myrepo::demo.ipynb" in by_id
    assert by_id["myrepo::demo.ipynb"].entity_type == EntityType.NOTEBOOK

    # 2. Code cells have canonical `<repo>::<nb>::cell::<idx>` IDs and cell_index provenance
    assert "myrepo::demo.ipynb::cell::1" in by_id
    assert "myrepo::demo.ipynb::cell::2" in by_id
    cell1 = by_id["myrepo::demo.ipynb::cell::1"]
    assert cell1.cell_index == 1
    assert cell1.line_start == 1
    assert cell1.line_end == 3

    # 3. Same-named functions in two different cells do NOT collide
    fn1_id = "myrepo::demo.ipynb::cell::1::setup"
    fn2_id = "myrepo::demo.ipynb::cell::2::setup"
    assert fn1_id in by_id
    assert fn2_id in by_id
    assert by_id[fn1_id].cell_index == 1
    assert by_id[fn2_id].cell_index == 2

    # 4. Containment: Notebook -> Cell -> Function
    contains_pairs = {
        (r.source_id, r.target_id)
        for r in relations
        if r.relation_type == RelationType.CONTAINS
    }
    assert ("myrepo::demo.ipynb", "myrepo::demo.ipynb::cell::1") in contains_pairs
    assert ("myrepo::demo.ipynb::cell::1", fn1_id) in contains_pairs
    assert ("myrepo::demo.ipynb::cell::2", fn2_id) in contains_pairs

    # 5. Chunks preserve cell_index and have distinct IDs
    chunk_ids = [c.id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))
    assert all(c.cell_index in (1, 2) for c in chunks)
