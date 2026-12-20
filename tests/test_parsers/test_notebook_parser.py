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


def test_notebook_parser_concatenates_markdown_skips_empty_and_handles_magics(tmp_path: Path):
    nb = nbformat.v4.new_notebook()
    nb.cells = [
        nbformat.v4.new_markdown_cell("# Section 1"),
        nbformat.v4.new_markdown_cell("Detailed explanation."),
        nbformat.v4.new_code_cell("   \n\t  "),  # empty code cell -> skipped
        nbformat.v4.new_code_cell(
            "%%time\n"
            "x = 1\n"
            "x?\n"
            "def compute(a):\n"
            "    return a + x\n"
        ),
        nbformat.v4.new_code_cell(
            "%%bash\n"
            "echo hello && ls -la\n"
        ),
    ]
    nb_path = tmp_path / "edge.ipynb"
    nbformat.write(nb, str(nb_path))

    parser = NotebookParser(repo_name="myrepo", repo_root=tmp_path)
    entities, _, chunks = parser.parse(nb_path)
    by_id = {e.id: e for e in entities}

    # Empty cell 2 was skipped
    assert "myrepo::edge.ipynb::cell::2" not in by_id

    # Consecutive markdown cells 0 and 1 were concatenated onto cell 3
    cell3 = by_id["myrepo::edge.ipynb::cell::3"]
    assert "# Section 1" in cell3.narrative_context
    assert "Detailed explanation." in cell3.narrative_context

    # %%time + trailing `x?` still parsed `def compute` cleanly
    assert "myrepo::edge.ipynb::cell::3::compute" in by_id

    # %%bash cell kept as CellEntity without crashing AST parse (no sub-symbols)
    assert "myrepo::edge.ipynb::cell::4" in by_id
    assert all(c.content.strip() for c in chunks)


def test_notebook_parser_splits_oversized_code_cells(tmp_path: Path):
    nb = nbformat.v4.new_notebook()
    long_code = "\n".join(f"v_{i} = {i}" for i in range(30))
    nb.cells = [nbformat.v4.new_code_cell(long_code)]
    nb_path = tmp_path / "long.ipynb"
    nbformat.write(nb, str(nb_path))

    parser = NotebookParser(
        repo_name="myrepo",
        repo_root=tmp_path,
        chunk_max_lines=12,
        chunk_overlap_lines=2,
    )
    _, _, chunks = parser.parse(nb_path)
    cell_chunks = [c for c in chunks if c.entity_type == EntityType.CELL]
    assert len(cell_chunks) >= 3
    assert cell_chunks[0].id == "chunk::myrepo::long.ipynb::cell::0"
    assert cell_chunks[1].id == "chunk::myrepo::long.ipynb::cell::0::part::1"
    for c in cell_chunks:
        assert (c.line_end - c.line_start + 1) <= 12
        assert c.cell_index == 0
