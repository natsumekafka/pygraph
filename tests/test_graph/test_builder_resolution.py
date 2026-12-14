"""Tests for GraphBuilder two-pass symbol, import, inheritance, and call resolution."""

from pathlib import Path

from pygraph.graph.builder import GraphBuilder
from pygraph.models import RelationType, ResolutionStatus


def test_two_pass_resolution_across_modules_and_no_global_short_name_guessing(tmp_path: Path):
    """
    Verify that:
    1. Relative imports and explicit symbol imports resolve accurately.
    2. Inheritance across modules resolves and enables `self.<inherited_method>()` resolution.
    3. Unimported functions in other files with matching short names are NEVER falsely wired.
    """
    pkg = tmp_path / "mypkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    (pkg / "base.py").write_text(
        '''
class BaseEncoder:
    def encode(self, x):
        return x
''',
        encoding="utf-8",
    )

    (pkg / "unrelated.py").write_text(
        '''
def secret_helper():
    return 123
''',
        encoding="utf-8",
    )

    (pkg / "model.py").write_text(
        '''
from .base import BaseEncoder


class CustomEncoder(BaseEncoder):
    def forward(self, x):
        # Calls inherited method `encode` via `self`
        y = self.encode(x)
        # Calls `secret_helper` WITHOUT importing `unrelated.py` -> must remain UNRESOLVED!
        z = secret_helper()
        return y
''',
        encoding="utf-8",
    )

    builder = GraphBuilder(repo_name="test_pkg")
    graph, _ = builder.build(tmp_path)

    nx_g = graph.nx_graph
    custom_cls = "test_pkg::mypkg/model.py::CustomEncoder"
    base_cls = "test_pkg::mypkg/base.py::BaseEncoder"
    base_encode = "test_pkg::mypkg/base.py::BaseEncoder::encode"
    forward_id = "test_pkg::mypkg/model.py::CustomEncoder::forward"
    unrelated_helper = "test_pkg::mypkg/unrelated.py::secret_helper"

    # 1. INHERITS edge CustomEncoder -> BaseEncoder is RESOLVED
    assert nx_g.has_edge(custom_cls, base_cls)
    inh_edges = [
        d
        for d in nx_g.get_edge_data(custom_cls, base_cls).values()
        if d["relation_type"] == RelationType.INHERITS.value
    ]
    assert len(inh_edges) == 1
    assert inh_edges[0]["resolution_status"] == ResolutionStatus.RESOLVED.value

    # 2. CALLS edge CustomEncoder.forward -> BaseEncoder.encode is RESOLVED via inheritance
    assert nx_g.has_edge(forward_id, base_encode)
    call_edges = [
        d
        for d in nx_g.get_edge_data(forward_id, base_encode).values()
        if d["relation_type"] == RelationType.CALLS.value
    ]
    assert len(call_edges) == 1
    assert call_edges[0]["resolution_status"] == ResolutionStatus.RESOLVED.value

    # 3. `secret_helper()` in model.py was NOT imported -> must NOT resolve to unrelated.py!
    assert not nx_g.has_edge(forward_id, unrelated_helper)
    assert nx_g.has_edge(forward_id, "secret_helper")
    unres = list(nx_g.get_edge_data(forward_id, "secret_helper").values())[0]
    assert unres["resolution_status"] == ResolutionStatus.UNRESOLVED.value


def test_local_and_attribute_constructor_binding_resolution(tmp_path: Path):
    """
    Verify that `trainer = Trainer()` -> `trainer.run()` and
    `self.enc = Encoder()` -> `self.enc.encode()` resolve cleanly.
    """
    (tmp_path / "trainer.py").write_text(
        '''
class Encoder:
    def encode(self, x):
        return x


class Trainer:
    def __init__(self):
        self.enc = Encoder()

    def run(self):
        return self.enc.encode(1)
''',
        encoding="utf-8",
    )

    (tmp_path / "app.py").write_text(
        '''
from trainer import Trainer

if __name__ == "__main__":
    trainer = Trainer()
    trainer.run()
''',
        encoding="utf-8",
    )

    builder = GraphBuilder(repo_name="demo")
    graph, _ = builder.build(tmp_path)
    nx_g = graph.nx_graph

    app_mod = "demo::app.py"
    trainer_run = "demo::trainer.py::Trainer::run"
    encoder_encode = "demo::trainer.py::Encoder::encode"

    # 1. `trainer = Trainer(); trainer.run()` resolves app.py -> Trainer.run
    assert nx_g.has_edge(app_mod, trainer_run)
    app_call = list(nx_g.get_edge_data(app_mod, trainer_run).values())[0]
    assert app_call["resolution_status"] == ResolutionStatus.RESOLVED.value

    # 2. `self.enc = Encoder()` in __init__ resolves `self.enc.encode()` in Trainer.run
    assert nx_g.has_edge(trainer_run, encoder_encode)
    enc_call = list(nx_g.get_edge_data(trainer_run, encoder_encode).values())[0]
    assert enc_call["resolution_status"] == ResolutionStatus.RESOLVED.value

