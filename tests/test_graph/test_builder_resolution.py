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


def test_pytorch_callable_attribute_and_classmethod_factory_resolution(tmp_path: Path):
    """
    Verify:
    1. PyTorch `self.attn = SelfAttention()` -> `self.attn(x)` resolves to `SelfAttention.forward`.
    2. `@classmethod def from_pretrained(cls)` -> `model = GPT.from_pretrained()` -> `model.generate()`
       resolves to `GPT.generate` AND `model(x)` resolves to `GPT.forward`.
    """
    (tmp_path / "model.py").write_text(
        '''
class SelfAttention:
    def forward(self, x):
        return x


class GPT:
    def __init__(self):
        self.attn = SelfAttention()

    @classmethod
    def from_pretrained(cls, name):
        return cls()

    def forward(self, x):
        return self.attn(x)

    def generate(self, idx):
        return self.forward(idx)
''',
        encoding="utf-8",
    )
    (tmp_path / "run.py").write_text(
        '''
from model import GPT

def infer(x):
    model = GPT.from_pretrained("gpt2")
    y = model(x)
    return model.generate(y)
''',
        encoding="utf-8",
    )

    graph, _ = GraphBuilder(repo_name="pt").build(tmp_path)
    nx_g = graph.nx_graph

    gpt_fwd = "pt::model.py::GPT::forward"
    attn_fwd = "pt::model.py::SelfAttention::forward"
    infer_fn = "pt::run.py::infer"
    gpt_gen = "pt::model.py::GPT::generate"

    # 1. `self.attn(x)` -> `SelfAttention.forward`
    assert nx_g.has_edge(gpt_fwd, attn_fwd)
    attn_edge = list(nx_g.get_edge_data(gpt_fwd, attn_fwd).values())[0]
    assert attn_edge["resolution_status"] == ResolutionStatus.RESOLVED.value
    assert attn_edge["call_via"] == "callable_attr"

    # 2. `model = GPT.from_pretrained(...)` -> `model.generate(y)` & `model(x)`
    assert nx_g.has_edge(infer_fn, gpt_gen)
    assert nx_g.has_edge(infer_fn, gpt_fwd)


def test_init_reexport_and_import_pkg_submod_resolution(tmp_path: Path):
    """
    Verify:
    1. `from pkg import Predictor` resolves through `pkg/__init__.py` re-export.
    2. `import pkg.utils` binds `pkg` -> `pkg/__init__.py` (NOT `pkg/utils.py`),
       so `pkg.utils.helper()` resolves accurately.
    """
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "predictor.py").write_text(
        "class Predictor:\n    def predict(self):\n        return 1\n",
        encoding="utf-8",
    )
    (pkg / "utils.py").write_text(
        "def helper():\n    return 2\n",
        encoding="utf-8",
    )
    (pkg / "__init__.py").write_text(
        "from .predictor import Predictor\n",
        encoding="utf-8",
    )
    (tmp_path / "app.py").write_text(
        "from pkg import Predictor\n"
        "import pkg.utils\n\n"
        "def main():\n"
        "    p = Predictor()\n"
        "    p.predict()\n"
        "    return pkg.utils.helper()\n",
        encoding="utf-8",
    )

    graph, _ = GraphBuilder(repo_name="reexp").build(tmp_path)
    nx_g = graph.nx_graph

    app_mod = "reexp::app.py"
    main_fn = "reexp::app.py::main"
    pred_cls = "reexp::pkg/predictor.py::Predictor"
    pred_meth = "reexp::pkg/predictor.py::Predictor::predict"
    utils_helper = "reexp::pkg/utils.py::helper"

    # Re-exported import resolves directly to `pkg/predictor.py::Predictor`
    assert nx_g.has_edge(app_mod, pred_cls)
    # Calls via re-exported class and dotted `pkg.utils.helper()` both resolve
    assert nx_g.has_edge(main_fn, pred_meth)
    assert nx_g.has_edge(main_fn, utils_helper)

