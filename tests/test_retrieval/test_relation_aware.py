"""Tests for Phase 4 — QueryIntentClassifier and RelationAwareGraphRetriever (P1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pygraph.indexing.vector_store import VectorResult
from pygraph.models import RelationType
from pygraph.retrieval.basic_graphrag import BasicGraphRetriever
from pygraph.retrieval.query_intent import QueryIntent, QueryIntentClassifier
from pygraph.retrieval.relation_aware import RelationAwareGraphRetriever
from pygraph.retrieval.vector_rag import VectorRetriever
from tests.test_retrieval.test_baselines import (
    _FakeEmbedder,
    _FakeVectorStore,
    _setup_synthetic_repo,
)


def _drive_coro(coro: Any) -> Any:
    try:
        coro.send(None)
        raise RuntimeError("Coroutine suspended unexpectedly")
    except StopIteration as exc:
        return exc.value


def test_query_intent_classifier_all_intents_en_and_vi():
    clf = QueryIntentClassifier()

    # 1. CALLS_OUT (English & Vietnamese)
    p1 = clf.classify("What functions does `Trainer.run` call?")
    assert p1.intent == QueryIntent.CALLS_OUT
    assert p1.relation_types == [RelationType.CALLS.value]
    assert p1.directions == ["out"]
    assert p1.target_symbol == "Trainer.run"

    p1_vi = clf.classify("Hàm `Trainer.run` gọi những hàm nào?")
    assert p1_vi.intent == QueryIntent.CALLS_OUT
    assert p1_vi.directions == ["out"]

    # 2. CALLED_BY (English & Vietnamese)
    p2 = clf.classify("Which functions call `Trainer.run`?")
    assert p2.intent == QueryIntent.CALLED_BY
    assert p2.relation_types == [RelationType.CALLS.value]
    assert p2.directions == ["in"]
    assert p2.target_symbol == "Trainer.run"

    p2_vi = clf.classify("Hàm nào gọi `Trainer.run`?")
    assert p2_vi.intent == QueryIntent.CALLED_BY
    assert p2_vi.directions == ["in"]

    # 3. IMPORTS_OUT & IMPORTED_BY
    p3 = clf.classify("What modules does `mingpt/trainer.py` import?")
    assert p3.intent == QueryIntent.IMPORTS_OUT
    assert p3.relation_types == [RelationType.IMPORTS.value]
    assert p3.directions == ["out"]

    p4 = clf.classify("Which modules import `mingpt/utils.py`?")
    assert p4.intent == QueryIntent.IMPORTED_BY
    assert p4.relation_types == [RelationType.IMPORTS.value]
    assert p4.directions == ["in"]

    # 4. INHERITS_FROM & SUBCLASSES
    p5 = clf.classify("What class does `LoRALinear` inherit from?")
    assert p5.intent == QueryIntent.INHERITS_FROM
    assert p5.relation_types == [RelationType.INHERITS.value]
    assert p5.directions == ["out"]

    p6 = clf.classify("Which classes inherit from `LoRALayer`?")
    assert p6.intent == QueryIntent.SUBCLASSES
    assert p6.relation_types == [RelationType.INHERITS.value]
    assert p6.directions == ["in"]

    # 5. CONTAINS & CONTAINER_OF
    p7 = clf.classify("What methods are defined in `Trainer`?")
    assert p7.intent == QueryIntent.CONTAINS
    assert p7.relation_types == [RelationType.CONTAINS.value]
    assert p7.directions == ["out"]

    p8 = clf.classify("Which class contains `Trainer.run`?")
    assert p8.intent == QueryIntent.CONTAINER_OF
    assert p8.relation_types == [RelationType.CONTAINS.value]
    assert p8.directions == ["in"]

    # 6. MULTI_HOP
    p9 = clf.classify("For subclasses of `BaseEncoder`, what methods are defined in them?")
    assert p9.intent == QueryIntent.MULTI_HOP
    assert p9.relation_types == [RelationType.INHERITS.value, RelationType.CONTAINS.value]
    assert p9.directions == ["in", "out"]
    assert p9.max_hops == 2

    # 7. GLOBAL (Capstone Option B hook)
    p10 = clf.classify("What is the overall architecture of this repository?")
    assert p10.intent == QueryIntent.GLOBAL
    assert p10.max_hops == 0

    # 8. SEMANTIC & UNKNOWN
    p11 = clf.classify("How does causal self-attention mask future tokens?")
    assert p11.intent == QueryIntent.SEMANTIC
    assert p11.max_hops == 0

    p12 = clf.classify("random phrase without relation pattern")
    assert p12.intent == QueryIntent.UNKNOWN
    assert p12.max_hops == 0


def test_p1_filters_by_relation_and_direction_outperforming_b2_precision(tmp_path: Path):
    """
    Verify on the synthetic repo:
    - B2 expands `Trainer.train` in all directions and relation types (pulling in
      `Trainer` via CONTAINS:in, `clip_grad` via CALLS:out, and `run_experiment` via CALLS:in).
    - P1 on `CALLS_OUT` traverses ONLY `CALLS:out` (`clip_grad`) and excludes
      `Trainer` (`CONTAINS`) and `run_experiment` (`CALLS:in`).
    - P1 on `CALLED_BY` traverses ONLY `CALLS:in` (`run_experiment`) and excludes
      `clip_grad` (`CALLS:out`).
    """
    graph, store = _setup_synthetic_repo(tmp_path)
    try:
        train_chunk_id = "chunk::repo::trainer.py::Trainer::train"
        fake_vec = _FakeVectorStore(
            hits=[
                VectorResult(
                    chunk_id=train_chunk_id,
                    score=0.15,  # cosine similarity 0.85
                    metadata={"entity_id": "repo::trainer.py::Trainer::train"},
                    document="def train(self):\n    clip_grad()",
                )
            ]
        )
        b1 = VectorRetriever(
            repo_name="repo",
            vec=fake_vec,  # type: ignore[arg-type]
            store=store,
            embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        )
        b2 = BasicGraphRetriever(repo_name="repo", graph=graph, store=store, vector_retriever=b1)
        p1 = RelationAwareGraphRetriever(
            repo_name="repo", graph=graph, store=store, vector_retriever=b1
        )

        # Case 1: Outgoing calls (`CALLS_OUT`)
        q_out = "What functions does `Trainer.train` call?"
        seeds = _drive_coro(b1.retrieve_seeds(q_out, top_k=5))
        res_b2 = _drive_coro(b2.retrieve(q_out, seed_chunks=seeds, top_k=5))
        res_p1_out = _drive_coro(p1.retrieve(q_out, seed_chunks=seeds, top_k=5))

        assert res_p1_out.query_plan is not None
        assert res_p1_out.query_plan.intent == QueryIntent.CALLS_OUT
        p1_out_eids = [ev.entity_id for ev in res_p1_out.evidence]
        assert p1_out_eids == [
            "repo::trainer.py::Trainer::train",
            "repo::utils.py::clip_grad",
        ]
        # B2 includes irrelevant `Trainer` and `run_experiment`
        assert len(res_b2.evidence) == 4

        # Case 2: Incoming calls (`CALLED_BY`)
        q_in = "Which functions call `Trainer.train`?"
        res_p1_in = _drive_coro(p1.retrieve(q_in, seed_chunks=seeds, top_k=5))
        assert res_p1_in.query_plan is not None
        assert res_p1_in.query_plan.intent == QueryIntent.CALLED_BY
        p1_in_eids = [ev.entity_id for ev in res_p1_in.evidence]
        assert p1_in_eids == [
            "repo::trainer.py::Trainer::train",
            "repo::main.py::run_experiment",
        ]

        # Case 3: Semantic query fallback -> does NOT force graph expansion
        q_sem = "How is the training loop structured?"
        res_p1_sem = _drive_coro(p1.retrieve(q_sem, seed_chunks=seeds, top_k=5))
        assert res_p1_sem.query_plan.intent == QueryIntent.SEMANTIC
        assert res_p1_sem.traversed_edges == []
        assert [ev.entity_id for ev in res_p1_sem.evidence] == [
            "repo::trainer.py::Trainer::train"
        ]
    finally:
        store.close()
