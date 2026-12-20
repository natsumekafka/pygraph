"""Tests for QueryIntentClassifier and RelationAwareGraphRetriever (P1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pygraph.indexing.vector_store import VectorResult
from pygraph.models import RelationType
from pygraph.retrieval.b1_vector_rag import VectorRetriever
from pygraph.retrieval.b3_ego_graphrag import BasicGraphRetriever
from pygraph.retrieval.p1_relation_aware import RelationAwareGraphRetriever
from pygraph.retrieval.query_intent import QueryIntent, QueryIntentClassifier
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


def test_query_intent_classifier_all_english_intents_and_paraphrases():
    clf = QueryIntentClassifier()

    # 1. CALLS_OUT (including Yes/No paraphrase)
    p1 = clf.classify("What functions does `Trainer.run` call?")
    assert p1.intent == QueryIntent.CALLS_OUT
    assert p1.relation_types == [RelationType.CALLS.value]
    assert p1.directions == ["out"]
    assert p1.target_symbol == "Trainer.run"

    p1_yn = clf.classify("Does `Trainer.run` call `clip_grad`?")
    assert p1_yn.intent == QueryIntent.CALLS_OUT
    assert p1_yn.directions == ["out"]
    assert p1_yn.target_symbols == ["Trainer.run", "clip_grad"]

    # 2. CALLED_BY (and guarded "where is ... used" vs general semantic concept)
    p2 = clf.classify("Which functions call `Trainer.run`?")
    assert p2.intent == QueryIntent.CALLED_BY
    assert p2.relation_types == [RelationType.CALLS.value]
    assert p2.directions == ["in"]
    assert p2.target_symbol == "Trainer.run"

    p2_used = clf.classify("Where is `Trainer.run` used?")
    assert p2_used.intent == QueryIntent.CALLED_BY

    p_sem_used = clf.classify("Where is weight decay used?")
    assert p_sem_used.intent == QueryIntent.SEMANTIC

    # 3. IMPORTS_OUT & IMPORTED_BY
    p3 = clf.classify("What modules does `pkg/trainer.py` import?")
    assert p3.intent == QueryIntent.IMPORTS_OUT
    assert p3.relation_types == [RelationType.IMPORTS.value]
    assert p3.directions == ["out"]

    p4 = clf.classify("Which modules import `pkg/utils.py`?")
    assert p4.intent == QueryIntent.IMPORTED_BY
    assert p4.relation_types == [RelationType.IMPORTS.value]
    assert p4.directions == ["in"]

    # 4. INHERITS_FROM & SUBCLASSES (including Yes/No)
    p5 = clf.classify("What class does `LoRALinear` inherit from?")
    assert p5.intent == QueryIntent.INHERITS_FROM
    assert p5.relation_types == [RelationType.INHERITS.value]
    assert p5.directions == ["out"]

    p5_yn = clf.classify("Does `LoRALinear` inherit from `BaseLayer`?")
    assert p5_yn.intent == QueryIntent.INHERITS_FROM
    assert p5_yn.target_symbols == ["LoRALinear", "BaseLayer"]

    p6 = clf.classify("Which classes inherit from `LoRALayer`?")
    assert p6.intent == QueryIntent.SUBCLASSES
    assert p6.relation_types == [RelationType.INHERITS.value]
    assert p6.directions == ["in"]

    # 5. CONTAINS & CONTAINER_OF (including "defined inside" paraphrase)
    p7 = clf.classify("What methods are defined inside `Trainer`?")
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

    # 7. GLOBAL
    p10 = clf.classify("What is the overall architecture of this repository?")
    assert p10.intent == QueryIntent.GLOBAL
    assert p10.max_hops == 0

    # 8. SEMANTIC (including "how are" paraphrase) & UNKNOWN
    p11 = clf.classify("How are weight decay and optimizer groups configured?")
    assert p11.intent == QueryIntent.SEMANTIC
    assert p11.max_hops == 0

    p12 = clf.classify("random phrase without relation pattern")
    assert p12.intent == QueryIntent.UNKNOWN
    assert p12.max_hops == 0


def test_graph_aware_symbol_linking_ignores_external_tech_nouns(tmp_path: Path):
    """When graph is supplied, external nouns like PyTorch/HuggingFace are dropped while real symbols link."""
    graph, store = _setup_synthetic_repo(tmp_path)
    try:
        clf = QueryIntentClassifier()
        p = clf.classify(
            "What methods are defined inside Trainer using PyTorch?",
            graph=graph,
        )
        assert p.intent == QueryIntent.CONTAINS
        assert p.target_symbol == "Trainer"
        assert "PyTorch" not in p.target_symbols

        # Nonexistent dotted code identifier is still preserved for abstention detection
        p_missing = clf.classify(
            "What does NonExistentDecoder.decode call?",
            graph=graph,
        )
        assert p_missing.intent == QueryIntent.CALLS_OUT
        assert p_missing.target_symbol == "NonExistentDecoder.decode"
    finally:
        store.close()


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

        # Case 1: Outgoing calls (`CALLS_OUT`) -> target callee ranks #1 ahead of seed (fixes MRR=0.50!)
        q_out = "What functions does `Trainer.train` call?"
        seeds = _drive_coro(b1.retrieve_seeds(q_out, top_k=5))
        res_b3 = _drive_coro(b2.retrieve(q_out, seed_chunks=seeds, top_k=5))
        res_p1_out = _drive_coro(p1.retrieve(q_out, seed_chunks=seeds, top_k=5))

        assert res_p1_out.query_plan is not None
        assert res_p1_out.query_plan.intent == QueryIntent.CALLS_OUT
        p1_out_eids = [ev.entity_id for ev in res_p1_out.evidence]
        assert p1_out_eids == [
            "repo::utils.py::clip_grad",
            "repo::trainer.py::Trainer::train",
        ]
        # B3 (unfiltered) pulls in irrelevant `Trainer` and `run_experiment`
        assert len(res_b3.evidence) == 4

        # Case 2: Incoming calls (`CALLED_BY`) -> target caller ranks #1 ahead of seed
        q_in = "Which functions call `Trainer.train`?"
        res_p1_in = _drive_coro(p1.retrieve(q_in, seed_chunks=seeds, top_k=5))
        assert res_p1_in.query_plan is not None
        assert res_p1_in.query_plan.intent == QueryIntent.CALLED_BY
        p1_in_eids = [ev.entity_id for ev in res_p1_in.evidence]
        assert p1_in_eids == [
            "repo::main.py::run_experiment",
            "repo::trainer.py::Trainer::train",
        ]

        # Case 3: Semantic query fallback -> does NOT force graph expansion
        q_sem = "How is the training loop structured?"
        res_p1_sem = _drive_coro(p1.retrieve(q_sem, seed_chunks=seeds, top_k=5))
        assert res_p1_sem.query_plan.intent == QueryIntent.SEMANTIC
        assert res_p1_sem.traversed_edges == []
        assert [ev.entity_id for ev in res_p1_sem.evidence] == [
            "repo::trainer.py::Trainer::train"
        ]

        # Case 4: GLOBAL overview -> uses PageRank to surface central structural classes/modules
        q_global = "What is the overall architecture of this repository?"
        res_p1_global = _drive_coro(p1.retrieve(q_global, seed_chunks=seeds, top_k=5))
        assert res_p1_global.query_plan.intent == QueryIntent.GLOBAL
        assert res_p1_global.fallback_reason == "intent_global_pagerank"
        assert "repo::trainer.py::Trainer" in [ev.entity_id for ev in res_p1_global.evidence]

        # Case 5: Empty-neighbor fallback -> keeps vector seeds when no planned neighbors exist
        q_no_inh = "What classes inherit from `Trainer`?"
        res_p1_empty = _drive_coro(p1.retrieve(q_no_inh, seed_chunks=seeds, top_k=5))
        assert res_p1_empty.fallback_reason == "no_relation_neighbors_vector_fallback"
        assert "repo::trainer.py::Trainer::train" in [ev.entity_id for ev in res_p1_empty.evidence]

        # Case 6: `P1_no_symbol_seed` ablation -> still filters strictly by CALLS:out using vector seeds
        p1_no_sym = RelationAwareGraphRetriever(
            repo_name="repo", graph=graph, store=store, vector_retriever=b1, use_symbol_seed=False
        )
        res_no_sym = _drive_coro(p1_no_sym.retrieve(q_out, seed_chunks=seeds, top_k=5))
        assert [ev.entity_id for ev in res_no_sym.evidence] == [
            "repo::utils.py::clip_grad",
            "repo::trainer.py::Trainer::train",
        ]
    finally:
        store.close()


def test_intent_classifier_natural_modifiers_and_file_scope_disambiguation(tmp_path: Path):
    """Verify modified noun phrases, 2-hop chains, and symbol+file disambiguation."""
    from pygraph.retrieval.query_intent import extract_symbol_mentions

    clf = QueryIntentClassifier()
    assert clf.classify("Which loss helper methods does `Trainer.train` invoke?").intent == QueryIntent.CALLS_OUT
    assert clf.classify("Which entrypoint functions call `Trainer.train`?").intent == QueryIntent.CALLED_BY
    assert clf.classify("What internal symbols does `trainer.py` import?").intent == QueryIntent.IMPORTS_OUT
    assert clf.classify("Which Python scripts and notebooks import `utils.py`?").intent == QueryIntent.IMPORTED_BY
    assert clf.classify("Which dataset classes directly inherit from `BaseDataset`?").intent == QueryIntent.SUBCLASSES
    assert clf.classify("List the methods defined in `Trainer`.").intent == QueryIntent.CONTAINS
    assert (
        clf.classify("Trace the 2-hop call chain from `run_experiment` to `clip_grad`.").intent
        == QueryIntent.MULTI_HOP
    )
    assert clf.classify("Give an architectural overview of the core modules.").intent == QueryIntent.GLOBAL
    # Descriptive "implements" should NOT misfire as SUBCLASSES
    assert clf.classify("Which class implements the projection head?").intent != QueryIntent.SUBCLASSES

    graph, store = _setup_synthetic_repo(tmp_path)
    try:
        ents = extract_symbol_mentions(
            "What methods are defined inside `Trainer` in `trainer.py`?",
            graph,
        )
        assert [e.id for e in ents] == ["repo::trainer.py::Trainer"]

        # Unmatched backticked symbol must NOT false-link to lowercase prose verbs ("train")
        missing_ents = extract_symbol_mentions(
            "How does `NonExistentRunner.step` train models in this repo?",
            graph,
        )
        assert missing_ents == []
    finally:
        store.close()
