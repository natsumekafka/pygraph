"""Unit tests for standardized prompt, abstention gate, citation validation, and AnswerGenerator."""

from __future__ import annotations

from typing import Any

from pygraph.generation.answerer import (
    AbstentionConfig,
    AnswerCategory,
    AnswerGenerator,
    evaluate_abstention_gate,
    extract_citations,
    sanitize_invalid_citations,
    strip_thinking_blocks,
    validate_citations,
)
from pygraph.generation.prompt import SYSTEM_PROMPT, build_generation_prompt, format_citation
from pygraph.graph.schema import KnowledgeGraph
from pygraph.models import CodeChunk, Entity, EntityType, ResolutionStatus
from pygraph.retrieval.base import EvidenceChunk, RetrievalResult
from pygraph.retrieval.query_intent import QueryIntent, QueryPlan


def _drive_coro(coro: Any) -> Any:
    """Drive a pure-Python async coroutine synchronously (Windows sandbox safe)."""
    try:
        coro.send(None)
        raise RuntimeError("Coroutine suspended on unexpected OS future")
    except StopIteration as exc:
        return exc.value


class _FakeLLM:
    def __init__(self, reply: str, model: str = "test-llm") -> None:
        self.reply = reply
        self.model = model
        self.calls: list[tuple[str, str]] = []

    async def complete(self, prompt: str, system: str = "") -> str:
        self.calls.append((system, prompt))
        return self.reply


def _make_evidence(
    *,
    file_path: str = "mingpt/trainer.py",
    symbol: str = "Trainer.run",
    start_line: int = 61,
    end_line: int = 109,
    content: str = "def run(self):\n    self.trigger_callbacks('on_batch_end')\n",
    score: float = 0.75,
    vector_score: float = 0.72,
    hop_distance: int = 0,
    cell_index: int | None = None,
    strategy: str = "P1",
) -> EvidenceChunk:
    eid = (
        f"minGPT::{file_path}::cell::{cell_index}"
        if cell_index is not None
        else f"minGPT::{file_path}::{symbol.replace('.', '::')}"
    )
    chunk = CodeChunk(
        id=f"chunk::{eid}",
        entity_id=eid,
        entity_type=EntityType.CELL if cell_index is not None else EntityType.METHOD,
        content=content,
        description="",
        file_path=file_path,
        line_start=start_line,
        line_end=end_line,
        repo_name="minGPT",
        cell_index=cell_index,
        metadata={"qualified_name": symbol, "symbol_name": symbol.split(".")[-1]},
    )
    return EvidenceChunk(
        chunk=chunk,
        score=score,
        vector_score=vector_score,
        hop_distance=hop_distance,
        source_strategy=strategy,
        reached_via="vector_seed" if hop_distance == 0 else "calls:in",
    )


def _make_sample_graph() -> KnowledgeGraph:
    g = KnowledgeGraph()
    g.add_entity(
        Entity(
            id="minGPT::mingpt/trainer.py::Trainer::run",
            name="run",
            qualified_name="Trainer.run",
            entity_type=EntityType.METHOD,
            file_path="mingpt/trainer.py",
            line_start=61,
            line_end=109,
            repo_name="minGPT",
        )
    )
    g.add_entity(
        Entity(
            id="minGPT::mingpt/model.py::GPT::forward",
            name="forward",
            qualified_name="GPT.forward",
            entity_type=EntityType.METHOD,
            file_path="mingpt/model.py",
            line_start=180,
            line_end=220,
            repo_name="minGPT",
        )
    )
    g.add_entity(
        Entity(
            id="minGPT::demo.ipynb::cell::6",
            name="6",
            qualified_name="cell_6",
            entity_type=EntityType.CELL,
            file_path="demo.ipynb",
            line_start=1,
            line_end=6,
            cell_index=6,
            repo_name="minGPT",
        )
    )
    return g


# ---------------------------------------------------------------------------
# 1. Standardized Prompt Tests
# ---------------------------------------------------------------------------


def test_build_generation_prompt_preserves_provenance_and_caveats():
    ev_py = _make_evidence()
    ev_nb = _make_evidence(
        file_path="demo.ipynb",
        symbol="cell_6",
        start_line=1,
        end_line=6,
        content="trainer.run()",
        cell_index=6,
        hop_distance=1,
    )
    res = RetrievalResult(
        strategy="P1",
        question="Where is Trainer.run called?",
        evidence=[ev_py, ev_nb],
        traversed_edges=[
            {
                "source": "minGPT::mingpt/trainer.py::Trainer::run",
                "target": "unknown_fn",
                "raw_target": "self.cb()",
                "relation_type": "calls",
                "resolution_status": ResolutionStatus.UNRESOLVED.value,
            }
        ],
    )
    system_prompt, user_prompt = build_generation_prompt(
        res.question, res, repo_name="minGPT"
    )
    assert system_prompt == SYSTEM_PROMPT
    assert "[mingpt/trainer.py:L61-L109]" in user_prompt
    assert "[demo.ipynb#cell6:L1-L6]" in user_prompt
    assert "Static Analysis Caveats" in user_prompt
    assert "self.cb()" in user_prompt


def test_format_citation_normalizes_windows_separators():
    assert format_citation(r"mingpt\trainer.py", 10, 20) == "[mingpt/trainer.py:L10-L20]"
    assert format_citation("demo.ipynb", 1, 6, cell_index=6) == "[demo.ipynb#cell6:L1-L6]"


# ---------------------------------------------------------------------------
# 2. Abstention Gate Tests
# ---------------------------------------------------------------------------


def test_abstention_gate_out_of_scope_question():
    g = _make_sample_graph()
    res = RetrievalResult(
        strategy="P1",
        question="What is the weather forecast in Hanoi tomorrow?",
        evidence=[_make_evidence(vector_score=0.22, score=0.22)],
    )
    cat, reason = evaluate_abstention_gate(res.question, res, graph=g)
    assert cat == AnswerCategory.OUT_OF_SCOPE
    assert reason


def test_abstention_gate_empty_evidence_with_missing_symbol():
    g = _make_sample_graph()
    plan = QueryPlan(
        intent=QueryIntent.CALLS_OUT,
        relation_types=["calls"],
        directions=["out"],
        target_symbol="NonExistentClass.foo",
    )
    res = RetrievalResult(
        strategy="P1_no_vector",
        question="What does NonExistentClass.foo call?",
        evidence=[],
        query_plan=plan,
    )
    cat, reason = evaluate_abstention_gate(res.question, res, graph=g)
    assert cat == AnswerCategory.INSUFFICIENT_EVIDENCE
    assert "NonExistentClass.foo" in reason


def test_abstention_gate_low_vector_similarity_abstains():
    g = _make_sample_graph()
    res = RetrievalResult(
        strategy="B1",
        question="How does the distributed checkpoint sharding function work?",
        evidence=[_make_evidence(vector_score=0.29, score=0.29)],
    )
    cat, reason = evaluate_abstention_gate(
        res.question,
        res,
        graph=g,
        config=AbstentionConfig(min_vector_similarity=0.35),
    )
    assert cat == AnswerCategory.INSUFFICIENT_EVIDENCE
    assert "0.290" in reason


def test_abstention_gate_ambiguous_bare_symbol_in_p1_no_vector():
    g = KnowledgeGraph()
    for i in range(8):
        g.add_entity(
            Entity(
                id=f"repo::mod_{i}.py::Cls{i}::forward",
                name="forward",
                qualified_name=f"Cls{i}.forward",
                entity_type=EntityType.METHOD,
                file_path=f"mod_{i}.py",
                line_start=1,
                line_end=10,
                repo_name="repo",
            )
        )
    plan = QueryPlan(
        intent=QueryIntent.CALLS_OUT,
        relation_types=["calls"],
        directions=["out"],
        target_symbol="forward",
    )
    res = RetrievalResult(
        strategy="P1_no_vector",
        question="What does forward call?",
        evidence=[
            _make_evidence(
                file_path="mod_0.py",
                symbol="Cls0.forward",
                vector_score=0.0,
                strategy="P1_no_vector",
            )
        ],
        query_plan=plan,
    )
    cat, reason = evaluate_abstention_gate(
        res.question,
        res,
        graph=g,
        config=AbstentionConfig(max_ambiguous_symbol_matches=5),
    )
    assert cat == AnswerCategory.AMBIGUOUS
    assert "forward" in reason


def test_abstention_gate_allows_p1_no_vector_valid_match_without_vector_scores():
    g = _make_sample_graph()
    plan = QueryPlan(
        intent=QueryIntent.CALLS_OUT,
        relation_types=["calls"],
        directions=["out"],
        target_symbol="Trainer.run",
    )
    res = RetrievalResult(
        strategy="P1_no_vector",
        question="What does Trainer.run call?",
        evidence=[_make_evidence(vector_score=0.0, score=1.0, strategy="P1_no_vector")],
        query_plan=plan,
    )
    cat, reason = evaluate_abstention_gate(res.question, res, graph=g)
    assert cat == AnswerCategory.ANSWERED
    assert reason == ""


# ---------------------------------------------------------------------------
# 3. Citation Validation Tests
# ---------------------------------------------------------------------------


def test_citation_validation_accepts_valid_py_and_notebook_citations():
    g = _make_sample_graph()
    evidence = [
        _make_evidence(file_path="mingpt/trainer.py", start_line=61, end_line=109),
        _make_evidence(file_path="demo.ipynb", start_line=1, end_line=6, cell_index=6),
    ]
    text = (
        "`Trainer.run` executes the training loop [mingpt/trainer.py:L65-L90] "
        "and is invoked in the demo notebook [demo.ipynb#cell6:L1-L6]."
    )
    report = validate_citations(text, evidence, graph=g)
    assert len(report.citations) == 2
    assert report.valid_count == 2
    assert report.invalid_count == 0
    assert report.validity_rate == 1.0


def test_citation_validation_rejects_fake_file_unretrieved_file_wrong_lines_and_wrong_cell():
    g = _make_sample_graph()
    evidence = [
        _make_evidence(file_path="mingpt/trainer.py", start_line=61, end_line=109),
        _make_evidence(file_path="demo.ipynb", start_line=1, end_line=6, cell_index=6),
    ]
    text = (
        "Fake file [nonexistent.py:L1-L10]. "
        "In repo but not retrieved [mingpt/model.py:L185-L195]. "
        "Wrong line span [mingpt/trainer.py:L1-L20]. "
        "Inverted range [mingpt/trainer.py:L90-L70]. "
        "Wrong notebook cell [demo.ipynb#cell2:L1-L5]. "
        "Valid span [mingpt/trainer.py:L70-L80]."
    )
    report = validate_citations(text, evidence, graph=g)
    reasons = {c.raw_text: (c.valid, c.reason) for c in report.citations}
    assert reasons["[nonexistent.py:L1-L10]"] == (False, "file_not_in_repo")
    assert reasons["[mingpt/model.py:L185-L195]"] == (False, "file_not_in_retrieved_evidence")
    assert reasons["[mingpt/trainer.py:L1-L20]"] == (False, "no_evidence_overlap")
    assert reasons["[mingpt/trainer.py:L90-L70]"] == (False, "invalid_line_range")
    assert reasons["[demo.ipynb#cell2:L1-L5]"] == (False, "cell_index_mismatch")
    assert reasons["[mingpt/trainer.py:L70-L80]"] == (True, "ok")
    assert report.valid_count == 1
    assert report.invalid_count == 5

    sanitized = sanitize_invalid_citations(text, report)
    assert "[nonexistent.py:L1-L10]" not in sanitized
    assert "[mingpt/trainer.py:L70-L80]" in sanitized
    assert "[citation removed: unverified]" in sanitized


def test_extract_citations_and_strip_thinking_blocks():
    raw = "<think>Let me verify lines 61-109.</think>\nTrainer.run is defined at [mingpt/trainer.py:L61-L109]."
    cleaned = strip_thinking_blocks(raw)
    assert "<think>" not in cleaned
    cites = extract_citations(cleaned)
    assert len(cites) == 1
    assert cites[0].start_line == 61 and cites[0].end_line == 109


# ---------------------------------------------------------------------------
# 4. End-to-End AnswerGenerator Tests
# ---------------------------------------------------------------------------


def test_answer_generator_skips_llm_on_abstention():
    g = _make_sample_graph()
    llm = _FakeLLM(reply="Should never be called")
    gen = AnswerGenerator(llm_client=llm)

    res = RetrievalResult(
        strategy="P1",
        question="What is the recipe for pho?",
        evidence=[_make_evidence(vector_score=0.18, score=0.18)],
    )
    ans = _drive_coro(gen.generate(res.question, res, graph=g, repo_name="minGPT"))
    assert ans.category == AnswerCategory.OUT_OF_SCOPE
    assert llm.calls == []


def test_answer_generator_validates_citations_and_strips_thinking():
    g = _make_sample_graph()
    llm = _FakeLLM(
        reply=(
            "<think>Checking evidence...</think>\n"
            "The training loop runs in `Trainer.run` [mingpt/trainer.py:L61-L109] "
            "and also references [hallucinated/file.py:L1-L5]."
        )
    )
    gen = AnswerGenerator(llm_client=llm, strip_invalid_citations=True)

    res = RetrievalResult(
        strategy="P1",
        question="How does Trainer.run work?",
        evidence=[_make_evidence(vector_score=0.75, score=0.75)],
    )
    ans = _drive_coro(gen.generate(res.question, res, graph=g, repo_name="minGPT"))
    assert ans.category == AnswerCategory.ANSWERED
    assert len(llm.calls) == 1
    assert "<think>" not in ans.answer
    assert "[mingpt/trainer.py:L61-L109]" in ans.answer
    assert "[hallucinated/file.py:L1-L5]" not in ans.answer
    assert ans.citation_report.valid_count == 1
    assert ans.citation_report.invalid_count == 1


def test_answer_generator_detects_llm_refusal():
    g = _make_sample_graph()
    llm = _FakeLLM(
        reply="Insufficient evidence in the retrieved repository context to confirm GPU memory usage."
    )
    gen = AnswerGenerator(llm_client=llm)

    res = RetrievalResult(
        strategy="P1",
        question="How much GPU VRAM does Trainer.run require?",
        evidence=[_make_evidence(vector_score=0.62, score=0.62)],
    )
    ans = _drive_coro(gen.generate(res.question, res, graph=g, repo_name="minGPT"))
    assert ans.category == AnswerCategory.INSUFFICIENT_EVIDENCE
    assert ans.abstention_reason


def test_abstention_gate_applies_fairly_to_graph_expanded_strategies():
    """B3/B4/P1 with hop-1 neighbors must NOT bypass the vector-seed similarity gate."""
    g = _make_sample_graph()
    res = RetrievalResult(
        strategy="B3",
        question="What is the tallest mountain in Europe?",
        evidence=[
            _make_evidence(vector_score=0.20, score=0.20, hop_distance=0, strategy="B3"),
            _make_evidence(
                file_path="mingpt/model.py",
                symbol="GPT.forward",
                start_line=180,
                end_line=220,
                vector_score=0.0,
                score=0.12,
                hop_distance=1,
                strategy="B3",
            ),
        ],
    )
    cat, reason = evaluate_abstention_gate(res.question, res, graph=g)
    assert cat == AnswerCategory.OUT_OF_SCOPE
    assert "0.200" in reason


def test_abstention_gate_blocks_nonexistent_explicit_symbol_even_with_high_cosine():
    """Explicit nonexistent code symbol (`NonExistentDecoder.decode`) must abstain."""
    g = _make_sample_graph()
    plan = QueryPlan(
        intent=QueryIntent.CALLS_OUT,
        relation_types=["calls"],
        directions=["out"],
        max_hops=1,
        target_symbol="NonExistentDecoder.decode",
        target_symbols=["NonExistentDecoder.decode"],
    )
    res = RetrievalResult(
        strategy="P1",
        question="What does NonExistentDecoder.decode call?",
        evidence=[_make_evidence(vector_score=0.58, score=0.58)],
        query_plan=plan,
    )
    cat, reason = evaluate_abstention_gate(res.question, res, graph=g)
    assert cat == AnswerCategory.INSUFFICIENT_EVIDENCE
    assert "NonExistentDecoder.decode" in reason


def test_citation_validation_rejects_out_of_bounds_end_line_and_inflated_spans():
    g = _make_sample_graph()
    evidence = [
        _make_evidence(file_path="mingpt/trainer.py", start_line=61, end_line=109),
        _make_evidence(file_path="demo.ipynb", start_line=1, end_line=6, cell_index=6),
    ]
    text = (
        "Out of bounds py [mingpt/trainer.py:L65-L99999]. "
        "Out of bounds nb [demo.ipynb#cell6:L1-L500]. "
        "Inflated span [mingpt/trainer.py:L1-L109]. "
        "Valid span [mingpt/trainer.py:L61-L109]."
    )
    report = validate_citations(text, evidence, graph=g)
    reasons = {c.raw_text: (c.valid, c.reason) for c in report.citations}
    assert reasons["[mingpt/trainer.py:L65-L99999]"] == (False, "line_out_of_bounds")
    assert reasons["[demo.ipynb#cell6:L1-L500]"] == (False, "line_out_of_bounds")
    assert reasons["[mingpt/trainer.py:L1-L109]"] == (False, "span_exceeds_evidence")
    assert reasons["[mingpt/trainer.py:L61-L109]"] == (True, "ok")
