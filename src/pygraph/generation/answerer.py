"""Answer generation, fair abstention gating, and strict citation validation (Module 6)."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from loguru import logger

from pygraph.generation.llm_client import LLMClient
from pygraph.generation.prompt import build_generation_prompt, format_citation
from pygraph.graph.schema import KnowledgeGraph
from pygraph.retrieval.base import EvidenceChunk, RetrievalResult

_GRAPH_ONLY_STRATEGIES = frozenset({"P1_NO_VECTOR"})


class AnswerCategory(StrEnum):
    """Structured response categories for grounded generation and abstention."""

    ANSWERED = "ANSWERED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    AMBIGUOUS = "AMBIGUOUS"


@dataclass
class AbstentionConfig:
    """
    Calibratable thresholds for the pre-generation abstention gate.

    Default values are conservative starting points and should be calibrated
    on the development split rather than tuned on the held-out test split.
    """

    min_evidence_chunks: int = 1
    min_vector_similarity: float = 0.65
    out_of_scope_vector_threshold: float = 0.58
    max_ambiguous_symbol_matches: int = 6
    enable_llm_refusal_detection: bool = True


@dataclass
class CitationRecord:
    """A single citation extracted from an LLM answer and validated against evidence."""

    raw_text: str
    file_path: str
    start_line: int
    end_line: int
    cell_index: int | None = None
    valid: bool = False
    reason: str = ""
    matched_chunk_id: str | None = None


@dataclass
class CitationValidationReport:
    """Summary of citation validation for a generated answer."""

    citations: list[CitationRecord] = field(default_factory=list)
    valid_count: int = 0
    invalid_count: int = 0
    validity_rate: float = 0.0

    @property
    def has_citations(self) -> bool:
        return bool(self.citations)


@dataclass
class AnswerResult:
    """End-to-end grounded answer output with abstention and citation provenance."""

    question: str
    strategy: str
    category: AnswerCategory
    answer: str
    citations: list[CitationRecord] = field(default_factory=list)
    citation_report: CitationValidationReport = field(
        default_factory=CitationValidationReport
    )
    abstention_reason: str = ""
    retrieval_result: RetrievalResult | None = None
    latency_ms: float = 0.0
    model: str = ""
    raw_llm_output: str = ""


class _AsyncCompleter(Protocol):
    model: str

    async def complete(self, prompt: str, system: str = "") -> str: ...


# ---------------------------------------------------------------------------
# English domain hints & LLM refusal detection (zero hardcoded OOD keywords)
# ---------------------------------------------------------------------------

_CODE_DOMAIN_HINT_RE = re.compile(
    r"\b(function|method|class|module|file|import|inherit|subclass|call|caller|"
    r"notebook|cell|train\w*|model|forward|layer|attention|token\w*|config\w*|"
    r"loss|optimizer|dataset|tensor|parameter|script|repo|repository|code|loop|"
    r"encoder|decoder|checkpoint|gradient|weight|python|api|package)\b",
    re.IGNORECASE,
)

_LLM_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"insufficient\s+evidence", re.IGNORECASE),
    re.compile(r"does\s+not\s+contain\s+enough\s+information", re.IGNORECASE),
    re.compile(r"not\s+enough\s+information\s+in\s+the\s+(retrieved|supplied|provided)", re.IGNORECASE),
    re.compile(
        r"cannot\s+(determine|answer|verify)\s+(this\s+)?from\s+the\s+(retrieved|supplied|provided)",
        re.IGNORECASE,
    ),
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)

# Matches canonical and common citation formats:
#   [pkg/module.py:L61-L109]
#   [pkg/module.py:L61–109]
#   [pkg/module.py:61-109]
#   [pkg/module.py:L61]
#   [notebook.ipynb#cell6:L1-L6]
#   [notebook.ipynb (cell 6):L1-L6]
_CITATION_RE = re.compile(
    r"\[(?P<file>[A-Za-z0-9_.\-/\\]+\.(?:py|ipynb))"
    r"(?:(?:#cell|\s*\(cell\s+)(?P<cell>\d+)\)?)?"
    r":L?(?P<start>\d+)(?:[\-\u2013\u2014]L?(?P<end>\d+))?\]"
)


def strip_thinking_blocks(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks from final user-facing text."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def _looks_like_explicit_code_symbol(symbol: str, question: str) -> bool:
    """Return True if *symbol* is explicitly formatted as a code identifier or file path."""
    if not symbol:
        return False
    if f"`{symbol}`" in question:
        return True
    return ("." in symbol) or ("/" in symbol) or ("_" in symbol)


def _symbol_appears_in_evidence(symbol: str, evidence: Sequence[EvidenceChunk]) -> bool:
    """Return True if *symbol* (or its dotted leaf) appears in retrieved evidence text/paths."""
    sym_low = symbol.strip().lower()
    if not sym_low:
        return False
    leaf = sym_low.rsplit(".", 1)[-1]
    for ev in evidence:
        if sym_low in ev.file_path.replace("\\", "/").lower():
            return True
        content_low = ev.content.lower()
        if sym_low in content_low or (len(leaf) >= 3 and re.search(rf"\b{re.escape(leaf)}\b", content_low)):
            return True
    return False


def _find_symbol_matches_in_graph(
    graph: KnowledgeGraph | None, symbol: str
) -> list[str]:
    """Return entity IDs in *graph* matching *symbol* by name, qualified_name, or file."""
    if graph is None or not symbol:
        return []
    sym_lower = symbol.strip().lower()
    exact_qname: list[str] = []
    exact_name: list[str] = []
    for eid, ent in graph.entities.items():
        qname = (ent.qualified_name or "").lower()
        name = ent.name.lower()
        fp = ent.file_path.replace("\\", "/").lower()
        if sym_lower == qname or sym_lower == fp or fp.endswith(f"/{sym_lower}"):
            exact_qname.append(eid)
        elif sym_lower == name:
            exact_name.append(eid)
    return exact_qname if exact_qname else exact_name


# ---------------------------------------------------------------------------
# Fair Pre-Generation Abstention Gate
# ---------------------------------------------------------------------------


def evaluate_abstention_gate(
    question: str,
    retrieval_result: RetrievalResult,
    *,
    graph: KnowledgeGraph | None = None,
    config: AbstentionConfig | None = None,
) -> tuple[AnswerCategory, str]:
    """
    Decide whether the system should answer or abstain before calling the LLM.

    Applies the exact same vector-seed similarity threshold across ALL vector-backed
    strategies (`B1`, `B2`, `B3`, `B4`, `P1`) without exempting graph-expanded results,
    and relies purely on retrieval/graph evidence rather than hardcoded OOD keyword lists.

    Returns:
        `(AnswerCategory, reason)` where `reason` is empty when `ANSWERED`.
    """
    cfg = config or AbstentionConfig()
    evidence = retrieval_result.evidence
    plan = retrieval_result.query_plan
    target_symbol: str | None = getattr(plan, "target_symbol", None) if plan else None

    symbol_matches = (
        _find_symbol_matches_in_graph(graph, target_symbol)
        if target_symbol
        else []
    )

    # 1. Empty evidence
    if len(evidence) < cfg.min_evidence_chunks:
        if target_symbol and graph is not None and not symbol_matches:
            return (
                AnswerCategory.INSUFFICIENT_EVIDENCE,
                f"Symbol `{target_symbol}` was not found in the indexed repository.",
            )
        if not _CODE_DOMAIN_HINT_RE.search(question) and not target_symbol:
            return (
                AnswerCategory.OUT_OF_SCOPE,
                "No relevant code evidence was found and the question does not reference repository code.",
            )
        return (
            AnswerCategory.INSUFFICIENT_EVIDENCE,
            "No usable code evidence was retrieved for this question.",
        )

    uses_vector_scores = retrieval_result.strategy.upper() not in _GRAPH_ONLY_STRATEGIES
    # Measure vector similarity strictly on hop-0 seed chunks so B1/B2/B3/B4/P1 are judged fairly
    seed_vec_scores = [ev.vector_score for ev in evidence if ev.hop_distance == 0]
    max_seed_vec = max(
        seed_vec_scores if seed_vec_scores else [ev.vector_score for ev in evidence],
        default=0.0,
    )

    # 2. Ambiguous short symbol with no vector disambiguation (graph-only ablation)
    if (
        target_symbol
        and "." not in target_symbol
        and len(symbol_matches) > cfg.max_ambiguous_symbol_matches
        and not uses_vector_scores
    ):
        sample_names = [
            graph.entities[eid].qualified_name or graph.entities[eid].name
            for eid in symbol_matches[:5]
            if graph is not None and eid in graph.entities
        ]
        return (
            AnswerCategory.AMBIGUOUS,
            f"Multiple symbols match `{target_symbol}` ({len(symbol_matches)} definitions, "
            f"e.g. {', '.join(sample_names)}). Please specify a qualified name or file path.",
        )

    # 3. Explicitly named code identifier missing from both KnowledgeGraph and retrieved chunks
    if (
        target_symbol
        and graph is not None
        and not symbol_matches
        and _looks_like_explicit_code_symbol(target_symbol, question)
        and not _symbol_appears_in_evidence(target_symbol, evidence)
    ):
        return (
            AnswerCategory.INSUFFICIENT_EVIDENCE,
            f"Symbol `{target_symbol}` was not found in the indexed repository or retrieved code evidence.",
        )

    # 4. Uniform vector-seed similarity gate across ALL vector-backed strategies (B1-B4, P1)
    if uses_vector_scores and not symbol_matches:
        if max_seed_vec < cfg.out_of_scope_vector_threshold and not _CODE_DOMAIN_HINT_RE.search(
            question
        ):
            return (
                AnswerCategory.OUT_OF_SCOPE,
                f"Retrieved seed similarity is very low (max={max_seed_vec:.3f} < "
                f"{cfg.out_of_scope_vector_threshold:.2f}) and no repository symbols matched.",
            )
        if max_seed_vec < cfg.min_vector_similarity:
            return (
                AnswerCategory.INSUFFICIENT_EVIDENCE,
                f"Retrieved evidence similarity is below the grounding threshold "
                f"(max={max_seed_vec:.3f} < {cfg.min_vector_similarity:.2f}).",
            )

    return AnswerCategory.ANSWERED, ""


# ---------------------------------------------------------------------------
# Citation extraction & strict validation
# ---------------------------------------------------------------------------


def extract_citations(text: str) -> list[CitationRecord]:
    """Extract all `[file:Lstart-Lend]` and `[nb.ipynb#cellN:Lstart-Lend]` tags from *text*."""
    records: list[CitationRecord] = []
    for m in _CITATION_RE.finditer(text):
        file_path = m.group("file").replace("\\", "/")
        cell_raw = m.group("cell")
        cell_index = int(cell_raw) if cell_raw is not None else None
        start_line = int(m.group("start"))
        end_line = int(m.group("end")) if m.group("end") is not None else start_line
        records.append(
            CitationRecord(
                raw_text=m.group(0),
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                cell_index=cell_index,
            )
        )
    return records


def _collect_repo_bounds(
    evidence: Sequence[EvidenceChunk],
    graph: KnowledgeGraph | None,
) -> tuple[dict[str, int], dict[tuple[str, int], int]]:
    """Return `({file_path: max_line}, {(nb_path, cell_index): max_line})` across the repo."""
    file_bounds: dict[str, int] = {}
    cell_bounds: dict[tuple[str, int], int] = {}
    if graph is not None:
        for ent in graph.entities.values():
            fp = ent.file_path.replace("\\", "/")
            file_bounds[fp] = max(file_bounds.get(fp, 0), ent.line_end)
            if ent.cell_index is not None:
                key = (fp, ent.cell_index)
                cell_bounds[key] = max(cell_bounds.get(key, 0), ent.line_end)
    for ev in evidence:
        fp = ev.file_path.replace("\\", "/")
        file_bounds[fp] = max(file_bounds.get(fp, 0), ev.end_line)
        if ev.cell_index is not None:
            key = (fp, ev.cell_index)
            cell_bounds[key] = max(cell_bounds.get(key, 0), ev.end_line)
    return file_bounds, cell_bounds


def _paths_match(cited_path: str, known_path: str) -> bool:
    """Match normalized repo-relative paths (exact or unambiguous suffix match)."""
    c = cited_path.replace("\\", "/").lstrip("./")
    k = known_path.replace("\\", "/").lstrip("./")
    return c == k or k.endswith(f"/{c}")


def _union_covered_lines(
    start_line: int, end_line: int, spans: Sequence[EvidenceChunk]
) -> int:
    """Return number of lines in `[start_line, end_line]` covered by the union of *spans*."""
    intervals: list[tuple[int, int]] = []
    for ev in spans:
        lo = max(start_line, ev.start_line)
        hi = min(end_line, ev.end_line)
        if lo <= hi:
            intervals.append((lo, hi))
    if not intervals:
        return 0
    intervals.sort()
    merged: list[tuple[int, int]] = [intervals[0]]
    for lo, hi in intervals[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + 1:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return sum(hi - lo + 1 for lo, hi in merged)


def validate_citations(
    answer_text: str,
    evidence: Sequence[EvidenceChunk],
    *,
    graph: KnowledgeGraph | None = None,
    min_span_coverage: float = 0.5,
) -> CitationValidationReport:
    """
    Validate every citation in *answer_text* against the indexed repo and retrieved evidence.

    Checks:
    1. Cited file exists in the indexed repository snapshot.
    2. Line range is valid (`1 <= start_line <= end_line`) and `end_line` is within known bounds.
    3. Notebook citations preserve and match `cell_index` (including cell line bounds).
    4. Cited span overlaps retrieved evidence AND at least `min_span_coverage` (default 50%)
       of cited lines lie inside retrieved evidence (rejecting wildly inflated spans).
    """
    citations = extract_citations(answer_text)
    if not citations:
        return CitationValidationReport(
            citations=[], valid_count=0, invalid_count=0, validity_rate=0.0
        )

    repo_bounds, cell_bounds = _collect_repo_bounds(evidence, graph)

    valid_count = 0
    for rec in citations:
        # 1. File existence in indexed repo
        matched_repo_files = [fp for fp in repo_bounds if _paths_match(rec.file_path, fp)]
        if not matched_repo_files:
            rec.valid = False
            rec.reason = "file_not_in_repo"
            continue

        # 2. Basic line range validity
        if rec.start_line < 1 or rec.end_line < rec.start_line:
            rec.valid = False
            rec.reason = "invalid_line_range"
            continue

        # 3. File / cell presence in retrieved evidence
        file_evidence = [ev for ev in evidence if _paths_match(rec.file_path, ev.file_path)]
        if not file_evidence:
            rec.valid = False
            rec.reason = "file_not_in_retrieved_evidence"
            continue

        is_notebook = rec.file_path.endswith(".ipynb")
        if is_notebook:
            cell_evidence = [ev for ev in file_evidence if ev.cell_index == rec.cell_index]
            if not cell_evidence:
                rec.valid = False
                rec.reason = "cell_index_mismatch"
                continue
            candidates = cell_evidence
            max_line = max(
                (
                    cell_bounds[(fp, rec.cell_index)]
                    for fp in matched_repo_files
                    if rec.cell_index is not None and (fp, rec.cell_index) in cell_bounds
                ),
                default=0,
            )
        else:
            candidates = file_evidence
            max_line = max(repo_bounds[fp] for fp in matched_repo_files)

        # 4. Reject out-of-bounds end_line against known file/cell bounds
        if max_line > 0 and rec.end_line > max_line:
            rec.valid = False
            rec.reason = "line_out_of_bounds"
            continue

        # 5. Overlap and span-coverage check against retrieved evidence
        overlapping = [
            ev
            for ev in candidates
            if rec.start_line <= ev.end_line and rec.end_line >= ev.start_line
        ]
        if not overlapping:
            rec.valid = False
            rec.reason = "no_evidence_overlap"
            continue

        cited_len = rec.end_line - rec.start_line + 1
        covered = _union_covered_lines(rec.start_line, rec.end_line, overlapping)
        if covered / cited_len < min_span_coverage:
            rec.valid = False
            rec.reason = "span_exceeds_evidence"
            continue

        rec.valid = True
        rec.reason = "ok"
        rec.matched_chunk_id = overlapping[0].chunk_id
        valid_count += 1

    invalid_count = len(citations) - valid_count
    rate = valid_count / len(citations)
    return CitationValidationReport(
        citations=citations,
        valid_count=valid_count,
        invalid_count=invalid_count,
        validity_rate=rate,
    )


def sanitize_invalid_citations(
    answer_text: str, report: CitationValidationReport
) -> str:
    """Remove unsupported/hallucinated citations so unverified spans are never returned as valid."""
    if report.invalid_count == 0:
        return answer_text

    cleaned = answer_text
    invalid_raws = {c.raw_text for c in report.citations if not c.valid}
    for raw in sorted(invalid_raws, key=len, reverse=True):
        cleaned = cleaned.replace(raw, "[citation removed: unverified]")
    return cleaned


def _format_abstention_message(
    category: AnswerCategory,
    reason: str,
    evidence: Sequence[EvidenceChunk],
) -> str:
    """Construct a concise, transparent user-facing abstention message."""
    prefix_map = {
        AnswerCategory.OUT_OF_SCOPE: "Out of scope",
        AnswerCategory.INSUFFICIENT_EVIDENCE: "Insufficient evidence",
        AnswerCategory.AMBIGUOUS: "Ambiguous query",
    }
    prefix = prefix_map.get(category, category.value)
    msg = f"[{prefix}] {reason}"
    if category == AnswerCategory.INSUFFICIENT_EVIDENCE and evidence:
        top = evidence[0]
        cite = format_citation(
            top.file_path, top.start_line, top.end_line, cell_index=top.cell_index
        )
        msg += (
            f" Closest retrieved span was {cite} (score={top.score:.3f}), "
            "which is not sufficient to confirm an answer."
        )
    return msg


# ---------------------------------------------------------------------------
# AnswerGenerator
# ---------------------------------------------------------------------------


class AnswerGenerator:
    """
    End-to-end grounded answer generator shared across B1, B2, B3, B4, P1, and ablations.

    Pipeline:
    1. Run `evaluate_abstention_gate` before calling the LLM.
    2. Build standardized evidence-only prompt (`build_generation_prompt`).
    3. Call the configured local LLM (`LLMClient`).
    4. Strip `<think>` blocks, detect model-level refusal, and validate all citations.
    """

    def __init__(
        self,
        llm_client: _AsyncCompleter | None = None,
        *,
        abstention_config: AbstentionConfig | None = None,
        strip_invalid_citations: bool = True,
    ) -> None:
        self._llm: _AsyncCompleter = llm_client or LLMClient()
        self._config = abstention_config or AbstentionConfig()
        self._strip_invalid = strip_invalid_citations

    async def generate(
        self,
        question: str,
        retrieval_result: RetrievalResult,
        *,
        graph: KnowledgeGraph | None = None,
        repo_name: str = "",
    ) -> AnswerResult:
        """Generate a grounded, citation-validated answer (or structured abstention)."""
        t0 = time.perf_counter()
        strategy = retrieval_result.strategy

        category, reason = evaluate_abstention_gate(
            question,
            retrieval_result,
            graph=graph,
            config=self._config,
        )
        if category != AnswerCategory.ANSWERED:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            msg = _format_abstention_message(category, reason, retrieval_result.evidence)
            logger.info(
                f"AnswerGenerator ({strategy}): abstained [{category.value}] — {reason}"
            )
            return AnswerResult(
                question=question,
                strategy=strategy,
                category=category,
                answer=msg,
                abstention_reason=reason,
                retrieval_result=retrieval_result,
                latency_ms=elapsed_ms,
                model=getattr(self._llm, "model", ""),
            )

        system_prompt, user_prompt = build_generation_prompt(
            question,
            retrieval_result,
            repo_name=repo_name,
        )
        raw_output = await self._llm.complete(user_prompt, system=system_prompt)
        cleaned_answer = strip_thinking_blocks(raw_output)

        # Detect model-level abstention when evidence genuinely lacks the answer
        final_category = AnswerCategory.ANSWERED
        abstention_reason = ""
        if self._config.enable_llm_refusal_detection and any(
            p.search(cleaned_answer) for p in _LLM_REFUSAL_PATTERNS
        ):
            final_category = AnswerCategory.INSUFFICIENT_EVIDENCE
            abstention_reason = "Model determined retrieved evidence is insufficient."

        report = validate_citations(
            cleaned_answer,
            retrieval_result.evidence,
            graph=graph,
        )
        if self._strip_invalid and report.invalid_count > 0:
            cleaned_answer = sanitize_invalid_citations(cleaned_answer, report)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            f"AnswerGenerator ({strategy}): category={final_category.value}, "
            f"citations={report.valid_count}/{len(report.citations)} valid, "
            f"latency={elapsed_ms:.0f}ms"
        )
        return AnswerResult(
            question=question,
            strategy=strategy,
            category=final_category,
            answer=cleaned_answer,
            citations=report.citations,
            citation_report=report,
            abstention_reason=abstention_reason,
            retrieval_result=retrieval_result,
            latency_ms=elapsed_ms,
            model=getattr(self._llm, "model", ""),
            raw_llm_output=raw_output,
        )
