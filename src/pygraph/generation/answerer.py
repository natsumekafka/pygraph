"""Answer generation, abstention gating, and citation validation (Phase 5)."""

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


class AnswerCategory(StrEnum):
    """Structured response categories defined in SKILL.md §10.2."""

    ANSWERED = "ANSWERED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    AMBIGUOUS = "AMBIGUOUS"


@dataclass
class AbstentionConfig:
    """
    Calibratable thresholds for the pre-generation abstention gate.

    Default values are conservative starting points; calibrate on the
    development split in Phase 6-7 rather than tuning on the test split.
    """

    min_evidence_chunks: int = 1
    min_vector_similarity: float = 0.35
    out_of_scope_vector_threshold: float = 0.28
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
# Out-of-scope & LLM refusal heuristics
# ---------------------------------------------------------------------------

_OUT_OF_SCOPE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(weather|forecast|temperature\s+outside|recipe|cook|restaurant|flight|"
        r"stock\s+price|bitcoin|crypto|president|capital\s+of|football|soccer|"
        r"movie|song|lyrics|translate\s+to|horoscope)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(thời\s*tiết|nấu\s*ăn|món\s*ăn|giá\s*vàng|bóng\s*đá|thủ\s*đô|"
        r"lịch\s*chiếu\s*phim|tử\s*vi)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(rust\s+borrow\s+checker|java\s+jvm|c\+\+\s+template|kubernetes\s+pod|"
        r"terraform\s+state|sql\s+stored\s+procedure|react\s+hooks|css\s+flexbox)\b",
        re.IGNORECASE,
    ),
)

_CODE_DOMAIN_HINT_RE = re.compile(
    r"\b(function|method|class|module|file|import|inherit|subclass|call|caller|"
    r"notebook|cell|train\w*|model|forward|layer|attention|token\w*|config\w*|"
    r"loss|optimizer|dataset|tensor|parameter|script|repo|repository|code|loop|"
    r"hàm|lớp|phương\s*thức|kế\s*thừa|gọi|mã\s*nguồn)\b",
    re.IGNORECASE,
)

_LLM_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"insufficient\s+evidence", re.IGNORECASE),
    re.compile(r"does\s+not\s+contain\s+enough\s+information", re.IGNORECASE),
    re.compile(r"not\s+enough\s+information\s+in\s+the\s+(retrieved|supplied|provided)", re.IGNORECASE),
    re.compile(r"cannot\s+(determine|answer|verify)\s+(this\s+)?from\s+the\s+(retrieved|supplied|provided)", re.IGNORECASE),
    re.compile(r"không\s+đủ\s+(bằng\s*chứng|thông\s*tin)", re.IGNORECASE),
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)

# Matches:
#   [mingpt/trainer.py:L61-L109]
#   [mingpt/trainer.py:L61–109]
#   [mingpt/trainer.py:61-109]
#   [mingpt/trainer.py:L61]
#   [demo.ipynb#cell6:L1-L6]
#   [demo.ipynb (cell 6):L1-L6]
_CITATION_RE = re.compile(
    r"\[(?P<file>[A-Za-z0-9_.\-/\\]+\.(?:py|ipynb))"
    r"(?:(?:#cell|\s*\(cell\s+)(?P<cell>\d+)\)?)?"
    r":L?(?P<start>\d+)(?:[\-\u2013\u2014]L?(?P<end>\d+))?\]"
)


def strip_thinking_blocks(text: str) -> str:
    """Remove Qwen3 `<think>...</think>` reasoning blocks from final user-facing text."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def _is_explicitly_out_of_scope(question: str) -> bool:
    """Return True if the question clearly targets an unsupported non-repo domain."""
    if _CODE_DOMAIN_HINT_RE.search(question):
        # Allow if the question also mentions explicit code/repo concepts unless clearly foreign tech
        return any(p.search(question) for p in _OUT_OF_SCOPE_PATTERNS[2:])
    return any(p.search(question) for p in _OUT_OF_SCOPE_PATTERNS)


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
# Abstention Gate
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

    # 1. Explicit out-of-scope domain (unrelated trivia or unsupported language/stack)
    if _is_explicitly_out_of_scope(question) and not symbol_matches:
        return (
            AnswerCategory.OUT_OF_SCOPE,
            "The question appears unrelated to the indexed Python/notebook repository.",
        )

    # 2. Empty evidence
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

    max_vec = max((ev.vector_score for ev in evidence), default=0.0)
    has_graph_expansion = any(ev.hop_distance > 0 for ev in evidence)
    uses_vector_scores = retrieval_result.strategy.upper() != "B0"

    # 3. Ambiguous short symbol with no vector disambiguation (e.g. bare `forward` in B0)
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

    # 4. Named symbol does not exist in indexed repository AND semantic match is weak
    if (
        target_symbol
        and graph is not None
        and not symbol_matches
        and uses_vector_scores
        and max_vec < cfg.min_vector_similarity
    ):
        return (
            AnswerCategory.INSUFFICIENT_EVIDENCE,
            f"Symbol `{target_symbol}` was not found in the indexed repository and "
            f"retrieval similarity is low (max={max_vec:.3f} < {cfg.min_vector_similarity:.2f}).",
        )

    # 5. Evidence similarity gate for vector-backed strategies
    if uses_vector_scores and not symbol_matches and not has_graph_expansion:
        if max_vec < cfg.out_of_scope_vector_threshold and not _CODE_DOMAIN_HINT_RE.search(
            question
        ):
            return (
                AnswerCategory.OUT_OF_SCOPE,
                f"Retrieved similarity is very low (max={max_vec:.3f} < "
                f"{cfg.out_of_scope_vector_threshold:.2f}) and no repository symbols matched.",
            )
        if max_vec < cfg.min_vector_similarity:
            return (
                AnswerCategory.INSUFFICIENT_EVIDENCE,
                f"Retrieved evidence similarity is below the grounding threshold "
                f"(max={max_vec:.3f} < {cfg.min_vector_similarity:.2f}).",
            )

    return AnswerCategory.ANSWERED, ""


# ---------------------------------------------------------------------------
# Citation extraction & validation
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


def _collect_repo_file_bounds(
    evidence: Sequence[EvidenceChunk],
    graph: KnowledgeGraph | None,
) -> dict[str, int]:
    """Return `{normalized_file_path: max_known_line}` across the indexed repo snapshot."""
    bounds: dict[str, int] = {}
    if graph is not None:
        for ent in graph.entities.values():
            fp = ent.file_path.replace("\\", "/")
            bounds[fp] = max(bounds.get(fp, 0), ent.line_end)
    for ev in evidence:
        fp = ev.file_path.replace("\\", "/")
        bounds[fp] = max(bounds.get(fp, 0), ev.end_line)
    return bounds


def _paths_match(cited_path: str, known_path: str) -> bool:
    """Match normalized repo-relative paths (exact or unambiguous suffix match)."""
    c = cited_path.replace("\\", "/").lstrip("./")
    k = known_path.replace("\\", "/").lstrip("./")
    return c == k or k.endswith(f"/{c}")


def validate_citations(
    answer_text: str,
    evidence: Sequence[EvidenceChunk],
    *,
    graph: KnowledgeGraph | None = None,
) -> CitationValidationReport:
    """
    Validate every citation in *answer_text* against the indexed repo and retrieved evidence.

    Checks (SKILL.md §10.3):
    1. Cited file exists in the indexed repository snapshot.
    2. Line range is valid (`1 <= start_line <= end_line`) and within known file bounds.
    3. Cited range overlaps at least one retrieved `EvidenceChunk`.
    4. Notebook citations preserve and match `cell_index`.
    """
    citations = extract_citations(answer_text)
    if not citations:
        return CitationValidationReport(
            citations=[], valid_count=0, invalid_count=0, validity_rate=0.0
        )

    repo_bounds = _collect_repo_file_bounds(evidence, graph)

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

        # 3. Overlap with retrieved evidence (including cell_index for notebooks)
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
        else:
            candidates = file_evidence

        overlapping = [
            ev
            for ev in candidates
            if rec.start_line <= ev.end_line and rec.end_line >= ev.start_line
        ]
        if not overlapping:
            rec.valid = False
            rec.reason = "no_evidence_overlap"
            continue

        # 4. Reject grossly out-of-bounds end_line when repo bounds are known (non-notebook)
        if not is_notebook:
            max_line = max(repo_bounds[fp] for fp in matched_repo_files)
            if max_line > 0 and rec.start_line > max_line:
                rec.valid = False
                rec.reason = "line_out_of_bounds"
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
        msg += f" Closest retrieved span was {cite} (score={top.score:.3f}), which is not sufficient to confirm an answer."
    return msg


# ---------------------------------------------------------------------------
# AnswerGenerator
# ---------------------------------------------------------------------------


class AnswerGenerator:
    """
    End-to-end grounded answer generator shared across B0, B1, B2, and P1.

    Pipeline:
    1. Run `evaluate_abstention_gate` before calling the LLM.
    2. Build standardized evidence-only prompt (`build_generation_prompt`).
    3. Call local Ollama (`LLMClient` with `qwen3:4b`).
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
