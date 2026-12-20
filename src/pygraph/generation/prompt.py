"""Standardized evidence-only prompt builder shared across B1–B4, P1, and ablations."""

from __future__ import annotations

from collections.abc import Sequence

from pygraph.models import ResolutionStatus
from pygraph.retrieval.base import EvidenceChunk, RetrievalResult

SYSTEM_PROMPT = """\
You are a precise code-repository question-answering assistant.
Follow these strict grounding rules:
1. Answer ONLY using the supplied code evidence below. Do not use outside assumptions about unseen files.
2. Clearly distinguish direct facts shown in the evidence from any inference.
3. If the supplied evidence does not contain enough information to answer the question, explicitly state: "Insufficient evidence in the retrieved repository context" and briefly explain what is missing.
4. NEVER invent file paths, line numbers, notebook cell indices, symbol names, or call/import/inheritance relationships.
5. ALWAYS wrap every citation in square brackets matching the exact header tags from the evidence, and attach a citation to EACH symbol/file/claim you mention:
   - Python files: [path/to/file.py:Lstart-Lend]
   - Jupyter notebooks: [path/to/notebook.ipynb#cellN:Lstart-Lend]
   Example: "`foo` is called in `src/app.py` [src/app.py:L10-L25] and in `analysis.ipynb` [analysis.ipynb#cell2:L1-L8]."
6. When asked where something is called, what calls it, what it calls, or what it imports/inherits, list EVERY relevant match present in the retrieved evidence (not just the definition itself), each with its bracketed citation.
7. If any static-analysis relationship is marked UNRESOLVED or AMBIGUOUS, mention that limitation instead of presenting it as confirmed.
8. Structure your answer clearly using short bullet points or numbered items organized by the relevant classes, methods, or steps, and keep each point concise and technical.\
"""


def format_citation(
    file_path: str,
    start_line: int,
    end_line: int,
    cell_index: int | None = None,
) -> str:
    """Format a canonical source citation preserving notebook cell index when present."""
    norm_path = file_path.replace("\\", "/")
    if cell_index is not None:
        return f"[{norm_path}#cell{cell_index}:L{start_line}-L{end_line}]"
    return f"[{norm_path}:L{start_line}-L{end_line}]"


def format_evidence_block(evidence: Sequence[EvidenceChunk]) -> str:
    """Render retrieved evidence chunks with canonical provenance headers.

    Places hop-0 seed chunks before deeper hop neighbors (preserving score order
    within each hop) so the LLM reads the target definition before its callers/callees.
    """
    if not evidence:
        return "(No code evidence retrieved.)"

    ordered = sorted(evidence, key=lambda ev: (ev.hop_distance, -ev.score))
    blocks: list[str] = []
    for idx, ev in enumerate(ordered, 1):
        ch = ev.chunk
        cite = format_citation(
            ch.file_path,
            ch.line_start,
            ch.line_end,
            cell_index=ch.cell_index,
        )
        symbol = (
            ch.metadata.get("qualified_name")
            or ch.metadata.get("symbol_name")
            or ch.entity_id.split("::")[-1]
        )
        header = (
            f"### Evidence {idx} {cite}\n"
            f"Symbol: `{symbol}` ({ch.entity_type.value}) | "
            f"Hop: {ev.hop_distance} | Via: {ev.reached_via}"
        )
        blocks.append(f"{header}\n```python\n{ch.content.rstrip()}\n```")
    return "\n\n".join(blocks)


def _short_entity_label(entity_id: str, cite_by_entity: dict[str, str]) -> str:
    """Format an entity ID concisely and append its canonical citation if retrieved."""
    short = entity_id.split("::", 1)[1] if "::" in entity_id else entity_id
    cite = cite_by_entity.get(entity_id)
    return f"`{short}` {cite}" if cite else f"`{short}`"


def _format_resolved_edge_notes(retrieval_result: RetrievalResult) -> str:
    """Summarize verified RESOLVED static graph edges touching the selected evidence."""
    if not retrieval_result.traversed_edges or not retrieval_result.evidence:
        return ""

    selected_eids = {ev.entity_id for ev in retrieval_result.evidence}
    cite_by_entity = {
        ev.entity_id: format_citation(
            ev.file_path, ev.start_line, ev.end_line, cell_index=ev.cell_index
        )
        for ev in retrieval_result.evidence
    }

    lines: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for edge in retrieval_result.traversed_edges:
        status = str(edge.get("resolution_status", "")).lower()
        if status != ResolutionStatus.RESOLVED.value:
            continue
        src = str(edge.get("source_id") or edge.get("source", ""))
        tgt = str(edge.get("target_id") or edge.get("target", ""))
        if src not in selected_eids and tgt not in selected_eids:
            continue
        rtype = str(edge.get("relation_type", "")).upper()
        key = (src, rtype, tgt)
        if key in seen:
            continue
        seen.add(key)
        src_lbl = _short_entity_label(src, cite_by_entity)
        tgt_lbl = _short_entity_label(tgt, cite_by_entity)
        lines.append(f"- {src_lbl} --{rtype}--> {tgt_lbl}")
        if len(lines) >= 15:
            break

    if not lines:
        return ""
    return (
        "\n\n## Verified Static Graph Relations\n"
        "Confirmed AST-resolved relationships between retrieved entities:\n"
        + "\n".join(lines)
    )


def _format_unresolved_edge_notes(retrieval_result: RetrievalResult) -> str:
    """Surface unresolved/ambiguous static-analysis edges if present in the trace."""
    caveats: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for edge in retrieval_result.traversed_edges:
        status = str(edge.get("resolution_status", "")).lower()
        if status in (ResolutionStatus.UNRESOLVED.value, ResolutionStatus.AMBIGUOUS.value):
            src = str(edge.get("source_id") or edge.get("source", ""))
            tgt = str(edge.get("raw_target") or edge.get("target_id") or edge.get("target", ""))
            rtype = str(edge.get("relation_type", ""))
            key = (src, rtype, tgt)
            if key not in seen:
                seen.add(key)
                caveats.append(f"- `{src}` --{rtype.upper()}--> `{tgt}` ({status})")
            if len(caveats) >= 8:
                break
    if not caveats:
        return ""
    return (
        "\n\n## Static Analysis Caveats\n"
        "The following traversed relations could not be statically resolved with certainty:\n"
        + "\n".join(caveats)
    )


def build_generation_prompt(
    question: str,
    retrieval_result: RetrievalResult,
    *,
    repo_name: str = "",
) -> tuple[str, str]:
    """
    Build the standardized `(system_prompt, user_prompt)` pair shared by B1–B4, P1, and ablations.

    Keeping the prompt identical across all retrieval strategies ensures that
    end-to-end answer differences reflect retrieval quality rather than prompt tuning.
    """
    repo_line = f"Repository: `{repo_name}`\n" if repo_name else ""
    evidence_text = format_evidence_block(retrieval_result.evidence)
    resolved_text = _format_resolved_edge_notes(retrieval_result)
    caveat_text = _format_unresolved_edge_notes(retrieval_result)

    user_prompt = (
        f"{repo_line}"
        f"Question: {question.strip()}\n\n"
        f"## Retrieved Code Evidence\n"
        f"{evidence_text}"
        f"{resolved_text}"
        f"{caveat_text}\n\n"
        "Provide a clear, structured, grounded answer based strictly on the evidence above, "
        "using bullet points or numbered items and citing EACH referenced symbol or claim with "
        "its exact `[file:Lstart-Lend]` (or `[notebook.ipynb#cellN:Lstart-Lend]`) tag."
    )
    return SYSTEM_PROMPT, user_prompt
