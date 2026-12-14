"""Generation package — LLM client, standardized prompts, abstention, and citation validation."""

from .answerer import (
    AbstentionConfig,
    AnswerCategory,
    AnswerGenerator,
    AnswerResult,
    CitationRecord,
    CitationValidationReport,
    evaluate_abstention_gate,
    extract_citations,
    sanitize_invalid_citations,
    strip_thinking_blocks,
    validate_citations,
)
from .llm_client import LLMClient
from .prompt import (
    SYSTEM_PROMPT,
    build_generation_prompt,
    format_citation,
    format_evidence_block,
)

__all__ = [
    "AbstentionConfig",
    "AnswerCategory",
    "AnswerGenerator",
    "AnswerResult",
    "CitationRecord",
    "CitationValidationReport",
    "LLMClient",
    "SYSTEM_PROMPT",
    "build_generation_prompt",
    "evaluate_abstention_gate",
    "extract_citations",
    "format_citation",
    "format_evidence_block",
    "sanitize_invalid_citations",
    "strip_thinking_blocks",
    "validate_citations",
]
