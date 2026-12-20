"""Unit tests for application configuration and LLM client settings wiring."""

from __future__ import annotations

from unittest.mock import patch

from pygraph.config import LLMSettings, RetrievalSettings, Settings
from pygraph.generation.llm_client import LLMClient


def test_default_settings_satisfy_context_window_budget():
    settings = Settings(_env_file=None)
    assert settings.llm.num_ctx == 8192
    assert settings.llm.max_tokens == 2048
    assert settings.retrieval.top_k == 10
    assert settings.retrieval.max_hops == 1
    assert settings.retrieval.max_graph_nodes == 30
    assert settings.retrieval.context_token_budget == 4500
    assert (
        settings.retrieval.context_token_budget + settings.llm.max_tokens
        < settings.llm.num_ctx
    )


def test_settings_warns_when_budget_exceeds_num_ctx():
    with patch("pygraph.config.logger.warning") as mock_warn:
        Settings(
            _env_file=None,
            llm=LLMSettings(num_ctx=4096, max_tokens=2048),
            retrieval=RetrievalSettings(context_token_budget=4500),
        )
    mock_warn.assert_called_once()
    assert "num_ctx" in mock_warn.call_args[0][0]


def test_llm_client_reads_num_ctx_from_settings():
    custom = Settings(
        _env_file=None,
        llm=LLMSettings(model="qwen2.5-coder:3b", num_ctx=12288, max_tokens=1024),
    )
    with patch("pygraph.generation.llm_client.get_settings", return_value=custom):
        client = LLMClient()
    assert client.num_ctx == 12288
    assert client.max_tokens == 1024
