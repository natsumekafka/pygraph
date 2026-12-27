"""Asynchronous LLM client backed by Ollama."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from pygraph.config import get_settings


class LLMClient:
    """
    Async LLM client using local Ollama.

    Usage::

        client = LLMClient()
        response = await client.complete("Explain this function...")
    """

    def __init__(self) -> None:
        cfg = get_settings()
        self.model = cfg.llm.model
        self.base_url = cfg.ollama.base_url
        self.timeout = cfg.ollama.timeout
        self.temperature = cfg.llm.temperature
        self.seed = cfg.llm.seed
        self.num_ctx = cfg.llm.num_ctx
        self.max_tokens = cfg.llm.max_tokens

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def complete(
        self,
        prompt: str,
        system: str = "",
        *,
        think: bool = False,
    ) -> str:
        """Send a prompt to Ollama and return the response text."""
        est_input_tokens = max(1, (len(system) + len(prompt)) // 4)
        if est_input_tokens + self.max_tokens > self.num_ctx:
            logger.warning(
                f"Estimated prompt (~{est_input_tokens} tok) + max_tokens ({self.max_tokens}) "
                f"exceeds num_ctx ({self.num_ctx}) for model={self.model!r}; "
                "Ollama may truncate the input context."
            )
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            payload: dict = {
                "model": self.model,
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "seed": self.seed,
                    "num_predict": self.max_tokens,
                    "num_ctx": self.num_ctx,
                },
            }
            if "qwen3" in self.model.lower():
                payload["think"] = think
            if system:
                # Use chat API with system message for better results
                payload["messages"] = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ]
                endpoint = f"{self.base_url}/api/chat"
                resp = await client.post(endpoint, json=payload)
                resp.raise_for_status()
                return resp.json().get("message", {}).get("content", "")
            else:
                payload["prompt"] = prompt
                endpoint = f"{self.base_url}/api/generate"
                resp = await client.post(endpoint, json=payload)
                resp.raise_for_status()
                return resp.json().get("response", "")

    async def stream_complete(
        self,
        prompt: str,
        system: str = "",
        *,
        think: bool = False,
    ) -> AsyncIterator[str]:
        """Stream response tokens incrementally from local Ollama (`stream=True`)."""
        payload: dict = {
            "model": self.model,
            "stream": True,
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_predict": self.max_tokens,
                "num_ctx": self.num_ctx,
                "repeat_penalty": 1.15,
                "repeat_last_n": 128,
            },
        }
        if "qwen3" in self.model.lower():
            payload["think"] = think

        if system:
            payload["messages"] = [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ]
            endpoint = f"{self.base_url}/api/chat"
        else:
            payload["prompt"] = prompt
            endpoint = f"{self.base_url}/api/generate"

        async with (
            httpx.AsyncClient(timeout=self.timeout) as client,
            client.stream("POST", endpoint, json=payload) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                token = (
                    chunk.get("message", {}).get("content", "")
                    if system
                    else chunk.get("response", "")
                )
                if token:
                    yield str(token)
                if chunk.get("done"):
                    break

    async def list_models(self) -> list[str]:
        """Return list of locally available Ollama models."""
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", [])]

    async def is_available(self) -> bool:
        """Check if Ollama server is running and reachable."""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False

    async def unload(self) -> None:
        """Release the LLM model from Ollama VRAM (`keep_alive=0`)."""
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                await client.post(
                    f"{self.base_url}/api/generate",
                    json={"model": self.model, "keep_alive": 0},
                )
        except Exception:
            pass
