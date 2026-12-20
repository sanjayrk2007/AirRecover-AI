"""Production Ollama adapter for Qwen3.5-4B recovery explanations.

This module provides a thin, configurable adapter around `OllamaClient` from
`src.assistant.llm_benchmark`. LLM invocation is disabled by default and must
be explicitly enabled via `OllamaConfig(enabled=True)` or environment
variables (`AIRRECOVER_LLM_ENABLED=true`).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import requests

from src.assistant.llm_benchmark import OllamaClient, OllamaInvocation


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class OllamaConfig:
    """Configuration for production Ollama LLM invocation."""

    enabled: bool = False
    model: str = "qwen3.5:4b"
    endpoint: str = "http://localhost:11434"
    timeout_sec: float = 30.0
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 1
    num_ctx: int = 4096
    num_predict: int = 1024
    think: bool | str | None = False

    @classmethod
    def from_env(cls) -> OllamaConfig:
        """Load configuration from environment variables, disabled by default."""
        timeout_raw = os.environ.get("AIRRECOVER_OLLAMA_TIMEOUT_SEC")
        timeout_sec = float(timeout_raw) if timeout_raw is not None else 30.0
        return cls(
            enabled=_parse_bool_env("AIRRECOVER_LLM_ENABLED", default=False),
            model=os.environ.get("AIRRECOVER_OLLAMA_MODEL", "qwen3.5:4b"),
            endpoint=os.environ.get("AIRRECOVER_OLLAMA_ENDPOINT", "http://localhost:11434"),
            timeout_sec=timeout_sec,
        )


class OllamaAdapter:
    """Safe production adapter for invoking Ollama."""

    def __init__(self, config: OllamaConfig | None = None) -> None:
        self.config = config or OllamaConfig.from_env()
        self._client = OllamaClient(
            endpoint=self.config.endpoint,
            timeout_sec=self.config.timeout_sec,
        )

    def probe(self, timeout_sec: float = 2.0) -> dict[str, Any]:
        """Check whether Ollama is reachable and the configured model is available.

        Never invokes generation and never raises on transport/parse errors.
        """
        if not self.config.enabled:
            return {
                "configured": False,
                "reachable": None,
                "model_available": None,
                "model": self.config.model,
            }
        try:
            resp = requests.get(f"{self.config.endpoint.rstrip('/')}/api/tags", timeout=timeout_sec)
            if not resp.ok:
                return {
                    "configured": True,
                    "reachable": True,
                    "model_available": False,
                    "model": self.config.model,
                    "error": f"HTTP {resp.status_code}",
                }
            data = resp.json()
            models = data.get("models", []) if isinstance(data, dict) else []
            names = {
                str(m.get("name") or m.get("model") or "")
                for m in models
                if isinstance(m, dict)
            }
            target = self.config.model
            available = target in names or (":" not in target and f"{target}:latest" in names)
            return {
                "configured": True,
                "reachable": True,
                "model_available": available,
                "model": target,
            }
        except (requests.RequestException, ValueError) as exc:
            return {
                "configured": True,
                "reachable": False,
                "model_available": False,
                "model": self.config.model,
                "error": str(exc),
            }

    def select_records(self, system_prompt, user_prompt, schema, limit):
        return self.generate_explanation(
            system_prompt, user_prompt, schema=schema, budget=64 + 8 * limit
        )

    def generate_explanation(
        self,
        system_prompt: str,
        user_prompt: str,
        *, schema=None, budget=None,
    ) -> OllamaInvocation:
        """Invoke Ollama to generate a structured explanation.

        Never raises on transport, timeout, or HTTP errors; instead returns
        an `OllamaInvocation` with `error` populated.
        """
        try:
            return self._client.generate(
                model=self.config.model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                num_ctx=self.config.num_ctx,
                num_predict=min(budget, self.config.num_predict) if budget else self.config.num_predict,
                **({"response_format": schema} if schema else {}),
                think=self.config.think,
            )
        except Exception as exc:  # pragma: no cover - defensive guard
            return OllamaInvocation(
                model=self.config.model,
                endpoint=self.config.endpoint,
                status_code=None,
                raw_response="",
                thinking_response=None,
                done_reason=None,
                response_json=None,
                total_latency_sec=0.0,
                prompt_eval_count=None,
                eval_count=None,
                total_duration_ns=None,
                load_duration_ns=None,
                prompt_eval_duration_ns=None,
                eval_duration_ns=None,
                error=f"Ollama adapter error: {exc}",
            )
