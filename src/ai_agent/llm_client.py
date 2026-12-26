"""Unified LLM client supporting OpenAI, Groq/OpenAI-compatible endpoints, Ollama, and offline fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from src.config import Settings, settings as default_settings

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    text: str
    used_external_llm: bool
    provider: str
    model: str
    error: str = ""


class LLMClient:
    """Safe wrapper around OpenAI-compatible chat APIs with deterministic graceful fallback."""

    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or default_settings

    @property
    def is_configured(self) -> bool:
        return self.cfg.has_external_llm

    @property
    def active_provider_label(self) -> str:
        if not self.is_configured:
            return "Grounded Local Agent (No API Key)"
        if self.cfg.llm_provider == "ollama":
            return f"Ollama ({self.cfg.ollama_model})"
        return f"{self.cfg.llm_provider.title()} ({self.cfg.openai_model})"

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> LLMResponse:
        if not self.is_configured:
            return LLMResponse(
                text="",
                used_external_llm=False,
                provider="local-agent",
                model="deterministic-analytical-v1",
            )

        try:
            from openai import OpenAI

            if self.cfg.llm_provider == "ollama":
                client = OpenAI(base_url=self.cfg.ollama_base_url, api_key="ollama", timeout=20.0)
                model = self.cfg.ollama_model
            else:
                kwargs: dict[str, object] = {"api_key": self.cfg.openai_api_key, "timeout": 20.0}
                if self.cfg.openai_base_url:
                    kwargs["base_url"] = self.cfg.openai_base_url
                client = OpenAI(**kwargs)
                model = self.cfg.openai_model

            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = (resp.choices[0].message.content or "").strip()
            return LLMResponse(
                text=content,
                used_external_llm=bool(content),
                provider=self.cfg.llm_provider,
                model=model,
            )
        except Exception as exc:
            logger.warning("External LLM call failed, falling back to grounded local engine: %s", exc)
            return LLMResponse(
                text="",
                used_external_llm=False,
                provider="local-agent",
                model="deterministic-analytical-v1",
                error=str(exc),
            )
