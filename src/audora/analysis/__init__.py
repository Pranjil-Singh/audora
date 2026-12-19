"""LLM analysis and script extraction."""

from __future__ import annotations

import os
from typing import Optional

from dotenv import load_dotenv

from audora.analysis.base import (
    ChunkAnalysisResult,
    ExtractedCharacter,
    ExtractedCue,
    ExtractedLine,
    LLMProvider,
)


def get_llm_provider(provider_name: Optional[str] = None) -> LLMProvider:
    """Instantiate an LLMProvider from explicit name or LLM_PROVIDER in .env/env."""
    load_dotenv()
    resolved = (provider_name or os.getenv("LLM_PROVIDER") or "gemini").strip().lower()

    if resolved == "gemini":
        from audora.analysis.gemini_provider import GeminiProvider

        return GeminiProvider()
    if resolved == "ollama":
        from audora.analysis.ollama_provider import OllamaProvider

        return OllamaProvider()

    raise ValueError(
        f"Unsupported LLM provider '{resolved}'. Supported providers: gemini, ollama."
    )


__all__ = [
    "ChunkAnalysisResult",
    "ExtractedCharacter",
    "ExtractedCue",
    "ExtractedLine",
    "LLMProvider",
    "get_llm_provider",
]
