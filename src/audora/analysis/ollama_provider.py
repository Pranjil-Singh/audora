"""Local Ollama LLMProvider implementation using httpx."""

from __future__ import annotations

import os
from typing import Optional

import httpx

from audora.analysis.base import ChunkAnalysisResult, LLMProvider
from audora.analysis.prompts import SYSTEM_PROMPT, build_user_prompt
from audora.core.schema import Character


class OllamaProvider(LLMProvider):
    """Local CPU/GPU LLM provider backed by an Ollama /api/chat endpoint."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 120.0,
    ) -> None:
        raw_url = (base_url or os.getenv("OLLAMA_BASE_URL") or "").strip()
        self.base_url = (raw_url or "http://localhost:11434").rstrip("/")
        self.model = (model or os.getenv("OLLAMA_MODEL") or "").strip() or "qwen2.5:7b"
        self.timeout = timeout

    def analyze_chunk(
        self,
        chunk_text: str,
        known_characters: list[Character],
    ) -> ChunkAnalysisResult:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(chunk_text, known_characters)},
            ],
            "format": ChunkAnalysisResult.model_json_schema(),
            "stream": False,
            "options": {"temperature": 0.2},
        }

        response = httpx.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        content = data.get("message", {}).get("content", "")
        if not content:
            raise RuntimeError("Ollama returned an empty response for chunk analysis.")
        return ChunkAnalysisResult.model_validate_json(content)
