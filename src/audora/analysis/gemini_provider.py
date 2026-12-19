"""Gemini LLMProvider implementation using the official google-genai SDK."""

from __future__ import annotations

import os
from typing import Optional

from google import genai
from google.genai import types

from audora.analysis.base import ChunkAnalysisResult, LLMProvider
from audora.analysis.prompts import SYSTEM_PROMPT, build_user_prompt
from audora.core.schema import Character


class GeminiProvider(LLMProvider):
    """Cloud LLM provider backed by Google Gemini structured outputs."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY is required for GeminiProvider. Set it in your environment or .env file."
            )
        self.model = (model or os.getenv("GEMINI_MODEL") or "").strip() or "gemini-2.5-flash"
        self.client = genai.Client(api_key=resolved_key)

    def analyze_chunk(
        self,
        chunk_text: str,
        known_characters: list[Character],
    ) -> ChunkAnalysisResult:
        user_prompt = build_user_prompt(chunk_text, known_characters)
        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=ChunkAnalysisResult,
                temperature=0.2,
            ),
        )

        if getattr(response, "parsed", None) is not None:
            return ChunkAnalysisResult.model_validate(response.parsed)
        if response.text:
            return ChunkAnalysisResult.model_validate_json(response.text)
        raise RuntimeError("Gemini returned an empty response for chunk analysis.")
