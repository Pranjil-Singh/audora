"""Abstract base classes and intermediate chunk extraction schemas for LLM analysis."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal, Optional

from pydantic import BaseModel, Field

from audora.core.schema import Character


class ExtractedCharacter(BaseModel):
    """Character metadata extracted by an LLM from a text chunk."""

    id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    gender: str
    age_range: str
    personality: str


class ExtractedLine(BaseModel):
    """A single narration or dialogue line extracted from a text chunk."""

    speaker_id: str
    text: str
    emotion: str = "neutral"
    pause_after_ms: int = 350


class ExtractedCue(BaseModel):
    """An ambience, SFX, or music cue anchored to 0-based line indices in a chunk."""

    cue_type: Literal["ambience", "sfx", "music"]
    start_line_index: int
    end_line_index: Optional[int] = None
    description: str
    loop: bool = True


class ChunkAnalysisResult(BaseModel):
    """Structured extraction output returned by an LLMProvider for a single chunk."""

    characters: list[ExtractedCharacter] = Field(default_factory=list)
    lines: list[ExtractedLine] = Field(default_factory=list)
    scene_cues: list[ExtractedCue] = Field(default_factory=list)


class LLMProvider(ABC):
    """Abstract interface for LLM providers that analyze book chunks."""

    @abstractmethod
    def analyze_chunk(
        self,
        chunk_text: str,
        known_characters: list[Character],
    ) -> ChunkAnalysisResult:
        """Analyze a chunk of prose into characters, spoken lines, and scene cues."""
