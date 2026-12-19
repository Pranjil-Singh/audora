"""Pydantic v2 data schema for Audora's intermediate project.json script."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field


class VoiceConfig(BaseModel):
    """Voice synthesis parameters for a character."""

    provider: str = "kokoro_onnx"
    voice_id: str
    speed: float = 1.0
    pitch: float = 0.0


class Character(BaseModel):
    """A speaker or narrator in the audiobook."""

    id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    gender: str
    age_range: str
    personality: str
    voice: VoiceConfig


class SceneCue(BaseModel):
    """Background ambience, sound effect, or music cue anchored to dialogue lines."""

    id: str
    cue_type: Literal["ambience", "sfx", "music"]
    start_line_id: str
    end_line_id: Optional[str] = None
    description: str
    asset_path: Optional[str] = None
    volume_db: float = -16.0
    loop: bool = True


class DialogueLine(BaseModel):
    """A single narrated or spoken line within a chapter."""

    id: str
    speaker_id: str
    text: str
    normalized_text: Optional[str] = None
    emotion: str = "neutral"
    pause_after_ms: int = 350
    audio_cache_key: Optional[str] = None


class Chapter(BaseModel):
    """A single book chapter containing ordered dialogue lines and scene cues."""

    index: int
    title: str
    lines: list[DialogueLine] = Field(default_factory=list)
    scene_cues: list[SceneCue] = Field(default_factory=list)


class Project(BaseModel):
    """Root Audora project model serialized as project.json."""

    schema_version: str = "1.0"
    title: str
    author: str
    characters: dict[str, Character] = Field(default_factory=dict)
    chapters: list[Chapter] = Field(default_factory=list)

    def save_json(self, path: str | Path) -> Path:
        """Serialize the project to a UTF-8 JSON file and return the target path."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> Project:
        """Load and validate a Project instance from a JSON file."""
        source = Path(path)
        return cls.model_validate_json(source.read_text(encoding="utf-8"))
