"""Ambience/SFX resolution and FFmpeg audio mixing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from audora.audio.mixer import build_dialogue_track, mix_chapter, mix_project
    from audora.audio.resolver import (
        HybridSoundResolver,
        SoundResolver,
        resolve_project_cues,
    )

__all__ = [
    "HybridSoundResolver",
    "SoundResolver",
    "build_dialogue_track",
    "mix_chapter",
    "mix_project",
    "resolve_project_cues",
]


def __getattr__(name: str) -> Any:
    if name in {"build_dialogue_track", "mix_chapter", "mix_project"}:
        from audora.audio import mixer

        return getattr(mixer, name)
    if name in {"HybridSoundResolver", "SoundResolver", "resolve_project_cues"}:
        from audora.audio import resolver

        return getattr(resolver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
