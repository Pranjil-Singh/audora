"""Abstract base classes and metadata models for Audora TTS providers."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from pydantic import BaseModel

from audora.core.schema import VoiceConfig


class TTSVoiceInfo(BaseModel):
    """Metadata describing an available TTS voice."""

    id: str
    name: str
    gender: str
    language: str


class TTSProvider(ABC):
    """Abstract interface for local or cloud text-to-speech providers."""

    @abstractmethod
    def list_voices(self) -> list[TTSVoiceInfo]:
        """Return available voices supported by this provider."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        voice_config: VoiceConfig,
        emotion: str = "neutral",
    ) -> tuple[np.ndarray, int]:
        """Synthesize text into a mono float32 numpy array and integer sample rate."""
