"""Content-addressed WAV audio cache for synthesized dialogue lines."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from audora.core.schema import VoiceConfig


def compute_line_cache_key(text: str, voice: VoiceConfig, emotion: str) -> str:
    """Compute a deterministic 16-hex-char SHA-256 cache key for a line's audio."""
    payload = json.dumps(
        [
            text,
            voice.provider,
            voice.voice_id,
            float(voice.speed),
            float(voice.pitch),
            emotion,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class AudioCache:
    """Disk-backed WAV cache keyed by content hash."""

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)

    def get_path(self, key: str) -> Path:
        """Return the WAV file path for a given cache key."""
        return self.cache_dir / f"{key}.wav"

    def exists(self, key: str) -> bool:
        """Check whether a cached WAV file exists on disk."""
        return self.get_path(key).is_file()

    def save_wav(self, key: str, samples: np.ndarray, sample_rate: int) -> Path:
        """Persist mono float32 audio samples as a WAV file and return its path."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self.get_path(key)
        data = np.asarray(samples, dtype=np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1).astype(np.float32)
        sf.write(str(target), data, int(sample_rate), subtype="FLOAT")
        return target

    def load_wav(self, key: str) -> tuple[np.ndarray, int]:
        """Load cached WAV audio as mono float32 samples and sample rate."""
        source = self.get_path(key)
        data, sample_rate = sf.read(str(source), dtype="float32")
        samples = np.asarray(data, dtype=np.float32)
        if samples.ndim > 1:
            samples = samples.mean(axis=1).astype(np.float32)
        return samples, int(sample_rate)
