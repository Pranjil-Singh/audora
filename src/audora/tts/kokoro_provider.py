"""Local CPU-friendly Kokoro ONNX TTS provider with automatic model download."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
from kokoro_onnx import Kokoro

from audora.core.schema import VoiceConfig
from audora.tts.base import TTSProvider, TTSVoiceInfo

_RELEASE_BASE_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
)
_MODEL_FILENAME = "kokoro-v1.0.onnx"
_VOICES_FILENAME = "voices-v1.0.bin"
_DEFAULT_VOICE_ID = "af_heart"

_EMOTION_SPEED_MAP: dict[str, float] = {
    "somber": 0.95,
    "sad": 0.95,
    "thoughtful": 0.95,
    "melancholy": 0.95,
    "weary": 0.95,
    "whispered": 0.95,
    "tense": 1.05,
    "excited": 1.05,
    "urgent": 1.05,
    "anxious": 1.05,
    "angry": 1.05,
}

_LANGUAGE_PREFIX_MAP: dict[str, str] = {
    "a": "en-us",
    "b": "en-gb",
}

_BUILTIN_ENGLISH_VOICE_IDS: tuple[str, ...] = (
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_heart",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
)


def _download_file(url: str, destination: Path) -> None:
    """Stream a file download to a temporary path and rename atomically on completion."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")

    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as response:
        response.raise_for_status()
        total_bytes = int(response.headers.get("content-length", "0") or 0)
        downloaded = 0

        with tmp_path.open("wb") as handle:
            for chunk in response.iter_bytes(chunk_size=1024 * 256):
                handle.write(chunk)
                downloaded += len(chunk)
                if total_bytes > 0:
                    pct = (downloaded / total_bytes) * 100.0
                    mb_done = downloaded / (1024 * 1024)
                    mb_total = total_bytes / (1024 * 1024)
                    sys.stderr.write(
                        f"\rDownloading {destination.name}: {mb_done:.1f}/{mb_total:.1f} MB ({pct:.1f}%)"
                    )
                    sys.stderr.flush()

        if total_bytes > 0:
            sys.stderr.write("\n")
            sys.stderr.flush()

    tmp_path.replace(destination)


def _voice_info_from_id(voice_id: str) -> TTSVoiceInfo | None:
    """Convert a Kokoro voice identifier (e.g. 'af_heart') into TTSVoiceInfo if English."""
    if len(voice_id) < 3 or "_" not in voice_id:
        return None
    lang_code = voice_id[0].lower()
    language = _LANGUAGE_PREFIX_MAP.get(lang_code)
    if language is None:
        return None

    gender_code = voice_id[1].lower()
    gender = "female" if gender_code == "f" else "male" if gender_code == "m" else "unknown"
    raw_name = voice_id.split("_", 1)[1].replace("_", " ").strip()
    display_name = raw_name.title() if raw_name else voice_id

    return TTSVoiceInfo(
        id=voice_id,
        name=display_name,
        gender=gender,
        language=language,
    )


class KokoroONNXProvider(TTSProvider):
    """Local CPU-first TTS provider powered by kokoro-onnx."""

    def __init__(self, models_dir: Optional[Path | str] = None) -> None:
        resolved_dir = str(models_dir or os.getenv("AUDORA_MODELS_DIR") or "").strip()
        self.models_dir = Path(resolved_dir or "models/kokoro")
        self._kokoro: Optional[Kokoro] = None

    @property
    def model_path(self) -> Path:
        return self.models_dir / _MODEL_FILENAME

    @property
    def voices_path(self) -> Path:
        return self.models_dir / _VOICES_FILENAME

    def _ensure_loaded(self) -> Kokoro:
        if self._kokoro is not None:
            return self._kokoro

        if not self.model_path.is_file():
            _download_file(f"{_RELEASE_BASE_URL}/{_MODEL_FILENAME}", self.model_path)
        if not self.voices_path.is_file():
            _download_file(f"{_RELEASE_BASE_URL}/{_VOICES_FILENAME}", self.voices_path)

        self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))
        return self._kokoro

    def list_voices(self) -> list[TTSVoiceInfo]:
        if self._kokoro is not None or (
            self.model_path.is_file() and self.voices_path.is_file()
        ):
            voice_ids = sorted(self._ensure_loaded().get_voices())
        else:
            voice_ids = list(_BUILTIN_ENGLISH_VOICE_IDS)

        voices: list[TTSVoiceInfo] = []
        for voice_id in voice_ids:
            info = _voice_info_from_id(voice_id)
            if info is not None:
                voices.append(info)
        return voices

    def synthesize(
        self,
        text: str,
        voice_config: VoiceConfig,
        emotion: str = "neutral",
    ) -> tuple[np.ndarray, int]:
        kokoro = self._ensure_loaded()
        available = set(kokoro.get_voices())

        voice_id = voice_config.voice_id
        if voice_id not in available:
            voice_id = (
                _DEFAULT_VOICE_ID
                if _DEFAULT_VOICE_ID in available
                else next(iter(sorted(available)), _DEFAULT_VOICE_ID)
            )

        emotion_factor = _EMOTION_SPEED_MAP.get(emotion.strip().lower(), 1.0)
        effective_speed = max(0.5, min(2.0, float(voice_config.speed) * emotion_factor))
        lang = "en-gb" if voice_id.startswith("b") else "en-us"

        samples, sample_rate = kokoro.create(
            text=text,
            voice=voice_id,
            speed=effective_speed,
            lang=lang,
        )
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1).astype(np.float32)
        return audio, int(sample_rate)
