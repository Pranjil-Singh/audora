"""Text-to-speech providers and synthesis caching."""

from __future__ import annotations

from dotenv import load_dotenv

from audora.tts.base import TTSProvider, TTSVoiceInfo
from audora.tts.cache import AudioCache, compute_line_cache_key


def get_tts_provider(provider_name: str = "kokoro_onnx") -> TTSProvider:
    """Instantiate a TTSProvider by name."""
    load_dotenv()
    resolved = provider_name.strip().lower()
    if resolved == "kokoro_onnx":
        from audora.tts.kokoro_provider import KokoroONNXProvider

        return KokoroONNXProvider()

    raise ValueError(
        f"Unsupported TTS provider '{resolved}'. Supported providers: kokoro_onnx."
    )


__all__ = [
    "AudioCache",
    "TTSProvider",
    "TTSVoiceInfo",
    "compute_line_cache_key",
    "get_tts_provider",
]
