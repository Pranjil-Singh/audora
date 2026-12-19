"""Tests for Audora's local TTS engine, content-addressed cache, and project synthesizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from audora.core.schema import (
    Chapter,
    Character,
    DialogueLine,
    Project,
    VoiceConfig,
)
from audora.tts import get_tts_provider
from audora.tts.base import TTSProvider, TTSVoiceInfo
from audora.tts.cache import AudioCache, compute_line_cache_key
from audora.tts.kokoro_provider import KokoroONNXProvider
from audora.tts.synthesizer import synthesize_project


class MockTTSProvider(TTSProvider):
    """Fast deterministic in-memory TTS provider for offline unit tests."""

    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self.calls: list[tuple[str, str, str]] = []

    def list_voices(self) -> list[TTSVoiceInfo]:
        return [
            TTSVoiceInfo(id="af_heart", name="Heart", gender="female", language="en-us"),
            TTSVoiceInfo(id="am_michael", name="Michael", gender="male", language="en-us"),
        ]

    def synthesize(
        self,
        text: str,
        voice_config: VoiceConfig,
        emotion: str = "neutral",
    ) -> tuple[np.ndarray, int]:
        self.calls.append((text, voice_config.voice_id, emotion))
        t = np.linspace(0.0, 0.05, int(self.sample_rate * 0.05), endpoint=False)
        freq = 440.0 if voice_config.voice_id == "af_heart" else 330.0
        samples = (0.1 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        return samples, self.sample_rate


def _sample_project() -> Project:
    return Project(
        title="Harbor Shadows",
        author="A. Novelist",
        characters={
            "narrator": Character(
                id="narrator",
                name="Narrator",
                aliases=[],
                gender="neutral",
                age_range="adult",
                personality="calm storyteller",
                voice=VoiceConfig(voice_id="af_heart"),
            ),
            "holmes": Character(
                id="holmes",
                name="Sherlock Holmes",
                aliases=["Holmes"],
                gender="male",
                age_range="30s",
                personality="analytical",
                voice=VoiceConfig(voice_id="am_michael"),
            ),
        },
        chapters=[
            Chapter(
                index=1,
                title="Chapter 1",
                lines=[
                    DialogueLine(
                        id="ch1_l0001",
                        speaker_id="narrator",
                        text="All day the wind had screamed.",
                        normalized_text="All day the wind had screamed.",
                        emotion="somber",
                    ),
                    DialogueLine(
                        id="ch1_l0002",
                        speaker_id="holmes",
                        text="Except yourself I have none.",
                        normalized_text="Except yourself I have none.",
                        emotion="firm",
                    ),
                    DialogueLine(
                        id="ch1_l0003",
                        speaker_id="holmes",
                        text="I do not encourage visitors.",
                        normalized_text="I do not encourage visitors.",
                        emotion="neutral",
                    ),
                ],
                scene_cues=[],
            )
        ],
    )


def test_compute_line_cache_key_sensitivity_and_determinism() -> None:
    base_voice = VoiceConfig(voice_id="af_heart", speed=1.0, pitch=0.0)
    base_key = compute_line_cache_key("Hello world.", base_voice, "neutral")

    assert len(base_key) == 16
    assert base_key == compute_line_cache_key(
        "Hello world.",
        VoiceConfig(voice_id="af_heart", speed=1.0, pitch=0.0),
        "neutral",
    )

    assert compute_line_cache_key("Hello world!", base_voice, "neutral") != base_key
    assert (
        compute_line_cache_key(
            "Hello world.",
            VoiceConfig(voice_id="am_michael", speed=1.0, pitch=0.0),
            "neutral",
        )
        != base_key
    )
    assert (
        compute_line_cache_key(
            "Hello world.",
            VoiceConfig(voice_id="af_heart", speed=1.1, pitch=0.0),
            "neutral",
        )
        != base_key
    )
    assert compute_line_cache_key("Hello world.", base_voice, "tense") != base_key


def test_audio_cache_wav_round_trip(tmp_path: Path) -> None:
    cache = AudioCache(tmp_path / "audio_cache")
    key = "0123456789abcdef"
    samples = np.array([0.0, 0.25, -0.25, 0.5], dtype=np.float32)

    assert not cache.exists(key)
    saved = cache.save_wav(key, samples, 24000)
    assert saved == cache.get_path(key)
    assert cache.exists(key)

    loaded_samples, loaded_sr = cache.load_wav(key)
    assert loaded_sr == 24000
    assert loaded_samples.dtype == np.float32
    assert loaded_samples.ndim == 1
    assert np.allclose(loaded_samples, samples, atol=1e-5)


def test_synthesize_project_caches_and_resynthesizes_only_edited_character(
    tmp_path: Path,
) -> None:
    project_path = tmp_path / "project.json"
    cache = AudioCache(tmp_path / "cache" / "audio")
    provider = MockTTSProvider()

    project = _sample_project()
    project.save_json(project_path)

    # First run: synthesizes all 3 lines
    stats1 = synthesize_project(project, provider, cache, project_path=project_path)
    assert stats1 == {"synthesized": 3, "cached": 0, "total": 3}
    assert len(provider.calls) == 3

    reloaded = Project.load_json(project_path)
    for line in reloaded.chapters[0].lines:
        assert line.audio_cache_key is not None
        assert cache.exists(line.audio_cache_key)

    # Second run: everything hits cache
    stats2 = synthesize_project(reloaded, provider, cache, project_path=project_path)
    assert stats2 == {"synthesized": 0, "cached": 3, "total": 3}
    assert len(provider.calls) == 3

    # Edit only Holmes's voice_id: only Holmes's 2 lines should re-synthesize
    reloaded.characters["holmes"].voice.voice_id = "bm_george"
    stats3 = synthesize_project(reloaded, provider, cache, project_path=project_path)
    assert stats3 == {"synthesized": 2, "cached": 1, "total": 3}
    assert len(provider.calls) == 5
    assert all(call[1] == "bm_george" for call in provider.calls[-2:])


def test_tts_provider_factory_and_kokoro_models_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AUDORA_MODELS_DIR", str(tmp_path / "custom_kokoro"))
    provider = KokoroONNXProvider()
    assert provider.models_dir == tmp_path / "custom_kokoro"
    assert provider.model_path == tmp_path / "custom_kokoro" / "kokoro-v1.0.onnx"
    assert provider.voices_path == tmp_path / "custom_kokoro" / "voices-v1.0.bin"

    with pytest.raises(ValueError, match="Unsupported TTS provider"):
        get_tts_provider("nonexistent_tts")
