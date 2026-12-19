"""Offline end-to-end tests for HybridSoundResolver and FFmpeg audio mixing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audora.audio.mixer import build_dialogue_track, mix_chapter, mix_project
from audora.audio.resolver import HybridSoundResolver, resolve_project_cues
from audora.core.schema import (
    Chapter,
    Character,
    DialogueLine,
    Project,
    SceneCue,
    VoiceConfig,
)
from audora.tts.cache import AudioCache


def _sine_clip(duration_sec: float, freq_hz: float, sample_rate: int = 24000) -> np.ndarray:
    n = int(round(duration_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    return (0.2 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_hybrid_sound_resolver_override_and_procedural_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("FREESOUND_API_KEY", raising=False)
    resolver = HybridSoundResolver()
    sfx_cache = tmp_path / "sfx_cache"

    # Manual override
    manual_wav = tmp_path / "manual_bell.wav"
    sf.write(str(manual_wav), _sine_clip(0.2, 660.0), 24000, subtype="FLOAT")
    override_cue = SceneCue(
        id="c1",
        cue_type="sfx",
        start_line_id="ch1_l0001",
        description="brass doorbell",
        asset_path=str(manual_wav),
        loop=False,
    )
    assert resolver.resolve(override_cue, sfx_cache) == manual_wav

    # Procedural fallback for rain ambience and footsteps SFX
    rain_cue = SceneCue(
        id="c2",
        cue_type="ambience",
        start_line_id="ch1_l0001",
        end_line_id="ch1_l0002",
        description="steady heavy rain and wind against windows",
        loop=True,
    )
    bell_cue = SceneCue(
        id="c3",
        cue_type="sfx",
        start_line_id="ch1_l0002",
        description="sharp ring at the doorbell",
        loop=False,
    )
    steps_cue = SceneCue(
        id="c4",
        cue_type="sfx",
        start_line_id="ch1_l0002",
        description="footsteps and knock at the door",
        loop=False,
    )

    for cue in (rain_cue, bell_cue, steps_cue):
        resolved = resolver.resolve(cue, sfx_cache)
        assert resolved is not None
        assert resolved.is_file()
        data, sr = sf.read(str(resolved), dtype="float32")
        assert sr == 24000
        assert len(data) > 0


def test_resolve_project_cues_populates_asset_paths_and_saves_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("FREESOUND_API_KEY", raising=False)
    project_path = tmp_path / "project.json"
    project = Project(
        title="Test Story",
        author="Author",
        characters={
            "narrator": Character(
                id="narrator",
                name="Narrator",
                gender="neutral",
                age_range="adult",
                personality="calm",
                voice=VoiceConfig(voice_id="af_heart"),
            )
        },
        chapters=[
            Chapter(
                index=1,
                title="Chapter 1",
                lines=[
                    DialogueLine(
                        id="ch1_l0001",
                        speaker_id="narrator",
                        text="Wind rattled the window.",
                        audio_cache_key="line1",
                    )
                ],
                scene_cues=[
                    SceneCue(
                        id="ch1_c001",
                        cue_type="ambience",
                        start_line_id="ch1_l0001",
                        description="howling wind outside",
                        loop=True,
                    )
                ],
            )
        ],
    )

    resolved_count = resolve_project_cues(
        project=project,
        cache_dir=tmp_path / "sfx",
        project_path=project_path,
    )
    assert resolved_count == 1
    assert project_path.is_file()

    reloaded = Project.load_json(project_path)
    asset_path = reloaded.chapters[0].scene_cues[0].asset_path
    assert asset_path is not None
    assert Path(asset_path).is_file()


def test_build_dialogue_track_accurate_timings_and_resampling(tmp_path: Path) -> None:
    cache = AudioCache(tmp_path / "tts_cache")
    cache.save_wav("k1", _sine_clip(0.5, 220.0, sample_rate=24000), 24000)
    cache.save_wav("k2", _sine_clip(0.4, 330.0, sample_rate=16000), 16000)

    chapter = Chapter(
        index=1,
        title="Chapter 1",
        lines=[
            DialogueLine(
                id="ch1_l0001",
                speaker_id="narrator",
                text="Line one.",
                pause_after_ms=250,
                audio_cache_key="k1",
            ),
            DialogueLine(
                id="ch1_l0002",
                speaker_id="narrator",
                text="Line two.",
                pause_after_ms=100,
                audio_cache_key="k2",
            ),
        ],
    )

    samples, timings = build_dialogue_track(chapter, cache, target_sr=24000)

    assert samples.dtype == np.float32
    assert timings["ch1_l0001"][0] == pytest.approx(0.0, abs=1e-4)
    assert timings["ch1_l0001"][1] == pytest.approx(0.5, abs=1e-4)
    assert timings["ch1_l0002"][0] == pytest.approx(0.75, abs=1e-4)
    assert timings["ch1_l0002"][1] == pytest.approx(1.15, abs=1e-4)
    assert len(samples) / 24000 == pytest.approx(1.25, abs=1e-3)


def test_mix_chapter_dialogue_only_and_with_sidechain_cues(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("FREESOUND_API_KEY", raising=False)
    cache = AudioCache(tmp_path / "tts_cache")
    cache.save_wav("k1", _sine_clip(0.6, 220.0), 24000)
    cache.save_wav("k2", _sine_clip(0.6, 280.0), 24000)

    dialogue_only_chapter = Chapter(
        index=1,
        title="Dialogue Only",
        lines=[
            DialogueLine(
                id="ch1_l0001",
                speaker_id="narrator",
                text="First line.",
                pause_after_ms=200,
                audio_cache_key="k1",
            ),
            DialogueLine(
                id="ch1_l0002",
                speaker_id="narrator",
                text="Second line.",
                pause_after_ms=200,
                audio_cache_key="k2",
            ),
        ],
        scene_cues=[],
    )

    mp3_plain = mix_chapter(
        chapter=dialogue_only_chapter,
        cache=cache,
        output_path=tmp_path / "out" / "plain.mp3",
        title="Plain Chapter",
        author="Audora",
    )
    assert mp3_plain.is_file()
    assert mp3_plain.stat().st_size > 1000
    assert mp3_plain.read_bytes()[:3] in (b"ID3", b"\xff\xfb", b"\xff\xf3") or len(mp3_plain.read_bytes()) > 1000

    # Now resolve ambience + SFX cues and test real FFmpeg sidechaincompress pipeline
    resolver = HybridSoundResolver()
    sfx_dir = tmp_path / "sfx_cache"
    amb_cue = SceneCue(
        id="ch1_c001",
        cue_type="ambience",
        start_line_id="ch1_l0001",
        end_line_id="ch1_l0002",
        description="heavy rain and crackling fireplace",
        volume_db=-16.0,
        loop=True,
    )
    sfx_cue = SceneCue(
        id="ch1_c002",
        cue_type="sfx",
        start_line_id="ch1_l0002",
        description="sharp doorbell ring",
        volume_db=-10.0,
        loop=False,
    )
    amb_cue.asset_path = str(resolver.resolve(amb_cue, sfx_dir))
    sfx_cue.asset_path = str(resolver.resolve(sfx_cue, sfx_dir))

    cued_chapter = Chapter(
        index=1,
        title="With Ambience and SFX",
        lines=dialogue_only_chapter.lines,
        scene_cues=[amb_cue, sfx_cue],
    )

    mp3_cued = mix_chapter(
        chapter=cued_chapter,
        cache=cache,
        output_path=tmp_path / "out" / "cued.mp3",
        title="Cued Chapter",
        author="Audora",
    )
    assert mp3_cued.is_file()
    assert mp3_cued.stat().st_size > 1000


def test_mix_project_creates_chapter_mp3s_and_audiobook(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("FREESOUND_API_KEY", raising=False)
    cache = AudioCache(tmp_path / "tts_cache")
    cache.save_wav("k1", _sine_clip(0.4, 240.0), 24000)
    cache.save_wav("k2", _sine_clip(0.4, 300.0), 24000)

    project = Project(
        title="Two Chapters",
        author="Tester",
        characters={
            "narrator": Character(
                id="narrator",
                name="Narrator",
                gender="neutral",
                age_range="adult",
                personality="calm",
                voice=VoiceConfig(voice_id="af_heart"),
            )
        },
        chapters=[
            Chapter(
                index=1,
                title="One",
                lines=[
                    DialogueLine(
                        id="ch1_l0001",
                        speaker_id="narrator",
                        text="Chapter one.",
                        pause_after_ms=150,
                        audio_cache_key="k1",
                    )
                ],
                scene_cues=[
                    SceneCue(
                        id="ch1_c001",
                        cue_type="ambience",
                        start_line_id="ch1_l0001",
                        description="gentle wind",
                        loop=True,
                    )
                ],
            ),
            Chapter(
                index=2,
                title="Two",
                lines=[
                    DialogueLine(
                        id="ch2_l0001",
                        speaker_id="narrator",
                        text="Chapter two.",
                        pause_after_ms=150,
                        audio_cache_key="k2",
                    )
                ],
            ),
        ],
    )

    outputs = mix_project(
        project=project,
        cache=cache,
        output_dir=tmp_path / "output",
        sfx_cache_dir=tmp_path / "sfx",
    )

    assert [p.name for p in outputs] == [
        "chapter_01.mp3",
        "chapter_02.mp3",
        "audiobook.mp3",
    ]
    for path in outputs:
        assert path.is_file()
        assert path.stat().st_size > 1000
