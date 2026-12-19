"""Offline tests for Audora's FastAPI web studio backend."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from audora.analysis.base import (
    ChunkAnalysisResult,
    ExtractedCharacter,
    ExtractedCue,
    ExtractedLine,
    LLMProvider,
)
from audora.audio.resolver import HybridSoundResolver
from audora.core.schema import Character, Project, VoiceConfig
from audora.tts.base import TTSProvider, TTSVoiceInfo
from audora.web.app import app, get_llm_dep, get_resolver_dep, get_tts_dep
from audora.web.service import validate_safe_id


class MockWebLLMProvider(LLMProvider):
    """Deterministic LLM mock for FastAPI project creation tests."""

    def analyze_chunk(
        self,
        chunk_text: str,
        known_characters: list[Character],
    ) -> ChunkAnalysisResult:
        return ChunkAnalysisResult(
            characters=[
                ExtractedCharacter(
                    id="holmes",
                    name="Sherlock Holmes",
                    aliases=["Holmes"],
                    gender="male",
                    age_range="30s",
                    personality="analytical, sharp",
                )
            ],
            lines=[
                ExtractedLine(
                    speaker_id="narrator",
                    text="Rain tapped against the window at Baker St.",
                    emotion="somber",
                    pause_after_ms=250,
                ),
                ExtractedLine(
                    speaker_id="holmes",
                    text="Come in, Dr. Watson.",
                    emotion="firm",
                    pause_after_ms=250,
                ),
            ],
            scene_cues=[
                ExtractedCue(
                    cue_type="ambience",
                    start_line_index=0,
                    end_line_index=1,
                    description="steady rain outside window",
                    loop=True,
                ),
                ExtractedCue(
                    cue_type="sfx",
                    start_line_index=1,
                    end_line_index=None,
                    description="doorbell ring",
                    loop=False,
                ),
            ],
        )


class MockWebTTSProvider(TTSProvider):
    """Fast deterministic TTS mock returning short sine waves."""

    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self.synth_calls: list[tuple[str, str, str]] = []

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
        self.synth_calls.append((text, voice_config.voice_id, emotion))
        t = np.linspace(0.0, 0.35, int(self.sample_rate * 0.35), endpoint=False)
        freq = 440.0 if voice_config.voice_id == "af_heart" else 310.0
        samples = (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        return samples, self.sample_rate


@pytest.fixture()
def api_client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[tuple[TestClient, MockWebTTSProvider]]:
    monkeypatch.setenv("AUDORA_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("AUDORA_AUDIO_CACHE_DIR", str(tmp_path / "cache" / "audio"))
    monkeypatch.setenv("AUDORA_SFX_CACHE_DIR", str(tmp_path / "cache" / "sfx"))
    monkeypatch.delenv("FREESOUND_API_KEY", raising=False)

    mock_llm = MockWebLLMProvider()
    mock_tts = MockWebTTSProvider()
    offline_resolver = HybridSoundResolver(freesound_api_key=None)

    app.dependency_overrides[get_llm_dep] = lambda: mock_llm
    app.dependency_overrides[get_tts_dep] = lambda: mock_tts
    app.dependency_overrides[get_resolver_dep] = lambda: offline_resolver

    try:
        with TestClient(app) as client:
            yield client, mock_tts
    finally:
        app.dependency_overrides.clear()


def test_studio_static_frontend_served(
    api_client: tuple[TestClient, MockWebTTSProvider],
) -> None:
    client, _ = api_client

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "text/html" in index_resp.headers["content-type"]
    assert "Audora Studio" in index_resp.text

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "/api/projects" in js_resp.text

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    assert "--bg-root" in css_resp.text


def test_health_and_voices(api_client: tuple[TestClient, MockWebTTSProvider]) -> None:
    client, _ = api_client

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    voices = client.get("/api/voices")
    assert voices.status_code == 200
    voice_list = voices.json()
    assert len(voice_list) == 2
    assert {v["id"] for v in voice_list} == {"af_heart", "am_michael"}


def test_project_lifecycle_edit_synthesize_cues_and_render(
    api_client: tuple[TestClient, MockWebTTSProvider],
) -> None:
    client, mock_tts = api_client

    # 1. Create project via multipart upload
    story_txt = b"Chapter 1\n\nRain tapped against the window. \"Come in, Dr. Watson.\"\n"
    create_resp = client.post(
        "/api/projects",
        files={"file": ("sherlock_demo.txt", story_txt, "text/plain")},
        data={"project_name": "Sherlock Demo"},
    )
    assert create_resp.status_code == 200
    created = create_resp.json()
    project_id = created["id"]
    assert project_id == "sherlock-demo"

    # 2. List projects and fetch project JSON
    list_resp = client.get("/api/projects")
    assert list_resp.status_code == 200
    summaries = list_resp.json()
    assert len(summaries) == 1
    assert summaries[0]["id"] == project_id
    assert summaries[0]["chapter_count"] == 1
    assert summaries[0]["character_count"] == 2
    assert summaries[0]["has_audiobook"] is False

    get_resp = client.get(f"/api/projects/{project_id}")
    assert get_resp.status_code == 200
    project_data = get_resp.json()

    # 3. Edit character voice and line text via PUT, verify normalized_text refresh
    project_data["characters"]["holmes"]["voice"]["voice_id"] = "bm_george"
    project_data["chapters"][0]["lines"][1]["text"] = "Step inside, Dr. Watson -- quickly."
    put_resp = client.put(f"/api/projects/{project_id}", json=project_data)
    assert put_resp.status_code == 200
    updated = Project.model_validate(put_resp.json())
    assert updated.characters["holmes"].voice.voice_id == "bm_george"
    assert (
        updated.chapters[0].lines[1].normalized_text
        == "Step inside, Doctor Watson, quickly."
    )

    # 4. Synthesize single line and verify WAV audio + caching on second call
    line_id = updated.chapters[0].lines[1].id
    synth_1 = client.post(f"/api/projects/{project_id}/lines/{line_id}/synthesize")
    assert synth_1.status_code == 200
    synth_1_data = synth_1.json()
    assert synth_1_data["cached"] is False
    cache_key = synth_1_data["cache_key"]
    assert len(mock_tts.synth_calls) == 1

    wav_resp = client.get(synth_1_data["audio_url"])
    assert wav_resp.status_code == 200
    assert wav_resp.content[:4] == b"RIFF"

    synth_2 = client.post(f"/api/projects/{project_id}/lines/{line_id}/synthesize")
    assert synth_2.status_code == 200
    assert synth_2.json()["cached"] is True
    assert synth_2.json()["cache_key"] == cache_key
    assert len(mock_tts.synth_calls) == 1

    # 5. Resolve single cue and fetch cue audio
    cue_id = updated.chapters[0].scene_cues[0].id
    resolve_resp = client.post(f"/api/projects/{project_id}/cues/{cue_id}/resolve")
    assert resolve_resp.status_code == 200
    resolve_data = resolve_resp.json()
    assert Path(resolve_data["asset_path"]).is_file()

    cue_audio = client.get(resolve_data["audio_url"])
    assert cue_audio.status_code == 200
    assert cue_audio.content[:4] == b"RIFF"

    # Also test custom cue upload
    sfx_cue_id = updated.chapters[0].scene_cues[1].id
    upload_resp = client.post(
        f"/api/projects/{project_id}/cues/{sfx_cue_id}/upload",
        files={"file": ("custom_bell.wav", wav_resp.content, "audio/wav")},
    )
    assert upload_resp.status_code == 200
    assert Path(upload_resp.json()["asset_path"]).name == f"{sfx_cue_id}.wav"

    # 6. Render full project and fetch audiobook.mp3
    render_resp = client.post(f"/api/projects/{project_id}/render")
    assert render_resp.status_code == 200
    render_data = render_resp.json()
    assert render_data["stats"] == {"synthesized": 1, "cached": 1, "total": 2}
    assert len(render_data["chapters"]) == 1

    mp3_resp = client.get(render_data["audiobook_url"])
    assert mp3_resp.status_code == 200
    assert len(mp3_resp.content) > 1000

    # Summary now reports has_audiobook=True
    summaries_after = client.get("/api/projects").json()
    assert summaries_after[0]["has_audiobook"] is True


def test_path_traversal_rejected_with_400(
    api_client: tuple[TestClient, MockWebTTSProvider],
) -> None:
    client, _ = api_client

    assert client.get("/api/projects/..%5Csecret").status_code == 400
    assert client.get("/api/projects/bad..project").status_code == 400
    assert client.get("/api/projects/valid-id/output/..%5Cproject.json").status_code == 400
    assert client.get("/api/projects/valid-id/output/bad..mp3").status_code == 400
    assert client.get("/api/audio/cache/..%5Csecret.wav").status_code == 400

    for bad_value in ("../secret", "..\\secret", "a/b", "a\\b", ".."):
        with pytest.raises(HTTPException) as exc_info:
            validate_safe_id(bad_value)
        assert exc_info.value.status_code == 400
