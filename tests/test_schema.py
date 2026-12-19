"""Tests for Audora's Pydantic v2 project schema."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from audora.core.schema import (
    Chapter,
    Character,
    DialogueLine,
    Project,
    SceneCue,
    VoiceConfig,
)


def _build_sample_project() -> Project:
    narrator = Character(
        id="narrator",
        name="Narrator",
        aliases=[],
        gender="neutral",
        age_range="adult",
        personality="calm, immersive storyteller",
        voice=VoiceConfig(voice_id="af_heart"),
    )
    elena = Character(
        id="elena",
        name="Elena Vance",
        aliases=["Elena", "Detective Vance"],
        gender="female",
        age_range="30s",
        personality="sharp, observant, composed",
        voice=VoiceConfig(voice_id="af_bella", speed=1.05, pitch=0.5),
    )
    marcus = Character(
        id="marcus",
        name="Marcus Cole",
        aliases=["Marcus", "Cole"],
        gender="male",
        age_range="40s",
        personality="weary, gravelly, cautious",
        voice=VoiceConfig(voice_id="am_michael", speed=0.95, pitch=-1.0),
    )

    chapter_1 = Chapter(
        index=1,
        title="The Rain at Pier 9",
        lines=[
            DialogueLine(
                id="ch1_l1",
                speaker_id="narrator",
                text="Cold rain hammered the corrugated roof of the warehouse.",
            ),
            DialogueLine(
                id="ch1_l2",
                speaker_id="elena",
                text="You're late, Marcus. The ship left twenty minutes ago.",
                normalized_text="You are late, Marcus. The ship left 20 minutes ago.",
                emotion="tense",
                pause_after_ms=500,
            ),
            DialogueLine(
                id="ch1_l3",
                speaker_id="marcus",
                text="Traffic on the bridge was deadlocked. Did he leave the ledger?",
                emotion="guarded",
                pause_after_ms=400,
                audio_cache_key="marcus_ch1_l3_v1",
            ),
        ],
        scene_cues=[
            SceneCue(
                id="ch1_cue1",
                cue_type="ambience",
                start_line_id="ch1_l1",
                end_line_id="ch1_l3",
                description="steady heavy rain on tin roof with distant harbor foghorn",
                asset_path=None,
                volume_db=-18.0,
                loop=True,
            )
        ],
    )

    return Project(
        title="Harbor Shadows",
        author="A. Novelist",
        characters={
            "narrator": narrator,
            "elena": elena,
            "marcus": marcus,
        },
        chapters=[chapter_1],
    )


def test_project_json_round_trip(tmp_path: Path) -> None:
    project = _build_sample_project()
    project_path = tmp_path / "project.json"

    saved_path = project.save_json(project_path)
    assert saved_path == project_path
    assert project_path.exists()

    reloaded = Project.load_json(project_path)
    assert reloaded == project
    assert reloaded.schema_version == "1.0"
    assert reloaded.characters["narrator"].voice.provider == "kokoro_onnx"
    assert reloaded.chapters[0].lines[0].emotion == "neutral"
    assert reloaded.chapters[0].lines[0].pause_after_ms == 350
    assert reloaded.chapters[0].scene_cues[0].cue_type == "ambience"


def test_scene_cue_rejects_invalid_cue_type() -> None:
    with pytest.raises(ValidationError):
        SceneCue(
            id="bad_cue",
            cue_type="dialogue",  # type: ignore[arg-type]
            start_line_id="ch1_l1",
            description="invalid cue type should fail validation",
        )
