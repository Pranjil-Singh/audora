"""Tests for Audora's LLM analysis engine (chunking, merging, cue remapping, and safeguards)."""

from __future__ import annotations

import pytest

from audora.analysis import get_llm_provider
from audora.analysis.analyzer import analyze_book, chunk_paragraphs
from audora.analysis.base import (
    ChunkAnalysisResult,
    ExtractedCharacter,
    ExtractedCue,
    ExtractedLine,
    LLMProvider,
)
from audora.core.schema import Character, Project
from audora.ingestion.parser import RawBook, RawChapter


class MockLLMProvider(LLMProvider):
    """Deterministic multi-chunk mock LLM provider for offline testing."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def analyze_chunk(
        self,
        chunk_text: str,
        known_characters: list[Character],
    ) -> ChunkAnalysisResult:
        call_index = len(self.calls)
        self.calls.append((chunk_text, [char.id for char in known_characters]))

        if call_index == 0:
            return ChunkAnalysisResult(
                characters=[
                    ExtractedCharacter(
                        id="holmes",
                        name="Sherlock Holmes",
                        aliases=["Holmes"],
                        gender="male",
                        age_range="30s",
                        personality="analytical, sharp, aloof",
                    ),
                    ExtractedCharacter(
                        id="watson",
                        name="John Watson",
                        aliases=["Dr. Watson"],
                        gender="male",
                        age_range="30s",
                        personality="loyal, observant, steady",
                    ),
                ],
                lines=[
                    ExtractedLine(
                        speaker_id="narrator",
                        text="All day the rain beat against the Baker St. windows.",
                        emotion="somber",
                        pause_after_ms=400,
                    ),
                    ExtractedLine(
                        speaker_id="watson",
                        text="Dr. Watson looked up -- \"That was surely the bell.\"",
                        emotion="curious",
                        pause_after_ms=350,
                    ),
                ],
                scene_cues=[
                    ExtractedCue(
                        cue_type="ambience",
                        start_line_index=0,
                        end_line_index=1,
                        description="heavy rain tapping against window panes",
                        loop=True,
                    ),
                    ExtractedCue(
                        cue_type="sfx",
                        start_line_index=1,
                        end_line_index=None,
                        description="sharp brass doorbell ring",
                        loop=False,
                    ),
                ],
            )

        return ChunkAnalysisResult(
            characters=[
                ExtractedCharacter(
                    id="holmes",
                    name="Sherlock Holmes",
                    aliases=["Mr. Holmes", "Holmes"],
                    gender="male",
                    age_range="30s",
                    personality="analytical, sharp, aloof",
                ),
                ExtractedCharacter(
                    id="mrs_hudson",
                    name="Mrs. Hudson",
                    aliases=["the landlady"],
                    gender="female",
                    age_range="50s",
                    personality="warm, practical",
                ),
            ],
            lines=[
                ExtractedLine(
                    speaker_id="holmes",
                    text="Except yourself I have none.",
                    emotion="firm",
                    pause_after_ms=450,
                ),
                ExtractedLine(
                    speaker_id="ghost_hallucination",
                    text="A step echoed down the passage.",
                    emotion="tense",
                    pause_after_ms=300,
                ),
                ExtractedLine(
                    speaker_id="mrs_hudson",
                    text="A visitor is at the door, Mr. Holmes.",
                    emotion="neutral",
                    pause_after_ms=350,
                ),
            ],
            scene_cues=[
                ExtractedCue(
                    cue_type="sfx",
                    start_line_index=1,
                    end_line_index=2,
                    description="wooden floorboards creaking under footsteps",
                    loop=False,
                )
            ],
        )


def test_chunk_paragraphs_respects_max_words_and_preserves_all() -> None:
    paragraphs = [
        "One two three four.",
        "Five six seven.",
        "Eight nine ten eleven twelve.",
        "Thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty-one.",
        "Twenty-two twenty-three.",
    ]

    chunks = chunk_paragraphs(paragraphs, max_words=8)

    assert chunks == [
        "One two three four.\n\nFive six seven.",
        "Eight nine ten eleven twelve.",
        "Thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty-one.",
        "Twenty-two twenty-three.",
    ]
    reconstructed = [p for chunk in chunks for p in chunk.split("\n\n")]
    assert reconstructed == paragraphs

    with pytest.raises(ValueError, match="positive"):
        chunk_paragraphs(paragraphs, max_words=0)


def test_analyze_book_merges_characters_remaps_cues_and_guards_speakers() -> None:
    raw_book = RawBook(
        title="The Five Orange Pips",
        author="Arthur Conan Doyle",
        chapters=[
            RawChapter(
                index=1,
                title="Chapter 1",
                paragraphs=[
                    "All day the rain beat against the Baker St. windows while Dr. Watson read.",
                    "A sharp ring echoed from below, and Mrs. Hudson climbed the stairs.",
                ],
            )
        ],
    )
    provider = MockLLMProvider()

    # max_words_per_chunk=14 forces paragraph 1 and paragraph 2 into two chunks.
    project = analyze_book(raw_book, provider, max_words_per_chunk=14)

    assert isinstance(project, Project)
    assert len(provider.calls) == 2
    assert provider.calls[0][1] == ["narrator"]
    assert provider.calls[1][1] == ["narrator", "holmes", "watson"]

    # No duplicate character IDs; aliases merged for existing character.
    assert set(project.characters.keys()) == {"narrator", "holmes", "watson", "mrs_hudson"}
    assert project.characters["holmes"].aliases == ["Holmes", "Mr. Holmes"]
    assert project.characters["holmes"].voice.voice_id != project.characters["watson"].voice.voice_id
    assert project.characters["mrs_hudson"].voice.voice_id.startswith(("af_", "bf_"))

    chapter = project.chapters[0]
    assert [line.id for line in chapter.lines] == [
        "ch1_l0001",
        "ch1_l0002",
        "ch1_l0003",
        "ch1_l0004",
        "ch1_l0005",
    ]
    assert [line.speaker_id for line in chapter.lines] == [
        "narrator",
        "watson",
        "holmes",
        "narrator",  # hallucinated "ghost_hallucination" fell back to narrator
        "mrs_hudson",
    ]

    # normalized_text is populated via normalize_for_tts
    assert chapter.lines[0].normalized_text == "All day the rain beat against the Baker Street windows."
    assert chapter.lines[1].normalized_text == 'Doctor Watson looked up, "That was surely the bell."'
    assert chapter.lines[4].normalized_text == "A visitor is at the door, Mister Holmes."

    # Scene cues remapped from per-chunk 0-based indices to chapter line IDs
    assert len(chapter.scene_cues) == 3
    assert chapter.scene_cues[0].id == "ch1_c001"
    assert chapter.scene_cues[0].start_line_id == "ch1_l0001"
    assert chapter.scene_cues[0].end_line_id == "ch1_l0002"

    assert chapter.scene_cues[1].id == "ch1_c002"
    assert chapter.scene_cues[1].start_line_id == "ch1_l0002"
    assert chapter.scene_cues[1].end_line_id is None

    assert chapter.scene_cues[2].id == "ch1_c003"
    assert chapter.scene_cues[2].start_line_id == "ch1_l0004"
    assert chapter.scene_cues[2].end_line_id == "ch1_l0005"


def test_get_llm_provider_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        get_llm_provider("unknown_provider")
