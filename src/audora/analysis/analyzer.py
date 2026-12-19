"""Chapter chunking and book-level LLM script analysis orchestration."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from audora.analysis import get_llm_provider
from audora.analysis.base import ExtractedCharacter, LLMProvider
from audora.core.schema import (
    Chapter,
    Character,
    DialogueLine,
    Project,
    SceneCue,
    VoiceConfig,
)
from audora.ingestion.cleaner import normalize_for_tts
from audora.ingestion.parser import RawBook, ingest_book

_FEMALE_VOICES = [
    "af_bella",
    "af_sarah",
    "af_nicole",
    "af_sky",
    "bf_emma",
    "bf_isabella",
]
_MALE_VOICES = [
    "am_michael",
    "am_adam",
    "bm_george",
    "bm_lewis",
    "am_echo",
    "am_eric",
]
_NEUTRAL_VOICES = [
    "af_sky",
    "am_adam",
    "bf_emma",
    "bm_george",
]


def chunk_paragraphs(paragraphs: list[str], max_words: int = 1200) -> list[str]:
    """Group whole paragraphs into chunks not exceeding max_words (unless a single paragraph is larger)."""
    if max_words <= 0:
        raise ValueError("max_words must be a positive integer.")

    chunks: list[str] = []
    current_paras: list[str] = []
    current_words = 0

    for raw_para in paragraphs:
        para = raw_para.strip()
        if not para:
            continue
        para_words = len(para.split())

        if current_paras and (current_words + para_words > max_words):
            chunks.append("\n\n".join(current_paras))
            current_paras = [para]
            current_words = para_words
        else:
            current_paras.append(para)
            current_words += para_words

    if current_paras:
        chunks.append("\n\n".join(current_paras))

    return chunks


def _merge_unique_strings(existing: list[str], incoming: Iterable[str]) -> list[str]:
    seen = {item.lower(): item for item in existing}
    merged = list(existing)
    for item in incoming:
        cleaned = item.strip()
        if cleaned and cleaned.lower() not in seen:
            seen[cleaned.lower()] = cleaned
            merged.append(cleaned)
    return merged


def _select_voice(gender: str, counters: dict[str, int]) -> VoiceConfig:
    normalized = gender.strip().lower()
    if normalized in {"female", "woman", "girl", "f"}:
        pool_key = "female"
        pool = _FEMALE_VOICES
    elif normalized in {"male", "man", "boy", "m"}:
        pool_key = "male"
        pool = _MALE_VOICES
    else:
        pool_key = "neutral"
        pool = _NEUTRAL_VOICES

    idx = counters.get(pool_key, 0)
    counters[pool_key] = idx + 1
    voice_id = pool[idx % len(pool)]
    return VoiceConfig(provider="kokoro_onnx", voice_id=voice_id)


def _merge_character(
    characters: dict[str, Character],
    extracted: ExtractedCharacter,
    voice_counters: dict[str, int],
) -> None:
    char_id = extracted.id.strip()
    if not char_id:
        return

    if char_id in characters:
        existing = characters[char_id]
        existing.aliases = _merge_unique_strings(existing.aliases, extracted.aliases)
        if not existing.personality and extracted.personality:
            existing.personality = extracted.personality
        return

    characters[char_id] = Character(
        id=char_id,
        name=extracted.name.strip() or char_id,
        aliases=_merge_unique_strings([], extracted.aliases),
        gender=extracted.gender.strip() or "unknown",
        age_range=extracted.age_range.strip() or "unknown",
        personality=extracted.personality.strip() or "unspecified",
        voice=_select_voice(extracted.gender, voice_counters),
    )


def analyze_book(
    raw_book: RawBook,
    provider: LLMProvider,
    max_words_per_chunk: int = 1200,
) -> Project:
    """Analyze a RawBook chapter-by-chapter via an LLMProvider into a Project schema."""
    characters: dict[str, Character] = {
        "narrator": Character(
            id="narrator",
            name="Narrator",
            aliases=[],
            gender="neutral",
            age_range="adult",
            personality="calm, clear, immersive storyteller",
            voice=VoiceConfig(provider="kokoro_onnx", voice_id="af_heart"),
        )
    }
    voice_counters: dict[str, int] = {}
    chapters: list[Chapter] = []

    for raw_chapter in raw_book.chapters:
        chunks = chunk_paragraphs(raw_chapter.paragraphs, max_words=max_words_per_chunk)
        chapter_lines: list[DialogueLine] = []
        chapter_cues: list[SceneCue] = []

        for chunk_text in chunks:
            result = provider.analyze_chunk(chunk_text, list(characters.values()))

            for extracted_char in result.characters:
                _merge_character(characters, extracted_char, voice_counters)

            chunk_line_ids: list[str] = []
            for extracted_line in result.lines:
                line_num = len(chapter_lines) + 1
                line_id = f"ch{raw_chapter.index}_l{line_num:04d}"
                speaker_id = (
                    extracted_line.speaker_id
                    if extracted_line.speaker_id in characters
                    else "narrator"
                )
                chapter_lines.append(
                    DialogueLine(
                        id=line_id,
                        speaker_id=speaker_id,
                        text=extracted_line.text,
                        normalized_text=normalize_for_tts(extracted_line.text),
                        emotion=extracted_line.emotion or "neutral",
                        pause_after_ms=extracted_line.pause_after_ms,
                    )
                )
                chunk_line_ids.append(line_id)

            if not chunk_line_ids:
                continue

            max_idx = len(chunk_line_ids) - 1
            for extracted_cue in result.scene_cues:
                start_idx = max(0, min(extracted_cue.start_line_index, max_idx))
                end_line_id: str | None = None
                if extracted_cue.end_line_index is not None:
                    end_idx = max(start_idx, min(extracted_cue.end_line_index, max_idx))
                    end_line_id = chunk_line_ids[end_idx]

                cue_num = len(chapter_cues) + 1
                cue_id = f"ch{raw_chapter.index}_c{cue_num:03d}"
                chapter_cues.append(
                    SceneCue(
                        id=cue_id,
                        cue_type=extracted_cue.cue_type,
                        start_line_id=chunk_line_ids[start_idx],
                        end_line_id=end_line_id,
                        description=extracted_cue.description,
                        loop=extracted_cue.loop,
                    )
                )

        chapters.append(
            Chapter(
                index=raw_chapter.index,
                title=raw_chapter.title,
                lines=chapter_lines,
                scene_cues=chapter_cues,
            )
        )

    return Project(
        title=raw_book.title,
        author=raw_book.author,
        characters=characters,
        chapters=chapters,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze an ingested book (.txt or .epub) into an Audora project.json."
    )
    parser.add_argument("input_path", type=Path, help="Path to source .txt or .epub file.")
    parser.add_argument(
        "--out",
        "-o",
        type=Path,
        required=True,
        help="Destination path for the generated project.json.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="LLM provider override (e.g. gemini, ollama). Defaults to LLM_PROVIDER in .env.",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=1200,
        help="Maximum words per LLM chunk (default: 1200).",
    )
    args = parser.parse_args()

    raw_book = ingest_book(args.input_path)
    llm_provider = get_llm_provider(args.provider)
    project = analyze_book(raw_book, llm_provider, max_words_per_chunk=args.max_words)
    saved_path = project.save_json(args.out)

    total_lines = sum(len(ch.lines) for ch in project.chapters)
    total_cues = sum(len(ch.scene_cues) for ch in project.chapters)
    print(
        f"Saved {saved_path} "
        f"({len(project.chapters)} chapters, {len(project.characters)} characters, "
        f"{total_lines} lines, {total_cues} scene cues)."
    )


if __name__ == "__main__":
    main()
