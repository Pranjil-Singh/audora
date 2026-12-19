"""Prompt builders for LLM book-to-script extraction."""

from __future__ import annotations

import json

from audora.core.schema import Character

SYSTEM_PROMPT = """\
You are an expert audiobook script director and sound designer.
Convert the provided book excerpt into a structured multi-voice audio script with scene cues.

Follow these rules strictly:
1. Split the text into sequential spoken lines in exact reading order, separating narration from quoted dialogue so each speaker has their own line. Preserve the exact wording of the story without dropping, summarizing, or inventing text.
2. Always use speaker_id "narrator" for all narration lines.
3. Reuse exact character IDs from known_characters whenever an existing character speaks. Only create new character entries (with concise snake_case IDs, e.g., "sherlock_holmes", "dr_watson") for newly introduced speakers. Do not recreate "narrator" in characters.
4. For each new character, infer concise gender, age_range, and personality traits from the context, plus any aliases or titles used in the text.
5. Tag every line with a natural vocal delivery emotion (such as "neutral", "somber", "curious", "tense", "whispered", "firm", "anxious", "warm") and set pause_after_ms (typically 300-500 ms; longer after dramatic beats or speaker turns).
6. Extract realistic audio scene_cues anchored to 0-based start_line_index and optional end_line_index within your output lines list:
   - "ambience" (loop=true): continuous environmental beds (e.g., howling wind, steady rain on windows, crackling fireplace).
   - "sfx" (loop=false): distinct one-shot sound effects (e.g., sharp doorbell ring, footsteps in hallway, tapping at door).
   - "music" (loop=true): sparse mood underscore only when strongly warranted.
"""


def build_user_prompt(chunk_text: str, known_characters: list[Character]) -> str:
    """Build the user prompt containing known character context and the target prose chunk."""
    serialized_characters = [
        {
            "id": char.id,
            "name": char.name,
            "aliases": char.aliases,
            "gender": char.gender,
            "age_range": char.age_range,
            "personality": char.personality,
        }
        for char in known_characters
    ]
    characters_json = json.dumps(serialized_characters, indent=2, ensure_ascii=False)

    return (
        "Known characters so far (reuse their IDs when they appear):\n"
        f"{characters_json}\n\n"
        "Analyze the following book excerpt and return the structured JSON result:\n"
        "---\n"
        f"{chunk_text}\n"
        "---"
    )
