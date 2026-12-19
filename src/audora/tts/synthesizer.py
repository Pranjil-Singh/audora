"""Content-cached project TTS synthesizer and CLI entry point."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from audora.core.schema import Project, VoiceConfig
from audora.tts import get_tts_provider
from audora.tts.base import TTSProvider
from audora.tts.cache import AudioCache, compute_line_cache_key


def _resolve_voice(project: Project, speaker_id: str) -> VoiceConfig:
    character = project.characters.get(speaker_id) or project.characters.get("narrator")
    if character is not None:
        return character.voice
    return VoiceConfig(provider="kokoro_onnx", voice_id="af_heart")


def synthesize_project(
    project: Project,
    provider: TTSProvider,
    cache: AudioCache,
    project_path: Optional[Path] = None,
) -> dict[str, int]:
    """Synthesize all dialogue lines in a Project using content-addressed WAV caching."""
    synthesized = 0
    cached = 0

    for chapter in project.chapters:
        for line in chapter.lines:
            text = (line.normalized_text or line.text).strip()
            voice = _resolve_voice(project, line.speaker_id)
            key = compute_line_cache_key(text, voice, line.emotion)

            if cache.exists(key):
                cached += 1
            else:
                samples, sample_rate = provider.synthesize(
                    text=text,
                    voice_config=voice,
                    emotion=line.emotion,
                )
                cache.save_wav(key, samples, sample_rate)
                synthesized += 1

            line.audio_cache_key = key

    if project_path is not None:
        project.save_json(project_path)

    return {
        "synthesized": synthesized,
        "cached": cached,
        "total": synthesized + cached,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthesize all lines in an Audora project.json using cached TTS."
    )
    parser.add_argument("project_path", type=Path, help="Path to project.json.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("cache/audio"),
        help="Directory for cached WAV segments (default: cache/audio).",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="kokoro_onnx",
        help="TTS provider name (default: kokoro_onnx).",
    )
    args = parser.parse_args()

    project = Project.load_json(args.project_path)
    provider = get_tts_provider(args.provider)
    cache = AudioCache(args.cache_dir)

    stats = synthesize_project(
        project=project,
        provider=provider,
        cache=cache,
        project_path=args.project_path,
    )
    print(
        f"Synthesis complete for {args.project_path}: "
        f"{stats['synthesized']} synthesized, {stats['cached']} cached, {stats['total']} total."
    )


if __name__ == "__main__":
    main()
