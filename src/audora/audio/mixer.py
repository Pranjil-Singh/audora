"""FFmpeg-based audiobook mixing, sidechain ducking, loudness normalization, and mastering."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from dotenv import load_dotenv

from audora.audio.resolver import resolve_project_cues
from audora.core.schema import Chapter, Project, SceneCue
from audora.tts.cache import AudioCache

_LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"


def _find_ffmpeg() -> str:
    """Locate the ffmpeg executable on PATH, FFMPEG_BIN, or standard Windows install locations."""
    env_bin = (os.getenv("FFMPEG_BIN") or "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin

    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path

    if os.name == "nt":
        candidates: list[Path] = [
            Path.home() / "AppData/Local/Microsoft/WinGet/Links/ffmpeg.exe",
            Path("C:/ffmpeg/bin/ffmpeg.exe"),
            Path("C:/ProgramData/chocolatey/bin/ffmpeg.exe"),
        ]
        winget_packages = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
        if winget_packages.is_dir():
            candidates.extend(winget_packages.glob("Gyan.FFmpeg*/**/bin/ffmpeg.exe"))
            candidates.extend(winget_packages.glob("*FFmpeg*/**/bin/ffmpeg.exe"))

        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)

    raise FileNotFoundError(
        "ffmpeg executable was not found. Install FFmpeg and ensure it is on PATH or set FFMPEG_BIN."
    )


def _resample_linear(samples: np.ndarray, src_sr: int, target_sr: int) -> np.ndarray:
    if src_sr == target_sr or len(samples) == 0:
        return samples.astype(np.float32)
    target_len = max(1, int(round(len(samples) * target_sr / src_sr)))
    src_x = np.linspace(0.0, 1.0, len(samples), endpoint=False)
    dst_x = np.linspace(0.0, 1.0, target_len, endpoint=False)
    return np.interp(dst_x, src_x, samples).astype(np.float32)


def build_dialogue_track(
    chapter: Chapter,
    cache: AudioCache,
    target_sr: int = 24000,
) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    """Concatenate cached line WAVs with configured pauses and return (samples, line_timings)."""
    segments: list[np.ndarray] = []
    line_timings: dict[str, tuple[float, float]] = {}
    total_samples = 0

    for line in chapter.lines:
        if not line.audio_cache_key or not cache.exists(line.audio_cache_key):
            raise FileNotFoundError(
                f"Missing cached audio for line '{line.id}' (key={line.audio_cache_key!r}). "
                "Run TTS synthesis before mixing."
            )

        raw_samples, sr = cache.load_wav(line.audio_cache_key)
        samples = _resample_linear(raw_samples, sr, target_sr)

        start_sec = total_samples / target_sr
        total_samples += len(samples)
        end_sec = total_samples / target_sr
        line_timings[line.id] = (start_sec, end_sec)
        segments.append(samples)

        if line.pause_after_ms > 0:
            pause_samples = int(round(target_sr * (line.pause_after_ms / 1000.0)))
            if pause_samples > 0:
                segments.append(np.zeros(pause_samples, dtype=np.float32))
                total_samples += pause_samples

    if not segments:
        return np.zeros(0, dtype=np.float32), line_timings

    return np.concatenate(segments).astype(np.float32), line_timings


def _metadata_args(title: str, author: str) -> list[str]:
    args: list[str] = []
    if title:
        args.extend(["-metadata", f"title={title}"])
    if author:
        args.extend(["-metadata", f"artist={author}"])
    return args


def _run_ffmpeg(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg command failed (exit code {proc.returncode}):\n"
            f"Command: {' '.join(cmd)}\n"
            f"Stderr: {proc.stderr.strip()}"
        )


def _resolve_cue_window(
    cue: SceneCue,
    line_timings: dict[str, tuple[float, float]],
    dialogue_duration: float,
) -> tuple[float, float]:
    start_sec = line_timings[cue.start_line_id][0]
    if cue.end_line_id and cue.end_line_id in line_timings:
        end_sec = max(start_sec, line_timings[cue.end_line_id][1])
    elif cue.cue_type in {"ambience", "music"} or cue.loop:
        end_sec = max(start_sec, dialogue_duration)
    else:
        end_sec = max(start_sec, dialogue_duration)
    return start_sec, max(0.1, end_sec - start_sec)


def mix_chapter(
    chapter: Chapter,
    cache: AudioCache,
    output_path: Path,
    target_sr: int = 24000,
    title: str = "",
    author: str = "",
) -> Path:
    """Mix a chapter's dialogue, ducked ambience/music, and SFX into a mastered MP3."""
    ffmpeg_bin = _find_ffmpeg()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dialogue_samples, line_timings = build_dialogue_track(
        chapter, cache, target_sr=target_sr
    )
    if len(dialogue_samples) == 0:
        dialogue_samples = np.zeros(int(target_sr * 0.5), dtype=np.float32)
    dialogue_duration = len(dialogue_samples) / target_sr

    active_cues = [
        cue
        for cue in chapter.scene_cues
        if cue.asset_path
        and Path(cue.asset_path).is_file()
        and cue.start_line_id in line_timings
    ]

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        dialogue_wav = Path(tmp_dir_str) / "dialogue.wav"
        sf.write(str(dialogue_wav), dialogue_samples, target_sr, subtype="FLOAT")

        if not active_cues:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(dialogue_wav),
                "-af",
                _LOUDNORM_FILTER,
                "-c:a",
                "libmp3lame",
                "-b:a",
                "192k",
                *_metadata_args(title, author),
                str(output_path),
            ]
            _run_ffmpeg(cmd)
            return output_path

        cmd = [ffmpeg_bin, "-y", "-i", str(dialogue_wav)]
        filter_parts: list[str] = []
        bed_labels: list[str] = []
        sfx_labels: list[str] = []

        for idx, cue in enumerate(active_cues):
            input_idx = idx + 1
            start_sec, window_dur = _resolve_cue_window(
                cue, line_timings, dialogue_duration
            )
            delay_ms = max(0, int(round(start_sec * 1000)))

            if cue.cue_type in {"ambience", "music"}:
                if cue.loop:
                    cmd.extend(["-stream_loop", "-1"])
                cmd.extend(["-i", str(cue.asset_path)])

                fade_dur = min(1.5, window_dur / 3.0)
                fade_out_start = max(0.0, window_dur - fade_dur)
                label = f"bed_{idx}"
                bed_labels.append(f"[{label}]")
                filter_parts.append(
                    f"[{input_idx}:a]"
                    f"aformat=sample_rates={target_sr}:channel_layouts=mono,"
                    f"atrim=0:{window_dur:.3f},asetpts=PTS-STARTPTS,"
                    f"afade=t=in:st=0:d={fade_dur:.3f},"
                    f"afade=t=out:st={fade_out_start:.3f}:d={fade_dur:.3f},"
                    f"adelay={delay_ms}|{delay_ms},"
                    f"volume={cue.volume_db:.2f}dB"
                    f"[{label}]"
                )
            else:
                if cue.loop:
                    cmd.extend(["-stream_loop", "-1"])
                cmd.extend(["-i", str(cue.asset_path)])

                label = f"sfx_{idx}"
                sfx_labels.append(f"[{label}]")
                trim_part = (
                    f"atrim=0:{window_dur:.3f},asetpts=PTS-STARTPTS,"
                    if cue.end_line_id and cue.loop
                    else ""
                )
                filter_parts.append(
                    f"[{input_idx}:a]"
                    f"aformat=sample_rates={target_sr}:channel_layouts=mono,"
                    f"{trim_part}"
                    f"adelay={delay_ms}|{delay_ms},"
                    f"volume={cue.volume_db:.2f}dB"
                    f"[{label}]"
                )

        mix_inputs: list[str] = []
        if bed_labels:
            filter_parts.append(
                f"[0:a]aformat=sample_rates={target_sr}:channel_layouts=mono,"
                "asplit=2[dlg_mix][dlg_sc]"
            )
            mix_inputs.append("[dlg_mix]")

            if len(bed_labels) > 1:
                filter_parts.append(
                    f"{''.join(bed_labels)}amix=inputs={len(bed_labels)}:duration=longest:normalize=0[amb_raw]"
                )
            else:
                filter_parts.append(f"{bed_labels[0]}anull[amb_raw]")

            filter_parts.append(
                f"[amb_raw]apad=whole_dur={dialogue_duration:.3f},"
                f"atrim=0:{dialogue_duration:.3f},asetpts=PTS-STARTPTS[amb_pad]"
            )
            filter_parts.append(
                "[amb_pad][dlg_sc]sidechaincompress="
                "threshold=0.02:ratio=4:attack=50:release=400:makeup=1[amb_ducked]"
            )
            mix_inputs.append("[amb_ducked]")
        else:
            filter_parts.append(
                f"[0:a]aformat=sample_rates={target_sr}:channel_layouts=mono[dlg_mix]"
            )
            mix_inputs.append("[dlg_mix]")

        mix_inputs.extend(sfx_labels)
        filter_parts.append(
            f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:normalize=0,"
            f"{_LOUDNORM_FILTER}[out]"
        )

        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[out]",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "192k",
                *_metadata_args(title, author),
                str(output_path),
            ]
        )
        _run_ffmpeg(cmd)

    return output_path


def mix_project(
    project: Project,
    cache: AudioCache,
    output_dir: Path,
    sfx_cache_dir: Path,
    resolve_missing_cues: bool = True,
) -> list[Path]:
    """Resolve missing cues, mix every chapter MP3, and concatenate into audiobook.mp3."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if resolve_missing_cues:
        resolve_project_cues(project, Path(sfx_cache_dir))

    chapter_paths: list[Path] = []
    for chapter in project.chapters:
        chapter_mp3 = output_dir / f"chapter_{chapter.index:02d}.mp3"
        mix_chapter(
            chapter=chapter,
            cache=cache,
            output_path=chapter_mp3,
            title=f"{project.title} - {chapter.title}",
            author=project.author,
        )
        chapter_paths.append(chapter_mp3)

    if not chapter_paths:
        return []

    ffmpeg_bin = _find_ffmpeg()
    audiobook_mp3 = output_dir / "audiobook.mp3"

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        concat_file = Path(tmp_dir_str) / "chapters.txt"
        lines = []
        for path in chapter_paths:
            escaped = path.resolve().as_posix().replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            *_metadata_args(project.title, project.author),
            str(audiobook_mp3),
        ]
        _run_ffmpeg(cmd)

    return [*chapter_paths, audiobook_mp3]


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Resolve scene cues and mix an Audora project.json into MP3 audiobooks."
    )
    parser.add_argument("project_path", type=Path, help="Path to project.json.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("cache/audio"),
        help="Directory containing cached TTS WAV files (default: cache/audio).",
    )
    parser.add_argument(
        "--sfx-cache-dir",
        type=Path,
        default=Path("cache/sfx"),
        help="Directory for resolved ambience/SFX assets (default: cache/sfx).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output"),
        help="Output directory for chapter MP3s and audiobook.mp3 (default: output).",
    )
    parser.add_argument(
        "--no-resolve-cues",
        action="store_true",
        help="Skip resolving cues that lack asset_path.",
    )
    args = parser.parse_args()

    project = Project.load_json(args.project_path)
    tts_cache = AudioCache(args.cache_dir)
    outputs = mix_project(
        project=project,
        cache=tts_cache,
        output_dir=args.out_dir,
        sfx_cache_dir=args.sfx_cache_dir,
        resolve_missing_cues=not args.no_resolve_cues,
    )
    if not args.no_resolve_cues:
        project.save_json(args.project_path)

    print(f"Generated {len(outputs)} audio files in {args.out_dir}:")
    for path in outputs:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
