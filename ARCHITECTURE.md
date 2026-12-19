# Audora Architecture

Audora is an open-source, CPU-first Python application that transforms novels and books into multi-voice AI audiobooks with layered background ambience, sound effects (SFX), and music. It is designed to run cleanly on Windows without a GPU, and to package cleanly for Docker (with both CPU and GPU profiles).

---

## Core Architectural Rules

### 1. `project.json` Is the Single Source of Truth
- Every stage of audiobook production reads from and/or writes to an intermediate `project.json` file defined by the Pydantic v2 models in [`src/audora/core/schema.py`](src/audora/core/schema.py).
- Both the backend pipeline and the future web UI operate exclusively on `project.json`. Users can inspect, edit, and re-run downstream stages (such as changing a character's voice, tweaking a line's normalized text or pause timing, or swapping an ambience cue) without re-running expensive upstream LLM analysis or re-synthesizing unchanged lines.

### 2. Provider Abstraction (Abstract Base Classes)
- All AI and media providers—**LLM** (`analysis`), **TTS** (`tts`), and **Audio/SFX resolution** (`audio`)—must sit behind explicit abstract base classes (ABCs).
- Downstream pipeline stages depend only on these interfaces, never on a concrete vendor SDK or runtime.
- This guarantees users can seamlessly swap between **local CPU** backends (e.g., Kokoro ONNX, local small models), **local GPU** backends (when available or in a GPU Docker profile), and **cloud APIs** (e.g., Gemini, Freesound, cloud TTS) via configuration without changing pipeline logic.

---

## 6-Stage Decoupled Pipeline

```text
[1. Ingest] -> [2. LLM Analysis] -> [3. Editable project.json]
                                              |
                                              v
[6. FFmpeg Mixing & Ducking] <- [5. Hybrid Ambience/SFX Resolver] <- [4. Cached TTS Synthesis]
```

### Stage 1: Ingest (`src/audora/ingestion/`)
- Parses source documents (e.g., EPUB, TXT, PDF, Markdown) into clean, ordered chapter text.
- Preserves chapter titles, ordering, and paragraph boundaries while stripping formatting artifacts.

### Stage 2: LLM Analysis (`src/audora/analysis/`)
- Uses an `LLMProvider` ABC implementation (e.g., Gemini or local LLM) to transform raw chapter prose into structured dialogue and narration lines.
- Identifies and tracks `Character` metadata (name, aliases, gender, age range, personality) and assigns `speaker_id` and `emotion` tags to each `DialogueLine`.
- Infers `SceneCue` entries (`ambience`, `sfx`, `music`) anchored to `start_line_id` and optional `end_line_id`.
- Populates `normalized_text` where needed (e.g., expanding abbreviations, numbers, or pronunciation hints for TTS).

### Stage 3: Editable `project.json` (`src/audora/core/schema.py`)
- Serializes the analyzed book into a validated, human- and UI-editable `project.json` document.
- Acts as the checkpoint and contract between analysis, manual/UI editing, and audio synthesis.
- Allows users to reassign `VoiceConfig` per character, refine dialogue text/pauses, adjust cue `volume_db` or `loop` behavior, or override `asset_path`.

### Stage 4: Cached TTS Synthesis (`src/audora/tts/`)
- Iterates over chapters and `DialogueLine` entries, invoking a `TTSProvider` ABC implementation (defaulting to CPU-friendly `kokoro_onnx`).
- Computes deterministic `audio_cache_key` values from the effective text (`normalized_text` or `text`), `VoiceConfig`, and `emotion`.
- Skips synthesis when a matching cached audio segment already exists, making iterative edits to `project.json` fast and inexpensive.

### Stage 5: Hybrid Ambience / SFX Resolver (`src/audora/audio/`)
- Resolves each `SceneCue` into a concrete local audio asset (`asset_path`) via an `AudioResolver` ABC.
- Supports a hybrid strategy: checking local curated/user libraries first, falling back to external/API search (e.g., Freesound) or procedural/generative audio providers, and caching resolved assets locally.

### Stage 6: FFmpeg Mixing & Ducking (`src/audora/audio/`)
- Assembles per-line TTS clips with configured `pause_after_ms` gaps into continuous chapter speech tracks.
- Layers `SceneCue` audio (`ambience`, `sfx`, `music`) across their `start_line_id` to `end_line_id` spans, applying looping and `volume_db` gain.
- Applies automatic volume ducking on background tracks whenever speech is active and exports final chapter/book audio files via FFmpeg.

---

## Package Layout

- `src/audora/core/` — Canonical Pydantic v2 data schema (`project.json`) and shared domain models/utilities.
- `src/audora/ingestion/` — Book format parsers and chapter text extraction.
- `src/audora/analysis/` — `LLMProvider` ABC and implementations for character/dialogue/cue extraction.
- `src/audora/tts/` — `TTSProvider` ABC, voice synthesis backends, and audio segment caching.
- `src/audora/audio/` — `AudioResolver` ABC, ambience/SFX resolution, and FFmpeg mixing/ducking engine.
- `src/audora/web/` — Future web UI & API layer backed directly by `project.json`.
