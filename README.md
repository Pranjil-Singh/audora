# Audora

[![CI](https://img.shields.io/github/actions/workflow/status/Pranjil-Singh/audora/ci.yml?branch=main&label=CI)](https://github.com/Pranjil-Singh/audora/actions/workflows/ci.yml)
[![Docker Hub](https://img.shields.io/docker/v/<dockerhub-username>/audora?label=Docker%20Hub&logo=docker)](https://hub.docker.com/r/pranjils64/audora)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/github/license/Pranjil-Singh/audora)](LICENSE)

**Audora** is an open-source, CPU-first Python studio that converts novels and stories (`.txt` and `.epub`) into multi-voice AI audiobooks complete with background ambience, sound effects (SFX), and mastered audio — built around an editable intermediate `project.json` script.

---

##demo
![Audora Studio UI](docs/studio_screenshot.png)

https://github.com/user-attachments/assets/fd23837a-3fbe-4fe1-aa6b-db26bdd7fb31



## Key Engineering Highlights

- **Decoupled 6-Stage Pipeline:** Separates ingestion, LLM script extraction, editable intermediate JSON, TTS synthesis, SFX/ambience resolution, and FFmpeg mastering so you can iterate on voices, lines, or cues without re-running upstream stages.
- **`project.json` as Single Source of Truth:** Pydantic v2 schema ([`src/audora/core/schema.py`](src/audora/core/schema.py)) shared across the CLI tools, FastAPI REST API, and interactive dark-mode Web Studio.
- **Content-Addressed TTS Caching:** Computes deterministic 16-hex-char SHA-256 cache keys over normalized line text, provider, voice ID, speed, pitch, and emotion. Editing one character's voice only re-synthesizes that character's lines.
- **CPU-First Local Voices + Pluggable LLMs:** Synthesizes speech locally on CPU via `kokoro-onnx` (auto-downloading Apache-2.0 ONNX weights on first use) while supporting BYOK cloud LLMs (`GeminiProvider`) or fully local LLMs (`OllamaProvider`) behind an explicit `LLMProvider` ABC.
- **Hybrid Ambience/SFX + FFmpeg Sidechain Ducking:** Resolves `SceneCue` entries across three tiers (manual file override -> Freesound API -> deterministic offline procedural synthesis via `numpy` + `soundfile`) and masters chapters with `sidechaincompress` ducking and EBU R128 `loudnorm` (`I=-16:TP=-1.5:LRA=11`).
- **Zero-Build Web Studio:** FastAPI serves a responsive vanilla HTML/CSS/JS workbench directly at `/` with no Node.js or bundler required.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["1. Book Ingest<br/>(.txt / .epub)"] --> B["2. LLM Analysis<br/>(Gemini / Ollama)"]
    B --> C["3. Editable project.json<br/>(Characters, Lines, Cues)"]
    C --> D["4. Cached TTS Synthesis<br/>(kokoro-onnx + SHA-256 WAV Cache)"]
    C --> E["5. Hybrid Sound Resolver<br/>(Override -> Freesound -> Procedural WAV)"]
    D --> F["6. FFmpeg Mastering<br/>(Sidechain Ducking + loudnorm -> MP3)"]
    E --> F
```

For full architectural contracts and package layout details, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Quickstart

### Option 1: Local Python (Windows / macOS / Linux)

**Prerequisites:** Python `>=3.11` and `ffmpeg` available on `PATH` (or via `FFMPEG_BIN`).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install Audora
pip install -e .

# 3. Configure environment variables (optional if using Ollama or testing UI)
cp .env.example .env
# Edit .env and add GEMINI_API_KEY (and optionally FREESOUND_API_KEY)

# 4. Launch the Web Studio
uvicorn audora.web.app:app --host 0.0.0.0 --port 8000
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

---

### Option 2: Docker Compose (CPU & GPU Profiles)

Audora ships with two Compose profiles:

- **CPU Profile (`cpu`):** Runs Audora with `kokoro-onnx` on CPU and uses your configured LLM provider (e.g., Gemini API from `.env` or an external Ollama host).
  ```bash
  docker compose --profile cpu up --build
  ```
- **GPU Profile (`gpu`):** Starts a GPU-accelerated `ollama` container alongside `audora-gpu`, pre-configured with `LLM_PROVIDER=ollama` and `OLLAMA_BASE_URL=http://ollama:11434`.
  ```bash
  docker compose --profile gpu up --build
  ```
  *(Pull your Ollama model once if needed: `docker compose exec ollama ollama pull qwen2.5:7b`.)*

Model weights (`./models`), projects (`./projects`), and audio caches (`./cache`) are mounted as persistent host volumes so weights and synthesized lines survive container restarts.

---

## Sample Walkthrough (Sherlock Holmes Excerpt)

A public-domain excerpt from Sir Arthur Conan Doyle's *The Five Orange Pips* is included at [`data/samples/sherlock_excerpt.txt`](data/samples/sherlock_excerpt.txt). You can test it either in the Web Studio (**Import Book**) or step-by-step via the CLI:

```bash
# Stage 1-3: Ingest and analyze into an editable project.json
python -m audora.analysis.analyzer data/samples/sherlock_excerpt.txt --out projects/sherlock/project.json

# (Optional) Inspect or edit projects/sherlock/project.json in any editor or the Web Studio

# Stage 4: Synthesize all dialogue lines with content-addressed WAV caching
python -m audora.tts.synthesizer projects/sherlock/project.json --cache-dir cache/audio

# Stage 5-6: Resolve ambience/SFX cues and master chapter MP3s + audiobook.mp3
python -m audora.audio.mixer projects/sherlock/project.json --cache-dir cache/audio --sfx-cache-dir cache/sfx --out-dir projects/sherlock/output
```

---

## Environment Variables

Copy `.env.example` to `.env` to customize providers and storage paths:

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | `gemini` | Analysis backend: `gemini` or `ollama` |
| `GEMINI_API_KEY` | *(empty)* | Google Gemini API key (required when `LLM_PROVIDER=gemini`) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model ID override (`.env.example` includes a preset placeholder) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server base URL when `LLM_PROVIDER=ollama` |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Ollama model tag for structured JSON extraction |
| `FREESOUND_API_KEY` | *(empty)* | Optional Freesound API token; falls back to offline procedural audio when unset |
| `AUDORA_MODELS_DIR` | `models/kokoro` | Directory for Kokoro ONNX model and voice files (`/app/models` in Docker) |
| `AUDORA_PROJECTS_DIR` | `projects` | Root directory for saved `project.json` workspaces (`/app/projects` in Docker) |
| `AUDORA_AUDIO_CACHE_DIR` | `cache/audio` | Content-addressed WAV cache for TTS lines (`/app/cache/audio` in Docker) |
| `AUDORA_SFX_CACHE_DIR` | `cache/sfx` | Cache directory for resolved ambience and SFX assets (`/app/cache/sfx` in Docker) |
| `FFMPEG_BIN` | *(auto-detected)* | Explicit path to `ffmpeg` executable if not on system `PATH` |

---

## Development & Tests

```bash
pytest -v
```

All unit and integration tests run completely offline using deterministic mock LLM/TTS providers, procedural sound synthesis, and real FFmpeg mixing.

---

## License & Ethics Note

- **License:** Audora's source code is released under the [MIT License](LICENSE).
- **Model Weights:** Kokoro ONNX weights (`kokoro-v1.0.onnx` and `voices-v1.0.bin`, Apache-2.0) are downloaded automatically at runtime and are never baked into the repository or Docker images.
- **Responsible Use:** Audora is intended for public-domain works, original fiction, and books or documents you own or have permission to adapt into audio.
