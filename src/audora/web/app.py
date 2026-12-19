"""FastAPI REST API powering Audora's editable audiobook studio."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from audora.analysis import get_llm_provider
from audora.analysis.analyzer import analyze_book
from audora.analysis.base import LLMProvider
from audora.audio.mixer import mix_project
from audora.audio.resolver import HybridSoundResolver, SoundResolver, resolve_project_cues
from audora.core.schema import Project, VoiceConfig
from audora.ingestion.cleaner import normalize_for_tts
from audora.ingestion.parser import ingest_book
from audora.tts import get_tts_provider
from audora.tts.base import TTSProvider, TTSVoiceInfo
from audora.tts.cache import AudioCache, compute_line_cache_key
from audora.tts.synthesizer import synthesize_project
from audora.web.service import (
    ProjectSummary,
    find_cue,
    find_line,
    get_audio_cache_dir,
    get_project_dir,
    get_project_json_path,
    get_projects_dir,
    get_sfx_cache_dir,
    list_projects,
    load_project,
    safe_resolve_under,
    save_project,
    slugify_project_id,
    validate_safe_id,
)

_ALLOWED_BOOK_EXTENSIONS = {".txt", ".epub"}
_ALLOWED_CUE_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg"}
_STATIC_DIR = Path(__file__).resolve().parent / "static"

load_dotenv()

app = FastAPI(title="Audora API", version="0.1.0")
if _STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_studio_index() -> FileResponse:
    """Serve the Audora Web Studio single-page interface."""
    index_path = _STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Studio UI index.html not found.")
    return FileResponse(index_path, media_type="text/html")


def get_llm_dep() -> LLMProvider:
    """FastAPI dependency returning the configured LLMProvider."""
    return get_llm_provider()


def get_tts_dep() -> TTSProvider:
    """FastAPI dependency returning the configured TTSProvider."""
    return get_tts_provider()


def get_resolver_dep() -> SoundResolver:
    """FastAPI dependency returning the SoundResolver."""
    return HybridSoundResolver()


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/voices", response_model=list[TTSVoiceInfo])
def list_voices(tts_provider: TTSProvider = Depends(get_tts_dep)) -> list[TTSVoiceInfo]:
    return tts_provider.list_voices()


@app.get("/api/projects", response_model=list[ProjectSummary])
def get_projects() -> list[ProjectSummary]:
    return list_projects()


@app.post("/api/projects")
async def create_project(
    file: UploadFile = File(...),
    project_name: Optional[str] = Form(None),
    llm_provider: LLMProvider = Depends(get_llm_dep),
) -> dict[str, Any]:
    original_name = Path(file.filename or "book.txt").name
    ext = Path(original_name).suffix.lower()
    if ext not in _ALLOWED_BOOK_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported book format '{ext or '(none)'}'. Supported: .txt, .epub.",
        )

    projects_dir = get_projects_dir()
    projects_dir.mkdir(parents=True, exist_ok=True)

    raw_slug_source = project_name.strip() if project_name and project_name.strip() else Path(original_name).stem
    project_id = slugify_project_id(raw_slug_source, projects_dir)
    project_dir = get_project_dir(project_id)
    project_dir.mkdir(parents=True, exist_ok=True)

    source_path = project_dir / f"source{ext}"
    content = await file.read()
    source_path.write_bytes(content)

    raw_book = ingest_book(source_path)
    project = analyze_book(raw_book, llm_provider)
    save_project(project_id, project)

    return {"id": project_id, "project": project}


@app.get("/api/projects/{project_id}", response_model=Project)
def get_project(project_id: str) -> Project:
    return load_project(project_id)


@app.put("/api/projects/{project_id}", response_model=Project)
def update_project(project_id: str, updated_project: Project) -> Project:
    project_json = get_project_json_path(project_id)
    if not project_json.is_file():
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")

    for chapter in updated_project.chapters:
        for line in chapter.lines:
            line.normalized_text = normalize_for_tts(line.text)

    save_project(project_id, updated_project)
    return updated_project


@app.post("/api/projects/{project_id}/lines/{line_id}/synthesize")
def synthesize_line(
    project_id: str,
    line_id: str,
    tts_provider: TTSProvider = Depends(get_tts_dep),
) -> dict[str, Any]:
    project = load_project(project_id)
    line = find_line(project, line_id)

    character = project.characters.get(line.speaker_id) or project.characters.get("narrator")
    voice = character.voice if character is not None else VoiceConfig(voice_id="af_heart")
    text = (line.normalized_text or line.text).strip()
    key = compute_line_cache_key(text, voice, line.emotion)

    cache = AudioCache(get_audio_cache_dir())
    was_cached = cache.exists(key)
    if not was_cached:
        samples, sample_rate = tts_provider.synthesize(
            text=text,
            voice_config=voice,
            emotion=line.emotion,
        )
        cache.save_wav(key, samples, sample_rate)

    line.audio_cache_key = key
    save_project(project_id, project)

    return {
        "line_id": line_id,
        "cache_key": key,
        "cached": was_cached,
        "audio_url": f"/api/audio/cache/{key}.wav",
    }


@app.post("/api/projects/{project_id}/cues/{cue_id}/resolve")
def resolve_cue(
    project_id: str,
    cue_id: str,
    resolver: SoundResolver = Depends(get_resolver_dep),
) -> dict[str, str]:
    project = load_project(project_id)
    cue = find_cue(project, cue_id)
    cue.asset_path = None

    resolved_path = resolver.resolve(cue, get_sfx_cache_dir())
    if resolved_path is None or not resolved_path.is_file():
        raise HTTPException(
            status_code=500,
            detail=f"Failed to resolve audio asset for cue '{cue_id}'.",
        )

    cue.asset_path = str(resolved_path)
    save_project(project_id, project)

    return {
        "cue_id": cue_id,
        "asset_path": str(resolved_path),
        "audio_url": f"/api/projects/{project_id}/cues/{cue_id}/audio",
    }


@app.post("/api/projects/{project_id}/cues/{cue_id}/upload")
async def upload_cue_audio(
    project_id: str,
    cue_id: str,
    file: UploadFile = File(...),
) -> dict[str, str]:
    project = load_project(project_id)
    cue = find_cue(project, cue_id)
    safe_cue_id = validate_safe_id(cue_id, label="cue_id")

    ext = Path(file.filename or "").suffix.lower()
    if ext not in _ALLOWED_CUE_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{ext or '(none)'}'. Supported: .wav, .mp3, .ogg.",
        )

    assets_dir = get_project_dir(project_id) / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    dest_path = safe_resolve_under(assets_dir, f"{safe_cue_id}{ext}")
    dest_path.write_bytes(await file.read())

    cue.asset_path = str(dest_path)
    save_project(project_id, project)

    return {
        "cue_id": cue_id,
        "asset_path": str(dest_path),
        "audio_url": f"/api/projects/{project_id}/cues/{cue_id}/audio",
    }


@app.get("/api/projects/{project_id}/cues/{cue_id}/audio")
def get_cue_audio(project_id: str, cue_id: str) -> FileResponse:
    project = load_project(project_id)
    cue = find_cue(project, cue_id)

    if not cue.asset_path:
        raise HTTPException(status_code=404, detail=f"Cue '{cue_id}' has no resolved audio asset.")
    asset_path = Path(cue.asset_path)
    if not asset_path.is_file():
        raise HTTPException(status_code=404, detail=f"Cue audio file not found on disk.")

    return FileResponse(asset_path)


@app.post("/api/projects/{project_id}/render")
def render_project(
    project_id: str,
    tts_provider: TTSProvider = Depends(get_tts_dep),
    resolver: SoundResolver = Depends(get_resolver_dep),
) -> dict[str, Any]:
    project = load_project(project_id)
    project_dir = get_project_dir(project_id)
    audio_cache = AudioCache(get_audio_cache_dir())
    sfx_cache_dir = get_sfx_cache_dir()

    tts_stats = synthesize_project(
        project=project,
        provider=tts_provider,
        cache=audio_cache,
        project_path=None,
    )
    resolve_project_cues(
        project=project,
        cache_dir=sfx_cache_dir,
        project_path=None,
        resolver=resolver,
    )
    outputs = mix_project(
        project=project,
        cache=audio_cache,
        output_dir=project_dir / "output",
        sfx_cache_dir=sfx_cache_dir,
        resolve_missing_cues=False,
    )
    save_project(project_id, project)

    chapter_urls = [
        f"/api/projects/{project_id}/output/{path.name}"
        for path in outputs
        if path.name != "audiobook.mp3"
    ]
    return {
        "stats": tts_stats,
        "audiobook_url": f"/api/projects/{project_id}/output/audiobook.mp3",
        "chapters": chapter_urls,
    }


@app.get("/api/audio/cache/{cache_key}.wav")
def get_cached_audio(cache_key: str) -> FileResponse:
    safe_key = validate_safe_id(cache_key, label="cache_key")
    wav_path = safe_resolve_under(get_audio_cache_dir(), f"{safe_key}.wav")
    if not wav_path.is_file():
        raise HTTPException(status_code=404, detail=f"Cached audio '{safe_key}.wav' not found.")
    return FileResponse(wav_path, media_type="audio/wav")


@app.get("/api/projects/{project_id}/output/{filename}")
def get_rendered_output(project_id: str, filename: str) -> FileResponse:
    project_dir = get_project_dir(project_id)
    safe_filename = validate_safe_id(filename, label="filename")
    if not project_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")

    output_path = safe_resolve_under(project_dir / "output", safe_filename)
    if not output_path.is_file():
        raise HTTPException(status_code=404, detail=f"Output file '{safe_filename}' not found.")

    media_type = "audio/mpeg" if output_path.suffix.lower() == ".mp3" else None
    return FileResponse(output_path, media_type=media_type)
