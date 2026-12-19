"""Storage, path safety, and project lookup helpers for Audora's web API."""

from __future__ import annotations

import os
import re
from pathlib import Path

from fastapi import HTTPException
from pydantic import BaseModel

from audora.core.schema import DialogueLine, Project, SceneCue

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class ProjectSummary(BaseModel):
    """Lightweight project summary returned by GET /api/projects."""

    id: str
    title: str
    author: str
    chapter_count: int
    character_count: int
    has_audiobook: bool


def get_projects_dir() -> Path:
    """Return the configured projects root directory."""
    raw = (os.getenv("AUDORA_PROJECTS_DIR") or "").strip()
    return Path(raw or "projects")


def get_audio_cache_dir() -> Path:
    """Return the configured TTS line WAV cache directory."""
    raw = (os.getenv("AUDORA_AUDIO_CACHE_DIR") or "").strip()
    return Path(raw or "cache/audio")


def get_sfx_cache_dir() -> Path:
    """Return the configured ambience/SFX cache directory."""
    raw = (os.getenv("AUDORA_SFX_CACHE_DIR") or "").strip()
    return Path(raw or "cache/sfx")


def validate_safe_id(value: str, label: str = "identifier") -> str:
    """Validate a single path-safe slug/filename, rejecting path traversal."""
    if (
        not value
        or value in {".", ".."}
        or ".." in value
        or "/" in value
        or "\\" in value
        or "\x00" in value
        or not _SAFE_ID_RE.match(value)
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {label}: '{value}'.",
        )
    return value


def safe_resolve_under(base_dir: Path, *parts: str) -> Path:
    """Resolve a path under base_dir and reject escapes with HTTP 400."""
    resolved_base = base_dir.resolve()
    target = (resolved_base.joinpath(*parts)).resolve()
    if not target.is_relative_to(resolved_base):
        raise HTTPException(status_code=400, detail="Invalid path.")
    return target


def slugify_project_id(raw_name: str, projects_dir: Path) -> str:
    """Create a unique, path-safe project ID slug inside projects_dir."""
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", raw_name.strip().lower()).strip("-_")
    base_slug = cleaned or "project"
    candidate = base_slug
    counter = 2
    while (projects_dir / candidate).exists():
        candidate = f"{base_slug}-{counter}"
        counter += 1
    return candidate


def get_project_dir(project_id: str) -> Path:
    """Return the validated directory for a project_id."""
    safe_id = validate_safe_id(project_id, label="project_id")
    return safe_resolve_under(get_projects_dir(), safe_id)


def get_project_json_path(project_id: str) -> Path:
    """Return the validated project.json path for a project_id."""
    return get_project_dir(project_id) / "project.json"


def list_projects() -> list[ProjectSummary]:
    """List all saved projects under AUDORA_PROJECTS_DIR."""
    projects_dir = get_projects_dir()
    if not projects_dir.is_dir():
        return []

    summaries: list[ProjectSummary] = []
    for entry in sorted(projects_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        project_json = entry / "project.json"
        if not project_json.is_file():
            continue
        project = Project.load_json(project_json)
        has_audiobook = (entry / "output" / "audiobook.mp3").is_file()
        summaries.append(
            ProjectSummary(
                id=entry.name,
                title=project.title,
                author=project.author,
                chapter_count=len(project.chapters),
                character_count=len(project.characters),
                has_audiobook=has_audiobook,
            )
        )
    return summaries


def load_project(project_id: str) -> Project:
    """Load a Project by ID or raise HTTP 404."""
    project_json = get_project_json_path(project_id)
    if not project_json.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Project '{project_id}' not found.",
        )
    return Project.load_json(project_json)


def save_project(project_id: str, project: Project) -> Path:
    """Save a Project to its validated project.json path."""
    project_json = get_project_json_path(project_id)
    return project.save_json(project_json)


def find_line(project: Project, line_id: str) -> DialogueLine:
    """Find a DialogueLine by ID across all chapters or raise HTTP 404."""
    for chapter in project.chapters:
        for line in chapter.lines:
            if line.id == line_id:
                return line
    raise HTTPException(status_code=404, detail=f"Line '{line_id}' not found.")


def find_cue(project: Project, cue_id: str) -> SceneCue:
    """Find a SceneCue by ID across all chapters or raise HTTP 404."""
    for chapter in project.chapters:
        for cue in chapter.scene_cues:
            if cue.id == cue_id:
                return cue
    raise HTTPException(status_code=404, detail=f"Scene cue '{cue_id}' not found.")
