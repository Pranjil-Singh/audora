"""Hybrid ambience and SFX asset resolver with local override, Freesound API, and procedural fallback."""

from __future__ import annotations

import hashlib
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
import soundfile as sf

from audora.core.schema import Project, SceneCue

_FREESOUND_SEARCH_URL = "https://freesound.org/apiv2/search/text/"
_SAMPLE_RATE = 24000


class SoundResolver(ABC):
    """Abstract interface for resolving SceneCue descriptions into local audio assets."""

    @abstractmethod
    def resolve(self, cue: SceneCue, cache_dir: Path) -> Optional[Path]:
        """Resolve a SceneCue to a local audio file path inside cache_dir (or override)."""


def _cue_cache_key(cue: SceneCue) -> str:
    payload = f"{cue.cue_type}{cue.description}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _apply_edge_fade(samples: np.ndarray, sample_rate: int, fade_ms: float = 20.0) -> np.ndarray:
    fade_len = min(len(samples) // 4, int(sample_rate * fade_ms / 1000.0))
    if fade_len <= 0:
        return samples
    ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    out = samples.copy()
    out[:fade_len] *= ramp
    out[-fade_len:] *= ramp[::-1]
    return out


def _normalize_peak(samples: np.ndarray, peak: float = 0.35) -> np.ndarray:
    max_val = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if max_val > 1e-6:
        samples = samples * (peak / max_val)
    return samples.astype(np.float32)


def _synth_weather_ambience(rng: np.random.Generator, duration_sec: float = 6.0) -> np.ndarray:
    """Filtered brown/pink-like noise with slow sinusoidal swells for rain/wind/storm."""
    n = int(_SAMPLE_RATE * duration_sec)
    white = rng.normal(0.0, 1.0, n).astype(np.float64)

    # Leaky integrator for warm brown/pink roll-off
    brown = np.empty(n, dtype=np.float64)
    acc = 0.0
    for i in range(n):
        acc = 0.96 * acc + 0.04 * white[i]
        brown[i] = acc

    # Blend subtle rain texture (smoothed white) with deeper wind/storm body
    kernel = np.ones(9, dtype=np.float64) / 9.0
    rain_texture = np.convolve(white, kernel, mode="same")
    combined = 0.75 * brown + 0.25 * rain_texture

    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    swell = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.22 * t)
    audio = (combined * swell).astype(np.float32)
    return _apply_edge_fade(_normalize_peak(audio, peak=0.30), _SAMPLE_RATE)


def _synth_fire_ambience(rng: np.random.Generator, duration_sec: float = 6.0) -> np.ndarray:
    """Warm hearth rumble with gentle random crackles."""
    n = int(_SAMPLE_RATE * duration_sec)
    white = rng.normal(0.0, 1.0, n).astype(np.float64)
    rumble = np.empty(n, dtype=np.float64)
    acc = 0.0
    for i in range(n):
        acc = 0.985 * acc + 0.015 * white[i]
        rumble[i] = acc

    crackles = np.zeros(n, dtype=np.float64)
    num_pops = int(duration_sec * 6)
    pop_len = int(_SAMPLE_RATE * 0.025)
    pop_env = np.exp(-np.linspace(0.0, 8.0, pop_len))
    for start in rng.integers(0, max(1, n - pop_len), size=num_pops):
        amp = float(rng.uniform(0.15, 0.45))
        crackles[start : start + pop_len] += amp * rng.normal(0.0, 1.0, pop_len) * pop_env

    audio = (0.7 * rumble + 0.3 * crackles).astype(np.float32)
    return _apply_edge_fade(_normalize_peak(audio, peak=0.30), _SAMPLE_RATE)


def _synth_bell_sfx(duration_sec: float = 1.6) -> np.ndarray:
    """Resonant metallic bell harmonics with exponential decay."""
    n = int(_SAMPLE_RATE * duration_sec)
    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    partials = [
        (784.0, 1.0, 3.2),
        (1568.0, 0.55, 4.5),
        (2352.0, 0.35, 6.0),
        (3136.0, 0.20, 7.5),
    ]
    signal = np.zeros(n, dtype=np.float64)
    for freq, amp, decay in partials:
        signal += amp * np.sin(2.0 * np.pi * freq * t) * np.exp(-decay * t)
    return _apply_edge_fade(_normalize_peak(signal.astype(np.float32), peak=0.45), _SAMPLE_RATE, fade_ms=5.0)


def _synth_impact_sfx(rng: np.random.Generator, duration_sec: float = 1.4) -> np.ndarray:
    """Rhythmic low-frequency thuds for footsteps, knocks, or doors."""
    n = int(_SAMPLE_RATE * duration_sec)
    signal = np.zeros(n, dtype=np.float64)
    hit_len = int(_SAMPLE_RATE * 0.14)
    t_hit = np.linspace(0.0, 0.14, hit_len, endpoint=False)

    for idx, offset_sec in enumerate((0.05, 0.42, 0.78)):
        start = int(offset_sec * _SAMPLE_RATE)
        if start + hit_len >= n:
            break
        base_freq = 95.0 - idx * 6.0
        thud = (
            np.sin(2.0 * np.pi * base_freq * t_hit) * np.exp(-26.0 * t_hit)
            + 0.35 * rng.normal(0.0, 1.0, hit_len) * np.exp(-55.0 * t_hit)
        )
        signal[start : start + hit_len] += thud

    return _apply_edge_fade(_normalize_peak(signal.astype(np.float32), peak=0.45), _SAMPLE_RATE, fade_ms=5.0)


def _synth_ambient_pad(duration_sec: float = 5.0) -> np.ndarray:
    """Soft low ambient pad used as a generic procedural fallback."""
    n = int(_SAMPLE_RATE * duration_sec)
    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    pad = (
        0.55 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 164.81 * t)
        + 0.20 * np.sin(2.0 * np.pi * 220.0 * t)
    )
    swell = 0.75 + 0.25 * np.sin(2.0 * np.pi * 0.2 * t)
    return _apply_edge_fade(_normalize_peak((pad * swell).astype(np.float32), peak=0.25), _SAMPLE_RATE, fade_ms=80.0)


def _generate_procedural_audio(cue: SceneCue, cache_key: str) -> tuple[np.ndarray, int]:
    desc = cue.description.lower()
    seed = int(cache_key[:8], 16)
    rng = np.random.default_rng(seed)

    if any(k in desc for k in ("bell", "chime", "ring", "gong", "clock", "phone")):
        return _synth_bell_sfx(), _SAMPLE_RATE
    if any(k in desc for k in ("footstep", "step", "knock", "tap", "door", "thud", "bang")):
        return _synth_impact_sfx(rng), _SAMPLE_RATE
    if any(k in desc for k in ("fire", "fireplace", "hearth", "ember", "crackle")):
        return _synth_fire_ambience(rng), _SAMPLE_RATE
    if any(k in desc for k in ("rain", "wind", "storm", "gale", "thunder", "ocean", "sea", "water")):
        return _synth_weather_ambience(rng), _SAMPLE_RATE
    if cue.cue_type == "sfx":
        return _synth_impact_sfx(rng), _SAMPLE_RATE
    return _synth_ambient_pad(), _SAMPLE_RATE


class HybridSoundResolver(SoundResolver):
    """3-tier cue resolver: manual asset override -> Freesound API -> procedural numpy fallback."""

    def __init__(
        self,
        freesound_api_key: Optional[str] = None,
        timeout: float = 15.0,
    ) -> None:
        self._explicit_api_key = freesound_api_key
        self.timeout = timeout

    def _get_api_key(self) -> str:
        return (self._explicit_api_key or os.getenv("FREESOUND_API_KEY") or "").strip()

    def _try_freesound(
        self,
        cue: SceneCue,
        cache_dir: Path,
        cache_key: str,
        api_key: str,
    ) -> Optional[Path]:
        headers = {"Authorization": f"Token {api_key}"}
        params = {
            "query": cue.description,
            "fields": "id,name,previews,duration",
            "page_size": 3,
        }
        try:
            search_resp = httpx.get(
                _FREESOUND_SEARCH_URL,
                params=params,
                headers=headers,
                timeout=self.timeout,
            )
            search_resp.raise_for_status()
            results = search_resp.json().get("results", [])
            for result in results:
                previews = result.get("previews") or {}
                preview_url = previews.get("preview-hq-mp3") or previews.get("preview-lq-mp3")
                if not preview_url:
                    continue

                dl_resp = httpx.get(preview_url, follow_redirects=True, timeout=self.timeout)
                dl_resp.raise_for_status()
                target = cache_dir / f"{cache_key}.mp3"
                target.write_bytes(dl_resp.content)
                return target
        except Exception:
            return None
        return None

    def resolve(self, cue: SceneCue, cache_dir: Path) -> Optional[Path]:
        # Tier 1: Manual asset override
        if cue.asset_path:
            override = Path(cue.asset_path)
            if override.is_file():
                return override

        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = _cue_cache_key(cue)

        # Reuse cached asset if previously resolved
        for ext in (".mp3", ".wav"):
            cached_path = cache_dir / f"{cache_key}{ext}"
            if cached_path.is_file():
                return cached_path

        # Tier 2: Freesound API
        api_key = self._get_api_key()
        if api_key:
            downloaded = self._try_freesound(cue, cache_dir, cache_key, api_key)
            if downloaded is not None:
                return downloaded

        # Tier 3: Offline procedural fallback
        samples, sample_rate = _generate_procedural_audio(cue, cache_key)
        wav_path = cache_dir / f"{cache_key}.wav"
        sf.write(str(wav_path), samples, sample_rate, subtype="FLOAT")
        return wav_path


def resolve_project_cues(
    project: Project,
    cache_dir: Path,
    project_path: Optional[Path] = None,
    resolver: Optional[SoundResolver] = None,
) -> int:
    """Resolve all scene cues across a Project, updating asset_path and optionally saving project.json."""
    active_resolver = resolver or HybridSoundResolver()
    resolved_count = 0

    for chapter in project.chapters:
        for cue in chapter.scene_cues:
            asset_path = active_resolver.resolve(cue, Path(cache_dir))
            if asset_path is not None:
                cue.asset_path = str(asset_path)
                resolved_count += 1

    if project_path is not None:
        project.save_json(project_path)

    return resolved_count
