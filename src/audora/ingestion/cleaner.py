"""Text cleaning and TTS normalization utilities for book ingestion."""

from __future__ import annotations

import re

_PUNCTUATION_MAP = str.maketrans(
    {
        "\u00a0": " ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2013": "-",
        "\u2014": "--",
        "\u2015": "--",
        "\u2026": "...",
    }
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_DEHYPHENATE_RE = re.compile(r"([A-Za-z])-[ \t]*\n[ \t]*([A-Za-z])")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n[ \t]*\n+")
_INLINE_WHITESPACE_RE = re.compile(r"[ \t]+")

# TTS normalization patterns
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_HEADING_RE = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+", re.MULTILINE)
_MD_BLOCKQUOTE_RE = re.compile(r"^[ \t]*>[ \t]*", re.MULTILINE)
_MD_BOLD_ITALIC_STAR_RE = re.compile(r"\*{1,3}([^*]+?)\*{1,3}")
_MD_BOLD_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_{1,3}([^_]+?)_{1,3}(?!\w)")
_MD_CODE_RE = re.compile(r"`([^`]+?)`")
_STRAY_MD_CHARS_RE = re.compile(r"[`*_~]+")

_ABBREVIATION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bMr\."), "Mister"),
    (re.compile(r"\bMrs\."), "Missus"),
    (re.compile(r"\bDr\."), "Doctor"),
    (re.compile(r"\bProf\."), "Professor"),
    (re.compile(r"\bSgt\."), "Sergeant"),
    (re.compile(r"\bCapt\."), "Captain"),
    (re.compile(r"\bLt\."), "Lieutenant"),
    (re.compile(r"\bCol\."), "Colonel"),
    (re.compile(r"\bGen\."), "General"),
    (re.compile(r"\bRev\."), "Reverend"),
    (re.compile(r"\betc\.", re.IGNORECASE), "et cetera"),
]
_STREET_ST_RE = re.compile(r"(\b[A-Z][a-z]+\s+)St\.(?=\s*(?:$|[.,;:!?-]|[a-z]))")
_SAINT_ST_RE = re.compile(r"\bSt\.")

_DASH_BEFORE_PUNCT_RE = re.compile(r"\s*(?:--+|\u2014|\u2015)\s*(?=[.!?,;:])")
_DASH_AT_END_RE = re.compile(r"\s*(?:--+|\u2014|\u2015)\s*$")
_DASH_MID_RE = re.compile(r"\s*(?:--+|\u2014|\u2015)\s*")
_COMMA_DUPE_RE = re.compile(r"(?:,\s*){2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:])")


def clean_text(text: str) -> str:
    """Normalize line endings, de-hyphenate wrapped words, unwrap paragraphs, and clean punctuation."""
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    normalized = normalized.translate(_PUNCTUATION_MAP)
    normalized = _DEHYPHENATE_RE.sub(r"\1\2", normalized)

    raw_paragraphs = _PARAGRAPH_SPLIT_RE.split(normalized.strip())
    cleaned_paragraphs: list[str] = []
    for raw_para in raw_paragraphs:
        unwrapped = re.sub(r"[ \t]*\n[ \t]*", " ", raw_para)
        collapsed = _INLINE_WHITESPACE_RE.sub(" ", unwrapped).strip()
        if collapsed:
            cleaned_paragraphs.append(collapsed)

    return "\n\n".join(cleaned_paragraphs)


def normalize_for_tts(text: str) -> str:
    """Prepare a single dialogue or narration line for clean TTS pronunciation."""
    if not text:
        return ""

    result = text.translate(_PUNCTUATION_MAP)
    result = _ZERO_WIDTH_RE.sub("", result)

    # Strip markdown/formatting artifacts while preserving text content.
    result = _MD_LINK_RE.sub(r"\1", result)
    result = _MD_HEADING_RE.sub("", result)
    result = _MD_BLOCKQUOTE_RE.sub("", result)
    result = _MD_CODE_RE.sub(r"\1", result)
    result = _MD_BOLD_ITALIC_STAR_RE.sub(r"\1", result)
    result = _MD_BOLD_ITALIC_UNDER_RE.sub(r"\1", result)
    result = _STRAY_MD_CHARS_RE.sub("", result)

    # Expand common titles and abbreviations.
    for pattern, replacement in _ABBREVIATION_PATTERNS:
        result = pattern.sub(replacement, result)
    result = _STREET_ST_RE.sub(r"\1Street", result)
    result = _SAINT_ST_RE.sub("Saint", result)

    # Convert dashes into clean pause punctuation.
    result = _DASH_BEFORE_PUNCT_RE.sub("", result)
    result = _DASH_AT_END_RE.sub("...", result)
    result = _DASH_MID_RE.sub(", ", result)
    result = _COMMA_DUPE_RE.sub(", ", result)
    result = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", result)

    return _INLINE_WHITESPACE_RE.sub(" ", result).strip()
