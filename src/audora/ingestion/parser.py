"""Book parsers for TXT and EPUB files producing normalized chapter structures."""

from __future__ import annotations

import re
from pathlib import Path

import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub
from pydantic import BaseModel, Field

from audora.ingestion.cleaner import clean_text

_CHAPTER_HEADING_RE = re.compile(
    r"^\s*(?:chapter|chap\.?)\s+(?:\d+|[ivxlcdm]+)\b"
    r"(?:\s*[:.\-\u2014]\s*[^\n]{1,100}|\s+[^\n.!?]{1,80})?\s*$",
    re.IGNORECASE,
)

_SKIP_ITEM_TOKEN_RE = re.compile(
    r"(?:^|[_\-/])(toc|nav|cover|titlepage|copyright)(?:[_\-.]|$)",
    re.IGNORECASE,
)


class RawChapter(BaseModel):
    """A single ingested chapter containing cleaned paragraphs."""

    index: int
    title: str
    paragraphs: list[str] = Field(default_factory=list)


class RawBook(BaseModel):
    """A parsed book ready for LLM script analysis."""

    title: str
    author: str
    chapters: list[RawChapter] = Field(default_factory=list)


def _split_paragraphs(text: str) -> list[str]:
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return [para.strip() for para in cleaned.split("\n\n") if para.strip()]


def _extract_txt_metadata(preamble_lines: list[str], fallback_title: str) -> tuple[str, str]:
    title = fallback_title
    author = "Unknown"
    non_empty = [line.strip() for line in preamble_lines if line.strip()]
    if not non_empty:
        return title, author

    for line in non_empty[:5]:
        lower = line.lower()
        if lower.startswith("title:"):
            candidate = line.split(":", 1)[1].strip()
            if candidate:
                title = candidate
        elif lower.startswith("author:"):
            candidate = line.split(":", 1)[1].strip()
            if candidate:
                author = candidate
        elif lower.startswith("by ") and author == "Unknown" and len(line) <= 80:
            candidate = line[3:].strip()
            if candidate:
                author = candidate

    if title == fallback_title and len(non_empty) <= 3 and ":" not in non_empty[0]:
        if not non_empty[0].lower().startswith("by "):
            title = non_empty[0]

    return title, author


def parse_txt(path: Path | str) -> RawBook:
    """Parse a UTF-8 plain-text book into chapters and cleaned paragraphs."""
    source = Path(path)
    raw = source.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    lines = raw.split("\n")

    heading_indices: list[tuple[int, str]] = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped and _CHAPTER_HEADING_RE.match(stripped):
            heading_indices.append((idx, stripped))

    fallback_title = source.stem.replace("_", " ").strip().title() or "Untitled"

    if not heading_indices:
        paragraphs = _split_paragraphs(raw)
        chapters = [RawChapter(index=1, title="Chapter 1", paragraphs=paragraphs)] if paragraphs else []
        return RawBook(title=fallback_title, author="Unknown", chapters=chapters)

    preamble = lines[: heading_indices[0][0]]
    title, author = _extract_txt_metadata(preamble, fallback_title)

    chapters: list[RawChapter] = []
    for chapter_num, (start_idx, heading) in enumerate(heading_indices, start=1):
        end_idx = heading_indices[chapter_num][0] if chapter_num < len(heading_indices) else len(lines)
        body_text = "\n".join(lines[start_idx + 1 : end_idx])
        paragraphs = _split_paragraphs(body_text)
        chapters.append(RawChapter(index=chapter_num, title=heading, paragraphs=paragraphs))

    return RawBook(title=title, author=author, chapters=chapters)


def _is_skippable_epub_item(item: epub.EpubHtml, soup: BeautifulSoup) -> bool:
    item_id = (item.get_id() or "").lower()
    item_name = (item.get_name() or "").lower()
    properties = [p.lower() for p in getattr(item, "properties", [])]

    if "nav" in properties:
        return True
    if soup.find("nav") is not None and len(soup.find_all("p")) == 0:
        return True
    if _SKIP_ITEM_TOKEN_RE.search(item_id) or _SKIP_ITEM_TOKEN_RE.search(item_name):
        if len(soup.find_all("p")) <= 1:
            return True

    full_text = soup.get_text(" ", strip=True)
    if not full_text:
        return True

    lowered = full_text.lower()
    if lowered in {"cover", "table of contents", "contents", "title page"}:
        return True

    return False


def _extract_epub_chapter(item: epub.EpubHtml, default_title: str) -> tuple[str, list[str]] | None:
    soup = BeautifulSoup(item.get_content(), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()

    if _is_skippable_epub_item(item, soup):
        return None

    title = default_title
    heading_tag = soup.find(["h1", "h2", "h3"])
    if heading_tag is not None:
        heading_text = clean_text(heading_tag.get_text(" ", strip=True))
        if heading_text:
            title = heading_text
        heading_tag.decompose()

    block_tags = soup.find_all(["p", "blockquote", "li"])
    if block_tags:
        raw_blocks = [tag.get_text(" ", strip=True) for tag in block_tags]
        paragraphs = _split_paragraphs("\n\n".join(raw_blocks))
    else:
        paragraphs = _split_paragraphs(soup.get_text("\n\n", strip=True))

    if not paragraphs:
        return None

    return title, paragraphs


def parse_epub(path: Path | str) -> RawBook:
    """Parse an EPUB book using ebooklib and BeautifulSoup's built-in html.parser."""
    source = Path(path)
    book = epub.read_epub(str(source))

    title_meta = book.get_metadata("DC", "title")
    author_meta = book.get_metadata("DC", "creator")

    title = (
        str(title_meta[0][0]).strip()
        if title_meta and title_meta[0] and str(title_meta[0][0]).strip()
        else source.stem.replace("_", " ").strip().title() or "Untitled"
    )
    author = (
        str(author_meta[0][0]).strip()
        if author_meta and author_meta[0] and str(author_meta[0][0]).strip()
        else "Unknown"
    )

    ordered_items: list[epub.EpubHtml] = []
    seen_ids: set[str] = set()

    for spine_entry in book.spine:
        item_id = spine_entry[0] if isinstance(spine_entry, tuple) else spine_entry
        item = book.get_item_with_id(item_id)
        if item is not None and item.get_type() == ebooklib.ITEM_DOCUMENT:
            ordered_items.append(item)
            seen_ids.add(item.get_id())

    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        if item.get_id() not in seen_ids:
            ordered_items.append(item)

    chapters: list[RawChapter] = []
    for item in ordered_items:
        next_index = len(chapters) + 1
        extracted = _extract_epub_chapter(item, default_title=f"Chapter {next_index}")
        if extracted is None:
            continue
        chapter_title, paragraphs = extracted
        chapters.append(
            RawChapter(index=next_index, title=chapter_title, paragraphs=paragraphs)
        )

    return RawBook(title=title, author=author, chapters=chapters)


def ingest_book(path: Path | str) -> RawBook:
    """Ingest a supported book file (.txt or .epub) into a normalized RawBook."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Book file not found: {source}")

    ext = source.suffix.lower()
    if ext == ".txt":
        return parse_txt(source)
    if ext == ".epub":
        return parse_epub(source)

    raise ValueError(
        f"Unsupported book format '{source.suffix or '(none)'}'. Supported formats: .txt, .epub."
    )
