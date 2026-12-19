"""Tests for Audora's book ingestion, text cleaning, and TTS normalization."""

from pathlib import Path

import pytest
from ebooklib import epub

from audora.ingestion.cleaner import clean_text, normalize_for_tts
from audora.ingestion.parser import RawBook, ingest_book

SAMPLE_SHERLOCK_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "samples" / "sherlock_excerpt.txt"
)


def test_clean_text_dehyphenates_unwraps_and_preserves_paragraphs() -> None:
    raw = (
        "\u201cLook,\u201d he said\u2014pointing toward\r\n"
        "the some-\r\nthing hidden   behind the door.\r\n\r\n"
        "A second\nparagraph   with\tmultiple   spaces\nand \u2018quoted\u2019 words\u2026"
    )
    cleaned = clean_text(raw)

    assert cleaned == (
        '"Look," he said--pointing toward the something hidden behind the door.\n\n'
        "A second paragraph with multiple spaces and 'quoted' words..."
    )


def test_normalize_for_tts_expands_titles_dashes_and_strips_markdown() -> None:
    raw = (
        "**Dr. Watson** met *Mr. Holmes* and Mrs. Hudson near Baker St. — "
        "near St. James's Park -- and `everything` changed--."
    )
    normalized = normalize_for_tts(raw)

    assert "Doctor Watson" in normalized
    assert "Mister Holmes" in normalized
    assert "Missus Hudson" in normalized
    assert "Baker Street" in normalized
    assert "Saint James's Park" in normalized
    assert "*" not in normalized
    assert "`" not in normalized
    assert "--" not in normalized
    assert "\u2014" not in normalized
    assert "Baker Street, near Saint James's Park, and everything changed." in normalized


def test_ingest_sherlock_sample_txt() -> None:
    book = ingest_book(SAMPLE_SHERLOCK_PATH)

    assert isinstance(book, RawBook)
    assert len(book.chapters) == 1
    assert book.chapters[0].index == 1
    assert book.chapters[0].title == "Chapter 1"
    assert len(book.chapters[0].paragraphs) >= 6
    assert all(p.strip() for p in book.chapters[0].paragraphs)
    combined = "\n".join(book.chapters[0].paragraphs)
    assert "Sherlock Holmes" in combined
    assert "rain had beaten against the windows" in combined


def test_ingest_txt_without_headings_falls_back_to_chapter_1(tmp_path: Path) -> None:
    txt_file = tmp_path / "plain_story.txt"
    txt_file.write_text(
        "First paragraph line one\nline two.\n\nSecond paragraph.",
        encoding="utf-8",
    )

    book = ingest_book(txt_file)
    assert len(book.chapters) == 1
    assert book.chapters[0].index == 1
    assert book.chapters[0].title == "Chapter 1"
    assert book.chapters[0].paragraphs == [
        "First paragraph line one line two.",
        "Second paragraph.",
    ]


def test_ingest_generated_epub(tmp_path: Path) -> None:
    epub_path = tmp_path / "sample_novel.epub"

    book = epub.EpubBook()
    book.set_identifier("audora-test-book-001")
    book.set_title("A Study in Smoke")
    book.set_language("en")
    book.add_author("Arthur Conan Doyle")

    cover = epub.EpubHtml(title="Cover", file_name="cover.xhtml", lang="en")
    cover.content = "<html><body><h1>Cover</h1></body></html>"

    chap1 = epub.EpubHtml(title="Chapter 1", file_name="chap_01.xhtml", lang="en")
    chap1.content = (
        "<html><body>"
        "<h1>Chapter 1: The Fog</h1>"
        "<p>The fog crept down Baker Street.</p>"
        "<p>\u201cCome at once,\u201d said Holmes.</p>"
        "</body></html>"
    )

    chap2 = epub.EpubHtml(title="Chapter 2", file_name="chap_02.xhtml", lang="en")
    chap2.content = (
        "<html><body>"
        "<h2>Chapter 2: The Clues</h2>"
        "<p>Footprints led across the damp cobblestones.</p>"
        "</body></html>"
    )

    nav = epub.EpubNav()
    book.add_item(cover)
    book.add_item(chap1)
    book.add_item(chap2)
    book.add_item(epub.EpubNcx())
    book.add_item(nav)

    book.toc = (
        epub.Link("chap_01.xhtml", "Chapter 1: The Fog", "chap1"),
        epub.Link("chap_02.xhtml", "Chapter 2: The Clues", "chap2"),
    )
    book.spine = [cover, "nav", chap1, chap2]

    epub.write_epub(str(epub_path), book)

    parsed = ingest_book(epub_path)
    assert parsed.title == "A Study in Smoke"
    assert parsed.author == "Arthur Conan Doyle"
    assert len(parsed.chapters) == 2

    assert parsed.chapters[0].index == 1
    assert parsed.chapters[0].title == "Chapter 1: The Fog"
    assert parsed.chapters[0].paragraphs == [
        "The fog crept down Baker Street.",
        '"Come at once," said Holmes.',
    ]

    assert parsed.chapters[1].index == 2
    assert parsed.chapters[1].title == "Chapter 2: The Clues"
    assert parsed.chapters[1].paragraphs == [
        "Footprints led across the damp cobblestones.",
    ]


def test_ingest_unsupported_extension_raises_value_error(tmp_path: Path) -> None:
    pdf_file = tmp_path / "book.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy")

    with pytest.raises(ValueError, match="Unsupported book format"):
        ingest_book(pdf_file)
