from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pymupdf as fitz  # PyMuPDF


# Supports ordinary article numbers and inserted forms such as 58-1 or 58¹.
ARTICLE_HEADER_RE = re.compile(
    r"(?im)^[ \t]*(?P<number>\d{1,3}(?:[-–]\d+|[⁰¹²³⁴⁵⁶⁷⁸⁹]+)?)"
    r"[ \t]+straipsnis\.?[ \t]*(?P<title>[^\n]*)"
)

# A numbered paragraph usually begins on a separate line: "1. ...".
PARAGRAPH_RE = re.compile(r"(?m)^[ \t]*(?P<number>\d{1,2})\.[ \t]+(?=\S)")


@dataclass
class Chunk:
    chunk_id: str
    article_id: str
    article_title: str
    paragraph_id: str | None
    text: str
    page_start: int | None
    page_end: int | None
    source_file: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "Chunk":
        return cls(**value)


@dataclass
class ArticleCandidate:
    article_id: str
    title: str
    body: str
    start: int
    end: int


def _normalise_line(line: str) -> str:
    line = line.replace("\u00ad", "")  # soft hyphen
    line = line.replace("\xa0", " ")
    return re.sub(r"[ \t]+", " ", line).strip()


def clean_page_text(text: str) -> str:
    """Clean layout noise while retaining line breaks needed for legal structure."""
    output: list[str] = []
    for raw_line in text.replace("\r", "\n").splitlines():
        line = _normalise_line(raw_line)
        if not line:
            continue
        # Drop isolated page numbers, which otherwise look like legal paragraph numbers.
        if re.fullmatch(r"\d{1,4}", line):
            continue
        output.append(line)
    return "\n".join(output)


def extract_pdf_pages(pdf_path: Path) -> list[str]:
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}\n"
            "Download the Labour Code PDF and place it at data/raw/darbo_kodeksas.pdf, "
            "or pass its path with --pdf."
        )

    pages: list[str] = []
    with fitz.open(pdf_path) as document:
        for page in document:
            pages.append(clean_page_text(page.get_text("text", sort=True)))

    nonempty = sum(bool(page.strip()) for page in pages)
    if nonempty == 0:
        raise ValueError(
            "No selectable text was extracted from the PDF. It may be a scanned document. "
            "This starter implementation does not run OCR; use a text-based official PDF."
        )
    return pages


def _page_for_offset(offset: int, page_ranges: list[tuple[int, int, int]]) -> int | None:
    for page_number, start, end in page_ranges:
        if start <= offset < end:
            return page_number
    if page_ranges and offset >= page_ranges[-1][2]:
        return page_ranges[-1][0]
    return None


def _find_article_candidates(full_text: str) -> list[ArticleCandidate]:
    matches = list(ARTICLE_HEADER_RE.finditer(full_text))
    candidates: list[ArticleCandidate] = []

    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(full_text)
        article_id = match.group("number").strip()
        title = _normalise_line(match.group("title"))
        body = full_text[match.end():end].strip()

        # Ignore a heading with no meaningful body. The same article may occur in a table of contents;
        # duplicate occurrences are handled below by retaining the most substantial candidate.
        if len(body) < 8:
            continue
        candidates.append(ArticleCandidate(article_id, title, body, start, end))

    # A consolidated act may list every article in its table of contents and then reproduce it in full.
    # Select the longest occurrence for each article number, which normally selects the legal text.
    best_by_id: dict[str, ArticleCandidate] = {}
    for candidate in candidates:
        current = best_by_id.get(candidate.article_id)
        if current is None or len(candidate.body) > len(current.body):
            best_by_id[candidate.article_id] = candidate

    return sorted(best_by_id.values(), key=lambda item: item.start)


def _split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split an unusually long paragraph into bounded overlapping text windows."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return [text] if text else []

    # Prefer sentence boundaries. Lithuanian legal abbreviations can contain periods, so this is
    # deliberately a simple heuristic; all text is retained even if a sentence is imperfectly split.
    sentences = re.split(r"(?<=[.!?;])\s+", text)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if not sentence:
            continue
        proposed = f"{current} {sentence}".strip()
        if len(proposed) <= max_chars:
            current = proposed
            continue
        if current:
            pieces.append(current)
        if len(sentence) > max_chars:
            start = 0
            while start < len(sentence):
                end = min(start + max_chars, len(sentence))
                pieces.append(sentence[start:end].strip())
                if end == len(sentence):
                    break
                start = max(0, end - overlap_chars)
            current = ""
        else:
            current = sentence

    if current:
        pieces.append(current)

    # Add a small amount of overlap between sentence-level pieces for context continuity.
    if overlap_chars > 0 and len(pieces) > 1:
        with_overlap = [pieces[0]]
        for piece in pieces[1:]:
            previous_tail = pieces[len(with_overlap) - 1][-overlap_chars:]
            with_overlap.append(f"{previous_tail} {piece}".strip())
        pieces = with_overlap

    return pieces


def _article_paragraphs(body: str) -> list[tuple[str | None, str]]:
    matches = list(PARAGRAPH_RE.finditer(body))
    if not matches:
        return [(None, body.strip())] if body.strip() else []

    paragraphs: list[tuple[str | None, str]] = []
    preamble = body[:matches[0].start()].strip()
    if preamble:
        paragraphs.append((None, preamble))

    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        paragraph_text = body[match.start():end].strip()
        paragraphs.append((match.group("number"), paragraph_text))

    return paragraphs


def build_chunks(
    pdf_path: Path,
    max_chars: int = 1500,
    overlap_chars: int = 150,
) -> list[Chunk]:
    """Extract article-aware chunks from the PDF, retaining article/paragraph/page metadata."""
    if max_chars < 300:
        raise ValueError("max_chars should be at least 300 to retain useful legal context.")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be non-negative and smaller than max_chars.")

    pages = extract_pdf_pages(pdf_path)
    page_ranges: list[tuple[int, int, int]] = []
    cursor = 0
    for page_number, page_text in enumerate(pages, start=1):
        start = cursor
        end = start + len(page_text)
        page_ranges.append((page_number, start, end))
        cursor = end + 1  # one newline separator in the joined text

    full_text = "\n".join(pages)
    candidates = _find_article_candidates(full_text)
    if not candidates:
        raise ValueError(
            "Could not identify article headings. Check that the PDF contains selectable text and "
            "that article headings follow a pattern similar to '1 straipsnis.'."
        )

    source_file = pdf_path.name
    chunks: list[Chunk] = []
    for article in candidates:
        title = article.title or f"Darbo kodekso {article.article_id} straipsnis"
        for paragraph_id, paragraph_text in _article_paragraphs(article.body):
            paragraph_text = re.sub(r"\n{2,}", "\n", paragraph_text).strip()
            for part_index, part in enumerate(_split_long_text(paragraph_text, max_chars, overlap_chars), start=1):
                if not part.strip():
                    continue
                page_start = _page_for_offset(article.start, page_ranges)
                page_end = _page_for_offset(max(article.start, article.end - 1), page_ranges)
                heading = f"{article.article_id} straipsnis. {title}"
                if paragraph_id is not None:
                    heading += f" | {paragraph_id} dalis"
                if part_index > 1:
                    heading += f" | teksto tęsinys {part_index}"
                full_chunk_text = f"{heading}\n{part.strip()}"
                digest = hashlib.sha1(
                    f"{article.article_id}|{paragraph_id}|{part_index}|{part}".encode("utf-8")
                ).hexdigest()[:12]
                chunks.append(
                    Chunk(
                        chunk_id=f"art-{article.article_id}-p-{paragraph_id or 'na'}-{digest}",
                        article_id=article.article_id,
                        article_title=title,
                        paragraph_id=paragraph_id,
                        text=full_chunk_text,
                        page_start=page_start,
                        page_end=page_end,
                        source_file=source_file,
                    )
                )

    if not chunks:
        raise ValueError("Article headings were found, but no text chunks could be created.")
    return chunks


def save_chunks(chunks: Iterable[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    if not path.exists():
        raise FileNotFoundError(f"Chunk file not found: {path}. Run the ingest command first.")
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(Chunk.from_dict(json.loads(line)))
    return chunks
