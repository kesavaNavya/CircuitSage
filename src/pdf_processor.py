"""PDF extraction and cleaning module for CircuitSage.

Extracts text page-by-page using PyMuPDF while preserving exact 1-indexed
PDF page numbers, textbook metadata, hierarchical section titles from PDF
bookmarks, and mathematical notation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from config import TEXTBOOK_BY_FILENAME, TEXTBOOKS, TEXTBOOKS_DIR, TextbookConfig


@dataclass
class ExtractedPage:
    """Represents a single extracted and cleaned PDF page."""

    text: str
    document: str
    filename: str
    page: int  # 1-indexed PDF page number
    section: str
    prev_section: str = ""
    is_supplementary: bool = False


_TOC_LEADER_RE = re.compile(r"(?:\.{3,}|(?:\.\s){2,})")
_CHAPTER_NUM_RE = re.compile(r"^(\d+)\s+([A-Z].+)$")
_SUBSECTION_NUM_RE = re.compile(r"^(\d+\.\d+)\s+(.+)$")
_APPENDIX_RE = re.compile(r"^Appendix\s+[A-Z]\b", re.IGNORECASE)


def _is_toc_index_bookmark(level: int, title: str, page_num: int) -> bool:
    """Return True if a PDF bookmark points into the front-matter Table of Contents."""
    if _TOC_LEADER_RE.search(title):
        return True
    if page_num <= 13 and (title.startswith("Chapter ") or "Chapter Objectives" in title):
        return True
    return False


def build_page_section_map(doc: pymupdf.Document, filename: str) -> dict[int, tuple[str, str]]:
    """Map every 1-indexed PDF page number to (prev_section, end_of_page_section)."""
    total_pages = len(doc)
    page_sections: dict[int, tuple[str, str]] = {}

    if filename == "Electronics_Reference_Pack.pdf":
        for idx in range(total_pages):
            lines = [ln.strip() for ln in doc[idx].get_text("text").splitlines() if ln.strip()]
            heading = "Reference Notes"
            for i, ln in enumerate(lines):
                if ln == "ELECTRONICS REFERENCE PACK" and i + 1 < len(lines):
                    heading = lines[i + 1]
                    break
            page_sections[idx + 1] = (heading, heading)
        return page_sections

    raw_toc = doc.get_toc()
    bookmarks_by_page: dict[int, list[tuple[int, str]]] = {}
    for level, title, page_num in raw_toc:
        clean_title = re.sub(r"\s+", " ", title).strip()
        if not clean_title or page_num < 1 or page_num > total_pages:
            continue
        if _is_toc_index_bookmark(level, clean_title, page_num):
            continue
        bookmarks_by_page.setdefault(page_num, []).append((level, clean_title))

    current_chapter = "Front Matter"
    current_section = ""

    def _format(ch: str, sec: str) -> str:
        if sec and sec != ch:
            return f"{ch} > {sec}"
        return ch

    for page_num in range(1, total_pages + 1):
        prev_label = _format(current_chapter, current_section)
        entries = bookmarks_by_page.get(page_num, [])
        for level, title in entries:
            if level == 1:
                if _CHAPTER_NUM_RE.match(title):
                    m = _CHAPTER_NUM_RE.match(title)
                    current_chapter = f"Chapter {m.group(1)}: {m.group(2)}"
                    current_section = ""
                elif _APPENDIX_RE.match(title):
                    current_chapter = title
                    current_section = ""
                elif _SUBSECTION_NUM_RE.match(title) or title in {
                    "Preface",
                    "Table of Contents",
                    "Acknowledgements",
                    "Summary",
                }:
                    current_section = title
                else:
                    if page_num < 14 and "Objectives" not in title:
                        current_chapter = title
                        current_section = ""
                    else:
                        current_section = title
            elif level == 2 and not title.endswith(".") and len(title) < 80:
                if not current_section:
                    current_section = title

        end_label = _format(current_chapter, current_section)
        page_sections[page_num] = (prev_label, end_label)

    return page_sections


def clean_page_text(raw_text: str, page_num: int | None = None) -> str:
    """Clean PDF extraction artifacts while preserving equations and math symbols."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    raw_lines = [ln.rstrip() for ln in text.split("\n")]

    # Deduplicate OpenOffice drop-shadow / double-layer heading lines
    deduped_lines: list[str] = []
    for ln in raw_lines:
        stripped = ln.strip()
        if (
            deduped_lines
            and stripped
            and stripped == deduped_lines[-1].strip()
            and len(stripped) <= 120
        ):
            continue
        deduped_lines.append(ln)

    while deduped_lines and not deduped_lines[0].strip():
        deduped_lines.pop(0)
    while deduped_lines and not deduped_lines[-1].strip():
        deduped_lines.pop()

    # Remove isolated standalone PDF page number at top or bottom edge only
    if page_num is not None and deduped_lines:
        page_str = str(page_num)
        if deduped_lines[0].strip() == page_str:
            deduped_lines.pop(0)
        if deduped_lines and deduped_lines[-1].strip() == page_str:
            deduped_lines.pop()

    cleaned = "\n".join(deduped_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_pdf_pages(
    pdf_path: Path,
    book_config: TextbookConfig | None = None,
) -> list[ExtractedPage]:
    """Extract all pages from a single PDF with exact PDF page numbers and sections."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"Textbook PDF not found: {pdf_path}")

    cfg = book_config or TEXTBOOK_BY_FILENAME.get(pdf_path.name)
    document_title = cfg.title if cfg else pdf_path.stem.replace("_", " ")
    is_supplementary = cfg.is_supplementary if cfg else False

    pages: list[ExtractedPage] = []
    with pymupdf.open(pdf_path) as doc:
        section_map = build_page_section_map(doc, pdf_path.name)
        for idx in range(len(doc)):
            pdf_page_num = idx + 1
            raw_text = doc[idx].get_text("text")
            cleaned = clean_page_text(raw_text, page_num=pdf_page_num)
            if not cleaned:
                continue
            prev_sec, end_sec = section_map.get(pdf_page_num, ("General", "General"))
            pages.append(
                ExtractedPage(
                    text=cleaned,
                    document=document_title,
                    filename=pdf_path.name,
                    page=pdf_page_num,
                    section=end_sec,
                    prev_section=prev_sec,
                    is_supplementary=is_supplementary,
                )
            )
    return pages


def resolve_textbook_paths(
    textbooks_dir: Path = TEXTBOOKS_DIR,
    include_supplementary: bool = True,
) -> list[tuple[Path, TextbookConfig]]:
    """Locate configured textbook PDFs inside textbooks_dir."""
    found: list[tuple[Path, TextbookConfig]] = []
    for cfg in TEXTBOOKS:
        if cfg.is_supplementary and not include_supplementary:
            continue
        candidate = textbooks_dir / cfg.filename
        if candidate.exists():
            found.append((candidate, cfg))
    return found


def extract_all_textbooks(
    textbooks_dir: Path = TEXTBOOKS_DIR,
    include_supplementary: bool = True,
) -> list[ExtractedPage]:
    """Extract pages across all available configured textbooks."""
    all_pages: list[ExtractedPage] = []
    for pdf_path, cfg in resolve_textbook_paths(textbooks_dir, include_supplementary):
        all_pages.extend(extract_pdf_pages(pdf_path, cfg))
    return all_pages
