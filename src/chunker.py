"""Section-aware, page-preserving text chunker for CircuitSage."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from config import (
    CHUNK_OVERLAP_TOKENS,
    CHUNK_TARGET_TOKENS,
    CHUNKS_FILE,
    MIN_PAGE_MERGE_TOKENS,
)
from src.pdf_processor import ExtractedPage

# Match numbered textbook section headings (e.g. "3.6 Kirchhoff's Voltage Law (KVL)")
_INLINE_SECTION_RE = re.compile(r"^(\d+\.\d+\s+[A-Z][^\n]{2,90})$")
_NOISE_PAGE_RE = re.compile(
    r"^(?:Notes\b.*|This page intentionally left blank.*|Comic courtesy of xkcd\.com.*|\d+)$",
    re.IGNORECASE | re.DOTALL,
)


def estimate_tokens(text: str) -> int:
    """Approximate token count (~1.3 tokens per whitespace-delimited word)."""
    words = len(text.split())
    return max(1, int(round(words * 1.3))) if words else 0


def _is_skippable_page(page: ExtractedPage) -> bool:
    """Skip Table of Contents listing pages and blank/comic/Notes-only pages."""
    if "Table of Contents" in page.section:
        return True
    stripped = page.text.strip()
    if estimate_tokens(stripped) < 8:
        return True
    if _NOISE_PAGE_RE.match(stripped) and estimate_tokens(stripped) < 30:
        return True
    return False


def _split_page_into_section_blocks(page: ExtractedPage) -> list[tuple[str, str]]:
    """Split a page whenever an explicit numbered section heading starts mid-page."""
    lines = page.text.splitlines()
    blocks: list[tuple[str, list[str]]] = []

    # If a new section heading starts mid-page, lines before it belong to prev_section.
    has_midpage_heading = any(
        _INLINE_SECTION_RE.match(ln.strip()) for ln in lines[2:]
    )
    current_section = (
        page.prev_section if (has_midpage_heading and page.prev_section) else page.section
    )
    chapter_prefix = page.section.split(" > ")[0] if " > " in page.section else page.section
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        is_inline_heading = bool(_INLINE_SECTION_RE.match(stripped))
        if (
            is_inline_heading
            and current_lines
            and sum(len(x.strip()) for x in current_lines) > 40
        ):
            blocks.append((current_section, current_lines))
            current_lines = [line]
            if chapter_prefix and not stripped.startswith(chapter_prefix) and not chapter_prefix.startswith("Front Matter"):
                current_section = f"{chapter_prefix} > {stripped}"
            else:
                current_section = stripped
        else:
            if is_inline_heading and not current_lines:
                if chapter_prefix and not stripped.startswith(chapter_prefix) and not chapter_prefix.startswith("Front Matter"):
                    current_section = f"{chapter_prefix} > {stripped}"
                else:
                    current_section = stripped
            current_lines.append(line)

    if current_lines:
        blocks.append((current_section, current_lines))

    return [(sec, "\n".join(lns).strip()) for sec, lns in blocks if "\n".join(lns).strip()]


def _split_into_segments(text: str, max_tokens: int) -> list[str]:
    """Split text along paragraph/blank-line boundaries, falling back to lines."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    segments: list[str] = []

    for para in paragraphs:
        if estimate_tokens(para) <= max_tokens:
            segments.append(para)
        else:
            lines = [ln.rstrip() for ln in para.splitlines() if ln.strip()]
            buf: list[str] = []
            for ln in lines:
                candidate = "\n".join(buf + [ln])
                if buf and estimate_tokens(candidate) > max_tokens:
                    segments.append("\n".join(buf))
                    buf = [ln]
                else:
                    buf.append(ln)
            if buf:
                segments.append("\n".join(buf))

    return segments


def _tail_overlap_words(text: str, overlap_tokens: int) -> str:
    """Return trailing ~overlap_tokens words from text to seed the next chunk."""
    if overlap_tokens <= 0:
        return ""
    max_words = max(1, int(overlap_tokens / 1.3))
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[-max_words:])


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def chunk_pages(
    pages: Iterable[ExtractedPage],
    target_tokens: int = CHUNK_TARGET_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
    min_page_merge_tokens: int = MIN_PAGE_MERGE_TOKENS,
) -> list[dict]:
    """Convert extracted pages into section-aware chunks with exact page metadata.

    Pages are never merged blindly across sections; only very short pages
    (< min_page_merge_tokens) within the exact same document and section may be
    combined with the following page, and when that occurs both page numbers are
    preserved in ``pages``.
    """
    filtered_pages = [p for p in pages if not _is_skippable_page(p)]
    if not filtered_pages:
        return []

    grouped_entries: list[dict] = []
    i = 0
    while i < len(filtered_pages):
        p = filtered_pages[i]
        blocks = _split_page_into_section_blocks(p)
        if (
            len(blocks) == 1
            and estimate_tokens(blocks[0][1]) < min_page_merge_tokens
            and i + 1 < len(filtered_pages)
            and filtered_pages[i + 1].filename == p.filename
            and filtered_pages[i + 1].section == p.section
        ):
            nxt = filtered_pages[i + 1]
            nxt_blocks = _split_page_into_section_blocks(nxt)
            merged_text = f"{blocks[0][1]}\n\n{nxt_blocks[0][1]}"
            grouped_entries.append(
                {
                    "document": p.document,
                    "filename": p.filename,
                    "section": blocks[0][0],
                    "pages": [p.page, nxt.page],
                    "text": merged_text,
                    "is_supplementary": p.is_supplementary,
                }
            )
            for sec, blk_txt in nxt_blocks[1:]:
                grouped_entries.append(
                    {
                        "document": nxt.document,
                        "filename": nxt.filename,
                        "section": sec,
                        "pages": [nxt.page],
                        "text": blk_txt,
                        "is_supplementary": nxt.is_supplementary,
                    }
                )
            i += 2
            continue

        for sec, blk_txt in blocks:
            grouped_entries.append(
                {
                    "document": p.document,
                    "filename": p.filename,
                    "section": sec,
                    "pages": [p.page],
                    "text": blk_txt,
                    "is_supplementary": p.is_supplementary,
                }
            )
        i += 1

    chunks: list[dict] = []
    chunk_counters: dict[tuple[str, int], int] = {}

    for entry in grouped_entries:
        segments = _split_into_segments(entry["text"], max_tokens=target_tokens)
        if not segments:
            continue

        built_texts: list[str] = []
        current_parts: list[str] = []

        for seg in segments:
            candidate = "\n\n".join(current_parts + [seg])
            if current_parts and estimate_tokens(candidate) > target_tokens:
                chunk_text = "\n\n".join(current_parts).strip()
                built_texts.append(chunk_text)
                overlap_seed = _tail_overlap_words(chunk_text, overlap_tokens)
                current_parts = [overlap_seed, seg] if overlap_seed else [seg]
            else:
                current_parts.append(seg)

        if current_parts:
            built_texts.append("\n\n".join(current_parts).strip())

        primary_page = entry["pages"][0]
        doc_slug = _slugify(Path(entry["filename"]).stem)

        for chunk_text in built_texts:
            if not chunk_text:
                continue
            key = (doc_slug, primary_page)
            idx = chunk_counters.get(key, 0)
            chunk_counters[key] = idx + 1
            chunk_id = f"{doc_slug}_p{primary_page:04d}_c{idx:02d}"
            chunks.append(
                {
                    "text": chunk_text,
                    "document": entry["document"],
                    "filename": entry["filename"],
                    "section": entry["section"],
                    "page": primary_page,
                    "pages": entry["pages"],
                    "chunk_id": chunk_id,
                    "token_estimate": estimate_tokens(chunk_text),
                    "is_supplementary": entry["is_supplementary"],
                }
            )

    return chunks


def save_chunks_jsonl(chunks: Iterable[dict], output_path: Path = CHUNKS_FILE) -> Path:
    """Persist chunks to JSONL format."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return output_path


def load_chunks_jsonl(input_path: Path = CHUNKS_FILE) -> list[dict]:
    """Load chunks from a JSONL file."""
    input_path = Path(input_path)
    if not input_path.exists():
        return []
    chunks: list[dict] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks
