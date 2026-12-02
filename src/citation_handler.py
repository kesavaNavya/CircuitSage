"""Citation formatting and verification helpers for CircuitSage."""

from __future__ import annotations

import re
from typing import Iterable

from src.retrieval import RetrievedPassage

_PAGE_REF_RE = re.compile(r"\bPDF\s+pp?\.\s*(\d+)(?:[–-](\d+))?", re.IGNORECASE)


def format_page_label(passage: RetrievedPassage) -> str:
    """Format exact PDF page or page range for a passage."""
    pages = sorted(set(passage.pages)) if passage.pages else [passage.page]
    if len(pages) == 1:
        return f"PDF p. {pages[0]}"
    return f"PDF pp. {pages[0]}–{pages[-1]}"


def format_citation(passage: RetrievedPassage) -> str:
    """Format a standardized textbook citation from verified retrieval metadata."""
    return f"{passage.document}, {format_page_label(passage)}"


def deduplicate_sources(passages: Iterable[RetrievedPassage]) -> list[dict]:
    """Return unique (document, page) source records preserving rank order."""
    seen: set[tuple[str, int]] = set()
    sources: list[dict] = []
    for p in passages:
        key = (p.document, p.page)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "document": p.document,
                "filename": p.filename,
                "page": p.page,
                "pages": p.pages,
                "section": p.section,
                "citation": format_citation(p),
                "chunk_id": p.chunk_id,
                "rank": p.rank,
                "final_score": p.final_score,
                "dense_score": p.dense_score,
                "bm25_score": p.bm25_score,
                "rrf_score": p.rrf_score,
                "rerank_score": p.rerank_score,
                "text": p.text,
            }
        )
    return sources


def verify_answer_citations(
    answer_text: str,
    passages: Iterable[RetrievedPassage],
) -> tuple[bool, list[int]]:
    """Verify every PDF page number mentioned in answer_text exists in passages.

    Returns (all_valid, ungrounded_pages).
    """
    allowed_pages: set[int] = set()
    for p in passages:
        allowed_pages.add(p.page)
        for pg in p.pages:
            allowed_pages.add(pg)

    cited_pages: list[int] = []
    for m in _PAGE_REF_RE.finditer(answer_text):
        cited_pages.append(int(m.group(1)))
        if m.group(2):
            cited_pages.append(int(m.group(2)))

    ungrounded = sorted({pg for pg in cited_pages if pg not in allowed_pages})
    return (len(ungrounded) == 0, ungrounded)
