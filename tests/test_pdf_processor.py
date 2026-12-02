"""Unit tests for PDF extraction and section-aware chunking."""

from pathlib import Path

from config import TEXTBOOKS_DIR
from src.chunker import chunk_pages, estimate_tokens
from src.pdf_processor import ExtractedPage, clean_page_text, extract_pdf_pages


def test_clean_page_text_deduplicates_headings_and_preserves_math():
    raw = (
        "3.6 Kirchhoff's Voltage Law (KVL)\n"
        "3.6 Kirchhoff's Voltage Law (KVL)\n"
        "P = I² × R = 24 W, R = 6 Ω\n"
        "∑ I→ = ∑ I←\n"
        "82\n"
    )
    cleaned = clean_page_text(raw, page_num=82)
    assert cleaned.count("3.6 Kirchhoff's Voltage Law (KVL)") == 1
    assert "Ω" in cleaned
    assert "∑" in cleaned
    assert "×" in cleaned
    assert not cleaned.endswith("\n82")


def test_chunk_pages_preserves_page_and_splits_midpage_sections():
    long_body = " ".join(["Ohm law relates voltage current resistance."] * 40)
    pages = [
        ExtractedPage(
            text=f"Example 3.6\n{long_body}\n\n3.6 Kirchhoff's Voltage Law (KVL)\n{long_body}",
            document="Fiore — DC Electrical Circuit Analysis",
            filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
            page=82,
            section="Chapter 3: Series Resistive Circuits > 3.6 Kirchhoff's Voltage Law (KVL)",
            prev_section="Chapter 3: Series Resistive Circuits > 3.5 Ohm's Law",
        )
    ]
    chunks = chunk_pages(pages, target_tokens=200, overlap_tokens=40)
    assert len(chunks) >= 2
    assert all(c["page"] == 82 for c in chunks)
    assert chunks[0]["section"].endswith("3.5 Ohm's Law")
    assert any("3.6 Kirchhoff's Voltage Law" in c["section"] for c in chunks)


def test_chunk_pages_tracks_merged_pages():
    pages = [
        ExtractedPage(
            text="Short intro paragraph on resistors and color bands in practice.",
            document="Fiore — DC Electrical Circuit Analysis",
            filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
            page=50,
            section="Chapter 2: Basic Quantities > 2.7 Resistance and Conductance",
        ),
        ExtractedPage(
            text=" ".join(["Detailed resistance temperature coefficient formula."] * 30),
            document="Fiore — DC Electrical Circuit Analysis",
            filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
            page=51,
            section="Chapter 2: Basic Quantities > 2.7 Resistance and Conductance",
        ),
    ]
    chunks = chunk_pages(pages, target_tokens=500, overlap_tokens=80, min_page_merge_tokens=80)
    assert len(chunks) == 1
    assert chunks[0]["pages"] == [50, 51]
    assert chunks[0]["page"] == 50


def test_real_textbook_extraction_if_present():
    dc_pdf = TEXTBOOKS_DIR / "Fiore_DC_Electrical_Circuit_Analysis.pdf"
    if not dc_pdf.exists():
        return
    pages = extract_pdf_pages(dc_pdf)
    assert len(pages) == 373  # 1 empty-ish or notes? 374 total, let's check >= 370
    p82 = next(p for p in pages if p.page == 82)
    assert "Ω" in p82.text
    assert p82.prev_section.endswith("3.5 Ohm's Law")
    assert estimate_tokens(p82.text) > 50
