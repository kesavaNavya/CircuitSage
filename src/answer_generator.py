"""Grounded answer generation module for CircuitSage."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from config import GEMINI_API_KEY, GEMINI_MODEL
from src.citation_handler import deduplicate_sources, format_citation, verify_answer_citations
from src.retrieval import RetrievedPassage, has_sufficient_evidence

SYSTEM_INSTRUCTION = (
    "You are CircuitSage, an electronics textbook assistant.\n\n"
    "Answer the user's question using only the provided textbook passages.\n\n"
    "Do not invent facts, formulas, textbook titles, page numbers, or citations.\n\n"
    "Every factual claim based on the textbooks must cite its source using the "
    "textbook title and exact PDF page number.\n\n"
    "If the supplied passages do not contain sufficient information to answer the "
    "question, clearly state that the answer cannot be verified from the provided "
    "textbooks.\n\n"
    "Distinguish textbook-supported information from any calculation performed by "
    "the calculator.\n\n"
    "Never use a page number generated from your own knowledge. Citations must "
    "come from the supplied retrieval metadata."
)

INSUFFICIENT_EVIDENCE_MSG = (
    "I could not verify an answer to this question from the provided textbook passages. "
    "The retrieved sections do not contain sufficient supporting information in the selected textbooks."
)


@dataclass
class GeneratedAnswer:
    """Structured answer response with citations and generation metadata."""

    text: str
    sources: list[dict]
    has_evidence: bool
    used_llm: bool
    model_label: str
    citation_warning: str | None = None


def _build_context_block(passages: Sequence[RetrievedPassage]) -> str:
    blocks: list[str] = []
    for p in passages:
        blocks.append(
            f"[Passage {p.rank}]\n"
            f"Textbook Title: {p.document}\n"
            f"Section: {p.section}\n"
            f"Exact PDF Page: {p.page}\n"
            f"Citation String: {format_citation(p)}\n"
            f"Content:\n{p.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _extractive_fallback(
    question: str,
    passages: Sequence[RetrievedPassage],
    calc_summary: str | None = None,
    llm_note: str | None = None,
) -> str:
    """Produce a clean, strictly grounded answer without an external LLM API."""
    q_terms = {
        w.lower()
        for w in re.findall(r"[a-zA-Z0-9]+", question)
        if len(w) > 2
    }

    lines: list[str] = []
    if llm_note:
        lines.append(f"> **Offline Extractive Mode:** {llm_note}\n")

    if calc_summary:
        lines.append("### SymPy Numerical Calculation\n")
        lines.append(calc_summary)
        lines.append("\n### Textbook Grounding\n")
    else:
        lines.append("### Grounded Textbook Summary\n")

    scored_snippets: list[tuple[int, str, RetrievedPassage]] = []
    for p in passages[:3]:
        # Pick up to 2 most relevant sentences/lines from each top passage
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", p.text)
            if len(s.strip()) >= 25
        ]
        if not sentences:
            sentences = [p.text.strip()[:300]]

        ranked = sorted(
            sentences,
            key=lambda s: sum(1 for t in q_terms if t in s.lower()),
            reverse=True,
        )
        excerpt = " ".join(ranked[:2])
        if len(excerpt) > 450:
            excerpt = excerpt[:447].rstrip() + "..."
        scored_snippets.append((p.rank, excerpt, p))

    for _, excerpt, p in scored_snippets:
        lines.append(f"- {excerpt}\n\n  *Source: {format_citation(p)} ({p.section}).*")

    return "\n".join(lines)


def generate_answer(
    question: str,
    passages: Sequence[RetrievedPassage],
    calc_summary: str | None = None,
    api_key: str = GEMINI_API_KEY,
    model_name: str = GEMINI_MODEL,
) -> GeneratedAnswer:
    """Generate a strictly grounded textbook answer using Gemini or extractive fallback."""
    sources = deduplicate_sources(passages)
    evidence_ok = has_sufficient_evidence(passages)

    if not evidence_ok and not calc_summary:
        return GeneratedAnswer(
            text=INSUFFICIENT_EVIDENCE_MSG,
            sources=sources,
            has_evidence=False,
            used_llm=False,
            model_label="Grounding Guard (Insufficient Evidence)",
        )

    if not api_key:
        note = (
            "GEMINI_API_KEY is not set in `.env`. Showing directly retrieved textbook "
            "excerpts with verified citations (retrieval and SymPy calculation remain fully active)."
        )
        text = _extractive_fallback(
            question=question,
            passages=passages,
            calc_summary=calc_summary,
            llm_note=note,
        )
        return GeneratedAnswer(
            text=text,
            sources=sources,
            has_evidence=evidence_ok,
            used_llm=False,
            model_label="Extractive Grounded Fallback (No API Key)",
        )

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=SYSTEM_INSTRUCTION,
        )

        context_block = _build_context_block(passages)
        calc_block = (
            f"\n\n=== SymPy Calculator Result (Performed Deterministically by SymPy, NOT LLM) ===\n{calc_summary}"
            if calc_summary
            else ""
        )
        prompt = (
            f"Student Question:\n{question}\n\n"
            f"=== Retrieved Textbook Passages ===\n{context_block}"
            f"{calc_block}\n\n"
            "Instructions:\n"
            "1. Answer clearly for a diploma / B.E. electronics student using ONLY the passages above.\n"
            "2. Cite every factual claim with the exact format: `Source: <Textbook Title>, PDF p. <page>`.\n"
            "3. If a SymPy calculation is provided above, clearly separate the deterministic SymPy calculation from the textbook explanation.\n"
            "4. If the passages do not support the question, say so explicitly."
        )

        response = model.generate_content(prompt)
        raw_answer = (getattr(response, "text", None) or "").strip()
        if not raw_answer:
            raise RuntimeError("Empty response returned by Gemini API.")

        all_valid, ungrounded = verify_answer_citations(raw_answer, passages)
        warning = None
        if not all_valid:
            warning = (
                f"Removed/flagged unverified page reference(s) {ungrounded} not present in retrieved passages."
            )
            raw_answer += (
                "\n\n> **Citation Verification Note:** Only rely on the verified retrieved pages listed in Sources below."
            )

        return GeneratedAnswer(
            text=raw_answer,
            sources=sources,
            has_evidence=evidence_ok,
            used_llm=True,
            model_label=f"Gemini ({model_name})",
            citation_warning=warning,
        )
    except Exception as exc:
        note = (
            f"Gemini API call was unavailable ({exc}). Showing grounded extractive "
            "passages with verified citations instead."
        )
        text = _extractive_fallback(
            question=question,
            passages=passages,
            calc_summary=calc_summary,
            llm_note=note,
        )
        return GeneratedAnswer(
            text=text,
            sources=sources,
            has_evidence=evidence_ok,
            used_llm=False,
            model_label="Extractive Grounded Fallback (API Unavailable)",
        )
