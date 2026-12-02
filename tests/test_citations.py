"""Unit tests for citation formatting and page-verification guardrails."""

from src.answer_generator import INSUFFICIENT_EVIDENCE_MSG, generate_answer
from src.citation_handler import deduplicate_sources, format_citation, verify_answer_citations
from src.retrieval import RetrievedPassage


def _sample_passages():
    return [
        RetrievedPassage(
            chunk_id="dc_p0078_c00",
            text="Ohm's law states that V = I * R.",
            document="Fiore — DC Electrical Circuit Analysis",
            filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
            section="3.5 Ohm's Law",
            page=78,
            pages=[78],
            is_supplementary=False,
            rank=1,
            retrieval_mode="improved",
            final_score=0.91,
            dense_score=0.82,
        ),
        RetrievedPassage(
            chunk_id="dc_p0078_c01",
            text="Power dissipated in a resistor is P = V * I.",
            document="Fiore — DC Electrical Circuit Analysis",
            filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
            section="3.5 Ohm's Law",
            page=78,
            pages=[78],
            is_supplementary=False,
            rank=2,
            retrieval_mode="improved",
            final_score=0.85,
            dense_score=0.75,
        ),
        RetrievedPassage(
            chunk_id="semi_p0050_c00",
            text="Light emitting diodes have a forward voltage drop depending on color.",
            document="Fiore — Semiconductor Devices",
            filename="Fiore_Semiconductor_Devices.pdf",
            section="2.5 Other Types of Diodes",
            page=50,
            pages=[50, 51],
            is_supplementary=False,
            rank=3,
            retrieval_mode="improved",
            final_score=0.72,
            dense_score=0.64,
        ),
    ]


def test_format_and_deduplicate_citations():
    passages = _sample_passages()
    assert format_citation(passages[0]) == "Fiore — DC Electrical Circuit Analysis, PDF p. 78"
    assert format_citation(passages[2]) == "Fiore — Semiconductor Devices, PDF pp. 50–51"
    deduped = deduplicate_sources(passages)
    assert len(deduped) == 2
    assert deduped[0]["page"] == 78
    assert deduped[1]["page"] == 50


def test_verify_answer_citations_catches_invented_page():
    passages = _sample_passages()
    ok_text = "From Fiore — DC Electrical Circuit Analysis, PDF p. 78, V = I * R."
    bad_text = "From Fiore — DC Electrical Circuit Analysis, PDF p. 999, V = I * R."
    assert verify_answer_citations(ok_text, passages) == (True, [])
    assert verify_answer_citations(bad_text, passages) == (False, [999])


def test_generate_answer_offline_fallback_and_unanswerable():
    passages = _sample_passages()
    ans = generate_answer("What is Ohm's law?", passages, api_key="")
    assert ans.used_llm is False
    assert "PDF p. 78" in ans.text
    assert ans.has_evidence is True

    # Low-score passages should trigger insufficient evidence guard
    weak = [
        RetrievedPassage(
            chunk_id="dc_p0010_c00",
            text="Unrelated text.",
            document="Fiore — DC Electrical Circuit Analysis",
            filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
            section="1.1 Introduction",
            page=10,
            pages=[10],
            is_supplementary=False,
            rank=1,
            retrieval_mode="improved",
            final_score=-7.0,
            dense_score=0.31,
            rerank_score=-7.0,
        )
    ]
    unans = generate_answer("Who won the World Cup?", weak, api_key="")
    assert unans.has_evidence is False
    assert unans.text == INSUFFICIENT_EVIDENCE_MSG
