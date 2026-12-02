"""Reproducible retrieval evaluation comparing Baseline (FAISS) vs Improved (Hybrid + Rerank)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from config import EVAL_RESULTS_FILE
from src.retrieval import retrieve_baseline, retrieve_improved
from src.vector_store import IndexStore, ensure_indexes


@dataclass(frozen=True)
class EvalQuestion:
    """Single ground-truth evaluation item verified against the textbook PDFs."""

    qid: str
    category: str  # "conceptual" or "numerical_formula"
    question: str
    expected_document: str
    expected_page: int
    supporting_summary: str


EVAL_DATASET: list[EvalQuestion] = [
    EvalQuestion(
        qid="Q01",
        category="conceptual",
        question="What is electrical charge, what letter denotes it, and what is its SI unit?",
        expected_document="Fiore — DC Electrical Circuit Analysis",
        expected_page=34,
        supporting_summary="Charge is denoted by Q and measured in coulombs (Section 2.3 Charge and Current).",
    ),
    EvalQuestion(
        qid="Q02",
        category="numerical_formula",
        question="What is the power law equation relating electrical power, current, and voltage?",
        expected_document="Fiore — DC Electrical Circuit Analysis",
        expected_page=40,
        supporting_summary="Derives P = I * V (power law) from W/t and Q/t (Section 2.5 Power and Efficiency).",
    ),
    EvalQuestion(
        qid="Q03",
        category="numerical_formula",
        question="How is Ohm's law expressed as an equation between voltage, current, and resistance?",
        expected_document="Fiore — DC Electrical Circuit Analysis",
        expected_page=79,
        supporting_summary="Equation (3.3): V = I * R (Section 3.5 Ohm's Law).",
    ),
    EvalQuestion(
        qid="Q04",
        category="conceptual",
        question="What does Kirchhoff's voltage law (KVL) state for a closed series loop?",
        expected_document="Fiore — DC Electrical Circuit Analysis",
        expected_page=82,
        supporting_summary="The sum of voltage rises and voltage drops around a series loop equals zero (Section 3.6 KVL).",
    ),
    EvalQuestion(
        qid="Q05",
        category="conceptual",
        question="How are potentiometers and rheostats used as variable resistances in circuits?",
        expected_document="Fiore — DC Electrical Circuit Analysis",
        expected_page=92,
        supporting_summary="Introduces potentiometers and rheostats for variable resistance applications (Section 3.8).",
    ),
    EvalQuestion(
        qid="Q06",
        category="conceptual",
        question="What does Kirchhoff's current law (KCL) state about currents entering and exiting a node?",
        expected_document="Fiore — DC Electrical Circuit Analysis",
        expected_page=115,
        supporting_summary="Sum of currents entering a node equals sum of currents exiting that node (Section 4.4 KCL).",
    ),
    EvalQuestion(
        qid="Q07",
        category="conceptual",
        question="What does Thévenin's theorem state for simplifying a single-port linear DC network?",
        expected_document="Fiore — DC Electrical Circuit Analysis",
        expected_page=181,
        supporting_summary="Any single port linear DC network can be reduced to a voltage source and series resistance (Section 6.4).",
    ),
    EvalQuestion(
        qid="Q08",
        category="numerical_formula",
        question="What is the exponential equation for a capacitor's charging voltage Vc(t) in an RC circuit?",
        expected_document="Fiore — DC Electrical Circuit Analysis",
        expected_page=276,
        supporting_summary="Charging curve V_C(t) = E * (1 - exp(-t / tau)) (Section 8.4 Transient Response of RC Circuits).",
    ),
    EvalQuestion(
        qid="Q09",
        category="conceptual",
        question="How does adding pentavalent impurities create N-type extrinsic semiconductor material?",
        expected_document="Fiore — Semiconductor Devices",
        expected_page=25,
        supporting_summary="Doped extrinsic crystal with pentavalent donor atoms produces excess free electrons (Section 1.4).",
    ),
    EvalQuestion(
        qid="Q10",
        category="numerical_formula",
        question="What is the Shockley diode equation quantifying PN junction current?",
        expected_document="Fiore — Semiconductor Devices",
        expected_page=32,
        supporting_summary="Equation (2.1): I = I_S * (exp(V_D * q / (n * k * T)) - 1) (Section 2.2 The PN Junction).",
    ),
    EvalQuestion(
        qid="Q11",
        category="conceptual",
        question="When analyzing a Zener diode in reverse bias, when do you model it as a voltage source at VZ?",
        expected_document="Fiore — Semiconductor Devices",
        expected_page=47,
        supporting_summary="If reverse voltage exceeds Zener voltage, model as a constant Zener voltage source (Section 2.5).",
    ),
    EvalQuestion(
        qid="Q12",
        category="numerical_formula",
        question="In a full-wave bridge rectifier, how many forward diode voltage drops appear across the load?",
        expected_document="Fiore — Semiconductor Devices",
        expected_page=74,
        supporting_summary="Load sees secondary voltage minus two forward diode drops (Section 3.2 Rectification).",
    ),
    EvalQuestion(
        qid="Q13",
        category="conceptual",
        question="How does the simplified Ebers-Moll model represent a bipolar junction transistor?",
        expected_document="Fiore — Semiconductor Devices",
        expected_page=101,
        supporting_summary="Uses an ideal diode for the base-emitter junction and a controlled current source (Section 4.5).",
    ),
    EvalQuestion(
        qid="Q14",
        category="conceptual",
        question="What happens to JFET drain current once drain-source voltage reaches the pinch-off region?",
        expected_document="Fiore — Semiconductor Devices",
        expected_page=267,
        supporting_summary="Above pinch-off voltage, the JFET behaves as a constant current source (Section 10.2 JFET Internals).",
    ),
]


def _check_hit(passages, expected_doc: str, expected_page: int) -> tuple[bool, int | None]:
    """Return (is_hit, hit_rank_or_None) if expected doc & page appear in top 5."""
    for idx, p in enumerate(passages[:5], start=1):
        pages = set(p.pages) | {p.page}
        if p.document == expected_doc and expected_page in pages:
            return True, idx
    return False, None


def run_evaluation(
    store: IndexStore | None = None,
    output_path: Path = EVAL_RESULTS_FILE,
) -> dict:
    """Run Baseline and Improved retrieval across EVAL_DATASET and save JSON report."""
    active_store = store or ensure_indexes(include_supplementary=True)

    rows: list[dict] = []
    baseline_hits = 0
    improved_hits = 0
    baseline_mrr_sum = 0.0
    improved_mrr_sum = 0.0
    baseline_time_total = 0.0
    improved_time_total = 0.0

    for item in EVAL_DATASET:
        t0 = time.perf_counter()
        base_resp = retrieve_baseline(item.question, active_store, top_k=5, include_supplementary=False)
        baseline_time_total += time.perf_counter() - t0

        t1 = time.perf_counter()
        imp_resp = retrieve_improved(item.question, active_store, top_k=5, include_supplementary=False)
        improved_time_total += time.perf_counter() - t1

        b_hit, b_rank = _check_hit(base_resp.passages, item.expected_document, item.expected_page)
        i_hit, i_rank = _check_hit(imp_resp.passages, item.expected_document, item.expected_page)

        if b_hit and b_rank:
            baseline_hits += 1
            baseline_mrr_sum += 1.0 / b_rank
        if i_hit and i_rank:
            improved_hits += 1
            improved_mrr_sum += 1.0 / i_rank

        rows.append(
            {
                "qid": item.qid,
                "category": item.category,
                "question": item.question,
                "expected_document": item.expected_document,
                "expected_page": item.expected_page,
                "supporting_summary": item.supporting_summary,
                "baseline_hit": b_hit,
                "baseline_hit_rank": b_rank,
                "baseline_top5": [
                    {"document": p.document, "page": p.page, "score": round(p.final_score, 4)}
                    for p in base_resp.passages
                ],
                "improved_hit": i_hit,
                "improved_hit_rank": i_rank,
                "improved_top5": [
                    {"document": p.document, "page": p.page, "score": round(p.final_score, 4)}
                    for p in imp_resp.passages
                ],
            }
        )

    total = len(EVAL_DATASET)
    summary = {
        "total_questions": total,
        "baseline_hits": baseline_hits,
        "baseline_top5_hit_rate": round(baseline_hits / total, 4),
        "baseline_mrr_at_5": round(baseline_mrr_sum / total, 4),
        "baseline_avg_latency_ms": round((baseline_time_total / total) * 1000, 1),
        "improved_hits": improved_hits,
        "improved_top5_hit_rate": round(improved_hits / total, 4),
        "improved_mrr_at_5": round(improved_mrr_sum / total, 4),
        "improved_avg_latency_ms": round((improved_time_total / total) * 1000, 1),
        "results": rows,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def format_comparison_markdown(summary: dict) -> str:
    """Format the summary metrics and per-question results as Markdown tables."""
    total = summary["total_questions"]
    b_pct = summary["baseline_top5_hit_rate"] * 100
    i_pct = summary["improved_top5_hit_rate"] * 100

    lines = [
        "| Pipeline | Top-5 Hits | Total Questions | Top-5 Hit Rate | MRR@5 | Avg Latency (ms) |",
        "| --- | :---: | :---: | :---: | :---: | :---: |",
        f"| Baseline (FAISS Vector-Only) | {summary['baseline_hits']} | {total} | {b_pct:.1f}% | {summary['baseline_mrr_at_5']:.3f} | {summary['baseline_avg_latency_ms']} |",
        f"| Improved (Hybrid RRF Top-15 + Cross-Encoder Rerank) | {summary['improved_hits']} | {total} | {i_pct:.1f}% | {summary['improved_mrr_at_5']:.3f} | {summary['improved_avg_latency_ms']} |",
        "",
        "| ID | Category | Expected Source | Baseline Top-5 | Improved Top-5 |",
        "| :---: | --- | --- | :---: | :---: |",
    ]
    for r in summary["results"]:
        book_short = "DC" if "DC" in r["expected_document"] else "Semi"
        exp = f"{book_short}, p. {r['expected_page']}"
        b_txt = f"Hit (rank {r['baseline_hit_rank']})" if r["baseline_hit"] else "Miss"
        i_txt = f"Hit (rank {r['improved_hit_rank']})" if r["improved_hit"] else "Miss"
        lines.append(f"| {r['qid']} | {r['category']} | {exp} | {b_txt} | {i_txt} |")
    return "\n".join(lines)


if __name__ == "__main__":
    report = run_evaluation()
    print(format_comparison_markdown(report))
