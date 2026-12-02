# ⚡ CircuitSage — EDIO Electronics Book Assistant

**CircuitSage** is a grounded Retrieval-Augmented Generation (RAG) and SymPy numerical problem-solving assistant built for diploma and B.E. electronics students using James M. Fiore's open-source electronics textbooks (*DC Electrical Circuit Analysis* and *Semiconductor Devices*), created for the **EDIO Labs / SVCE AI & Research Internship Challenge**.

---

## Problem Statement

Diploma and B.E. electronics students frequently struggle to verify conceptual explanations, locate exact textbook derivations, and check multi-step numerical circuit calculations with proper SI units. General-purpose chatbots often hallucinate formulas, fabricate page references, or make arithmetic mistakes. **CircuitSage** solves this by grounding every answer strictly in retrieved textbook passages with exact PDF page citations and delegating numerical calculations to a deterministic **SymPy** solver.

---

## Features

- **Grounded Book Chat**: Answers electronics questions exclusively from the provided textbooks, citing the exact textbook title and 1-indexed PDF page number (`Source: <Textbook Title>, PDF p. <page>`), with expandable retrieved source passages and a strict grounding guard when evidence is absent.
- **Configurable Hybrid Search + Reranking**:
  - **Baseline**: Dense BGE vector search (`BAAI/bge-small-en-v1.5`) over FAISS (`IndexFlatIP`), returning top 5 passages.
  - **Improved**: Dense FAISS search (top 25) + `BM25Okapi` keyword search (top 25) fused via Reciprocal Rank Fusion (RRF) into the top 15 candidate passages, then reranked with a Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to select the best 5 passages.
- **Deterministic SymPy Numerical Calculator**: Identifies the relevant textbook formula, retrieves/verifies its textbook source, parses SI prefixes (`kΩ`, `mA`, `µF`, `mV`, etc.), checks for missing inputs, division by zero, negative resistances, and ambiguous configurations, computes the result with SymPy, and displays all 7 solution steps plus the formula's textbook PDF page.
- **Textbook Filtering & Optional Reference Pack**: Filter queries to a specific Fiore textbook or optionally enable *Electronics Reference Pack*.
- **Graceful Offline Mode**: If `GEMINI_API_KEY` is unavailable, CircuitSage automatically switches to a deterministic extractive synthesizer while keeping FAISS, BM25, reranking, citation verification, and the SymPy solver 100% functional.
- **Reproducible Evaluation Benchmark**: Built-in 14-question benchmark comparing Baseline vs. Improved Top-5 Hit Rate and MRR@5.

---

## Technology Stack

- **Language & Runtime**: Python (tested on Python 3.14 on Windows; compatible with Python 3.11+)
- **UI**: Streamlit
- **PDF Extraction**: PyMuPDF (`pymupdf`)
- **Embeddings & Reranker**: `sentence-transformers` (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Vector & Lexical Indexes**: FAISS (`faiss-cpu`), `rank-bm25` (`BM25Okapi`)
- **Symbolic Math**: SymPy + NumPy
- **LLM Synthesis (Optional)**: Google Gemini API (`google-generativeai`)
- **Config & Testing**: `python-dotenv`, `pytest`

---

## Architecture Diagram

```mermaid
flowchart TD
    A["Textbook PDFs<br/>(Fiore DC, Fiore Semiconductors, Optional Ref Pack)"] --> B["PDF Processor (PyMuPDF)<br/>Page extraction + TOC section map + artifact cleaning"]
    B --> C["Section-Aware Chunker<br/>~500 tokens, ~100 overlap, exact PDF page metadata"]
    C --> D["chunks.jsonl"]
    D --> E["BGE Embeddings (BAAI/bge-small-en-v1.5)<br/>FAISS IndexFlatIP"]
    D --> F["BM25Okapi Keyword Index<br/>(rank-bm25)"]

    Q["Student Question"] --> G{"Numerical Problem?"}
    G -- "Yes" --> H["SymPy Numerical Solver<br/>SI unit parsing + validation + symbolic solve"]
    G -- "All Queries" --> I["Retrieval Router"]

    I -- "Baseline" --> J["FAISS Top-5 Vector Search"]
    I -- "Improved" --> K["Dense (Top-25) + BM25 (Top-25)"]
    K --> L["Reciprocal Rank Fusion (RRF)<br/>Top-15 Candidates"]
    L --> M["Cross-Encoder Reranker<br/>Top-5 Passages"]

    J --> N["Grounding Guard & Citation Handler"]
    M --> N
    H --> O["Answer Generator<br/>(Gemini API or Extractive Fallback)"]
    N --> O
    O --> P["Streamlit UI<br/>Answer + SymPy Steps + Expandable Source Passages"]
```

For additional module details, see [`docs/architecture.md`](docs/architecture.md).

---

## Setup Instructions

1. **Clone the repository and enter the project folder:**
   ```powershell
   cd CircuitSage
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

---

## Environment Variable Configuration

Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```env
# Optional: Gemini API key for LLM answer synthesis.
# Leave empty to run in grounded extractive fallback mode.
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash

EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
```

---

## How to Add Textbooks Locally

Textbook PDFs are excluded from version control via `.gitignore`. Place the challenge PDFs inside `CircuitSage/data/textbooks/`:

- `Fiore_DC_Electrical_Circuit_Analysis.pdf` (374 pages)
- `Fiore_Semiconductor_Devices.pdf` (485 pages)
- `Electronics_Reference_Pack.pdf` (6 pages, optional supplementary)

Then build `data/chunks.jsonl`, `indexes/faiss_index.bin`, and `indexes/bm25_index.pkl`:
```powershell
python ingest.py --rebuild
```

*(First-time indexing downloads the Hugging Face embedding model and encodes ~1,097 chunks locally on CPU.)*

---

## How to Run the Application

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## How to Run Tests

```powershell
pytest -v
```

Test coverage includes:
- `tests/test_pdf_processor.py` — artifact cleaning, math symbol preservation, section-aware chunking, page-range tracking.
- `tests/test_retrieval.py` — baseline FAISS, hybrid RRF + cross-encoder reranking, textbook filtering, deduplication.
- `tests/test_numerical_solver.py` — Ohm's law, SI prefix scaling, power, series/parallel/ambiguous resistors, voltage dividers, RC timing, diodes, BJTs, division by zero, missing values.
- `tests/test_citations.py` — citation formatting, deduplication, ungrounded-page detection, offline fallback, unanswerable query guard.

---

## How to Reproduce the Evaluation

Run the 14-question benchmark over the same indexed textbook chunks:
```powershell
python -m src.evaluation
```

This evaluates both pipelines against `EVAL_DATASET` in `src/evaluation.py` and writes full per-question results to `data/eval_results.json`.

---

## Baseline vs. Improved Retrieval Results

Evaluation over **14 verified textbook questions** (8 from *Fiore — DC Electrical Circuit Analysis*, 6 from *Fiore — Semiconductor Devices*; mixing conceptual and formula/numerical questions). A **hit** is counted when the expected textbook title and exact PDF page appear in the top 5 retrieved passages.

| Pipeline | Top-5 Hits | Total Questions | Top-5 Hit Rate | MRR@5 | Avg Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: |
| Baseline (FAISS Vector-Only) | 13 | 14 | 92.9% | 0.750 | 188.3 |
| Improved (Hybrid RRF Top-15 + Cross-Encoder Rerank) | 14 | 14 | 100.0% | 0.895 | 4015.8 |

### Per-Question Breakdown

| ID | Category | Expected Source | Baseline Top-5 | Improved Top-5 |
| :---: | --- | --- | :---: | :---: |
| Q01 | conceptual | DC, p. 34 | Hit (rank 2) | Hit (rank 1) |
| Q02 | numerical_formula | DC, p. 40 | Miss | Hit (rank 5) |
| Q03 | numerical_formula | DC, p. 79 | Hit (rank 1) | Hit (rank 1) |
| Q04 | conceptual | DC, p. 82 | Hit (rank 1) | Hit (rank 1) |
| Q05 | conceptual | DC, p. 92 | Hit (rank 1) | Hit (rank 1) |
| Q06 | conceptual | DC, p. 115 | Hit (rank 1) | Hit (rank 1) |
| Q07 | conceptual | DC, p. 181 | Hit (rank 1) | Hit (rank 1) |
| Q08 | numerical_formula | DC, p. 276 | Hit (rank 1) | Hit (rank 1) |
| Q09 | conceptual | Semi, p. 25 | Hit (rank 3) | Hit (rank 3) |
| Q10 | numerical_formula | Semi, p. 32 | Hit (rank 1) | Hit (rank 1) |
| Q11 | conceptual | Semi, p. 47 | Hit (rank 3) | Hit (rank 1) |
| Q12 | numerical_formula | Semi, p. 74 | Hit (rank 3) | Hit (rank 1) |
| Q13 | conceptual | Semi, p. 101 | Hit (rank 1) | Hit (rank 1) |
| Q14 | conceptual | Semi, p. 267 | Hit (rank 1) | Hit (rank 1) |

Key takeaway: Adding BM25 + RRF + Cross-Encoder reranking raised Top-5 Hit Rate from **92.9% to 100.0%** (recovering `Q02` on the power law derivation) and improved Mean Reciprocal Rank (**MRR@5**) from **0.750 to 0.895** by promoting exact supporting pages (`Q01`, `Q11`, `Q12`) to Rank 1.

---

## Numerical Solver Explanation

`src/numerical_solver.py` intercepts numerical questions before answer generation:
1. **Quantity & Unit Extraction**: Parses values with SI prefixes (`G`, `M`, `k`, `m`, `u`/`µ`, `n`, `p`) and normalizes them to base SI units (`V`, `A`, `Ω`, `W`, `F`, `s`, `Hz`).
2. **Validation & Clarification**: Detects missing quantities, division by zero (e.g., `R = 0 Ω` in Ohm's law), negative passive values, and ambiguous configurations (e.g., two resistors without specifying series vs. parallel).
3. **Symbolic Evaluation**: Constructs explicit `sympy.Symbol` and `sympy.Eq` expressions, solves symbolically, substitutes SI values, and formats results in both base SI and engineering units.
4. **Source Attribution**: Maps every supported formula (`Ohm's Law`, `Power Law`, `Series/Parallel Resistors`, `Voltage/Current Divider`, `RC Time Constant`, `Diode/LED/Zener Series`, `Rectifier Peak Output`, `BJT Current Gain & V_CE Bias`) to its verified textbook title and PDF page, cross-checked against the local index.

---

## Citation Strategy

- During PDF ingestion (`src/pdf_processor.py`), both Fiore textbooks were inspected to verify alignment between printed page numbers and 1-indexed PDF page numbers.
- Every chunk carries `document`, `section`, `page`, and `pages` (when tiny same-section pages are combined).
- Table of Contents listing pages (front matter) are excluded during chunking so TOC dot-leader entries do not steal top-5 retrieval slots from actual content pages.
- `src/citation_handler.py` formats citations strictly from retrieval metadata and verifies LLM outputs (`verify_answer_citations`) so model-invented page numbers are flagged.

---

## Limitations

- **CPU Reranking Latency**: Cross-encoder reranking across 15 candidates takes ~4.0 seconds per query on CPU compared to ~0.19 seconds for FAISS-only baseline.
- **Diagrams & Schematics**: PyMuPDF extracts embedded text and equations, not circuit schematic images without OCR/vision models.
- **Supported Formula Scope**: The SymPy solver covers core DC, diode, rectifier, RC, and BJT formulas; multi-loop nodal/mesh matrix schematics require explicit equation entry or future circuit-netlist parsing.
- **LLM Dependency**: Conversational synthesis uses Gemini when `GEMINI_API_KEY` is provided; otherwise it falls back to grounded extractive snippets.

---

## Future Improvements

- Multimodal vision-language parsing for schematic diagrams and oscilloscope plots in Fiore chapters.
- Interactive Spice / circuit-netlist solver integration for arbitrary nodal and mesh networks.
- Student practice quiz generator grounded in each chapter's problem sets.
- GPU/ONNX quantization for sub-second cross-encoder reranking.

---

## Demo Video Instructions

Record a 2–3 minute screen capture (e.g., using OBS Studio or Windows Snipping Tool) covering:
1. **Architecture & Startup**: Show `streamlit run app.py` and sidebar textbook/index status.
2. **Book Chat (Grounded Citation)**: Ask *"What does Kirchhoff's voltage law state?"*, show the cited answer (`Fiore — DC Electrical Circuit Analysis, PDF p. 82`), and expand the retrieved source passages to inspect ranking scores.
3. **SymPy Numerical Solver**: Ask *"A 10 ohm resistor is connected to a 20 V source. Calculate the current."* and *"A BJT has beta = 150 and base current IB = 20 µA. Find collector current IC."* — highlight the 7-step SymPy output and textbook formula citation.
4. **Missing Evidence Guard**: Ask *"Who won the 2022 FIFA World Cup?"* to demonstrate that CircuitSage refuses to fabricate textbook answers.
5. **Evaluation Tab**: Switch to the **Retrieval Evaluation** tab to show the live Baseline (`92.9%`) vs. Improved (`100.0%`) Top-5 Hit Rate comparison.
