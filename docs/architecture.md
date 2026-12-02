# CircuitSage Architecture

## System Overview

CircuitSage is a local-first RAG and SymPy calculation assistant built for diploma and B.E. electronics students using James M. Fiore's *DC Electrical Circuit Analysis* and *Semiconductor Devices* textbooks (with optional support for *Electronics Reference Pack*).

```mermaid
flowchart TD
    A["Textbook PDFs<br/>(Fiore DC, Fiore Semiconductors, Optional Ref Pack)"] --> B["PDF Processor (PyMuPDF)<br/>Page-by-page extraction + TOC section map + artifact cleaning"]
    B --> C["Section-Aware Chunker<br/>~500 tokens, ~100 overlap, exact PDF page metadata"]
    C --> D["chunks.jsonl"]
    D --> E["BGE Embeddings (BAAI/bge-small-en-v1.5)<br/>FAISS IndexFlatIP"]
    D --> F["BM25Okapi Keyword Index<br/>(rank-bm25)"]

    Q["Student Question"] --> G{"Numerical Problem?"}
    G -- "Yes" --> H["SymPy Numerical Solver<br/>Unit parsing + formula lookup + deterministic math"]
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

## Key Design Decisions

1. **Exact PDF Page Preservation**: Printed page numbers are never assumed to match without verification; `pdf_processor.py` records the 1-indexed PDF page number (`page`) and multi-page span (`pages`) directly from PyMuPDF.
2. **Artifact Cleaning Without Equation Loss**: OpenOffice PDF exports duplicate bold heading lines; `clean_page_text` removes consecutive duplicate headings while preserving mathematical operators (`Ω`, `∑`, `µ`, `β`, `∥`, `×`, `−`).
3. **Hybrid Retrieval + Cross-Encoder Reranking**: Dense BGE vectors capture paraphrased concepts while BM25 captures exact component names, symbols (`KVL`, `KCL`, `VCE`, `Shockley`, `Zener`), and equation variables. RRF selects the top 15 candidates, and a cross-encoder reranks them down to the best 5 passages.
4. **Deterministic SymPy Math**: Numerical questions never rely on LLM arithmetic. Values and SI prefixes (`mA`, `kΩ`, `µF`, `mV`) are normalized to SI units, validated (missing inputs, division by zero, negative resistance, ambiguous configurations), solved symbolically via SymPy, and paired with the textbook title and PDF page containing the formula.
5. **Graceful Offline Fallback**: When `GEMINI_API_KEY` is absent or unavailable, CircuitSage switches automatically to a deterministic extractive synthesizer while keeping FAISS, BM25, reranking, citation verification, and SymPy calculations 100% functional.
