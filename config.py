"""Central configuration for CircuitSage."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Ensure reliable Hugging Face downloads on Windows without Xet/symlink issues
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
TEXTBOOKS_DIR = DATA_DIR / "textbooks"
INDEXES_DIR = BASE_DIR / "indexes"
CHUNKS_FILE = DATA_DIR / "chunks.jsonl"
EVAL_RESULTS_FILE = DATA_DIR / "eval_results.json"

FAISS_INDEX_FILE = INDEXES_DIR / "faiss_index.bin"
BM25_INDEX_FILE = INDEXES_DIR / "bm25_index.pkl"
CHUNK_META_FILE = INDEXES_DIR / "chunks_meta.json"


@dataclass(frozen=True)
class TextbookConfig:
    filename: str
    title: str
    short_title: str
    is_supplementary: bool = False


TEXTBOOKS: list[TextbookConfig] = [
    TextbookConfig(
        filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
        title="Fiore — DC Electrical Circuit Analysis",
        short_title="DC Circuit Analysis",
        is_supplementary=False,
    ),
    TextbookConfig(
        filename="Fiore_Semiconductor_Devices.pdf",
        title="Fiore — Semiconductor Devices",
        short_title="Semiconductor Devices",
        is_supplementary=False,
    ),
    TextbookConfig(
        filename="Electronics_Reference_Pack.pdf",
        title="Electronics Reference Pack",
        short_title="Reference Pack (Optional)",
        is_supplementary=True,
    ),
]

TEXTBOOK_BY_FILENAME: dict[str, TextbookConfig] = {t.filename: t for t in TEXTBOOKS}
TEXTBOOK_BY_TITLE: dict[str, TextbookConfig] = {t.title: t for t in TEXTBOOKS}

# Chunking parameters (~500 tokens target, ~100 tokens overlap)
CHUNK_TARGET_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 100
MIN_PAGE_MERGE_TOKENS = 80

# Models
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Retrieval settings
BASELINE_TOP_K = 5
DENSE_CANDIDATES_K = 25
BM25_CANDIDATES_K = 25
RRF_K = 60
HYBRID_RERANK_POOL = 15
FINAL_TOP_K = 5
MIN_GROUNDING_SCORE = 0.15  # Minimum vector cosine / relevance check for unanswerable guard
