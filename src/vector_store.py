"""Local FAISS + BM25 index builder and storage for CircuitSage."""

from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from config import (
    BM25_INDEX_FILE,
    CHUNK_META_FILE,
    CHUNKS_FILE,
    EMBEDDING_MODEL,
    FAISS_INDEX_FILE,
    INDEXES_DIR,
    TEXTBOOKS_DIR,
)
from src.chunker import chunk_pages, load_chunks_jsonl, save_chunks_jsonl
from src.embeddings import embed_passages
from src.pdf_processor import extract_all_textbooks

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize electronics text for BM25 while keeping technical terms intact."""
    lowered = text.lower()
    # Replace common math/unit symbols with searchable words alongside raw tokens
    lowered = (
        lowered.replace("ω", " ohm ")
        .replace("µ", " micro ")
        .replace("μ", " micro ")
        .replace("∥", " parallel ")
    )
    return _TOKEN_RE.findall(lowered)


@dataclass
class IndexStore:
    """Container holding the FAISS index, BM25 index, and chunk metadata."""

    faiss_index: faiss.Index
    bm25_index: BM25Okapi
    chunks: list[dict]
    model_name: str = EMBEDDING_MODEL


def build_indexes_from_chunks(
    chunks: Sequence[dict],
    faiss_path: Path = FAISS_INDEX_FILE,
    bm25_path: Path = BM25_INDEX_FILE,
    meta_path: Path = CHUNK_META_FILE,
    model_name: str = EMBEDDING_MODEL,
    show_progress: bool = False,
) -> IndexStore:
    """Build FAISS inner-product index and BM25Okapi index from chunk dicts."""
    chunk_list = list(chunks)
    if not chunk_list:
        raise ValueError("Cannot build indexes from an empty chunk collection.")

    texts = [
        f"{c.get('section', '')}\n{c['text']}" if c.get("section") else c["text"]
        for c in chunk_list
    ]
    embeddings = embed_passages(texts, model_name=model_name, show_progress=show_progress)
    dim = embeddings.shape[1]

    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(embeddings)

    tokenized_corpus = [tokenize_for_bm25(t) for t in texts]
    bm25_index = BM25Okapi(tokenized_corpus)

    INDEXES_DIR.mkdir(parents=True, exist_ok=True)
    faiss_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(faiss_index, str(faiss_path))

    with bm25_path.open("wb") as f:
        pickle.dump({"bm25": bm25_index, "model_name": model_name}, f)

    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(chunk_list, f, ensure_ascii=False)

    return IndexStore(
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        chunks=chunk_list,
        model_name=model_name,
    )


def load_index_store(
    faiss_path: Path = FAISS_INDEX_FILE,
    bm25_path: Path = BM25_INDEX_FILE,
    meta_path: Path = CHUNK_META_FILE,
) -> IndexStore | None:
    """Load persisted FAISS, BM25, and chunk metadata from disk if present."""
    if not (faiss_path.exists() and bm25_path.exists() and meta_path.exists()):
        return None

    faiss_index = faiss.read_index(str(faiss_path))
    with bm25_path.open("rb") as f:
        bm25_payload = pickle.load(f)
    with meta_path.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    return IndexStore(
        faiss_index=faiss_index,
        bm25_index=bm25_payload["bm25"],
        chunks=chunks,
        model_name=bm25_payload.get("model_name", EMBEDDING_MODEL),
    )


def ensure_indexes(
    force_rebuild: bool = False,
    textbooks_dir: Path = TEXTBOOKS_DIR,
    chunks_file: Path = CHUNKS_FILE,
    include_supplementary: bool = True,
    show_progress: bool = False,
) -> IndexStore:
    """Load existing indexes or ingest PDFs -> chunks.jsonl -> FAISS + BM25."""
    if not force_rebuild:
        existing = load_index_store()
        if existing is not None and len(existing.chunks) > 0:
            return existing

    chunks = [] if force_rebuild else load_chunks_jsonl(chunks_file)
    if not chunks:
        pages = extract_all_textbooks(
            textbooks_dir=textbooks_dir,
            include_supplementary=include_supplementary,
        )
        if not pages:
            raise FileNotFoundError(
                f"No textbook PDFs found in {textbooks_dir}. "
                "Add the Fiore textbook PDFs before building the index."
            )
        chunks = chunk_pages(pages)
        save_chunks_jsonl(chunks, chunks_file)

    return build_indexes_from_chunks(chunks, show_progress=show_progress)
