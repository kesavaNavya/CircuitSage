"""Embedding model wrapper for CircuitSage using BGE / SentenceTransformers."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the SentenceTransformer embedding model."""
    return SentenceTransformer(model_name)


def embed_passages(
    texts: Sequence[str],
    model_name: str = EMBEDDING_MODEL,
    batch_size: int = 32,
    show_progress: bool = False,
) -> np.ndarray:
    """Compute L2-normalized float32 embeddings for textbook chunks."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    model = get_embedding_model(model_name)
    vectors = model.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_query(query: str, model_name: str = EMBEDDING_MODEL) -> np.ndarray:
    """Compute an L2-normalized float32 query vector (with BGE query prefix)."""
    formatted = query.strip()
    if "bge" in model_name.lower() and not formatted.startswith(_BGE_QUERY_PREFIX):
        formatted = f"{_BGE_QUERY_PREFIX}{formatted}"
    model = get_embedding_model(model_name)
    vec = model.encode(
        [formatted],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(vec, dtype=np.float32)
