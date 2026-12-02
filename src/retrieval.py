"""Retrieval pipelines for CircuitSage: Baseline (FAISS) & Improved (Hybrid + Rerank)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
from sentence_transformers import CrossEncoder

from config import (
    BASELINE_TOP_K,
    BM25_CANDIDATES_K,
    DENSE_CANDIDATES_K,
    FINAL_TOP_K,
    HYBRID_RERANK_POOL,
    MIN_GROUNDING_SCORE,
    RERANKER_MODEL,
    RRF_K,
)
from src.embeddings import embed_query
from src.vector_store import IndexStore, tokenize_for_bm25


@dataclass
class RetrievedPassage:
    """A retrieved textbook passage with full source metadata and ranking scores."""

    chunk_id: str
    text: str
    document: str
    filename: str
    section: str
    page: int
    pages: list[int]
    is_supplementary: bool
    rank: int
    retrieval_mode: str
    final_score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


@dataclass
class RetrievalResponse:
    """Output of a retrieval call, including optional candidate pool for inspection."""

    passages: list[RetrievedPassage]
    candidates_before_rerank: list[RetrievedPassage] = field(default_factory=list)
    mode: str = "improved"


@lru_cache(maxsize=2)
def get_reranker(model_name: str = RERANKER_MODEL) -> CrossEncoder:
    """Load and cache the CrossEncoder reranker."""
    torch.set_num_threads(1)
    return CrossEncoder(model_name)


def _matches_filter(
    chunk: dict,
    textbook_filter: Sequence[str] | str | None,
    include_supplementary: bool,
) -> bool:
    if chunk.get("is_supplementary", False) and not include_supplementary:
        return False
    if not textbook_filter:
        return True
    if isinstance(textbook_filter, str):
        allowed = {textbook_filter}
    else:
        allowed = set(textbook_filter)
    if not allowed or "All" in allowed or "All Primary Textbooks" in allowed:
        return True
    return chunk.get("document") in allowed or chunk.get("filename") in allowed


def _dense_search_filtered(
    query: str,
    store: IndexStore,
    top_k: int,
    textbook_filter: Sequence[str] | str | None = None,
    include_supplementary: bool = False,
    query_embed_fn: Callable[[str, str], np.ndarray] = embed_query,
) -> list[tuple[int, float]]:
    """Search FAISS over all vectors and return top_k filtered (chunk_idx, cosine_score)."""
    total = len(store.chunks)
    if total == 0:
        return []

    q_vec = query_embed_fn(query, store.model_name)
    # Search full index (fast for ~1,100 chunks) so arbitrary filters never starve
    search_k = total if (textbook_filter or not include_supplementary) else min(total, top_k * 3)
    scores, indices = store.faiss_index.search(q_vec, search_k)

    results: list[tuple[int, float]] = []
    seen_ids: set[str] = set()
    for idx, score in zip(indices[0], scores[0]):
        if idx < 0 or idx >= total:
            continue
        chunk = store.chunks[idx]
        if not _matches_filter(chunk, textbook_filter, include_supplementary):
            continue
        cid = chunk["chunk_id"]
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        results.append((int(idx), float(score)))
        if len(results) >= top_k:
            break
    return results


def _bm25_search_filtered(
    query: str,
    store: IndexStore,
    top_k: int,
    textbook_filter: Sequence[str] | str | None = None,
    include_supplementary: bool = False,
) -> list[tuple[int, float]]:
    """Search BM25 index and return top_k filtered (chunk_idx, bm25_score)."""
    tokens = tokenize_for_bm25(query)
    if not tokens or not store.chunks:
        return []

    raw_scores = store.bm25_index.get_scores(tokens)
    ranked_indices = np.argsort(raw_scores)[::-1]

    results: list[tuple[int, float]] = []
    seen_ids: set[str] = set()
    for idx in ranked_indices:
        score = float(raw_scores[idx])
        if score <= 0.0:
            break
        chunk = store.chunks[int(idx)]
        if not _matches_filter(chunk, textbook_filter, include_supplementary):
            continue
        cid = chunk["chunk_id"]
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        results.append((int(idx), score))
        if len(results) >= top_k:
            break
    return results


def _build_passage(
    chunk: dict,
    rank: int,
    mode: str,
    final_score: float,
    dense_score: float | None = None,
    bm25_score: float | None = None,
    rrf_score: float | None = None,
    rerank_score: float | None = None,
) -> RetrievedPassage:
    return RetrievedPassage(
        chunk_id=chunk["chunk_id"],
        text=chunk["text"],
        document=chunk["document"],
        filename=chunk["filename"],
        section=chunk.get("section", "General"),
        page=int(chunk["page"]),
        pages=[int(p) for p in chunk.get("pages", [chunk["page"]])],
        is_supplementary=bool(chunk.get("is_supplementary", False)),
        rank=rank,
        retrieval_mode=mode,
        final_score=final_score,
        dense_score=dense_score,
        bm25_score=bm25_score,
        rrf_score=rrf_score,
        rerank_score=rerank_score,
    )


def retrieve_baseline(
    query: str,
    store: IndexStore,
    top_k: int = BASELINE_TOP_K,
    textbook_filter: Sequence[str] | str | None = None,
    include_supplementary: bool = False,
    query_embed_fn: Callable[[str, str], np.ndarray] = embed_query,
) -> RetrievalResponse:
    """Baseline pipeline: embed query -> FAISS vector search -> return top 5 passages."""
    dense_hits = _dense_search_filtered(
        query=query,
        store=store,
        top_k=top_k,
        textbook_filter=textbook_filter,
        include_supplementary=include_supplementary,
        query_embed_fn=query_embed_fn,
    )
    passages = [
        _build_passage(
            chunk=store.chunks[idx],
            rank=rank,
            mode="baseline",
            final_score=score,
            dense_score=score,
        )
        for rank, (idx, score) in enumerate(dense_hits, start=1)
    ]
    return RetrievalResponse(passages=passages, mode="baseline")


def retrieve_improved(
    query: str,
    store: IndexStore,
    dense_k: int = DENSE_CANDIDATES_K,
    bm25_k: int = BM25_CANDIDATES_K,
    candidate_pool_k: int = HYBRID_RERANK_POOL,
    top_k: int = FINAL_TOP_K,
    rrf_k: int = RRF_K,
    textbook_filter: Sequence[str] | str | None = None,
    include_supplementary: bool = False,
    query_embed_fn: Callable[[str, str], np.ndarray] = embed_query,
    reranker=None,
) -> RetrievalResponse:
    """Improved pipeline: Dense + BM25 -> RRF -> Top 15 -> Cross-Encoder Rerank -> Top 5."""
    dense_hits = _dense_search_filtered(
        query=query,
        store=store,
        top_k=dense_k,
        textbook_filter=textbook_filter,
        include_supplementary=include_supplementary,
        query_embed_fn=query_embed_fn,
    )
    bm25_hits = _bm25_search_filtered(
        query=query,
        store=store,
        top_k=bm25_k,
        textbook_filter=textbook_filter,
        include_supplementary=include_supplementary,
    )

    dense_map = {idx: (rank, score) for rank, (idx, score) in enumerate(dense_hits, start=1)}
    bm25_map = {idx: (rank, score) for rank, (idx, score) in enumerate(bm25_hits, start=1)}

    all_candidate_indices = set(dense_map.keys()) | set(bm25_map.keys())
    if not all_candidate_indices:
        return RetrievalResponse(passages=[], candidates_before_rerank=[], mode="improved")

    fused: list[tuple[int, float, float | None, float | None]] = []
    for idx in all_candidate_indices:
        rrf_score = 0.0
        d_score = None
        b_score = None
        if idx in dense_map:
            d_rank, d_score = dense_map[idx]
            rrf_score += 1.0 / (rrf_k + d_rank)
        if idx in bm25_map:
            b_rank, b_score = bm25_map[idx]
            rrf_score += 1.0 / (rrf_k + b_rank)
        fused.append((idx, rrf_score, d_score, b_score))

    fused.sort(key=lambda item: item[1], reverse=True)
    top_pool = fused[:candidate_pool_k]

    candidates_before_rerank = [
        _build_passage(
            chunk=store.chunks[idx],
            rank=rank,
            mode="improved_pre_rerank",
            final_score=rrf_score,
            dense_score=d_score,
            bm25_score=b_score,
            rrf_score=rrf_score,
        )
        for rank, (idx, rrf_score, d_score, b_score) in enumerate(top_pool, start=1)
    ]

    # Rerank top 15 candidates with cross-encoder
    torch.set_num_threads(1)
    active_reranker = reranker if reranker is not None else get_reranker()
    pairs = [
        (query, f"{p.section}\n{p.text}" if p.section else p.text)
        for p in candidates_before_rerank
    ]
    if isinstance(active_reranker, CrossEncoder):
        raw_rerank_scores = active_reranker.predict(
            pairs,
            batch_size=4,
            show_progress_bar=False,
        )
    else:
        raw_rerank_scores = active_reranker.predict(pairs)

    reranked_items: list[tuple[RetrievedPassage, float]] = []
    for passage, r_score in zip(candidates_before_rerank, raw_rerank_scores):
        rerank_val = float(r_score)
        reranked_items.append((passage, rerank_val))

    reranked_items.sort(key=lambda item: item[1], reverse=True)

    final_passages: list[RetrievedPassage] = []
    for rank, (p, rerank_val) in enumerate(reranked_items[:top_k], start=1):
        final_passages.append(
            RetrievedPassage(
                chunk_id=p.chunk_id,
                text=p.text,
                document=p.document,
                filename=p.filename,
                section=p.section,
                page=p.page,
                pages=p.pages,
                is_supplementary=p.is_supplementary,
                rank=rank,
                retrieval_mode="improved",
                final_score=rerank_val,
                dense_score=p.dense_score,
                bm25_score=p.bm25_score,
                rrf_score=p.rrf_score,
                rerank_score=rerank_val,
            )
        )

    return RetrievalResponse(
        passages=final_passages,
        candidates_before_rerank=candidates_before_rerank,
        mode="improved",
    )


def retrieve(
    query: str,
    store: IndexStore,
    mode: str = "improved",
    textbook_filter: Sequence[str] | str | None = None,
    include_supplementary: bool = False,
    top_k: int = FINAL_TOP_K,
) -> RetrievalResponse:
    """Unified retrieval entrypoint supporting 'baseline' and 'improved' modes."""
    normalized = mode.strip().lower()
    if normalized == "baseline":
        return retrieve_baseline(
            query=query,
            store=store,
            top_k=top_k,
            textbook_filter=textbook_filter,
            include_supplementary=include_supplementary,
        )
    if normalized == "improved":
        return retrieve_improved(
            query=query,
            store=store,
            top_k=top_k,
            textbook_filter=textbook_filter,
            include_supplementary=include_supplementary,
        )
    raise ValueError(f"Unknown retrieval mode: {mode!r}. Expected 'baseline' or 'improved'.")


def has_sufficient_evidence(
    passages: Iterable[RetrievedPassage],
    min_dense_score: float = MIN_GROUNDING_SCORE,
) -> bool:
    """Check whether retrieved passages show meaningful semantic/lexical relevance."""
    passage_list = list(passages)
    if not passage_list:
        return False

    best_dense = max((p.dense_score for p in passage_list if p.dense_score is not None), default=0.0)
    best_bm25 = max((p.bm25_score for p in passage_list if p.bm25_score is not None), default=0.0)
    best_rerank = max((p.rerank_score for p in passage_list if p.rerank_score is not None), default=None)

    # For BGE-small cosine similarity, off-topic queries tend to stay below ~0.48
    # while real matches are > 0.55; if reranker is active, ms-marco logits < -4.5 are irrelevant.
    if best_rerank is not None and best_rerank < -4.5 and best_dense < 0.50:
        return False
    return best_dense >= max(min_dense_score, 0.50) or best_bm25 >= 5.0
