"""CLI entrypoint to extract textbooks, chunk them, and build FAISS + BM25 indexes."""

from __future__ import annotations

import argparse

from src.vector_store import ensure_indexes


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CircuitSage local textbook indexes.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force re-extraction of PDFs and full rebuild of FAISS and BM25 indexes.",
    )
    args = parser.parse_args()

    store = ensure_indexes(
        force_rebuild=args.rebuild,
        include_supplementary=True,
        show_progress=True,
    )
    print(f"Ready: {len(store.chunks)} chunks indexed | FAISS vectors: {store.faiss_index.ntotal}")


if __name__ == "__main__":
    main()
