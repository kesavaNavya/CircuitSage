"""Unit tests for baseline and hybrid+rerank retrieval pipelines."""

import numpy as np

from src.retrieval import (
    has_sufficient_evidence,
    retrieve_baseline,
    retrieve_improved,
)
from src.vector_store import build_indexes_from_chunks


class _DummyReranker:
    """Deterministic mock cross-encoder that rewards exact keyword matches."""

    def predict(self, pairs):
        scores = []
        for query, doc_text in pairs:
            q_terms = {w.lower() for w in query.split() if len(w) > 2}
            d_low = doc_text.lower()
            hits = sum(1 for t in q_terms if t in d_low)
            scores.append(float(hits) + (0.5 if "law" in d_low else 0.0))
        return np.array(scores, dtype=np.float32)


def _fake_embed_fn_factory(vocab):
    def _embed(query: str, model_name: str = "") -> np.ndarray:
        vec = np.zeros((1, len(vocab)), dtype=np.float32)
        q_low = query.lower()
        for i, term in enumerate(vocab):
            if term in q_low:
                vec[0, i] = 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        else:
            vec[0, 0] = 1.0
        return vec

    return _embed


def test_baseline_and_improved_retrieval_pipeline(tmp_path, monkeypatch):
    chunks = [
        {
            "chunk_id": "dc_p0078_c00",
            "text": "Ohm's law defines V = I * R for a resistor in a DC circuit.",
            "document": "Fiore — DC Electrical Circuit Analysis",
            "filename": "Fiore_DC_Electrical_Circuit_Analysis.pdf",
            "section": "3.5 Ohm's Law",
            "page": 78,
            "pages": [78],
            "is_supplementary": False,
        },
        {
            "chunk_id": "dc_p0082_c01",
            "text": "Kirchhoff's voltage law (KVL) states that the sum of voltage rises and drops around a closed loop equals zero.",
            "document": "Fiore — DC Electrical Circuit Analysis",
            "filename": "Fiore_DC_Electrical_Circuit_Analysis.pdf",
            "section": "3.6 Kirchhoff's Voltage Law (KVL)",
            "page": 82,
            "pages": [82],
            "is_supplementary": False,
        },
        {
            "chunk_id": "dc_p0115_c00",
            "text": "Kirchhoff's current law (KCL) states that currents entering a node equal currents leaving that node.",
            "document": "Fiore — DC Electrical Circuit Analysis",
            "filename": "Fiore_DC_Electrical_Circuit_Analysis.pdf",
            "section": "4.4 Kirchhoff's Current Law (KCL)",
            "page": 115,
            "pages": [115],
            "is_supplementary": False,
        },
        {
            "chunk_id": "semi_p0047_c00",
            "text": "A Zener diode is designed to operate safely in reverse breakdown to regulate voltage.",
            "document": "Fiore — Semiconductor Devices",
            "filename": "Fiore_Semiconductor_Devices.pdf",
            "section": "2.5 Other Types of Diodes",
            "page": 47,
            "pages": [47],
            "is_supplementary": False,
        },
        {
            "chunk_id": "ref_p0001_c00",
            "text": "Reference Pack summary of Ohm's law V = I x R.",
            "document": "Electronics Reference Pack",
            "filename": "Electronics_Reference_Pack.pdf",
            "section": "Voltage, current and power",
            "page": 1,
            "pages": [1],
            "is_supplementary": True,
        },
    ]

    vocab = ["ohm", "kirchhoff", "voltage", "current", "zener", "diode", "resistor"]

    def fake_embed_passages(texts, model_name="", batch_size=32, show_progress=False):
        mat = np.zeros((len(texts), len(vocab)), dtype=np.float32)
        for r, txt in enumerate(texts):
            low = txt.lower()
            for c, term in enumerate(vocab):
                if term in low:
                    mat[r, c] = 1.0
            norm = np.linalg.norm(mat[r])
            if norm > 0:
                mat[r] /= norm
        return mat

    monkeypatch.setattr("src.vector_store.embed_passages", fake_embed_passages)

    store = build_indexes_from_chunks(
        chunks,
        faiss_path=tmp_path / "test.faiss",
        bm25_path=tmp_path / "test.pkl",
        meta_path=tmp_path / "test.json",
    )

    q_embed = _fake_embed_fn_factory(vocab)

    base = retrieve_baseline(
        "What is Kirchhoff's voltage law?",
        store,
        top_k=5,
        include_supplementary=False,
        query_embed_fn=q_embed,
    )
    assert len(base.passages) == 4  # supplementary excluded
    assert all(not p.is_supplementary for p in base.passages)

    imp = retrieve_improved(
        "What is Kirchhoff's voltage law?",
        store,
        candidate_pool_k=15,
        top_k=5,
        include_supplementary=False,
        query_embed_fn=q_embed,
        reranker=_DummyReranker(),
    )
    assert imp.passages[0].page == 82
    assert imp.passages[0].rerank_score is not None
    assert imp.passages[0].rrf_score is not None
    assert len({p.chunk_id for p in imp.passages}) == len(imp.passages)

    # Filter to Semiconductor Devices only
    filtered = retrieve_improved(
        "Zener diode voltage regulation",
        store,
        textbook_filter=["Fiore — Semiconductor Devices"],
        query_embed_fn=q_embed,
        reranker=_DummyReranker(),
    )
    assert len(filtered.passages) == 1
    assert filtered.passages[0].document == "Fiore — Semiconductor Devices"
    assert has_sufficient_evidence(filtered.passages) is True
