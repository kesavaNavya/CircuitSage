"""CircuitSage — EDIO Electronics Book Assistant (Streamlit UI)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

# Ensure local imports resolve cleanly when invoked via `streamlit run app.py`
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    EVAL_RESULTS_FILE,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    TEXTBOOKS,
    TEXTBOOKS_DIR,
)
from src.answer_generator import generate_answer
from src.citation_handler import format_citation
from src.numerical_solver import (
    NumericalSolution,
    is_numerical_query,
    solve_numerical_problem,
)
from src.retrieval import RetrievalResponse, retrieve
from src.vector_store import IndexStore, ensure_indexes, load_index_store

st.set_page_config(
    page_title="CircuitSage — Electronics Textbook Assistant",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading FAISS & BM25 indexes...")
def get_index_store() -> IndexStore:
    return ensure_indexes(include_supplementary=True)


def _render_numerical_card(sol: NumericalSolution) -> None:
    """Display the SymPy numerical solution cleanly."""
    if sol.status == "solved":
        with st.container(border=True):
            st.markdown(f"#### 🧮 SymPy Numerical Solver — {sol.topic}")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Given Values**")
                for k, v in sol.given_values.items():
                    st.markdown(f"- `{k}` = `{v}`")
                st.markdown(f"**Required:** `{sol.required_quantity}`")
            with col2:
                st.markdown("**Textbook Formula**")
                st.code(sol.formula_symbolic, language="text")
                st.markdown("**Substitution**")
                st.code(sol.substitution, language="text")

            st.markdown("**SymPy Calculation Steps**")
            for step in sol.calculation_steps:
                st.markdown(f"- {step}")

            st.success(f"**Final Answer:** {sol.final_answer}")
            st.caption(
                f"Formula Source: {sol.textbook_title}, PDF p. {sol.pdf_page} — {sol.section}"
            )
    elif sol.status == "needs_clarification":
        st.warning(f"**Calculator Needs Clarification ({sol.topic}):** {sol.message}")
    elif sol.status == "error":
        st.error(f"**Calculator Validation Error:** {sol.message}")
    else:
        st.info(f"**Calculator Note:** {sol.message}")


def _render_sources_panel(resp: RetrievalResponse | dict) -> None:
    """Render expandable retrieved textbook passages with exact PDF page & scores."""
    passages = resp.passages if isinstance(resp, RetrievalResponse) else resp.get("passages", [])
    if not passages:
        return

    with st.expander(f"📚 Inspect Retrieved Textbook Passages ({len(passages)} sources)"):
        for p in passages:
            if isinstance(p, dict):
                doc = p["document"]
                page = p["page"]
                sec = p["section"]
                txt = p["text"]
                rank = p["rank"]
                f_score = p["final_score"]
                d_score = p.get("dense_score")
                b_score = p.get("bm25_score")
                r_score = p.get("rrf_score")
                rerank = p.get("rerank_score")
                cite = f"{doc}, PDF p. {page}"
            else:
                doc = p.document
                page = p.page
                sec = p.section
                txt = p.text
                rank = p.rank
                f_score = p.final_score
                d_score = p.dense_score
                b_score = p.bm25_score
                r_score = p.rrf_score
                rerank = p.rerank_score
                cite = format_citation(p)

            score_parts = [f"Rank #{rank}"]
            if rerank is not None:
                score_parts.append(f"Rerank: {rerank:.3f}")
            if r_score is not None:
                score_parts.append(f"RRF: {r_score:.4f}")
            if d_score is not None:
                score_parts.append(f"Dense: {d_score:.3f}")
            if b_score is not None:
                score_parts.append(f"BM25: {b_score:.2f}")
            if rerank is None and d_score is None:
                score_parts.append(f"Score: {f_score:.3f}")

            st.markdown(f"**{cite}** — *{sec}*")
            st.caption(" | ".join(score_parts))
            st.text(txt)
            st.divider()


def _serialize_passages(resp: RetrievalResponse) -> list[dict]:
    return [
        {
            "rank": p.rank,
            "document": p.document,
            "page": p.page,
            "pages": p.pages,
            "section": p.section,
            "text": p.text,
            "final_score": p.final_score,
            "dense_score": p.dense_score,
            "bm25_score": p.bm25_score,
            "rrf_score": p.rrf_score,
            "rerank_score": p.rerank_score,
        }
        for p in resp.passages
    ]


def main() -> None:
    st.title("⚡ CircuitSage — Electronics Textbook Assistant")
    st.caption(
        "Grounded RAG & SymPy Numerical Solver over James M. Fiore's Electronics Textbooks (EDIO Labs / SVCE Challenge)"
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    # --- Sidebar ---
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Retrieval mode selector
        mode_label = st.radio(
            "Retrieval Pipeline",
            options=["Improved (Hybrid + Rerank)", "Baseline (Vector-Only)"],
            index=0,
            help=(
                "Baseline uses FAISS vector search (top 5). "
                "Improved fuses FAISS + BM25 via RRF (top 15) and reranks with a Cross-Encoder (top 5)."
            ),
        )
        retrieval_mode = "improved" if mode_label.startswith("Improved") else "baseline"

        # Textbook filter
        st.subheader("📖 Textbooks")
        available_pdfs = {t.filename: (TEXTBOOKS_DIR / t.filename).exists() for t in TEXTBOOKS}
        for t in TEXTBOOKS:
            status_icon = "✅" if available_pdfs[t.filename] else "❌"
            tag = "Optional" if t.is_supplementary else "Primary"
            st.markdown(f"{status_icon} **{t.title}** (`{tag}`)")

        include_supp = st.checkbox(
            "Include Electronics Reference Pack (optional)",
            value=False,
        )

        filter_options = ["All Primary Textbooks"] + [
            t.title for t in TEXTBOOKS if (not t.is_supplementary or include_supp)
        ]
        selected_book = st.selectbox("Filter by Textbook", options=filter_options, index=0)
        textbook_filter = None if selected_book == "All Primary Textbooks" else [selected_book]

        # Indexing status
        st.subheader("🗂️ Index Status")
        existing_store = load_index_store()
        if existing_store is not None:
            st.success(
                f"Ready: {len(existing_store.chunks)} chunks | FAISS vectors: {existing_store.faiss_index.ntotal}"
            )
        else:
            st.warning("Indexes not built yet. They will build automatically on first query.")

        if st.button("🔄 Rebuild Indexes", use_container_width=True):
            with st.spinner("Re-extracting PDFs and rebuilding FAISS + BM25 indexes..."):
                get_index_store.clear()
                ensure_indexes(force_rebuild=True, include_supplementary=True)
            st.success("Indexes rebuilt successfully!")
            st.rerun()

        # LLM status
        st.subheader("🤖 Answer Generation")
        if GEMINI_API_KEY:
            st.info(f"Gemini API active (`{GEMINI_MODEL}`)")
        else:
            st.warning(
                "Gemini API key not set (`GEMINI_API_KEY`). Using grounded extractive fallback "
                "(retrieval + citations + SymPy solver remain fully active)."
            )

        st.subheader("🧪 Demo Questions")
        demo_qs = [
            "What does Kirchhoff's voltage law state?",
            "A 10 ohm resistor is connected to a 20 V source. Calculate the current.",
            "A BJT has beta = 150 and base current IB = 20 µA. Find collector current IC.",
            "How does a Zener diode regulate voltage?",
            "Who won the 2022 FIFA World Cup?",
        ]
        for idx, dq in enumerate(demo_qs):
            if st.button(dq, key=f"demo_{idx}", use_container_width=True):
                st.session_state.pending_prompt = dq

        st.divider()
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Load index store
    try:
        store = get_index_store()
    except Exception as exc:
        st.error(f"Could not initialize textbook indexes: {exc}")
        st.stop()

    tab_chat, tab_eval = st.tabs(["💬 Book Chat & SymPy Calculator", "📊 Retrieval Evaluation"])

    with tab_chat:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg.get("numerical_solution") is not None:
                    _render_numerical_card(msg["numerical_solution"])
                st.markdown(msg["content"])
                if msg.get("model_label"):
                    st.caption(f"Mode: {msg['retrieval_mode']} | Generator: {msg['model_label']}")
                if msg.get("sources_payload"):
                    _render_sources_panel({"passages": msg["sources_payload"]})

        user_input = st.chat_input("Ask an electronics question or enter a numerical problem...")
        prompt = user_input or st.session_state.pending_prompt
        st.session_state.pending_prompt = None

        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Searching textbooks and verifying equations..."):
                    retrieval_resp = retrieve(
                        query=prompt,
                        store=store,
                        mode=retrieval_mode,
                        textbook_filter=textbook_filter,
                        include_supplementary=include_supp,
                    )

                    num_sol: NumericalSolution | None = None
                    calc_md: str | None = None
                    if is_numerical_query(prompt):
                        num_sol = solve_numerical_problem(prompt, store=store)
                        if num_sol.status == "solved":
                            calc_md = num_sol.to_markdown()

                    answer = generate_answer(
                        question=prompt,
                        passages=retrieval_resp.passages,
                        calc_summary=calc_md,
                    )

                if num_sol is not None:
                    _render_numerical_card(num_sol)

                st.markdown(answer.text)
                if answer.citation_warning:
                    st.warning(answer.citation_warning)
                st.caption(f"Retrieval: {retrieval_mode.title()} | Generator: {answer.model_label}")

                serialized_sources = _serialize_passages(retrieval_resp)
                _render_sources_panel(retrieval_resp)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer.text,
                    "numerical_solution": num_sol,
                    "retrieval_mode": retrieval_mode.title(),
                    "model_label": answer.model_label,
                    "sources_payload": serialized_sources,
                }
            )

    with tab_eval:
        st.subheader("Baseline (Vector-Only) vs Improved (Hybrid RRF + Rerank)")
        if EVAL_RESULTS_FILE.exists():
            report = json.loads(EVAL_RESULTS_FILE.read_text(encoding="utf-8"))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Baseline Top-5 Hit Rate",
                f"{report['baseline_top5_hit_rate'] * 100:.1f}%",
                f"{report['baseline_hits']}/{report['total_questions']} hits",
            )
            c2.metric(
                "Improved Top-5 Hit Rate",
                f"{report['improved_top5_hit_rate'] * 100:.1f}%",
                f"{report['improved_hits']}/{report['total_questions']} hits",
            )
            c3.metric("Baseline MRR@5", f"{report['baseline_mrr_at_5']:.3f}")
            c4.metric("Improved MRR@5", f"{report['improved_mrr_at_5']:.3f}")

            st.dataframe(
                [
                    {
                        "ID": r["qid"],
                        "Category": r["category"],
                        "Question": r["question"],
                        "Expected": f"{r['expected_document']}, p. {r['expected_page']}",
                        "Baseline": f"Hit (r{r['baseline_hit_rank']})" if r["baseline_hit"] else "Miss",
                        "Improved": f"Hit (r{r['improved_hit_rank']})" if r["improved_hit"] else "Miss",
                    }
                    for r in report["results"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Evaluation has not been run yet. Run `python -m src.evaluation` to generate `data/eval_results.json`.")


if __name__ == "__main__":
    main()
