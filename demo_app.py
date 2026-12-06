#!/usr/bin/env python3
"""
Side-by-side Streamlit demo comparing S1 (LLM-only) and S2 (Vector RAG).

Run with:
  streamlit run demo_app.py
"""
from __future__ import annotations

from pathlib import Path
import streamlit as st

from questions_io import ensure_questions_dir, load_questions
from rag_core import ABSTAIN_TEXT, load_index
from systems import S1, S2

PROJECT_ROOT = Path(__file__).resolve().parent
QUESTIONS_DIR = ensure_questions_dir()


@st.cache_resource
def get_cached_index():
    return load_index()


def _render_s1(res: dict) -> None:
    st.subheader("S1 (LLM-only)")
    if res.get("error"):
        st.error(res["error"])
        return
    st.write(res.get("answer", ""))
    st.caption(f"Latency: {res.get('latency_s', 0):.2f}s")
    st.markdown('<span style="color: #888888;">No evidence. Not verifiable.</span>', unsafe_allow_html=True)


def _render_s2(res: dict) -> None:
    st.subheader("S2 (Vector RAG)")
    if res.get("error"):
        st.error(res["error"])
        return

    if res.get("abstained"):
        st.warning("Abstained")

    st.write(res.get("answer") or ABSTAIN_TEXT)

    top_score = res.get("top_score")
    score_txt = f"{top_score:.4f}" if isinstance(top_score, (int, float)) else "N/A"
    st.caption(f"Latency: {res.get('latency_s', 0):.2f}s | Top score: {score_txt}")

    invalid = res.get("invalid_citations") or []
    if invalid:
        st.warning(f"Invalid citations (not in retrieved evidence): {', '.join(invalid)}")

    if res.get("no_valid_citations"):
        st.warning("No valid citations verified from retrieved evidence.")

    cited = set(res.get("cited_ids") or [])
    evidence = res.get("evidence") or []
    cited_items = [item for item in evidence if item["id"] in cited]

    st.markdown("**Sources**")
    if not cited_items:
        st.caption("No cited sources.")
        return

    for item in cited_items:
        src = item.get("source") or {}
        title = src.get("title") or src.get("doc_id") or item["id"]
        url = src.get("url")
        title_md = f"[{title}]({url})" if url else title

        p_start, p_end = src.get("page_start"), src.get("page_end")
        if p_start is not None and p_end is not None:
            page_txt = f"p. {p_start}" if p_start == p_end else f"pp. {p_start}–{p_end}"
        elif p_start is not None:
            page_txt = f"p. {p_start}"
        else:
            page_txt = "page N/A"

        st.markdown(f"- `{item['id']}` — {title_md} ({page_txt}, score {item['score']:.3f})")
        with st.expander(f"Chunk text: {item['id']}"):
            st.write(item.get("text", ""))


def main() -> None:
    st.set_page_config(page_title="Kerala Performing Arts KG-RAG Demo", layout="wide")
    st.title("Kerala Traditional Performing Arts: S1 vs S2")

    index_error: str | None = None
    try:
        get_cached_index()
    except Exception as exc:
        index_error = str(exc)

    with st.sidebar:
        st.header("Settings")
        top_k = st.slider("top_k", min_value=1, max_value=10, value=5)
        ask_sources = st.checkbox("S1: ask for sources (unverified)", value=False)
        use_min_score = st.checkbox("Enable min_score gate", value=False)
        min_score = (
            st.number_input("min_score threshold", min_value=0.0, max_value=1.0, value=0.35, step=0.05)
            if use_min_score
            else None
        )

        st.header("Load Questions")
        q_files = sorted(
            p for p in QUESTIONS_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in (".jsonl", ".csv", ".txt") and p.name != "README.txt"
        )
        selected_question = ""
        if q_files:
            chosen_file = st.selectbox("Question file", options=[p.name for p in q_files])
            try:
                loaded_qs = load_questions(QUESTIONS_DIR / chosen_file)
                if loaded_qs:
                    q_labels = [f"{q['id']}: {q['question']}" for q in loaded_qs]
                    chosen_idx = st.selectbox("Pick a question", options=range(len(loaded_qs)), format_func=lambda i: q_labels[i])
                    selected_question = loaded_qs[chosen_idx]["question"]
            except Exception as exc:
                st.error(f"Failed to load {chosen_file}: {exc}")
        else:
            st.caption("Place .jsonl, .csv, or .txt files in questions/ to load presets.")

    if index_error:
        st.warning(f"Index not ready for S2: {index_error}")

    question = st.text_area("Ask a question about Kerala traditional performing arts:", value=selected_question, height=90)
    if st.button("Ask", type="primary"):
        q_clean = question.strip()
        if not q_clean:
            st.warning("Please enter a question.")
            return
        col1, col2 = st.columns(2)
        with col1:
            with st.spinner("Running S1..."):
                res1 = S1(q_clean, ask_sources=ask_sources)
            _render_s1(res1)
        with col2:
            with st.spinner("Running S2..."):
                res2 = S2(q_clean, top_k=top_k, min_score=min_score)
            _render_s2(res2)


if __name__ == "__main__":
    main()
