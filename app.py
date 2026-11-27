"""FinTech RAG chatbot: upload finance documents and ask questions about them.

Run:  streamlit run app.py
Set OPENAI_API_KEY for embeddings + GPT answers; without it the app runs in offline mode.
"""
import os
import tempfile
from pathlib import Path

import streamlit as st

from rag.chain import answer
from rag.ingest import chunk, load_file
from rag.retriever import build_retriever

SAMPLES = Path(__file__).resolve().parent / "sample_docs"

st.set_page_config(page_title="FinTech RAG Chatbot", page_icon="💬")
st.title("💬 FinTech RAG Chatbot")
st.caption("Ask questions about your own financial documents and get answers grounded in them, with sources.")

with st.sidebar:
    key = st.text_input("OpenAI API key (optional)", type="password")
    if key:
        os.environ["OPENAI_API_KEY"] = key
    files = st.file_uploader("Upload TXT or PDF files", type=["txt", "pdf"], accept_multiple_files=True)
    use_samples = st.checkbox("Use sample documents", value=not files)
    k = st.slider("Chunks to retrieve", 1, 8, 4)


@st.cache_resource(show_spinner="Indexing documents...")
def build_index(paths: tuple[str, ...], k: int, online: bool):
    docs = [d for p in paths for d in load_file(Path(p))]
    chunks = chunk(docs)
    retriever, mode = build_retriever(chunks, k=k, use_openai=online)
    return retriever, mode, len(chunks)


paths = []
if files:
    tmp = Path(tempfile.mkdtemp())
    for f in files:
        p = tmp / f.name
        p.write_bytes(f.getbuffer())
        paths.append(str(p))
if use_samples:
    paths += [str(p) for p in sorted(SAMPLES.glob("*"))]

if not paths:
    st.info("Upload a document or tick 'Use sample documents' to start.")
    st.stop()

retriever, mode, n_chunks = build_index(tuple(paths), k, bool(os.getenv("OPENAI_API_KEY")))
st.sidebar.success(f"{n_chunks} chunks indexed · mode: {mode}")

if "history" not in st.session_state:
    st.session_state.history = []
for role, msg in st.session_state.history:
    st.chat_message(role).write(msg)

if q := st.chat_input("e.g. What was net income this quarter?"):
    st.chat_message("user").write(q)
    docs = retriever.invoke(q)
    reply = answer(q, docs)
    with st.chat_message("assistant"):
        st.write(reply)
        with st.expander("Sources"):
            for d in docs:
                st.markdown(f"**{d.metadata.get('source')}**: {d.page_content[:300]}...")
    st.session_state.history += [("user", q), ("assistant", reply)]
