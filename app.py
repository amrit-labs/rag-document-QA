from pathlib import Path
import streamlit as st

from src.loader import load_pdf
from src.chunker import chunk_pages
from src.vectorstore import add_chunks, get_stats, clear_database
from src.rag import answer_question

# Configure browser tab title and layout
st.set_page_config(page_title="DocChat RAG", page_icon="📄", layout="wide")
st.title("📄 Chat with Your Documents")
st.caption("Ask questions across multiple PDFs and inspect exact page-level sources.")

# Make sure the data/ folder exists for saving uploaded PDFs
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# --- SIDEBAR: Upload, Index & Manage Documents ---
with st.sidebar:
    st.header("📁 Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process & Index PDFs", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one PDF first.")
        else:
            with st.spinner("Reading, chunking, and indexing PDFs..."):
                all_pages = []
                for file in uploaded_files:
                    save_path = DATA_DIR / file.name
                    save_path.write_bytes(file.getbuffer())  # save uploaded file to disk
                    all_pages.extend(load_pdf(save_path))

                chunks = chunk_pages(all_pages)
                add_chunks(chunks)
            st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} file(s)!")

    st.divider()

    # Show what is currently inside ChromaDB
    total_chunks, sources = get_stats()
    st.subheader(f"Indexed: {len(sources)} PDF(s) ({total_chunks} chunks)")
    for src in sources:
        st.write(f"• {src}")

    if total_chunks > 0 and st.button("Clear Database", use_container_width=True):
        clear_database()
        st.session_state.messages = []  # also clear chat when docs are wiped
        st.rerun()

# --- MAIN AREA: Chat Interface ---
# Initialize chat history once; session_state survives Streamlit's top-to-bottom reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

# Re-render previous chat messages on every rerun
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 View Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**[{s['source']}, page {s['page']}]** *(distance: {s['distance']})*")
                    st.caption(s["text"])

# Chat input box pinned at the bottom
if question := st.chat_input("Ask a question about your PDFs..."):
    # Show and save the user's message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate and display the RAG answer + clickable sources
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and thinking..."):
            result = answer_question(question)

        st.markdown(result["answer"])
        if result["sources"]:
            with st.expander("📚 View Sources"):
                for s in result["sources"]:
                    st.markdown(f"**[{s['source']}, page {s['page']}]** *(distance: {s['distance']})*")
                    st.caption(s["text"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })