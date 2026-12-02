import re

import streamlit as st

from ingest import (
    ingest_local_pdfs,
    ingest_pdf,
    knowledge_base_stats,
    list_documents,
    remove_document,
)
from rag_pipeline import ask_university

st.set_page_config(
    page_title="University AI Assistant",
    page_icon="🎓",
    layout="wide",
)


def _display_name(path) -> str:
    """Hide the 12-character hash prefix that uploaded PDFs are saved with."""
    return re.sub(r"^[0-9a-f]{12}_", "", path.name)


def _render_details(entry: dict) -> None:
    """Show the retrieval trace and evidence under an assistant answer."""
    st.caption(
        f"Mode: {entry.get('mode')} | Retrieval verdict: {entry.get('quality_verdict')} | "
        f"Retries: {entry.get('retries_used')} | Evidence verified: {entry.get('evidence_verified')} | "
        f"Latency: {entry.get('latency_sec')}s"
    )
    if entry.get("rewritten_queries"):
        with st.expander("Corrective query rewrites"):
            for idx, query in enumerate(entry["rewritten_queries"], start=1):
                st.write(f"Retry {idx}: `{query}`")
    if entry.get("quality_reason") or entry.get("verification_notes"):
        with st.expander("Retrieval check and answer verification"):
            if entry.get("quality_reason"):
                st.markdown(f"**Retrieval-quality checker:** {entry['quality_reason']}")
            if entry.get("verification_notes"):
                st.markdown(f"**Evidence verifier:** {entry['verification_notes']}")
    if entry.get("sources"):
        with st.expander(f"Retrieved evidence ({len(entry['sources'])} passages)"):
            for src in entry["sources"]:
                score = f" · rerank score {src['score']}" if src.get("score") is not None else ""
                st.markdown(f"**[Source {src['source_id']}] {src['document']} — page {src['page']}**{score}")
                st.caption(src.get("snippet", ""))


# Index any PDFs already in data/ once per browser session.
if "kb_synced" not in st.session_state:
    with st.spinner("Syncing the knowledge base with the data/ folder..."):
        st.session_state.sync_messages = ingest_local_pdfs()
    st.session_state.kb_synced = True

with st.sidebar:
    st.header("⚙️ RAG Mode")
    use_corrective = st.toggle("Corrective & Evidence-Verified RAG", value=True)
    st.caption(
        "On: rerank, check retrieval quality, rewrite and retry, verify claims, abstain if unsupported. "
        "Off: Baseline Naive RAG (top-4 vector search, direct answer)."
    )

    st.divider()
    st.header("📚 Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload your own university PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Process Uploaded PDFs", type="primary", width="stretch"):
        if uploaded_files:
            progress = st.progress(0.0)
            for i, uploaded_file in enumerate(uploaded_files):
                try:
                    with st.spinner(f"Indexing {uploaded_file.name}..."):
                        st.success(ingest_pdf(uploaded_file))
                except Exception as exc:
                    st.error(f"Failed: {uploaded_file.name} - {exc}")
                progress.progress((i + 1) / len(uploaded_files))
        else:
            st.warning("Select one or more PDF files first.")

    if st.button("Re-sync data/ Folder", width="stretch"):
        with st.spinner("Scanning data/ ..."):
            st.session_state.sync_messages = ingest_local_pdfs()
    for msg in st.session_state.get("sync_messages", []):
        st.caption(f"• {msg}")

    st.subheader("Indexed Documents")
    stats = knowledge_base_stats()
    if stats:
        st.dataframe(stats, hide_index=True, width="stretch")
        st.caption(
            f"{len(stats)} documents · {sum(r['pages'] for r in stats)} pages · "
            f"{sum(r['chunks'] for r in stats)} chunks"
        )
    else:
        st.info("No PDFs indexed yet. Upload a PDF to begin.")

    documents = list_documents()
    if documents:
        with st.expander("Remove a document"):
            to_remove = st.selectbox("Document", documents, format_func=_display_name)
            if st.button("Remove from knowledge base"):
                st.success(remove_document(to_remove))
                st.session_state.sync_messages = []
                st.rerun()

    st.divider()
    if st.button("Clear chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()

st.title("🎓 University AI Assistant")
st.caption("Ask questions based on university documents — answers cite the PDF and page they came from.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            _render_details(message)

question = st.chat_input("Ask your university question...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        spinner_text = (
            "Retrieving, grading evidence and verifying the answer..."
            if use_corrective
            else "Retrieving and generating an answer..."
        )
        with st.spinner(spinner_text):
            try:
                result = ask_university(question, corrective=use_corrective)
            except Exception as exc:
                st.error(f"Error: {exc}")
                result = None
        if result:
            entry = {
                "role": "assistant",
                "content": result["answer"],
                **{
                    key: result.get(key)
                    for key in (
                        "mode",
                        "quality_verdict",
                        "retries_used",
                        "evidence_verified",
                        "latency_sec",
                        "rewritten_queries",
                        "quality_reason",
                        "verification_notes",
                        "sources",
                    )
                },
            }
            st.markdown(entry["content"])
            _render_details(entry)
            st.session_state.messages.append(entry)
