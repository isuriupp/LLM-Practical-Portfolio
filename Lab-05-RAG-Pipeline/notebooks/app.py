import streamlit as st

from ingest import ingest_pdf, ingest_local_pdfs, list_documents
from rag_pipeline import ask_university

st.set_page_config(
    page_title="University AI Assistant — Corrective RAG",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 University AI Assistant")
st.caption("Group 3: Corrective & Evidence-Verified RAG (LangChain + ChromaDB + Ollama + Cross-Encoder)")

with st.sidebar:
    st.header("⚙️ RAG Mode")
    use_corrective = st.toggle("Enable Corrective & Evidence-Verified RAG", value=True)

    st.divider()
    st.header("📚 Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload university PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process Uploaded PDFs", type="primary"):
        if uploaded_files:
            progress = st.progress(0)
            for i, uploaded_file in enumerate(uploaded_files):
                try:
                    with st.spinner(f"Indexing {uploaded_file.name}..."):
                        message = ingest_pdf(uploaded_file)
                    st.success(message)
                except Exception as exc:
                    st.error(f"Failed: {uploaded_file.name} - {exc}")
                progress.progress((i + 1) / len(uploaded_files))
        else:
            st.warning("Please select one or more PDF files first.")

    if st.button("Index Local data/ Folder"):
        with st.spinner("Scanning Lab-05-RAG-Pipeline/data/ ..."):
            msgs = ingest_local_pdfs()
        if msgs:
            for m in msgs:
                st.info(m)
        else:
            st.warning("No PDF files found in data/.")

    st.divider()
    st.subheader("Stored Documents")
    documents = list_documents()
    if documents:
        st.write(f"PDF files: {len(documents)}")
        for doc in documents:
            st.write(f"📄 {doc.name}")
    else:
        st.info("No PDFs stored yet.")

st.header("💬 Ask the University Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("meta"):
            meta = message["meta"]
            st.caption(
                f"Mode: {meta.get('mode')} | Verdict: {meta.get('quality_verdict')} | "
                f"Retries: {meta.get('retries_used')} | Verified: {meta.get('evidence_verified')} | "
                f"Latency: {meta.get('latency_sec')}s"
            )
        if message.get("sources"):
            with st.expander("View Retrieved Sources"):
                for src in message["sources"]:
                    score_txt = f" | Rerank score: {src['score']}" if src.get("score") is not None else ""
                    st.write(f"[Source {src['source_id']}] {src['document']} — Page {src['page']}{score_txt}")

question = st.chat_input("Ask a question about the university...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving, grading evidence, and verifying answer..."):
            try:
                result = ask_university(question, corrective=use_corrective)
                st.markdown(result["answer"])
                st.caption(
                    f"Mode: {result.get('mode')} | Verdict: {result.get('quality_verdict')} | "
                    f"Retries: {result.get('retries_used')} | Verified: {result.get('evidence_verified')} | "
                    f"Latency: {result.get('latency_sec')}s"
                )
                if result.get("rewritten_queries"):
                    with st.expander("Corrective Query Rewrites"):
                        for idx, rq in enumerate(result["rewritten_queries"], start=1):
                            st.write(f"Retry {idx}: `{rq}`")
                if result.get("sources"):
                    with st.expander("View Retrieved Sources"):
                        for src in result["sources"]:
                            score_txt = f" | Rerank score: {src['score']}" if src.get("score") is not None else ""
                            st.write(f"[Source {src['source_id']}] {src['document']} — Page {src['page']}{score_txt}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "meta": {
                        "mode": result.get("mode"),
                        "quality_verdict": result.get("quality_verdict"),
                        "retries_used": result.get("retries_used"),
                        "evidence_verified": result.get("evidence_verified"),
                        "latency_sec": result.get("latency_sec"),
                    },
                })
            except Exception as exc:
                st.error(f"Error: {exc}")
