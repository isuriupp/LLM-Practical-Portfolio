import os
from pathlib import Path
import hashlib
import re

os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
DB_PATH = PROJECT_DIR / "chroma_db"
COLLECTION = "university_knowledge"

DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_vectorstore():
    """Return the persistent Chroma vector store backed by qwen3-embedding:0.6b."""
    embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(DB_PATH),
    )


def _index_pdf_path(pdf_path: Path, filename: str, file_hash: str, vectorstore) -> str:
    """Load, chunk, and index a PDF file on disk into ChromaDB with rollback on error."""
    existing = vectorstore.get(where={"file_hash": file_hash}, include=["metadatas"])
    if existing["ids"]:
        # Same PDF content is already indexed. If the file was renamed, update the
        # stored name so answers cite the current file name (no re-embedding needed).
        if any(meta.get("filename") != filename for meta in existing["metadatas"]):
            renamed = [
                {**meta, "filename": filename, "source": pdf_path.name, "file_path": str(pdf_path)}
                for meta in existing["metadatas"]
            ]
            vectorstore._collection.update(ids=existing["ids"], metadatas=renamed)
            return f"Already indexed: {filename} (file name updated)"
        return f"Already indexed: {filename}"

    try:
        loader = PyMuPDFLoader(str(pdf_path))
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
        )
        chunks = splitter.split_documents(documents)
        if not chunks:
            raise ValueError(f"No extractable text found in {filename}.")

        for chunk in chunks:
            chunk.metadata["file_hash"] = file_hash
            chunk.metadata["filename"] = filename
            chunk.metadata["source"] = pdf_path.name

        chunk_ids = [f"{file_hash}_{i}" for i in range(len(chunks))]
        vectorstore.add_documents(documents=chunks, ids=chunk_ids)
        return f"Successfully indexed {filename} ({len(chunks)} chunks)"
    except Exception:
        partial = vectorstore.get(where={"file_hash": file_hash})
        if partial["ids"]:
            vectorstore.delete(ids=partial["ids"])
        raise


def ingest_pdf(uploaded_file) -> str:
    """Save and index a PDF uploaded through Streamlit."""
    pdf_bytes = uploaded_file.getvalue()
    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")

    file_hash = hashlib.sha256(pdf_bytes).hexdigest()
    filename = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(uploaded_file.name).name)
    saved_name = f"{file_hash[:12]}_{filename}"
    pdf_path = DATA_DIR / saved_name

    vectorstore = get_vectorstore()
    existing = vectorstore.get(where={"file_hash": file_hash}, limit=1)
    if existing["ids"]:
        return f"Already indexed: {filename}"

    pdf_path.write_bytes(pdf_bytes)
    try:
        return _index_pdf_path(pdf_path, filename, file_hash, vectorstore)
    except Exception:
        pdf_path.unlink(missing_ok=True)
        raise


def _remove_orphaned_chunks(vectorstore, valid_hashes: set[str]) -> list[str]:
    """Delete chunks whose source PDF is no longer present in data/."""
    stored = vectorstore.get(include=["metadatas"])
    orphans: dict[str, list[str]] = {}
    for chunk_id, meta in zip(stored["ids"], stored["metadatas"]):
        if (meta or {}).get("file_hash") not in valid_hashes:
            name = (meta or {}).get("filename", "Unknown document")
            orphans.setdefault(name, []).append(chunk_id)

    messages = []
    for name, ids in orphans.items():
        vectorstore.delete(ids=ids)
        messages.append(f"Removed stale index entries: {name} ({len(ids)} chunks, file no longer in data/)")
    return messages


def ingest_local_pdfs() -> list[str]:
    """Sync ChromaDB with data/: index new PDFs and remove chunks of deleted PDFs."""
    vectorstore = get_vectorstore()
    messages = []
    valid_hashes = set()
    for pdf_path in list_documents():
        pdf_bytes = pdf_path.read_bytes()
        file_hash = hashlib.sha256(pdf_bytes).hexdigest()
        valid_hashes.add(file_hash)
        msg = _index_pdf_path(pdf_path, pdf_path.name, file_hash, vectorstore)
        messages.append(msg)
    messages.extend(_remove_orphaned_chunks(vectorstore, valid_hashes))
    return messages


def list_documents():
    """Return sorted PDF paths stored in the data folder."""
    return sorted(DATA_DIR.glob("*.pdf"))
