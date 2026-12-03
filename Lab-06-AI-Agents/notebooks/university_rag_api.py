"""
Lab 06 - Exercise: University RAG API for n8n

n8n runs inside Docker, so it cannot import Python code. This small web service shares the
Lab 05 RAG knowledge base over HTTP, so the n8n AI Agent can search the handbook with an
"HTTP Request Tool" node:

    GET /health            -> {"status": "ok", "chunks": ...}
    GET /search?query=...  -> the handbook passages that match the question, with page numbers (plain text)

The search is the same as the Part C RAG tool (rag_agent.py):
ChromaDB search (10 chunks) -> cross-encoder reranking (best 4) -> Lab 05 score threshold.

From inside the n8n container the API is at  http://host.docker.internal:8000

Install: pip install fastapi uvicorn
Run (keep this terminal open while you use n8n):
    python university_rag_api.py
"""

import argparse
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Query
from fastapi.responses import PlainTextResponse

# Lab 05: the RAG pipeline (ChromaDB vector store + cross-encoder reranker)
LAB05_NOTEBOOKS = Path(__file__).resolve().parents[2] / "Lab-05-RAG-Pipeline" / "notebooks"
sys.path.insert(0, str(LAB05_NOTEBOOKS))
print("Loading the Lab 05 RAG pipeline (ChromaDB + cross-encoder reranker)...")
from ingest import get_vectorstore, ingest_local_pdfs  # noqa: E402
from rag_pipeline import RERANK_SCORE_THRESHOLD, _retrieve_and_rerank  # noqa: E402

for message in ingest_local_pdfs():  # builds the Lab 05 index if it does not exist yet
    print(f"[RAG] {message}")
vectorstore = get_vectorstore()

app = FastAPI(title="University Handbook Search (Lab 05 RAG)")


@app.get("/health")
def health():
    return {"status": "ok", "chunks": vectorstore._collection.count()}


@app.get("/search", response_class=PlainTextResponse)
def search(query: str = Query(..., min_length=2, description="What to look up in the university handbook")):
    # Plain text in the same format as the Part C tool ([Source N] file, page P + text)
    print(f"[SEARCH] {query}")
    ranked = _retrieve_and_rerank(vectorstore, query, fetch_k=10, top_k=4)
    relevant = [(doc, float(score)) for doc, score in ranked if float(score) >= RERANK_SCORE_THRESHOLD]
    if not relevant:
        print("[RETRIEVED] No relevant passages.")
        return ("No relevant information found in the university handbook. "
                "Tell the user the handbook does not contain this. Never guess.")

    passages = []
    for number, (doc, score) in enumerate(relevant, start=1):
        page = int(doc.metadata.get("page", 0)) + 1
        source = f"{doc.metadata.get('filename', 'handbook.pdf')}, page {page}"
        print(f"  [Source {number}] {source} (relevance score {score:.2f})")
        passages.append(f"[Source {number}] {source}\n{doc.page_content}")
    return ("Found these passages in the university handbook. Answer only from them and give the page numbers. "
            "If they do not answer the question, tell the user the handbook does not say. Never guess.\n\n"
            + "\n\n".join(passages)
            + "\n\nEnd of the passages. If they do not contain the answer, tell the user the handbook does not say.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(f"Handbook search API: http://{args.host}:{args.port}/search?query=...  ({health()['chunks']} chunks)")
    print("n8n reaches it at http://host.docker.internal:8000/search")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
