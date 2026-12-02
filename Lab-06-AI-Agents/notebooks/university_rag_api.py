"""
Lab 06 - University RAG API (used by the n8n "Intelligent University Assistant" exercise)
=======================================================================================

n8n runs inside Docker, so it cannot import Python code. This small FastAPI service exposes
the Lab 05 knowledge base (with the Part C retrieval improvements) over HTTP so the n8n
AI Agent can call it with an "HTTP Request Tool":

    GET  /health                       -> {"status": "ok", "chunks": 39}
    GET  /search?query=...             -> retrieved handbook passages (Part C RAG tool, fast)
    POST /ask   {"question": "..."}    -> Lab 05 Corrective & Evidence-Verified RAG answer (slower)

From inside the n8n container the API is reached at  http://host.docker.internal:8000

Run (keep this terminal open while using n8n):
    python university_rag_api.py            # listens on 127.0.0.1:8000
    python university_rag_api.py --port 8000 --host 127.0.0.1
"""

import argparse

import uvicorn
from fastapi import FastAPI, Query
from pydantic import BaseModel

from part_c_rag_agent import VECTORSTORE, search_university_knowledge
from rag_pipeline import ask_university_corrective  # Lab 05 (path added by part_c_rag_agent)

app = FastAPI(title="NSBM University Knowledge API (Lab 05 RAG)", version="1.0")


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(VECTORSTORE.get(include=[])["ids"])}


@app.get("/search")
def search(query: str = Query(..., min_length=2, description="What to look up in the handbook")):
    """Return the most relevant handbook passages with source pages (for the agent to read)."""
    return {"query": query, "results": search_university_knowledge.invoke({"query": query})}


@app.post("/ask")
def ask(request: AskRequest):
    """Full Lab 05 Corrective RAG: rerank, grade, rewrite/retry, verify claims or abstain."""
    result = ask_university_corrective(request.question)
    return {
        "answer": result["answer"],
        "abstained": result["abstained"],
        "sources": [{"page": s["page"], "document": s["document"]} for s in result["sources"]],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
