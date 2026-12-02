"""
Lab 06 - Part C: RAG-Powered AI Agent
=====================================

Extends the Part B memory agent with a third tool that searches the university
knowledge base built in Lab 05 (RAG pipeline):

    calculator                    Performs mathematical calculations.          (Part B)
    search_student_memory         Retrieves previously stored user information. (Part B)
    search_university_knowledge   Retrieves relevant information from the university
                                  knowledge base (Lab 05 RAG).

Re-used from Lab 05 (../../Lab-05-RAG-Pipeline/notebooks):
    ingest.get_vectorstore()          persistent Chroma index of the NSBM Computing Awards
                                      Handbook (qwen3-embedding:0.6b embeddings, 1000-char chunks)
    rag_pipeline.reranker             cross-encoder/ms-marco-MiniLM-L-6-v2
    rag_pipeline.RERANK_SCORE_THRESHOLD   low-relevance threshold (-2.5)

Retrieval improvements added for the agent (a 3B model needs clean, small context):
    1. Vocabulary normalisation   "subjects" -> "modules" (the handbook's own term)
    2. Section-aware reranking    each chunk is reranked together with the degree programme
                                  it belongs to (page -> programme map built from the index)
    3. Relevance cut-off          keep the best chunk + others above the Lab 05 threshold and
                                  within RELATIVE_SCORE_GAP of the best score
    4. Table row reconstruction   PyMuPDF puts every table cell on its own line; rows are rebuilt
                                  as "CN403.3 | Intrusion Prevention... | 3 credits | Core"
    5. Row-level matching         the table rows that best match the query are listed first

Run:
    python part_c_rag_agent.py
    python part_c_rag_agent.py "what are the main subject in Computer science degree program"
"""

import bisect
import os
import re
import sys
from pathlib import Path

LAB05_CODE = Path(__file__).resolve().parents[2] / "Lab-05-RAG-Pipeline" / "notebooks"
sys.path.insert(0, str(LAB05_CODE))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from langchain_core.tools import tool

from ingest import get_vectorstore, ingest_local_pdfs           # Lab 05
from rag_pipeline import RERANK_SCORE_THRESHOLD, reranker        # Lab 05

# Long-term memory (memory/student_memory.db) is shared with Part B.
from part_b_memory_agent import (
    StudentMemoryAgent,
    calculator,
    print_memory_table,
    search_student_memory,
)

VECTORSTORE = get_vectorstore()
if not VECTORSTORE.get(limit=1)["ids"]:
    # First run on a new machine: build the Lab 05 index from its data/ folder.
    for message in ingest_local_pdfs():
        print(f"[INGEST] {message}")

# =============================================================================
# Knowledge-base helpers
# =============================================================================
MODULE_CODE = re.compile(r"^[A-Z]{2,3}\s?\d{3,4}(\.\d+)?$")
PAGE_HEADER_LINES = {"COMPUTING AWARDS HANDBOOK", "NSBM|Faculty of Computing"}
TABLE_HEADER_CELLS = {"Module Code", "Module", "Code", "Module Name", "Credit", "Value", "Type"}
RELATIVE_SCORE_GAP = 4.0  # cross-encoder logits: chunks far below the best one are noise
VOCABULARY = [(re.compile(r"\bsubjects\b", re.I), "modules"), (re.compile(r"\bsubject\b", re.I), "module")]
_QUERY_STOPWORDS = {"what", "which", "is", "are", "the", "a", "an", "of", "for", "in", "and", "or", "to",
                    "module", "modules", "code", "codes", "credit", "credits", "value", "type", "does",
                    "do", "how", "many", "much", "nsbm", "degree", "program", "programme", "bsc", "hons"}


def _build_section_map() -> dict[int, str]:
    """Find the page where each degree programme section starts, e.g. {12: 'Bachelor of
    Science (Honours) in Computer Science'}, so table chunks can be tied to their programme."""
    data = VECTORSTORE.get(include=["documents", "metadatas"])
    starts: dict[int, str] = {}
    for text, meta in zip(data["documents"], data["metadatas"]):
        page = int((meta or {}).get("page", 0)) + 1
        for line in text.splitlines():
            line = line.strip()
            if (re.match(r"^Bachelor of Science\b.*\bin\b", line)
                    and "...." not in line and len(line) < 90):
                starts.setdefault(page, line)
    return dict(sorted(starts.items()))


SECTION_STARTS = _build_section_map()
_SECTION_PAGES = list(SECTION_STARTS)


def section_for(page: int) -> str:
    index = bisect.bisect_right(_SECTION_PAGES, page) - 1
    return SECTION_STARTS[_SECTION_PAGES[index]] if index >= 0 else "General information"


def retrieve(query: str, fetch_k: int = 10, top_k: int = 4):
    """Dense retrieval (Lab 05 Chroma) + section-aware cross-encoder reranking."""
    docs = VECTORSTORE.similarity_search(query, k=fetch_k)
    if not docs:
        return []
    pairs = [(query, f"{section_for(int(d.metadata.get('page', 0)) + 1)}\n{d.page_content}")
             for d in docs]
    scores = reranker.predict(pairs)
    return sorted(zip(docs, scores), key=lambda item: float(item[1]), reverse=True)[:top_k]


def clean_passage(text: str) -> str:
    """Make handbook chunks readable for a small LLM: rebuild table rows, drop repeated
    page headers and shorten table-of-contents dot leaders."""
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and ln not in PAGE_HEADER_LINES]
    out, i = [], 0
    while i < len(lines):
        line, nxt = lines[i], lines[i + 1:i + 4]
        if (MODULE_CODE.match(line) and len(nxt) == 3 and nxt[1].isdigit()
                and nxt[2].rstrip("#*").strip() in {"Core", "Elective"}):
            out.append(f"{line} | {nxt[0]} | {nxt[1]} credits | {nxt[2]}")
            i += 4
        elif line in {"Module Code", "Module"}:
            while i < len(lines) and lines[i] in TABLE_HEADER_CELLS:
                i += 1
            out.append("Module Code | Module Name | Credits | Type")
        else:
            out.append(re.sub(r"\.{4,}", " ... ", line))
            i += 1
    return "\n".join(out)


def best_matching_rows(query: str, passages: list[str], limit: int = 3) -> list[str]:
    """Return the module rows whose names share the most words with the query
    (e.g. 'Intrusion Prevention' -> the CN403.3 row)."""
    q = set(re.findall(r"[a-z0-9]+", query.lower())) - _QUERY_STOPWORDS
    scored = []
    for passage in passages:
        for row in passage.splitlines():
            parts = row.split(" | ")
            if len(parts) == 4 and MODULE_CODE.match(parts[0]):
                name_words = set(re.findall(r"[a-z0-9]+", parts[1].lower()))
                overlap = len(q & name_words)
                if overlap >= 2 or (overlap and overlap == len(name_words)):
                    scored.append((overlap, row))
    scored.sort(key=lambda item: -item[0])
    return list(dict.fromkeys(row for _, row in scored))[:limit]


# =============================================================================
# RAG Search Tool
# =============================================================================
@tool
def search_university_knowledge(query: str) -> str:
    """Search the university knowledge base (NSBM Faculty of Computing awards handbook).
    Use for ANY question about the university: degree programmes, modules and module codes,
    subjects, credits, core/elective status, internships, GPA and award rules,
    partner universities or faculty contact details."""
    search_query = query
    for pattern, replacement in VOCABULARY:
        search_query = pattern.sub(replacement, search_query)
    print(f"\n[EXECUTING] Searching university knowledge for: '{search_query}'...")

    ranked = retrieve(search_query)
    if not ranked:
        return "No university documents are indexed."

    best = float(ranked[0][1])
    cutoff = max(RERANK_SCORE_THRESHOLD, best - RELATIVE_SCORE_GAP)
    kept = [ranked[0]] + [(d, s) for d, s in ranked[1:] if float(s) >= cutoff]

    passages = []
    for doc, _score in kept:
        filename = doc.metadata.get("filename", "handbook.pdf")
        page = int(doc.metadata.get("page", 0)) + 1
        passages.append(f"Source: data\\{filename}, Page: {page} | Section: {section_for(page)}\n"
                        f"{clean_passage(doc.page_content)}")

    rows = best_matching_rows(search_query, passages)
    if rows:
        passages.insert(0, "Best matching table rows (Module Code | Module Name | Credits | Type):\n"
                        + "\n".join(rows))
    if best < RERANK_SCORE_THRESHOLD:
        # Same safety idea as Lab 05: weak evidence should lead to abstention.
        passages.insert(0, f"WARNING: low relevance (best rerank score {best:.2f}). "
                           "The handbook probably does not contain this information.")
    return "\n\n".join(passages)


# =============================================================================
# Agent
# =============================================================================
PART_C_SYSTEM_PROMPT = """You are an Intelligent Student AI Agent for the NSBM Faculty of Computing.
Tools:
- search_university_knowledge: the university handbook (degree programmes, modules, credits, rules, internships, GPA, partners, contacts).
- search_student_memory: what the student told you in earlier conversations (name, programme, year, interests, goals).
- calculator: arithmetic only. Never calculate yourself.
Rules:
1. For ANY question about the university, its degrees, modules or regulations, call search_university_knowledge.
2. Answer university questions ONLY from the retrieved text and mention the page, e.g. (Handbook, Page 13).
   Never add facts that are not in the retrieved text. If the retrieved text does not contain the answer,
   say only that the handbook does not provide that information.
3. When the student asks about themselves, call search_student_memory. Never guess personal details.
4. When the student only tells you something about themselves, acknowledge it briefly.
5. After a tool returns, answer the user's request directly with the facts in the tool result.
6. Keep replies concise."""

TOOLS = [calculator, search_student_memory, search_university_knowledge]


def build_agent(tools=None, system_prompt=PART_C_SYSTEM_PROMPT, banner=None) -> StudentMemoryAgent:
    return StudentMemoryAgent(
        tools=tools or TOOLS,
        system_prompt=system_prompt,
        banner=banner or ["RAG-POWERED STUDENT AI AGENT", "SHORT-TERM MEMORY", "LONG-TERM SQLITE MEMORY",
                          "WORKING MEMORY", "UNIVERSITY KNOWLEDGE BASE (Lab 05 RAG)"],
    )


def main():
    if "--show-memory" in sys.argv:
        print_memory_table()
        return
    build_agent().run_cli([a for a in sys.argv[1:] if not a.startswith("--")])


if __name__ == "__main__":
    main()
