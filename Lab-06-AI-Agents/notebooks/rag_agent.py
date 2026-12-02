"""
Lab 06 - Part C: RAG-powered AI Agent

The agent has three tools:
  - calculator                  : performs mathematical calculations                (from Part B)
  - search_student_memory       : retrieves previously stored user information      (from Part B)
  - search_university_knowledge : retrieves information from the university handbook (NEW - RAG)

The RAG search tool uses the RAG pipeline built in Lab 05 (Lab-05-RAG-Pipeline/notebooks):
  - ingest.py       : handbook.pdf is split into chunks and stored in ChromaDB (qwen3-embedding:0.6b)
  - rag_pipeline.py : dense vector search (10 chunks) + cross-encoder reranking (best 4 chunks)

Memory works the same way as in Part B (short-term, long-term SQLite and working memory).
It uses the same SQLite file, so this agent also remembers what you told the Part B agent.

Install: pip install -r requirements.txt
Run:     python rag_agent.py
"""

# ------------------------------------------------------------
# Import all the libraries
# ------------------------------------------------------------
import re
import sys
from pathlib import Path

from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langchain_ollama import ChatOllama

# Part B: calculator tool, memory search tool and long-term memory (SQLite)
from memory_agent import (MEMORY_DB, SHORT_TERM_LIMIT, calculator, open_memory, remember_facts,
                          search_student_memory)

# Lab 05: the RAG pipeline (ChromaDB vector store + cross-encoder reranker)
LAB05_NOTEBOOKS = Path(__file__).resolve().parents[2] / "Lab-05-RAG-Pipeline" / "notebooks"
sys.path.insert(0, str(LAB05_NOTEBOOKS))
print("Loading the Lab 05 RAG pipeline (ChromaDB + cross-encoder reranker)...")
from ingest import get_vectorstore, ingest_local_pdfs  # noqa: E402
from rag_pipeline import RERANK_SCORE_THRESHOLD, _retrieve_and_rerank  # noqa: E402

# ------------------------------------------------------------
# Initialize LLM
# ------------------------------------------------------------
# num_ctx=8192 leaves room for the handbook passages and the conversation
llm = ChatOllama(model="llama3.2:3b", temperature=0, num_ctx=8192)


# ------------------------------------------------------------
# Tool 3 - University Knowledge Search (RAG)
# ------------------------------------------------------------
vectorstore = get_vectorstore()

# "my degree", "my course", "my modules", ... in a university question
MY_COURSE = re.compile(r"(?i)\bmy (degree|course|programme|program|modules?|subjects?)\b")


def saved_course():
    """Return the user's course from the long-term memory (Part B), or None if it is not saved."""
    connection = open_memory()
    row = connection.execute(
        "SELECT information FROM memories WHERE category = 'course' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    connection.close()
    if row is None:
        return None
    return row[0].removeprefix("The user is studying ").rstrip(".")  # "Computer Science"


@tool
def search_university_knowledge(question: str) -> str:
    """Search the university handbook (NSBM Faculty of Computing) for information about degree
    programmes, modules, credits, internships, GPA and award rules, partner universities and contact details.
    Use this tool for any question about the university.
    Pass the user's full question word for word. Do not shorten it."""
    # "my degree" -> add the user's course from long-term memory, so the right degree is searched.
    # (The small LLM did not look up the course by itself before searching.)
    if MY_COURSE.search(question):
        course = saved_course()
        if course is None:
            print("\n[MEMORY USED] The user's course is not saved in long-term memory.")
            return ("The user's course is not saved in memory, so the handbook cannot be searched for it. "
                    "Ask the user which degree programme they are studying.")
        question = MY_COURSE.sub(lambda match: f"{match.group(0)} ({course})", question)
        print(f"\n[MEMORY USED] Course from long-term memory: {course}")

    print(f"\n[EXECUTING] Searching university knowledge for: '{question}' ...")

    # Lab 05 retrieval: 10 chunks from ChromaDB, reranked by the cross-encoder, best 4 kept
    ranked = _retrieve_and_rerank(vectorstore, question, fetch_k=10, top_k=4)

    # Lab 05 threshold: chunks with a lower cross-encoder score are not relevant to the question
    relevant = [(doc, float(score)) for doc, score in ranked if float(score) >= RERANK_SCORE_THRESHOLD]
    if not relevant:
        print("[RETRIEVED] No relevant passages.")
        return ("No relevant information found in the university handbook. "
                "Tell the user the handbook does not contain this. Never guess.")

    print(f"[RETRIEVED] {len(relevant)} passage(s) after reranking:")
    passages = []
    for number, (doc, score) in enumerate(relevant, start=1):
        page = int(doc.metadata.get("page", 0)) + 1
        source = f"{doc.metadata.get('filename', 'handbook.pdf')}, page {page}"
        print(f"  [Source {number}] {source} (relevance score {score:.2f})")
        passages.append(f"[Source {number}] {source}\n{doc.page_content}")

    return ("Found these passages in the university handbook. Answer only from them and give the page numbers. "
            "If the question also needs a calculation, use the calculator next with the numbers from these "
            "passages:\n\n" + "\n\n".join(passages))


# ------------------------------------------------------------
# Register the three tools with the LLM
# ------------------------------------------------------------
tools = [calculator, search_student_memory, search_university_knowledge]
tools_by_name = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """You are an intelligent university AI agent with memory.
Tools:
- calculator: use it to calculate anything. Never calculate the answer yourself.
- search_student_memory: use it when the user asks about themselves or asks what you remember.
- search_university_knowledge: use it for any question about the university, its degree programmes, modules, credits, internships, GPA and award rules or contact details.
Never answer a question about the university from your own knowledge. Always use search_university_knowledge.
If a question needs a number from the handbook and a calculation, first search the handbook, then use the calculator with the number you found.
Facts the user tells you are saved automatically, so when the user tells you something about themselves, just reply in a friendly way.
The earlier messages are this conversation so far. Use them for follow-up questions."""


# ------------------------------------------------------------
# Short-term memory (this session's conversation)
# ------------------------------------------------------------
short_term_memory = []


def preview(text, limit=400):
    """Shorten a long tool result for the screen (the LLM still gets the full text)."""
    text = str(text)
    if len(text) <= limit:
        return text
    return " ".join(text[:limit].split()) + f" ... ({len(text)} characters sent to the LLM)"


# ------------------------------------------------------------
# Agent execution loop (same as Part B, with three tools)
# ------------------------------------------------------------
def run_agent(question):
    # 1. Long-term memory: save any new facts the user told us
    print(f"\n[MEMORY] {remember_facts(question)}")

    # 2. Working memory: everything the agent needs for THIS question
    working_memory = [SystemMessage(content=SYSTEM_PROMPT), *short_term_memory, HumanMessage(content=question)]

    answer = "Sorry, I could not finish this request."
    for _ in range(5):  # at most 5 rounds, so the agent can never loop forever
        response = llm_with_tools.invoke(working_memory)
        working_memory.append(response)

        # No tool call -> the LLM has written its final answer
        if not response.tool_calls:
            answer = response.content
            break

        # Run every tool the LLM asked for and give the result back to it
        for tool_call in response.tool_calls:
            print(f"\n[TOOL SELECTED] {tool_call['name']}")
            print(f"[TOOL ARGUMENTS] {tool_call['args']}")
            try:
                result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
            except Exception as error:
                result = f"Error: {error}"
            # The "report the failure" instruction is only added when a tool really failed.
            # (In the system prompt, it made the LLM answer "Error: ..." without calling any tool.)
            if str(result).startswith("Error"):
                result = f"{result} Tell the user the action failed and why."
            print(f"[TOOL RESULT] {preview(result)}")
            working_memory.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

    # 3. Short-term memory: keep only the question and the answer (not the handbook passages)
    short_term_memory.extend([HumanMessage(content=question), AIMessage(content=answer)])
    del short_term_memory[:-SHORT_TERM_LIMIT]
    print(f"\n[SHORT-TERM MEMORY] Conversation updated ({len(short_term_memory)} messages).")

    return answer


# ------------------------------------------------------------
# Run and test
# ------------------------------------------------------------
if __name__ == "__main__":
    # Make sure the handbook is indexed (builds the Lab 05 index if it does not exist yet)
    for message in ingest_local_pdfs():
        print(f"[RAG] {message}")

    print("=" * 50)
    print("INTELLIGENT UNIVERSITY AI AGENT (RAG)")
    print("TOOLS: CALCULATOR | MEMORY SEARCH | RAG SEARCH")
    print("SHORT-TERM MEMORY | LONG-TERM SQLITE MEMORY | WORKING MEMORY")
    print("=" * 50)
    print(f"Knowledge base: {vectorstore._collection.count()} chunks from Lab 05 ChromaDB")
    print(f"Long-term memory file: {MEMORY_DB}")
    print("Type 'exit' to close the program.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "exit":
            break
        if not question:  # ignore empty input
            continue

        answer = run_agent(question)
        print(f"\nAgent: {answer}")
