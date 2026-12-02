"""
Lab 06 - Part B: Give your AI Agent Memory (SQLite)
===================================================

Conversation without memory:            Conversation with memory:
  User : My name is Alex.                  User : My name is Alex.
  Agent: Nice to meet you, Alex!           Agent: Nice to meet you, Alex!
  User : What is my name?                  User : What is my name?
  Agent: I don't know your name.           Agent: Your name is Alex.

Memory types implemented
------------------------
SHORT-TERM MEMORY   The recent conversation (last few turns) is sent with every LLM call.
LONG-TERM MEMORY    Facts the student states about themselves are extracted by the LLM and
                    stored in SQLite (memory/student_memory.db), so they survive restarts.
WORKING MEMORY      A scratchpad for the current request: the tool calls and observations
                    gathered while solving it. It is cleared once the reply is given.

Tools available to the agent
----------------------------
calculator              Performs mathematical calculations.
search_student_memory   Retrieves previously stored student information from SQLite.

Run:
    python part_b_memory_agent.py                    # agent WITH memory (interactive)
    python part_b_memory_agent.py --no-memory        # baseline agent WITHOUT memory
    python part_b_memory_agent.py --show-memory      # print the SQLite memory table
    python part_b_memory_agent.py --reset-memory     # delete all stored memories
    python part_b_memory_agent.py "My name is Alex." "What is my name?"   # scripted turns
"""

import re
import sqlite3
import sys
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from part_a_calculator_agent import MODEL_NAME, format_number, llm, run_agent, safe_calculate

LAB_DIR = Path(__file__).resolve().parent.parent
DB_PATH = LAB_DIR / "memory" / "student_memory.db"

# =============================================================================
# 1. LONG-TERM MEMORY - SQLite store
# =============================================================================
Category = Literal["name", "student_id", "programme", "year", "university",
                   "interest", "goal", "preference", "other"]
SINGLE_VALUE_CATEGORIES = {"name", "student_id", "programme", "year", "university"}

STOPWORDS = {
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "i", "im", "i'm", "my", "me", "you",
    "your", "do", "does", "did", "what", "which", "who", "whom", "when", "where", "how", "why",
    "of", "to", "in", "on", "for", "and", "or", "it", "this", "that", "can", "could", "please",
    "tell", "know", "remember", "about", "student", "students", "user", "s", "hi", "hello", "hey",
    "has", "have", "with", "at", "as", "by", "from", "so", "than", "then", "there", "their",
}
# Words in a question that point to a memory category.
CATEGORY_HINTS = {
    "name": {"name", "called", "call"},
    "student_id": {"id", "number", "index", "registration"},
    "programme": {"study", "studying", "studies", "course", "degree", "programme", "program",
                  "major", "subject", "faculty"},
    "year": {"year", "level", "semester"},
    "university": {"university", "campus", "college", "uni"},
    "interest": {"like", "likes", "enjoy", "interest", "interests", "hobby", "hobbies", "love",
                 "favourite", "favorite", "fun"},
    "goal": {"goal", "goals", "plan", "plans", "career", "become", "dream", "want", "future"},
    "preference": {"prefer", "preference", "preferences"},
}
PROFILE_PATTERNS = ("about me", "about myself", "who am i", "my details", "my profile",
                    "everything", "all memories", "what do you know")


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {w[:-2] if w.endswith("'s") else w for w in words} - STOPWORDS


class LongTermMemory:
    """Persistent student memory stored in a SQLite table."""

    def __init__(self, db_path: Path = DB_PATH):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS memories (
                   id         INTEGER PRIMARY KEY AUTOINCREMENT,
                   category   TEXT NOT NULL,
                   content    TEXT NOT NULL,
                   created_at TEXT NOT NULL,
                   updated_at TEXT NOT NULL
               )"""
        )
        self.conn.commit()

    def save(self, category: str, content: str) -> str:
        """Insert a fact. Single-value categories (e.g. name) are updated instead of duplicated.
        Returns 'saved', 'updated' or 'duplicate'."""
        now = datetime.now().isoformat(timespec="seconds")
        existing = self.conn.execute(
            "SELECT id, content FROM memories WHERE category = ?", (category,)).fetchall()
        if any(row[1].strip().lower() == content.strip().lower() for row in existing):
            return "duplicate"
        if category in SINGLE_VALUE_CATEGORIES and existing:
            self.conn.execute("UPDATE memories SET content = ?, updated_at = ? WHERE id = ?",
                              (content, now, existing[0][0]))
            self.conn.commit()
            return "updated"
        self.conn.execute(
            "INSERT INTO memories (category, content, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (category, content, now, now))
        self.conn.commit()
        return "saved"

    def all(self) -> list[tuple]:
        return self.conn.execute(
            "SELECT id, category, content, updated_at FROM memories ORDER BY id").fetchall()

    def search(self, query: str, limit: int = 5) -> list[tuple]:
        """Keyword search over stored memories, ranked by overlap with the query.
        Questions like 'what do you know about me' return the whole profile."""
        rows = self.all()
        if any(p in query.lower() for p in PROFILE_PATTERNS):
            return rows[:10]
        q = _tokens(query)
        scored = []
        for row in rows:
            _, category, content, _ = row
            score = len(q & _tokens(content))
            if q & CATEGORY_HINTS.get(category, set()):
                score += 2
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda item: (-item[0], -item[1][0]))
        return [row for _, row in scored[:limit]]

    def clear(self):
        self.conn.execute("DELETE FROM memories")
        self.conn.commit()


MEMORY = LongTermMemory()


# =============================================================================
# 2. MEMORY EXTRACTION - the LLM decides what is worth remembering
# =============================================================================
class MemoryItem(BaseModel):
    category: Category = Field(description="Type of personal fact")
    fact: str = Field(description="Short third-person fact, e.g. \"The student's name is Alex.\"")


class ExtractedMemories(BaseModel):
    memories: list[MemoryItem] = Field(default_factory=list)


EXTRACTION_PROMPT = """You extract long-term memories about a student from ONE chat message.
Save only facts the student states about THEMSELVES: name, student ID, degree programme,
year of study, university, interests, goals or preferences.
Do NOT save questions, greetings without facts, maths requests or general knowledge.
Write each fact in the third person, e.g. "The student's name is Alex."

Examples:
"My name is Alex."                      -> [{"category": "name", "fact": "The student's name is Alex."}]
"Hi Im Thilini"                         -> [{"category": "name", "fact": "The student's name is Thilini."}]
"What is my name?"                      -> []
"Calculate 12*7"                        -> []
"I'm a 3rd year Software Engineering student and I love football"
  -> [{"category": "year", "fact": "The student is in year 3."},
      {"category": "programme", "fact": "The student studies Software Engineering."},
      {"category": "interest", "fact": "The student loves football."}]"""

_extractor = llm.with_structured_output(ExtractedMemories)
_GENERIC_FACT_WORDS = {"student", "name", "studies", "study", "year", "is", "the", "in", "a",
                       "loves", "likes", "enjoys", "wants", "to", "be", "of", "and", "interested"}


def _is_grounded(fact: str, message: str) -> bool:
    """Reject hallucinated facts: the fact must share a specific word with the user's message."""
    specific = _tokens(fact) - _GENERIC_FACT_WORDS
    msg = _tokens(message) | set(re.findall(r"\d+", message))
    return bool(specific & msg) or bool(set(re.findall(r"\d+", fact)) & msg)


def extract_memories(message: str) -> list[MemoryItem]:
    try:
        result = _extractor.invoke([("system", EXTRACTION_PROMPT), ("human", message)])
    except Exception:
        return []
    items = result.memories if result else []
    return [m for m in items if m.fact.strip() and _is_grounded(m.fact, message)]


# =============================================================================
# 3. TOOLS
# =============================================================================
@tool
def calculator(expression: str) -> str:
    """Perform a mathematical calculation on an arithmetic expression the user gave.
    Only use this when the user asks for arithmetic."""
    try:
        return f"{expression} = {format_number(safe_calculate(expression))}"
    except (ValueError, SyntaxError, ZeroDivisionError) as exc:
        return f"ERROR: could not calculate '{expression}': {exc}"


@tool
def search_student_memory(query: str) -> str:
    """Search long-term memory for information the student shared in earlier conversations
    (their name, student ID, degree programme, year, interests, goals, preferences).
    Use when the student asks about themselves, e.g. 'What is my name?' or 'What do I study?'."""
    rows = MEMORY.search(query)
    if not rows:
        return "No matching memories found."
    return "Memories found:\n" + "\n".join(f"- {content}" for _, _, content, _ in rows)


# =============================================================================
# 4. THE AGENT - short-term + long-term + working memory around the Part A loop
# =============================================================================
PART_B_SYSTEM_PROMPT = """You are an Intelligent Student AI Agent with memory.
Tools:
- search_student_memory: look up what the student told you in earlier conversations (name, programme, year, interests, goals).
- calculator: any arithmetic. Never calculate yourself.
Rules:
1. Use the recent conversation and tool results to personalise your answer.
2. If the student asks about themselves and the answer is not in the recent conversation, call search_student_memory.
3. If memory has no answer, say you don't know yet. Never guess personal details.
4. After a tool returns, answer the user's request directly with the facts in the tool result.
5. Keep replies short and friendly."""

ACKNOWLEDGE_PROMPT = """You are a friendly Student AI Agent. The student just shared personal
information, and it has been saved to long-term memory:
{facts}
Reply with one or two short, friendly sentences acknowledging what they shared (use their name if
it is in the facts above). Do not give advice and do not mention any other facts."""

# First words / phrases that make a message a question or a request rather than a statement.
REQUEST_STARTERS = {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "is", "are", "am", "do",
    "does", "did", "can", "could", "would", "will", "should", "shall", "may", "tell", "show", "list",
    "find", "calculate", "compute", "give", "explain", "open", "create", "search", "check", "book",
    "schedule", "add", "remind", "make", "send",
}
REQUEST_PATTERN = re.compile(r"\b(please|can you|could you|tell me|show me|calculate|what|which|how)\b")


def is_pure_statement(text: str) -> bool:
    """True for messages like 'My name is Alex.' that only share information."""
    lowered = text.strip().lower()
    words = re.findall(r"[a-z']+", lowered)
    if not words or "?" in lowered or words[0] in REQUEST_STARTERS:
        return False
    if re.search(r"\d\s*[-+*/x×÷^]\s*\d", lowered) or REQUEST_PATTERN.search(lowered):
        return False
    return True


NO_MEMORY_SYSTEM_PROMPT = """You are a Student AI Agent WITHOUT memory.
Tools:
- calculator: arithmetic only.
Rules:
1. Only call calculator when the user asks for arithmetic. For anything else reply directly without tools.
2. You cannot see earlier messages. If asked about something said before, say you don't know.
3. Keep replies short and friendly."""


class StudentMemoryAgent:
    """Agent with short-term, long-term (SQLite) and working memory."""

    def __init__(self, tools: list, system_prompt: str | Callable[[], str],
                 banner: list[str], use_memory: bool = True, short_term_turns: int = 6):
        self.tools_by_name = {t.name: t for t in tools}
        self.llm_with_tools = llm.bind_tools(tools)
        self.system_prompt = system_prompt
        self.banner = banner
        self.use_memory = use_memory
        # SHORT-TERM MEMORY: last N user/assistant turns of this session only.
        self.short_term = deque(maxlen=short_term_turns * 2)

    # ---- long-term memory -------------------------------------------------
    def remember(self, user_input: str) -> list[str]:
        """Extract facts from the message, save them to SQLite and return the new facts."""
        items = extract_memories(user_input)
        results = [(item, MEMORY.save(item.category, item.fact)) for item in items]
        new = [(i, s) for i, s in results if s != "duplicate"]
        if not new:
            print("\n[MEMORY] No new information to save.")
            return []
        print("\n[NEW MEMORIES DETECTED]")
        for item, status in new:
            print(f"[{status.upper()}] {item.fact}")
        return [item.fact for item, _ in new]

    # ---- one conversational turn -----------------------------------------
    def chat(self, user_input: str) -> str:
        new_facts = self.remember(user_input) if self.use_memory else []

        if new_facts and is_pure_statement(user_input):
            # ROUTER: the student only shared information -> memory-write path, no tools.
            print("\n[ROUTER] Personal statement - saved to memory, replying without tools.")
            facts = "\n".join(f"- {fact}" for fact in new_facts)
            answer = llm.invoke([("system", ACKNOWLEDGE_PROMPT.format(facts=facts)),
                                 ("human", user_input)]).content.strip()
        else:
            # WORKING MEMORY: scratchpad for this request only.
            working_memory = {"task": user_input, "observations": []}
            prompt = self.system_prompt() if callable(self.system_prompt) else self.system_prompt
            answer = run_agent(
                user_input,
                llm_with_tools=self.llm_with_tools,
                tools_by_name=self.tools_by_name,
                system_prompt=prompt,
                history=list(self.short_term) if self.use_memory else [],
                trace=working_memory["observations"],
            )
            steps = len(working_memory["observations"])
            if steps:
                print(f"\n[WORKING MEMORY] {steps} tool observation(s) used for this task - cleared.")
            working_memory.clear()

        if self.use_memory:
            self.short_term.extend([HumanMessage(content=user_input), AIMessage(content=answer)])
            print("\n[SHORT-TERM MEMORY] Conversation updated.")
        return answer

    # ---- command line -----------------------------------------------------
    def run_cli(self, queries: list[str] | None = None):
        line = "=" * 40
        print(f"\n{line}")
        for text in self.banner:
            print(f" {text}")
        print(f"{line}\nType 'exit' to quit.\n")

        scripted = queries is not None and len(queries) > 0
        pending = list(queries or [])
        while True:
            if scripted:
                if not pending:
                    break
                user_input = pending.pop(0)
                print(f"You: {user_input}")
            else:
                try:
                    user_input = input("You: ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit", "bye"}:
                break
            print(f"\nAgent: {self.chat(user_input)}\n")
        print("Goodbye!")


def print_memory_table():
    rows = MEMORY.all()
    print(f"\nLONG-TERM SQLITE MEMORY ({DB_PATH.name}) - {len(rows)} row(s)")
    print(f"{'id':>3} | {'category':<10} | {'updated_at':<19} | content")
    print("-" * 80)
    for mem_id, category, content, updated in rows:
        print(f"{mem_id:>3} | {category:<10} | {updated:<19} | {content}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}

    if "--reset-memory" in flags:
        MEMORY.clear()
        print("[MEMORY] Long-term SQLite memory cleared.")
        if not args:
            return
    if "--show-memory" in flags:
        print_memory_table()
        return

    if "--no-memory" in flags:
        agent = StudentMemoryAgent(
            tools=[calculator], system_prompt=NO_MEMORY_SYSTEM_PROMPT, use_memory=False,
            banner=["STUDENT AI AGENT - NO MEMORY (baseline)", f"Model: {MODEL_NAME}"])
    else:
        agent = StudentMemoryAgent(
            tools=[calculator, search_student_memory], system_prompt=PART_B_SYSTEM_PROMPT,
            banner=["INTELLIGENT STUDENT AI AGENT", "SHORT-TERM MEMORY",
                    "LONG-TERM SQLITE MEMORY", "WORKING MEMORY"])
    agent.run_cli(args)


if __name__ == "__main__":
    main()
