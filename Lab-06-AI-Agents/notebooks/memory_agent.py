"""
Lab 06 - Part B: Give your AI Agent Memory

The agent has three kinds of memory:
  - Short-term memory : the conversation in this session (lost when the program closes)
  - Long-term memory  : facts about the user, saved in SQLite (kept between runs)
  - Working memory    : the messages, tool calls and tool results for the current
                        question only (cleared after every answer)

The agent has two tools:
  - calculator            : performs mathematical calculations
  - search_student_memory : retrieves previously stored user information

Install: pip install langchain langchain-ollama      (sqlite3 is part of Python)
Run:     python memory_agent.py               -> agent WITH memory
         python memory_agent.py --no-memory   -> same agent WITHOUT memory (for comparison)
"""

# ------------------------------------------------------------
# Import all the libraries
# ------------------------------------------------------------
import ast
import operator
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langchain_ollama import ChatOllama

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------
USE_MEMORY = "--no-memory" not in sys.argv

# Long-term memory file: Lab-06-AI-Agents/memory/agent_memory.db
# (this folder is in .gitignore, so personal facts are never uploaded to GitHub)
MEMORY_DB = Path(__file__).resolve().parent.parent / "memory" / "agent_memory.db"

SHORT_TERM_LIMIT = 20  # keep the last 20 messages (10 questions and answers)

# ------------------------------------------------------------
# Initialize LLM
# ------------------------------------------------------------
llm = ChatOllama(model="llama3.2:3b", temperature=0)


# ------------------------------------------------------------
# Long-term memory (SQLite)
# ------------------------------------------------------------
def open_memory():
    """Open the SQLite database. The table is created the first time."""
    MEMORY_DB.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(MEMORY_DB)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS memories (
               id          INTEGER PRIMARY KEY AUTOINCREMENT,
               category    TEXT NOT NULL,
               information TEXT NOT NULL,
               saved_at    TEXT NOT NULL
           )"""
    )
    return connection


# The user has only one name, age, course, ... so a new value REPLACES the old one.
# Other facts (things the user likes) are ADDED to the list.
SINGLE_VALUE = {"name", "age", "course", "university", "location", "hometown"}


def save_memory(category, information):
    """Save one fact in SQLite and say what happened."""
    connection = open_memory()
    saved = connection.execute(
        "SELECT id, information FROM memories WHERE category = ? ORDER BY id", (category,)
    ).fetchall()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    if any(old.lower() == information.lower() for _, old in saved):
        status = f"Already saved: {information}"
    elif saved and category in SINGLE_VALUE:
        old_id, old_information = saved[-1]
        connection.execute(
            "UPDATE memories SET information = ?, saved_at = ? WHERE id = ?",
            (information, now, old_id),
        )
        status = f"Updated in SQLite: {information} (was: {old_information})"
    else:
        connection.execute(
            "INSERT INTO memories (category, information, saved_at) VALUES (?, ?, ?)",
            (category, information, now),
        )
        status = f"Saved to SQLite: {information}"

    connection.commit()
    connection.close()
    return status


# Patterns for useful facts the user tells the agent: (category, pattern, sentence to save)
# (?i) = ignore upper/lower case. The "I am <Name>" pattern needs a capital letter,
# so that "I am tired" is not saved as a name.
FACT_PATTERNS = [
    ("name", r"(?i)\b(?:my name is|call me)\s+([a-z]+)", "The user's name is {}."),
    ("name", r"(?i:\b(?:i am|i'm|im)\s+)([A-Z][a-z]+)\b", "The user's name is {}."),
    ("age", r"(?i)\b(?:i am|i'm|im)\s+(\d{1,3})\s+years?\s+old\b", "The user is {} years old."),
    ("university", r"(?i)\bi(?:\s+am|'m|m)?\s+(?:study|studying)\b[^,.!?]*?\bat\s+([^,.!?]+)", "The user studies at {}."),
    ("course", r"(?i)\bi(?:\s+am|'m|m)?\s+(?:study|studying)\s+(?!at\b|for\b|hard\b)(.+?)(?=\s+at\s|[,.!?]|$)", "The user is studying {}."),
    ("location", r"(?i)\bi live in\s+([^,.!?]+)", "The user lives in {}."),
    ("hometown", r"(?i)\b(?:i am|i'm|im|i come) from\s+([^,.!?]+)", "The user is from {}."),
    ("likes", r"(?i)\bi (?:like|love|enjoy)\s+([^,.!?]+)", "The user likes {}."),
]

# Capitalised words after "I am" that are not names (for example "I am Happy")
NOT_NAMES = {"a", "an", "the", "not", "so", "very", "just", "also", "really", "still",
             "fine", "good", "great", "okay", "ok", "well", "happy", "sad", "sorry", "sure",
             "ready", "done", "here", "back", "new", "glad", "tired", "busy", "free", "from"}

QUESTION_WORDS = {"what", "whats", "what's", "who", "where", "when", "why", "how", "which",
                  "do", "does", "did", "is", "are", "am", "can", "could", "would", "will",
                  "should", "have", "has"}


def remember_facts(text):
    """Find useful facts in the user's message and save them in long-term memory."""
    results = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        words = sentence.lower().split()
        # Questions ("Do I like pizza?") are not facts, so skip them
        if sentence.endswith("?") or (words and words[0] in QUESTION_WORDS):
            continue

        for category, pattern, template in FACT_PATTERNS:
            match = re.search(pattern, sentence)
            if not match:
                continue
            value = match.group(1).strip()
            if category == "name":
                if value.lower() in NOT_NAMES or value.lower().endswith("ing"):
                    continue
                value = value[0].upper() + value[1:]
            results.append(save_memory(category, template.format(value)))

    return " | ".join(results) if results else "No new information to save."


# ------------------------------------------------------------
# Tool 1 - Calculator
# ------------------------------------------------------------
OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def evaluate(node):
    """Work out a maths expression. Only numbers and + - * / // % ** are allowed,
    so (unlike eval) it can never run other Python code."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = evaluate(node.left), evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("the power is too large")
        return OPERATORS[type(node.op)](left, right)
    raise ValueError("only numbers and + - * / % ** ( ) are allowed")


@tool
def calculator(expression: str) -> str:
    """Perform a mathematical calculation and return the answer.
    Use this tool whenever the user asks to calculate something.
    Supports + - * / % ** and brackets. Example expression: (25*4)+10"""
    expression = expression.replace("×", "*").replace("÷", "/").replace("^", "**")
    expression = re.sub(r"(?<=[\d)\s])[xX](?=[\s\d(])", "*", expression)  # 25 x 4 -> 25 * 4
    # Percentages: "15% of 2000" or "15%*2000" -> (15/100)*2000. A % between two numbers ("10 % 3") is the remainder.
    expression = re.sub(r"(?i)(\d+(?:\.\d+)?)\s*%\s*of\b\s*", r"(\1/100)*", expression)
    expression = re.sub(r"(\d+(?:\.\d+)?)\s*%(?=\s*(?:[*/)]|$))", r"(\1/100)", expression)
    try:
        answer = evaluate(ast.parse(expression.strip(), mode="eval").body)
    except ZeroDivisionError:
        return "Error: division by zero."
    except SyntaxError:
        return f"Error: '{expression}' is not a valid calculation."
    except ValueError as error:
        return f"Error: '{expression}' is not a valid calculation: {error}."

    if isinstance(answer, float):
        answer = round(answer, 10)
        if answer.is_integer():
            answer = int(answer)
    return f"{expression.strip()} = {answer}"


# ------------------------------------------------------------
# Tool 2 - Memory Search
# ------------------------------------------------------------
# Words that do not help to find a memory
STOP_WORDS = {"what", "whats", "is", "are", "am", "was", "my", "me", "i", "im", "do", "does",
              "did", "you", "your", "know", "remember", "about", "tell", "the", "a", "an", "of",
              "to", "and", "hi", "hello", "hey", "please", "can", "could", "user", "s",
              "information", "info", "anything", "everything", "all", "details", "saved",
              "stored", "memory", "memories", "search", "find", "for", "in", "on", "it", "that",
              "this", "have", "has", "student"}

# Question words that point to a memory category ("How old am I?" -> age)
CATEGORY_WORDS = {
    "name": {"name", "called", "who"},
    "age": {"age", "old", "born", "birthday"},
    "course": {"study", "studying", "course", "degree", "subject", "programme", "program", "major"},
    "university": {"study", "university", "uni", "campus", "college", "school"},
    "location": {"live", "city", "location", "where"},
    "hometown": {"from", "hometown", "country", "where"},
    "likes": {"like", "likes", "love", "enjoy", "hobby", "hobbies", "favourite", "favorite"},
}


@tool
def search_student_memory(query: str) -> str:
    """Search the long-term memory for information the user shared before,
    such as their name, age, course, university, where they live, where they are from or what they like.
    Use this tool when the user asks about themselves or asks what you remember.
    Example queries: 'name', 'course', or 'all' to get everything saved about the user."""
    connection = open_memory()
    rows = connection.execute("SELECT category, information FROM memories ORDER BY id").fetchall()
    connection.close()

    keywords = {word for word in re.findall(r"[a-z0-9]+", query.lower()) if word not in STOP_WORDS}
    categories = {name for name, words in CATEGORY_WORDS.items() if keywords & words}

    # No useful keywords (for example "What do you know about me?") -> return everything
    if keywords:
        rows = [
            row for row in rows
            if row[0] in categories or keywords & set(re.findall(r"[a-z0-9]+", row[1].lower()))
        ]
    # The "do not know" instruction is only given when nothing was found. (When it was in
    # the system prompt, the small LLM often said "I don't know" even after finding the fact.)
    if not rows:
        return "No matching memories found. Tell the user you do not know this. Never guess."
    facts = "\n".join(f"- {information}" for _, information in rows)
    return f"Found these facts about the user. Use all of them in your answer:\n{facts}"


# ------------------------------------------------------------
# Register the tools with the LLM
# ------------------------------------------------------------
tools = [calculator, search_student_memory] if USE_MEMORY else [calculator]
tools_by_name = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

if USE_MEMORY:
    SYSTEM_PROMPT = """You are an intelligent student AI agent with memory.
Tools:
- calculator: use it to calculate anything. Never calculate the answer yourself.
- search_student_memory: use it when the user asks about themselves or asks what you remember.
Facts the user tells you are saved automatically, so when the user tells you something about themselves, just reply in a friendly way.
The earlier messages are this conversation so far. Use them for follow-up questions such as "add 10 to that".
If a tool result starts with "Error", tell the user the action failed and why."""
else:
    SYSTEM_PROMPT = """You are a helpful student AI agent.
Use the calculator tool to calculate anything (never calculate the answer yourself).
For messages that are not maths, reply without using a tool.
If a tool result starts with "Error", tell the user the action failed and why."""


# ------------------------------------------------------------
# Short-term memory (this session's conversation)
# ------------------------------------------------------------
short_term_memory = []


# ------------------------------------------------------------
# Agent execution loop
# ------------------------------------------------------------
def run_agent(question):
    # 1. Long-term memory: save any new facts the user told us
    if USE_MEMORY:
        print(f"\n[MEMORY] {remember_facts(question)}")

    # 2. Working memory: everything the agent needs for THIS question
    #    (system prompt + conversation so far + question + tool calls and results)
    history = short_term_memory if USE_MEMORY else []
    working_memory = [SystemMessage(content=SYSTEM_PROMPT), *history, HumanMessage(content=question)]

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
            print(f"[TOOL RESULT] {result}")
            working_memory.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

    # 3. Short-term memory: keep the question and the answer for the next questions.
    #    The working memory (tool calls and results) is thrown away.
    if USE_MEMORY:
        short_term_memory.extend([HumanMessage(content=question), AIMessage(content=answer)])
        del short_term_memory[:-SHORT_TERM_LIMIT]
        print(f"\n[SHORT-TERM MEMORY] Conversation updated ({len(short_term_memory)} messages).")

    return answer


# ------------------------------------------------------------
# Run and test
# ------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 40)
    if USE_MEMORY:
        print("INTELLIGENT STUDENT AI AGENT")
        print("SHORT-TERM MEMORY")
        print("LONG-TERM SQLITE MEMORY")
        print("WORKING MEMORY")
    else:
        print("STUDENT AI AGENT - NO MEMORY")
    print("=" * 40)
    if USE_MEMORY:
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
