"""
Lab 06 - Part A Exercise: Expand the Agent with Multiple Tools
==============================================================

Extends the Part A calculator agent with five more desktop tools:

    Tool                    Lab sheet requirement
    ----------------------  ----------------------------------------------------------
    open_calculator         (from Part A) opens Windows Calculator and types the sum
    get_current_datetime    Date and Time      - retrieves the current date and time
    open_notepad            Notepad            - opens Notepad and writes user-provided text
    search_files            File Search        - searches files by name or extension in a folder
    create_text_file        File Creation      - creates a text file with user-provided content
    get_system_info         System Information - OS, processor and memory information

Run interactively:
    python part_a_exercise_multi_tool_agent.py
Run the 6 test queries from the lab sheet and save the evidence to ../results/:
    python part_a_exercise_multi_tool_agent.py --test
"""

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import psutil
import pyautogui
import pyperclip
from langchain_core.tools import tool

# Re-use the LLM, calculator tool, window-focus helper and agent loop from Part A.
from part_a_calculator_agent import (
    MODEL_NAME,
    focus_window,
    llm,
    open_calculator,
    print_banner,
    run_agent,
)

LAB_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_DIR / "results"
SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", "node_modules", ".venv", "venv", "chroma_db"}


# -----------------------------------------------------------------------------
# Tool 1 - Date and Time
# -----------------------------------------------------------------------------
@tool
def get_current_datetime() -> str:
    """Get the current local date, day of the week and time. Use this for any question
    about today's date, the day, the month, the year or the current time."""
    now = datetime.now().astimezone()
    offset = now.strftime("%z")
    return (f"Today is {now.strftime('%A, %d %B %Y')}. "
            f"The local time is {now.strftime('%H:%M:%S')} (UTC{offset[:3]}:{offset[3:]}).")


# -----------------------------------------------------------------------------
# Tool 2 - Notepad
# -----------------------------------------------------------------------------
@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and type the given text into a new document.
    Use this when the user asks to open Notepad and write/type something."""
    # Open a brand-new, uniquely named file so the text can never be typed into
    # one of the user's existing Notepad tabs.
    notes_dir = Path(tempfile.gettempdir()) / "lab06_agent_notes"
    notes_dir.mkdir(exist_ok=True)
    note_path = notes_dir / f"agent_note_{datetime.now():%Y%m%d_%H%M%S}.txt"
    note_path.touch()

    print("\n[EXECUTING] Opening Windows Notepad...")
    subprocess.Popen(["notepad.exe", str(note_path)])
    window = focus_window(lambda title: title.startswith(note_path.stem), timeout=15)
    if window is None:
        return "ERROR: The new Notepad window could not be focused, so no text was typed."

    pyautogui.hotkey("ctrl", "end")
    if text.isascii():
        pyautogui.write(text, interval=0.04)
    else:  # pyautogui.write() cannot type non-ASCII characters; paste them instead
        pyperclip.copy(text)
        pyautogui.hotkey("ctrl", "v")
    print("[SUCCESS] Text typed into Notepad.")
    return f"Opened Notepad ({note_path.name}) and wrote: {text}"


# -----------------------------------------------------------------------------
# Tool 3 - File Search
# -----------------------------------------------------------------------------
@tool
def search_files(directory: str, extension: str = "", name_contains: str = "") -> str:
    """Search a folder and all its sub-folders for files.
    `directory`: folder path exactly as the user wrote it, e.g. 'D:\\MSC AI'.
    `extension`: file type to find, e.g. 'pdf', 'txt', 'docx' (optional).
    `name_contains`: text that must appear in the file name (optional).
    Give at least one of `extension` or `name_contains`."""
    folder = Path(directory.strip().strip('"'))
    if not folder.is_dir():
        return f"ERROR: The folder '{directory}' does not exist."

    ext = extension.strip().lower().lstrip("*").lstrip(".")
    needle = name_contains.strip().lower()
    if not ext and not needle:
        return "ERROR: Please give a file extension or part of a file name to search for."

    print(f"\n[EXECUTING] Searching '{folder}' for "
          f"{('*.' + ext) if ext else ''}{' containing ' + repr(needle) if needle else ''}...")
    matches = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            lower = name.lower()
            if ext and not lower.endswith("." + ext):
                continue
            if needle and needle not in lower:
                continue
            matches.append(Path(root) / name)

    if not matches:
        return f"No matching files found in {folder}."
    shown = "\n".join(f"- {p}" for p in sorted(matches)[:50])
    more = f"\n... and {len(matches) - 50} more" if len(matches) > 50 else ""
    return f"Found {len(matches)} file(s) in {folder}:\n{shown}{more}"


# -----------------------------------------------------------------------------
# Tool 4 - File Creation
# -----------------------------------------------------------------------------
@tool
def create_text_file(directory: str, filename: str, content: str) -> str:
    """Create a new text file containing the given content.
    `directory`: folder path exactly as the user wrote it, e.g. 'D:\\MSC AI'.
    `filename`: name of the file, e.g. 'test.txt'.
    `content`: the text to write into the file."""
    folder = Path(directory.strip().strip('"'))
    if not folder.is_dir():
        return f"ERROR: The folder '{directory}' does not exist."
    if Path(filename).name != filename or not filename.strip():
        return "ERROR: The filename must be a plain name such as 'test.txt' (no folders)."
    if not Path(filename).suffix:
        filename += ".txt"

    target = folder / filename
    if target.exists():
        return f"ERROR: {target} already exists. It was not overwritten."

    print(f"\n[EXECUTING] Creating file {target}...")
    target.write_text(content, encoding="utf-8")
    return f"Created {target} containing: {content}"


# -----------------------------------------------------------------------------
# Tool 5 - System Information
# -----------------------------------------------------------------------------
def _processor_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or "Unknown processor"


@tool
def get_system_info() -> str:
    """Get this computer's specifications: operating system, processor (CPU),
    number of cores and memory (RAM). Use for questions about computer specs."""
    memory = psutil.virtual_memory()
    gb = 1024 ** 3
    return "\n".join([
        f"Operating system: {platform.system()} {platform.release()} (version {platform.version()}, {platform.machine()})",
        f"Processor: {_processor_name()}",
        f"CPU cores: {psutil.cpu_count(logical=False)} physical / {psutil.cpu_count(logical=True)} logical",
        f"Memory (RAM): {memory.total / gb:.1f} GB total, {memory.available / gb:.1f} GB available "
        f"({memory.percent:.0f}% in use)",
    ])


# -----------------------------------------------------------------------------
# Register all tools with the LLM
# -----------------------------------------------------------------------------
TOOLS = [open_calculator, get_current_datetime, open_notepad, search_files,
         create_text_file, get_system_info]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
llm_with_tools = llm.bind_tools(TOOLS)

SYSTEM_PROMPT = (
    "You are a helpful Windows desktop assistant with these tools:\n"
    "- open_calculator: any arithmetic (never calculate yourself; report the tool's Result).\n"
    "- get_current_datetime: today's date, day or current time.\n"
    "- open_notepad: open Notepad and write text the user gives.\n"
    "- search_files: find files by extension or name inside a folder.\n"
    "- create_text_file: create a text file with given content in a folder.\n"
    "- get_system_info: computer specifications (OS, processor, memory).\n"
    "Rules:\n"
    "1. Call exactly the one tool that matches the request.\n"
    "2. Copy folder paths, file names and text EXACTLY as the user wrote them.\n"
    "3. After the tool returns, answer the user's request directly with the facts in the tool result.\n"
    "4. For greetings or general chat, answer normally without tools."
)


def ask(query: str, trace: list | None = None) -> str:
    return run_agent(query, llm_with_tools=llm_with_tools, tools_by_name=TOOLS_BY_NAME,
                     system_prompt=SYSTEM_PROMPT, trace=trace)


# -----------------------------------------------------------------------------
# Test all the tools (lab sheet table)
# -----------------------------------------------------------------------------
# The lab sheet uses D:\MSC AI. This machine has no D: drive, so the Lab 06 folder
# is used as the equivalent course folder for queries 4 and 5.
TEST_DIR = LAB_DIR


def _test_cases():
    today = datetime.now().strftime("%d %B %Y")
    test_file = TEST_DIR / "test.txt"
    return [
        ("Calculate 25 × 4", "open_calculator",
         lambda r: "Result = 100" in r),
        ("What is the date today?", "get_current_datetime",
         lambda r: today in r),
        ("Open Notepad and write Hello Students", "open_notepad",
         lambda r: r.startswith("Opened Notepad") and "Hello Students" in r),
        (f"Find all PDF files in {TEST_DIR}", "search_files",
         lambda r: "Lab sheet 6.pdf" in r),
        (f"Create a file called test.txt in {TEST_DIR} with Hello World", "create_text_file",
         lambda r: test_file.exists() and test_file.read_text(encoding="utf-8").strip() == "Hello World"),
        ("Show my computer specifications", "get_system_info",
         lambda r: "Processor:" in r and "Memory (RAM):" in r),
    ]


def _cell(text: str, limit: int = 300) -> str:
    text = str(text).replace("|", "\\|").replace("\r", "")
    text = text if len(text) <= limit else text[:limit] + "..."
    return text.replace("\n", "<br>")


def run_tests():
    print_banner(["MULTI-TOOL AGENT - LAB SHEET TEST QUERIES", f"Model: {MODEL_NAME}",
                  f"Test folder (stands in for D:\\MSC AI): {TEST_DIR}"])

    # Remove test.txt left by an earlier test run (only if it is our own Hello World file).
    old = TEST_DIR / "test.txt"
    if old.exists() and old.read_text(encoding="utf-8").strip() == "Hello World":
        old.unlink()

    rows = []
    for number, (query, expected_tool, check) in enumerate(_test_cases(), start=1):
        print(f"\n{'-' * 70}\nTest {number}\nYou: {query}")
        trace = []
        start = time.perf_counter()
        answer = ask(query, trace=trace)
        latency = time.perf_counter() - start
        print(f"\nAgent: {answer}")

        first = trace[0] if trace else {"tool": "(none)", "args": {}, "result": ""}
        passed = first["tool"] == expected_tool and check(first["result"])
        rows.append({
            "no": number, "query": query, "expected_tool": expected_tool,
            "selected_tool": first["tool"], "arguments": first["args"],
            "tool_result": first["result"], "agent_answer": answer,
            "latency_sec": round(latency, 2), "passed": passed,
        })
        time.sleep(1)

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "part_a_exercise_tool_tests.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Part A Exercise - Multi-Tool Agent Test Results",
        "",
        f"- Model: `{MODEL_NAME}` (Ollama, temperature 0)",
        f"- Run at: {datetime.now():%Y-%m-%d %H:%M}",
        f"- `D:\\MSC AI` from the lab sheet was replaced by `{TEST_DIR}` (no D: drive on this machine).",
        f"- Passed: **{sum(r['passed'] for r in rows)}/{len(rows)}**",
        "",
        "| No. | User query | Expected tool | Selected tool | Arguments | Tool result | Agent answer | Time (s) | Pass |",
        "|---|---|---|---|---|---|---|---:|:---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['no']} | {_cell(r['query'])} | `{r['expected_tool']}` | `{r['selected_tool']}` | "
            f"{_cell(r['arguments'])} | {_cell(r['tool_result'])} | {_cell(r['agent_answer'])} | "
            f"{r['latency_sec']} | {'PASS' if r['passed'] else 'FAIL'} |"
        )
    (RESULTS_DIR / "part_a_exercise_tool_tests.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{'=' * 70}\nPassed {sum(r['passed'] for r in rows)}/{len(rows)} "
          f"- saved results/part_a_exercise_tool_tests.md and .json")


def main():
    if "--test" in sys.argv:
        run_tests()
        return

    print_banner(["MULTI-TOOL DESKTOP AI AGENT", f"Model: {MODEL_NAME} (Ollama)",
                  "Tools: " + ", ".join(TOOLS_BY_NAME)])
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit", "bye"}:
            break
        print(f"\nAgent: {ask(query)}\n")
    print("Goodbye!")


if __name__ == "__main__":
    main()
