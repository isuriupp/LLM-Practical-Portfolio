"""
Lab 06 - Part A Exercise: Expand with Multiple Tools

Tools: Calculator, Date and Time, Notepad, File Search, File Creation, System Information

Install: pip install langchain langchain-ollama pyautogui pygetwindow psutil
Run:     python multi_tool_agent.py
"""

# ------------------------------------------------------------
# Import all the libraries
# ------------------------------------------------------------
import datetime
import platform
import subprocess
import time
from pathlib import Path

import psutil
import pyautogui
import pygetwindow as gw
from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langchain_ollama import ChatOllama

# ------------------------------------------------------------
# Initialize LLM
# ------------------------------------------------------------
llm = ChatOllama(model="llama3.2:3b", temperature=0)


# ------------------------------------------------------------
# Exercise Step 1: Add multiple tools
# ------------------------------------------------------------

# Tool 1 - Calculator (from Part A)
@tool
def open_calculator(expression: str) -> str:
    """Open Windows Calculator and enter a mathematical expression.
    Use this tool whenever the user asks to calculate something.
    Example expression: 7*4"""
    expression = expression.replace("x", "*").replace(" ", "")

    # Only numbers and + - * / ( ) are allowed, so eval() is safe here
    if "**" in expression or not set(expression) <= set("0123456789+-*/()."):
        return f"Error: '{expression}' is not a valid calculation."
    answer = eval(expression)

    print("\n[EXECUTING] Opening Windows Calculator...")
    subprocess.Popen("calc.exe")
    time.sleep(2)  # wait for Calculator to open

    # Only type if Calculator is the active window (never type into another app)
    window = gw.getActiveWindow()
    if window is None or window.title != "Calculator":
        return f"Could not focus Calculator, so nothing was typed. The answer is {answer}."

    pyautogui.write(expression, interval=0.1)
    pyautogui.press("enter")
    print("[SUCCESS] Expression entered into Calculator.")
    return f"Entered {expression} into Windows Calculator. The answer is {answer}."


# Tool 2 - Date and Time
@tool
def get_date_time() -> str:
    """Get the current date and time.
    Use this tool when the user asks for today's date, the day or the time."""
    print("\n[EXECUTING] Getting the current date and time...")
    return datetime.datetime.now().strftime("Date: %A, %d %B %Y | Time: %I:%M %p")


# Tool 3 - Notepad
@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and write the given text in it."""
    print("\n[EXECUTING] Opening Notepad...")
    subprocess.Popen("notepad.exe")
    time.sleep(2)  # wait for Notepad to open

    # Windows 11 Notepad may reopen your old tabs, so open a new blank tab first
    window = gw.getActiveWindow()
    if window is not None and window.title.endswith("Notepad") and not window.title.startswith("Untitled"):
        pyautogui.hotkey("ctrl", "n")
        time.sleep(1)
        window = gw.getActiveWindow()

    # Only type into a new, empty Notepad page (never into another app or file)
    if window is None or window.title != "Untitled - Notepad":
        return "Error: could not open a new Notepad page, so nothing was typed."

    pyautogui.write(text, interval=0.1)
    print("[SUCCESS] Text written in Notepad.")
    return f"Opened Notepad and wrote: {text}"


# Tool 4 - File Search
@tool
def search_files(directory: str, file_type: str) -> str:
    """Search a folder (and its sub-folders) for files by name or extension.
    Example: directory='D:\\MSC AI', file_type='pdf'"""
    print(f"\n[EXECUTING] Searching for '{file_type}' files in {directory}...")
    folder = Path(directory)
    if not folder.is_dir():
        return f"Error: the folder {directory} does not exist."

    pattern = file_type if "*" in file_type else f"*{file_type}*"
    files = [str(f) for f in folder.rglob(pattern) if f.is_file()]
    if not files:
        return f"No '{file_type}' files found in {directory}"
    return f"Found {len(files)} file(s):\n" + "\n".join(files)


# Tool 5 - File Creation
@tool
def create_file(directory: str, file_name: str, content: str) -> str:
    """Create a text file with the given content inside a folder.
    Example: directory='D:\\MSC AI', file_name='test.txt', content='Hello World'"""
    print(f"\n[EXECUTING] Creating {file_name} in {directory}...")
    path = Path(directory) / file_name
    if path.exists():
        return f"Error: {path} already exists, so it was NOT created again."

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    print("[SUCCESS] File created.")
    return f"Created {path} with the content: {content}"


# Tool 6 - System Information
@tool
def get_system_info() -> str:
    """Get the computer specifications: operating system, processor and memory (RAM)."""
    print("\n[EXECUTING] Reading system information...")
    memory = psutil.virtual_memory()
    return (
        f"Operating system: {platform.system()} {platform.release()} (version {platform.version()})\n"
        f"Processor: {platform.processor()}\n"
        f"CPU cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count()} logical\n"
        f"Total memory: {memory.total / 1024 ** 3:.1f} GB\n"
        f"Available memory: {memory.available / 1024 ** 3:.1f} GB"
    )


# ------------------------------------------------------------
# Register all the tools with the LLM
# ------------------------------------------------------------
tools = [open_calculator, get_date_time, open_notepad, search_files, create_file, get_system_info]
tools_by_name = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)


# ------------------------------------------------------------
# Agent execution loop (same as Part A, with a new system prompt)
# ------------------------------------------------------------
def run_agent(question):
    messages = [
        SystemMessage(content="""You are a helpful Windows desktop assistant.
Use the right tool for each request:
- open_calculator: to calculate anything (never calculate the answer yourself)
- get_date_time: for today's date or the current time
- open_notepad: to open Notepad and write text
- search_files: to find files in a folder
- create_file: to create a text file with some content
- get_system_info: for the computer specifications
Copy folder paths, file names and text exactly as the user wrote them.
Never correct the spelling of a folder path, even if a word looks misspelled.
After the tool runs, answer using the tool result.
If the tool result starts with "Error", tell the user the action failed and why. Never say it worked."""),
        HumanMessage(content=question),
    ]

    for _ in range(5):  # at most 5 rounds, so the agent can never loop forever
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        # No tool call -> the LLM has written its final answer
        if not response.tool_calls:
            return response.content

        # Run every tool the LLM asked for and give the result back to it
        for tool_call in response.tool_calls:
            print(f"\n[TOOL SELECTED] {tool_call['name']}")
            print(f"[TOOL ARGUMENTS] {tool_call['args']}")
            try:
                result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
            except Exception as error:
                result = f"Error: {error}"
            print(f"[TOOL RESULT] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

    return "Sorry, I could not finish this request."


# ------------------------------------------------------------
# Exercise Step 2: Test all the tools
#   1. Calculate 25 x 4
#   2. What is the date today?
#   3. Open Notepad and write Hello Students
#   4. Find all PDF files in D:\MSC AI
#   5. Create a file called test.txt in D:\MSC AI with Hello World
#   6. Show my computer specifications
# ------------------------------------------------------------
if __name__ == "__main__":
    print("MULTI-TOOL AI AGENT")
    print("Type 'exit' to close the program.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "exit":
            break
        if not question:  # ignore empty input
            continue

        answer = run_agent(question)
        print(f"\nAgent: {answer}")
