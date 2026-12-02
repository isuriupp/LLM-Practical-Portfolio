"""
Lab 06 - Part A: Building a Calculator Agent
============================================

A tool-using AI agent: a local LLM (llama3.2:3b via Ollama) decides when to call
the `open_calculator` tool, which opens Windows Calculator and types the
expression automatically with pyautogui.

Lab sheet steps covered in this file:
    1. Check the model is available        -> `ollama list` (see README)
    2. Install libraries                    -> pip install langchain langchain-ollama pyautogui pygetwindow
    3. Import all the libraries             -> section "STEP 3"
    4. Initialize LLM                       -> section "STEP 4"
    5. Create tool for calculators          -> section "STEP 5"
    6. Register tool with LLM               -> section "STEP 6"
    7. Implement the Agent execution loop   -> section "STEP 7"
    8. Run and test                         -> section "STEP 8"

Run interactively:
    python part_a_calculator_agent.py
Run one or more queries and exit:
    python part_a_calculator_agent.py "perform 7*4" "what is 25 x 4"
"""

# =============================================================================
# STEP 3 - Import all the libraries
# =============================================================================
import ast
import json
import operator
import os
import subprocess
import sys
import time

# Talk to the local Ollama server directly (bypass any system proxy).
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

import pyautogui
import pygetwindow as gw
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

pyautogui.FAILSAFE = True  # Move the mouse to a screen corner to abort automation.

# =============================================================================
# STEP 4 - Initialize LLM
# =============================================================================
MODEL_NAME = "llama3.2:3b"
llm = ChatOllama(model=MODEL_NAME, temperature=0)

# =============================================================================
# STEP 5 - Create tool for calculators
# =============================================================================
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def normalize_expression(expression: str) -> str:
    """Convert human-style maths symbols into a Python arithmetic expression."""
    expr = str(expression).strip().rstrip("=").strip()
    replacements = {"×": "*", "x": "*", "X": "*", "÷": "/", "^": "**", "−": "-", ",": ""}
    for old, new in replacements.items():
        expr = expr.replace(old, new)
    return expr


def safe_calculate(expression: str) -> float:
    """Evaluate + - * / ** and brackets safely (no eval(), no names, no function calls)."""

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large.")
            return _OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](_eval(node.operand))
        raise ValueError("Only numbers and + - * / ^ ( ) are allowed.")

    return _eval(ast.parse(normalize_expression(expression), mode="eval"))


def format_number(value: float) -> str:
    """Show 28.0 as 28 and trim floating point noise."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return f"{value:.10g}"


def focus_window(title_matches, timeout: float = 10.0):
    """
    Wait for a window whose title satisfies `title_matches`, bring it to the
    front and confirm it is really the active window before returning it.
    Returns None if the window could not be focused (so we never type into
    the wrong application).
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        candidates = [w for w in gw.getAllWindows() if w.title and title_matches(w.title)]
        if candidates:
            window = candidates[0]
            try:
                if window.isMinimized:
                    window.restore()
                window.activate()
            except gw.PyGetWindowException:
                # Windows sometimes reports a harmless error code 0 or blocks
                # SetForegroundWindow; a minimise/restore usually brings it forward.
                try:
                    window.minimize()
                    window.restore()
                except gw.PyGetWindowException:
                    pass
            time.sleep(0.6)
            active = gw.getActiveWindow()
            if active is not None and active.title and title_matches(active.title):
                return window
        time.sleep(0.5)
    return None


def _is_calculator(title: str) -> bool:
    return title.strip() == "Calculator"


@tool
def open_calculator(expression: str) -> str:
    """Open the Windows Calculator app and automatically type and evaluate a maths
    expression. Use this for ANY arithmetic request (add, subtract, multiply,
    divide, powers). `expression` must be a plain arithmetic expression such as
    '7*4', '25*4' or '(120+30)/5'."""
    try:
        result = safe_calculate(expression)
    except (ValueError, SyntaxError, ZeroDivisionError) as exc:
        return f"ERROR: Could not calculate '{expression}': {exc}"

    calc_expr = normalize_expression(expression).replace("**", "^")

    print("\n[EXECUTING] Opening Windows Calculator...")
    if not any(_is_calculator(w.title) for w in gw.getAllWindows()):
        subprocess.Popen(["calc.exe"])

    window = focus_window(_is_calculator)
    if window is None:
        return (f"ERROR: Calculator window could not be focused, so nothing was typed. "
                f"The computed result of {calc_expr} is {format_number(result)}.")

    pyautogui.hotkey("alt", "2")      # Scientific mode: respects operator precedence and brackets
    time.sleep(0.4)
    pyautogui.press("esc")            # Clear any previous calculation
    pyautogui.write(calc_expr, interval=0.06)
    pyautogui.press("enter")
    time.sleep(0.5)
    print("[SUCCESS] Expression entered into Calculator.")

    return f"Entered {calc_expr} into Windows Calculator. Result = {format_number(result)}"


# =============================================================================
# STEP 6 - Register tool with LLM
# =============================================================================
TOOLS = [open_calculator]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
llm_with_tools = llm.bind_tools(TOOLS)

SYSTEM_PROMPT = (
    "You are a helpful Windows desktop assistant that can control the Windows Calculator.\n"
    "Rules:\n"
    "1. When the user asks you to calculate, perform, compute, add, subtract, multiply or divide "
    "anything, you MUST call the open_calculator tool with the arithmetic expression.\n"
    "2. Never calculate the answer yourself. Use the Result value returned by the tool.\n"
    "3. After the tool returns, reply in one short sentence, e.g. 'The result of the calculation is: 28'.\n"
    "4. For greetings or non-maths questions, answer normally without calling a tool."
)


# =============================================================================
# STEP 7 - Implement the Agent execution loop
# =============================================================================
def execute_tool_call(tool_call: dict, tools_by_name: dict) -> str:
    """Run one tool call requested by the LLM and return its output as text."""
    selected = tools_by_name.get(tool_call["name"])
    if selected is None:
        return f"ERROR: Unknown tool '{tool_call['name']}'. Available: {', '.join(tools_by_name)}"
    try:
        return str(selected.invoke(tool_call["args"]))
    except Exception as exc:  # bad arguments from the LLM, OS errors, etc.
        return f"ERROR: {type(exc).__name__}: {exc}"


def looks_like_leaked_tool_call(text: str) -> bool:
    """Small models sometimes write a made-up function call as plain text, e.g.
    {"name": "greeting", "parameters": {...}}, instead of answering the user."""
    text = text.strip()
    if not (text.startswith("{") and text.endswith("}")):
        return False
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return '"name"' in text and ('"parameters"' in text or '"arguments"' in text)
    return isinstance(data, dict) and "name" in data and ("parameters" in data or "arguments" in data)


PLAIN_REPLY_NOTE = ("Reply to the user now in plain, natural language. "
                    "Do not output JSON and do not call any function.")


def run_agent(user_query: str, llm_with_tools=llm_with_tools, tools_by_name=TOOLS_BY_NAME,
              system_prompt: str = SYSTEM_PROMPT, history=None, max_steps: int = 5,
              trace: list | None = None) -> str:
    """
    ReAct-style agent loop:
      1. Send the conversation + tool schemas to the LLM.
      2. If the LLM requests tool calls, execute them and feed the results back.
      3. Repeat until the LLM answers without a tool call (or max_steps is reached).
    `trace` (optional) collects every tool call for testing/evidence.
    """
    messages = [SystemMessage(content=system_prompt), *(history or []), HumanMessage(content=user_query)]

    for _ in range(max_steps):
        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)

        if not ai_message.tool_calls:
            answer = ai_message.content.strip()
            if looks_like_leaked_tool_call(answer):
                # Guard: regenerate with the plain LLM (no tools bound) and ask for natural language.
                retry = llm.invoke([SystemMessage(content=f"{system_prompt}\n\n{PLAIN_REPLY_NOTE}"),
                                    *messages[1:-1]])
                answer = retry.content.strip()
            return answer

        for tool_call in ai_message.tool_calls:
            print(f"\n[TOOL SELECTED] {tool_call['name']}")
            print(f"[TOOL ARGUMENTS] {tool_call['args']}")
            result = execute_tool_call(tool_call, tools_by_name)
            print(f"[TOOL RESULT] {result}")
            if trace is not None:
                trace.append({"tool": tool_call["name"], "args": tool_call["args"], "result": result})
            messages.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))

    return "I stopped after reaching the maximum number of tool steps."


# =============================================================================
# STEP 8 - Run and test
# =============================================================================
def print_banner(title_lines):
    line = "=" * 40
    print(f"\n{line}")
    for text in title_lines:
        print(f" {text}")
    print(f"{line}\nType 'exit' to quit.\n")


def main():
    print_banner(["CALCULATOR AI AGENT", f"Model: {MODEL_NAME} (Ollama)", "Tool : open_calculator"])

    queries = sys.argv[1:]
    if queries:  # non-interactive mode: run each query from the command line
        for query in queries:
            print(f"You: {query}")
            print(f"\nAgent: {run_agent(query)}\n")
        return

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit", "bye"}:
            break
        print(f"\nAgent: {run_agent(query)}\n")
    print("Goodbye!")


if __name__ == "__main__":
    main()
