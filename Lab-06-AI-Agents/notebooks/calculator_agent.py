"""
Lab 06 - Part A: Building a Calculator Agent

Step 1: Check the model is available (PowerShell)
        ollama list                -> llama3.2:3b must be in the list
Step 2: Install libraries
        pip install langchain langchain-ollama pyautogui pygetwindow

Run:    python calculator_agent.py
"""

# ------------------------------------------------------------
# Step 3: Import all the libraries
# ------------------------------------------------------------
import subprocess
import time

import pyautogui
import pygetwindow as gw
from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langchain_ollama import ChatOllama

# ------------------------------------------------------------
# Step 4: Initialize LLM
# ------------------------------------------------------------
llm = ChatOllama(model="llama3.2:3b", temperature=0)


# ------------------------------------------------------------
# Step 5: Create tool for calculators
# ------------------------------------------------------------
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


# ------------------------------------------------------------
# Step 6: Register tool with LLM
# ------------------------------------------------------------
tools = [open_calculator]
tools_by_name = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)


# ------------------------------------------------------------
# Step 7: Implement the Agent execution loop
# ------------------------------------------------------------
def run_agent(question):
    messages = [
        SystemMessage(content="""You are a helpful assistant.
When the user asks you to calculate anything, you MUST call the open_calculator tool.
Never calculate the answer yourself.
Pass the complete expression to the tool.
If the tool result starts with "Error", tell the user the calculation failed and why."""),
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
# Step 8: Run and test
# ------------------------------------------------------------
if __name__ == "__main__":
    print("CALCULATOR AI AGENT")
    print("Type 'exit' to close the program.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "exit":
            break
        if not question:  # ignore empty input
            continue

        answer = run_agent(question)
        print(f"\nAgent: {answer}")
