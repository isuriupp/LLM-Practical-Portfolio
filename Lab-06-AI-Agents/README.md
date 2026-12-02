# Lab 06 - AI Agents

## 1. Project Overview

This laboratory explores how to build AI agents using Python, LangChain and a local Large Language Model (LLM) served by Ollama.

An AI agent is an LLM that can use **tools**. The LLM reads the user's request, decides which tool to call and with which arguments, the program runs the tool, and the result is given back to the LLM so it can answer the user.

Part A builds a calculator agent that opens Windows Calculator and types the calculation automatically, and then extends it into a multi-tool agent with six tools.

## 2. Part A - Calculator and Multi-Tool AI Agents

### 2.1 Calculator Agent

File: [notebooks/calculator_agent.py](./notebooks/calculator_agent.py)

The calculator agent was built by following the steps in the lab sheet:

| Step | Lab sheet instruction | What was done |
|---|---|---|
| 1 | Check the model is available | `ollama list` shows `llama3.2:3b` |
| 2 | Install libraries | `pip install langchain langchain-ollama pyautogui pygetwindow` |
| 3 | Import all the libraries | LangChain messages and `@tool`, `ChatOllama`, `pyautogui`, `pygetwindow` |
| 4 | Initialize LLM | `ChatOllama(model="llama3.2:3b", temperature=0)` |
| 5 | Create tool for calculators | `open_calculator(expression)` opens `calc.exe` and types the expression with `pyautogui` |
| 6 | Register tool with LLM | `llm.bind_tools([open_calculator])` |
| 7 | Implement the Agent execution loop | `run_agent(question)`: LLM chooses a tool → tool runs → result goes back to the LLM → final answer |
| 8 | Run and test | Interactive chat in the terminal (`You:` / `Agent:`) |

**Features:**

- Accepts calculation requests in natural language (for example "perform 7*4" or "Calculate 25 x 4").
- Opens Windows Calculator and enters the expression automatically.
- The answer comes from the tool, not from the LLM doing the maths itself.
- Prints each stage of the agent: `[TOOL SELECTED]`, `[TOOL ARGUMENTS]`, `[EXECUTING]`, `[SUCCESS]` and `[TOOL RESULT]`.
- Only types when the Calculator window is active, so the keystrokes cannot go into another program.

### 2.2 Multi-Tool AI Agent

File: [notebooks/multi_tool_agent.py](./notebooks/multi_tool_agent.py)

The multi-tool agent keeps the same agent loop and adds five more tools. The LLM picks the right tool for each request.

**Available tools:**

| Tool | Function name | Functionality |
|---|---|---|
| Calculator | `open_calculator` | Opens Windows Calculator and performs the calculation. |
| Date and Time | `get_date_time` | Retrieves the current date and time. |
| Notepad | `open_notepad` | Opens Windows Notepad and writes the user's text in a new page. |
| File Search | `search_files` | Searches a folder and its sub-folders for files by name or extension. |
| File Creation | `create_file` | Creates a text file with the user's content (does not overwrite existing files). |
| System Information | `get_system_info` | Retrieves the operating system, processor, CPU cores and memory. |

## 3. Technologies Used

| Component | Technology |
|---|---|
| Programming language | Python |
| AI agent framework | LangChain |
| Language model | Ollama - `llama3.2:3b` |
| Desktop automation | PyAutoGUI, PyGetWindow |
| System information | psutil, platform |

## 4. Project Structure

```text
Lab-06-AI-Agents/
├── README.md
├── data/
│   └── Handbook.pdf                  # PDF found by the File Search test
├── notebooks/
│   ├── calculator_agent.py           # Part A - Calculator Agent
│   ├── multi_tool_agent.py           # Part A - Exercise: Multi-Tool Agent
│   └── requirements.txt
├── screenshots/
│   ├── 01-part-a-calculator-result.png
│   ├── 02-part-a-exercise-calculator.png
│   └── 03-part-a-exercise-notepad.png
└── test.txt                          # created by the File Creation test
```

## 5. Setup Instructions

### 5.1 Check the Ollama Model

```powershell
ollama list
```

```text
NAME                    ID              SIZE      MODIFIED
qwen3-embedding:0.6b    ac6da0dfba84    639 MB    4 weeks ago
llama3.2:3b             a80c4f17acd5    2.0 GB    4 weeks ago
```

If `llama3.2:3b` is missing, download it with `ollama pull llama3.2:3b`.

### 5.2 Install the Libraries

```powershell
cd Lab-06-AI-Agents\notebooks
pip install -r requirements.txt
```

### 5.3 Run the Agents

**Calculator Agent**

```powershell
python calculator_agent.py
```

**Multi-Tool Agent**

```powershell
python multi_tool_agent.py
```

Type a question after `You:` and type `exit` to close the program. Do not use the keyboard or mouse while the agent is typing into Calculator or Notepad.

## 6. Results and Evidence

### 6.1 Calculator Agent

```text
CALCULATOR AGENT
Type 'exit' to close the program.

You: perform 7*4

[TOOL SELECTED] open_calculator
[TOOL ARGUMENTS] {'expression': '7*4'}

[EXECUTING] Opening Windows Calculator...
[SUCCESS] Expression entered into Calculator.
[TOOL RESULT] Entered 7*4 into Windows Calculator. The answer is 28.

Agent: The result of 7*4 is 28.

You: Calculate 25 x 4

[TOOL SELECTED] open_calculator
[TOOL ARGUMENTS] {'expression': '25*4'}

[EXECUTING] Opening Windows Calculator...
[SUCCESS] Expression entered into Calculator.
[TOOL RESULT] Entered 25*4 into Windows Calculator. The answer is 100.

Agent: The result of 25 x 4 is 100.
```

![Calculator opened and calculated 7 x 4 automatically](./screenshots/01-part-a-calculator-result.png)

*Figure 1: The agent opened Windows Calculator and entered 7*4 automatically.*

### 6.2 Multi-Tool Agent - Testing All the Tools

The lab sheet uses the folder `D:\MSC AI`. This laptop does not have a `D:` drive, so the Lab 06 folder was used instead:
`C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents` (written as `<Lab 06 folder>` below).

| No. | User query | Tool selected | Result |
|---|---|---|---|
| 1 | Calculate 25 x 4 | `open_calculator` | Calculator opened and showed **100** |
| 2 | What is the date today? | `get_date_time` | "The current date is Wednesday, 02 December 2026." |
| 3 | Open Notepad and write Hello Students | `open_notepad` | Notepad opened and **Hello Students** was typed |
| 4 | Find all PDF files in `<Lab 06 folder>` | `search_files` | Found `data\Handbook.pdf` |
| 5 | Create a file called test.txt in `<Lab 06 folder>` with Hello World | `create_file` | Created [test.txt](./test.txt) containing `Hello World` |
| 6 | Show my computer specifications | `get_system_info` | Windows 11, Intel processor, 14 physical / 20 logical cores, 15.6 GB RAM |

All six tools worked, and the LLM chose the correct tool for every query. The output below is from the final test run.

**Example output (tests 2, 3 and 6):**

```text
You: What is the date today?

[TOOL SELECTED] get_date_time
[TOOL ARGUMENTS] {}

[EXECUTING] Getting the current date and time...
[TOOL RESULT] Date: Wednesday, 02 December 2026 | Time: 07:48 PM

Agent: The current date is Wednesday, 02 December 2026, and the current time is 07:48 PM.

You: Open Notepad and write Hello Students

[TOOL SELECTED] open_notepad
[TOOL ARGUMENTS] {'text': 'Hello Students'}

[EXECUTING] Opening Notepad...
[SUCCESS] Text written in Notepad.
[TOOL RESULT] Opened Notepad and wrote: Hello Students

Agent: The text is now in Notepad.

You: Show my computer specifications

[TOOL SELECTED] get_system_info
[TOOL ARGUMENTS] {}

[EXECUTING] Reading system information...
[TOOL RESULT] Operating system: Windows 11 (version 10.0.26300)
Processor: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel
CPU cores: 14 physical, 20 logical
Total memory: 15.6 GB
Available memory: 0.5 GB

Agent: Your computer is running Windows 11 with 14 physical CPU cores and 20 logical CPU cores. It has a total of 15.6 GB of memory, with 0.5 GB available.
```

**Example output (tests 4 and 5):**

```text
You: Find all PDF files in C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents

[TOOL SELECTED] search_files
[TOOL ARGUMENTS] {'directory': 'C:\\Users\\user\\yr3\\assingments\\LLM-Practical-Portfolio\\Lab-06-AI-Agents', 'file_type': 'pdf'}

[EXECUTING] Searching for 'pdf' files in C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents...
[TOOL RESULT] Found 1 file(s):
C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents\data\Handbook.pdf

Agent: There is one PDF file in the specified directory: C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents\data\Handbook.pdf.

You: Create a file called test.txt in C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents with Hello World

[TOOL SELECTED] create_file
[TOOL ARGUMENTS] {'content': 'Hello World', 'directory': 'C:\\Users\\user\\yr3\\assingments\\LLM-Practical-Portfolio\\Lab-06-AI-Agents', 'file_name': 'test.txt'}

[EXECUTING] Creating test.txt in C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents...
[SUCCESS] File created.
[TOOL RESULT] Created C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents\test.txt with the content: Hello World

Agent: What would you like to do next?
```

### 6.3 Error Handling Tests

Both programs were also tested with inputs that could cause errors. Neither program crashed (both ended with exit code 0), and every problem was reported to the user.

| Agent | Input | What happened |
|---|---|---|
| Calculator | What is 10 divided by 0? | Tool returned `Error: division by zero`; Calculator was not opened |
| Calculator / Multi-tool | Empty line | Ignored, the program waits for the next question |
| Multi-tool | Find all PDF files in `C:\Folder-That-Does-Not-Exist` | "I was unable to find any PDF files in the specified folder. The folder does not exist on the system." |
| Multi-tool | Create test.txt a second time | File was not overwritten; "The action failed because the file already exists." |

```text
You: Create a file called test.txt in C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents with Hello World

[TOOL SELECTED] create_file
[TOOL ARGUMENTS] {'directory': 'C:\\Users\\user\\yr3\\assingments\\LLM-Practical-Portfolio\\Lab-06-AI-Agents', 'file_name': 'test.txt', 'content': 'Hello World'}

[EXECUTING] Creating test.txt in C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents...
[TOOL RESULT] Error: C:\Users\user\yr3\assingments\LLM-Practical-Portfolio\Lab-06-AI-Agents\test.txt already exists, so it was NOT created again.

Agent: The file test.txt already exists in the specified location. The action failed because the file already exists.
```

![Multi-tool agent - Calculator test](./screenshots/02-part-a-exercise-calculator.png)

*Figure 2: Test 1 - the multi-tool agent used the calculator tool for "Calculate 25 x 4".*

![Multi-tool agent - Notepad test](./screenshots/03-part-a-exercise-notepad.png)

*Figure 3: Test 3 - the agent opened a new Notepad tab and typed "Hello Students".*

## 7. Observations

- **Tool selection worked well.** At temperature 0, `llama3.2:3b` chose the correct tool for all six test queries. It also turned "25 x 4" into the expression `25*4` by itself.
- **The answer comes from the tool, not the LLM.** The system prompt tells the LLM never to calculate by itself, so the number in the answer is the one the calculator tool returned.
- **The LLM sometimes changed the folder path.** In early runs of test 4, the LLM "corrected" the folder name `assingments` (how the folder is actually spelled) to `assessments`, so the folder could not be found. Small models can change paths that look like spelling mistakes, even when told to copy them exactly. Adding the rule *"Never correct the spelling of a folder path, even if a word looks misspelled"* to the system prompt fixed this: in 10 repeated tries the path was copied exactly 10/10 times (9/10 before the rule), and test 4 passed in the final run.
- **The LLM sometimes said an action worked when it had failed.** When asked to create `test.txt` a second time, the tool refused to overwrite it, but the LLM answered *"The file test.txt was created in the specified location"*. To fix this, every failure message from the tools now starts with `Error:`, and the system prompt tells the LLM to report these as failures. After the change, the LLM reported the failure correctly in every test.
- **The wording of the final answer changes between runs.** The tool calls were the same every time, but the LLM's sentences varied; once it just asked *"What would you like to do next?"* instead of confirming that the file was created. The tool result lines (`[TOOL RESULT]`) are therefore the reliable evidence of what the agent actually did.
- **Windows 11 Notepad reopens old tabs.** When Notepad starts, it can restore previously open files. The Notepad tool therefore opens a new tab (Ctrl+N) and only types when the active window is a new `Untitled - Notepad` page, so the text is never typed into an existing file.
- **Window titles need an exact match.** Searching for windows whose title *contains* "Calculator" also finds the VS Code window, because the open file is called `calculator_agent.py`. The tools therefore check the exact title of the active window before typing.
- **Each request uses two LLM calls**, one to choose the tool and one to write the final answer, so each answer took a few seconds on the local model.

## 8. Learning Outcomes

Through this laboratory, I learned how to:

- Run a local LLM with Ollama and use it from Python through LangChain.
- Turn a Python function into a tool with the `@tool` decorator and register it with `bind_tools()`.
- Implement an agent execution loop: the LLM selects a tool, the program runs it, and the result is returned as a `ToolMessage`.
- Control desktop applications (Calculator and Notepad) from Python with PyAutoGUI and PyGetWindow.
- Extend an agent with multiple tools and write a system prompt that helps the LLM choose between them.
- Test an AI agent with a set of queries and check the tool calls, not only the final answer.

## 9. Conclusion

Part A showed how an LLM can be turned into an agent that performs real actions on a computer. The calculator agent opened Windows Calculator and entered calculations automatically, and the multi-tool agent correctly chose between six tools to calculate, get the date and time, write in Notepad, search for files, create files and show system information.
