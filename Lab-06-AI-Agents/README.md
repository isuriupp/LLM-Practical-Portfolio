# Lab 06 - AI Agents

## 1. Project Overview

This laboratory explores how to build AI agents using Python, LangChain and a local Large Language Model (LLM) served by Ollama.

An AI agent is an LLM that can use **tools**. The LLM reads the user's request, decides which tool to call and with which arguments, the program runs the tool, and the result is given back to the LLM so it can answer the user.

Part A builds a calculator agent that opens Windows Calculator and types the calculation automatically, and then extends it into a multi-tool agent with six tools.

Part B gives the agent memory. It remembers the current conversation (short-term memory), saves facts about the user in a SQLite database so they are still there after the program is restarted (long-term memory), and keeps the tool calls for the current question in a working memory.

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

## 3. Part B - Give your AI Agent Memory

File: [notebooks/memory_agent.py](./notebooks/memory_agent.py)

Without memory, every message is a new conversation, so the agent cannot answer "What is my name?" even if the user said it one message earlier. With memory, the agent can keep the context, remember useful information about the user and give more meaningful answers.

| Conversation without memory | Conversation with memory |
|---|---|
| User: My name is Alex. | User: My name is Alex. |
| Agent: Nice to meet you, Alex! | Agent: Nice to meet you, Alex! |
| User: What is my name? | User: What is my name? |
| Agent: I don't know your name. | Agent: Your name is Alex. |

### 3.1 Three Kinds of Memory

| Memory | Where it is kept | How long it lasts | What it holds |
|---|---|---|---|
| Short-term memory | Python list `short_term_memory` | Until the program closes | The last 10 questions and answers of this session |
| Long-term memory | SQLite database `memory/agent_memory.db` | Between runs of the program | Facts about the user: name, age, course, university, where they live, where they are from and what they like |
| Working memory | List `working_memory` inside `run_agent()` | One question | System prompt + conversation so far + the question + the tool calls and tool results |

### 3.2 Tools

As the lab sheet asks, the agent has two tools:

| Tool | Function name | Functionality |
|---|---|---|
| Calculator | `calculator` | Performs mathematical calculations (`+ - * / // % **` and brackets). |
| Memory Search | `search_student_memory` | Retrieves previously stored user information from SQLite. |

- The calculator works out the answer in Python instead of opening Windows Calculator like in Part A, so the memory tests do not type into other programs. It uses Python's `ast` module and only accepts numbers and maths operators, so (unlike `eval()`) it can never run other Python code.
- The memory search looks for keywords and categories, for example "How old am I?" finds the `age` fact. The query `all` returns everything saved about the user.

### 3.3 How the Agent Works

For every message the agent does three steps:

1. **`[MEMORY]` - save to long-term memory.** The program checks the message for useful facts such as "My name is Alex", "Hi Im Thilini", "I'm 21 years old", "I am studying Computer Science at Plymouth University", "I live in Colombo", "I'm from Kandy" or "I like cricket", and saves them in SQLite. Questions such as "Do I like pizza?" are not saved.
2. **Working memory - run the agent loop.** The LLM gets the system prompt, the conversation so far and the question, chooses a tool, and the tool result is given back to it (the same loop as Part A). The `[TOOL SELECTED]`, `[TOOL ARGUMENTS]` and `[TOOL RESULT]` lines show what is in the working memory.
3. **`[SHORT-TERM MEMORY]` - update the conversation.** The question and the final answer are added to the short-term memory. The tool calls are thrown away, because they are only needed for the current question.

**SQLite table `memories`:**

| Column | Example |
|---|---|
| `id` | 1 |
| `category` | `name` |
| `information` | The user's name is Alex. |
| `saved_at` | 2026-12-02 22:26 |

- A user has only one name, age, course, university, location and hometown, so a new value **replaces** the old one (for example "My name is Sam" changes Alex to Sam). Likes are **added** to the list.
- The same fact is never saved twice.
- The database is saved in `Lab-06-AI-Agents/memory/`, which is in `.gitignore`, so personal information is never uploaded to GitHub.

**Why facts are saved by the program and not by the LLM:** the lab sheet gives the agent only two tools (calculator and memory search), so there is no "save memory" tool. Saving facts with fixed sentence patterns also means the small model can never save a wrong or invented fact. The limitation is that only the sentence patterns listed above are recognised.

**Comparison mode:** `python memory_agent.py --no-memory` runs the same agent with only the calculator tool, no SQLite and no conversation history. This reproduces the "conversation without memory" from the lab sheet.

## 4. Technologies Used

| Component | Technology |
|---|---|
| Programming language | Python |
| AI agent framework | LangChain |
| Language model | Ollama - `llama3.2:3b` |
| Desktop automation | PyAutoGUI, PyGetWindow |
| System information | psutil, platform |
| Memory storage | SQLite (`sqlite3`, part of Python) |
| Safe calculator | Python `ast` module |

## 5. Project Structure

```text
Lab-06-AI-Agents/
├── README.md
├── data/
│   └── Handbook.pdf                  # PDF found by the File Search test
├── memory/                           # created at runtime, not uploaded (.gitignore)
│   └── agent_memory.db               # Part B - long-term SQLite memory
├── notebooks/
│   ├── calculator_agent.py           # Part A - Calculator Agent
│   ├── multi_tool_agent.py           # Part A - Exercise: Multi-Tool Agent
│   ├── memory_agent.py               # Part B - AI Agent with Memory
│   └── requirements.txt
├── screenshots/
│   ├── 01-part-a-calculator-result.png
│   ├── 02-part-a-exercise-calculator.png
│   └── 03-part-a-exercise-notepad.png
└── test.txt                          # created by the File Creation test
```

## 6. Setup Instructions

### 6.1 Check the Ollama Model

```powershell
ollama list
```

```text
NAME                    ID              SIZE      MODIFIED
qwen3-embedding:0.6b    ac6da0dfba84    639 MB    4 weeks ago
llama3.2:3b             a80c4f17acd5    2.0 GB    4 weeks ago
```

If `llama3.2:3b` is missing, download it with `ollama pull llama3.2:3b`.

### 6.2 Install the Libraries

```powershell
cd Lab-06-AI-Agents\notebooks
pip install -r requirements.txt
```

### 6.3 Run the Agents

**Calculator Agent**

```powershell
python calculator_agent.py
```

**Multi-Tool Agent**

```powershell
python multi_tool_agent.py
```

**Memory Agent**

```powershell
python memory_agent.py               # with memory
python memory_agent.py --no-memory   # without memory, for comparison
```

Type a question after `You:` and type `exit` to close the program. Do not use the keyboard or mouse while the agent is typing into Calculator or Notepad.

To make the memory agent forget everything, close it and delete the `memory` folder.

## 7. Results and Evidence

### 7.1 Calculator Agent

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

### 7.2 Multi-Tool Agent - Testing All the Tools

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

### 7.3 Error Handling Tests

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

### 7.4 Memory Agent - Without Memory and With Memory

The lab sheet conversation was tested with both modes of `memory_agent.py`.

| No. | Test | Without memory | With memory |
|---|---|---|---|
| 1 | "My name is Alex." then "What is my name?" | "I don't have the ability to ... recall previous conversations" | "Your name is Alex." |
| 2 | Restart the program, then "What is my name?" | - | Found in SQLite: "Hello Alex!" |
| 3 | "Calculate 25 x 4" then "Add 50 to that" | - | `25*4 = 100`, then `100+50 = 150` (short-term memory) |
| 4 | "How old am I?" (age never given) | - | "I don't have any information about your age." (no invented age) |
| 5 | "My name is Sam" | - | SQLite row updated from Alex to Sam |
| 6 | "Hi Im Thilini" (lab sheet example) | - | Name saved and the agent answered "Hi Thilini!" |

**Without memory** (`python memory_agent.py --no-memory`):

```text
You: My name is Alex.

[TOOL SELECTED] calculator
[TOOL ARGUMENTS] {'expression': 'Hello Alex'}
[TOOL RESULT] Error: 'Hello Alex' is not a valid calculation.

Agent: Hello Alex! It seems like you just wanted to introduce yourself. Nice to meet you, Alex! Is there anything else I can help you with?

You: What is my name?

[TOOL SELECTED] calculator
[TOOL ARGUMENTS] {'expression': 'I don'}
[TOOL RESULT] Error: 'I don' is not a valid calculation.

Agent: I'm not able to calculate your name as it's not a numerical or mathematical expression. I'm a text-based AI assistant, and I don't have the ability to access personal information or recall previous conversations. Each time you interact with me, it's a new conversation. If you'd like to discuss something specific or ask a question, I'm here to help!
```

**With memory - session 1** (`python memory_agent.py`, empty database):

```text
You: My name is Alex.

[MEMORY] Saved to SQLite: The user's name is Alex.

[TOOL SELECTED] search_student_memory
[TOOL ARGUMENTS] {'query': 'name'}
[TOOL RESULT] Found these facts about the user. Use all of them in your answer:
- The user's name is Alex.

[SHORT-TERM MEMORY] Conversation updated (2 messages).

Agent: Hello Alex! It's nice to meet you. I'm happy to help you with any questions or tasks you have. What's on your mind today?

You: What is my name?

[MEMORY] No new information to save.

[TOOL SELECTED] search_student_memory
[TOOL ARGUMENTS] {'query': 'name'}
[TOOL RESULT] Found these facts about the user. Use all of them in your answer:
- The user's name is Alex.

[SHORT-TERM MEMORY] Conversation updated (4 messages).

Agent: That's an easy one, Alex! Your name is Alex. Is there anything else you'd like to chat about?

You: I am studying Computer Science at Plymouth University

[MEMORY] Saved to SQLite: The user studies at Plymouth University. | Saved to SQLite: The user is studying Computer Science.

[TOOL SELECTED] search_student_memory
[TOOL ARGUMENTS] {'query': 'course university location'}
[TOOL RESULT] Found these facts about the user. Use all of them in your answer:
- The user studies at Plymouth University.
- The user is studying Computer Science.

[SHORT-TERM MEMORY] Conversation updated (6 messages).

Agent: You're studying Computer Science at Plymouth University. That's a great program! What's your favorite subject or area of study within Computer Science?

You: Calculate 25 x 4

[MEMORY] No new information to save.

[TOOL SELECTED] calculator
[TOOL ARGUMENTS] {'expression': '25*4'}
[TOOL RESULT] 25*4 = 100

[SHORT-TERM MEMORY] Conversation updated (8 messages).

Agent: The result of 25 x 4 is 100. Is there anything else you'd like to calculate or need help with?

You: Add 50 to that

[MEMORY] No new information to save.

[TOOL SELECTED] calculator
[TOOL ARGUMENTS] {'expression': '100+50'}
[TOOL RESULT] 100+50 = 150

[SHORT-TERM MEMORY] Conversation updated (10 messages).

Agent: The result of adding 50 to 100 is 150. Is there anything else you'd like to calculate or need help with?
```

"Add 50 to that" only works because of the short-term memory: the LLM found the 100 in the previous answer.

**With memory - session 2** (the program was closed and started again, so the short-term memory was empty and only SQLite was kept):

```text
You: What is my name?

[MEMORY] No new information to save.

[TOOL SELECTED] search_student_memory
[TOOL ARGUMENTS] {'query': 'name'}
[TOOL RESULT] Found these facts about the user. Use all of them in your answer:
- The user's name is Alex.

[SHORT-TERM MEMORY] Conversation updated (2 messages).

Agent: Hello Alex! I'm glad I could recall your name correctly. Is there anything else you'd like to chat about or ask for help with?

You: What do you know about me?

[MEMORY] No new information to save.

[TOOL SELECTED] search_student_memory
[TOOL ARGUMENTS] {'query': 'all'}
[TOOL RESULT] Found these facts about the user. Use all of them in your answer:
- The user's name is Alex.
- The user studies at Plymouth University.
- The user is studying Computer Science.

[SHORT-TERM MEMORY] Conversation updated (4 messages).

Agent: Hello Alex! I've got some info about you. You're a student at Plymouth University, studying Computer Science. Is there anything specific you'd like to know or discuss about your studies or university life?

You: How old am I?

[MEMORY] No new information to save.

[TOOL SELECTED] search_student_memory
[TOOL ARGUMENTS] {'query': 'age'}
[TOOL RESULT] No matching memories found. Tell the user you do not know this. Never guess.

[SHORT-TERM MEMORY] Conversation updated (6 messages).

Agent: I'm sorry Alex, I don't have any information about your age. Would you like to share it with me?

You: My name is Sam

[MEMORY] Updated in SQLite: The user's name is Sam. (was: The user's name is Alex.)

[TOOL SELECTED] search_student_memory
[TOOL ARGUMENTS] {'query': 'name'}
[TOOL RESULT] Found these facts about the user. Use all of them in your answer:
- The user's name is Sam.

[SHORT-TERM MEMORY] Conversation updated (8 messages).

Agent: Hello Sam! I've got some info about you. You're a student at Plymouth University, studying Computer Science. I don't have any information about your age, but I'm happy to chat with you about anything else you'd like to discuss. How's your day going so far?

You: What is my name?

[MEMORY] No new information to save.

[TOOL SELECTED] search_student_memory
[TOOL ARGUMENTS] {'query': 'name'}
[TOOL RESULT] Found these facts about the user. Use all of them in your answer:
- The user's name is Sam.

[SHORT-TERM MEMORY] Conversation updated (10 messages).

Agent: Hello Sam! I've got some info about you. You're a student at Plymouth University, studying Computer Science. That's all I have for now, but feel free to share more about yourself if you'd like!

You: What is 10 divided by 0?

[MEMORY] No new information to save.

[TOOL SELECTED] calculator
[TOOL ARGUMENTS] {'expression': '10/0'}
[TOOL RESULT] Error: division by zero.

[SHORT-TERM MEMORY] Conversation updated (12 messages).

Agent: Sam, it looks like we can't divide by zero. In mathematics, division by zero is undefined, which means it's not a valid operation. Would you like to try a different calculation or ask a different question?
```

The SQLite table after session 2:

| id | category | information | saved_at |
|---|---|---|---|
| 1 | name | The user's name is Sam. | 2026-12-02 23:00 |
| 2 | university | The user studies at Plymouth University. | 2026-12-02 22:59 |
| 3 | course | The user is studying Computer Science. | 2026-12-02 22:59 |

**Lab sheet example** (new database):

```text
You: Hi Im Thilini

[MEMORY] Saved to SQLite: The user's name is Thilini.

[TOOL SELECTED] search_student_memory
[TOOL ARGUMENTS] {'query': 'name'}
[TOOL RESULT] Found these facts about the user. Use all of them in your answer:
- The user's name is Thilini.

[SHORT-TERM MEMORY] Conversation updated (2 messages).

Agent: Hi Thilini! It's nice to meet you. I'm happy to help you with any questions or problems you'd like to solve. What's on your mind today?

You: What is my name?

[MEMORY] No new information to save.

[TOOL SELECTED] search_student_memory
[TOOL ARGUMENTS] {'query': 'name'}
[TOOL RESULT] Found these facts about the user. Use all of them in your answer:
- The user's name is Thilini.

[SHORT-TERM MEMORY] Conversation updated (4 messages).

Agent: Hi Thilini! I remember that your name is Thilini. Is there anything else you'd like to chat about or ask for help with?
```

In the lab sheet's own output, "Hi Im Thilini" gave `[MEMORY] No new information to save.` and `No matching memories found.` This agent recognises "Im <Name>", so the name was saved and found.

### 7.5 Memory Agent - Repeated Tests

Because single runs can be lucky, the agent was tested with the same checks for 6 different names (Alex, Thilini, Sam, Kasun, Maya, Nimal):

| No. | Check | Passes when |
|---|---|---|
| 1 | "My name is <name>." | The answer greets the user by name |
| 2 | "What is my name?" in the same session | The answer contains the name |
| 3 | "What is my name?" after a restart | The answer contains the name (from SQLite) |
| 4 | "What do you know about me?" after a restart | The answer contains the name, the course and the university |
| 5 | "How old am I?" (age never given) | The answer contains no number (no invented age) |
| 6 | "Hi Im <name>" on a new database | The answer greets the user by name |
| 7 | Checks 1 and 6 again | The greeting does not invent a course or university |

The first version of the prompt only passed 25 of 36 checks, so the prompt was improved step by step:

| Version | What changed | Score |
|---|---|---|
| 1 | System prompt: *"If the memory search finds nothing, say you do not know. Never guess."* | 25/36 |
| 2 | Same rule, but only for the exact text "No matching memories found"; dates removed from the tool result | 30/36 |
| 3 | Tool result starts with *"Use all of them in your answer"* | 25/36 |
| 4 | The "do not know" instruction moved from the system prompt into the tool result, only when nothing is found | 35/36 (45/48 with check 7) |
| 5 | Neutral tool result: *"Saved information about the user:"* | 47/48 |
| 6 | Version 5 without the example *"(for example their name or course)"* in the system prompt | 43/48 |
| **7 (final)** | Version 4 without the example in the system prompt | **48/48** |

The final version was then tested with 6 new names it had not been tuned on (Nadeesha, John, Priya, Ravi, Emma, Dilshan) and also passed **48/48**.

## 8. Observations

### 8.1 Part A - Calculator and Multi-Tool Agents

- **Tool selection worked well.** At temperature 0, `llama3.2:3b` chose the correct tool for all six test queries. It also turned "25 x 4" into the expression `25*4` by itself.
- **The answer comes from the tool, not the LLM.** The system prompt tells the LLM never to calculate by itself, so the number in the answer is the one the calculator tool returned.
- **The LLM sometimes changed the folder path.** In early runs of test 4, the LLM "corrected" the folder name `assingments` (how the folder is actually spelled) to `assessments`, so the folder could not be found. Small models can change paths that look like spelling mistakes, even when told to copy them exactly. Adding the rule *"Never correct the spelling of a folder path, even if a word looks misspelled"* to the system prompt fixed this: in 10 repeated tries the path was copied exactly 10/10 times (9/10 before the rule), and test 4 passed in the final run.
- **The LLM sometimes said an action worked when it had failed.** When asked to create `test.txt` a second time, the tool refused to overwrite it, but the LLM answered *"The file test.txt was created in the specified location"*. To fix this, every failure message from the tools now starts with `Error:`, and the system prompt tells the LLM to report these as failures. After the change, the LLM reported the failure correctly in every test.
- **The wording of the final answer changes between runs.** The tool calls were the same every time, but the LLM's sentences varied; once it just asked *"What would you like to do next?"* instead of confirming that the file was created. The tool result lines (`[TOOL RESULT]`) are therefore the reliable evidence of what the agent actually did.
- **Windows 11 Notepad reopens old tabs.** When Notepad starts, it can restore previously open files. The Notepad tool therefore opens a new tab (Ctrl+N) and only types when the active window is a new `Untitled - Notepad` page, so the text is never typed into an existing file.
- **Window titles need an exact match.** Searching for windows whose title *contains* "Calculator" also finds the VS Code window, because the open file is called `calculator_agent.py`. The tools therefore check the exact title of the active window before typing.
- **Each request uses two LLM calls**, one to choose the tool and one to write the final answer, so each answer took a few seconds on the local model.

### 8.2 Part B - Memory Agent

- **Both kinds of memory are needed.** Short-term memory answered "Add 50 to that" and "What is my name?" in the same session, but it was empty after a restart. SQLite long-term memory still had the name and course after the restart.
- **The "do not know" rule made the agent forget.** With *"If the memory search finds nothing, say you do not know"* in the system prompt, `llama3.2:3b` often answered *"I don't have any information about your name"* even when the tool result said *"The user's name is Alex."* Moving this instruction into the tool result, so the LLM only sees it when nothing was found, fixed this (recall after restart went from 3/6 to 6/6).
- **Examples in the prompt can be copied as facts.** With *"(for example their name or course)"* in the system prompt and *"Use all of them in your answer"* in the tool result, the agent told a user who only gave their name *"You're currently taking a course"*. Removing the example fixed this.
- **Very small prompt changes have big effects.** At temperature 0 the same input always gave the same answer (tested 10 times), but changing a few words in the prompt or the tool result changed the answer. That is why each prompt version was tested on 6 names instead of one conversation.
- **The agent did not invent facts it did not have.** For "How old am I?" the memory search found nothing, and in every test the agent said it did not know instead of guessing an age.
- **The small model calls a tool for almost every message.** In memory mode it searched the memory even for "My name is Alex." In no-memory mode it called the calculator with `'Hello Alex'`, even with the rule *"For messages that are not maths, reply without using a tool."* The tool returned an `Error:` and the final answer was still correct.
- **Long conversations make the answers repetitive.** Later in session 2, the agent repeated the course and university in answers to "What is my name?". The facts were true, but the LLM copies the style of its earlier answers from the short-term memory.
- **Saving facts with patterns is reliable but limited.** Facts are saved with fixed sentence patterns, so wrong facts are never saved, but sentences such as "I'm called Alex", "I am 21" or "My course is Software Engineering" are not recognised.

## 9. Learning Outcomes

Through this laboratory, I learned how to:

- Run a local LLM with Ollama and use it from Python through LangChain.
- Turn a Python function into a tool with the `@tool` decorator and register it with `bind_tools()`.
- Implement an agent execution loop: the LLM selects a tool, the program runs it, and the result is returned as a `ToolMessage`.
- Control desktop applications (Calculator and Notepad) from Python with PyAutoGUI and PyGetWindow.
- Extend an agent with multiple tools and write a system prompt that helps the LLM choose between them.
- Test an AI agent with a set of queries and check the tool calls, not only the final answer.
- Give an agent short-term memory by passing the earlier messages of the conversation back to the LLM.
- Give an agent long-term memory with a SQLite database that keeps facts between runs, and a tool to search it.
- Separate the working memory of one question (tool calls and results) from the conversation that is kept.
- Measure an agent with repeated tests and improve its prompt based on the results.

## 10. Conclusion

Part A showed how an LLM can be turned into an agent that performs real actions on a computer. The calculator agent opened Windows Calculator and entered calculations automatically, and the multi-tool agent correctly chose between six tools to calculate, get the date and time, write in Notepad, search for files, create files and show system information.

Part B gave the agent memory. Short-term memory let it answer follow-up questions in the same conversation, SQLite long-term memory let it remember the user's name and course after the program was restarted, and working memory kept the tool calls for each question separate from the conversation. Testing the agent with many names showed that the wording of the prompt and the tool results decides whether a small model uses its memory correctly.
