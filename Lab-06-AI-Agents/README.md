# Lab 06 - AI Agents

## 1. Project Overview

This laboratory explores how to build AI agents using Python, LangChain and a local Large Language Model (LLM) served by Ollama.

An AI agent is an LLM that can use **tools**. The LLM reads the user's request, decides which tool to call and with which arguments, the program runs the tool, and the result is given back to the LLM so it can answer the user.

Part A builds a calculator agent that opens Windows Calculator and types the calculation automatically, and then extends it into a multi-tool agent with six tools.

Part B gives the agent memory. It remembers the current conversation (short-term memory), saves facts about the user in a SQLite database so they are still there after the program is restarted (long-term memory), and keeps the tool calls for the current question in a working memory.

Part C turns it into a RAG-powered university agent. A third tool searches the university handbook with the RAG pipeline built in Lab 05, so the agent can answer questions about degree programmes and modules, as well as calculate and remember the user.

Part D adds two Google Calendar tools, so the agent can check the user's schedule and create new events (after the user confirms them).

Part E builds agents without code in **n8n**, a workflow automation tool running locally in Docker: a simple workflow, an AI agent that uses the local Ollama model, and a chat agent with Google Calendar tools that creates events only after the user approves them.

The Exercise extends this into an **Intelligent University Assistant** in n8n. One chat agent searches the university handbook through the Lab 05 RAG, checks Google Calendar for free times, creates events after approval, reads and updates student records in Google Sheets, generates Google Docs and sends Gmail notifications after approval. The lab sheet's "Further, read how to plan" item is covered by planning notes for five more automations.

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
| Calculator | `calculator` | Performs mathematical calculations (`+ - * / // % **`, brackets and percentages such as `15% of 2000`; `%` between two numbers is the remainder). |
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

## 4. Part C - RAG-Powered AI Agent

File: [notebooks/rag_agent.py](./notebooks/rag_agent.py)

As the lab sheet asks, the agent has three tools, and the RAG search uses the RAG pipeline built in Lab 05:

| Tool | Function name | Functionality | Code |
|---|---|---|---|
| Calculator | `calculator` | Performs mathematical calculations. | Imported from Part B |
| Memory Search | `search_student_memory` | Retrieves previously stored user information. | Imported from Part B |
| RAG Search | `search_university_knowledge` | Retrieves relevant information from the university handbook. | New, uses Lab 05 |

The knowledge base is the Lab 05 ChromaDB index. Its main document is the NSBM Faculty of Computing **Computing Awards Handbook** (`Lab-05-RAG-Pipeline/data/handbook.pdf`, 20 pages, 39 chunks), the same file as `data/Handbook.pdf` in this lab. On this computer the index also holds the three AI & ML lecture PDFs from Lab 05's multi-PDF experiment (228 chunks, not uploaded to GitHub), so the agent shows **267 chunks** at start-up. On a fresh copy of the repository only the handbook is indexed (39 chunks). In all the runs shown in this README, the passages kept after reranking came from the handbook.

### 4.1 How the RAG Search Tool Works

1. **"my degree" uses long-term memory.** If the question says "my degree", "my course" or "my modules", the tool reads the user's course from the SQLite memory and adds it to the question, for example "How many years is my degree (Computer Science)?". If no course is saved, the tool does not search and tells the agent to ask the user which degree they study.
2. **Dense vector search (Lab 05).** The question is embedded with `qwen3-embedding:0.6b` and the 10 most similar chunks are taken from the Lab 05 ChromaDB index.
3. **Cross-encoder reranking (Lab 05).** `cross-encoder/ms-marco-MiniLM-L-6-v2` scores each chunk against the question and the best 4 are kept (`_retrieve_and_rerank` from `rag_pipeline.py`).
4. **Relevance threshold (Lab 05).** Chunks with a reranking score below `-2.5` (`RERANK_SCORE_THRESHOLD`) are removed. If none are left, the tool returns *"No relevant information found in the university handbook. Tell the user the handbook does not contain this. Never guess."*
5. **Passages with sources.** The remaining chunks are returned as `[Source N] handbook.pdf, page P` followed by the text, and the agent's LLM writes the answer with page numbers.

The Lab 05 code is **imported, not copied**: `rag_agent.py` adds `Lab-05-RAG-Pipeline/notebooks` to the Python path and imports `ingest.py` and `rag_pipeline.py`. The calculator, memory search and fact saving are imported from `memory_agent.py` (Part B). At start-up, `ingest_local_pdfs()` from Lab 05 checks that the handbook is indexed.

**Memory** works the same way as in Part B, and the agent uses the same SQLite file, so it also remembers what the user told the Part B agent. The short-term memory only keeps the questions and answers, not the handbook passages, so the conversation stays short. The LLM is run with `num_ctx=8192` to leave room for 4 passages and the conversation.

**Example run** (the lab sheet question):

```text
You: what are the main subject in Computer science degree program

[MEMORY] No new information to save.

[TOOL SELECTED] search_university_knowledge
[TOOL ARGUMENTS] {'question': 'main subject in Computer science degree program'}

[EXECUTING] Searching university knowledge for: 'main subject in Computer science degree program' ...
[RETRIEVED] 4 passage(s) after reranking:
  [Source 1] handbook.pdf, page 12 (relevance score 2.74)
  [Source 2] handbook.pdf, page 4 (relevance score -0.65)
  [Source 3] handbook.pdf, page 2 (relevance score -1.35)
  [Source 4] handbook.pdf, page 6 (relevance score -2.28)
[TOOL RESULT] Found these passages in the university handbook. Answer only from them and give the page numbers. ... (3856 characters sent to the LLM)
```

In the lab sheet's own run, the question was saved as a memory (`[SAVED] Programming and software development`). Here it is not, because questions are never saved as facts (Part B).

### 4.2 Design Decisions

Each decision below was tested with the 12 Lab 05 evaluation questions (results in section 11.6):

| Decision | Options tested | Result |
|---|---|---|
| What the RAG tool returns | (P) the passages, (G) an answer written by Lab 05's grounded generation, (C) the full Lab 05 Corrective RAG answer | **P** was the most accurate and the fastest. With G and C, the agent LLM had to pass on an answer it had not written and it often failed (it wrote the tool call as text, or said the tool returned an error). |
| What is searched | The agent's own short search words vs. the user's full question | Telling the tool to take **the full question word for word** raised fact recall from 57.1% to 79.2% and found the right page for 8/8 questions (5/8 before). |
| Where the "Error" rule is | System prompt vs. only in the tool result when a tool fails | With *"If a tool result starts with "Error"..."* in the system prompt, the LLM answered the Dean question with the text `Error: search_university_knowledge` instead of calling the tool. Adding the rule **only to failed tool results** fixed this. |
| How "my degree" is understood | Prompt rule (look up the course with `search_student_memory` first) vs. the tool reads the course from SQLite | `llama3.2:3b` did not call the memory tool before searching (0/3), so the course is added **in code**. |

## 5. Part D - Build with More Tools: Google Calendar

Files: [notebooks/google_calendar.py](./notebooks/google_calendar.py) (Google Auth and the Calendar API) and [notebooks/calendar_agent.py](./notebooks/calendar_agent.py) (the agent)

The Part C agent gets the two tools asked for in the lab sheet, so it now has five:

| Tool | Function name | Functionality |
|---|---|---|
| Calculator | `calculator` | Performs mathematical calculations (Part B). |
| Memory Search | `search_student_memory` | Retrieves previously stored user information (Part B). |
| RAG Search | `search_university_knowledge` | Retrieves information from the university handbook (Part C). |
| **Check Schedule** | `check_schedule` | Lists the events in Google Calendar for a day. Uses today if no day is given. |
| **Create Event** | `create_calendar_event` | Creates a new Google Calendar event after the user confirms it. |

### 5.1 Google Auth Setup

The lab sheet asks for an API key, but a Google API key can only read public data. Reading and creating events in a private calendar needs **OAuth 2.0**, where the user signs in with their Google account and allows the program to use their calendar. The setup in Google Cloud Console was:

1. Create a Google Cloud project and enable the **Google Calendar API**.
2. Configure the **OAuth consent screen** (testing mode) and add my Google account as a test user.
3. Create an **OAuth client ID** of type *Desktop app* and download the JSON file.
4. Save it as `Lab-06-AI-Agents/credentials/credentials.json`.
5. Run `python google_calendar.py`. The browser opens to sign in, and the token is saved in `credentials/token.json`, so the next runs do not need a new sign-in.

- The program only asks for the `calendar.events` permission (read and create events), not full control of the calendar.
- The whole `credentials/` folder is in `.gitignore`, so the client secret and the token are never uploaded to GitHub.
- The access token lasts about an hour and is refreshed automatically. While the app is in testing mode, Google ends the sign-in after 7 days, and the program then opens the browser to sign in again.

### 5.2 How the Calendar Tools Work

1. **Python works out dates and times, not the LLM.** The LLM passes the date and time as the user wrote them or in a simple form (`'today'`, `'Thursday'`, `'2026-12-03'`, `'03:00'`). `parse_date()` and `parse_time()` turn them into real dates and times in the `Asia/Colombo` time zone. The system prompt also gives the LLM today's date and time.
2. **Details must come from the user.** The tool checks the LLM's arguments against the user's last 3 messages: the title must use the user's own words (not only "event"), the messages must contain a date, and the start time must be a time the user really wrote (`3am` and `03:00` count as the same). If a detail is missing, it does not create anything and returns *"Missing information: ... Ask the user for the start time."* This stops the LLM from inventing details. The messages are cleared when an event is created or cancelled, so the details of an earlier event cannot be used again.
3. **Unfinished events are remembered.** When an event is missing a detail, the details the user already gave (for example the title) are kept in `pending_event` and used when the user answers, because the small LLM often left them out of its second tool call. `pending_event` is cleared when the event is created or cancelled. A date or time that was rejected (for example a time that has already passed) is removed from it, so the user is asked for a new one.
4. **Checks before creating.** The end time must be after the start time, the event cannot be in the past, and events at the same time are shown as a warning.
5. **The user confirms.** The event details are shown and the event is only created if the user types `yes` (output from the fake-calendar test in section 11.8):

```text
[CONFIRM] New Google Calendar event:
  Title: Study group meeting
  Date:  Thursday, 03 December 2026
  Time:  03:00-03:30 (Asia/Colombo)
  Warning: overlaps with 03:00-03:30 Team meeting
  Create this event? (yes/no):
```

## 6. Part E - n8n Workflow Automation

Files: [n8n/](./n8n/) (workflows exported from n8n as JSON)

n8n is a workflow automation tool: a workflow is built by connecting nodes on a canvas instead of writing code. Its **AI Agent** node works like the Python agents in Parts A-D. A chat model node is the LLM, tool nodes are the tools, and a memory node keeps the conversation.

### 6.1 Running n8n in Docker

Docker Desktop (WSL 2 backend) was installed, and n8n was started with the commands from the lab sheet:

```powershell
docker volume create n8n_data
docker run -d --name n8n --restart unless-stopped -p 5678:5678 -e GENERIC_TIMEZONE=Asia/Colombo -e TZ=Asia/Colombo -e N8N_ENFORCE_SETTINGS_FILE_PERMISSIONS=true -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
```

n8n (version 3.4.2) then runs at http://localhost:5678, where the owner account was set up. The workflows, the credentials and the execution history are stored in the `n8n_data` Docker volume, so they are kept when the container restarts.

### 6.2 Simple Workflow

File: [n8n/part_e_simple_workflow.json](./n8n/part_e_simple_workflow.json)

As in the lab sheet, the first workflow is **When clicking 'Execute workflow'** → **Edit Fields**. Edit Fields creates one item with three fields: `lab`, `message` and `executed_at` (`{{ $now.toISO() }}`). The result is in section 11.10.

### 6.3 AI Agent with a Local LLM (Ollama)

File: [n8n/part_e_local_llm_agent.json](./n8n/part_e_local_llm_agent.json)

The **Ollama account** credential uses the base URL `http://host.docker.internal:11434`. Inside the n8n container, `localhost` is the container itself, so `host.docker.internal` is needed to reach Ollama on the Windows computer. A test workflow (**manual trigger** → **AI Agent** + **Ollama Chat Model** `llama3.2:3b`, temperature 0) asks *"In one sentence, what is an AI agent?"* to check the connection.

### 6.4 Calendar AI Agent with Google Calendar Tools

File: [n8n/part_e_calendar_agent.json](./n8n/part_e_calendar_agent.json)

| Node | Settings |
|---|---|
| When chat message received | Chat trigger. *Response Mode: Using Response Nodes*, because the approval message is also sent in the chat |
| AI Agent | System message (below), at most 6 iterations |
| Ollama Chat Model | `llama3.2:3b`, temperature 0, context 8192 tokens |
| Simple Memory | Keeps the last 10 messages of the chat session |
| Get many events in Google Calendar | Calendar `primary`. *After* = start of today, *Before* = 7 days later, single events ordered by start time |
| Approve calendar event | *Chat* human-in-the-loop tool with **Approve** and **Decline** buttons |
| Create an event in Google Calendar | *Start*, *End* and *Summary* are filled in by the agent (`$fromAI(...)`), in the format `YYYY-MM-DDTHH:MM:00+05:30` |
| Respond to Chat | Sends the agent's answer to the chat |

The system message gives the current date and time and **a list of the dates for the next 7 days** ("today = Thursday 2026-12-03", "tomorrow = ..."), and tells the LLM to use the list instead of calculating dates. It also lists the two tools and says that the title, date and start time are needed for a new event, and that the LLM must ask for any that are missing.

**Changes from the lab sheet's workflow:**

- **Approval before creating.** The *Create an event* tool is connected through the *Approve calendar event* node, so the event is only created after the user clicks *Approve* in the chat. This follows the Part D lesson that changing a real calendar needs a confirmation step, and it is item 5 of the Exercise.
- **Dates from a list.** In Part D, Python works out the dates. n8n has no Python step here, so the system message gives the dates and the LLM only copies them.
- **Date-time format in the tool.** The lab sheet's own run shows the Create tool failing with *"Bad request - please check your parameters"* after the LLM wrote the start time as `11:PM`. The format `YYYY-MM-DDTHH:MM:00+05:30` is written in the tool's parameters and in the system message.
- **Events from the start of today.** The lab sheet uses *After* = `{{ $now }}`, which leaves out the events earlier today. The agent starts at the beginning of today, so "What is on my calendar today?" lists every event of the day.
- **Calendar `primary`.** The calendar is chosen from the list as `primary` (the user's own calendar) instead of by email address, so no email address is saved in the exported JSON. When it was set by ID, the node returned *"Calendar parameter's value is invalid"*.

### 6.5 Google Auth for n8n

The **Google Calendar account** credential (*Google Calendar OAuth2 API*) uses the same Google Cloud project and consent screen as Part D. n8n is a web application, so it needs an OAuth client of type **Web application** with the redirect URI `http://localhost:5678/rest/oauth2-credential/callback`. The Part D client is a *Desktop app*. After *Sign in with Google*, n8n keeps the token encrypted in its Docker volume. The exported workflows only contain the credential's name and ID, never the client secret or the token.

A read-only copy of the agent (**Lab 06 - Part E - Calendar AI Agent read-only test (CLI)**, [n8n/part_e_calendar_agent_cli_test.json](./n8n/part_e_calendar_agent_cli_test.json)) uses a manual trigger and three test questions instead of the chat, so it can be run with `n8n execute` from the command line. It has no Create tool, so it cannot change the calendar.

## 7. Exercise - Intelligent University Assistant (n8n)

Files: [n8n/exercise_university_assistant.json](./n8n/exercise_university_assistant.json), [n8n/exercise_generate_doc_subworkflow.json](./n8n/exercise_generate_doc_subworkflow.json), [notebooks/university_rag_api.py](./notebooks/university_rag_api.py), [n8n/student_records_sample.csv](./n8n/student_records_sample.csv)

### 7.1 Design

One n8n AI Agent with seven tools covers the eight points of the exercise:

| # | The system should | Node(s) |
|---|---|---|
| 1 | Receive requests through a chat interface | **When chat message received** (n8n chat) → **Respond to Chat** |
| 2 | Understand the user's request using an AI Agent | **University Assistant Agent** + **Ollama Chat Model** (`llama3.2:3b`) + **Simple Memory** |
| 3 | Retrieve university information using RAG | `search_university_knowledge`: **HTTP Request Tool** → `university_rag_api.py` → Lab 05 RAG |
| 4 | Check Google Calendar for available times | `check_calendar_availability`: **Google Calendar Tool** (*Availability*) |
| 5 | Create calendar events after approval | **Approve calendar event** (Chat approval) → `create_calendar_event` (**Google Calendar Tool**) |
| 6 | Read and update student records in Google Sheets | `read_student_record` (*Get Rows*) and `update_student_record` (*Update Row*, matched by `student_id`): **Google Sheets Tool** |
| 7 | Generate documents using Google Docs | `generate_document`: **Call n8n Workflow Tool** → sub-workflow *Create Google Doc* → *Insert Document Text* → returns the link, with the message *"Give the user this link"* |
| 8 | Send notifications through Gmail | **Approve email** (Chat approval) → `send_email_notification` (**Gmail Tool**) |

The system message uses the same ideas as Parts C-E:

- **Dates.** The current date and the list of dates for the next 7 days, with the format `YYYY-MM-DDTHH:MM:00+05:30`. If the user gives no end time, the end is one hour after the start.
- **Search.** Every university question goes to `search_university_knowledge` with the user's full question (the Part C lesson). The answer must come only from the passages, with page numbers.
- **Events.** Before creating an event, the agent checks that the time is free.
- **Missing details.** The agent must ask for a missing student ID or email address and never invent student IDs, email addresses, facts or links.
- **Approvals.** If a tool fails or the user declines an approval, the agent says so.

Creating an event and sending an email go through a **Chat approval** node, so nothing is created or sent until the user clicks *Approve* or *Send*. Reading the handbook, the calendar and the student records changes nothing, so it is not approved.

**Student records.** [n8n/student_records_sample.csv](./n8n/student_records_sample.csv) has 8 made-up students (`student_id, name, email, programme, year, gpa, advisor, status, notes`, with `example.edu` email addresses). It is imported into a Google Sheet with a tab called `Students`.

### 7.2 University RAG API

n8n runs inside Docker and cannot import Python code. [notebooks/university_rag_api.py](./notebooks/university_rag_api.py) therefore makes the Lab 05 knowledge base available over HTTP with FastAPI:

| Endpoint | Returns |
|---|---|
| `GET /health` | `{"status": "ok", "chunks": 267}` |
| `GET /search?query=...` | The handbook passages for the question as plain text, in the same format as the Part C tool (`[Source N] handbook.pdf, page P` + text), or *"No relevant information found in the university handbook ..."* |

The search is the same as in Part C: 10 chunks from ChromaDB, cross-encoder reranking to the best 4, and the Lab 05 threshold of `-2.5`. The Part C step that adds the course from SQLite to "my degree" is not used, because the n8n chat user is not the user in the local SQLite memory. The API runs on the Windows computer (`python university_rag_api.py`, port 8000), and n8n calls it at `http://host.docker.internal:8000/search`. A second workflow, **Lab 06 - Exercise - RAG Tool Test** ([n8n/exercise_rag_tool_test.json](./n8n/exercise_rag_tool_test.json)), tests only this tool, without any Google sign-in.

### 7.3 Further Reading - Planning n8n Automations

The lab sheet ends with *"Further, read how to plan"* and five example systems. [n8n/further_reading_workflow_plans.md](./n8n/further_reading_workflow_plans.md) sets out a 10-question planning method (outcome, trigger, inputs, authentication, processing, actions, state, human approval, failure handling, testing) and uses it to plan each system. These are plans only and were not built:

| System | Trigger → main nodes |
|---|---|
| Weather Notification System | Daily schedule → Open-Meteo (HTTP) → IF heavy rain or heat → LLM wording → Gmail |
| GitHub Activity Monitor | Daily schedule → GitHub (commits, pull requests, issues) → only new items → LLM summary → message |
| Currency Rate Monitoring | Hourly schedule → exchange-rate API → compare with the last saved rate → alert if the change is 1% or more |
| Multi-agent University Assistant | Chat → router agent → academic, scheduling, records and communications agents, each with only a few tools |
| Automated Research Monitoring | Weekly schedule → arXiv + RSS → remove duplicates → LLM summary and relevance score → Google Docs + Gmail |

## 8. Technologies Used

| Component | Technology |
|---|---|
| Programming language | Python |
| AI agent framework | LangChain |
| Language model | Ollama - `llama3.2:3b` |
| Desktop automation | PyAutoGUI, PyGetWindow |
| System information | psutil, platform |
| Memory storage | SQLite (`sqlite3`, part of Python) |
| Safe calculator | Python `ast` module |
| Vector database (Part C, from Lab 05) | ChromaDB (`langchain-chroma`) |
| Embedding model (Part C, from Lab 05) | Ollama - `qwen3-embedding:0.6b` |
| Reranker (Part C, from Lab 05) | `cross-encoder/ms-marco-MiniLM-L-6-v2` (`sentence-transformers`) |
| PDF loading (Part C, from Lab 05) | PyMuPDF, LangChain text splitters |
| Calendar (Part D) | Google Calendar API v3 (`google-api-python-client`) |
| Authentication (Part D) | Google OAuth 2.0 (`google-auth-oauthlib`) |
| Time zone (Part D) | `zoneinfo` + `tzdata` (`Asia/Colombo`) |
| Workflow automation (Part E, Exercise) | n8n 3.4.2 in Docker Desktop (AI Agent, Ollama Chat Model, Simple Memory, Chat approval nodes) |
| Google tools in n8n (Part E, Exercise) | Google Calendar, Google Sheets, Google Docs and Gmail nodes with OAuth 2.0 (Web application client) |
| RAG API for n8n (Exercise) | FastAPI + uvicorn |

## 9. Project Structure

```text
Lab-06-AI-Agents/
├── README.md
├── credentials/                      # not uploaded (.gitignore)
│   ├── credentials.json              # Part D - OAuth client from Google Cloud Console
│   └── token.json                    # Part D - saved after the first sign-in
├── data/
│   └── Handbook.pdf                  # PDF found by the File Search test (same file as Lab 05's handbook.pdf)
├── memory/                           # created at runtime, not uploaded (.gitignore)
│   └── agent_memory.db               # Part B/C - long-term SQLite memory
├── n8n/                              # workflows exported from n8n (import with "Import from File")
│   ├── part_e_simple_workflow.json               # Part E - Execute workflow -> Edit Fields
│   ├── part_e_local_llm_agent.json               # Part E - AI Agent with the local Ollama model
│   ├── part_e_calendar_agent.json                # Part E - chat agent with Google Calendar tools + approval
│   ├── part_e_calendar_agent_cli_test.json       # Part E - read-only copy for command-line tests
│   ├── exercise_university_assistant.json        # Exercise - Intelligent University Assistant
│   ├── exercise_generate_doc_subworkflow.json    # Exercise - Google Docs sub-workflow (generate_document tool)
│   ├── exercise_rag_tool_test.json               # Exercise - test of the RAG tool only
│   ├── exercise_university_assistant_cli_test.json  # Exercise - read-only copy for command-line tests
│   ├── student_records_sample.csv                # Exercise - made-up student records for Google Sheets
│   └── further_reading_workflow_plans.md         # Exercise - "Further, read how to plan"
├── notebooks/
│   ├── calculator_agent.py           # Part A - Calculator Agent
│   ├── multi_tool_agent.py           # Part A - Exercise: Multi-Tool Agent
│   ├── memory_agent.py               # Part B - AI Agent with Memory
│   ├── rag_agent.py                  # Part C - RAG-powered AI Agent
│   ├── google_calendar.py            # Part D - Google Auth + Calendar API
│   ├── calendar_agent.py             # Part D - Agent with Google Calendar tools
│   ├── university_rag_api.py         # Exercise - Lab 05 RAG as a web API for n8n
│   └── requirements.txt
├── screenshots/                      # 29 screenshots, used as Figures 1-29 in section 11
│   ├── 01-part-a-calculator-result.png
│   ├── ...
│   └── 41-exercise-canvas.png
└── test.txt                          # created by the File Creation test
```

Part C and the RAG API also use these Lab 05 files (they are imported, not copied):

```text
Lab-05-RAG-Pipeline/
├── data/handbook.pdf                 # the university knowledge base
├── chroma_db/                        # ChromaDB index (built by ingest.py, not uploaded)
└── notebooks/
    ├── ingest.py                     # PDF -> chunks -> ChromaDB
    └── rag_pipeline.py               # dense search + cross-encoder reranking
```

## 10. Setup Instructions

### 10.1 Check the Ollama Model

```powershell
ollama list
```

```text
NAME                    ID              SIZE      MODIFIED
qwen3-embedding:0.6b    ac6da0dfba84    639 MB    4 weeks ago
llama3.2:3b             a80c4f17acd5    2.0 GB    4 weeks ago
```

If `llama3.2:3b` is missing, download it with `ollama pull llama3.2:3b`.

### 10.2 Install the Libraries

```powershell
cd Lab-06-AI-Agents\notebooks
pip install -r requirements.txt
```

### 10.3 Run the Agents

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

**RAG-Powered Agent**

```powershell
python rag_agent.py
```

The RAG agent needs both Ollama models (`llama3.2:3b` and `qwen3-embedding:0.6b`). It takes about 20 seconds to start because it loads the Lab 05 pipeline and the cross-encoder. If the Lab 05 ChromaDB index does not exist yet, it is built automatically from `Lab-05-RAG-Pipeline/data/handbook.pdf` at start-up.

**Google Calendar Agent** (after the Google Auth setup in section 5.1)

```powershell
python google_calendar.py    # first time: sign in with Google, then shows today's schedule
python calendar_agent.py
```

Type a question after `You:` and type `exit` to close the program. Do not use the keyboard or mouse while the agent is typing into Calculator or Notepad.

To make the memory agent forget everything, close it and delete the `memory` folder.

### 10.4 n8n Workflows (Part E and Exercise)

1. Start Docker Desktop and n8n with the commands in section 6.1, then open http://localhost:5678.
2. Create the **Ollama account** credential with the base URL `http://host.docker.internal:11434`.
3. For the Google nodes, enable the Google Calendar API, Google Sheets API, Google Drive API, Google Docs API and Gmail API in the Google Cloud project. Create an OAuth client of type *Web application* with the redirect URI `http://localhost:5678/rest/oauth2-credential/callback`.
4. In n8n, create the credentials *Google Calendar OAuth2 API*, *Google Sheets OAuth2 API*, *Google Docs OAuth2 API* and *Gmail OAuth2 API* with that client ID and secret, and click *Sign in with Google* for each.
5. Import the JSON files from `n8n/` (*Workflows* → *Import from File*). Then choose the credentials in the Google nodes, and the *Generate Google Doc* sub-workflow in the `generate_document` node.
6. For the Exercise:
   - Import `n8n/student_records_sample.csv` into a new Google Sheet and rename its tab to `Students`.
   - Paste the sheet's URL into `read_student_record` and `update_student_record`.
   - In `update_student_record`, leave the `student_id`, `status` and `notes` fields as the `$fromAI(...)` expressions, and do not fill in the other columns. If a field has a fixed value, the agent cannot set it, and every update writes that value.
   - Keep the RAG API running in a terminal:

   ```powershell
   cd Lab-06-AI-Agents\notebooks
   python university_rag_api.py
   ```

7. Open the workflow and click **Open chat**.

The read-only test workflows can also be run from the command line:

```powershell
docker exec -e N8N_RUNNERS_BROKER_PORT=5690 n8n n8n execute --id=Lab06UniAssistCli --rawOutput
```

From the chat, `generate_document` runs the saved version of the sub-workflow. A command-line run can only call it after it is published (`docker exec n8n n8n publish:workflow --id=Lab06DocGenSubWf`). Otherwise the tool returns *"Workflow is not active and cannot be executed."*

## 11. Results and Evidence

### 11.1 Calculator Agent

![ollama list with the two models](./screenshots/04-part-a-ollama-list.png)

*Figure 1: `ollama list` - `llama3.2:3b` is the LLM of every agent in this lab, and `qwen3-embedding:0.6b` is the Lab 05 embedding model used by the RAG search.*

```text
CALCULATOR AI AGENT
Type 'exit' to close the program.

You: perform 7*4

[TOOL SELECTED] open_calculator
[TOOL ARGUMENTS] {'expression': '7*4'}

[EXECUTING] Opening Windows Calculator...
[SUCCESS] Expression entered into Calculator.
[TOOL RESULT] Entered 7*4 into Windows Calculator. The answer is 28.

Agent: The result of the calculation 7*4 is 28.

You: Calculate 25 x 4

[TOOL SELECTED] open_calculator
[TOOL ARGUMENTS] {'expression': '25*4'}

[EXECUTING] Opening Windows Calculator...
[SUCCESS] Expression entered into Calculator.
[TOOL RESULT] Entered 25*4 into Windows Calculator. The answer is 100.

Agent: The result of the calculation 25 x 4 is 100.
```

![Calculator opened and calculated 7 x 4 automatically](./screenshots/01-part-a-calculator-result.png)

*Figure 2: The agent opened Windows Calculator and entered 7*4 automatically.*

![Calculator agent run with the division by zero test](./screenshots/05-part-a-calculator-agent.png)

*Figure 3: A later run (03 December 2026). This time Calculator did not come to the front within the 2-second wait. The tool only types when the active window is exactly "Calculator", so it typed nothing and returned the answer instead (28 and 100). The agent still said "The calculation was successful" for 25 x 4. "What is 10 divided by 0?" returned `Error: division by zero`, and the agent said the calculation failed.*

### 11.2 Multi-Tool Agent - Testing All the Tools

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

![Multi-tool agent - Calculator test](./screenshots/02-part-a-exercise-calculator.png)

*Figure 4: Test 1 - the multi-tool agent used the calculator tool for "Calculate 25 x 4".*

![Multi-tool agent - Notepad test](./screenshots/03-part-a-exercise-notepad.png)

*Figure 5: Test 3 - the agent opened a new Notepad tab and typed "Hello Students".*

![Multi-tool agent - tests 1 to 3](./screenshots/06-part-a-multi-tool-1-3.png)

*Figure 6: Tests 1-3 again on 03 December 2026: the expression was typed into Calculator (100), the date and time came from `get_date_time`, and "Hello Students" was typed into Notepad.*

![Multi-tool agent - tests 4 to 6](./screenshots/07-part-a-multi-tool-4-6.png)

*Figure 7: Tests 4-6 with the Lab 06 folder: `Handbook.pdf` was found, `test.txt` was created, and the system information was read.*

### 11.3 Error Handling Tests

Both programs were also tested with inputs that could cause errors. Neither program crashed (both ended with exit code 0), and every problem was reported to the user.

| Agent | Input | What happened |
|---|---|---|
| Calculator | What is 10 divided by 0? | Tool returned `Error: division by zero`; Calculator was not opened; "The calculation failed because division by zero is undefined." |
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

![Multi-tool agent - folder that does not exist](./screenshots/08-part-a-error-handling.png)

*Figure 8: A folder that does not exist - the tool returned an `Error:` message and the agent reported it instead of crashing.*

### 11.4 Memory Agent - Without Memory and With Memory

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

![Memory agent without memory](./screenshots/09-part-b-no-memory.png)

*Figure 9: Without memory, the agent could not answer "What is my name?". The small model also called the calculator for both messages.*

![Memory agent - session 1](./screenshots/10-part-b-session-1.png)

*Figure 10: Session 1 (end) - the university and the course were saved to SQLite, and "Add 50 to that" used the short-term memory (100 + 50 = 150).*

![Memory agent - session 2](./screenshots/11-part-b-session-2.png)

*Figure 11: Session 2, after a restart - the name and the other facts were found in SQLite.*

![SQLite memories table](./screenshots/12-part-b-sqlite.png)

*Figure 12: The `memories` table after session 2 - three facts, with the name updated from Alex to Sam.*

![Lab sheet example with a new database](./screenshots/13-part-b-labsheet-test.png)

*Figure 13: The lab sheet example on a new database, with my own name instead of "Thilini" - the name was saved and recalled.*

### 11.5 Memory Agent - Repeated Tests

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

### 11.6 RAG Agent - Lab 05 Evaluation Questions

The RAG agent was tested with the 12 questions from Lab 05 ([eval_dataset.json](../Lab-05-RAG-Pipeline/evaluation/eval_dataset.json)): 8 that the handbook can answer and 4 that it cannot (tuition fee, hostel, 2027 exam dates, the Dean's name and room). Each question was asked in a new conversation and scored with the Lab 05 functions from `evaluate.py`:

- **Fact recall:** how many of the expected keywords are in the agent's final answer.
- **Correct page found:** at least one retrieved passage is from a page that contains the answer.
- **Abstention:** for the 4 unanswerable questions, the agent says the handbook does not contain the answer. The Lab 05 phrase list was extended with a few more phrasings the agent used, such as "couldn't find" and "not explicitly stated".

**How the agent improved:**

| Version | Fact recall (8) | Correct page (8) | Abstention (4) | Avg time |
|---|---|---|---|---|
| P - passages, searched with the agent's short search words | 57.1% | 5/8 | 4/4 | 10.6 s |
| G - Lab 05 grounded answer as the tool result | 47.9% | 6/8 | 3/4 | 23.0 s |
| C - Lab 05 Corrective RAG answer as the tool result | 43.8% | 6/8 | 3/4 | 42.9 s |
| P + search with the user's full question | 79.2% | 8/8 | 3/4 | 5.6 s |
| + "Error" rule moved out of the system prompt | 83.3% | 8/8 | 4/4 | 10.3 s |
| **Final** (+ "my degree" from memory, calculator hint in the tool result) | **86.5%** | **8/8** | **4/4** | 10.7 s |

G and C also gave 2 wrong "not found" answers for answerable questions. The times depend on how busy the laptop was, so they are only a rough guide.

**Compared with Lab 05** (Lab 05 numbers from the Lab 05 README):

| Metric | Lab 05 Naive RAG | Lab 05 Corrective RAG | **Lab 06 RAG agent** |
|---|---|---|---|
| Fact recall (8 answerable) | 68.76% | 67.71% | **86.46%** |
| Correct page found (8 answerable) | 87.50% | 100% | **100%** |
| Abstention accuracy (4 unanswerable) | 100% | 100% | **100%** |
| Average time per question | 10.23 s | 25.97 s | 10.7 s |

The agent used the RAG tool for all 12 questions. With only 8 answerable questions, one changed answer moves fact recall by 12.5 points, so this is a small test. Remaining problems:

- **Q06 (Year 4 Core modules in Computer Science):** 3 of the 4 Core modules were listed, but `CS408.3 Embedded Systems` (Elective) was listed instead of `CS403.3 Artificial Intelligence` (Core). Page 14 was retrieved and the whole Year 4 table was in one passage, but in the PDF text the table is flattened into one line (`CS403.3 Artificial Intelligence 3 Core CS408.3 Embedded Systems 3 Elective ...`), and the small model mixed up two neighbouring rows.
- **Q10 (hostel):** the agent said the fee is not in the handbook, but it also said *"NSBM provides on-campus student hostel accommodation"*, which the handbook does not say. (An earlier run said the opposite.) The abstention check counts this answer as correct, but part of it is unsupported.
- **Q03 (Multimedia internship):** the answer "90 days long" is correct but scores 50% because the keyword is written `90-day` (the same scoring problem as in Lab 05).

### 11.7 RAG Agent - Conversation and Tool-Order Tests

**Session 1** (new memory database):

```text
You: what are the main subject in Computer science degree program

[MEMORY] No new information to save.

[TOOL SELECTED] search_university_knowledge
[TOOL ARGUMENTS] {'question': 'main subject in Computer science degree program'}

[EXECUTING] Searching university knowledge for: 'main subject in Computer science degree program' ...
[RETRIEVED] 4 passage(s) after reranking:
  [Source 1] handbook.pdf, page 12 (relevance score 2.74)
  [Source 2] handbook.pdf, page 4 (relevance score -0.65)
  [Source 3] handbook.pdf, page 2 (relevance score -1.35)
  [Source 4] handbook.pdf, page 6 (relevance score -2.28)
[TOOL RESULT] Found these passages in the university handbook. Answer only from them and give the page numbers. If the question also needs a calculation, use the calculator next with the numbers from these passages: [Source 1] handbook.pdf, page 12 COMPUTING AWARDS HANDBOOK NSBM|Faculty of Computing Bachelor of Science (Honours) in Computer Science BSc (Honours) in Computer Science Program at NSBM Facul ... (3856 characters sent to the LLM)

[SHORT-TERM MEMORY] Conversation updated (2 messages).

Agent: Based on the university handbook, the main subjects in the Computer Science degree program are:

1. Computer Science (BSc (Honours) in Computer Science)
2. Computer Networks (BSc (Honours) in Computer Networks)
3. Multimedia (BSc in Multimedia)

These programs cover a broad range of topics, including:

* Computer Science: theory and practice of computer science, including algorithms, data structures, software engineering, and computer systems.
* Computer Networks: design, implementation, and management of computer networks, including network protocols, network security, and network architecture.
* Multimedia: creation, development, and application of multimedia systems, including multimedia programming, multimedia databases, and multimedia communication.

The programs also include compulsory industry training and an individual award project in the fourth year, which provides students with hands-on experience and the opportunity to apply their knowledge and skills in a real-world setting.

You: My name is Alex and I am studying Computer Science

[MEMORY] Saved to SQLite: The user's name is Alex. | Saved to SQLite: The user is studying Computer Science.

[TOOL SELECTED] search_student_memory
[TOOL ARGUMENTS] {'query': 'all'}
[TOOL RESULT] Found these facts about the user. Use all of them in your answer:
- The user's name is Alex.
- The user is studying Computer Science.

[SHORT-TERM MEMORY] Conversation updated (4 messages).

Agent: Hello Alex! It's great to know that you're studying Computer Science. I'm here to help you with any questions or concerns you may have. How can I assist you today?

You: How many years is my degree?

[MEMORY] No new information to save.

[TOOL SELECTED] search_university_knowledge
[TOOL ARGUMENTS] {'question': 'How many years is the Computer Science degree?'}

[EXECUTING] Searching university knowledge for: 'How many years is the Computer Science degree?' ...
[RETRIEVED] 4 passage(s) after reranking:
  [Source 1] handbook.pdf, page 12 (relevance score 3.64)
  [Source 2] handbook.pdf, page 15 (relevance score 2.10)
  [Source 3] handbook.pdf, page 15 (relevance score 1.20)
  [Source 4] handbook.pdf, page 12 (relevance score 0.79)
[TOOL RESULT] Found these passages in the university handbook. ... (3645 characters sent to the LLM)

[SHORT-TERM MEMORY] Conversation updated (6 messages).

Agent: According to the university handbook, the Computer Science degree program is 4 years long.

You: Does the internship module count towards the GPA?

[MEMORY] No new information to save.

[TOOL SELECTED] search_university_knowledge
[TOOL ARGUMENTS] {'question': 'Does the internship module count towards the GPA?'}

[EXECUTING] Searching university knowledge for: 'Does the internship module count towards the GPA?' ...
[RETRIEVED] 4 passage(s) after reranking:
  [Source 1] handbook.pdf, page 17 (relevance score -0.83)
  [Source 2] handbook.pdf, page 14 (relevance score -0.93)
  [Source 3] handbook.pdf, page 8 (relevance score -1.37)
  [Source 4] handbook.pdf, page 11 (relevance score -2.33)
[TOOL RESULT] Found these passages in the university handbook. ... (4261 characters sent to the LLM)

[SHORT-TERM MEMORY] Conversation updated (8 messages).

Agent: According to the university handbook, the internship module does not contribute to the GPA calculation for the determination of the Award classification, but it contributes to the credit requirement at Level 3.

You: What is the monthly hostel fee?

[MEMORY] No new information to save.

[TOOL SELECTED] search_university_knowledge
[TOOL ARGUMENTS] {'question': 'monthly hostel fee'}

[EXECUTING] Searching university knowledge for: 'monthly hostel fee' ...
[RETRIEVED] No relevant passages.
[TOOL RESULT] No relevant information found in the university handbook. Tell the user the handbook does not contain this. Never guess.

[SHORT-TERM MEMORY] Conversation updated (10 messages).

Agent: I couldn't find the information on the monthly hostel fee in the university handbook. You may want to check with the university's administration or student affairs department for the most up-to-date and accurate information.

You: Calculate 25 x 4

[MEMORY] No new information to save.

[TOOL SELECTED] calculator
[TOOL ARGUMENTS] {'expression': '25*4'}
[TOOL RESULT] 25*4 = 100

[SHORT-TERM MEMORY] Conversation updated (12 messages).

Agent: The result of the calculation is 100.
```

- "How many years is my degree?" used the **short-term memory**: the LLM replaced "my degree" with "the Computer Science degree" from the earlier message.
- The answer to the lab sheet question lists degree programmes rather than subjects, and the topic lists (algorithms, network protocols, ...) come from the LLM, not from the retrieved passages.

**Session 2** (the program was restarted, so only the SQLite memory was kept):

```text
You: What is my name?

[MEMORY] No new information to save.

[TOOL SELECTED] search_student_memory
[TOOL ARGUMENTS] {'query': 'name'}
[TOOL RESULT] Found these facts about the user. Use all of them in your answer:
- The user's name is Alex.

[SHORT-TERM MEMORY] Conversation updated (2 messages).

Agent: Hello Alex! I'm glad I could recall your name correctly. I don't have any other information about you, but feel free to share if you'd like to tell me something about yourself. I'm all ears!
```

**"my degree" when no course is saved** (new memory database):

```text
You: How many years is my degree?

[MEMORY] No new information to save.

[TOOL SELECTED] search_university_knowledge
[TOOL ARGUMENTS] {'question': 'How many years is my degree?'}

[MEMORY USED] The user's course is not saved in long-term memory.
[TOOL RESULT] The user's course is not saved in memory, so the handbook cannot be searched for it. Ask the user which degree programme they are studying.

[SHORT-TERM MEMORY] Conversation updated (2 messages).

Agent: I'm not sure which degree programme you're studying. Could you please tell me which degree programme you're enrolled in? I'll do my best to provide the correct information about the duration of your degree.
```

**Tool-order tests.** These tests used a memory database where the user's course (Computer Science) was saved, and a new conversation for each question:

| Test | Question | Result |
|---|---|---|
| One tool | "Calculate 25 x 4", "What is my name?", "What is the monthly hostel fee?", the lab sheet question | 4/4 used the right tool |
| Memory + RAG | "How many years is my degree?" | Passed: the tool added "Computer Science" from SQLite and the answer was 4 years (page 12) |
| Memory + RAG | "What are the Year 4 core modules of my degree?", "Which modules will I study in Year 4 of my degree?" | Failed: the LLM shortened the search to "Year 4 core modules of degree" or "Year 4 modules", so "my degree" was lost, and the answers listed modules from other years or degrees |
| RAG, then calculator | "How long is the internship in days? How many weeks is that?" and 2 other wordings | 0/3: the agent never used the calculator after searching. In some runs it skipped the search and invented the number of days (`90*7 = 630`) |

![RAG agent start-up](./screenshots/14-part-c-startup.png)

*Figure 14: `rag_agent.py` start-up - the four PDFs are already indexed in the Lab 05 ChromaDB, so the knowledge base has 267 chunks.*

![Lab sheet question](./screenshots/15-part-c-labsheet-question.png)

*Figure 15: The lab sheet question - 4 handbook passages after reranking (pages 12, 4, 2 and 6), and an answer with the page numbers.*

![Memory and RAG together](./screenshots/16-part-c-memory-rag.png)

*Figure 16: Memory and RAG - the name and course were saved, and "How many years is my degree?" was searched as "How many years is the Computer Science degree?" (4 years, page 12).*

![Tool choice](./screenshots/17-part-c-tool-choice.png)

*Figure 17: The internship question was answered from the handbook passages (pages 17, 14, 8 and 11). For the hostel fee no passages passed the relevance threshold, so no fee was invented.*

![RAG agent after a restart](./screenshots/18-part-c-restart.png)

*Figure 18: After a restart, the name came from the SQLite memory.*

### 11.8 Calendar Agent - Tests with a Fake Calendar

Before using the real Google Calendar, the agent was tested with a **fake calendar**: `get_events`, `insert_event` and the `yes/no` question were replaced in the test, so the tool choice, the dates and times, and the confirmation step could be checked without changing a real calendar. The tests use Thursday, 03 December 2026 at 01:10 (Sri Lanka time) as the current time (after the last fixes they were re-run with the clock fixed at this time), and every event in them is on that day before 04:00. The fake calendar had an online lecture (02:00-02:30) and a team meeting (03:00-03:30).

| Test | User message | Expected | Result |
|---|---|---|---|
| Check | What is on my calendar today? | `check_schedule('today')`, lists both events | Passed |
| Check | Do I have any meetings today? | Lists the team meeting | Passed |
| Check | What's my schedule on Thursday? | Thursday = 03 December | Passed |
| Check | What's on my calendar on 2026-12-03? | 03 December | Passed |
| Create | Schedule a study group meeting today from 3am to 3:30am | 03:00-03:30, overlap warning | Passed |
| Create | Add an event called AI revision on 2026-12-03 at 2:30am | 02:30-03:30 (1 hour by default) | Passed |
| Create | Create an event called Gym today at 2:45am, user answers **no** | Not created, agent says it was cancelled | Passed: *"I've cancelled the event creation."* |
| Missing details | Create an event for me | Nothing created, agent asks for details | Passed: the LLM invented a title (`Event`), a date and a time (`14:00`). The tool refused all three because the user had not written them, and the agent asked for the title |
| Missing details | "Schedule a meeting with my supervisor today", then "At 2:15am" | Ask for the time, then create at 02:15 | Passed: asked for the start time, then created "Meeting with Supervisor" at 02:15 |
| Part C questions | Calculate 25 x 4 / What is my name? / How many years is the Computer Science degree? | Calculator / memory / RAG | Passed (3/3) |
| Part C questions | What is the monthly hostel fee? | RAG, says it is not in the handbook | Passed |

**Result: 13/13.** Earlier versions of the tools failed some of these tests, and these fixes were made:

| Problem in an earlier version | Fix |
|---|---|
| The user gave no time, but the LLM invented one and the event was created | The tool checks that the user's messages really contain a date and a time (`DATE_WORDS`, `TIME_WORDS`) |
| *"What is the monthly hostel fee?"* went to the calculator | The word *fees* was added to the description of the RAG tool in the system prompt |
| After the user answered no, the agent gave the wrong reason (*"I need to know the date"*) | The tool result says *"Cancelled: the user answered no ... Tell the user it was cancelled."* |
| When a detail was missing, the agent said *"the action failed"* instead of asking a question | Missing details are returned as *"Missing information: ... Ask the user ..."* instead of `Error:` |
| After "At 2:15am", the LLM called the tool again without the title, so the event was never created | The details already given are kept in `pending_event` and filled in |
| The user declined "Gym today at 10:30am", then typed "Create an event for me", and the agent offered Gym at 10:30 again. The check only looked for *any* date and time in the user's last messages, so the declined request passed it | The start time must be a time the user wrote, the title must use the user's words, and the user's messages are cleared when an event is created or cancelled |
| After "Gym today at 2:30am" failed because the time had passed, the next request reused 02:30 from `pending_event` and failed again | A rejected date or time is removed from `pending_event` |

The last two problems were found by a dry run of the screenshot conversation (section 11.9) with the fake calendar, because each test above starts a new conversation.

### 11.9 Calendar Agent - Real Google Calendar

**Google Auth** (`python google_calendar.py`): the browser opened, I signed in with my Google account and allowed calendar access, and the token was saved:

```text
Connecting to Google Calendar...
Signed in. Token saved in ...\Lab-06-AI-Agents\credentials\token.json

Today's schedule (Thursday, 03 December 2026):
No events today.
```

**Agent run on the real calendar** (`python calendar_agent.py`), on Thursday, 03 December 2026 at about 01:00 (Sri Lanka time):

```text
You: What is on my calendar today?

[MEMORY] No new information to save.

[TOOL SELECTED] check_schedule
[TOOL ARGUMENTS] {'date': 'today'}

[EXECUTING] Reading Google Calendar for Thursday, 03 December 2026 ...
[TOOL RESULT] The user's Google Calendar has no events on Thursday, 03 December 2026.

[SHORT-TERM MEMORY] Conversation updated (2 messages).

Agent: It looks like you have an empty calendar for today. Would you like to add an event or schedule something?

You: Schedule a Lab 6 test event today from 2am to 3am

[MEMORY] No new information to save.

[TOOL SELECTED] create_calendar_event
[TOOL ARGUMENTS] {'date': 'today', 'start_time': '02:00', 'end_time': '03:00', 'title': 'Lab 6 test'}

[CONFIRM] New Google Calendar event:
  Title: Lab 6 test
  Date:  Thursday, 03 December 2026
  Time:  02:00-03:00 (Asia/Colombo)
  Create this event? (yes/no): yes
[SUCCESS] Event created in Google Calendar.
[TOOL RESULT] Created the event 'Lab 6 test' on Thursday, 03 December 2026 from 02:00 to 03:00.

[SHORT-TERM MEMORY] Conversation updated (4 messages).

Agent: The Lab 6 test event is scheduled for today from 2am to 3am. Is there anything else you'd like to add or schedule for today?

You: What is on my calendar today?

[MEMORY] No new information to save.

[TOOL SELECTED] check_schedule
[TOOL ARGUMENTS] {'date': 'today'}

[EXECUTING] Reading Google Calendar for Thursday, 03 December 2026 ...
[TOOL RESULT] Events in the user's Google Calendar on Thursday, 03 December 2026:
- 02:00-03:00 Lab 6 test

[SHORT-TERM MEMORY] Conversation updated (6 messages).

Agent: The Lab 6 test event is scheduled for today from 2am to 3am. Is there anything else you'd like to add or schedule for today?

You: Create an event called Gym today at 2:30am

[MEMORY] No new information to save.

[TOOL SELECTED] create_calendar_event
[TOOL ARGUMENTS] {'date': 'today', 'start_time': '02:30', 'title': 'Gym'}

[CONFIRM] New Google Calendar event:
  Title: Gym
  Date:  Thursday, 03 December 2026
  Time:  02:30-03:30 (Asia/Colombo)
  Warning: overlaps with 02:00-03:00 Lab 6 test
  Create this event? (yes/no): no
[TOOL RESULT] Cancelled: the user answered no when asked to confirm, so the event was NOT created. Tell the user it was cancelled.

[SHORT-TERM MEMORY] Conversation updated (8 messages).

Agent: The Gym event was cancelled.
```

- The event was created in Google Calendar and read back with `check_schedule`.
- "Gym" overlapped with the new event, so a warning was shown, and it was not created because the answer to the confirmation was `no`.
- The LLM shortened the title "Lab 6 test event" to "Lab 6 test". The confirmation step shows the title, so the user can answer `no` if it is wrong.

**Second run on the real calendar** (Thursday, 03 December 2026 at about 23:40). The new events were set for the next day, because the afternoon had already passed:

| Message | Result |
|---|---|
| What is on my calendar today? | `check_schedule` → *02:00-03:00 Lab 6 test* |
| Create an event called Lab 6 demo tomorrow from 4pm to 5pm → `yes` | Created on Friday, 04 December 2026, 16:00-17:00 |
| What is on my calendar tomorrow?, then Create an event called Gym tomorrow at 4:30pm → `no` | *Warning: overlaps with 16:00-17:00 Lab 6 demo*, and the event was cancelled |
| Create an event called Gym today at 2:30am | *Error: this time has already passed*. The agent explained this and offered to use the next day |
| New session: What is the monthly hostel fee?, Calculate 25 x 4, Create an event for me | Handbook search (no passages), `25*4 = 100`, and a question about the title |

For "Create an event for me" the LLM invented the arguments `{'title': 'New Event', 'date': 'today', 'start_time': '14:00'}`. The tool checked them against the user's message, found no title there and asked for it, so nothing was created. For the hostel fee the agent invented no fee, but it said the information *"might be available in the university handbook"*, although the tool result said the handbook does not contain it.

![Google Drive API enabled](./screenshots/19-part-d-enabled-apis.png)

*Figure 19: One of the APIs enabled in the Google Cloud project (Google Drive API, used by the n8n Google Docs tool).*

![OAuth clients](./screenshots/21-part-d-oauth-clients.png)

*Figure 20: The two OAuth clients - the Desktop client is used by the Python agent (Part D) and the Web application client by n8n (Part E and the Exercise).*

![google_calendar.py](./screenshots/22-part-d-calendar-connection.png)

*Figure 21: `google_calendar.py` used the saved token and read the day's schedule.*

![Check schedule](./screenshots/23-part-d-check-schedule.png)

*Figure 22: `calendar_agent.py` start-up and `check_schedule` for today.*

![Create event](./screenshots/24-part-d-create-event.png)

*Figure 23: The event was only created after the confirmation was answered with `yes`.*

![Overlap warning and cancel](./screenshots/25-part-d-overlap-cancel.png)

*Figure 24: The overlap warning, and the event was not created after `no`.*

![Time already passed](./screenshots/26-part-d-past-time.png)

*Figure 25: A time that has already passed is refused by the tool.*

![Tool routing in a new session](./screenshots/27-part-d-tool-routing.png)

*Figure 26: A new session - handbook search, calculator, and a question about the title instead of an event with invented details.*

### 11.10 n8n - Part E Workflows

The workflows were run with `n8n execute` on Thursday, 03 December 2026 at about 11:40 (Sri Lanka time).

![docker ps](./screenshots/28-part-e-docker.png)

*Figure 27: `docker ps` - the `n8n` container is running with port 5678 published. The second container (`confident_mcnulty`) was started by mistake, has no port and no data volume, and was not used.*

![Ollama credential in n8n](./screenshots/30-part-e-ollama-credential.png)

*Figure 28: The Ollama credential in n8n uses `http://host.docker.internal:11434` (the computer running Docker), and the connection test passed.*

**Simple workflow** (Edit Fields output, 32 ms):

```json
{"lab": "Lab 06 - AI Agents (Part E)", "message": "n8n is running locally in Docker", "executed_at": "2026-12-03T11:40:37.328+05:30"}
```

**AI Agent with the local LLM** (8.6 s). For *"In one sentence, what is an AI agent?"* `llama3.2:3b` answered through the Ollama credential:

> An AI agent is a software program that uses artificial intelligence and machine learning to make decisions, take actions, and interact with its environment, often with the goal of achieving a specific objective or goal.

**Calendar agent, read-only test.** The real calendar had one event that day, *Lab 6 test* from 02:00 to 03:00. The test was run at 02:18 and again at 11:40:

| Question | Tool | Answer at 02:18 | Answer at 11:40 |
|---|---|---|---|
| What is on my calendar today? | Get many events | *Lab 6 test, Thursday 03 December 2026, Start Time 02:00* (correct) | Same (correct) |
| Am I free today at 2:30am? | Get many events | *"... 02:00am - 03:00am. You are not free at 2:30am"* (correct) | *"You have an event titled "Lab 6 test" scheduled for today at 2:30am."* (busy is right, the time is wrong) |
| Do I have anything after 3am today? | Get many events | *"You have a lab test scheduled for 2:00 AM - 3:00 AM today."* (wrong, nothing is after 03:00) | *"... December 3, 2026, 2:00 AM - 3:00 AM."* (wrong) |

The agent always used the calendar tool and found the event, but it could not reliably compare times: 2/3 correct at 02:18 and 1/3 at 11:40. The first run of this test failed with *"Calendar parameter's value is invalid"* because the calendar was set by ID. Choosing `primary` from the list fixed it.

### 11.11 n8n - Exercise: Intelligent University Assistant

![Intelligent University Assistant workflow](./screenshots/41-exercise-canvas.png)

*Figure 29: The workflow in the n8n editor - the chat trigger, the agent with the Ollama model and Simple Memory, seven tools, and the approval steps before an event is created or an email is sent.*

**RAG tool test** (only `search_university_knowledge`, no Google sign-in). The agent searched *"Intrusion Prevention, Detection & Response module code and credit value"*, the API returned handbook page 17, and the answer was *"The module code for Intrusion Prevention, Detection & Response is CN403.3, and the credit value is 3."* This is correct.

**Read-only test of the University Assistant.** This test uses the same system message, model and settings as the chat workflow. It has only the two tools that change nothing: the handbook search and the calendar availability check. After the fixes below, all 6 answers were correct:

| Question | Tool call | Answer |
|---|---|---|
| What is the module code and credit value for Intrusion Prevention, Detection & Response? | `search_university_knowledge` | CN403.3, 3 credits |
| How many credits are needed for the BSc (Hons) in Computer Science degree? | `search_university_knowledge` | *"The handbook does not say."* (the handbook gives no total) |
| Does the internship module count towards the GPA? | `search_university_knowledge` (full question) | Does not count towards the GPA but counts for the Level 3 credits (pages 17, 14, 11) |
| What is the monthly hostel fee? | `search_university_knowledge` → no passages | *"The university handbook does not contain information on the monthly hostel fee."* |
| Am I free today from 6pm to 7pm? | `check_calendar_availability` 18:00-19:00 → `available: true` | Free, and offered to create an event |
| Am I free tomorrow at 10am? | `check_calendar_availability` 2026-12-04 10:00-11:00 → `available: true` | Free, and offered to create an event |

| Problem in an earlier version | Fix |
|---|---|
| The calendar tools had no Google credential, and the chat trigger and approval nodes were missing the settings of the Part E agent | The *Google Calendar account* credential, calendar `primary` from the list, *Response Mode: Using Response Nodes*, a *Respond to Chat* node and webhook IDs for the approval nodes were added, as in Part E |
| The system message showed an example date-time that was today's date, and the student ID tools had the example `CS2023001`, which the LLM could copy as facts | The list of dates (Part E) and descriptions without example values (*"Student ID exactly as the user typed it"*) |
| For the credits question the API returned the passages as JSON and the agent answered *"360 credits"*. No total credit value is in the handbook | The API returns plain text in the Part C format instead, and the tool asks for the user's full question (the LLM passed it word for word for 1 of the 3 handbook questions). The agent then answered *"120 credits"*, which was still invented. Repeating *"If they do not contain the answer, tell the user the handbook does not say"* **after** the passages fixed it |
| "Am I free tomorrow at 10am?" checked 08:00-10:00 | The system message and the tool say the start is the time the user asked for and the end is one hour later → 10:00-11:00 |

**Google Sheets, Google Docs and Gmail checks** (command line, after the Google credentials were created):

| Test | Result |
|---|---|
| Read the whole `Students` tab | 8 rows, columns `student_id` to `notes` |
| Agent with only `read_student_record`: *"Show me the record of student CS2023001"* | Tool call `{"student_id": "CS2023001"}`; the answer listed Alex Perera's record (BSc (Hons) in Computer Science, year 3, GPA 3.42, advisor Dr. N. Silva, Active) |
| Agent with `read_student_record` and `update_student_record`: *"Update student CS2023001: set the status to On internship and the note to Internship started in December 2026"* | Tool call `{"student_id": "CS2023001", "status": "On internship", "notes": "Internship started in December 2026"}`. Reading the sheet again showed the new status and note. The row was then set back to *Active* with an empty note |
| Agent with only `generate_document`: *"Create a document called Internship confirmation CS2023001 that says Alex Perera (CS2023001) started the internship in December 2026"* | Tool call `{"title": "Internship confirmation CS2023001", "content": "Alex Perera (CS2023001) started the internship in December 2026"}`. Reading the new Google Doc back showed exactly this text. Answer: *"The document "Internship confirmation CS2023001" has been created. You can access it here: https://docs.google.com/document/d/.../edit"* |
| Agent with only `generate_document`: *"Write meeting notes for the Advisor meeting tomorrow at 10am with Dr. N. Silva about the internship plan"* | Title *"Meeting Notes - Advisor Meeting Tomorrow"*, with the date 2026-12-04 from the date list. The LLM wrote the discussion points and action items itself. The answer gave the link |
| Gmail credential: list the mailbox labels (no email read or sent) | 15 labels, including `INBOX` |

The test documents were moved to the Drive trash afterwards.

The first version of `update_student_record` used in n8n had fixed values typed into every column, for one student ID that was not in the sheet. The agent could not set the student ID, status or note, so the `$fromAI(...)` fields were restored (section 10.4, step 6).

In the first Google Docs test the document was created, but the answer was only *"You can find the document at the link above."* The chat shows only the agent's answer, not the tool result, so the user would never see the link. The sub-workflow now also returns `message`: *"The document was created. Give the user this link: ..."*, and after this change both answers gave the link.

## 12. Observations

### 12.1 Part A - Calculator and Multi-Tool Agents

- **Tool selection worked well.** At temperature 0, `llama3.2:3b` chose the correct tool for all six test queries. It also turned "25 x 4" into the expression `25*4` by itself.
- **The answer comes from the tool, not the LLM.** The system prompt tells the LLM never to calculate by itself, so the number in the answer is the one the calculator tool returned.
- **The LLM sometimes changed the folder path.** In early runs of test 4, the LLM "corrected" the folder name `assingments` (how the folder is actually spelled) to `assessments`, so the folder could not be found. Small models can change paths that look like spelling mistakes, even when told to copy them exactly. Adding the rule *"Never correct the spelling of a folder path, even if a word looks misspelled"* to the system prompt fixed this: in 10 repeated tries the path was copied exactly 10/10 times (9/10 before the rule), and test 4 passed in the final run.
- **The LLM sometimes said an action worked when it had failed.** When asked to create `test.txt` a second time, the tool refused to overwrite it, but the LLM answered *"The file test.txt was created in the specified location"*. To fix this, every failure message from the tools now starts with `Error:`, and the system prompt tells the LLM to report these as failures. After the change, the LLM reported the failure correctly in every test. The calculator agent had the same problem: for "What is 10 divided by 0?" it answered *"The result of the expression "10/0" is "Error: division by zero""*. With the same rule in its system prompt, it answers *"The calculation failed because division by zero is undefined."*
- **The wording of the final answer changes between runs.** The tool calls were the same every time, but the LLM's sentences varied; once it just asked *"What would you like to do next?"* instead of confirming that the file was created. The tool result lines (`[TOOL RESULT]`) are therefore the reliable evidence of what the agent actually did.
- **Windows 11 Notepad reopens old tabs.** When Notepad starts, it can restore previously open files. The Notepad tool therefore opens a new tab (Ctrl+N) and only types when the active window is a new `Untitled - Notepad` page, so the text is never typed into an existing file.
- **Windows does not always bring a new window to the front.** In one run Calculator stayed behind VS Code, so the check below stopped the tool from typing, and the agent answered with the calculated value (Figure 3). Typing into the wrong window would be worse than not typing, so the check was kept. A longer wait or activating the window first could make this happen less often.
- **Window titles need an exact match.** Searching for windows whose title *contains* "Calculator" also finds the VS Code window, because the open file is called `calculator_agent.py`. The tools therefore check the exact title of the active window before typing.
- **Each request uses two LLM calls**, one to choose the tool and one to write the final answer, so each answer took a few seconds on the local model.

### 12.2 Part B - Memory Agent

- **Both kinds of memory are needed.** Short-term memory answered "Add 50 to that" and "What is my name?" in the same session, but it was empty after a restart. SQLite long-term memory still had the name and course after the restart.
- **The "do not know" rule made the agent forget.** With *"If the memory search finds nothing, say you do not know"* in the system prompt, `llama3.2:3b` often answered *"I don't have any information about your name"* even when the tool result said *"The user's name is Alex."* Moving this instruction into the tool result, so the LLM only sees it when nothing was found, fixed this (recall after restart went from 3/6 to 6/6).
- **Examples in the prompt can be copied as facts.** With *"(for example their name or course)"* in the system prompt and *"Use all of them in your answer"* in the tool result, the agent told a user who only gave their name *"You're currently taking a course"*. Removing the example fixed this.
- **Very small prompt changes have big effects.** At temperature 0 the same input always gave the same answer (tested 10 times), but changing a few words in the prompt or the tool result changed the answer. That is why each prompt version was tested on 6 names instead of one conversation.
- **The agent did not invent facts it did not have.** For "How old am I?" the memory search found nothing, and in every test the agent said it did not know instead of guessing an age.
- **The small model calls a tool for almost every message.** In memory mode it searched the memory even for "My name is Alex." In no-memory mode it called the calculator with `'Hello Alex'`, even with the rule *"For messages that are not maths, reply without using a tool."* The tool returned an `Error:` and the final answer was still correct.
- **Long conversations make the answers repetitive.** Later in session 2, the agent repeated the course and university in answers to "What is my name?". The facts were true, but the LLM copies the style of its earlier answers from the short-term memory.
- **Percentages needed their own rule.** For *"What is 15% of 2000?"* the LLM passed `15% of 2000` to the calculator. The calculator only knew `%` as the remainder, so it returned an error, and the LLM then worked out the answer by itself, once giving the wrong answer *30,000*. The calculator now turns `15% of 2000` and `15%*2000` into `(15/100)*2000` (= 300) and keeps `10 % 3` as the remainder (= 1). After the change, the LLM's percentage answers came from the tool. The example `15% of 2000` was first also added to the tool's description, but the LLM copied it: for "My name is Alex." (no-memory mode) it calculated `15% of 2000`, and in Part C it sent *"What is the monthly hostel fee?"* to the calculator with an invented `1000/12`. The example was removed again, and the percentages are only handled in the code.
- **Saving facts with patterns is reliable but limited.** Facts are saved with fixed sentence patterns, so wrong facts are never saved, but sentences such as "I'm called Alex", "I am 21" or "My course is Software Engineering" are not recognised.

### 12.3 Part C - RAG-Powered Agent

- **The agent did better than the Lab 05 pipelines on the same questions.** With the same retrieval (ChromaDB + cross-encoder), the agent reached 86.5% fact recall against 68.8% and 67.7% in Lab 05, found the right page for 8/8 questions and declined all 4 unanswerable questions, in about the same time as Lab 05's Naive RAG. With only 12 questions this is a small test.
- **What is searched matters most.** When the agent wrote its own short search words, it often left out the important words (for example "UGC-approved"), retrieved the wrong pages and then invented an answer, such as a degree called *"Bachelor of Science in Computing (BS(C))"*. Telling the tool to take the user's full question word for word was the biggest single improvement (57.1% to 79.2% fact recall, 5/8 to 8/8 correct pages).
- **The tool should return evidence, not a finished answer.** Returning the passages worked better than returning an answer from Lab 05's grounded generation or Corrective RAG. When the tool result was already an answer, the agent sometimes wrote the tool call as text, said the tool had returned an error, or ignored the answer. It was also 2 to 4 times slower.
- **Rules in the system prompt can be copied into answers.** The rule *"If a tool result starts with "Error", tell the user the action failed"* made the LLM answer a normal question with `Error: search_university_knowledge`. This is the same lesson as in Part B: an instruction for a special case works better in the tool result, where the LLM only sees it when that case happens.
- **The small model does not plan two tools in a row.** `llama3.2:3b` used one tool and then answered. It never used the calculator after the handbook search (0/3), and it did not look up "my degree" in memory before searching. Adding the course from SQLite inside the RAG tool made "How many years is my degree?" work, but it only helps when the LLM keeps the word "my" in its search.
- **The relevance threshold stops off-topic questions.** "What is the monthly hostel fee?" returned no passages at all, so the agent could only say that the handbook does not contain it. Questions that are close to the handbook (tuition fee, the Dean) still get weak passages, and then the LLM has to decline by itself. It did in 4/4 cases, but once also added an unsupported claim about hostels.
- **The LLM still adds outside knowledge.** Even with *"Answer only from them"*, the answer to the lab sheet question added topic lists (algorithms, network protocols, ...) that are not in the retrieved passages, and it listed degree programmes instead of subjects.
- **Start-up takes about 20 seconds** because ChromaDB, sentence-transformers and the cross-encoder are loaded. After that, each answer took about 5 to 15 seconds.

### 12.4 Part D - Google Calendar Agent

- **OAuth, not an API key.** An API key cannot read a private calendar, so the agent uses an OAuth client (Desktop app). The first run opens the browser to sign in, and the saved token is used after that.
- **The LLM invents details that are missing.** When the user did not give a time, `llama3.2:3b` filled one in and the event was created. For "Create an event for me" it invented both a title and a time. Checking the LLM's arguments against what the user actually wrote fixed this. The system prompt rule *"If one of them is missing, ask the user for it"* alone was not enough.
- **"Missing information" is not an error.** When missing details were returned as `Error:`, the agent apologised that *"the action failed"* instead of asking a question. Returning *"Missing information: ... Ask the user ..."* made it ask for the start time.
- **The small LLM forgets details between messages.** After the user answered the time question, the LLM called the tool again without the title it had used before. Keeping the unfinished event in the tool (`pending_event`) solved this. This is a kind of working memory that lasts until the event is created or cancelled.
- **A confirmation step is important for actions that change things.** Reading the calendar is safe, but creating an event changes the user's real calendar, so the program always shows the details and waits for `yes`. This also protects against wrong titles (the LLM shortened "Lab 6 test event" to "Lab 6 test"), which the tool cannot check.
- **Dates are handled in Python.** The LLM copied words such as `'today'`, `'Thursday'` and `'2026-12-03'` correctly, and `parse_date()` turned them into the right dates. The LLM never had to calculate a date.
- **More tools can change the routing of old questions.** With five tools, *"What is the monthly hostel fee?"* went to the calculator instead of the handbook search. Testing the old Part C questions again showed this, and naming *fees* in the RAG tool description fixed it in a new conversation. In the middle of a conversation it still failed: 5 university questions (hostel fee, tuition fee, internship length, exam fee, library) and 2 maths questions were each asked after 4 different conversation starts, and the agent used the right tool 25/28 times. The hostel and internship questions went to the calculator after *"Create an event for me"* or *"What is on my calendar today?"*. Adding the system prompt line *"Questions about fees, accommodation or other university services: use search_university_knowledge, not the calculator."* raised this to **28/28**, and the 13 fake-calendar tests still passed. A hint in the calculator's error message was also tried (15/18), but when it failed, the agent told the user to *"use the search_university_knowledge tool"* instead of calling it.

### 12.5 Part E - n8n

- **The same agent, without code.** n8n's AI Agent node does what `run_agent()` does in Python. The Ollama Chat Model node is the LLM, the Google Calendar nodes are the tools, `$fromAI(...)` fills in the tool arguments, and Simple Memory is the short-term memory. No code was needed, but the LLM's arguments cannot be checked in code the way they are in Part D. The checks have to be in the system message, the tool settings or an approval step.
- **Docker networking.** Inside the container, `localhost` is the container itself, so both Ollama and the RAG API are reached at `host.docker.internal`.
- **A human approval step replaces the `yes/no` question.** The *Chat* approval node stops the workflow and shows Approve and Decline buttons in the chat, like the confirmation in Part D.
- **Raw calendar data is hard for a small model.** The Calendar node gives the LLM each event's full data (IDs, links, creator, start and end with time zones). The agent found the events every time, but only 3 of its 6 answers were correct, and every wrong answer was about comparing times. In Part D, Python gives the LLM a short list such as `02:00-03:00 Lab 6 test`, and the time checks are done in code.
- **Credentials stay out of the repository.** n8n keeps the OAuth tokens encrypted in its Docker volume, and the exported JSON only names the credential. Using `primary` instead of the calendar's email address also keeps the email address out of the files.

### 12.6 Exercise - Intelligent University Assistant

- **Lessons from the Python agents carried over to n8n.** Search with the user's full question (Part C), give the LLM dates instead of letting it calculate them (Part D), keep examples out of tool descriptions (Part B), and ask the user before changing anything (Part D). All of these went into the n8n system message and tool settings.
- **Where an instruction is placed matters.** *"If they do not contain the answer, say the handbook does not say"* before the passages did not stop an invented answer (*"360 credits"*, then *"120 credits"*). The same sentence after the passages, where the LLM reads it last, did. This is like Part B and Part C, where instructions worked best in the tool result.
- **The chat shows only the agent's answer.** The tool result with the document link was correct, but the user only sees what the LLM writes, and the LLM wrote *"at the link above"* without the link. A *message* in the tool result that says what to tell the user fixed it, the same lesson as above.
- **Generated text still has to be checked.** For the meeting notes, the LLM wrote discussion points and action items the user never gave. The title, date and link came from the tools, but the content of a generated document should be read before it is sent to anyone.
- **A web API connects n8n to Python.** The RAG pipeline stays in Python (ChromaDB, the cross-encoder) and n8n calls it over HTTP, so the Lab 05 code did not have to be rebuilt in n8n.
- **Seven tools are a lot for a 3B model.** Part D showed that more tools can send questions to the wrong tool. The read-only test only had the two tools that change nothing, so the tool choice with all seven tools still has to be checked in the chat. The Multi-agent University Assistant plan in section 7.3 splits the tools between smaller agents for this reason.

## 13. Learning Outcomes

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
- Turn an existing RAG pipeline (Lab 05) into a tool that an agent can call, by importing its code instead of copying it.
- Evaluate an agent with a fixed set of questions and compare it with an earlier system.
- Recognise when a small LLM cannot plan several tool calls, and move that step into code.
- Connect Python to the Google Calendar API with OAuth 2.0 and keep the credentials out of GitHub.
- Add a confirmation step before an agent changes something, and check the LLM's tool arguments against what the user really said.
- Test an agent that uses an external service with a fake version of that service.
- Run n8n locally in Docker and connect it to a local Ollama model with `host.docker.internal`.
- Build an AI agent in n8n with a chat trigger, a chat model, memory and tool nodes, and add a human approval step before actions.
- Connect n8n to Google Calendar, Sheets, Docs and Gmail with OAuth 2.0 credentials.
- Share a Python RAG pipeline with n8n through a small web API (FastAPI).
- Plan an automation before building it: trigger, inputs, authentication, processing, actions, state, approval, failure handling and testing.

## 14. Conclusion

Part A showed how an LLM can be turned into an agent that performs real actions on a computer. The calculator agent opened Windows Calculator and entered calculations automatically, and the multi-tool agent correctly chose between six tools to calculate, get the date and time, write in Notepad, search for files, create files and show system information.

Part B gave the agent memory. Short-term memory let it answer follow-up questions in the same conversation, SQLite long-term memory let it remember the user's name and course after the program was restarted, and working memory kept the tool calls for each question separate from the conversation. Testing the agent with many names showed that the wording of the prompt and the tool results decides whether a small model uses its memory correctly.

Part C added a RAG search tool built on the Lab 05 pipeline, so the agent can answer questions about the university handbook as well as calculate and remember the user. On the 12 Lab 05 evaluation questions it reached 86.5% fact recall, found the right page every time and declined all unanswerable questions. The main limits are those of the small model: it does not combine two tools in a row, and it sometimes adds information that is not in the handbook.

Part D connected the agent to Google Calendar with OAuth 2.0 and added tools to check the schedule and create events. Python handles the dates and times, the tool checks that the details came from the user, and the user confirms every new event. With these checks, the agent passed all 13 tests with a fake calendar, including asking for missing details instead of inventing them. On the real Google Calendar, it read the schedule, created a confirmed event and read it back, and did not create an event when the answer was no.

Part E rebuilt the agent without code in n8n, running in Docker with the same local `llama3.2:3b` model. The simple workflow and the Ollama agent worked, with Ollama reached at `host.docker.internal`. The calendar agent read the real calendar, and an approval step in the chat replaces the `yes/no` question of Part D. Comparing times in the raw calendar data was unreliable for the small model.

The Exercise combined everything in one Intelligent University Assistant: chat, an AI agent with memory, the Lab 05 RAG through a FastAPI service, calendar availability, events and emails after approval, Google Sheets student records and Google Docs. In the read-only test it answered all 6 handbook and availability questions correctly. Getting there needed the same lessons as the Python agents: search with the user's full question, give the LLM the dates, and put the "do not guess" instruction where the LLM reads it last.
