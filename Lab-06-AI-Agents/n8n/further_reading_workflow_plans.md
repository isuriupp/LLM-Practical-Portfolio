# Further Reading: How to Plan n8n Automations

This note covers the last item on Lab Sheet 6, *"Further, read how to plan"*. It sets out a planning method for n8n automations and applies it to the five suggested systems. These are **plans only**: none of these five workflows was built or tested in this lab.

## 1. Planning Method

Each automation is planned by answering the same ten questions before any node is placed on the canvas:

| # | Question | What it decides |
|---|---|---|
| 1 | **Outcome:** who benefits, and what changes for them? | Scope; whether automating is worth it at all |
| 2 | **Trigger:** what starts the workflow? | Schedule, webhook, app event, chat message or manual run |
| 3 | **Inputs:** where does the data come from? | APIs, RSS feeds, Sheets, documents |
| 4 | **Authentication:** how does n8n log in? | API key, OAuth 2.0 or personal access token (least privilege) |
| 5 | **Processing:** what logic or AI is needed? | IF/Switch rules, Code node, AI Agent or LLM chain |
| 6 | **Actions:** what is the output? | Email, chat message, calendar event, document, sheet row |
| 7 | **State:** what must be remembered between runs? | n8n Data Table, Google Sheet or database for de-duplication |
| 8 | **Human approval:** which steps need a person to confirm? | Any write to someone else's data or any outward message |
| 9 | **Failure handling:** what happens when something fails? | Retry on fail, Error Trigger workflow, alert to the owner |
| 10 | **Testing:** how is it proved to work? | Pinned sample data, edge cases, a manual run before publishing |

Three general rules came out of Parts A–E and the Exercise of this lab:

- **Keep each AI agent's toolset small.** `llama3.2:3b` chose correctly between the six tools of Part A, but with five tools in Part D it sent 3 of 28 university questions to the calculator until the system prompt named those questions (README section 12.4).
- **Use deterministic nodes where possible.** Filtering, thresholds, dates and de-duplication belong in IF, Switch and Code nodes or in the system message (the n8n agents get a list of dates instead of calculating them). Save the LLM for language tasks such as summarising, classifying and drafting.
- **Ask a person before anything is changed or sent.** Both n8n agents create calendar events and send emails only after the user clicks *Approve* in the chat (the *Chat* human-in-the-loop tool).

## 2. Weather Notification System

| Item | Plan |
|---|---|
| Outcome | Students get a 06:30 weather alert for campus (Homagama) on days with heavy rain or extreme heat |
| Trigger | **Schedule Trigger**: daily 06:30, `Asia/Colombo` |
| Inputs | **HTTP Request** to Open-Meteo (free, no key): hourly `precipitation_probability`, `temperature_2m` |
| Processing | **Code** node: max rain probability 07:00–18:00 → **IF** rain ≥ 60% OR temp ≥ 33 °C |
| AI | **Basic LLM Chain** (Ollama) turns the numbers into one friendly sentence with advice |
| Actions | **Gmail** / Telegram message to the student list |
| State | None needed (one run per day) |
| Failure | Retry on fail ×3 on the HTTP node; **Error Trigger** workflow emails the owner |
| Test | Pin a sample API response with 80% rain; check the IF branch and the message text |

`Schedule → HTTP (Open-Meteo) → Code (daily max) → IF (threshold) → LLM (wording) → Gmail`

## 3. GitHub Activity Monitor

| Item | Plan |
|---|---|
| Outcome | A team gets a short daily digest of pushes, pull requests and issues on the project repo |
| Trigger | **Schedule Trigger** (daily 18:00). A **GitHub Trigger** (webhook) needs a public URL, which a local n8n does not have without a tunnel, so polling is used. |
| Inputs | **GitHub** node: list commits, pull requests and issues updated since the last run |
| Authentication | Fine-grained personal access token, **read-only**, limited to the one repository |
| Processing | **Remove Duplicates** / **Filter** against the IDs already reported |
| AI | LLM summarises the commit messages and PR titles into 3–5 bullet points |
| Actions | Gmail / Slack / Discord message |
| State | **Data Table** `github_seen(id, type, updated_at)` plus the last run time |
| Failure | Rate-limit (HTTP 403) → Wait node and retry; Error Trigger alert |
| Test | Run against a test repo after making one commit and one PR |

`Schedule → GitHub (commits, PRs, issues) → Filter (new only) → Aggregate → LLM summary → Send → Data Table update`

## 4. Currency Rate Monitoring

| Item | Plan |
|---|---|
| Outcome | Alert when USD→LKR (or EUR→LKR) moves more than 1% since the last check |
| Trigger | **Schedule Trigger**: every hour |
| Inputs | **HTTP Request** to a free exchange-rate API that includes LKR (for example, `open.er-api.com/v6/latest/USD`) |
| Processing | **Data Table** read of the previous rate → **Code** node: `% change` → **IF** \|change\| ≥ 1% |
| AI | Optional: LLM writes a one-line explanation ("LKR weakened 1.3% against USD since 09:00") |
| Actions | Gmail / Telegram alert; always **upsert** the new rate into the Data Table |
| State | **Data Table** `rates(pair, rate, checked_at)` |
| Failure | Missing rate field → stop and alert. Never overwrite the stored rate with an empty value. |
| Test | Pin two runs with rates 300.0 and 304.5 (+1.5%) and confirm one alert is sent |

`Schedule → HTTP (rates) → Data Table (get last) → Code (% change) → IF (≥1%) → Notify → Data Table (upsert)`

## 5. Multi-Agent University Assistant

| Item | Plan |
|---|---|
| Outcome | The single-agent University Assistant (Exercise) is split into specialists, so each small model sees fewer tools |
| Trigger | **Chat Trigger** (n8n hosted chat) |
| Orchestrator | **AI Agent** "Router" with only *agent tools*: it decides which specialist to delegate to |
| Specialists | **AI Agent Tool** / **Call n8n Workflow Tool** sub-agents, each with its own system prompt: <br>• *Academic agent*: RAG search (Lab 05 API) <br>• *Scheduling agent*: Calendar availability + create event <br>• *Records agent*: Google Sheets read/update <br>• *Communications agent*: Google Docs + Gmail |
| Memory | Shared chat memory keyed by `sessionId` (Simple Memory in testing; Postgres/Redis in production) |
| Human approval | Calendar writes, record updates and emails only after an explicit "yes" from the user |
| Failure | Each specialist returns a clear error string; the router reports it instead of guessing |
| Test | One scripted conversation per specialist, plus one multi-step request ("find a free slot, book it, email me") |

`Chat → Router agent → {Academic | Scheduling | Records | Communications} agent → tools → Router → reply`

## 6. Automated Research Monitoring

| Item | Plan |
|---|---|
| Outcome | A weekly digest of new papers on "LLM agents" and "retrieval-augmented generation", ranked by relevance |
| Trigger | **Schedule Trigger**: Monday 08:00 |
| Inputs | **HTTP Request** to the arXiv API (`cat:cs.CL AND abs:"LLM agent"`, last 7 days) + **RSS Read** for chosen blogs or journals |
| Processing | **Merge** sources → **Remove Duplicates** against seen IDs → **Loop Over Items** |
| AI | LLM per paper: 2-sentence summary + relevance score 1–5 against a written research profile (structured JSON output) |
| Filter | Keep score ≥ 4; sort by score |
| Actions | **Google Docs**: append the weekly digest; **Gmail**: send the top 5 with links |
| State | **Data Table** `papers_seen(arxiv_id, title, score, week)` |
| Failure | arXiv rate limit → Wait 3 s between calls; invalid JSON from the LLM → default score 0 and flag |
| Test | Pin 5 sample abstracts (2 relevant, 3 not) and check the filter keeps the right 2 |

`Schedule → arXiv + RSS → Merge → Dedupe → Loop (LLM summary + score) → Filter → Google Docs + Gmail → Data Table`
