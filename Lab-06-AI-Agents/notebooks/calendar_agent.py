"""
Lab 06 - Part D: Build with more tools - Google Calendar

The Part C agent gets two more tools, so it has five:
  - calculator                  : performs mathematical calculations                (Part B)
  - search_student_memory       : retrieves previously stored user information      (Part B)
  - search_university_knowledge : retrieves information from the university handbook (Part C, Lab 05 RAG)
  - check_schedule              : shows the events in Google Calendar for a day     (NEW, today by default)
  - create_calendar_event       : creates a new Google Calendar event               (NEW, asks the user first)

Google Auth: see google_calendar.py (run it once to sign in).

Install: pip install -r requirements.txt
Run:     python calendar_agent.py
"""

# ------------------------------------------------------------
# Import all the libraries
# ------------------------------------------------------------
import re
from datetime import datetime, timedelta

from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langchain_ollama import ChatOllama

# Part D step 1: Google Auth and the Google Calendar API
from google_calendar import (TIMEZONE, TIMEZONE_NAME, event_times, format_event, get_calendar_service,
                             get_events, insert_event, parse_date, parse_time)

# Parts B and C: the three tools, long-term memory and the Lab 05 RAG pipeline
from rag_agent import (MEMORY_DB, SHORT_TERM_LIMIT, calculator, ingest_local_pdfs, preview, remember_facts,
                       search_student_memory, search_university_knowledge, vectorstore)

# ------------------------------------------------------------
# Initialize LLM
# ------------------------------------------------------------
llm = ChatOllama(model="llama3.2:3b", temperature=0, num_ctx=8192)


# ------------------------------------------------------------
# Tool 4 - Check the schedule
# ------------------------------------------------------------
@tool
def check_schedule(date: str = "today") -> str:
    """Check the user's Google Calendar and list the events on one day.
    Use this tool when the user asks about their schedule, calendar, meetings or events.
    date: 'today', 'tomorrow', a weekday such as 'Friday', or a date such as '2026-12-05'."""
    try:
        day = parse_date(date)
    except ValueError as error:
        return f"Error: {error}"

    print(f"\n[EXECUTING] Reading Google Calendar for {day:%A, %d %B %Y} ...")
    events = get_events(day)
    if not events:
        return f"The user's Google Calendar has no events on {day:%A, %d %B %Y}."
    lines = "\n".join(f"- {format_event(event)}" for event in events)
    return f"Events in the user's Google Calendar on {day:%A, %d %B %Y}:\n{lines}"


# ------------------------------------------------------------
# Tool 5 - Create a new event
# ------------------------------------------------------------
# The user's last 3 messages since the last event was created or cancelled (set in run_agent).
# The tool uses them to check that the title, date and time came from the user: the small LLM sometimes
# invents them, or reuses the details of an earlier event that the user already declined.
event_messages = []
DATE_WORDS = re.compile(r"(?i)\b(today|tonight|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
                        r"jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|january|february|march|april|june|"
                        r"july|august|september|october|november|december)\b|\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}")
TIME_WORDS = re.compile(r"(?i)\b\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm)\b|\b\d{1,2}[:.]\d{2}\b|\b(?:noon|midday|midnight)\b"
                        r"|\bat \d{1,2}\b(?![:.]\d)")
GENERIC_WORDS = {"a", "an", "the", "new", "my", "me", "for", "event", "calendar", "google"}

# An event that is still missing some details. The details the user already gave are kept here, because
# the small LLM often leaves them out when it calls the tool again (for example the title, after "At 10am").
pending_event = {}


def same_time(text):
    """The time in the LLM's argument, or None if it is not a time."""
    try:
        return parse_time(text)
    except ValueError:
        return None


def user_times(text):
    """The times the user wrote, for example {03:00, 03:30} for 'from 3am to 3:30am'."""
    return {same_time(match.group(0).lower().removeprefix("at ")) for match in TIME_WORDS.finditer(text)} - {None}


def title_from_user(title, text):
    """True if the title uses the user's own words (not only 'event' or 'new')."""
    title_words = set(re.findall(r"[a-z0-9]+", title.lower())) - GENERIC_WORDS
    return bool(title_words & set(re.findall(r"[a-z0-9]+", text.lower())))


@tool
def create_calendar_event(title: str = "", date: str = "", start_time: str = "", end_time: str = "",
                          description: str = "") -> str:
    """Create a new event in the user's Google Calendar. The user is asked to confirm before it is saved.
    Use this tool when the user asks to create, add or schedule an event.
    date: 'today', 'tomorrow', a weekday such as 'Friday', or a date such as '2026-12-05'.
    start_time and end_time: for example '14:00' or '2pm'. If end_time is empty, the event lasts 1 hour."""
    # Only use details the user really gave (not details the LLM made up or took from an earlier event),
    # and fill in details the user gave earlier for the same unfinished event
    text = " ".join(event_messages)
    times = user_times(text)
    if not title.strip() or not title_from_user(title, text):
        title = pending_event.get("title", "")
    if not date.strip() or not DATE_WORDS.search(text):
        date = pending_event.get("date", "")
    if not start_time.strip() or same_time(start_time) not in times:
        start_time = pending_event.get("start_time", "")
    if not end_time.strip() or same_time(end_time) not in times:
        end_time = pending_event.get("end_time", "")  # no end time from the user -> 1 hour
    pending_event.update(title=title, date=date, start_time=start_time, end_time=end_time)

    # This is "Missing information", not an "Error", so the LLM asks a question instead of saying it failed
    if not title:
        return "Missing information: the event has no title. Ask the user what the event is called."
    if not date:
        return "Missing information: the user has not said the date of the event. Ask the user for the date."
    if not start_time:
        return "Missing information: the user has not said what time the event starts. Ask the user for the start time."

    # Python works out the date and time (the small LLM is not reliable at date arithmetic).
    # A date or time that is wrong is removed from pending_event, so the user is asked for a new one.
    try:
        day = parse_date(date)
    except ValueError as error:
        pending_event["date"] = ""
        return f"Error: {error}"
    try:
        start = datetime.combine(day, parse_time(start_time), tzinfo=TIMEZONE)
        end = datetime.combine(day, parse_time(end_time), tzinfo=TIMEZONE) if end_time.strip() \
            else start + timedelta(hours=1)
        if end <= start:
            raise ValueError("the end time must be after the start time.")
        if start < datetime.now(TIMEZONE):
            raise ValueError("this time has already passed, so the event was not created.")
    except ValueError as error:
        pending_event.update(start_time="", end_time="")
        return f"Error: {error}"

    # Check the calendar for events at the same time
    clashes = []
    for event in get_events(day):
        event_start, event_end = event_times(event)
        if event_start and event_start < end and start < event_end:
            clashes.append(format_event(event))

    # Human in the loop: the event is only created after the user types yes
    print("\n[CONFIRM] New Google Calendar event:")
    print(f"  Title: {title}")
    print(f"  Date:  {start:%A, %d %B %Y}")
    print(f"  Time:  {start:%H:%M}-{end:%H:%M} ({TIMEZONE_NAME})")
    if description:
        print(f"  Description: {description}")
    for clash in clashes:
        print(f"  Warning: overlaps with {clash}")
    confirmed = input("  Create this event? (yes/no): ").strip().lower() in ("yes", "y")
    # This event is finished (created or cancelled), so its details cannot be used for the next event
    pending_event.clear()
    event_messages.clear()
    if not confirmed:
        return "Cancelled: the user answered no when asked to confirm, so the event was NOT created. Tell the user it was cancelled."

    insert_event(title, start, end, description)
    print("[SUCCESS] Event created in Google Calendar.")
    result = f"Created the event '{title}' on {start:%A, %d %B %Y} from {start:%H:%M} to {end:%H:%M}."
    if clashes:
        result += " It overlaps with: " + "; ".join(clashes) + "."
    return result


# ------------------------------------------------------------
# Register the five tools with the LLM
# ------------------------------------------------------------
tools = [calculator, search_student_memory, search_university_knowledge, check_schedule, create_calendar_event]
tools_by_name = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)


def system_prompt():
    """The system prompt, with today's date (so the LLM knows what 'today' and 'tomorrow' mean)."""
    now = datetime.now(TIMEZONE)
    return f"""You are an intelligent university AI agent with memory and access to the user's Google Calendar.
Today is {now:%A, %d %B %Y} and the time is {now:%H:%M} ({TIMEZONE_NAME}).
Tools:
- calculator: use it to calculate anything. Never calculate the answer yourself.
- search_student_memory: use it when the user asks about themselves or asks what you remember.
- search_university_knowledge: use it for any question about the university, its degree programmes, modules, credits, internships, fees, GPA and award rules or contact details.
- check_schedule: use it when the user asks about their schedule, calendar, meetings or events.
- create_calendar_event: use it when the user asks to create, add or schedule an event. You need the title, the date and the start time. If one of them is missing, ask the user for it.
Never answer a question about the university from your own knowledge. Always use search_university_knowledge.
Questions about fees, accommodation or other university services: use search_university_knowledge, not the calculator.
Facts the user tells you are saved automatically, so when the user tells you something about themselves, just reply in a friendly way.
The earlier messages are this conversation so far. Use them for follow-up questions."""


# ------------------------------------------------------------
# Short-term memory (this session's conversation)
# ------------------------------------------------------------
short_term_memory = []


# ------------------------------------------------------------
# Agent execution loop (same as Part C, with five tools)
# ------------------------------------------------------------
def run_agent(question):
    # The user's last 3 messages since the last event (create_calendar_event checks its details against them)
    event_messages.append(question)
    del event_messages[:-3]

    # 1. Long-term memory: save any new facts the user told us
    print(f"\n[MEMORY] {remember_facts(question)}")

    # 2. Working memory: everything the agent needs for THIS question
    working_memory = [SystemMessage(content=system_prompt()), *short_term_memory, HumanMessage(content=question)]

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
            # The "report the failure" instruction is only added when a tool really failed
            if str(result).startswith("Error"):
                result = f"{result} Tell the user the action failed and why."
            print(f"[TOOL RESULT] {preview(result)}")
            working_memory.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

    # 3. Short-term memory: keep only the question and the answer
    short_term_memory.extend([HumanMessage(content=question), AIMessage(content=answer)])
    del short_term_memory[:-SHORT_TERM_LIMIT]
    print(f"\n[SHORT-TERM MEMORY] Conversation updated ({len(short_term_memory)} messages).")

    return answer


# ------------------------------------------------------------
# Run and test
# ------------------------------------------------------------
if __name__ == "__main__":
    for message in ingest_local_pdfs():
        print(f"[RAG] {message}")

    print("Connecting to Google Calendar...")
    get_calendar_service()  # signs in the first time (opens the browser)

    print("=" * 60)
    print("INTELLIGENT UNIVERSITY AI AGENT (RAG + GOOGLE CALENDAR)")
    print("TOOLS: CALCULATOR | MEMORY | RAG | CHECK SCHEDULE | CREATE EVENT")
    print("SHORT-TERM MEMORY | LONG-TERM SQLITE MEMORY | WORKING MEMORY")
    print("=" * 60)
    print(f"Knowledge base: {vectorstore._collection.count()} chunks from Lab 05 ChromaDB")
    print(f"Long-term memory file: {MEMORY_DB}")
    print(f"Time zone: {TIMEZONE_NAME}")
    print("Type 'exit' to close the program.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "exit":
            break
        if not question:  # ignore empty input
            continue

        answer = run_agent(question)
        print(f"\nAgent: {answer}")
