"""
Lab 06 - Part D: Build with more tools (Google Calendar)
========================================================

Extends the Part C agent (calculator + memory + RAG) with two Google Calendar tools:

    get_today_schedule      Check today's schedule (lists today's events).
    create_calendar_event   Create a new event (asks the user for approval first).

One-time Google setup (browser, see README "Part D"):
    1. Google Cloud Console -> New Project ("University AI assistant").
    2. APIs & Services -> enable "Google Calendar API".
    3. Google Auth Platform -> configure the OAuth consent screen (External, Testing)
       and add your Gmail address under "Test users".
    4. Clients -> Create OAuth client ID -> Application type "Desktop app" -> Download JSON.
    5. Save the downloaded file as  Lab-06-AI-Agents/credentials/credentials.json
       (this folder is git-ignored - never commit the client secret or token).
On the first run a browser window opens for Google sign-in; the token is then cached in
credentials/token.json.

Install:
    pip install google-api-python-client google-auth-httplib2 google-auth-oauthlib

Run:
    python part_d_calendar_agent.py
    python part_d_calendar_agent.py "What is on my schedule today?"
    python part_d_calendar_agent.py --yes "Create an event called Lab 6 demo tomorrow at 3pm"
        (--yes approves calendar writes automatically - for scripted demos only)
"""

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from google.auth.exceptions import GoogleAuthError, RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from langchain_core.tools import tool

from part_b_memory_agent import print_memory_table
from part_c_rag_agent import TOOLS as PART_C_TOOLS
from part_c_rag_agent import build_agent

LAB_DIR = Path(__file__).resolve().parent.parent
CREDENTIALS_DIR = LAB_DIR / "credentials"
CLIENT_SECRET_FILE = CREDENTIALS_DIR / "credentials.json"
TOKEN_FILE = CREDENTIALS_DIR / "token.json"
SCOPES = ["https://www.googleapis.com/auth/calendar.events"]  # read + write events only
CALENDAR_ID = "primary"
TIMEZONE = os.environ.get("CALENDAR_TIMEZONE", "Asia/Colombo")
TZ = ZoneInfo(TIMEZONE)

AUTO_APPROVE = False  # set by --yes


# =============================================================================
# Google OAuth + Calendar service
# =============================================================================
class CalendarNotConnected(Exception):
    pass


_service = None


def get_calendar_service():
    """Authenticate with OAuth 2.0 (Desktop app flow) and return a Calendar API client."""
    global _service
    if _service is not None:
        return _service
    if not CLIENT_SECRET_FILE.exists():
        raise CalendarNotConnected(
            f"Google Calendar is not connected: {CLIENT_SECRET_FILE} was not found. "
            "Download the OAuth client JSON (Desktop app) from Google Cloud and save it there.")

    creds = None
    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)
    if not creds or not creds.valid:
        try:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                raise RefreshError("No valid token")
        except (RefreshError, GoogleAuthError):
            print("\n[GOOGLE AUTH] Opening the browser for Google sign-in...")
            flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRET_FILE), SCOPES)
            creds = flow.run_local_server(port=0)
        TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")

    _service = build("calendar", "v3", credentials=creds, cache_discovery=False)
    return _service


def _parse_local_datetime(value: str) -> datetime:
    """Parse '2026-12-03T15:00' (or with seconds/offset) as a timezone-aware datetime."""
    parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00").replace(" ", "T"))
    return parsed.replace(tzinfo=TZ) if parsed.tzinfo is None else parsed.astimezone(TZ)


def _format_event(event: dict) -> str:
    start, end = event["start"], event["end"]
    if "dateTime" in start:
        s = datetime.fromisoformat(start["dateTime"]).astimezone(TZ)
        e = datetime.fromisoformat(end["dateTime"]).astimezone(TZ)
        when = f"{s:%H:%M}-{e:%H:%M}"
    else:
        when = "All day"
    location = f" @ {event['location']}" if event.get("location") else ""
    return f"- {when}  {event.get('summary', '(no title)')}{location}"


def ask_approval(message: str) -> bool:
    """Human-in-the-loop check before writing to the user's calendar."""
    if AUTO_APPROVE:
        print(f"\n[APPROVAL] {message} -> auto-approved (--yes)")
        return True
    try:
        reply = input(f"\n[APPROVAL] {message} (yes/no): ").strip().lower()
    except EOFError:
        return False
    return reply in {"y", "yes"}


# =============================================================================
# Tool 1 - Check today's schedule
# =============================================================================
@tool
def get_today_schedule() -> str:
    """Check today's schedule: list all events in the user's Google Calendar for today.
    Use when the user asks what is on their calendar/schedule today or if they are free today."""
    print("\n[EXECUTING] Reading today's events from Google Calendar...")
    try:
        service = get_calendar_service()
        day_start = datetime.now(TZ).replace(hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start + timedelta(days=1)
        events = service.events().list(
            calendarId=CALENDAR_ID, timeMin=day_start.isoformat(), timeMax=day_end.isoformat(),
            singleEvents=True, orderBy="startTime",
        ).execute().get("items", [])
    except CalendarNotConnected as exc:
        return f"ERROR: {exc}"
    except (HttpError, GoogleAuthError, OSError) as exc:
        return f"ERROR: Google Calendar request failed: {exc}"

    today = day_start.strftime("%A, %d %B %Y")
    if not events:
        return f"No events scheduled for today ({today})."
    return f"Today's schedule ({today}, {TIMEZONE}):\n" + "\n".join(_format_event(e) for e in events)


# =============================================================================
# Tool 2 - Create a new event
# =============================================================================
@tool
def create_calendar_event(summary: str, start_time: str, end_time: str = "", description: str = "") -> str:
    """Create a new event in the user's Google Calendar.
    `summary`: the event title.
    `start_time`: local start date and time in ISO format YYYY-MM-DDTHH:MM, e.g. 2026-12-03T15:00.
    `end_time`: optional end in the same format (default: one hour after the start).
    `description`: optional notes."""
    try:
        start = _parse_local_datetime(start_time)
        end = _parse_local_datetime(end_time) if end_time.strip() else start + timedelta(hours=1)
    except ValueError:
        return ("ERROR: start_time/end_time must be ISO date-times like 2026-12-03T15:00. "
                f"Received start_time='{start_time}', end_time='{end_time}'.")
    if end <= start:
        return "ERROR: end_time must be after start_time."

    try:
        service = get_calendar_service()
    except CalendarNotConnected as exc:
        return f"ERROR: {exc}"

    when = f"{start:%A %d %B %Y, %H:%M}-{end:%H:%M} ({TIMEZONE})"
    if not ask_approval(f"Create calendar event '{summary}' on {when}?"):
        return f"Event NOT created: the user did not approve '{summary}' on {when}."

    body = {
        "summary": summary,
        "description": description,
        "start": {"dateTime": start.isoformat(), "timeZone": TIMEZONE},
        "end": {"dateTime": end.isoformat(), "timeZone": TIMEZONE},
    }
    print("[EXECUTING] Creating the event in Google Calendar...")
    try:
        created = service.events().insert(calendarId=CALENDAR_ID, body=body).execute()
    except (HttpError, GoogleAuthError, OSError) as exc:
        return f"ERROR: Google Calendar request failed: {exc}"
    return f"Event created: '{summary}' on {when}. Link: {created.get('htmlLink', '')}"


# =============================================================================
# Agent
# =============================================================================
def part_d_system_prompt() -> str:
    """Built on every turn so the model always knows the current date (needed for 'tomorrow')."""
    now = datetime.now(TZ)
    tomorrow = now + timedelta(days=1)
    return f"""You are an Intelligent Student AI Agent for the NSBM Faculty of Computing.
Current date and time: {now:%A, %d %B %Y, %H:%M} ({TIMEZONE}). Today is {now:%Y-%m-%d}; tomorrow is {tomorrow:%Y-%m-%d}.
Tools:
- get_today_schedule: today's events in the student's Google Calendar.
- create_calendar_event: add a new event to Google Calendar. Give start_time (and end_time if stated) as YYYY-MM-DDTHH:MM using the dates above.
- search_university_knowledge: the university handbook (degree programmes, modules, credits, rules, contacts).
- search_student_memory: what the student told you in earlier conversations.
- calculator: arithmetic only. Never calculate yourself.
Rules:
1. Call the one tool that matches the request.
2. Answer university questions ONLY from retrieved text and mention the page. Never add facts.
3. Never guess personal details; use search_student_memory.
4. After a tool returns, answer the user's request directly with the facts in the tool result.
   If the tool returned an ERROR, explain the error to the user.
5. Keep replies concise."""


TOOLS = [*PART_C_TOOLS, get_today_schedule, create_calendar_event]


def main():
    global AUTO_APPROVE
    if "--show-memory" in sys.argv:
        print_memory_table()
        return
    AUTO_APPROVE = "--yes" in sys.argv
    agent = build_agent(
        tools=TOOLS,
        system_prompt=part_d_system_prompt,
        banner=["STUDENT AI AGENT + GOOGLE CALENDAR", "Tools: calculator, memory, university RAG,",
                "       get_today_schedule, create_calendar_event",
                f"Calendar: {'connected' if TOKEN_FILE.exists() else 'not signed in yet'} ({TIMEZONE})"],
    )
    agent.run_cli([a for a in sys.argv[1:] if not a.startswith("--")])


if __name__ == "__main__":
    main()
