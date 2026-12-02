"""
Lab 06 - Part D (step 1): Configure Google Auth and connect to Google Calendar

Google Auth setup (done once in Google Cloud Console):
  1. Create a project and enable the Google Calendar API.
  2. Configure the OAuth consent screen and add your Google account as a test user.
  3. Create an OAuth client ID of type "Desktop app" and download the JSON file.
  4. Save it as Lab-06-AI-Agents/credentials/credentials.json   (this folder is in .gitignore)

A Google API key alone cannot read or change a private calendar. OAuth is needed, so the user
signs in with their Google account and allows this program to use their calendar.

Run:  python google_calendar.py
      -> the first time, the browser opens to sign in; the token is saved in credentials/token.json
      -> then today's schedule is shown
"""

# ------------------------------------------------------------
# Import all the libraries
# ------------------------------------------------------------
import re
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------
CREDENTIALS_DIR = Path(__file__).resolve().parent.parent / "credentials"
CREDENTIALS_FILE = CREDENTIALS_DIR / "credentials.json"  # OAuth client from Google Cloud Console
TOKEN_FILE = CREDENTIALS_DIR / "token.json"              # saved after the first sign-in

# Only permission to read and create events (not to delete calendars or change sharing)
SCOPES = ["https://www.googleapis.com/auth/calendar.events"]

TIMEZONE_NAME = "Asia/Colombo"
TIMEZONE = ZoneInfo(TIMEZONE_NAME)


# ------------------------------------------------------------
# Google Auth
# ------------------------------------------------------------
_service = None


def get_calendar_service():
    """Sign in to Google (only the first time) and return the Google Calendar API service."""
    global _service
    if _service is not None:
        return _service

    creds = None
    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)

    # The access token lasts about 1 hour; the refresh token gets a new one without signing in again
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError:  # refresh token expired or revoked -> sign in again
            creds = None

    if not creds or not creds.valid:
        if not CREDENTIALS_FILE.exists():
            raise FileNotFoundError(
                f"{CREDENTIALS_FILE} is missing. Download the OAuth client file from Google Cloud Console."
            )
        flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_FILE), SCOPES)
        creds = flow.run_local_server(port=0)  # opens the browser to sign in

    TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
    _service = build("calendar", "v3", credentials=creds)
    return _service


# ------------------------------------------------------------
# Dates and times written by people ("tomorrow", "Friday", "3pm")
# ------------------------------------------------------------
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y"]
DATE_FORMATS_NO_YEAR = ["%d %B", "%d %b", "%B %d", "%b %d"]


def today():
    return datetime.now(TIMEZONE).date()


def parse_date(text):
    """Turn 'today', 'tomorrow', 'Friday', 'next Monday', '2026-12-05', '5 December' or '5/12/2026' into a date."""
    original = text
    text = (text or "today").strip().lower().rstrip(".")
    text = re.sub(r"^(on|this)\s+", "", text)
    text = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", text).replace(",", " ")
    text = " ".join(text.split())
    now = today()

    if text in ("", "today", "tonight", "now"):
        return now
    if text == "tomorrow":
        return now + timedelta(days=1)
    if text in ("day after tomorrow", "the day after tomorrow"):
        return now + timedelta(days=2)

    words = text.split()
    if words[-1] in WEEKDAYS and len(words) <= 2:
        days_ahead = (WEEKDAYS.index(words[-1]) - now.weekday()) % 7
        if words[0] == "next" and days_ahead == 0:
            days_ahead = 7
        return now + timedelta(days=days_ahead)

    for date_format in DATE_FORMATS:
        try:
            return datetime.strptime(text, date_format).date()
        except ValueError:
            pass
    for date_format in DATE_FORMATS_NO_YEAR:
        try:
            day = datetime.strptime(f"{text} {now.year}", f"{date_format} %Y").date()
            return day if day >= now else day.replace(year=now.year + 1)
        except ValueError:
            pass

    raise ValueError(f"I could not understand the date '{original}'. Use a date such as 2026-12-05, 'today' or 'tomorrow'.")


def parse_time(text):
    """Turn '14:00', '2pm', '2:30 pm', '9.30am' or 'noon' into a time."""
    original = text
    text = (text or "").strip().lower().replace(" ", "").replace(".", ":")
    iso = re.search(r"\d{4}-\d{2}-\d{2}t(\d{1,2}:\d{2})", text)  # "2026-12-05T14:00:00"
    if iso:
        text = iso.group(1)
    if text in ("noon", "midday"):
        return time(12, 0)
    if text == "midnight":
        return time(0, 0)

    match = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?(?::\d{2})?(am|pm)?", text)
    if match:
        hour, minute, am_pm = int(match.group(1)), int(match.group(2) or 0), match.group(3)
        if am_pm:
            valid = 1 <= hour <= 12
            hour = hour % 12 + (12 if am_pm == "pm" else 0)  # 12am -> 0, 12pm -> 12, 3pm -> 15
        else:
            valid = hour <= 23
        if valid and minute <= 59:
            return time(hour, minute)

    raise ValueError(f"I could not understand the time '{original}'. Use a time such as 14:00 or 2pm.")


# ------------------------------------------------------------
# Google Calendar: read and create events
# ------------------------------------------------------------
def event_times(event):
    """Start and end of an event as datetimes, or (None, None) for an all-day event."""
    start, end = event.get("start", {}), event.get("end", {})
    if "dateTime" not in start:
        return None, None
    return (datetime.fromisoformat(start["dateTime"]).astimezone(TIMEZONE),
            datetime.fromisoformat(end["dateTime"]).astimezone(TIMEZONE))


def format_event(event):
    """One line for an event, for example '09:00-10:00 Team meeting' or 'All day: Holiday'."""
    title = event.get("summary", "(no title)")
    start, end = event_times(event)
    text = f"{start:%H:%M}-{end:%H:%M} {title}" if start else f"All day: {title}"
    if event.get("location"):
        text += f" ({event['location']})"
    return text


def get_events(day):
    """Return the events in the user's primary calendar on one day, sorted by start time."""
    start_of_day = datetime.combine(day, time.min, tzinfo=TIMEZONE)
    result = get_calendar_service().events().list(
        calendarId="primary",
        timeMin=start_of_day.isoformat(),
        timeMax=(start_of_day + timedelta(days=1)).isoformat(),
        singleEvents=True,
        orderBy="startTime",
        maxResults=50,
    ).execute()
    return result.get("items", [])


def insert_event(title, start, end, description=""):
    """Create an event in the user's primary calendar and return it."""
    body = {
        "summary": title,
        "description": description,
        "start": {"dateTime": start.isoformat(), "timeZone": TIMEZONE_NAME},
        "end": {"dateTime": end.isoformat(), "timeZone": TIMEZONE_NAME},
    }
    return get_calendar_service().events().insert(calendarId="primary", body=body).execute()


# ------------------------------------------------------------
# Sign in and show today's schedule
# ------------------------------------------------------------
if __name__ == "__main__":
    print("Connecting to Google Calendar...")
    get_calendar_service()
    print(f"Signed in. Token saved in {TOKEN_FILE}")

    day = today()
    events = get_events(day)
    print(f"\nToday's schedule ({day:%A, %d %B %Y}):")
    if not events:
        print("No events today.")
    for event in events:
        print(f"- {format_event(event)}")
