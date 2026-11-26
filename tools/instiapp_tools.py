import json
import requests
from langchain_core.tools import tool
import sqlite3
from datetime import datetime
from langchain_core.tools import tool




@tool
def get_placement_data():
    '''Fetches Placement data'''
    with open(".instiapp_cookies.json", "r") as f:
        cookies = json.load(f)

    url = "https://gymkhana.iitb.ac.in/instiapp/api/placement-blog"

    response = requests.get(
        url,
        cookies=cookies,
        timeout=15,
    )
    response.raise_for_status()
    return response.json()

@tool
def get_mess_data():
    """Fetches Mess menu """
    
    with open(".instiapp_cookies.json", "r") as f:
        cookies = json.load(f)

    url = "https://gymkhana.iitb.ac.in/instiapp/api/mess"
    
    response = requests.get(
        url,
        cookies=cookies,
        timeout=15,
    )
    response.raise_for_status()
    return response.json()
    













@tool
def add_campus_event(
    title: str,
    start_time: str,
    location: str = "TBA",
    category: str = "Academic",
    notes: str = "",
) -> str:
    """Add an important IITB event, exam, seminar, or deadline to the campus calendar.
    start_time must be in ISO format: 'YYYY-MM-DD HH:MM' (e.g., '2026-11-28 14:30').
    """
    with sqlite3.connect("campus_calendar.db") as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    start_time TEXT NOT NULL,
                    location TEXT DEFAULT 'TBA',
                    category TEXT DEFAULT 'General',
                    notes TEXT DEFAULT ''
                )
                """
            )
    with sqlite3.connect("campus_calendar.db") as conn:
        conn.execute(
            "INSERT INTO events (title, start_time, location, category, notes) VALUES (?, ?, ?, ?, ?)",
            (title, start_time, location, category, notes),
        )
    return f"Added '{title}' on {start_time} at {location} ({category})."


@tool
def get_upcoming_campus_events(from_date: str = "") -> str:
    """Fetch upcoming events from the IITB campus calendar.
    Optional from_date in 'YYYY-MM-DD' format (defaults to today).
    """
    cutoff = from_date.strip() or datetime.now().strftime("%Y-%m-%d")
    with sqlite3.connect("campus_calendar.db") as conn:
        rows = conn.execute(
            "SELECT title, start_time, location, category, notes FROM events WHERE start_time >= ? ORDER BY start_time ASC",
            (cutoff,),
        ).fetchall()

    if not rows:
        return f"No upcoming campus events found on or after {cutoff}."

    return "\n".join(
        f"- [{r[3]}] {r[0]} | {r[1]} | Venue: {r[2]}" + (f" ({r[4]})" if r[4] else "")
        for r in rows
    )

