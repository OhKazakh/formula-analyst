"""A season's qualifying, sprints and races as a calendar file."""

from __future__ import annotations

import pandas as pd

from src.races import slugify

HOURS = {
    "Qualifying": 1,
    "Sprint Qualifying": 1,
    "Sprint Shootout": 1,
    "Sprint": 1,
    "Race": 2,
}
STAMP = "%Y%m%dT%H%M%SZ"


def _escape(text: str) -> str:
    for old, new in (("\\", "\\\\"), (";", "\\;"), (",", "\\,"), ("\n", "\\n")):
        text = text.replace(old, new)
    return text


# Lines are limited to 75 bytes; a continuation starts with a space and no character is split.
def _fold(line: str) -> str:
    parts, part, size = [], "", 0
    for char in line:
        width = len(char.encode())
        if size + width > 75:
            parts.append(part)
            part, size = " ", 1
        part, size = part + char, size + width
    return "\r\n".join([*parts, part])


def calendar(schedule: pd.DataFrame, year: int, made: pd.Timestamp) -> str:
    """`schedule` is FastF1's event schedule; `made` is when the file was made, in UTC."""
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Formula Analyst//Race calendar//EN",
        f"X-WR-CALNAME:Formula 1 {year}",
    ]
    for event in schedule.to_dict("records"):
        for number in range(1, 6):
            session = event.get(f"Session{number}")
            start = event.get(f"Session{number}DateUtc")
            if session not in HOURS or pd.isna(start):
                continue
            end = start + pd.Timedelta(hours=HOURS[session])
            summary = f"F1 {event['EventName']}: {session}"
            place = f"{event['Location']}, {event['Country']}"
            lines += [
                "BEGIN:VEVENT",
                # Named after the event, so it stays the same if rounds are renumbered.
                f"UID:{year}-{slugify(event['EventName'])}-{slugify(session)}@formula-analyst",
                f"DTSTAMP:{made:{STAMP}}",
                f"DTSTART:{start:{STAMP}}",
                f"DTEND:{end:{STAMP}}",
                f"SUMMARY:{_escape(summary)}",
                f"LOCATION:{_escape(place)}",
                "END:VEVENT",
            ]
    lines.append("END:VCALENDAR")
    return "".join(_fold(line) + "\r\n" for line in lines)
