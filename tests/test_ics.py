import pandas as pd

from src import ics


def schedule():
    return pd.DataFrame(
        [
            {
                "EventName": "São Paulo Grand Prix",
                "Location": "São Paulo, Interlagos; " + "é" * 60,
                "Country": "Brazil",
                "Session1": "Practice 1",
                "Session1DateUtc": pd.Timestamp("2027-11-05 14:30"),
                "Session4": "Qualifying",
                "Session4DateUtc": pd.NaT,
                "Session5": "Race",
                "Session5DateUtc": pd.Timestamp("2027-11-07 17:00"),
            }
        ]
    )


def test_only_timed_qualifying_sprints_and_races_in_utc():
    text = ics.calendar(schedule(), 2027, pd.Timestamp("2027-01-01"))
    assert text.count("BEGIN:VEVENT") == 1
    assert "DTSTART:20271107T170000Z\r\nDTEND:20271107T190000Z\r\n" in text
    assert "UID:2027-sao-paulo-grand-prix-race@formula-analyst\r\n" in text


def test_text_is_escaped_and_long_lines_folded():
    text = ics.calendar(schedule(), 2027, pd.Timestamp("2027-01-01"))
    assert all(len(line.encode()) <= 75 for line in text.split("\r\n"))
    unfolded = text.replace("\r\n ", "")
    assert "LOCATION:São Paulo\\, Interlagos\\; " + "é" * 60 + "\\, Brazil\r\n" in unfolded
