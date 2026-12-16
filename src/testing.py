"""Preseason testing: each team's laps and long-run pace for every day OpenF1 has."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from src import openf1, races, sessions

# A day can be published in pieces or corrected, so it's downloaded again for a while.
SETTLES_AFTER = pd.Timedelta(days=2)
COLUMNS = ["Year", "Meeting", "Day", "Date", "Team", "Color", "Laps", "Pace", "LongRunLaps"]


def summarise(laps: pd.DataFrame, colors: dict[str, str]) -> list[dict]:
    completed = laps.groupby(["Team", "Driver"])["LapNumber"].max().groupby("Team").sum()
    steady = sessions.long_run_laps(laps)
    pace = steady.groupby("Team")["LapTimeSeconds"].agg(["median", "size"])
    return [
        {
            "team": team,
            "color": colors.get(team),
            "laps": int(count),
            "pace": round(float(pace.at[team, "median"]), 3) if team in pace.index else None,
            "long_run_laps": int(pace.at[team, "size"]) if team in pace.index else 0,
        }
        for team, count in completed.items()
    ]


def load_day(session: pd.Series, fetch=openf1.fetch) -> list[dict]:
    key = int(session["session_key"])
    drivers = fetch("drivers", session_key=key)
    raw = fetch("laps", session_key=key)
    if raw.empty or drivers.empty:
        raise races.RaceDataUnavailable("OpenF1 has no laps for it yet")
    drivers = drivers.drop_duplicates("driver_number")
    messages = fetch("race_control", session_key=key)
    if messages.empty:
        messages = pd.DataFrame(columns=["Date", "message", "flag", "scope", "sector"])
    else:
        messages = messages.assign(Date=openf1.utc(messages["date"]))
    laps = openf1.lap_table(
        raw,
        drivers,
        fetch("stints", session_key=key),
        fetch("pit", session_key=key),
        messages,
        openf1.utc(pd.Series([session["date_start"]])).iloc[0],
        race=False,
    )
    colors = {
        team: f"#{colour.lower()}"
        for team, colour in zip(drivers["team_name"], drivers["team_colour"], strict=True)
        if isinstance(colour, str) and colour
    }
    return summarise(laps, colors)


def sync(
    years: list[int], root: Path = races.DATA_DIR, fetch=openf1.fetch, now: pd.Timestamp = None
) -> int:
    now = now or pd.Timestamp.now(tz="UTC")
    failures = 0
    for year in years:
        meetings = fetch("meetings", year=year)
        if meetings.empty:
            continue
        tests = meetings[meetings["meeting_name"].str.contains("testing", case=False)]
        for meeting in tests["meeting_key"]:
            for _, session in fetch("sessions", meeting_key=int(meeting)).iterrows():
                ended = pd.Timestamp(session["date_end"])
                if session.get("is_cancelled") or ended > now:
                    continue
                path = root / "testing" / str(year) / f"{session['session_key']}.json"
                saved = json.loads(path.read_text()) if path.exists() else None
                if saved and now - ended > SETTLES_AFTER:
                    continue
                name = f"{year} testing {session['session_name'].lower()}"
                try:
                    teams = load_day(session, fetch)
                except Exception as exc:
                    failures += 1
                    print(f"failed {name}: {exc}")
                    continue
                if saved and sum(t["laps"] for t in teams) < sum(t["laps"] for t in saved["teams"]):
                    print(f"kept   {name}: the new download has fewer laps")
                    continue
                day = {
                    "meeting": int(meeting),
                    "year": year,
                    "day": session["session_name"],
                    "date": str(pd.Timestamp(session["date_start"]).date()),
                    "teams": teams,
                }
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(day, indent=1))
                print(f"saved  {name}", flush=True)
    return failures


def saved_days(root: Path = races.DATA_DIR) -> pd.DataFrame:
    rows = []
    for path in sorted(root.glob("testing/*/*.json")):
        day = json.loads(path.read_text())
        rows += [
            {
                "Year": day["year"],
                "Meeting": day["meeting"],
                "Day": day["day"],
                "Date": pd.Timestamp(day["date"]),
                "Team": team["team"],
                "Color": team["color"],
                "Laps": team["laps"],
                "Pace": team["pace"],
                "LongRunLaps": team["long_run_laps"],
            }
            for team in day["teams"]
        ]
    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> int:
    # Last year too, so the page isn't empty between New Year and the first test.
    this_year = date.today().year
    return 1 if sync([this_year - 1, this_year]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
