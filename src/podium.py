"""Guess the podium: which race is open for picks, and how a top three scores."""

from __future__ import annotations

import pandas as pd

from src.seasons import Season

EXACT, ON_PODIUM = 3, 1


def next_start(season: Season, now: pd.Timestamp) -> pd.Series | None:
    """The season's next race that hasn't started. `now` is in UTC, without a zone."""
    ahead = season.schedule[season.schedule["Date"] > now].sort_values("Date")
    return None if ahead.empty else ahead.iloc[0]


def score(picks: list[str], podium: list[str]) -> int:
    return sum(
        EXACT if place < len(podium) and podium[place] == driver else ON_PODIUM
        for place, driver in enumerate(picks)
        if driver in podium
    )


def result(season: Season, round_number: int) -> list[str]:
    """The first three drivers of a race, or nothing before its result is in."""
    results = season.results
    race = results[(results["Round"] == round_number) & (results["Session"] == "Race")]
    return race.sort_values("Position")["Driver"].head(3).tolist()


def predicted(table: pd.DataFrame, year: int, round_number: int) -> list[str]:
    weekend = table[(table["Year"] == year) & (table["Round"] == round_number)]
    return weekend.sort_values("Predicted")["Driver"].head(3).tolist()
