"""The wait for the next season: its opening race and who last won there."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from src.seasons import Season


def upcoming_opener(season: Season, now: pd.Timestamp) -> pd.Series | None:
    """The first race of a season that hasn't started it yet. `now` is in UTC, without a zone."""
    opener = season.schedule[(season.schedule["Round"] == 1) & (season.schedule["Date"] > now)]
    return None if opener.empty else opener.iloc[0]


def last_winner(earlier: Iterable[Season], location: str) -> tuple[int, str] | None:
    """The year and name of the last winner at a location. `earlier` runs from newest to oldest."""
    for season in earlier:
        rounds = season.schedule.loc[season.schedule["Location"] == location, "Round"]
        results = season.results
        won = results[
            (results["Session"] == "Race")
            & (results["Position"] == 1)
            & results["Round"].isin(rounds)
        ]
        if not won.empty:
            return season.year, won.sort_values("Round")["Name"].iloc[-1]
    return None


def countdown_text(opener: pd.Series, winner: tuple[int, str] | None, now: pd.Timestamp) -> str:
    days = (opener["Date"].date() - now.date()).days
    wait = {0: "today", 1: "tomorrow"}.get(days, f"in {days} days")
    text = (
        f"Next season starts with the **{opener['EventName']}** in {opener['Location']} on "
        f"{opener['Date']:%-d %B %Y}, {wait}."
    )
    if winner:
        year, name = winner
        text += f" {name} won the last race there, in {year}."
    return text
