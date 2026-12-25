"""A season with changed results or an older points system."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import pandas as pd

from src.championship import FASTEST_LAP_SEASONS, RACE_POINTS, sprint_points

# Grand Prix points of earlier eras. They predate sprints, so sprints don't score under them.
PAST_SYSTEMS = {
    "2010 to 2018: 25 for a win, no fastest-lap point": RACE_POINTS,
    "2003 to 2009: 10, 8, 6 down to eighth": (10, 8, 6, 5, 4, 3, 2, 1),
    "1991 to 2002: 10, 6, 4 down to sixth": (10, 6, 4, 3, 2, 1),
    "1961 to 1990: 9, 6, 4 down to sixth": (9, 6, 4, 3, 2, 1),
}


class Change(NamedTuple):
    round_number: int
    session: str
    driver: str
    swap_with: str | None = None  # None takes the driver out and moves those behind up


def rewrite(
    results: pd.DataFrame, year: int, changes: Sequence[Change] = (), system: str | None = None
) -> pd.DataFrame:
    """The results with the changes made. Sessions nothing touches keep their real points."""
    sessions = []
    for (number, session), rows in results.groupby(["Round", "Session"], sort=False):
        mine = [c for c in changes if (c.round_number, c.session) == (number, session)]
        if mine or system:
            rows = _rescore(rows, year, session, mine, system)
        sessions.append(rows)
    return pd.concat(sessions, ignore_index=True)


def _scored(rows: pd.DataFrame, table: Sequence[float]) -> pd.Series:
    points = dict(enumerate(table, start=1))
    return rows["Position"].map(points).where(rows["Classified"], 0).fillna(0)


def _rescore(
    rows: pd.DataFrame, year: int, session: str, changes: list[Change], system: str | None
) -> pd.DataFrame:
    real = RACE_POINTS if session == "Race" else sprint_points(year)
    # A race stopped early paid half points, and still does here.
    share = 0.5 if rows["Points"].max() < 0.75 * max(real, default=0) else 1
    fastest = session == "Race" and year in FASTEST_LAP_SEASONS
    bonus = (rows["Points"] - _scored(rows, real) * share == 1) & fastest
    rows = rows.assign(Bonus=bonus)
    for change in changes:
        driver = rows.index[rows["Driver"] == change.driver]
        if change.swap_with:
            other = rows.index[rows["Driver"] == change.swap_with]
            if len(driver) and len(other):
                pair = [driver[0], other[0]]
                swapped = rows.loc[pair[::-1], ["Position", "Classified"]].to_numpy()
                rows.loc[pair, "Position"] = swapped[:, 0].astype(int)
                rows.loc[pair, "Classified"] = swapped[:, 1].astype(bool)
        elif len(driver):
            behind = rows["Position"] > rows.at[driver[0], "Position"]
            rows.loc[behind, "Position"] -= 1
            rows = rows.drop(driver)
    if system:
        table = PAST_SYSTEMS[system] if session == "Race" else ()
        points = _scored(rows, table) * share
    else:
        points = _scored(rows, real) * share + (rows["Bonus"] & (rows["Position"] <= 10))
    return rows.assign(Points=points.astype(float)).drop(columns="Bonus")
