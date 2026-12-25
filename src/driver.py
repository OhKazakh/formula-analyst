"""One driver's season, for their own page."""

from __future__ import annotations

import pandas as pd

from src import races, teammates

BEST = 5


def totals(results: pd.DataFrame, code: str, after_round: int) -> dict[str, int]:
    """Grand Prix wins and podiums. Sprints are left out, as the sport counts them."""
    mine = results[
        (results["Driver"] == code)
        & (results["Session"] == races.RACE)
        & (results["Round"] <= after_round)
    ]
    finished = mine.loc[mine["Classified"].astype(bool), "Position"]
    return {"wins": int((finished == 1).sum()), "podiums": int((finished <= 3).sum())}


def finishes(results: pd.DataFrame, code: str, after_round: int) -> pd.Series:
    """Grand Prix finish by round: 0 when not classified, missing for a round they sat out."""
    raced = results[(results["Session"] == races.RACE) & (results["Round"] <= after_round)]
    mine = raced[raced["Driver"] == code].set_index("Round")
    places = mine["Position"].where(mine["Classified"].astype(bool), 0)
    return places.reindex(sorted(raced["Round"].unique()))


def against_teammates(table: pd.DataFrame, code: str) -> pd.DataFrame:
    """The season's teammate pairs that include this driver, each seen from their side."""
    swapped = table.rename(
        columns=teammates.MIRRORED | {value: key for key, value in teammates.MIRRORED.items()}
    )
    swapped = swapped.assign(Gap=-swapped["Gap"])[table.columns]
    mine = pd.concat([table[table["Driver"] == code], swapped[swapped["Driver"] == code]])
    return mine.sort_values("Rounds", ascending=False).reset_index(drop=True)


def best_races(results: pd.DataFrame, code: str, after_round: int) -> pd.DataFrame:
    """Their highest Grand Prix finishes, the one that scored more first when two are level."""
    mine = results[
        (results["Driver"] == code)
        & (results["Session"] == races.RACE)
        & (results["Round"] <= after_round)
        & results["Classified"].astype(bool)
    ]
    return mine.sort_values(["Position", "Points", "Round"], ascending=[True, False, True]).head(
        BEST
    )
