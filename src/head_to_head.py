"""Two drivers' seasons side by side, teammates or not."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src import analysis, races, seasons
from src.ideal_lap import WET_TYRES
from src.teammates import PARTS

MIN_SHARED_LAPS = 10  # fewer laps in common than this say little about pace
NOT_CLASSIFIED = {"Did not start": "DNS", "Disqualified": "DSQ", "Did not qualify": "DNQ"}


def finish_text(row: pd.Series | None) -> str | None:
    if row is None:
        return None
    if row["Classified"]:
        return f"P{int(row['Position'])}"
    return NOT_CLASSIFIED.get(row["Status"], "DNF")


def pace_gap(laps: pd.DataFrame, first: str, second: str) -> float | None:
    """Median of `first`'s lap time minus `second`'s, over the green laps both completed.

    Comparing the same lap takes out fuel, rubber and weather. Laps where one car was on wet
    tyres and the other on dries are left out.
    """
    clean = analysis.representative_laps(laps).dropna(subset=["LapTimeSeconds"])
    clean = clean.assign(Wet=clean["Compound"].isin(WET_TYRES))
    columns = ["LapNumber", "LapTimeSeconds", "Wet"]
    both = clean.loc[clean["Driver"] == first, columns].merge(
        clean.loc[clean["Driver"] == second, columns], on=["LapNumber", "Wet"]
    )
    if len(both) < MIN_SHARED_LAPS:
        return None
    return float((both["LapTimeSeconds_x"] - both["LapTimeSeconds_y"]).median())


def race_paces(
    year: int, rounds: Iterable[int], first: str, second: str, root: Path = races.DATA_DIR
) -> dict[int, float]:
    saved = races.saved_races(root)
    saved = saved[(saved["Year"] == year) & saved["Round"].isin(list(rounds))]
    columns = [
        "Driver",
        "LapNumber",
        "LapTimeSeconds",
        "Compound",
        "PitInTime",
        "PitOutTime",
        "TrackStatus",
        "IsAccurate",
    ]
    paces = {}
    for round_number, path in zip(saved["Round"], saved["Path"], strict=True):
        laps_file = path / "laps.parquet"
        if not laps_file.exists():
            continue
        gap = pace_gap(pd.read_parquet(laps_file, columns=columns), first, second)
        if gap is not None:
            paces[int(round_number)] = gap
    return paces


def qualifying_gap(first: pd.Series, second: pd.Series) -> float | None:
    """The gap in the last part of qualifying both set a time in."""
    for part in PARTS:
        if pd.notna(first[part]) and pd.notna(second[part]):
            return float(first[part] - second[part])
    return None


def rounds(
    season: seasons.Season,
    qualifying: pd.DataFrame,
    paces: dict[int, float],
    first: str,
    second: str,
) -> pd.DataFrame:
    """One row per completed round that either driver took part in."""
    results = season.results
    race = results[results["Session"] == races.RACE].set_index(["Round", "Driver"])
    points = results.groupby(["Round", "Driver"])["Points"].sum()
    timed = qualifying.set_index(["Round", "Driver"])
    rows = []
    for number in sorted(int(r) for r in results["Round"].unique()):
        row: dict = {"Round": number, "Event": season.event_name(number)}
        quali = {}
        for side, driver in (("A", first), ("B", second)):
            key = (number, driver)
            result = race.loc[key] if key in race.index else None
            quali[side] = timed.loc[key] if key in timed.index else None
            row["Team" + side] = None if result is None else result["Team"]
            row["Finish" + side] = finish_text(result)
            classified = result is not None and bool(result["Classified"])
            row["Place" + side] = int(result["Position"]) if classified else None
            row["Quali" + side] = (
                None if quali[side] is None else pd.to_numeric(quali[side]["Position"])
            )
            row["Points" + side] = float(points[key]) if key in points.index else None
        if all(row[f"{kind}{side}"] is None for kind in ("Points", "Quali") for side in "AB"):
            continue
        both = quali["A"] is not None and quali["B"] is not None
        row["QualiGap"] = qualifying_gap(quali["A"], quali["B"]) if both else None
        row["Pace"] = paces.get(number)
        rows.append(row)
    columns = ["Round", "Event"] + [
        kind + side for side in "AB" for kind in ("Team", "Finish", "Place", "Quali", "Points")
    ]
    return pd.DataFrame(rows, columns=[*columns, "QualiGap", "Pace"])


@dataclass(frozen=True)
class Summary:
    quali: tuple[int, int]
    quali_gap: float | None
    races: tuple[int, int]
    pace: float | None
    pace_races: int
    points: tuple[float, float]
    shared: int  # Grands Prix both were entered in
    teammates: int  # of those, how many for the same team
    unfinished: int  # of those, how many at least one of them wasn't classified in


def summarise(table: pd.DataFrame) -> Summary:
    def ahead(kind: str) -> tuple[int, int]:
        both = table.dropna(subset=[kind + "A", kind + "B"])
        return int((both[kind + "A"] < both[kind + "B"]).sum()), int(
            (both[kind + "A"] > both[kind + "B"]).sum()
        )

    def median(column: str) -> float | None:
        values = table[column].dropna()
        return float(values.median()) if not values.empty else None

    shared = table.dropna(subset=["TeamA", "TeamB"])
    return Summary(
        quali=ahead("Quali"),
        quali_gap=median("QualiGap"),
        races=ahead("Place"),
        pace=median("Pace"),
        pace_races=int(table["Pace"].notna().sum()),
        points=(float(table["PointsA"].sum()), float(table["PointsB"].sum())),
        shared=len(shared),
        teammates=int((shared["TeamA"] == shared["TeamB"]).sum()),
        unfinished=int(shared[["PlaceA", "PlaceB"]].isna().any(axis=1).sum()),
    )
