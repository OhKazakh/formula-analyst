"""Measure how each circuit climbs and falls, for the replay's 3D map.

Run from the repo root: python -m scripts.measure_heights
Circuits already in the file are skipped, so delete one to measure it again.

The median of the five quickest drivers' best qualifying laps, from OpenF1's car positions, at
even steps round the lap from the timing line, in metres above the track's lowest point.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import circuits, openf1, races, seasons

OUTPUT = Path("views/elevation.json")
DRIVERS = 5
STEPS = 201
SEASONS = (2025, 2024, 2023)  # the first with car positions for a circuit is used


def lap_heights(positions: pd.DataFrame) -> np.ndarray:
    """Heights at even steps round one lap. OpenF1 counts in tenths of a metre."""
    x, y, z = (positions[axis].to_numpy(dtype=float) / 10 for axis in "xyz")
    along = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    return np.interp(np.linspace(0.0, along[-1], STEPS), along, z)


def track_heights(laps: list[np.ndarray]) -> list[float]:
    heights = np.median([lap - np.median(lap) for lap in laps], axis=0)
    # The lap ends where it began, so any gap is drift: spread it round the lap.
    heights = heights - np.linspace(0.0, heights[-1] - heights[0], STEPS)
    return (heights - heights.min()).round(1).tolist()


def measure(year: int, event: str) -> tuple[list[float], float]:
    """The heights, and how far apart the drivers' own measurements were."""
    key = int(openf1.find_session(year, event, "Qualifying")["session_key"])
    laps = openf1.fetch("laps", session_key=key)
    if laps.empty:
        raise races.RaceDataUnavailable(f"OpenF1 has no laps for {year} {event}.")
    laps = laps.dropna(subset=["lap_duration", "date_start"])
    best = laps.sort_values("lap_duration").drop_duplicates("driver_number").head(DRIVERS)
    measured = []
    for lap in best.itertuples():
        start = openf1.utc(pd.Series([lap.date_start])).iloc[0]
        end = start + pd.Timedelta(seconds=lap.lap_duration)
        where = openf1.fetch(
            "location",
            session_key=key,
            driver_number=lap.driver_number,
            **{"date>": start.isoformat(), "date<": end.isoformat()},
        )
        if len(where) > STEPS / 2:
            measured.append(lap_heights(where.sort_values("date")))
    if not measured:
        raise races.RaceDataUnavailable(f"OpenF1 has no car positions for {year} {event}.")
    spread = np.ptp([lap - np.median(lap) for lap in measured], axis=0)
    return track_heights(measured), float(np.median(spread))


def main() -> None:
    saved = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    for row in pd.concat([circuits.held([seasons.load_season(y)]) for y in SEASONS]).itertuples():
        if row.Circuit in saved:
            continue
        track = races.load_race(row.Year, row.EventName).track
        if track.empty:
            continue
        try:
            heights, spread = measure(row.Year, row.EventName)
        except races.RaceDataUnavailable as error:
            print(error)
            continue
        # The outline's length tells this layout from others the circuit has used.
        length = round(float(np.hypot(*np.diff(track[["X", "Y"]].to_numpy(), axis=0).T).sum()))
        saved[row.Circuit] = {"length": length, "heights": heights}
        print(f"{row.Circuit}: climbs {max(heights):.0f} m, drivers within {spread:.1f} m")
        OUTPUT.write_text(json.dumps(saved, ensure_ascii=False))


if __name__ == "__main__":
    main()
