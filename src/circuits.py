"""Each circuit's Grands Prix across the saved seasons.

A Grand Prix's name doesn't say where it was run: the Styrian and Austrian races shared
Spielberg, and the 2026 Bahrain race was at Sepang. Races are matched by the schedule's
location instead, which itself spells a few venues more than one way.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from src import analysis, ideal_lap, races, seasons, strategy

CIRCUITS = {
    "Austin": "Circuit of the Americas",
    "Baku": "Baku City Circuit",
    "Barcelona": "Circuit de Barcelona-Catalunya",
    "Budapest": "Hungaroring",
    "Hockenheim": "Hockenheimring",
    "Imola": "Imola",
    "Istanbul": "Istanbul Park",
    "Jeddah": "Jeddah Corniche Circuit",
    "Kuala Lumpur": "Sepang",
    "Las Vegas": "Las Vegas Strip Circuit",
    "Le Castellet": "Paul Ricard",
    "Lusail": "Lusail",
    "Madrid": "Madring",
    "Marina Bay": "Marina Bay",
    "Singapore": "Marina Bay",
    "Melbourne": "Albert Park",
    "Mexico City": "Autódromo Hermanos Rodríguez",
    "Miami": "Miami International Autodrome",
    "Miami Gardens": "Miami International Autodrome",
    "Monaco": "Monaco",
    "Monte Carlo": "Monaco",
    "Montréal": "Circuit Gilles Villeneuve",
    "Monza": "Monza",
    "Mugello": "Mugello",
    "Nürburgring": "Nürburgring",
    "Portimão": "Portimão",
    "Sakhir": "Bahrain International Circuit",
    "Shanghai": "Shanghai",
    "Silverstone": "Silverstone",
    "Sochi": "Sochi Autodrom",
    "Spa-Francorchamps": "Spa-Francorchamps",
    "Spielberg": "Red Bull Ring",
    "Suzuka": "Suzuka",
    "São Paulo": "Interlagos",
    "Yas Island": "Yas Marina",
    "Yas Marina": "Yas Marina",
    "Zandvoort": "Zandvoort",
}
# The schedule names some places by district, and Sepang by the race it stood in for.
CITIES = {
    "Marina Bay": "Singapore",
    "Miami Gardens": "Miami",
    "Monte Carlo": "Monaco",
    "Yas Island": "Abu Dhabi",
    "Yas Marina": "Abu Dhabi",
}
COUNTRIES = {"Abu Dhabi": "United Arab Emirates", "Great Britain": "United Kingdom"}
# Races on a different layout of their circuit, whose lap times don't compare with the others.
OTHER_LAYOUTS = {(2020, "Sakhir Grand Prix"): "Run on the much shorter Outer Loop"}
# Its saved laps have no safety car status, so they can't show this.
BEHIND_SAFETY_CAR = {(2021, "Belgian Grand Prix"): "Ran only behind the safety car"}
WET_SHARE = 0.25  # a race on dry tyres was wet if it rained for at least this much of it


def held(loaded: Iterable[seasons.Season]) -> pd.DataFrame:
    """Every Grand Prix with a result, with its circuit and winner."""
    frames = []
    for season in loaded:
        results = season.results
        won = results[
            (results["Session"] == races.RACE) & (results["Position"] == 1) & results["Classified"]
        ]
        frames.append(
            season.schedule.reindex(columns=["Round", "EventName", "Location", "Country"])
            .merge(won[["Round", "Name", "Team", "Grid"]], on="Round")
            .assign(Year=season.year)
        )
    everything = pd.concat(frames, ignore_index=True)
    circuit = everything["Location"].map(CIRCUITS).fillna(everything["Location"])
    return everything.assign(Circuit=circuit).sort_values(["Year", "Round"], ignore_index=True)


def place(location: str, country: str | None) -> tuple[str, str]:
    """The city and country to show for a location in the schedule."""
    if location == "Kuala Lumpur":
        return location, "Malaysia"
    country = country if isinstance(country, str) else ""
    return CITIES.get(location, location), COUNTRIES.get(country, country)


def latest_map(
    winners: pd.DataFrame, circuit: str, root: Path = races.DATA_DIR
) -> races.Race | None:
    """The newest saved race with the usual layout's outline, and its corners if any has them."""
    here = winners[winners["Circuit"] == circuit]
    unnumbered = None
    saved = races.saved_races(root).set_index(["Year", "Round"])["Path"]
    for row in here.iloc[::-1].itertuples():
        if (row.Year, row.EventName) in OTHER_LAYOUTS or (row.Year, row.Round) not in saved.index:
            continue
        race = races.read_race(saved[(row.Year, row.Round)])
        if not race.track.empty and not race.corners.empty:
            return race
        if unnumbered is None and not race.track.empty:
            unnumbered = race
    return unnumbered


def wet_race(race: races.Race) -> bool:
    """Whether anyone used wet-weather tyres, or it rained for long: a few drops don't count."""
    if race.laps["Compound"].isin(ideal_lap.WET_TYRES).any():
        return True
    return "Rainfall" in race.weather and bool(
        race.weather["Rainfall"].astype(bool).mean() >= WET_SHARE
    )


def race_facts(path: Path) -> dict:
    """What one saved race's laps say about it."""
    race = races.read_race(path)
    laps = race.laps
    neutral = analysis.neutralised_laps(laps)
    summary = analysis.race_summary(laps, race.order[0] if race.order else "")
    stops = strategy.pit_stops(laps)["Driver"].value_counts()
    completed = laps.groupby("Driver")["LapNumber"].max()
    finishers = completed[completed >= completed.max() * 0.9].index
    fastest = summary.fastest
    untimed = (race.year, race.event) in BEHIND_SAFETY_CAR
    return {
        "SafetyCar": untimed or bool(neutral["SC"]),
        "SafetyCarLaps": None if untimed else len(neutral["SC"]),
        "VirtualSafetyCar": bool(neutral["VSC"]),
        "RedFlag": summary.red_flag,
        "Wet": wet_race(race),
        "Stops": float(stops.reindex(finishers, fill_value=0).median()),
        "FastestLap": None if fastest is None else fastest.time.total_seconds(),
        "FastestDriver": None if fastest is None else fastest.driver,
    }


def history(winners: pd.DataFrame, circuit: str, root: Path = races.DATA_DIR) -> pd.DataFrame:
    """One row per Grand Prix at the circuit: its winner and, where laps are saved, its facts."""
    here = winners[winners["Circuit"] == circuit].reset_index(drop=True)
    saved = races.saved_races(root).set_index(["Year", "Round"])["Path"]
    facts = [
        race_facts(saved[key]) if key in saved.index else {}
        for key in zip(here["Year"], here["Round"], strict=True)
    ]
    columns = [
        "SafetyCar",
        "SafetyCarLaps",
        "VirtualSafetyCar",
        "RedFlag",
        "Wet",
        "Stops",
        "FastestLap",
        "FastestDriver",
    ]
    return here.join(pd.DataFrame(facts, columns=columns, index=here.index))


def usual_stops(history: pd.DataFrame) -> float | None:
    """The median race's stops per finisher, from dry races without a red flag if there are any."""
    timed = history.dropna(subset=["Stops"])
    plain = timed[~timed["Wet"].astype(bool) & ~timed["RedFlag"].astype(bool)]
    chosen = plain if not plain.empty else timed
    return float(chosen["Stops"].median()) if not chosen.empty else None
