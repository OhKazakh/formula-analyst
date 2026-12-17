"""What a race might have looked like with one pit stop on another lap.

Lap times in a dry race are fitted as a lap effect (fuel, rubber, anything the whole field
felt on that lap), plus the driver's pace, plus the compound and how old it is. Moving a stop
changes which tyre the car is on for some laps, and nothing else.

`python -m src.what_if` measures the model on held-out stints from every saved race.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import analysis, ideal_lap, races, strategy

MIN_CLEAN_LAPS = 300
MIN_COMPOUND_LAPS = 40
MIN_CARS_ON_LAP = 3  # fewer clean laps than this and the lap effect is one driver's noise
SLOW = 1.05  # laps this far over the field's median were held up or botched
MIN_STINT = 3
MIN_NEUTRAL_STOPS = 3  # fewer stops than this can't price a stop under a safety car
AGE_MARGIN = 3  # laps past the oldest tyre anyone ran before the estimate is flagged


def clean_laps(laps: pd.DataFrame) -> pd.DataFrame:
    clean = analysis.representative_laps(laps).dropna(
        subset=["LapTimeSeconds", "TyreLife", "Compound", "Stint"]
    )
    clean = clean[~clean["Compound"].isin(ideal_lap.WET_TYRES | {analysis.UNKNOWN_COMPOUND})]
    on_lap = clean.groupby("LapNumber")["LapTimeSeconds"]
    typical = clean["LapTimeSeconds"] <= on_lap.transform("median") * SLOW
    clean = clean[typical]
    cars = clean.groupby("LapNumber")["LapNumber"].transform("size")
    return clean[cars >= MIN_CARS_ON_LAP]


def refusal(race: races.Race) -> str | None:
    """Why this race's data can't support a what-if, or None if it can."""
    if race.session != races.RACE:
        return "Sprints are run without planned pit stops, so there's no stop to move."
    if ideal_lap.wet(race.weather, race.laps):
        return (
            "This race was wet for at least part of it. The right lap to stop then depends on "
            "the track drying or flooding, which tyre wear can't predict."
        )
    status = race.laps["TrackStatus"].fillna("").astype(str)
    if status.str.contains(analysis.RED_FLAG).any():
        return (
            "This race was red-flagged, when everyone can change tyres for free. Where a stop "
            "fell relative to the red flag mattered more than anything this model measures."
        )
    clean = len(clean_laps(race.laps))
    if clean < MIN_CLEAN_LAPS:
        return (
            f"This race has only {clean} clean green-flag laps, and measuring tyre wear from "
            f"it takes at least {MIN_CLEAN_LAPS}."
        )
    if strategy.pit_loss(green_stops(race.laps)) is None:
        return "No stops under green flags could be timed, so there's no pit loss to work with."
    return None


def neutral_laps(laps: pd.DataFrame) -> set[int]:
    under = analysis.neutralised_laps(laps)
    return set(under["SC"]) | set(under["VSC"])


def under_neutral(lap: int, neutral: set[int]) -> bool:
    # A stop spans its in-lap and its out-lap.
    return lap in neutral or lap + 1 in neutral


def green_stops(laps: pd.DataFrame) -> pd.DataFrame:
    stops = strategy.pit_stops(laps)
    neutral = neutral_laps(laps)
    green = [not under_neutral(lap, neutral) for lap in stops["Lap"]]
    return stops[np.asarray(green, dtype=bool)]


@dataclass(frozen=True)
class Model:
    lap: dict[int, float]
    driver: dict[str, float]
    offset: dict[str, float]
    wear: dict[str, float]  # seconds per lap of tyre age
    oldest: dict[str, float]  # the oldest clean lap seen on each compound
    laps: dict[str, int]  # clean laps behind each compound

    def tyre(self, compound: str, age: float) -> float:
        # A fitted rate below zero is noise or track evolution, not tyres improving with age.
        return self.offset[compound] + max(self.wear[compound], 0.0) * age

    def predict(self, driver: str, lap: int, compound: str, age: float) -> float | None:
        if lap not in self.lap or driver not in self.driver or compound not in self.offset:
            return None
        return self.lap[lap] + self.driver[driver] + self.tyre(compound, age)


def fit(clean: pd.DataFrame, wear: bool = True) -> Model:
    laps = np.sort(clean["LapNumber"].unique())
    drivers = np.sort(clean["Driver"].unique())
    compounds = np.sort(clean["Compound"].unique())
    lap_is = (clean["LapNumber"].to_numpy()[:, None] == laps).astype(float)
    driver_is = (clean["Driver"].to_numpy()[:, None] == drivers[1:]).astype(float)
    compound_is = (clean["Compound"].to_numpy()[:, None] == compounds).astype(float)
    columns = [lap_is, driver_is, compound_is[:, 1:]]
    if wear:
        columns.append(compound_is * clean["TyreLife"].to_numpy(dtype=float)[:, None])
    design = np.hstack(columns)
    # The tiny ridge keeps the solve stable when pit laps line up and columns nearly coincide.
    solved = np.linalg.solve(
        design.T @ design + 1e-6 * np.eye(design.shape[1]),
        design.T @ clean["LapTimeSeconds"].to_numpy(dtype=float),
    )
    ends = np.cumsum([len(laps), len(drivers) - 1, len(compounds) - 1])
    lap_part, driver_part, offset_part, wear_part = np.split(solved, ends)
    grouped = clean.groupby("Compound")["TyreLife"]
    return Model(
        lap={int(lap): float(value) for lap, value in zip(laps, lap_part, strict=True)},
        driver=dict(zip(drivers, [0.0, *driver_part.tolist()], strict=True)),
        offset=dict(zip(compounds, [0.0, *offset_part.tolist()], strict=True)),
        wear=dict(
            zip(compounds, wear_part.tolist() if wear else [0.0] * len(compounds), strict=True)
        ),
        oldest=grouped.max().to_dict(),
        laps=grouped.size().to_dict(),
    )


@dataclass(frozen=True)
class Stop:
    lap: int  # the in-lap
    before: str
    after: str
    earliest: int
    latest: int


def movable_stops(laps: pd.DataFrame, driver: str) -> list[Stop]:
    """The driver's tyre stops, each with how far it can move without meeting another stop."""
    stops = strategy.pit_stops(laps)
    own = stops[stops["Driver"] == driver].sort_values("Lap")
    last = int(laps.loc[laps["Driver"] == driver, "LapNumber"].max())
    bounds = [0, *own["Lap"].astype(int), last]
    return [
        Stop(
            lap=int(row.Lap),
            before=str(row.From),
            after=str(row.To),
            earliest=bounds[index] + MIN_STINT,
            latest=bounds[index + 2] - MIN_STINT,
        )
        for index, row in enumerate(own.itertuples())
        if bounds[index] + MIN_STINT <= bounds[index + 2] - MIN_STINT
    ]


@dataclass(frozen=True)
class WhatIf:
    laps: pd.DataFrame  # LapNumber, Actual, Estimated
    tyres: float  # seconds gained or lost on the tyres, positive is slower
    pit: float  # seconds gained or lost from stopping under different conditions
    beyond: dict[str, int]  # compounds run past anything seen in this race, and to what age

    @property
    def total(self) -> float:
        return self.tyres + self.pit


class CantEstimate(ValueError):
    pass


def move(race_laps: pd.DataFrame, model: Model, driver: str, stop: Stop, to: int) -> WhatIf:
    for compound in (stop.before, stop.after):
        if model.laps.get(compound, 0) < MIN_COMPOUND_LAPS:
            raise CantEstimate(
                f"Only {model.laps.get(compound, 0)} clean laps in this race were on the "
                f"{compound.lower()} tyre, too few to know how it wore."
            )
    own = race_laps[race_laps["Driver"] == driver].set_index("LapNumber").sort_index()
    own.index = own.index.astype(int)
    worn, fresh = own["TyreLife"].get(stop.lap), own["TyreLife"].get(stop.lap + 1)
    if pd.isna(worn) or pd.isna(fresh):
        raise CantEstimate("The tyre ages around this stop weren't recorded.")

    neutral = neutral_laps(race_laps)
    was, now = under_neutral(stop.lap, neutral), under_neutral(to, neutral)
    pit = 0.0
    if was != now:
        green = green_stops(race_laps)
        all_stops = strategy.pit_stops(race_laps)
        slow = all_stops[~all_stops.index.isin(green.index)]
        cheap = strategy.pit_loss(slow)
        if cheap is None or len(slow) < MIN_NEUTRAL_STOPS:
            where = "that lap was" if now else "the real stop was"
            raise CantEstimate(
                f"Moving the stop there changes whether it happens under a safety car or VSC "
                f"({where}), and too few cars stopped under one to know what that's worth."
            )
        costs = {False: strategy.pit_loss(green), True: cheap}
        pit = costs[now] - costs[was]

    first = min(stop.lap, to) + 1
    deltas: dict[int, float] = {}
    beyond: dict[str, int] = {}

    def tyre_at(lap: int, pitted: int) -> tuple[str, float]:
        if lap <= pitted:
            return stop.before, worn + lap - stop.lap
        return stop.after, fresh + lap - pitted - 1

    after_stint = own.index[(own.index > stop.lap) & own["PitInTime"].notna().to_numpy()]
    stint_end = int(after_stint.min()) if len(after_stint) else int(own.index.max())
    for lap in own.index[(own.index >= first) & (own.index <= stint_end)]:
        compound, age = tyre_at(lap, to)
        if age > model.oldest.get(compound, 0) + AGE_MARGIN:
            beyond[compound] = max(beyond.get(compound, 0), int(age))
        if lap in neutral:
            continue  # behind the safety car the tyres don't set the pace
        deltas[lap] = model.tyre(compound, age) - model.tyre(*tyre_at(lap, stop.lap))

    actual = own["LapTimeSeconds"]
    estimated = actual.add(pd.Series(deltas, dtype=float), fill_value=0).reindex(own.index)
    # The stop's own cost, slow wheel gun and all, moves with it to the new in and out laps.
    field = race_laps[race_laps["PitInTime"].isna() & race_laps["PitOutTime"].isna()]
    typical = field.groupby("LapNumber")["LapTimeSeconds"].median()
    if to != stop.lap:
        for old, new in ((stop.lap, to), (stop.lap + 1, to + 1)):
            compound, age = tyre_at(old, stop.lap)
            base = None if old in neutral else model.predict(driver, old, compound, age)
            base = typical.get(old, np.nan) if base is None else base
            excess = actual.get(old, np.nan) - base
            if np.isfinite(excess):
                estimated[old] -= excess
                if new in estimated.index:
                    estimated[new] += excess + pit / 2
    return WhatIf(
        laps=pd.DataFrame(
            {"LapNumber": own.index, "Actual": actual.to_numpy(), "Estimated": estimated.to_numpy()}
        ),
        tyres=float(sum(deltas.values())),
        pit=float(pit),
        beyond=beyond,
    )


def finishing_position(
    race_laps: pd.DataFrame, classified: list[str], driver: str, seconds: float
) -> tuple[int, int] | None:
    """The driver's place in the result, and where `seconds` more or less would have put them.

    Only cars that finished on the same lap can change places with them. None if the driver
    wasn't classified or has no time at the flag.
    """
    if driver not in classified:
        return None
    timed = race_laps.dropna(subset=["Time"])
    timed = timed[timed["Driver"].isin(classified)]
    finish = timed.loc[timed.groupby("Driver")["LapNumber"].idxmax()].set_index("Driver")
    if driver not in finish.index:
        return None
    same = finish[finish["LapNumber"] == finish.at[driver, "LapNumber"]]
    times = same["Time"].dt.total_seconds()
    others = times.drop(driver)
    shift = int((others < times[driver] + seconds).sum() - (others < times[driver]).sum())
    place = classified.index(driver) + 1
    return place, place + shift


def validate(root: Path = races.DATA_DIR) -> pd.DataFrame:
    """Each long enough stint predicted from the rest of its race, with and without tyre wear.

    One row per held-out stint: its laps, the mean absolute error per lap, and the error in
    its average lap time (which is what a moved stop's total depends on).
    """
    rows = []
    for year, path in races.saved_races(root)[["Year", "Path"]].itertuples(index=False):
        race = races.read_race(path)
        if refusal(race):
            continue
        clean = clean_laps(race.laps)
        stint = clean["Driver"] + ":" + clean["Stint"].astype(str)
        for name, count in stint.value_counts().items():
            held, rest = clean[stint == name], clean[stint != name]
            driver, compound = held["Driver"].iloc[0], held["Compound"].iloc[0]
            if count < 8 or (rest["Driver"] == driver).sum() < 5:
                continue
            if (rest["Compound"] == compound).sum() < MIN_COMPOUND_LAPS:
                continue
            held = held[held["LapNumber"].isin(rest["LapNumber"])]
            if len(held) < 5:
                continue
            for wear in (True, False):
                model = fit(rest, wear)
                predicted = [
                    model.predict(driver, int(lap), compound, age)
                    for lap, age in zip(held["LapNumber"], held["TyreLife"], strict=True)
                ]
                error = np.asarray(predicted) - held["LapTimeSeconds"].to_numpy()
                rows.append(
                    {
                        "Year": year,
                        "Race": path.name,
                        "Model": "tyre wear" if wear else "no wear",
                        "Laps": len(held),
                        "LapError": float(np.abs(error).mean()),
                        "StintError": float(abs(error.mean())),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    scores = validate()
    print(f"{scores.groupby(['Year', 'Race']).ngroups} races")
    for name, group in scores.groupby("Model", sort=False):
        lap = np.average(group["LapError"], weights=group["Laps"])
        print(
            f"{name}: {len(group)} held-out stints, {group['Laps'].sum()} laps, "
            f"mean error {lap:.3f} s a lap; stint average off by "
            f"{group['StintError'].mean():.3f} s a lap (median {group['StintError'].median():.3f})"
        )


if __name__ == "__main__":
    main()
