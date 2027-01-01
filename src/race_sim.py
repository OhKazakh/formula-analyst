"""Lap-by-lap Monte Carlo race simulator, for before the start and after any lap.

Three layers, each allowed to see less than the last:
- `extract` reads one weekend and splits it into what was known before the start, what was known
  as the leader finished each lap, and what is only known afterwards.
- `context` turns the afterwards part of *earlier* races into the chances the simulator needs.
- `simulate` plays out the laps that are left.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src import analysis, degradation, predictions, races, seasons, strategy

SOFT, MEDIUM, HARD, WET = range(4)
# 2018 still had seven names; these are the nearest of today's three.
COMPOUNDS = {
    "HYPERSOFT": SOFT,
    "ULTRASOFT": SOFT,
    "SUPERSOFT": SOFT,
    "SOFT": SOFT,
    "MEDIUM": MEDIUM,
    "HARD": HARD,
    "SUPERHARD": HARD,
    "INTERMEDIATE": WET,
    "WET": WET,
}
COMPOUNDS_2018 = COMPOUNDS | {"SOFT": MEDIUM, "MEDIUM": HARD}
MAX_AGE = 80
GREEN, SC, VSC, RED = range(4)
LAST_STATUS = {"4": SC, "5": RED, "6": VSC, "7": VSC}
FEATURES = ["QualiGap", "LongRun", "DriverPace", "TeamPace", "DriverQuali", "TeamQuali"]
# Where the pace regression starts before there are races to learn from.
FIRST_WEIGHTS = np.array([0.35, 0.05, 0.15, 0.25, 0.0, 0.1])
FORM_HALF_LIFE = 5.0


@dataclass(frozen=True)
class Params:
    """What the search tunes. The rest is measured from earlier races."""

    pace_scale: float = 1.0  # how far apart the cars are, against the regression
    pace_sd: float = 1.0  # doubt about a car's pace, against the regression's own error
    team_share: float = 0.5  # share of that doubt both cars of a team have in common
    wet_sd: float = 1.8  # how much more doubt there is in the wet
    lap_noise: float = 0.35  # lap-to-lap scatter, % of a lap
    grid_gap: float = 0.25  # seconds between grid slots after the first lap
    start_sd: float = 0.9  # scatter of the first lap, seconds
    pass_need: float = 0.9  # pace advantage, in %, for a coin-flip chance to pass
    pass_width: float = 0.35
    pass_circuit: float = 0.5  # how much a circuit's own passing record counts
    follow: float = 0.7  # seconds a held-up car sits behind
    clean_air: float = 0.1  # what leading is worth, in %: clean air, and pace kept in hand
    wear: float = 1.0
    compound_step: float = 0.25  # % of a lap between neighbouring compounds
    stint_sd: float = 0.18
    sc_stop: float = 0.55  # chance that a car with a stop to make takes it under a safety car
    sc_rate: float = 1.0
    out_rate: float = 1.0
    live_laps: float = 6.0  # independent laps that all of a car's laps so far are worth at most
    live_sd: float = 0.45  # scatter of one such lap, %
    live_half_life: float = 15.0
    cliff: float = 0.0  # seconds a lap lost for every lap a tyre is run past its life


# The average of the ten best of 754 tries on 2018-2024 (`scripts/backtest_sim.py`).
TUNED = Params(
    pace_scale=1.175,
    pace_sd=0.717,
    team_share=0.899,
    wet_sd=2.425,
    lap_noise=0.438,
    grid_gap=0.603,
    start_sd=0.315,
    pass_need=1.014,
    pass_width=0.077,
    pass_circuit=0.42,
    follow=1.563,
    clean_air=0.348,
    wear=0.971,
    compound_step=0.515,
    stint_sd=0.26,
    sc_stop=0.98,
    sc_rate=1.1,
    out_rate=1.125,
    live_laps=12.222,
    live_sd=0.751,
    live_half_life=32.863,
)
SITE_RUNS = 2000
# For choosing tyres. The win chances barely depend on tyre wear, so their search left softs far too
# good: one set could do 46 laps. These two make the quickest strategies match what teams really ran
# in the dry races of 2019 to October 2023 (`scripts/fit_cliff.py`).
STRATEGY = replace(TUNED, cliff=0.3, compound_step=0.1)

STAY = -1
SETS = np.array([3, 3, 2])  # most sets of softs, mediums and hards one car may race on

PARTS = {
    "tyre wear": {"wear": 0.0, "compound_step": 0.0},
    "pit stops": {"_pits": False},
    "traffic and overtaking": {"_traffic": False, "clean_air": 0.0},
    "safety cars": {"sc_rate": 0.0},
    "retirements": {"out_rate": 0.0},
    "first-lap changes": {"start_sd": 0.0},
    "live pace": {"live_laps": 0.0},
    "practice and form": {"_quali_only": True},
}


# --- one weekend -----------------------------------------------------------------------------


def _compounds(names: pd.Series, year: int) -> np.ndarray:
    table = COMPOUNDS_2018 if year == 2018 else COMPOUNDS
    return names.map(table).fillna(MEDIUM).to_numpy(dtype=int)


def visible(laps: pd.DataFrame, lap: int) -> tuple[pd.DataFrame, float]:
    """The laps finished by the moment the leader finishes `lap`, and that moment in seconds."""
    now = laps.loc[laps["LapNumber"] == lap, "Time"].min()
    return laps[laps["Time"] <= now], now.total_seconds()


def pace_deltas(laps: pd.DataFrame, drivers: list[str], last: int) -> np.ndarray:
    """Each car's clean laps against the field's median on the same lap, in %: drivers x laps."""
    # `IsAccurate` isn't used because FastF1 looks at the next lap to set it.
    clean = laps[
        laps["PitInTime"].isna()
        & laps["PitOutTime"].isna()
        & (laps["TrackStatus"] == analysis.GREEN_FLAG)
        & (laps["LapNumber"] > 1)
        & laps["LapTimeSeconds"].notna()
    ]
    grid = np.full((len(drivers), last), np.nan, dtype=np.float32)
    row = clean["Driver"].map({driver: i for i, driver in enumerate(drivers)})
    clean, row = clean[row.notna()], row.dropna().astype(int)
    grid[row, clean["LapNumber"].astype(int) - 1] = clean["LapTimeSeconds"]
    enough = (~np.isnan(grid)).sum(axis=0) >= 5
    grid[:, ~enough] = np.nan
    middle = np.full(last, np.nan)
    if enough.any():
        middle[enough] = np.nanmedian(grid[:, enough], axis=0)
    delta = (grid / middle - 1) * 100
    delta[np.abs(delta) > 4] = np.nan  # a mistake or damage, not pace
    return delta


def snapshot(laps: pd.DataFrame, drivers: list[str], lap: int, year: int) -> dict:
    """Everything the simulator may know as the leader finishes `lap`."""
    seen, now = visible(laps, lap)
    seen = races.change_tyres_in_the_pits(races.tyre_stints(seen))
    seen = seen.sort_values(["Driver", "LapNumber"])
    seconds = seen["Time"].dt.total_seconds()
    leader = seen.loc[seen["LapNumber"] == lap].sort_values("Time").iloc[0]
    durations = seconds.groupby(seen["Driver"]).diff()
    lead_lap = durations[leader.name]
    if np.isnan(lead_lap):
        lead_lap = leader["LapTimeSeconds"]
    recent = seen[
        (seen["LapNumber"] > lap - 6)
        & (seen["TrackStatus"] == analysis.GREEN_FLAG)
        & seen["PitInTime"].isna()
        & seen["PitOutTime"].isna()
        & (seen["LapNumber"] > 1)
    ]["LapTimeSeconds"]
    n = len(drivers)
    clock, age = np.full(n, np.inf), np.ones(n, dtype=int)
    compound, stops = np.full(n, MEDIUM), np.zeros(n, dtype=int)
    two = np.zeros(n, dtype=bool)
    last_rows = seen.groupby("Driver").tail(1).set_index("Driver")
    codes = pd.Series(_compounds(seen["Compound"], year), index=seen.index)
    stopped = seen.groupby("Driver")["Stint"].nunique()
    kinds = codes.groupby(seen["Driver"]).nunique()
    for i, driver in enumerate(drivers):
        if driver not in last_rows.index:
            continue
        row = last_rows.loc[driver]
        behind = lap - int(row["LapNumber"])
        expected = row["Time"].total_seconds() + behind * lead_lap
        # A car long overdue at the line has stopped somewhere.
        if behind and now - (expected - (behind - 1) * lead_lap) > max(25.0, 0.35 * lead_lap):
            continue
        clock[i] = expected if not behind else max(expected, now + 0.1)
        age[i] = np.clip(np.nan_to_num(row["TyreLife"], nan=behind + 1) + behind, 1, MAX_AGE - 1)
        compound[i] = codes[seen.index[seen["Driver"] == driver][-1]]
        stops[i] = max(int(stopped.get(driver, 1)) - 1, 0)
        two[i] = kinds[driver] > 1
        if pd.notna(row["PitInTime"]) and behind <= 1:
            # Last seen going into the pits; the new tyres and the time lost aren't known yet.
            stops[i], age[i], two[i] = stops[i] + 1, 1, True
            clock[i] += 1000.0  # marks the stop for `start_state`, which knows the pit loss
    return {
        "lap": lap,
        "clock": clock - now,
        "age": age,
        "compound": compound,
        "stops": stops,
        "two": two,
        "status": LAST_STATUS.get(str(leader["TrackStatus"])[-1:], GREEN),
        "base": float(recent.median()) if len(recent) >= 5 else np.nan,
        "delta": pace_deltas(seen, drivers, lap),
        "tyres": _tyre_grid(seen, codes, drivers, lap),
        "leader": drivers.index(leader["Driver"]),
        "wet": bool((compound[np.isfinite(clock)] == WET).mean() > 0.5),
    }


def _tyre_grid(
    laps: pd.DataFrame, codes: pd.Series, drivers: list[str], last: int
) -> tuple[np.ndarray, np.ndarray]:
    ages = np.ones((len(drivers), last), dtype=np.int8)
    kinds = np.full((len(drivers), last), MEDIUM, dtype=np.int8)
    row = laps["Driver"].map({driver: i for i, driver in enumerate(drivers)})
    known = row.notna()
    where = row[known].astype(int), laps.loc[known, "LapNumber"].astype(int) - 1
    ages[where] = laps.loc[known, "TyreLife"].fillna(1).clip(1, MAX_AGE - 1)
    kinds[where] = codes[known]
    return kinds, ages


def live_laps(path: Path, year: int, round_number: int) -> pd.DataFrame:
    """The race's laps as timed, with only the clock repairs `races` makes to broken feeds."""
    laps = pd.read_parquet(path / "laps.parquet")
    if (year, round_number) == (2020, 1):
        laps = races.restore_austria_2020(laps)
    if (year, round_number) == (2018, 2):
        laps = races.restore_bahrain_2018(laps)
    if fixed := races.OFFICIAL_LEADERS.get((year, round_number)):
        laps = races.lead_as_recorded(laps, fixed)
    return laps.dropna(subset=["Time"])


def snapshots(laps: pd.DataFrame, drivers: list[str], finish: int, year: int) -> list[dict]:
    """The state after every lap but the last. Laps the feed lost keep the state before them."""
    timed, states = set(laps["LapNumber"]), []
    for lap in range(1, finish):
        states.append(snapshot(laps, drivers, lap, year) if lap in timed else states[-1])
    return states


def review(race: races.Race, drivers: list[str]) -> dict:
    """What a finished race teaches about the ones after it."""
    laps = race.laps.dropna(subset=["Time"])
    last = int(laps["LapNumber"].max())
    delta = pace_deltas(laps, drivers, last)
    counts = (~np.isnan(delta)).sum(axis=1)
    pace = np.array(
        [np.nanmedian(d) if c >= 8 else np.nan for d, c in zip(delta, counts, strict=True)]
    )
    neutral = analysis.neutralised_laps(laps)
    red = laps.loc[laps["TrackStatus"].str.contains("5", na=False), "LapNumber"].nunique() > 0
    runs = {kind: _runs(neutral[kind]) for kind in ("SC", "VSC")}
    stops = strategy.pit_stops(laps)
    under = stops["Lap"].isin(neutral["SC"]) | (stops["Lap"] + 1).isin(neutral["SC"])
    done = laps.groupby("Driver")["LapNumber"].max()
    out = done[done < last - max(3, 0.06 * last)]
    positions = analysis.lap_positions(laps).pivot(
        index="Driver", columns="LapNumber", values="Position"
    )
    pits = laps[laps["PitInTime"].notna() | laps["PitOutTime"].notna()]
    busy = set(zip(pits["Driver"], pits["LapNumber"], strict=True))
    passes = chances = 0
    clear = set(range(3, last + 1)) - set(neutral["SC"]) - set(neutral["VSC"])
    timed = set(positions.columns)
    for lap in (lap for lap in clear & timed if lap - 1 in timed):
        before, after = positions[lap - 1].dropna().sort_values(), positions[lap]
        order = [d for d in before.index if (d, lap) not in busy and (d, lap - 1) not in busy]
        for ahead, behind in zip(order, order[1:], strict=False):
            if pd.notna(after[ahead]) and pd.notna(after[behind]):
                chances += 1
                passes += after[behind] < after[ahead]
    codes = pd.Series(_compounds(laps["Compound"], race.year), index=laps.index)
    stints = (
        laps.assign(Code=codes)
        .groupby(["Driver", "Stint"])
        .agg(Laps=("LapNumber", "size"), Code=("Code", "last"), Pit=("PitInTime", "count"))
    )
    # A last stint ended with the race, not with its tyres.
    ended = stints[(stints["Pit"] > 0) & (stints["Laps"] >= 5) & (stints["Code"] != WET)]
    return {
        "laps": last,
        "pace": pace,
        "sc": len(runs["SC"]),
        "vsc": len(runs["VSC"]),
        "red": bool(red),
        "sc_laps": runs["SC"],
        "out_first": int((out <= 1).sum()) + sum(d not in done.index for d in drivers),
        "out_later": int((out > 1).sum()),
        "driven": int(done.sum()),
        "starters": len(drivers),
        "loss": strategy.pit_loss(stops[~under]),
        "loss_sc": strategy.pit_loss(stops[under]),
        "passes": passes,
        "chances": chances,
        "stints": [ended.loc[ended["Code"] == c, "Laps"].tolist() for c in (SOFT, MEDIUM, HARD)],
        "green_lap": float(analysis.representative_laps(laps)["LapTimeSeconds"].median()),
    }


def _runs(laps: list[int]) -> list[int]:
    """Lengths of the unbroken stretches in a list of laps."""
    groups = np.split(np.array(laps), np.flatnonzero(np.diff(laps) > 1) + 1) if laps else []
    return [len(group) for group in groups]


def raining_at_start(weather: pd.DataFrame, laps: pd.DataFrame) -> bool:
    start = laps.loc[laps["LapNumber"] == 1, "Time"].min().total_seconds() - 150
    before = weather[(weather["Time"] <= start) & (weather["Time"] > start - 1200)]
    return bool(before["Rainfall"].astype(bool).any())


def sprint_pace(path: Path, drivers: list[str]) -> np.ndarray:
    laps = pd.read_parquet(path / "laps.parquet").dropna(subset=["Time"])
    delta = pace_deltas(laps, drivers, int(laps["LapNumber"].max()))
    counts = (~np.isnan(delta)).sum(axis=1)
    return np.array(
        [np.nanmedian(d) if c >= 6 else np.nan for d, c in zip(delta, counts, strict=True)]
    )


def extract(row: pd.Series, table: pd.DataFrame, root: Path = races.DATA_DIR) -> dict:
    """One weekend: `table` is its rows of `predictions.feature_table`."""
    year, round_number = int(row["Year"]), int(row["Round"])
    season = seasons.load_season(year, root)
    result = season.results[
        (season.results["Round"] == round_number) & (season.results["Session"] == "Race")
    ].sort_values("Driver")  # saved in finishing order, which must not reach the simulator
    drivers = result["Driver"].tolist()
    known = table.set_index("Driver").reindex(drivers)
    grid = result["Grid"].to_numpy(dtype=float)
    grid[grid <= 0] = np.nan  # from the pit lane
    slot = pd.Series(grid).fillna(100 + known["QualiPosition"].reset_index(drop=True).fillna(50))
    long_run = known["LongRun"].to_numpy(dtype=float)
    sprint = row["Path"] / "sprint"
    if (sprint / "laps.parquet").exists():
        pace = sprint_pace(sprint, drivers)
        pace = pace - np.nanmin(pace) if np.isfinite(pace).any() else pace
        long_run = np.where(np.isnan(pace), long_run, pace)  # a real race says more than practice
    race = races.read_race(row["Path"], telemetry=False)
    scheduled = races.json.loads((row["Path"] / "race.json").read_text())["total_laps"]
    laps = live_laps(row["Path"], year, round_number)
    finish = race.total_laps
    pole = pd.read_parquet(row["Path"] / "qualifying" / "laps.parquet")["LapTimeSeconds"].min()
    return {
        "year": year,
        "round": round_number,
        "event": row["EventName"],
        "location": season.schedule.set_index("Round")["Location"].get(round_number),
        "before": {
            "drivers": drivers,
            "teams": result["Team"].tolist(),
            "slot": slot.rank(method="first").to_numpy(dtype=int),
            "quali": known["QualiPosition"].to_numpy(dtype=float),
            "quali_gap": known["QualiGap"].to_numpy(dtype=float),
            "long_run": long_run,
            "laps": int(scheduled),
            "pole_lap": float(pole),
            "wet": raining_at_start(race.weather, laps),
        },
        "live": snapshots(laps, drivers, finish, year),
        "after": review(race, drivers)
        | {"winner": drivers.index(result.loc[result["Position"].idxmin(), "Driver"])},
    }


# --- what earlier races say ------------------------------------------------------------------


def _filled(values: np.ndarray, teams: list[str], cap: float = 4.0) -> np.ndarray:
    """Relative to the field's median, with gaps filled from the teammate, then the slow end."""
    values = pd.Series(np.minimum(values, cap))
    values = values.fillna(values.groupby(pd.Series(teams)).transform("mean"))
    fallback = values.quantile(0.75) if values.notna().any() else 0.0
    values = values.fillna(fallback)
    return (values - values.median()).to_numpy()


def _form(earlier: list[dict], key: str, names: list[str], by: str) -> np.ndarray:
    """Each driver's or team's recent average, fading by half every few races."""
    total = dict.fromkeys(names, 0.0)
    weight = dict.fromkeys(names, 0.0)
    for back, race in enumerate(reversed(earlier[-25:])):
        worth = 0.5 ** (back / FORM_HALF_LIFE)
        values = race["after"]["pace"] if key == "pace" else race["before"]["quali_gap"]
        values = values - np.nanmedian(values) if np.isfinite(values).any() else values
        for name, value in zip(race["before"][by], values, strict=True):
            if name in total and np.isfinite(value):
                total[name] += worth * min(value, 4.0)
                weight[name] += worth
    # Half a race's worth of "average", so one race isn't taken at face value.
    return np.array([total[n] / (weight[n] + 0.5) if weight[n] else np.nan for n in names])


def features(earlier: list[dict], before: dict) -> np.ndarray:
    teams = before["teams"]
    columns = [
        before["quali_gap"],
        before["long_run"],
        _form(earlier, "pace", before["drivers"], "drivers"),
        _form(earlier, "pace", teams, "teams"),
        _form(earlier, "quali", before["drivers"], "drivers"),
        _form(earlier, "quali", teams, "teams"),
    ]
    return np.column_stack([_filled(np.asarray(c, dtype=float), teams) for c in columns])


def fit_pace(rows: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, float]:
    """Weights that turn the features into race pace, and the error left over, in %."""
    pull = 60.0
    left, right = np.eye(len(FEATURES)) * pull, FIRST_WEIGHTS * pull
    squares, count = 0.35**2 * 40, 40.0
    for back, (x, y) in enumerate(reversed(rows)):
        known = np.isfinite(y)
        worth = 0.5 ** (back / 60)
        left = left + worth * x[known].T @ x[known]
        right = right + worth * x[known].T @ y[known]
    weights = np.linalg.solve(left, right)
    for x, y in rows[-60:]:
        known = np.isfinite(y)
        squares += ((y[known] - x[known] @ weights).clip(-1.5, 1.5) ** 2).sum()
        count += known.sum()
    return weights, float(np.sqrt(squares / count))


def _shrunk(here: list, everywhere: list, worth: float, fallback: float) -> float:
    general = np.mean(everywhere) if everywhere else fallback
    return float((np.sum(here) + worth * general) / (len(here) + worth))


def context(earlier: list[dict], race: dict, wear: np.ndarray) -> dict:
    """The simulator's inputs for `race`, from its own `before` and nothing later than `earlier`."""
    before = race["before"]
    # Spa 2021 never raced, so it says nothing about how races go.
    raced = [r for r in earlier if r["after"]["chances"]]
    past = [r["after"] for r in raced]
    same = [r["after"] for r in raced if r["location"] == race["location"]][-6:]

    def rate(key, per, worth, fallback):
        return _shrunk(
            [r[key] / r[per] for r in same], [r[key] / r[per] for r in past[-60:]], worth, fallback
        )

    def typical(key, fallback, worth):
        def good(rows):
            return [r[key] for r in rows if r[key] is not None and np.isfinite(r[key])]

        return _shrunk(good(same), good(past[-60:]), worth, fallback)

    life = []
    for code, fallback in ((SOFT, 0.27), (MEDIUM, 0.36), (HARD, 0.45)):
        shares = [[n / r["laps"] for n in r["stints"][code]] for r in past[-60:]]
        here = [[n / r["laps"] for n in r["stints"][code]] for r in same]
        shares = [np.median(s) for s in shares if s]
        here = [np.median(s) for s in here if s]
        life.append(_shrunk(here, shares, 1.5, fallback) * before["laps"])
    ratio = [r["after"]["green_lap"] / r["before"]["pole_lap"] for r in raced[-60:]]
    passing = rate("passes", "chances", 2, 0.03)
    general = np.mean([r["passes"] / r["chances"] for r in past[-60:]]) if past else 0.03
    rows = [(r["x"], r["after"]["pace"]) for r in earlier]
    weights, error = fit_pace(rows)
    x = features(earlier, before)
    return {
        "x": x,
        "pace": x @ weights,
        "pace_quali": x[:, 0] * 0.6,
        "pace_error": error,
        "weights": weights,
        "wear": wear,
        "base": before["pole_lap"] * (float(np.nanmean(ratio)) if ratio else 1.06),
        "loss": typical("loss", 22.0, 1),
        "loss_sc": typical("loss_sc", 12.0, 3),
        "sc": rate("sc", "laps", 3, 0.012),
        "vsc": rate("vsc", "laps", 3, 0.006),
        "red": float(np.mean([r["red"] for r in past[-60:]])) if past else 0.05,
        "sc_laps": np.array([n for r in past[-60:] for n in r["sc_laps"]] or [4]),
        "out_first": rate("out_first", "starters", 5, 0.03),
        "out_later": rate("out_later", "driven", 5, 0.002),
        "passing": float(np.log(passing / general)),
        "life": np.array([*life, 0.4 * before["laps"]]),
    }


def flat_wear() -> np.ndarray:
    """Seconds lost by age for each compound, until a season of named compounds is behind us."""
    slope = np.array([0.07, 0.05, 0.035, 0.05])
    return slope[:, None] * np.arange(MAX_AGE)


def wear_table(tyre_laps: pd.DataFrame, year: int, location: str) -> np.ndarray:
    """The tyre model's curves for a race, fitted on `tyre_laps`, which must all be earlier."""
    from src import model  # needs scikit-learn, which the live app doesn't install

    if tyre_laps["Race"].nunique() < 10:
        return flat_wear()
    fitted = model.pipeline().fit(tyre_laps[model.FEATURES], tyre_laps["Loss"])
    table = flat_wear()
    for code, compound in enumerate(degradation.DRY_COMPOUNDS):
        reach = int(tyre_laps.loc[tyre_laps["Compound"] == compound, "TyreLife"].quantile(0.95))
        ages = np.arange(degradation.FRESH_TYRE_AGE, reach + 1, dtype=float)
        rows = pd.DataFrame(
            {
                "Compound": compound,
                "Location": location,
                "TyreLife": ages,
                "StartAge": float(degradation.FRESH_TYRE_AGE),
                "Year": year,
            }
        )
        curve = np.maximum.accumulate(fitted.predict(rows[model.FEATURES]).clip(0))
        slope = max(curve[-1] / len(curve), 0.02)
        table[code] = np.interp(np.arange(MAX_AGE), ages, curve)
        beyond = np.arange(MAX_AGE) > reach
        table[code, beyond] = curve[-1] + slope * np.arange(1, beyond.sum() + 1)
    return table


# --- playing out a race ----------------------------------------------------------------------


def live_pace(ctx: dict, state: dict, prior: np.ndarray, sd: float, params: Params):
    """The prior pace of each car, moved towards what its laps so far show."""
    delta = state["delta"]
    kinds, ages = state["tyres"]
    base = ctx["base"]
    cost = ctx["wear"][kinds, ages] * params.wear * 100 / base
    cost = cost + (kinds.clip(max=HARD) - MEDIUM) * params.compound_step
    seen = ~np.isnan(delta)
    cost = np.where(seen, cost, np.nan)
    has = seen.any(axis=0)
    centre = np.zeros(delta.shape[1])
    if has.any():
        centre[has] = np.nanmedian(cost[:, has], axis=0)
    clean = np.where(seen, delta - (cost - centre), 0.0)
    back = np.arange(delta.shape[1])[::-1]
    worth = seen * 0.5 ** (back / params.live_half_life)
    total = worth.sum(axis=1)
    mean = (clean * worth).sum(axis=1) / np.maximum(total, 1e-9)
    laps = params.live_laps * total / (total + params.live_laps + 1e-9)
    precision = 1 / sd**2 + laps / params.live_sd**2
    return (prior / sd**2 + mean * laps / params.live_sd**2) / precision, np.sqrt(1 / precision)


@dataclass(frozen=True)
class View:
    """What a pit wall can see late on a lap: the last timing, everyone's tyres and the flags.

    Arrays are cars x runs, copies of the simulator's own. Nothing it draws in secret is here:
    true pace, how long tyres will last, how long a safety car stays out.
    """

    lap: int
    total: int
    clock: np.ndarray  # seconds, as the cars last crossed the line; infinite once retired
    kind: np.ndarray
    age: np.ndarray
    stopped: np.ndarray
    neutral: np.ndarray
    used: np.ndarray  # sets of each compound our car has used, compounds x runs


@dataclass(frozen=True)
class Entry:
    """The one car whose stops are decided from outside. No `decide` leaves it to the rules."""

    driver: int
    start: int  # the compound it starts on
    decide: Callable[[View], np.ndarray] | None = None  # per run: STAY or a compound to fit


def legal(choice: np.ndarray, view: View, driver: int) -> np.ndarray:
    """The choice, held to the rules: sets run out, and a dry race takes two dry compounds."""
    runs = np.arange(len(choice))
    left = view.total - view.lap  # laps the new tyres would do
    choice = np.where(view.used[choice, runs] >= SETS[choice], STAY, choice) if left else STAY
    choice = np.broadcast_to(choice, runs.shape)
    now = view.kind[driver]
    one = (view.used > 0).sum(axis=0) == 1
    last_call = one & (left == 1) & ((choice == STAY) | (choice == now))
    return np.where(last_call, np.where(now == MEDIUM, HARD, MEDIUM), choice)


def simulate(
    before: dict,
    ctx: dict,
    params: Params,
    state: dict | None = None,
    runs: int = 1000,
    seed: int = 0,
    without: dict | None = None,
) -> np.ndarray:
    """Each driver's share of `runs` played-out races won, from the grid or from a live `state`."""
    clock = play(before, ctx, params, state, runs, seed, without)
    return np.bincount(clock.argmin(axis=0), minlength=len(clock)).astype(float) / runs


def places(clock: np.ndarray, driver: int) -> np.ndarray:
    """Where a car finished in each run. Retired, it is placed right behind those still going."""
    return 1 + (clock < clock[driver]).sum(axis=0)


def play(
    before: dict,
    ctx: dict,
    params: Params,
    state: dict | None = None,
    runs: int = 1000,
    seed: int = 0,
    without: dict | None = None,
    entry: Entry | None = None,
) -> np.ndarray:
    """Every car's clock at the flag, cars x runs, infinite for a car that retired."""
    if entry and (state is not None or before["wet"]):
        raise ValueError("Outside decisions need a dry race, from its start.")
    without = without or {}
    params = replace(params, **{k: v for k, v in without.items() if not k.startswith("_")})
    pits, traffic = without.get("_pits", True), without.get("_traffic", True)
    rng = np.random.default_rng(seed)
    n, total = len(before["drivers"]), before["laps"]
    base, wear = ctx["base"], ctx["wear"] * params.wear
    step = np.array([-1, 0, 1, 0]) * params.compound_step * base / 100
    wet = state["wet"] if state else before["wet"]

    prior = ctx["pace_quali"] if without.get("_quali_only") else ctx["pace"]
    prior = prior * params.pace_scale
    doubt = max(ctx["pace_error"] * params.pace_sd * (params.wet_sd if wet else 1.0), 1e-3)
    sd = np.full(n, doubt)
    if state and params.live_laps > 0:
        prior, sd = live_pace(ctx, state, prior, doubt, params)
    teams = np.unique(before["teams"], return_inverse=True)[1]
    shared = rng.standard_normal((teams.max() + 1, runs))[teams]
    own = rng.standard_normal((n, runs))
    share = params.team_share
    pace = prior[:, None] + sd[:, None] * (np.sqrt(share) * shared + np.sqrt(1 - share) * own)

    life = ctx["life"][:, None, None] * np.exp(
        params.stint_sd * (0.7 * rng.standard_normal((1, 1, runs)))
        + params.stint_sd * 0.7 * rng.standard_normal((4, n, runs))
    )
    everyone = np.arange(n)[:, None], np.arange(runs)[None, :]
    alive = np.ones((n, runs), dtype=bool)
    neutral = np.zeros(runs, dtype=int)
    left_neutral = np.zeros(runs, dtype=int)
    if state is None:
        lap = 1
        start = params.grid_gap * (before["slot"][:, None] - 1.0)
        scatter = rng.standard_normal((n, runs)) * params.start_sd
        clock = start + scatter + pace * base / 100
        clock -= clock.min(axis=0)
        alive &= rng.random((n, runs)) >= ctx["out_first"] * params.out_rate
        kind = np.full((n, runs), MEDIUM)
        kind[rng.random((n, runs)) < 0.35] = SOFT
        if wet:
            kind[:] = WET
        if entry:
            kind[entry.driver] = entry.start
        # On lap 2 the first tyres start their second lap. Without an entry they stay a lap young,
        # as the simulator was tuned that way.
        age = np.full((n, runs), 2 if entry else 1)
        two = np.zeros((n, runs), dtype=bool)
        crash = rng.random(runs) < min(4 * ctx["sc"] * params.sc_rate, 0.6)
        neutral[crash] = SC
        left_neutral[crash] = rng.choice(ctx["sc_laps"], crash.sum())
    else:
        lap = state["lap"]
        clock = state["clock"].copy()
        in_pits = np.isfinite(clock) & (clock > 900)
        cheap = state["status"] in (SC, RED)
        clock[in_pits] += (ctx["loss_sc"] if cheap else ctx["loss"]) * 0.8 - 1000
        clock = np.repeat(clock[:, None], runs, axis=1)
        alive &= np.isfinite(clock)
        kind = np.repeat(state["compound"][:, None], runs, axis=1)
        kind[in_pits] = HARD if not wet else WET
        age = np.repeat(state["age"][:, None], runs, axis=1)
        two = np.repeat((state["two"] | (state["stops"] > 0))[:, None], runs, axis=1)
        if np.isfinite(state["base"]):
            base = state["base"]
        if state["status"] != GREEN and params.sc_rate > 0:
            neutral[:] = state["status"]
            left_neutral[:] = 1 + rng.integers(0, np.maximum(rng.choice(ctx["sc_laps"], runs), 1))
    clock[~alive] = np.inf
    must_stop_by = rng.integers(3, 16, size=(n, runs))
    if not wet:
        two = two | (kind == WET)
    need = params.pass_need - params.pass_circuit * ctx["passing"]
    if entry:
        used = np.zeros((3, runs), dtype=int)
        used[entry.start] = 1

    while lap < total:
        lap += 1
        remaining = total - lap + 1
        # A neutralisation starts at random, runs its laps and ends.
        begins = (neutral == GREEN) & (rng.random(runs) < (ctx["sc"] + ctx["vsc"]) * params.sc_rate)
        if begins.any():
            real = rng.random(runs) < ctx["sc"] / (ctx["sc"] + ctx["vsc"])
            red = rng.random(runs) < ctx["red"] * 0.5
            neutral[begins] = np.where(real, np.where(red, RED, SC), VSC)[begins]
            lengths = rng.choice(ctx["sc_laps"], runs)
            left_neutral[begins] = np.where(real, lengths, 2)[begins]
        slow = neutral != GREEN
        behind_car = (neutral == SC) | (neutral == RED)

        natural = pace * base / 100 + wear[kind, np.minimum(age, MAX_AGE - 1)] + step[kind]
        if params.cliff:
            natural += params.cliff * np.maximum(age - life[(kind, *everyone)], 0)
        natural[clock.argmin(axis=0), np.arange(runs)] -= params.clean_air * base / 100
        lap_time = natural + rng.standard_normal((n, runs)) * params.lap_noise * base / 100
        lap_time = np.where(slow, 0.0, lap_time)

        stop = np.zeros((n, runs), dtype=bool)
        if pits:
            limit = life[(kind, *everyone)]
            # Not worth new tyres for a short run home.
            stop = (age >= limit) & (remaining > 0.3 * limit) & ~slow
            stop |= ~two & (remaining <= must_stop_by)
            wants = (~two | (remaining + age > 1.15 * limit)) & (remaining > 3) & (age > 4)
            stop |= wants & slow & (rng.random((n, runs)) < params.sc_stop)
            stop &= alive
            if entry and entry.decide:
                seen = (clock, kind, age, two, neutral, used)
                view = View(lap, total, *(values.copy() for values in seen))
                choice = legal(entry.decide(view), View(lap, total, *seen), entry.driver)
                stop[entry.driver] = (choice != STAY) & alive[entry.driver]
            elif entry:
                stop[entry.driver] &= used.sum(axis=0) < SETS.sum()
            cost = np.where(behind_car, ctx["loss_sc"], ctx["loss"])
            cost = np.where(neutral == VSC, 0.65 * ctx["loss"], cost)
            cost = np.where(neutral == RED, 0.0, cost)
            slip = np.abs(rng.standard_normal((n, runs))) * 0.8
            if entry:
                slip = np.where(neutral == RED, 0.0, slip)  # nobody races the clock in a red flag
            lap_time = lap_time + stop * (cost + slip)
            fresh = np.where(remaining <= 1.1 * life[MEDIUM], MEDIUM, HARD)
            fresh = np.where((fresh == kind) & ~two, np.where(kind == HARD, MEDIUM, HARD), fresh)
            if wet:
                fresh = np.where(kind == WET, WET, fresh)
            if entry:
                me, each = entry.driver, np.arange(runs)
                if entry.decide:
                    fresh[me] = np.where(choice != STAY, choice, fresh[me])
                else:  # the rules choose between mediums and hards, and have as few sets as we do
                    for other in (MEDIUM, HARD, SOFT):
                        out = used[fresh[me], each] >= SETS[fresh[me]]
                        fresh[me] = np.where(out, other, fresh[me])
                used[fresh[me], each] += stop[me]
            kind = np.where(stop, fresh, kind)
            two |= stop
        age = np.where(stop, 1, age + 1)

        gone = rng.random((n, runs)) < ctx["out_later"] * params.out_rate
        alive &= ~gone
        moved = np.where(alive, clock + lap_time, np.inf)
        if traffic:
            moved = _resolve(clock, moved, natural, stop | ~alive, need, base, params, rng, slow)
        if behind_car.any():
            moved = _bunch(moved, behind_car, params.follow, base)
        clock = moved
        left_neutral -= slow
        neutral[left_neutral <= 0] = GREEN
    return clock


def _resolve(clock, moved, natural, free, need, base, params, rng, slow) -> np.ndarray:
    """Walk the queue from the front: a car that caught the one ahead passes it or sits behind."""
    order = np.argsort(clock, axis=0, kind="stable")
    t = np.take_along_axis(moved, order, axis=0)
    speed = np.take_along_axis(natural, order, axis=0) * 100 / base
    free = np.take_along_axis(free, order, axis=0)
    draw = rng.random(t.shape)
    for k in range(1, len(t)):
        caught = t[k] < t[k - 1] + params.follow
        if not caught.any():
            continue
        easy = free[k - 1] | free[k]
        gain = (speed[k - 1] - speed[k] - need) / params.pass_width
        clean = draw[k] < 1 / (1 + np.exp(-np.clip(gain, -30, 30)))
        by = caught & (t[k] < t[k - 1]) & (easy | (clean & ~slow))
        stuck = caught & ~by & ~easy
        t[k] = np.where(stuck, t[k - 1] + params.follow, t[k])
        for rows in (t, speed, free, order):
            ahead = rows[k - 1].copy()
            rows[k - 1] = np.where(by, rows[k], ahead)
            rows[k] = np.where(by, ahead, rows[k])
    out = np.empty_like(t)
    np.put_along_axis(out, order, t, axis=0)
    return out


def _bunch(clock: np.ndarray, which: np.ndarray, follow: float, base: float) -> np.ndarray:
    """Behind the safety car the gaps close up, except for cars a lap or more down."""
    order = np.argsort(clock, axis=0, kind="stable")
    t = np.take_along_axis(clock, order, axis=0)
    gap = t - t[0]
    queue = np.arange(len(t))[:, None] * follow
    closed = np.where(gap < 0.9 * base, np.minimum(gap, np.maximum(0.25 * gap, queue)), gap)
    t = np.where(which & np.isfinite(t), t[0] + closed, t)
    out = np.empty_like(t)
    np.put_along_axis(out, order, t, axis=0)
    return out


# --- every race, each from the ones before it -------------------------------------------------


def weekends(root: Path = races.DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    return races.saved_races(root), predictions.feature_table(root)


def lap_chances(race: dict) -> pd.DataFrame:
    """Every driver's chance to win before the start (lap 0) and after each lap but the last.

    Lap 1 is left out: as the leader finishes it, no other car has been timed yet.
    """
    seed = race["year"] * 100 + race["round"]
    frames = []
    for lap, state in enumerate([None, *race["live"]]):
        if lap == 1:
            continue
        chances = simulate(race["before"], race["ctx"], TUNED, state, SITE_RUNS, seed)
        frames.append(
            pd.DataFrame({"Lap": lap, "Driver": race["before"]["drivers"], "Chance": chances})
        )
    table = pd.concat(frames, ignore_index=True)
    return table.assign(Year=race["year"], Round=race["round"])[predictions.CHANCE_COLUMNS]


def build(root: Path = races.DATA_DIR) -> Path:
    """Add the races without saved chances, and redo the latest, whose data can be corrected.

    shortcut: an older race downloaded again by hand keeps its chances; delete the file to redo all.
    """
    from src import model  # needs scikit-learn, which the live app doesn't install

    saved, table = weekends(root)
    scored = predictions.all_race_results(root).dropna(subset=["Position"])
    scored = set(zip(scored["Year"], scored["Round"], strict=True))
    old = predictions.load_win_chances(root)
    done = set(zip(old["Year"], old["Round"], strict=True))
    tyres = None
    earlier, new = [], []
    rows = [
        row
        for _, row in saved.sort_values(["Year", "Round"]).iterrows()
        if (row["Year"], row["Round"]) in scored
        # Its download can fail on its own; the race is added once it arrives.
        and (row["Path"] / "qualifying" / "laps.parquet").exists()
    ]
    for row in rows:
        year, number = row["Year"], row["Round"]
        weekend = table[(table["Year"] == year) & (table["Round"] == number)]
        race = extract(row, weekend, root)
        wanted = (year, number) not in done or row is rows[-1]
        wear = flat_wear()
        if wanted:
            if tyres is None:
                bundled = model.bundled_races(root)
                order = dict(
                    zip(bundled["Race"], bundled["Year"] * 100 + bundled["Round"], strict=True)
                )
                tyres = model.training_table(bundled)
                tyre_order = tyres["Race"].map(order)
            wear = wear_table(tyres[tyre_order < year * 100 + number], year, race["location"])
        race["ctx"] = context(earlier, race, wear)
        race["x"] = race["ctx"]["x"]
        earlier.append(race)
        if wanted:
            new.append(lap_chances(race))
    path = predictions.win_chances_path(root)
    if new:
        fresh = pd.concat(new, ignore_index=True)
        redone = pd.MultiIndex.from_frame(fresh[["Year", "Round"]]).unique()
        kept = old[~pd.MultiIndex.from_frame(old[["Year", "Round"]]).isin(redone)]
        whole = pd.concat([kept, fresh], ignore_index=True) if len(kept) else fresh
        path.parent.mkdir(parents=True, exist_ok=True)
        whole.sort_values(["Year", "Round", "Lap"], kind="stable").astype(
            {"Chance": "float32"}
        ).to_parquet(path, index=False)
    return path


if __name__ == "__main__":
    print(build())
