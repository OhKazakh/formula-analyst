"""The numbers behind the AI strategist page.

What the AI would have done in a real race and why, that race lap by lap from its own timing, and
the simulated races that put your stops against the AI's. `scripts/export_strategist.py` saves the
slow part, a file for each race, and the page works from those.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from src import analysis, race_sim
from src.doubter import Doubter
from src.race_sim import (
    GREEN,
    HARD,
    LAST_STATUS,
    MEDIUM,
    RED,
    SC,
    SETS,
    STAY,
    STRATEGY,
    VSC,
    Entry,
    View,
    legal,
)
from src.strategist import NAMES, TRAINED, FixedPlan, Strategist

FOLDER = Path("views/strategist_races")
RUNS = 1000
# One visitor's races at a time: run side by side in one process they slow each other down 3 times.
TURN = threading.Lock()
SEED = 15_000_000  # plus the race and the driver; no training, search or score uses these
BEFORE = ("drivers", "teams", "slot", "laps", "wet")  # what `race_sim.play` reads
READY, WET, NO_TYRES, WAITING = "ready", "wet", "no tyre data", "waiting"
UNKNOWN = "UNKNOWN"  # a tyre the feed never named
FLAG_NAMES = {SC: "Safety car", VSC: "Virtual safety car", RED: "Red flag"}


def make_ai(ctx: dict, params: race_sim.Params, total: int, driver: int) -> Strategist:
    """The one place the page's AI is made."""
    return Doubter(ctx, params, total, driver, TRAINED)


# --- the AI on the real race ----------------------------------------------------------------------


def ai_stops(race: dict, driver: int) -> list[dict]:
    """The AI's stops on the real race, each with the numbers it compared on that lap.

    Its tyres are its own from the start, but the car stays where the team's stops put it. It
    hears of a flag once the leader ends the lap, so up to a lap later than the team.
    """
    ctx, total = race["ctx"], race["before"]["laps"]
    ai = make_ai(ctx, STRATEGY, total, driver)
    kind, age, stops = race["starts"][driver], 2, []
    used = np.zeros((3, 1), dtype=int)
    used[kind] = 1
    for lap in range(2, min(race["driven"][driver], len(race["live"]) + 1) + 1):
        state = race["live"][lap - 2]
        clock = np.where(np.isnan(state["clock"]), np.inf, state["clock"])
        if not np.isfinite(clock[driver]):
            age += 1
            continue
        in_pits = np.isfinite(clock) & (clock > 900)  # marked so by `race_sim.snapshot`
        lost = ctx["loss_sc"] if state["status"] in (SC, RED) else ctx["loss"]
        clock = clock - in_pits * (1000 - 0.8 * lost)
        kinds, ages = state["compound"].copy(), state["age"].copy()
        stopped = state["two"] | (state["stops"] > 0)
        kinds[driver], ages[driver], stopped[driver] = kind, age, bool(stops)
        seen = (v[:, None] for v in (clock, kinds, ages, stopped))
        view = View(lap, total, *seen, np.array([state["status"]]), used)
        choice = int(legal(ai(view), view, driver)[0])
        if choice == STAY:
            age += 1
            continue
        numbers = {name: values[0].item() for name, values in ai.compare(view).items()}
        stops.append(numbers | {"lap": lap, "from": kind, "age": age, "to": choice})
        kind, age = choice, 1
        used[choice] += 1
    return stops


def why(stop: dict, since: int | None = None) -> str:
    """Why the AI stopped, in one sentence made only of the numbers it compared on that lap.

    `since` is the flag at the end of the lap of the stop: the AI hears of flags a lap late.
    """
    old, new = (f"{NAMES[stop[key]].lower()}s" for key in ("from", "to"))
    if stop["last_chance"]:
        return (
            "The rules ask for two compounds and this is the last chance to fit a second, so new "
            f"{new} go on whatever the stop costs."
        )
    gain, price, usual = stop["stay"] - stop["stop"], stop["price"], stop["usual"]
    extra = stop["extra"]
    short = price + extra - gain  # from zero up, the stop doesn't pay for itself
    if extra < (0.05 if short < 0 else 0):  # too small to show where it changes nothing
        extra = 0.0
    bonuses = [stop["held_up"], stop["lean"]]
    if short < 0:
        bonuses = []
    elif max(bonuses) > short:  # one is enough; the car ahead is the more telling
        bonuses = bonuses[:1] if bonuses[0] > short else bonuses[1:]
    # As many decimals as it takes for the numbers shown to add up to a stop.
    digits = 1
    while digits < 3 and (
        round(gain, digits) + sum(round(bonus, digits) for bonus in bonuses)
        <= round(price, digits) + round(extra, digits) + 1e-9
        or 0 < extra < 0.5 * 10**-digits
    ):
        digits += 1

    def seconds(value: float) -> str:
        return f"{value:.{digits}f}\u00a0s"  # never split over two lines

    laps = "1 lap" if stop["age"] == 1 else f"{stop['age']} laps"
    lead = FLAG_NAMES.get(stop["flag"], f"After {laps} on {old}")
    if stop["flag"] and since not in (None, stop["flag"]):
        then = f"by then a {FLAG_NAMES[since].lower()}" if since else "already over"
        lead += f", heard a lap late and {then}"
    cost = f"a stop costs {seconds(price)}" if price else "a stop costs no time"
    if stop["flag"] != GREEN and 0 < price < usual:
        cost += f" instead of {seconds(usual)}"
    if extra:
        joined = " plus" if " instead" not in cost else ", plus"
        cost += f"{joined if price else ', but'} {seconds(extra)} for traffic and lost places"
    paid = (
        f"new {new} should {'win back' if gain >= 0 else 'lose'} {seconds(abs(gain))} by the flag"
    )
    if short < 0:
        return f"{lead}: {cost}, and {paid}."
    # The stop doesn't pay on those numbers alone, so say what tipped it.
    held_up = f"adds {seconds(stop['held_up'])} for getting out from behind a car"
    lean = f"leans {seconds(stop['lean'])} towards stopping"
    if len(bonuses) == 2:
        tipped = f"{held_up} and {lean}"
    else:
        tipped = held_up if stop["held_up"] > short else lean
    return f"{lead}: {cost}, and {paid}; the AI {tipped}, which tips it."


# --- the real race, lap by lap --------------------------------------------------------------------


def real_race(laps: pd.DataFrame, drivers: list[str]) -> dict:
    """Order, gaps and tyres after every lap, and the last full lap of each car that retired.

    A row is driver, gap, compound, laps on that set and whether the car is in the pits. The gap
    is in seconds, or a whole number of laps as text: a car is lapped once the leader has ended
    the next lap before it ends this one. Lapped cars never drive the last lap; they stay in the
    order by the laps they did.
    """
    laps = laps.sort_values(["Driver", "LapNumber"])
    done = analysis.lap_positions(laps).groupby("Driver")["LapNumber"].max().astype(int)
    if "Sector3" in laps:  # some lapped cars miss the time of a last lap they did finish
        crossed = laps.dropna(subset=["Time", "Sector3"]).groupby("Driver")["LapNumber"].max()
        done = done.combine(crossed, max, fill_value=0).astype(int)
    timed = laps[laps["LapNumber"] <= laps["Driver"].map(done)]
    clock = timed.assign(Seconds=timed["Time"].dt.total_seconds()).pivot(
        index="LapNumber", columns="Driver", values="Seconds"
    )
    total = int(done.max())
    # A few laps miss their time in the feed; the car was somewhere between its laps either side.
    clock = clock.reindex(range(1, total + 1)).interpolate(limit_area="inside")
    lead = clock.min(axis=1).to_numpy()
    last = {d: int(done.get(d, 0)) for d in drivers}
    out = {d: n for d, n in last.items() if not n or (n < total and clock[d][n] < lead[-1] - 1)}
    sets = stints(laps)
    pits = set(laps.loc[laps["PitInTime"].notna(), ["Driver", "LapNumber"]].itertuples(index=False))
    order = []
    for lap in range(1, total + 1):
        rows = []
        for driver in drivers:
            if last[driver] < lap and driver in out:
                continue
            on = min(lap, last[driver])
            time = clock[driver][on]
            down = int((lead[on:] <= time).sum())
            # A set fitted at the end of this lap has done none yet.
            kind, first = next((k, a) for k, a, b in reversed(sets[driver]) if a <= on + 1)
            gap = f"+{down} lap{'s' * (down > 1)}" if down else round(time - lead[lap - 1], 1)
            rows.append((-on, time, [driver, gap, kind, on - first + 1, (driver, on) in pits]))
        order.append([row for *_, row in sorted(rows, key=lambda row: row[:2])])
    return {"order": order, "out": out, "stints": sets, "flags": flags(laps), "ends": ends(laps)}


def ends(laps: pd.DataFrame) -> list[int]:
    """The flag as the leader ended each lap, as the AI hears it a lap later."""
    timed = laps.dropna(subset=["Time"])
    leader = timed.loc[timed.groupby("LapNumber")["Time"].idxmin()]
    return [LAST_STATUS.get(str(codes)[-1:], GREEN) for codes in leader["TrackStatus"]]


def flags(laps: pd.DataFrame) -> list[list[int]]:
    """Runs of laps with a flag on any part of the leader's lap: the worst flag, first, last.

    The AI hears only the flag at the end of a lap, so its own stops keep that one.
    """
    timed = laps.dropna(subset=["Time"])
    leader = timed.loc[timed.groupby("LapNumber")["Time"].idxmin()]
    red = leader.loc[leader["TrackStatus"].str.contains("5", na=False), "LapNumber"]
    neutral = analysis.neutralised_laps(laps)
    worst = dict.fromkeys(neutral["VSC"], VSC) | dict.fromkeys(neutral["SC"], SC)
    worst |= dict.fromkeys(red.astype(int).tolist(), RED)
    runs: list[list[int]] = []
    for lap, kind in sorted(worst.items()):
        if runs and runs[-1][0] == kind and runs[-1][2] == lap - 1:
            runs[-1][2] = lap
        else:
            runs.append([kind, lap, lap])
    return runs


def stints(laps: pd.DataFrame) -> dict[str, list[list]]:
    """The sets each driver ran on: compound, first lap and last lap."""
    laps = laps.sort_values(["Driver", "LapNumber"])
    laps = laps.assign(Compound=laps.groupby(["Driver", "Stint"])["Compound"].transform("first"))
    # A set whose tyre was never recorded stays unknown, not the one before it.
    laps["Compound"] = laps["Compound"].mask(
        laps["Compound"].isna() & laps["Stint"].notna(), UNKNOWN
    )
    # A lap the tyre feed missed was driven on the set of the lap before it, or else after it.
    held = laps.groupby("Driver")[["Compound", "Stint"]].ffill()
    laps[["Compound", "Stint"]] = held.groupby(laps["Driver"]).bfill()
    found = {}
    for driver, own in laps.groupby("Driver"):
        runs = own.groupby("Stint", dropna=False)
        found[driver] = [
            [str(run["Compound"].iloc[0]), int(run["LapNumber"].min()), int(run["LapNumber"].max())]
            for _, run in runs
        ]
    return found


# --- your stops against the AI's ------------------------------------------------------------------


def plan_problem(stops: list[tuple[int, int]], start: int, total: int) -> str | None:
    """Why the simulator can't run these stops as written, or None. The AI obeys the same rules."""
    for number, (lap, _) in enumerate(stops, start=1):
        if not 1 < lap < total:
            return f"Stop {number} needs a lap from 2 to {total - 1}."
    laps = [lap for lap, _ in stops]
    for i, lap in enumerate(laps):
        if lap in laps[:i]:
            return f"Stops {laps.index(lap) + 1} and {i + 1} are both on lap {lap}. Move one."
    kinds = [start, *(kind for _, kind in stops)]
    for kind, name in enumerate(NAMES):
        if kinds.count(kind) > SETS[kind]:
            return (
                f"Your plan uses {kinds.count(kind)} sets of {name.lower()}s, counting the start, "
                f"and you have {SETS[kind]}. Change one {name.lower()} stop to another tyre."
            )
    if len(set(kinds)) == 1:
        others = " or ".join(name.lower() for kind, name in enumerate(NAMES) if kind != start)
        return (
            f"Your plan only uses {NAMES[start].lower()}s. The rules ask for two different tyres: "
            f"change at least one stop to {others}."
        )
    return None


def first_plan(race: dict, driver: int) -> dict[int, int]:
    """Where your plan starts: the team's own stops, or one stop at half distance."""
    if driver in race["finished"]:
        return race["team"][driver]
    other = HARD if race["starts"][driver] == MEDIUM else MEDIUM
    return {race["before"]["laps"] // 2: other}


def finishes(race: dict, driver: int, decide) -> np.ndarray:
    """The driver's finishing place in each simulated race. Everyone who asks meets the same luck:
    the seed depends only on the race and the driver."""
    number = race["year"] * 100 + race["round"]
    seed = SEED + (number - 202400) * 100 + driver
    entry = Entry(driver, race["starts"][driver], decide)
    with TURN:
        clock = race_sim.play(
            race["before"], race["ctx"], STRATEGY, runs=RUNS, seed=seed, entry=entry
        )
    return race_sim.places(clock, driver)


def rivals(race: dict, driver: int) -> dict[str, np.ndarray]:
    """What your stops are up against. The team is missing if its plan can't be run."""
    ai = make_ai(race["ctx"], STRATEGY, race["before"]["laps"], driver)
    found = {
        "ai": finishes(race, driver, ai),
        "best": finishes(race, driver, FixedPlan(race["best"][driver])),
    }
    if driver in race["finished"]:
        found["team"] = finishes(race, driver, FixedPlan(race["team"][driver]))
    return found


def against(yours: np.ndarray, theirs: np.ndarray) -> dict:
    """You against one rival in the same races. `winner` is "you", "them" or None.

    A win takes a better average place by more than luck explains, two standard errors of the
    difference, and being ahead more often than behind.
    """
    gain = theirs - yours  # places you finish higher
    ahead, behind = int((gain > 0).sum()), int((gain < 0).sum())
    luck = 2 * gain.std(ddof=1) / np.sqrt(len(gain))
    winner = None
    if gain.mean() > luck and ahead > behind:
        winner = "you"
    elif -gain.mean() > luck and behind > ahead:
        winner = "them"
    level = len(gain) - ahead - behind
    places = float(gain.mean())
    return {"ahead": ahead, "level": level, "behind": behind, "gain": places, "winner": winner}


# --- the saved races ------------------------------------------------------------------------------


def race_file(year: int, round_number: int, folder: Path = FOLDER) -> Path:
    return folder / f"{year}-{round_number}.json"


def write_json(path: Path, value: object) -> None:
    """Whole or not at all, so that an export stopped halfway leaves no broken file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(value, default=_plain, allow_nan=False))
    draft.replace(path)


def _plain(value):
    return value.tolist()  # NumPy arrays and numbers


def save(race: dict, folder: Path = FOLDER) -> None:
    """Python writes floats so that they read back exactly, so the page's races match these."""
    keep = ("year", "round", "event", "ctx", "starts", "team", "best", "ai", "finished")
    kept = {name: race[name] for name in keep} | {"driven": race["driven"]}
    kept["before"] = {name: race["before"][name] for name in BEFORE}
    write_json(race_file(race["year"], race["round"], folder), kept)


def load(year: int, round_number: int, folder: Path = FOLDER) -> dict:
    race = json.loads(race_file(year, round_number, folder).read_text())
    for name in ("starts", "driven", "ai"):
        race[name] = {int(driver): value for driver, value in race[name].items()}
    for name in ("team", "best"):
        race[name] = {
            int(driver): {int(lap): kind for lap, kind in plan.items()}
            for driver, plan in race[name].items()
        }
    race["ctx"] = {k: np.array(v) if isinstance(v, list) else v for k, v in race["ctx"].items()}
    race["before"]["slot"] = np.array(race["before"]["slot"])
    return race


def index(folder: Path = FOLDER) -> dict[str, str]:
    """`2024-5` and the like, with what the page can show for that race; empty before an export."""
    path = folder / "index.json"
    try:
        return json.loads(path.read_text()) if path.exists() else {}
    except ValueError:  # a damaged list: the export writes it again
        return {}
