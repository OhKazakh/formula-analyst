"""Day 3: score the locked strategist once on the dry races of 2025-2026.

    PYTHONPATH=. .venv/bin/python scripts/score_strategist.py          # resumes if interrupted
    PYTHONPATH=. .venv/bin/python scripts/score_strategist.py --pilot  # two 2024 races, to test it

It refuses to run with uncommitted code, and never scores twice. The rules it follows were written
down in docs/race-strategist-log.md before 2025-2026 was opened.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import backtest_sim
from scripts.fit_cliff import dry
from scripts.prove_strategist import app_plans, moved
from scripts.train_strategist import starting_tyres
from src import race_sim, strategy
from src import races as race_data
from src.race_sim import RED, SC, SETS, STAY, STRATEGY, Entry, View, legal
from src.strategist import NAMES, TRAINED, FixedPlan, Strategist, fixed_plans

OUT = Path("cache/strategist")
CORES, RUNS = 18, 250
FINAL_SEED, SEARCH_SEED, BATCHES = 7_000_000, 8_000_000, 8  # 2,000 races a driver
RIVALS = ("rules", "plan", "team")

races: list[dict] = []


def with_team(job) -> dict | None:
    """The race with what each team really did, and the plans the app would offer.

    None if the tyre feed was down at the start, as in Miami 2025.
    """
    race, path = job
    drivers, total = race["before"]["drivers"], race["before"]["laps"]
    laps = todays_names(race_data.read_race(path, telemetry=False).laps, race["year"])
    starts = starting_tyres(laps, drivers)
    if len(starts) < 10:
        print(f"left out: {race['year']} {race['event']}, {len(starts)} starting tyres", flush=True)
        return None
    last = laps.groupby("Driver")["LapNumber"].max()
    team, driven = {}, {}
    for d in starts:
        compounds, stops = strategy.driver_plan(laps, drivers[d])
        driven[d] = int(last[drivers[d]])
        if all(c in NAMES for c in compounds):
            team[d] = dict(zip(stops, map(NAMES.index, compounds[1:]), strict=True))
    # A car that stopped early never showed its whole plan. Same limit as `race_sim.review`.
    limit = last.max() - max(3, 0.06 * last.max())
    offered = {
        s: app_plans(laps, race["ctx"]["wear"], total, s) for s in sorted(set(starts.values()))
    }
    return race | {
        "starts": starts,
        "team": team,
        "driven": driven,
        "finished": [
            d for d in team if driven[d] >= limit and runs_as_written(team[d], starts[d], total)
        ],
        "offered": offered,
    }


def todays_names(laps: pd.DataFrame, year: int) -> pd.DataFrame:
    """2018 had seven dry compounds; the simulator maps them to today's three.

    Most of its races also lack the tyre on lap 1, and for the leader a few laps more. It is the
    first one seen after that, if the car didn't stop before.
    """
    if year != 2018:
        return laps
    names = {name: (*NAMES, "WET")[code] for name, code in race_sim.COMPOUNDS_2018.items()}
    laps = laps.assign(Compound=laps["Compound"].map(names)).sort_values(["Driver", "LapNumber"])
    stops = laps.groupby("Driver")["PitInTime"].transform(lambda s: s.notna().cumsum().shift())
    seen = laps.groupby([laps["Driver"], stops.fillna(0)])["Compound"].bfill()
    return laps.assign(Compound=laps["Compound"].where(laps["LapNumber"] != 1, seen))


def runs_as_written(plan: dict[int, int], start: int, total: int) -> bool:
    """Whether the simulator can run these stops: from lap 2, two compounds, sets to spare."""
    kinds = [start, *plan.values()]
    in_time = all(1 < lap < total for lap in plan)
    return in_time and len(set(kinds)) > 1 and all(kinds.count(c) <= SETS[c] for c in range(3))


def load(first: int, last: int, few: int | None = None) -> list[dict]:
    found = backtest_sim.prepare(2024 if last <= 2024 else 9999)
    found = [r for r in found if first <= r["year"] <= last and dry(r)][:few]
    saved = race_data.saved_races().set_index(["Year", "Round"])["Path"]
    with Pool(6) as pool:
        jobs = [(r, saved[r["year"], r["round"]]) for r in found]
        return [race for race in pool.map(with_team, jobs, chunksize=1) if race]


def receive(loaded: list[dict]) -> None:
    os.nice(10)
    races[:] = loaded


def run(race: dict, driver: int, decide, seeds) -> np.ndarray:
    entry = Entry(driver, race["starts"][driver], decide)
    before, ctx = race["before"], race["ctx"]
    clocks = [race_sim.play(before, ctx, STRATEGY, runs=RUNS, seed=s, entry=entry) for s in seeds]
    return np.concatenate([race_sim.places(clock, driver) for clock in clocks])


def best_plan(race: dict, driver: int, seed: int) -> dict[int, int]:
    """The one-stop or two-stop plan that finishes best for this driver, as on day 1."""
    total, start = race["before"]["laps"], race["starts"][driver]
    plans = fixed_plans(race["ctx"], STRATEGY, total, start)
    plans += [p for p in race["offered"][start] if p not in plans]

    def best(tries, seeds, keep):
        scores = [run(race, driver, FixedPlan(p), seeds).mean() for p in tries]
        return [tries[i] for i in np.argsort(scores)[:keep]]

    top = best(plans, range(seed, seed + 4), 3)
    for number, step in enumerate((6, 3, 1)):
        first = seed + 10 * (number + 1)
        top = best(moved(top, step, total), range(first, first + 4), 3)
    return best(top, range(seed + 50, seed + 62), 1)[0]


def on_the_pit_wall(race: dict, driver: int) -> dict[int, int]:
    """The stops the strategist calls on the real race, from the timing after each lap.

    Its tyres are its own from the start, but the car stays where the team's stops put it. It
    hears of a flag once the leader ends the lap, so up to a lap later than the team.
    """
    ctx, total = race["ctx"], race["before"]["laps"]
    ai = Strategist(ctx, STRATEGY, total, driver, TRAINED)
    kind, age, stops = race["starts"][driver], 2, {}
    used = np.zeros((3, 1), dtype=int)
    used[kind] = 1
    for lap in range(2, min(race["driven"][driver], len(race["live"]) + 1) + 1):
        state = race["live"][lap - 2]
        clock = np.where(np.isnan(state["clock"]), np.inf, state["clock"])
        in_pits = np.isfinite(clock) & (clock > 900)  # marked so by `race_sim.snapshot`
        lost = ctx["loss_sc"] if state["status"] in (SC, RED) else ctx["loss"]
        clock = clock - in_pits * (1000 - 0.8 * lost)
        kinds, ages, stopped = (
            state["compound"].copy(),
            state["age"].copy(),
            state["two"] | (state["stops"] > 0),
        )
        kinds[driver], ages[driver], stopped[driver] = kind, age, bool(stops)
        seen = (clock, kinds, ages, stopped)
        view = View(lap, total, *(v[:, None] for v in seen), np.array([state["status"]]), used)
        choice = int(legal(ai(view), view, driver)[0]) if np.isfinite(clock[driver]) else STAY
        if choice == STAY:
            age += 1
        else:
            stops[lap], kind, age = choice, choice, 1
            used[choice] += 1
    return stops


def disagreement(race: dict, driver: int, stops: dict[int, int]) -> float:
    """Share of laps on another compound than the team's, or on tyres over 5 laps older or newer."""

    def tyres(plan):
        kind, age, rows = race["starts"][driver], 1, []
        for lap in range(1, race["driven"][driver] + 1):
            rows.append((kind, age))
            kind, age = (plan[lap], 1) if lap in plan else (kind, age + 1)
        return np.array(rows)

    ours, theirs = tyres(stops), tyres(race["team"][driver])
    apart = (ours[:, 0] != theirs[:, 0]) | (np.abs(ours[:, 1] - theirs[:, 1]) > 5)
    return float(apart.mean())


def score(task) -> dict:
    index, driver = task
    race = races[index]
    number = race["year"] * 100 + race["round"]
    seeds = range(
        FINAL_SEED + (number - 202400) * 100, FINAL_SEED + (number - 202400) * 100 + BATCHES
    )
    plan = best_plan(race, driver, SEARCH_SEED + (number - 202400) * 100)
    ai = Strategist(race["ctx"], STRATEGY, race["before"]["laps"], driver, TRAINED)
    ours = run(race, driver, ai, seeds)
    others = {"rules": None, "plan": FixedPlan(plan)}
    if driver in race["finished"]:
        others["team"] = FixedPlan(race["team"][driver])
    row = {"race": number, "driver": race["before"]["drivers"][driver], "ai": ours.mean()}
    for name, decide in others.items():
        gain = run(race, driver, decide, seeds) - ours
        row[name] = {"gain": gain.mean(), "better": (gain > 0).mean(), "worse": (gain < 0).mean()}
    row |= {"start": race["starts"][driver], "laps": race["driven"][driver], "best_plan": plan}
    row |= {"team_stops": race["team"].get(driver), "ai_stops": on_the_pit_wall(race, driver)}
    if driver in race["finished"]:
        row["apart"] = disagreement(race, driver, row["ai_stops"])
    return json.loads(json.dumps(row, default=float))


def summary(rows: list[dict], names: dict[int, str]) -> dict:
    """Drivers averaged within each race, then races, with the 95% range over races."""
    result: dict = {"drivers": len(rows), "races": len(names)}
    seasons = sorted({row["race"] // 100 for row in rows})
    for years in (("all", seasons), *((str(year), (year,)) for year in seasons)):
        for rival in RIVALS:
            per: dict[int, list] = {}
            for row in rows:
                if rival in row and row["race"] // 100 in years[1]:
                    per.setdefault(row["race"], []).append(list(row[rival].values()))
            if len(per) < 2:
                continue
            each = np.array([np.mean(v, axis=0) for v in per.values()])
            gain, half = each[:, 0].mean(), 1.96 * each[:, 0].std(ddof=1) / np.sqrt(len(each))
            result[f"{years[0]} {rival}"] = {
                "gain": gain,
                "low": gain - half,
                "high": gain + half,
                "better": each[:, 1].mean(),
                "worse": each[:, 2].mean(),
                "races": len(each),
                "races_worse": int((each[:, 0] < 0).sum()),
                "drivers": sum(map(len, per.values())),
            }
    apart = {
        n: np.mean([r["apart"] for r in rows if r["race"] == n and "apart" in r]) for n in names
    }
    result["apart"] = [(names[n], n, apart[n]) for n in sorted(apart, key=lambda n: -apart[n])]
    return result


def main() -> None:
    pilot = "--pilot" in sys.argv
    lines = OUT / ("day3-pilot.jsonl" if pilot else "day3.jsonl")
    final = lines.with_suffix(".json")
    if not pilot:
        if final.exists():
            raise SystemExit(f"Already scored, once: {final}")
        changed = ["git", "status", "--porcelain", "src", "scripts"]
        if subprocess.run(changed, capture_output=True, text=True, check=True).stdout:
            raise SystemExit("Commit the code first: it must be locked before scoring.")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    loaded = load(2024, 2024, 2) if pilot else load(2025, 2026)
    done = [json.loads(line) for line in lines.read_text().splitlines()] if lines.exists() else []
    have = {(row["race"], row["driver"]) for row in done}
    tasks = [
        (i, d)
        for i, race in enumerate(loaded)
        for d in race["starts"]
        if (race["year"] * 100 + race["round"], race["before"]["drivers"][d]) not in have
    ]
    print(f"{len(loaded)} races, {len(tasks)} drivers to go", flush=True)
    with Pool(CORES, receive, (loaded,)) as pool, lines.open("a") as out:
        for row in pool.imap_unordered(score, tasks):
            print(json.dumps(row), file=out, flush=True)
            done.append(row)
    names = {r["year"] * 100 + r["round"]: r["event"] for r in loaded}
    done.sort(key=lambda row: (row["race"], row["driver"]))
    result = {"commit": commit.stdout.strip()} | summary(done, names)
    final.write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
