"""How a strategist does when its own numbers are wrong, on the dry races of 2024.

    PYTHONPATH=. .venv/bin/python scripts/robust.py               # the current strategist
    PYTHONPATH=. .venv/bin/python scripts/robust.py --fresh       # on seeds kept for the choice

The race always keeps the true numbers. Only what the strategist is told changes. Every strategist
is raced on the same seeds, and only one heavy job runs at a time.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import fcntl
import json
import pickle
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import stats

from src import race_sim
from src.race_sim import STRATEGY, Entry, Params
from src.strategist import TRAINED, FixedPlan, Strategist

DATA = Path("cache/v2/dry-2019-2024.pkl")
PLANS = Path("cache/v2/plans-2024.json")  # the best fixed plan of each driver
SHARED = Path(os.environ.get("ROBUST_SHARED", "cache/v2"))  # the lock and the list of jobs
CORES, RUNS = 10, 500  # leaves room for the light jobs: 12 processes in all
SEARCH_SEED, FRESH_SEED = 10_000_000, 11_000_000

# name: tyre wear, seconds of pit loss, gap between compounds. The first is the truth.
WRONG = {
    "true": (1.0, 0.0, 1.0),
    "wear +15%": (1.15, 0.0, 1.0),
    "wear -15%": (0.85, 0.0, 1.0),
    "wear +30%": (1.3, 0.0, 1.0),
    "wear -30%": (0.7, 0.0, 1.0),
    "pit loss +2 s": (1.0, 2.0, 1.0),
    "pit loss -2 s": (1.0, -2.0, 1.0),
    "compounds +50%": (1.0, 0.0, 1.5),
    "compounds -50%": (1.0, 0.0, 0.5),
}

races: list[dict] = []


def believe(ctx: dict, params: Params, wear: float, loss: float, gap: float):
    """The numbers a strategist is told. Tyres that wear faster also last less."""
    told = {"wear": ctx["wear"] * wear, "life": ctx["life"] / wear}
    told |= {"loss": ctx["loss"] + loss, "loss_sc": ctx["loss_sc"] + loss}
    return ctx | told, replace(params, compound_step=params.compound_step * gap)


def random_belief(rng: np.random.Generator) -> tuple[float, float, float]:
    """A wrong wear, pit loss and compound gap to train with, about as far off as `WRONG`."""
    wear, loss, gap = rng.normal(size=3).clip(-2, 2)
    return float(np.exp(0.18 * wear)), float(1.3 * loss), float(max(1 + 0.35 * gap, 0.2))


def load(first: int = 2024, last: int = 2024) -> list[dict]:
    return [r for r in pickle.loads(DATA.read_bytes()) if first <= r["year"] <= last]


def current(ctx, params, total, driver):
    return Strategist(ctx, params, total, driver, TRAINED)


def run(race: dict, driver: int, decide, seed: int, runs: int = RUNS) -> np.ndarray:
    entry = Entry(driver, race["starts"][driver], decide)
    clock = race_sim.play(race["before"], race["ctx"], STRATEGY, runs=runs, seed=seed, entry=entry)
    return race_sim.places(clock, driver)


def receive(loaded: list[dict]) -> None:
    os.nice(10)
    races[:] = loaded


def compare(task) -> list[dict]:
    """One driver: the strategist against its rivals under each belief, on the same seed."""
    make, index, driver, seed, plan, names, runs = task
    race = races[index]
    rivals = {"rules": run(race, driver, None, seed, runs)}
    if plan is not None:
        rivals["plan"] = run(race, driver, FixedPlan(plan), seed, runs)
    rows = []
    for name in names:
        ctx, params = believe(race["ctx"], STRATEGY, *WRONG[name])
        numbers = ctx, params, race["before"]["laps"], driver
        ours = run(race, driver, make(*numbers), seed, runs)
        against = dict(rivals)
        if make is not current:
            against["old"] = run(race, driver, current(*numbers), seed, runs)
        row = {"race": race["year"] * 100 + race["round"], "driver": driver, "belief": name}
        for rival, places in against.items():
            gain = places - ours
            row[rival] = [gain.mean(), (gain > 0).mean(), (gain < 0).mean()]
        rows.append(row)
    return rows


@contextmanager
def heavy(what: str):
    """Wait for the turn, then note how long the job took."""
    SHARED.mkdir(parents=True, exist_ok=True)
    with (SHARED / "heavy.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = time.time()
        try:
            yield
        finally:
            took = {"job": what, "minutes": round((time.time() - started) / 60, 2)}
            with (SHARED / "jobs.jsonl").open("a") as jobs:
                print(json.dumps(took), file=jobs)


def saved_plans() -> dict[tuple[int, int], dict[int, int]]:
    if not PLANS.exists():
        return {}
    rows = json.loads(PLANS.read_text())
    return {(r["race"], r["driver"]): {int(k): v for k, v in r["plan"].items()} for r in rows}


def evaluate(make, what: str, first_seed=SEARCH_SEED, names=tuple(WRONG), runs=RUNS) -> list[dict]:
    """`make(ctx, params, total, driver)` gives the strategist; it must be a top-level function."""
    loaded, plans = load(), saved_plans()
    tasks = [
        (make, i, d, first_seed + i, plans.get((r["year"] * 100 + r["round"], d)), names, runs)
        for i, r in enumerate(loaded)
        for d in r["starts"]
    ]
    with heavy(what), Pool(CORES, receive, (loaded,)) as pool:
        return [row for rows in pool.imap_unordered(compare, tasks) for row in rows]


def average(rows: list[dict], rival: str, names) -> dict:
    """Drivers averaged in each race, then races, with the 95% range over races."""
    per: dict[int, list] = {}
    for row in rows:
        if rival in row and row["belief"] in names:
            per.setdefault(row["race"], []).append(row[rival])
    each = np.array([np.mean(v, axis=0) for v in per.values()])
    # Student's t rather than 1.96: with about 15 races the usual range is too narrow.
    half = stats.t.ppf(0.975, len(each) - 1) * each[:, 0].std(ddof=1) / np.sqrt(len(each))
    gain, better, worse = each.mean(axis=0)
    return {"gain": gain, "low": gain - half, "high": gain + half, "better": better, "worse": worse}


def report(rows: list[dict]) -> None:
    names = [n for n in WRONG if any(r["belief"] == n for r in rows)]
    groups = {n: [n] for n in names} | {"all the wrong ones": names[1:]}
    for label, group in groups.items():
        if not group:
            continue
        line = f"{label:19}"
        for rival in ("rules", "plan", "old"):
            if any(rival in r for r in rows):
                a = average(rows, rival, group)
                line += f" | {rival} {a['gain']:+.3f} ({a['low']:+.3f} to {a['high']:+.3f})"
                line += f" better {a['better']:.1%} worse {a['worse']:.1%}"
        print(line)


def main() -> None:
    fresh = "--fresh" in sys.argv
    rows = evaluate(current, "current AI", FRESH_SEED if fresh else SEARCH_SEED)
    out = SHARED / f"robust-current{'-fresh' if fresh else ''}.json"
    out.write_text(json.dumps(rows))
    report(rows)


if __name__ == "__main__":
    main()
