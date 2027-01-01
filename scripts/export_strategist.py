"""Prepare the races of 2024-2026 for the AI strategist page.

    PYTHONPATH=. .venv/bin/python scripts/export_strategist.py                # resumes by race
    PYTHONPATH=. .venv/bin/python scripts/export_strategist.py --only 2024-4  # just that race
    PYTHONPATH=. .venv/bin/python scripts/export_strategist.py --stops        # after a new AI

One JSON file a race in views/strategist_races, and index.json, which says which races are ready and
why the others aren't. A race that is already there is left alone. `--stops` works out the AI's
stops again for those, and keeps their best plans, which are slow to find.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
from multiprocessing import Pool

from scripts import backtest_sim, robust
from scripts import score_strategist as score
from scripts.fit_cliff import dry
from scripts.prove_strategist import moved
from src import strategist_page as page
from src.race_sim import STRATEGY
from src.strategist import FixedPlan, fixed_plans

CORES = 10
SAVED_PLANS = robust.SHARED / "plans-2024.json"


def quick_plan(race: dict, driver: int, seed: int) -> dict[int, int]:
    """`score_strategist.best_plan`, but poor plans are dropped after one batch, not four."""
    total, start = race["before"]["laps"], race["starts"][driver]
    plans = fixed_plans(race["ctx"], STRATEGY, total, start)
    plans += [p for p in race["offered"][start] if p not in plans]

    def best(tries, seeds, keep):
        scores = [score.run(race, driver, FixedPlan(p), seeds).mean() for p in tries]
        return [tries[i] for i in score.np.argsort(scores)[:keep]]

    top = best(best(plans, range(seed, seed + 1), 8), range(seed + 1, seed + 4), 2)
    for number, step in enumerate((6, 3, 1)):
        first = seed + 10 * (number + 1)
        few = best(moved(top, step, total), range(first, first + 1), 5)
        top = best(few, range(first + 1, first + 4), 2)
    return best(top, range(seed + 50, seed + 56), 1)[0]


def saved_plans() -> dict[tuple[int, int], dict[int, int]]:
    if not SAVED_PLANS.exists():
        return {}
    return {
        (row["race"], row["driver"]): {int(lap): kind for lap, kind in row["plan"].items()}
        for row in json.loads(SAVED_PLANS.read_text())
    }


def one(task) -> tuple[dict[int, int], list[dict]]:
    index, driver, plan = task
    race = score.races[index]
    if plan is None:
        number = race["year"] * 100 + race["round"]
        plan = quick_plan(race, driver, score.SEARCH_SEED + (number - 202400) * 100)
    return plan, page.ai_stops(race, driver)


def status(race: dict, usable: set[tuple[int, int]]) -> str:
    if not dry(race):
        return page.WET
    if (race["year"], race["round"]) not in usable:
        return page.NO_TYRES
    ready = page.race_file(race["year"], race["round"]).exists()
    return page.READY if ready else page.WAITING


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="one race, as year-round")
    parser.add_argument("--stops", action="store_true", help="redo the AI's stops, a minute or so")
    args = parser.parse_args()
    known = [r for r in backtest_sim.prepare(9999) if 2024 <= r["year"] <= 2026]
    loaded = score.load(2024, 2026)
    usable = {(r["year"], r["round"]) for r in loaded}

    def write_index() -> None:
        found = {f"{r['year']}-{r['round']}": status(r, usable) for r in known}
        page.write_json(page.FOLDER / "index.json", found)

    write_index()
    todo = [
        r
        for r in loaded
        if args.only in (None, f"{r['year']}-{r['round']}")
        and page.race_file(r["year"], r["round"]).exists() == args.stops
    ]
    if not todo:
        print("nothing to prepare")
        return
    plans = saved_plans()
    if args.stops:
        for r in todo:
            best = page.load(r["year"], r["round"])["best"]
            plans |= {(r["year"] * 100 + r["round"], d): plan for d, plan in best.items()}
    with Pool(CORES, score.receive, (todo,)) as pool:
        for i, race in enumerate(todo):
            number, drivers = race["year"] * 100 + race["round"], list(race["starts"])
            tasks = [(i, d, plans.get((number, d))) for d in drivers]
            with robust.heavy(f"page export {number}"):
                done = dict(zip(drivers, pool.map(one, tasks, chunksize=1), strict=True))
            race["best"] = {d: plan for d, (plan, _) in done.items()}
            race["ai"] = {d: stops for d, (_, stops) in done.items()}
            page.save(race)
            write_index()
            print(f"{race['year']}-{race['round']} {race['event']}", flush=True)


if __name__ == "__main__":
    main()
