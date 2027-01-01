"""Score the old and the new strategist once on the dry races of 2018.

    PYTHONPATH=. .venv/bin/python scripts/score_2018.py          # resumes if interrupted
    PYTHONPATH=. .venv/bin/python scripts/score_2018.py --pilot  # two 2024 races, to test it

It refuses to run with uncommitted code, and never scores twice. The rules it follows were written
down in docs/strategist-v2-log.md before 2018 was opened.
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

from scripts import robust
from scripts import score_strategist as scoring
from src.doubter import make
from src.race_sim import STRATEGY
from src.strategist import FixedPlan, fixed_plans

OUT = Path("cache/v2")
FINAL_SEED, PLAN_SEED, RUNS = 12_000_000, 13_000_000, 2_000


def best_plan(race: dict, driver: int, seed: int) -> dict[int, int]:
    """`score_strategist.best_plan`, but poor plans go after one batch of races instead of four."""
    total, start = race["before"]["laps"], race["starts"][driver]
    plans = fixed_plans(race["ctx"], STRATEGY, total, start)
    plans += [p for p in race["offered"][start] if p not in plans]

    def best(tries, first, batches, keep):
        seeds = range(first, first + batches)
        scores = [scoring.run(race, driver, FixedPlan(p), seeds).mean() for p in tries]
        return [tries[i] for i in np.argsort(scores)[:keep]]

    top = best(best(plans, seed, 1, 8), seed + 1, 3, 2)
    for number, step in enumerate((6, 3, 1)):
        first = seed + 10 * (number + 1)
        top = best(best(scoring.moved(top, step, total), first, 1, 5), first + 1, 3, 2)
    return best(top, seed + 50, 6, 1)[0]


def usable(race: dict) -> bool:
    """Early 2018 has little history before it: skip a race whose measured numbers are missing."""
    return all(np.isfinite(np.asarray(v, float)).all() for k, v in race["ctx"].items() if k != "x")


def score(task) -> list[dict]:
    index, driver = task
    race = scoring.races[index]
    robust.races[:] = scoring.races
    plan = best_plan(race, driver, PLAN_SEED + index * 1000)
    rows = robust.compare(
        (make, index, driver, FINAL_SEED + index, plan, tuple(robust.WRONG), RUNS)
    )
    if driver in race["finished"]:
        true = STRATEGY, race["before"]["laps"], driver
        ours = robust.run(race, driver, make(race["ctx"], *true), FINAL_SEED + index, RUNS)
        team = FixedPlan(race["team"][driver])
        gain = robust.run(race, driver, team, FINAL_SEED + index, RUNS) - ours
        rows[0]["team"] = [gain.mean(), (gain > 0).mean(), (gain < 0).mean()]
    return json.loads(json.dumps(rows, default=float))


def resume(lines: Path, this: dict) -> list[dict]:
    """Rows already scored by exactly this code: one line a driver, after a line naming the code."""
    if not lines.exists():
        lines.write_text(json.dumps(this) + "\n")
        return []
    text = lines.read_text()
    whole = text[: text.rfind("\n") + 1]  # a line cut off by an interruption is scored again
    lines.write_text(whole)
    first, *rest = (json.loads(line) for line in whole.splitlines())
    if first != this:
        raise SystemExit(f"{lines} was started by other code or settings: {first}")
    return [row for rows in rest for row in rows]


def git(*command: str) -> str:
    return subprocess.run(["git", *command], capture_output=True, text=True, check=True).stdout


def main() -> None:
    pilot = "--pilot" in sys.argv
    with robust.heavy("score 2018" + " pilot" * pilot):
        finish(pilot)


def finish(pilot: bool) -> None:
    lines = OUT / ("score-2018-pilot.jsonl" if pilot else "score-2018.jsonl")
    final = lines.with_suffix(".json")
    if not pilot:
        if final.exists():
            raise SystemExit(f"Already scored, once: {final}")
        if git("status", "--porcelain", "src", "scripts", "docs"):
            raise SystemExit("Commit the code and the rules first.")
    loaded = scoring.load(2024, 2024, 2) if pilot else scoring.load(2018, 2018)
    kept = [race for race in loaded if usable(race)]
    print(f"{len(kept)} races, {len(loaded) - len(kept)} left out", flush=True)
    if len(kept) < (2 if pilot else 10):
        raise SystemExit("Too few races for a verdict: the old one stays.")
    wanted = {
        (r["year"] * 100 + r["round"], d): (i, d) for i, r in enumerate(kept) for d in r["starts"]
    }
    this = {
        "commit": git("rev-parse", "HEAD").strip(),
        "runs": RUNS,
        "seeds": [FINAL_SEED, PLAN_SEED],
    }
    this |= {"beliefs": json.loads(json.dumps(robust.WRONG)), "drivers": len(wanted)}
    done = resume(lines, this)
    have = {(row["race"], row["driver"]) for row in done}
    tasks = [task for key, task in wanted.items() if key not in have]
    with Pool(robust.CORES, scoring.receive, (kept,)) as pool, lines.open("a") as out:
        for rows in pool.imap_unordered(score, tasks):
            print(json.dumps(rows), file=out, flush=True)
            done += rows
    assert len(done) == len(wanted) * len(robust.WRONG)
    done.sort(key=lambda row: (row["race"], row["driver"]))
    robust.report(done)
    everything = robust.average(done, "old", tuple(robust.WRONG))
    true = robust.average(done, "old", ("true",))
    print("new against old, over all nine beliefs:", everything)
    print("new against old, true numbers:", true)
    keep = bool(everything["low"] > 0 and true["low"] > 0)
    print("keep the new one:", keep)
    team = robust.average(done, "team", ("true",))
    print("team, true numbers:", team)
    found = {"keep": keep, "all nine": everything, "true": true, "team": team}
    final.write_text(json.dumps(found, indent=1, default=float))


if __name__ == "__main__":
    main()
