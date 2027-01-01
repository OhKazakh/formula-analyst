"""Day 1: tune the strategist on one race, then compare it with the others on new seeds."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import pickle
import time
from collections import Counter
from dataclasses import asdict, astuple
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src import race_sim, races, strategy
from src.race_sim import STRATEGY, Entry
from src.strategist import NAMES, RANGES, FixedPlan, Strategist, Weights, fixed_plans, orders

YEAR, ROUND, DRIVER = 2023, 22, "GAS"  # chosen before anything was scored
OUT = Path("cache/strategist")
CORES = 18
RUNS = 1000
CHECK, FRESH = 500_000, 2_000_000  # seeds for picking between finalists, and for the final score
LOW, HIGH = np.array(list(RANGES.values())).T

job: dict = {}


def load() -> None:
    found = pickle.loads(Path("cache/sim/races-2024.pkl").read_bytes())
    race = next(r for r in found if (r["year"], r["round"]) == (YEAR, ROUND))
    race.pop("live")  # later laps have no business here
    saved = races.saved_races()
    path = saved.loc[(saved["Year"] == YEAR) & (saved["Round"] == ROUND), "Path"].iloc[0]
    laps = races.read_race(path, telemetry=False).laps
    compounds, stops = strategy.driver_plan(laps, DRIVER)
    codes = [NAMES.index(compound) for compound in compounds]
    job.update(
        race=race,
        laps=laps,
        driver=race["before"]["drivers"].index(DRIVER),
        start=codes[0],
        team=dict(zip(stops, codes[1:], strict=True)),
    )


def receive(loaded: dict) -> None:
    job.update(loaded)


def pilot(kind: str, what):
    if kind == "rules":
        return None
    if kind == "plan":
        return FixedPlan(what)
    race = job["race"]
    return Strategist(race["ctx"], STRATEGY, race["before"]["laps"], job["driver"], Weights(*what))


def places(task) -> np.ndarray:
    (kind, what), seed = task
    race = job["race"]
    entry = Entry(job["driver"], job["start"], pilot(kind, what))
    clock = race_sim.play(race["before"], race["ctx"], STRATEGY, runs=RUNS, seed=seed, entry=entry)
    return race_sim.places(clock, job["driver"])


def race_all(pool, entries: list, seeds: range) -> np.ndarray:
    """Finishing places, entries x races, everyone on the same seeds."""
    tasks = [(entry, seed) for entry in entries for seed in seeds]
    return np.array(pool.map(places, tasks, chunksize=1)).reshape(len(entries), -1)


def app_plans(laps, wear: np.ndarray, total: int, start: int) -> list[dict[int, int]]:
    """The Strategy tab's plans for this race. They use its own laps, so they have hindsight."""
    offsets = strategy.compound_offsets(laps, total, list(NAMES))
    ages = np.arange(1, wear.shape[1])
    curves = race_sim.pd.concat(
        race_sim.pd.DataFrame({"Compound": n, "TyreLife": ages, "Predicted": wear[c, 1:]})
        for c, n in enumerate(NAMES)
    )
    loss = strategy.pit_loss(strategy.pit_stops(laps))
    if loss is None:  # nobody stopped at racing speed, so the app has no plans either
        return []
    return orders(strategy.plans(curves, offsets, total, loss), total, start)


def moved(top: list[dict[int, int]], step: int, total: int) -> list[dict[int, int]]:
    """These plans, and each of them with one stop `step` laps earlier or later."""
    tries = list(top)
    for plan in top:
        laps, codes = list(plan), list(plan.values())
        for i in range(len(laps)):
            for shift in (-step, step):
                new = [lap + shift * (i == j) for j, lap in enumerate(laps)]
                if new == sorted(set(new)) and new[0] > 1 and new[-1] < total:
                    tries.append(dict(zip(new, codes, strict=True)))
    return [p for i, p in enumerate(tries) if p not in tries[:i]]


def best_plan(pool) -> dict[int, int]:
    """The plan that finishes best in the simulator, its laps then moved while that helps."""
    ctx, total = job["race"]["ctx"], job["race"]["before"]["laps"]
    plans = fixed_plans(ctx, STRATEGY, total, job["start"])
    ours = app_plans(job["laps"], ctx["wear"], total, job["start"])
    plans += [p for p in ours if p not in plans]
    scores = race_all(pool, [("plan", p) for p in plans], range(4)).mean(axis=1)
    top = [plans[i] for i in np.argsort(scores)[:6]]
    print("plans", [(describe(plans[i]), round(scores[i], 2)) for i in np.argsort(scores)[:6]])
    for step in (6, 3, 1):
        tries = moved(top, step, total)
        scores = race_all(pool, [("plan", p) for p in tries], range(10, 18)).mean(axis=1)
        top = [tries[i] for i in np.argsort(scores)[:6]]
    scores = race_all(pool, [("plan", p) for p in top], range(CHECK, CHECK + 12)).mean(axis=1)
    return top[int(scores.argmin())]


def learn(pool, rounds: int = 8, tries: int = 48, keep: int = 8) -> Weights:
    """Cross-entropy search: race a batch of settings, move towards the best, repeat."""
    rng = np.random.default_rng(1)
    centre = np.array(astuple(Weights()))
    spread = (HIGH - LOW) / 3
    finalists = [centre]
    for number in range(rounds):
        batch = np.clip(rng.normal(centre, spread, (tries, len(LOW))), LOW, HIGH)
        batch[0] = np.clip(centre, LOW, HIGH)
        seeds = range(1000 + number * 4, 1004 + number * 4)
        scores = race_all(pool, [("ai", tuple(w)) for w in batch], seeds).mean(axis=1)
        best = batch[np.argsort(scores)[:keep]]
        centre = 0.3 * centre + 0.7 * best.mean(axis=0)
        spread = np.maximum(0.3 * spread + 0.7 * best.std(axis=0), (HIGH - LOW) * 0.02)
        finalists.append(centre)
        print(f"round {number}: best {scores.min():.3f}, centre {scores[0]:.3f}", flush=True)
    seeds = range(CHECK, CHECK + 12)
    scores = race_all(pool, [("ai", tuple(w)) for w in finalists], seeds).mean(axis=1)
    return Weights(*map(float, finalists[int(scores.argmin())]))


def describe(stops: dict[int, int]) -> str:
    return " ".join(f"{lap}{NAMES[code][0]}" for lap, code in stops.items())


def looked_at(weights: Weights, seeds: range) -> None:
    """What the strategist did: its commonest tyres, when it stopped and how long tyres ran."""
    race, orders_run, first, stints, count = job["race"], Counter(), [], {0: [], 1: [], 2: []}, []
    total, start = race["before"]["laps"], job["start"]
    for seed in seeds:
        ai, log = pilot("ai", astuple(weights)), []

        def decide(view, ai=ai, log=log):
            choice = race_sim.legal(ai(view), view, job["driver"])
            log.append(np.where(np.isfinite(view.clock[job["driver"]]), choice, -9))
            return choice

        entry = Entry(job["driver"], start, decide)
        race_sim.play(race["before"], race["ctx"], STRATEGY, runs=RUNS, seed=seed, entry=entry)
        for run in np.array(log).T:
            if run[-1] == -9:
                continue  # retired
            at = np.flatnonzero(run >= 0)
            kinds = [start, *run[at]]
            orders_run["-".join(NAMES[k][0] for k in kinds)] += 1
            count.append(len(at))
            first.append(at[0] + 2)
            for kind, length in zip(kinds, np.diff((0, *(at + 2), total)), strict=True):
                stints[kind].append(int(length))
    whole = len(count)
    print("tyres run:", [(k, f"{v / whole:.0%}") for k, v in orders_run.most_common(8)])
    print("stops:", Counter(count), "first stop, 10/50/90%:", np.percentile(first, (10, 50, 90)))
    for kind, lengths in stints.items():
        if lengths:
            marks = np.percentile(lengths, (10, 50, 90, 100))
            print(f"  {NAMES[kind]:6} stint laps, 10/50/90/100%: {marks}")


def compare(name: str, gain: np.ndarray, seeds: int) -> dict:
    """Places gained, positive when the strategist finished ahead. Batches share a seed."""
    batch = gain.reshape(seeds, -1).mean(axis=1)
    half = 1.96 * batch.std(ddof=1) / np.sqrt(seeds)
    row = {"gain": gain.mean(), "low": gain.mean() - half, "high": gain.mean() + half}
    row |= {"better": (gain > 0).mean(), "worse": (gain < 0).mean()}
    print(
        f"against {name:6} {row['gain']:+.3f} places ({row['low']:+.3f} to {row['high']:+.3f}), "
        f"better {row['better']:.0%}, worse {row['worse']:.0%}"
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="what to call this attempt")
    parser.add_argument("--seeds", type=int, default=200, help="fresh batches of 1000 races")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    load()
    with Pool(CORES, receive, (job,)) as pool:
        plan = best_plan(pool)
        print(
            f"best plan {describe(plan)}; team {describe(job['team'])};",
            f"{time.time() - started:.0f}s",
        )
        weights = learn(pool)
        print({k: round(v, 2) for k, v in asdict(weights).items()}, f"{time.time() - started:.0f}s")
        entries = [("ai", astuple(weights)), ("rules", None), ("plan", plan), ("plan", job["team"])]
        entries.append(("ai", astuple(Weights())))
        scores = race_all(pool, entries, range(FRESH, FRESH + args.seeds))
    names = ["ai", "rules", "plan", "team", "untuned"]
    print({n: round(float(s.mean()), 3) for n, s in zip(names, scores, strict=True)})
    rows = {
        n: compare(n, s - scores[0], args.seeds) for n, s in zip(names[1:], scores[1:], strict=True)
    }
    looked_at(weights, range(4))
    result = {"weights": asdict(weights), "plan": plan, "races": scores.shape[1], "against": rows}
    (OUT / f"day1-{args.name}.json").write_text(json.dumps(result, indent=1, default=float))
    print(f"{time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
