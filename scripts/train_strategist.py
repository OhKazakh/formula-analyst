"""Day 2: tune one set of weights on the dry races of 2019-2023, and choose on 2024 only.

Saved after every round (a few minutes); the same command carries on from the last one. It stops
when 2024 has not improved for `PATIENCE` rounds.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import pickle
import time
from dataclasses import astuple
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.fit_cliff import dry
from src import race_sim
from src import races as race_data
from src.race_sim import STRATEGY, Entry
from src.strategist import NAMES, RANGES, Strategist, Weights

SAVED = Path("cache/strategist/day2.json")
CORES = 18
RUNS = 250  # races for one driver, one race weekend and one seed
TRIES, KEEP, DRIVERS = 48, 8, 2  # settings a round, how many lead the next, drivers a race
PATIENCE, MAX_ROUNDS = 5, 30
BETTER = 0.005  # places; a smaller step on 2024 is noise
TRAIN_SEED, CHOOSE_SEED = 4_000_000, 5_000_000
LOW, HIGH = np.array(list(RANGES.values())).T

races: list[dict] = []


def starting_tyres(laps: pd.DataFrame, drivers: list[str]) -> dict[int, int]:
    """The tyre on lap 1 for every driver who ran a second lap; the team knows it at the start."""
    lap_one = laps[laps["LapNumber"] == 1].set_index("Driver")["Compound"]
    ran_on = set(laps.loc[laps["LapNumber"] == 2, "Driver"])
    return {
        d: NAMES.index(lap_one[name])
        for d, name in enumerate(drivers)
        if name in ran_on and lap_one.get(name) in NAMES
    }


def load(first: int, last: int) -> list[dict]:
    """The dry races of these seasons, with every driver's starting tyre and no later laps."""
    found = []
    saved = race_data.saved_races().set_index(["Year", "Round"])["Path"]
    for race in pickle.loads(Path("cache/sim/races-2024.pkl").read_bytes()):
        if not first <= race["year"] <= last or not dry(race):
            continue
        path = saved[race["year"], race["round"]]
        laps = race_data.read_race(path, telemetry=False).laps
        starts = starting_tyres(laps, race["before"]["drivers"])
        if len(starts) < 10:
            raise ValueError(f"{race['year']} {race['event']}: only {len(starts)} starting tyres")
        keep = {key: race[key] for key in ("year", "round", "event", "before", "ctx")}
        found.append(keep | {"starts": starts})
    return found


def receive(loaded: list[dict]) -> None:
    os.nice(10)
    races[:] = loaded


def place(task) -> float:
    """Average finishing place. No weights means the simulator's own rules."""
    weights, index, driver, seed = task
    race = races[index]
    before, ctx = race["before"], race["ctx"]
    ai = weights and Strategist(ctx, STRATEGY, before["laps"], driver, Weights(*weights))
    entry = Entry(driver, race["starts"][driver], ai)
    clock = race_sim.play(before, ctx, STRATEGY, runs=RUNS, seed=seed, entry=entry)
    return float(race_sim.places(clock, driver).mean())


def race_all(pool, settings: list, starts: list[tuple[int, int, int]]) -> np.ndarray:
    """Average places, settings x starts, everyone on the same (race, driver, seed) starts."""
    tasks = [(weights, *start) for weights in settings for start in starts]
    return np.array(pool.map(place, tasks, chunksize=8)).reshape(len(settings), -1)


def begin() -> dict:
    return {
        "round": 0,
        "centre": list(astuple(Weights())),
        "spread": ((HIGH - LOW) / 3).tolist(),
        "best": None,
        "history": [],
    }


def advance(state: dict, train, choose) -> dict:
    """One round: race a batch of settings, move towards the best, and score that on 2024.

    `train(settings, round)` gives average places, lower is better; `choose(weights)` gives the
    places gained on 2024. The draws depend only on the round, so a resumed run is the same run.
    """
    number = state["round"]
    centre, spread = np.array(state["centre"]), np.array(state["spread"])
    rng = np.random.default_rng([2, number])
    batch = np.clip(rng.normal(centre, spread, (TRIES, len(LOW))), LOW, HIGH)
    batch[0] = np.clip(centre, LOW, HIGH)
    scores = train([tuple(map(float, w)) for w in batch], number)
    leaders = batch[np.argsort(scores)[:KEEP]]
    centre = 0.3 * centre + 0.7 * leaders.mean(axis=0)
    spread = np.maximum(0.3 * spread + 0.7 * leaders.std(axis=0), (HIGH - LOW) * 0.02)
    gain = choose(tuple(map(float, centre)))
    row = {
        "round": number,
        "train": float(scores[0]),
        "gain_2024": gain,
        "weights": centre.tolist(),
    }
    best = state["best"]
    if best is None or gain > best["gain_2024"] + BETTER:
        best = row
    return {
        "round": number + 1,
        "centre": centre.tolist(),
        "spread": spread.tolist(),
        "best": best,
        "history": [*state["history"], row],
    }


def finished(state: dict) -> bool:
    best = state["best"]
    waited = state["round"] - 1 - best["round"] if best else 0
    return waited >= PATIENCE or state["round"] >= MAX_ROUNDS


def save(state: dict, path: Path) -> None:
    """Written whole or not at all, so a restart never finds half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_suffix(".tmp")
    fresh.write_text(json.dumps(state, indent=1))
    fresh.replace(path)


def main() -> None:
    training = load(2019, 2023)
    everything = training + load(2024, 2024)
    split = len(training)
    state = json.loads(SAVED.read_text()) if SAVED.exists() else begin()
    print(f"{split} races to train on, {len(everything) - split} to choose on;", end=" ")
    print(f"starting at round {state['round']}", flush=True)
    chosen = [
        (i, d, CHOOSE_SEED + i)
        for i in range(split, len(everything))
        for d in everything[i]["starts"]
    ]
    with Pool(CORES, receive, (everything,)) as pool:
        rules = race_all(pool, [None], chosen)[0]

        def train(settings, number):
            rng = np.random.default_rng([3, number])
            starts = [
                (i, int(d), TRAIN_SEED + number * 1000 + i)
                for i in range(split)
                for d in rng.choice(list(training[i]["starts"]), DRIVERS, replace=False)
            ]
            return race_all(pool, settings, starts).mean(axis=1)

        def choose(weights):
            return float((rules - race_all(pool, [weights], chosen)[0]).mean())

        if "untuned_2024" not in state:
            state["untuned_2024"] = choose(astuple(Weights()))
            print(f"untuned: 2024 {state['untuned_2024']:+.3f}", flush=True)
        while not finished(state):
            started = time.time()
            state = {"untuned_2024": state["untuned_2024"]} | advance(state, train, choose)
            save(state, SAVED)
            row, best = state["history"][-1], state["best"]["round"]
            print(
                f"round {row['round']}: 2024 {row['gain_2024']:+.3f}, best {best}",
                dict(zip(RANGES, np.round(row["weights"], 2).tolist(), strict=True)),
                f"{time.time() - started:.0f}s",
                flush=True,
            )
    print("finished; best round", state["best"])


if __name__ == "__main__":
    main()
