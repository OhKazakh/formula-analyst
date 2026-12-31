"""What tyres must cost for real teams' choices to make sense: worn out, and by compound.

Teams that stop as often as they do, on the tyres they do, show what a worn tyre and a harder
one cost. For each size of the cliff and of the gap between compounds this compares the quickest
strategy in the simulator with what the field ran, over the dry races of 2019 up to the one the
strategist is first tried on.
"""

import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.race_sim import GREEN, TUNED, WET
from src.strategist import Weights, fresh_tyres, stop_price, time_to_go

UNTIL = 202322


def dry(race: dict) -> bool:
    kinds = [s["compound"][np.isfinite(s["clock"])] for s in race["live"][1:]]
    return bool(kinds) and not race["before"]["wet"] and not any((k == WET).any() for k in kinds)


def field(race: dict) -> np.ndarray:
    """Stops a car, and the share of laps on softs, mediums and hards, among the finishers."""
    last = race["live"][-1]
    going = np.isfinite(last["clock"])
    kinds = last["tyres"][0][going]
    return np.array([last["stops"][going].mean(), *((kinds == c).mean() for c in range(3))])


def quickest(race: dict, cliff: float, gap: float) -> np.ndarray:
    """The same for the quickest strategy with no safety car, from the best starting tyre."""
    ctx, total = race["ctx"], race["before"]["laps"]
    params = replace(TUNED, cliff=cliff, compound_step=gap)
    table = time_to_go(ctx, params, total, Weights())
    kind = int(table[1, 0, :, 1].argmin())
    age, two, stops, laps = 1, 0, 0, np.zeros(3)
    for lap in range(1, total + 1):
        laps[kind] += 1
        rest = fresh_tyres(table[lap + 1], two)[kind]
        if lap < total and rest.min() + stop_price(ctx, GREEN) < table[lap + 1, two, kind, age + 1]:
            two = two or int(rest.argmin() != kind)
            kind, age, stops = int(rest.argmin()), 1, stops + 1
        else:
            age += 1
    return np.array([stops, *(laps / total)])


def main() -> None:
    found = pickle.loads(Path("cache/sim/races-2024.pkl").read_bytes())
    found = [r for r in found if 201900 < r["year"] * 100 + r["round"] < UNTIL and dry(r)]
    found = [r for r in found if not r["after"]["red"]]  # tyres change for free under a red flag
    real = np.array([field(r) for r in found])
    print(len(found), "races. Field: stops, soft, medium, hard:", real.mean(axis=0).round(2))
    tries = []
    for cliff in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
        for gap in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.515):
            best = np.array([quickest(r, cliff, gap) for r in found])
            # The field's averages first; one stop counts like the whole race on another tyre.
            miss = np.abs(best.mean(axis=0) - real.mean(axis=0)).sum()
            tries.append((miss, np.abs(best - real).mean(), cliff, gap, best.mean(axis=0)))
    for miss, each, cliff, gap, best in sorted(tries, key=lambda row: row[0])[:12]:
        print(f"cliff {cliff} gap {gap}: miss {miss:.3f}, race by race {each:.3f}", best.round(2))


if __name__ == "__main__":
    main()
