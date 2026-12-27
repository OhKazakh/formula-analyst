"""Backtest the race simulator: `prepare`, `search`, `ablate`, `lock`, then `score` once.

2018-2024 is for tuning. 2025-2026 can't be read until `lock` has written the choices down, and
`score` refuses to run twice. Everything goes to `cache/sim`, race by race, so it can resume.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import pickle
import time
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from src import model, race_model, race_sim
from src.predictions import FEATURES
from src.race_sim import PARTS, Params

OUT = Path("cache/sim")
LOCK = OUT / "lock.json"
FINAL = OUT / "final.json"
LAST_TUNING_YEAR = 2024
CORES = 3
SHARES = np.arange(5, 100, 5) / 100
SEARCH_SHARES = (0.1, 0.25, 0.4, 0.55, 0.7, 0.85)
TARGET = 0.78  # aim above 75%, since the choice itself flatters the tuning years
LEAST_CALLS = 20

RANGES = {
    "pace_scale": (0.5, 1.8),
    "pace_sd": (0.3, 1.6),
    "team_share": (0.0, 1.0),
    "wet_sd": (1.0, 3.5),
    "lap_noise": (0.1, 0.8),
    "grid_gap": (0.1, 0.7),
    "start_sd": (0.05, 2.0),
    "pass_need": (0.2, 2.0),
    "pass_width": (0.02, 0.8),
    "pass_circuit": (0.0, 1.0),
    "follow": (0.3, 3.0),
    "clean_air": (0.0, 0.5),
    "wear": (0.3, 1.5),
    "compound_step": (0.0, 0.6),
    "stint_sd": (0.05, 0.4),
    "sc_stop": (0.1, 1.0),
    "sc_rate": (0.4, 1.8),
    "out_rate": (0.4, 1.8),
    "live_laps": (1.0, 25.0),
    "live_sd": (0.15, 1.0),
    "live_half_life": (4.0, 50.0),
}


# --- data ----------------------------------------------------------------------------------------


def _extract(job):
    row, table, path = job
    if not path.exists():
        path.write_bytes(pickle.dumps(race_sim.extract(row, table)))


def _wear(job):
    path, tyre_laps, year, location = job
    if not path.exists():
        path.write_bytes(pickle.dumps(race_sim.wear_table(tyre_laps, year, location)))


def prepare(last_year: int) -> list[dict]:
    """Every race up to `last_year` with its context, each built from the races before it."""
    if last_year > LAST_TUNING_YEAR and not LOCK.exists():
        raise SystemExit("2025-2026 stays closed until the choices are locked.")
    done = OUT / f"races-{last_year}.pkl"
    if done.exists():
        return pickle.loads(done.read_bytes())
    for folder in ("extracted", "wear"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    saved, table = race_sim.weekends()
    saved = saved[saved["Year"] <= last_year].sort_values(["Year", "Round"])
    rows = [row for _, row in saved.iterrows()]
    names = [f"{row['Year']}-{row['Round']:02d}.pkl" for row in rows]
    mine = [table[(table["Year"] == r["Year"]) & (table["Round"] == r["Round"])] for r in rows]
    paths = [OUT / "extracted" / name for name in names]
    with Pool(CORES) as pool:
        pool.map(_extract, zip(rows, mine, paths, strict=True), chunksize=1)
        found = [pickle.loads(path.read_bytes()) for path in paths]
        bundled = model.bundled_races()
        bundled = bundled[bundled["Year"] <= last_year]
        tyres = model.training_table(bundled)
        order = dict(zip(bundled["Race"], bundled["Year"] * 100 + bundled["Round"], strict=True))
        tyre_order = tyres["Race"].map(order)
        jobs = [
            (
                OUT / "wear" / n,
                tyres[tyre_order < r["year"] * 100 + r["round"]],
                r["year"],
                r["location"],
            )
            for n, r in zip(names, found, strict=True)
        ]
        pool.map(_wear, jobs, chunksize=1)
    earlier: list[dict] = []
    for name, race in zip(names, found, strict=True):
        wear = pickle.loads((OUT / "wear" / name).read_bytes())
        race["ctx"] = race_sim.context(earlier, race, wear)
        race["x"] = race["ctx"]["x"]
        earlier.append(race)
    done.write_bytes(pickle.dumps(earlier))
    return earlier


# --- playing races out ---------------------------------------------------------------------------

_races: list[dict] = []


def _load(last_year: int):
    _races[:] = pickle.loads((OUT / f"races-{last_year}.pkl").read_bytes())


def state_at(race: dict, share: float) -> dict | None:
    """The last state by that share of the scheduled distance; None if no lap was finished."""
    done = min(int(share * race["before"]["laps"]), len(race["live"]))
    return race["live"][done - 1] if done else None


def play(job) -> dict:
    """One race at each asked-for moment: every driver's chance, before the start and live."""
    index, params, shares, runs, seed, without = job
    race = _races[index]
    drivers = race["before"]["drivers"]
    out = {"race": index, "winner": race["after"]["winner"], "chances": [], "leaders": []}
    for number, share in enumerate((0.0, *shares)):
        state = state_at(race, share) if share else None
        chances = race_sim.simulate(
            race["before"],
            race["ctx"],
            Params(**params),
            state,
            runs,
            seed=seed * 1000 + index * 50 + number,
            without=without,
        )
        out["chances"].append(np.round(chances, 5).tolist())
        leader = state["leader"] if state else int(race["before"]["slot"].argmin())
        out["leaders"].append(leader)
    assert len(chances) == len(drivers)
    return out


def loss(result: dict, runs: int) -> np.ndarray:
    chances = np.array(result["chances"])
    n = chances.shape[1]
    # Half a win for everyone, so a chance the runs never hit isn't infinitely wrong.
    return -np.log((chances[:, result["winner"]] * runs + 0.5) / (runs + 0.5 * n))


# --- search --------------------------------------------------------------------------------------


def objective(losses: np.ndarray) -> float:
    """`losses` is races x moments: the start counts as much as all the live moments together."""
    return float(losses[:, 0].mean() + losses[:, 1:].mean())


def propose(number: int, tried: list[tuple[float, dict]]) -> dict:
    rng = np.random.default_rng(number)
    if number == 0:
        return asdict(Params())
    if number < 90 or rng.random() < 0.05:
        return {k: float(rng.uniform(low, high)) for k, (low, high) in RANGES.items()}
    best = sorted(tried, key=lambda t: t[0])[:12]
    one, two, three = (best[i][1] for i in rng.choice(len(best), 3, replace=False))
    wide = max(0.12 * 0.5 ** ((number - 90) / 200), 0.03)
    new = {}
    for key, (low, high) in RANGES.items():
        # A step along the line between two good tries, plus a little noise.
        value = one[key] + 0.5 * (two[key] - three[key]) + rng.normal(0, wide * (high - low))
        new[key] = float(np.clip(value if rng.random() < 0.7 else one[key], low, high))
    return new


def lines(path: Path) -> list[dict]:
    """A log's rows. One cut off by a crash is dropped, and its race is played again."""
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        with contextlib.suppress(json.JSONDecodeError):
            rows.append(json.loads(line))
    return rows


def search(until: float, runs: int) -> None:
    races = prepare(LAST_TUNING_YEAR)
    trials_file, log = OUT / "trials.jsonl", OUT / "search.jsonl"
    done: dict[int, dict[int, list]] = {}
    for row in lines(log):
        done.setdefault(row["trial"], {})[row["race"]] = row["loss"]
    known = {t["trial"]: t["params"] for t in lines(trials_file)}
    tried, number, best, best_at = [], 0, np.inf, 0
    with Pool(CORES, _load, (LAST_TUNING_YEAR,)) as pool, open(log, "a") as out:
        out.write("\n" if done else "")
        while time.time() < until:
            if number not in known:
                known[number] = propose(number, tried)
                with open(trials_file, "a") as f:
                    f.write(json.dumps({"trial": number, "params": known[number]}) + "\n")
            mine = done.setdefault(number, {})
            jobs = [
                (i, known[number], SEARCH_SHARES, runs, 1, None)
                for i in range(len(races))
                if i not in mine
            ]
            for result in pool.imap_unordered(play, jobs, chunksize=2):
                mine[result["race"]] = np.round(loss(result, runs), 4).tolist()
                row = {"trial": number, "race": result["race"], "loss": mine[result["race"]]}
                out.write(json.dumps(row) + "\n")
                out.flush()
            score = objective(np.array([mine[i] for i in range(len(races))]))
            tried.append((score, known[number]))
            if score < best - 0.002:
                best, best_at = score, number
            if jobs:
                print(
                    time.strftime("%H:%M:%S"), number, round(score, 4), round(best, 4), flush=True
                )
            if number > 250 and number - best_at > 150:
                print("stopped: 150 tries without getting better", flush=True)
                break
            number += 1


def trials(races: list[dict]) -> tuple[list[dict], np.ndarray]:
    """Each finished try's settings, and its losses: tries x races x moments."""
    params = {t["trial"]: t["params"] for t in lines(OUT / "trials.jsonl")}
    rows: dict[int, dict] = {}
    for row in lines(OUT / "search.jsonl"):
        rows.setdefault(row["trial"], {})[row["race"]] = row["loss"]
    whole = [t for t in sorted(rows) if len(rows[t]) == len(races)]
    losses = np.array([[rows[t][i] for i in range(len(races))] for t in whole])
    return [params[t] for t in whole], losses


def middle_of_best(params: list[dict], losses: np.ndarray, count: int = 10) -> dict:
    """The average of the best tries: steadier than the single luckiest one."""
    scores = losses[:, :, 0].mean(axis=1) + losses[:, :, 1:].mean(axis=(1, 2))
    best = np.argsort(scores)[:count]
    return {k: float(np.mean([params[i][k] for i in best])) for k in RANGES}


# --- reporting -----------------------------------------------------------------------------------


def wilson(right: int, total: int) -> list[float]:
    if not total:
        return [0.0, 1.0]
    z, p = 1.96, right / total
    middle, spread = p + z * z / 2 / total, z * np.sqrt(p * (1 - p) / total + z * z / 4 / total**2)
    return [round(float((middle + s * spread) / (1 + z * z / total)), 3) for s in (-1, 1)]


def tally(right) -> dict:
    right = np.asarray(right, dtype=bool)
    share = round(float(right.mean()), 3) if len(right) else None
    return {
        "right": int(right.sum()),
        "of": len(right),
        "share": share,
        "range": wilson(int(right.sum()), len(right)),
    }


def current_model(last_year: int, races: list[dict]) -> list[str | None]:
    """The shipped position model's pick for each race, refitted on the races before it."""
    _, table = race_sim.weekends()
    table = table[table["Year"] <= last_year]
    order = table["Year"] * 100 + table["Round"]
    picks = []
    for race in races:
        now = race["year"] * 100 + race["round"]
        before, this = table[order < now], table[order == now]
        if before[["Year", "Round"]].drop_duplicates().shape[0] < 10 or this.empty:
            picks.append(None)
            continue
        before = before.dropna(subset=["Position"])
        fitted = race_model.regressor().fit(before[FEATURES], before["Position"])
        picks.append(this["Driver"].iloc[int(fitted.predict(this[FEATURES]).argmin())])
    return picks


def calibration(results: list[dict], moments: slice) -> list[dict]:
    chance, won = [], []
    for r in results:
        block = np.array(r["chances"])[moments]
        chance.append(block.ravel())
        won.append((np.arange(block.shape[1]) == r["winner"])[None].repeat(len(block), 0).ravel())
    chance, won = np.concatenate(chance), np.concatenate(won)
    edges = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.001]
    rows = []
    for low, high in zip(edges, edges[1:], strict=False):
        inside = (chance >= low) & (chance < high)
        if inside.any():
            rows.append(
                {
                    "from": low,
                    "to": min(high, 1),
                    "n": int(inside.sum()),
                    "said": round(float(chance[inside].mean()), 3),
                    "happened": round(float(won[inside].mean()), 3),
                }
            )
    return rows


def summary(races, results, picks, threshold=None, live_share=None) -> dict:
    """Every number the report needs, for results ordered like `races`."""
    winner = np.array([r["winner"] for r in results])
    chances = [np.array(r["chances"]) for r in results]
    pick = np.array([c.argmax(axis=1) for c in chances])
    sure = np.array([c.max(axis=1) for c in chances])
    lead = np.array([r["leaders"] for r in results])
    names = [r["before"]["drivers"] for r in races]
    current = np.array(
        [p is not None and p == n[w] for p, n, w in zip(picks, names, winner, strict=True)]
    )
    has = np.array([p is not None for p in picks])
    pole = lead[:, 0] == winner
    right = pick == winner[:, None]
    fastest = np.array([np.nanargmin(r["before"]["quali"]) for r in races]) == winner
    out = {
        "races": len(races),
        "all_before_start": tally(right[:, 0]),
        "pole": tally(pole),
        "fastest_qualifier": tally(fastest),
        "current_model": tally(current[has]),
        "simulator_where_current_applies": tally(right[has, 0]),
        "live": [
            {
                "share": round(float(s), 2),
                "sim": tally(right[:, i + 1]),
                "leader": tally(lead[:, i + 1] == winner),
            }
            for i, s in enumerate(SHARES)
        ],
        "calibration_start": calibration(results, slice(0, 1)),
        "calibration_live": calibration(results, slice(1, None)),
    }
    if threshold is not None:
        called = sure[:, 0] >= threshold
        out["A"] = {
            "threshold": threshold,
            "called": round(float(called.mean()), 3),
            "sim": tally(right[called, 0]),
            "pole": tally(pole[called]),
            "current_model": tally(current[called & has]),
            "not_called": tally(right[~called, 0]),
            "calls": [
                f"{races[i]['year']} {races[i]['event']}: {names[i][pick[i, 0]]} "
                f"{sure[i, 0]:.0%}, won by {names[i][winner[i]]}"
                for i in np.flatnonzero(called)
            ],
        }
    if live_share is not None:
        at = int(np.argmin(np.abs(SHARES - live_share))) + 1
        out["B"] = {
            "share": live_share,
            "sim": tally(right[:, at]),
            "leader": tally(lead[:, at] == winner),
            "current_model": tally(current[has]),
            "only_sim_right": int((right[:, at] & (lead[:, at] != winner)).sum()),
            "only_leader_right": int((~right[:, at] & (lead[:, at] == winner)).sum()),
        }
    return out


def play_all(races, last_year, params_of, shares, runs, seed, without=None, which=None):
    which = range(len(races)) if which is None else which
    jobs = [(i, params_of(i), shares, runs, seed, without) for i in which]
    with Pool(CORES, _load, (last_year,)) as pool:
        return pool.map(play, jobs, chunksize=2)


def choose(results: list[dict]) -> tuple[float | None, float | None]:
    """The lowest threshold and the earliest live point that clear the target on tuning years."""
    winner = np.array([r["winner"] for r in results])
    chances = [np.array(r["chances"]) for r in results]
    right = np.array([c.argmax(axis=1) for c in chances]) == winner[:, None]
    sure = np.array([c.max(axis=1) for c in chances])
    threshold = None
    for cut in np.arange(0.95, 0.20, -0.01):
        called = sure[:, 0] >= cut
        if called.sum() >= LEAST_CALLS and right[called, 0].mean() >= TARGET:
            threshold = round(float(cut), 2)
    good = right[:, 1:].mean(axis=0) >= TARGET
    share = None
    for i in range(len(SHARES)):
        if good[i:].all():
            share = round(float(SHARES[i]), 2)
            break
    return threshold, share


def ablate(runs: int) -> None:
    races = prepare(LAST_TUNING_YEAR)
    params = middle_of_best(*trials(races))
    file = OUT / "ablation.json"
    found = json.loads(file.read_text()) if file.exists() else {}
    for name, without in {"everything": None, **PARTS}.items():
        if name in found:
            continue
        results = play_all(
            races, LAST_TUNING_YEAR, lambda i: params, SEARCH_SHARES, runs, 7, without
        )
        right = [[int(np.argmax(c) == r["winner"]) for c in r["chances"]] for r in results]
        found[name] = {"loss": [loss(r, runs).round(4).tolist() for r in results], "right": right}
        file.write_text(json.dumps(found))
    full = np.array(found["everything"]["loss"])
    for name, row in found.items():
        worse, right = np.array(row["loss"]) - full, np.array(row["right"]).mean(axis=0)
        live = worse[:, 1:].mean(axis=1)
        print(
            f"{name:24s} start {worse[:, 0].mean():+.4f} ±{1.96 * worse[:, 0].std() / 12.2:.4f}"
            f"  live {live.mean():+.4f} ±{1.96 * live.std() / 12.2:.4f}  right",
            right.round(3),
        )


def lock(runs: int) -> None:
    if LOCK.exists():
        raise SystemExit("Already locked.")
    races = prepare(LAST_TUNING_YEAR)
    params, losses = trials(races)
    years = np.array([r["year"] for r in races])
    # Each tuning year is played with settings picked on the years before it.
    by_year = {
        int(y): middle_of_best(params, losses[:, years < y])
        if (years < y).any()
        else asdict(Params())
        for y in np.unique(years)
    }
    results = play_all(races, LAST_TUNING_YEAR, lambda i: by_year[int(years[i])], SHARES, runs, 11)
    threshold, share = choose(results)
    picks = current_model(LAST_TUNING_YEAR, races)
    report = summary(races, results, picks, threshold, share)
    (OUT / "tuning.json").write_text(json.dumps(report, indent=1))
    choice = {
        "params": middle_of_best(params, losses),
        "threshold": threshold,
        "share": share,
        "tries": len(params),
        "locked": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    LOCK.write_text(json.dumps(choice, indent=1))
    print(json.dumps(report, indent=1), json.dumps(choice, indent=1))


def score(runs: int) -> None:
    if not LOCK.exists() or FINAL.exists():
        raise SystemExit("Needs a lock, and only runs once.")
    choice = json.loads(LOCK.read_text())
    races = prepare(9999)
    which = [i for i, r in enumerate(races) if r["year"] > LAST_TUNING_YEAR]
    results = play_all(races, 9999, lambda i: choice["params"], SHARES, runs, 13, which=which)
    picks = current_model(9999, races)
    report = summary(
        [races[i] for i in which],
        results,
        [picks[i] for i in which],
        choice["threshold"],
        choice["share"],
    )
    (OUT / "final-results.pkl").write_bytes(pickle.dumps(results))
    FINAL.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "search", "ablate", "lock", "score"])
    parser.add_argument("--until", default="05:15", help="when to stop the search, today")
    parser.add_argument("--runs", type=int, default=1000)
    args = parser.parse_args()
    if args.step == "prepare":
        print(len(prepare(LAST_TUNING_YEAR)), "races")
    elif args.step == "search":
        stop = time.strptime(time.strftime("%Y-%m-%d ") + args.until, "%Y-%m-%d %H:%M")
        search(time.mktime(stop), args.runs)
    else:
        {"ablate": ablate, "lock": lock, "score": score}[args.step](args.runs)
