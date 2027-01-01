"""Decides one car's pit stops lap by lap inside the race simulator.

A table, made before the race, holds the time each tyre choice should cost from any lap to the
flag. On each lap the strategist compares stopping with staying out in that table, then corrects
for what the table can't know: the flags, the traffic and the places at stake. How much each
correction counts is learned by racing in `race_sim.play`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from src import strategy
from src.race_sim import GREEN, MAX_AGE, RED, SC, SETS, STAY, VSC, Params, View

NAMES = ("SOFT", "MEDIUM", "HARD")
SEARCH_RANGE = 25.0  # seconds; cars further from where a stop would put ours don't matter


@dataclass(frozen=True)
class Weights:
    """What racing teaches. The defaults trust the table as it is."""

    margin: float = 0.0  # seconds a stop must gain before it is made
    wear: float = 1.0  # how much tyre pace counts, against the simulator's own
    cheap: float = 1.0  # price of a stop under a safety car, against the measured one
    chance: float = 1.0  # how likely a safety car is thought to be, against its record
    traffic: float = 0.0  # seconds lost for each car just ahead of where a stop would put ours
    held_up: float = 0.0  # seconds gained by stopping when stuck behind another car
    place: float = 0.0  # seconds lost for each place given to a car that has already stopped


RANGES = {
    "margin": (-3.0, 6.0),
    "wear": (0.4, 1.8),
    "cheap": (0.0, 1.5),
    "chance": (0.0, 3.0),
    "traffic": (0.0, 4.0),
    "held_up": (0.0, 5.0),
    "place": (0.0, 4.0),
}
assert list(RANGES) == [field.name for field in fields(Weights)]

# Learned on the dry races of 2019-2023 and chosen on 2024 by `scripts/train_strategist.py`.
TRAINED = Weights(
    margin=-0.37511455312263,
    wear=0.7538572294561621,
    cheap=0.801293075384753,
    chance=0.7817830051461284,
    traffic=0.49580288318555943,
    held_up=1.2060003732036886,
    place=0.12717631156025885,
)


def tyre_costs(ctx: dict, params: Params) -> np.ndarray:
    """Seconds a lap by compound and age, against a fresh medium: what the simulator charges."""
    step = np.array([-1.0, 0.0, 1.0]) * params.compound_step * ctx["base"] / 100
    # How long a set lasts varies, as in `race_sim.play`, so this is the average over that.
    spread = np.exp(0.7 * np.sqrt(2) * params.stint_sd * np.linspace(-2.5, 2.5, 51))
    odds = np.exp(-0.5 * np.linspace(-2.5, 2.5, 51) ** 2)
    life = ctx["life"][:3, None, None] * spread
    past = np.maximum(np.arange(MAX_AGE)[:, None] - life, 0) @ (odds / odds.sum())
    return ctx["wear"][:3] * params.wear + step[:, None] + params.cliff * past


def stop_price(ctx: dict, neutral: int) -> float:
    return {GREEN: ctx["loss"], SC: ctx["loss_sc"], VSC: 0.65 * ctx["loss"], RED: 0.0}[neutral]


def time_to_go(ctx: dict, params: Params, total: int, weights: Weights) -> np.ndarray:
    """Expected seconds from the start of a lap to the flag: lap x two compounds used x tyre x age.

    Worked back from the last lap, choosing the best at each one, with safety cars at their usual
    rate. `[lap, 0]` is a car still on its first compound, so it can't finish without a stop.
    """
    cost = tyre_costs(ctx, params) * weights.wear
    chance = min((ctx["sc"] + ctx["vsc"]) * params.sc_rate * weights.chance, 0.5)
    share = ctx["sc"] / max(ctx["sc"] + ctx["vsc"], 1e-9)
    cheap = share * stop_price(ctx, SC) + (1 - share) * stop_price(ctx, VSC)
    prices = ((1 - chance, stop_price(ctx, GREEN)), (chance, cheap * weights.cheap))
    older = np.minimum(np.arange(MAX_AGE) + 1, MAX_AGE - 1)
    table = np.zeros((total + 2, 2, 3, MAX_AGE))
    table[total + 1, 0] = 1e6
    for lap in range(total, 0, -1):
        after = table[lap + 1]
        for two in (0, 1):
            stay = after[two][:, older]
            # The end of the last lap is the flag, too late for a stop.
            stop = fresh_tyres(after, two).min(axis=1)[:, None] if lap < total else np.inf
            table[lap, two] = cost + sum(p * np.minimum(stay, stop + price) for p, price in prices)
    return table


def fresh_tyres(after: np.ndarray, two: int) -> np.ndarray:
    """Time to go after a stop: tyre now x tyre fitted."""
    rest = np.tile(after[1, :, 1], (3, 1))
    if not two:
        np.fill_diagonal(rest, after[0, :, 1].copy())  # the same compound again doesn't count
    return rest


class Strategist:
    def __init__(self, ctx: dict, params: Params, total: int, driver: int, weights: Weights):
        self.ctx, self.driver, self.weights = ctx, driver, weights
        self.follow = params.follow
        self.table = time_to_go(ctx, params, total, weights)
        self.fresh = np.array([[fresh_tyres(after, two) for two in (0, 1)] for after in self.table])

    def to_go(self, view: View, two: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Time to the flag after this lap: staying out, and by compound fitted (runs x 3)."""
        kind, age = view.kind[self.driver], view.age[self.driver]
        after = min(view.lap + 1, view.total + 1)
        stay = self.table[after, two, kind, np.minimum(age + 1, MAX_AGE - 1)]
        return stay, self.fresh[after, two, kind]

    def compare(self, view: View) -> dict[str, np.ndarray]:
        """What the choice is made from, a value for each run. Times are in seconds.

        `stay` and `stop` run from here to the flag, for staying out this lap and for stopping,
        without the price of the stop itself. `extra` is what traffic and places add to `price`,
        and `lean` how far the strategist leans towards stopping anyway.
        """
        w, me = self.weights, self.driver
        two = ((view.used > 0).sum(axis=0) > 1).astype(int)
        stay, rest = self.to_go(view, two)
        rest = np.where(view.used.T >= SETS, np.inf, rest)

        full = np.array([stop_price(self.ctx, flag) for flag in (GREEN, SC, VSC, RED)])
        price = full[view.neutral] * np.where(view.neutral == GREEN, 1.0, w.cheap)
        gap = view.clock - np.where(np.isfinite(view.clock[me]), view.clock[me], 0.0)
        gap[me] = np.inf
        rejoin = full[view.neutral]
        ahead = (gap <= rejoin) & (gap > rejoin - 2 * self.follow)
        lost = (gap > 0) & (gap <= rejoin) & view.stopped
        stuck = ((gap < 0) & (gap > -1.5 * self.follow)).any(axis=0)
        traffic, place = w.traffic * ahead.sum(axis=0), w.place * lost.sum(axis=0)
        return {
            "fit": rest.argmin(axis=1),
            "stay": stay,
            "stop": rest.min(axis=1),
            "price": price,
            "usual": np.full(len(price), full[GREEN]),
            "extra": traffic + place,
            "held_up": w.held_up * stuck,
            "lean": np.full(len(price), -w.margin),
            # In this order, so that the sum is the one the strategist was trained with.
            "total": price + traffic + place - w.held_up * stuck + w.margin,
            "flag": view.neutral,
            "one_compound": two == 0,
            "last_chance": (two == 0) & (view.lap == view.total - 1),
            "old_enough": view.age[me] >= strategy.MIN_STINT,
        }

    def __call__(self, view: View) -> np.ndarray:
        seen = self.compare(view)
        # Even a free stop under a red flag uses up a set, so not for tyres that are nearly new.
        worth = (seen["stop"] + seen["total"] < seen["stay"]) & seen["old_enough"]
        return np.where(worth, seen["fit"], STAY)


class FixedPlan:
    """Stops on set laps, whatever happens: `stops` maps the lap to the compound fitted."""

    def __init__(self, stops: dict[int, int]):
        self.stops = stops

    def __call__(self, view: View) -> np.ndarray:
        return np.full(view.clock.shape[1], self.stops.get(view.lap, STAY))


def fixed_plans(ctx: dict, params: Params, total: int, start: int) -> list[dict[int, int]]:
    """`strategy.plans` on the simulator's own tyres and pit loss, for a car starting on `start`.

    Its plans don't care in which order the tyres are run, so every order is offered.
    """
    cost = tyre_costs(ctx, params)
    offsets = {name: float(cost[code, 0] - cost.min()) for code, name in enumerate(NAMES)}
    ages = np.arange(MAX_AGE, dtype=float)
    curves = pd.concat(
        pd.DataFrame({"Compound": name, "TyreLife": ages, "Predicted": cost[c] - cost[c, 0]})
        for c, name in enumerate(NAMES)
    )
    return orders(strategy.plans(curves, offsets, total, ctx["loss"]), total, start)


def orders(plans: list[strategy.Plan], total: int, start: int) -> list[dict[int, int]]:
    found = []
    for plan in plans:
        lengths = np.diff((0, *plan.pit_laps, total))
        stints = list(zip((NAMES.index(c) for c in plan.compounds), lengths, strict=True))
        for first in {stint for stint in stints if stint[0] == start}:
            rest = stints.copy()
            rest.remove(first)
            for order in (rest, rest[::-1]):
                laps = np.cumsum([first[1], *(length for _, length in order[:-1])])
                stops = {int(lap): code for lap, (code, _) in zip(laps, order, strict=True)}
                if stops not in found:
                    found.append(stops)
    return found
