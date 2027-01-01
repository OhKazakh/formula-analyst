"""A strategist that doubts the tyre numbers it is told, and corrects them during the race.

It holds a table like `Strategist`'s for several guesses at how fast tyres wear. Every green lap it
checks the guesses against the age at which rivals give up their tyres, or don't. Its choices use
the table of the best guess so far, which is the told one until there is evidence.

It doesn't use lap times: in the simulator they added nothing to the stops, and on real timing they
threw the guess from half to double within a few laps.
"""

from __future__ import annotations

from math import erf

import numpy as np

from src.race_sim import GREEN, MAX_AGE, SC, VSC, Params, View
from src.strategist import TRAINED, Strategist, Weights, stop_price, tyre_costs

WEARS = np.linspace(-0.75, 0.75, 7)  # guesses at the real wear against the told one, in logs
WEAR_SD = 0.18  # how far off the told wear is thought to be
LATE = 16  # laps to the flag from which rivals stop for the two-compound rule, not for wear


def told(ctx: dict, wear: float) -> dict:
    """The numbers under one guess. Tyres that wear faster also last less."""
    return ctx | {"wear": ctx["wear"] * wear, "life": ctx["life"] / wear}


def times_to_go(guesses: list[dict], params: Params, total: int, weights: Weights) -> np.ndarray:
    """`strategist.time_to_go` for many guesses at once: guess x lap x two x tyre x age."""
    ctx = guesses[0]  # the guesses agree on how often a safety car comes
    cost = np.array([tyre_costs(g, params) for g in guesses])[:, None] * weights.wear
    chance = min((ctx["sc"] + ctx["vsc"]) * params.sc_rate * weights.chance, 0.5)
    share = ctx["sc"] / max(ctx["sc"] + ctx["vsc"], 1e-9)
    green, sc, vsc = (np.array([stop_price(g, f) for g in guesses]) for f in (GREEN, SC, VSC))
    cheap = (share * sc + (1 - share) * vsc) * weights.cheap
    green, cheap = green[:, None, None, None], cheap[:, None, None, None]
    table = np.zeros((len(guesses), total + 2, 2, 3, MAX_AGE))
    table[:, total + 1, 0] = 1e6
    others = ~np.eye(3, dtype=bool)
    for lap in range(total, 0, -1):
        after = table[:, lap + 1]
        stay = np.concatenate([after[..., 1:], after[..., -1:]], axis=-1)
        table[:, lap] = cost
        if lap == total:  # too late for a stop
            table[:, lap] += stay
            continue
        fresh = after[..., 1]  # guess x two x compound fitted
        stop = np.empty((len(guesses), 2, 3))
        stop[:, 1] = fresh[:, 1].min(axis=1)[:, None]
        for now in range(3):  # the same compound again doesn't count as a second one
            stop[:, 0, now] = np.minimum(fresh[:, 1, others[now]].min(axis=1), fresh[:, 0, now])
        stop = stop[..., None]
        table[:, lap] += (1 - chance) * np.minimum(stay, stop + green)
        table[:, lap] += chance * np.minimum(stay, stop + cheap)
    return table


class Doubter(Strategist):
    def __init__(self, ctx: dict, params: Params, total: int, driver: int, weights: Weights):
        self.ctx, self.driver, self.weights = ctx, driver, weights
        self.follow = params.follow
        guesses = [told(ctx, wear) for wear in np.exp(WEARS)]
        self.table = times_to_go(guesses, params, total, weights)
        self.stop_odds(np.array([g["life"][:3] for g in guesses]), 0.7 * params.stint_sd)
        self.before: View | None = None

    def stop_odds(self, life: np.ndarray, spread: float) -> None:
        """Log chances that a car stops at each age, or not, under each guess: x tyre x age."""
        ages = np.log(np.arange(MAX_AGE).clip(1e-9))
        far = (ages - np.log(life)[..., None]) / (spread * np.sqrt(2))
        left = np.maximum(0.5 - 0.5 * np.vectorize(erf)(far), 1e-6)
        before = np.concatenate([np.ones_like(left[..., :1]), left[..., :-1]], axis=-1)
        chance = np.clip(1 - left / before, 0.02, 0.98)  # cars also stop, or don't, for no reason
        self.stops, self.stays = np.log(chance), np.log(1 - chance)

    def learn(self, view: View) -> None:
        """What rivals' stops on the lap that just ended say about the tyres."""
        old, self.before = self.before, view
        if old is None or view.lap <= old.lap:  # a new race
            self.watched = np.zeros((len(WEARS), view.clock.shape[1]))
        elif old.lap <= old.total - LATE:
            racing = (old.neutral == GREEN) & np.isfinite(view.clock)
            racing[self.driver] = False
            age = np.minimum(old.age, MAX_AGE - 1)
            stopped, stayed = self.stops[:, old.kind, age], self.stays[:, old.kind, age]
            said = np.where(view.age == 1, stopped, stayed)
            self.watched += np.einsum("gcr,cr->gr", said, racing)

    def best(self) -> np.ndarray:
        """How much of each table to use, guesses x runs: the two around the best guess."""
        score = self.watched - 0.5 * (WEARS[:, None] / WEAR_SD) ** 2
        odds = np.exp(score - score.max(axis=0))
        place = (WEARS @ (odds / odds.sum(axis=0)) - WEARS[0]) / (WEARS[1] - WEARS[0])
        return np.maximum(1 - abs(place - np.arange(len(WEARS))[:, None]), 0)

    def to_go(self, view: View, two: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        kind, age = view.kind[self.driver], view.age[self.driver]
        runs = np.arange(len(age))
        table = self.table[:, min(view.lap + 1, view.total + 1)]
        stay = table[:, two, kind, np.minimum(age + 1, MAX_AGE - 1)]
        rest = np.repeat(table[:, 1, :, 1, None], len(runs), axis=2)  # by compound fitted
        # The same compound again doesn't count as a second one.
        rest[:, kind, runs] = table[:, two, kind, 1]
        return (self.blend * stay).sum(axis=0), np.einsum("gr,gkr->rk", self.blend, rest)

    def __call__(self, view: View) -> np.ndarray:
        self.learn(view)
        self.blend = self.best()
        return super().__call__(view)


def make(ctx: dict, params: Params, total: int, driver: int) -> Doubter:
    return Doubter(ctx, params, total, driver, TRAINED)
