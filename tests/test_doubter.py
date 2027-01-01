from dataclasses import replace

import numpy as np
import pytest
from test_strategist import BEFORE, CTX, LAPS, US, same

from src import doubter as new
from src import race_sim, strategist
from src.race_sim import HARD, MEDIUM, SOFT, STAY, STRATEGY, Entry

RUNS = 60


def recorded(ctx=CTX, on_lap=lambda lap: None, params=STRATEGY, seed=3, told=None):
    """Every view our car was shown, with the choice it made, and the strategist afterwards."""
    pilot, seen = new.make(told or ctx, STRATEGY, LAPS, US), []

    def decide(view):
        choice = pilot(view)
        seen.append((view, choice))
        on_lap(view.lap)
        return choice

    race_sim.play(BEFORE, ctx, params, runs=RUNS, seed=seed, entry=Entry(US, MEDIUM, decide))
    return seen, pilot


def test_the_batched_table_is_the_current_strategists_table():
    guesses = [new.told(CTX, wear) for wear in (1.0, 1.4)]
    weights = replace(strategist.TRAINED, cheap=0.6)
    tables = new.times_to_go(guesses, STRATEGY, LAPS, weights)
    for guess, table in zip(guesses, tables, strict=True):
        assert np.allclose(table, strategist.time_to_go(guess, STRATEGY, LAPS, weights))


def test_later_laps_change_nothing(monkeypatch):
    make, made = np.random.default_rng, []
    monkeypatch.setattr(np.random, "default_rng", lambda seed: made.append(make(seed)) or made[-1])
    seen, _ = recorded()
    changed, _ = recorded(on_lap=lambda lap: lap == 15 and made[-1].bit_generator.advance(12345))
    until = [view.lap for view, _ in seen].index(15) + 1
    assert all(same(a, b) for a, b in zip(seen[:until], changed[:until], strict=True))
    assert not same(seen[until], changed[until])


def test_hidden_draws_change_nothing():
    """How long each set will last is drawn before the start, but shows on no lap up to 4."""
    even, spread = (recorded(params=replace(STRATEGY, stint_sd=sd))[0] for sd in (0.0, 0.2))
    assert all(same(a, b) for a, b in zip(even[:3], spread[:3], strict=True))


def test_choices_are_legal_also_once_our_car_retires():
    seen, _ = recorded(CTX | {"out_later": 0.03})
    assert np.isinf(seen[-1][0].clock[US]).any()
    for _, choice in seen:
        assert choice.shape == (RUNS,)
        assert set(np.unique(choice)) <= {STAY, SOFT, MEDIUM, HARD}


def test_it_trusts_what_it_is_told_until_there_is_evidence():
    seen, pilot = recorded()
    pilot.learn(seen[0][0])
    assert np.allclose(pilot.best()[len(new.WEARS) // 2], 1)


@pytest.mark.parametrize("wear", [0.7, 1.4])
def test_it_finds_out_that_the_tyres_it_was_told_of_are_wrong(wear):
    _, pilot = recorded(told=new.told(CTX, wear))
    found = (new.WEARS @ pilot.best()).mean()
    assert abs(found + np.log(wear)) < 0.6 * abs(np.log(wear))
