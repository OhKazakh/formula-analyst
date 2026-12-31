import json

import numpy as np

from scripts import train_strategist as training

GOAL = (training.LOW + training.HIGH) / 2


def miss(weights):
    return float((((np.array(weights) - GOAL) / (training.HIGH - training.LOW)) ** 2).sum())


def run(state, rounds):
    for _ in range(rounds):
        state = training.advance(
            state, lambda tries, number: np.array([miss(w) for w in tries]), lambda w: -miss(w)
        )
    return state


def test_a_run_picked_up_from_its_saved_file_ends_the_same(tmp_path):
    path = tmp_path / "day2.json"
    training.save(run(training.begin(), 3), path)
    assert run(json.loads(path.read_text()), 4) == run(training.begin(), 7)


def test_it_gets_better_then_stops_when_2024_no_longer_does():
    state = training.begin()
    while not training.finished(state):
        state = run(state, 1)
    assert state["best"]["gain_2024"] > -miss(training.begin()["centre"]) + 0.02
    assert state["round"] < training.MAX_ROUNDS
    assert state["round"] - 1 - state["best"]["round"] == training.PATIENCE
