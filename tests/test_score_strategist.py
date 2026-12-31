import copy

import numpy as np
import pytest

from scripts import score_strategist as scoring
from src.race_sim import GREEN, HARD, MEDIUM
from tests.test_strategist import BEFORE, CARS, CTX, LAPS, US


def lap_state(lap):
    return {
        "lap": lap,
        "clock": 90.0 * lap + 1.5 * np.arange(CARS),
        "compound": np.full(CARS, MEDIUM),
        "age": np.full(CARS, lap),
        "two": np.zeros(CARS, dtype=bool),
        "stops": np.zeros(CARS, dtype=int),
        "status": GREEN,
    }


def race():
    return {
        "ctx": CTX,
        "before": BEFORE,
        "live": [lap_state(lap) for lap in range(1, LAPS)],
        "starts": {US: MEDIUM},
        "driven": {US: LAPS},
        "team": {US: {20: HARD}},
    }


def test_the_calls_on_a_real_race_do_not_use_later_laps():
    real = race()
    stops = scoring.on_the_pit_wall(real, US)
    first = min(stops)
    assert first > 2
    changed = copy.deepcopy(real)
    for state in changed["live"][first - 1 :]:  # from the end of the lap it chose
        state["clock"] = state["clock"][::-1].copy()
        state["age"][:] = 1
        state["two"][:] = True
        state["status"] = GREEN + 1
    assert min(scoring.on_the_pit_wall(changed, US)) == first
    assert scoring.on_the_pit_wall(changed, US)[first] == stops[first]


def test_the_calls_on_a_real_race_do_not_use_what_the_team_did():
    changed = race()
    changed["team"] = {US: {5: HARD, 9: MEDIUM}}
    for state in changed["live"]:
        state["compound"][US], state["age"][US], state["two"][US] = HARD, 1, True
    assert scoring.on_the_pit_wall(changed, US) == scoring.on_the_pit_wall(race(), US)


def test_disagreement_counts_laps_on_clearly_different_tyres():
    assert scoring.disagreement(race(), US, {20: HARD}) == 0
    assert scoring.disagreement(race(), US, {24: HARD}) == pytest.approx(4 / LAPS)
    assert scoring.disagreement(race(), US, {20: MEDIUM}) == pytest.approx(20 / LAPS)
    # Six laps on the other compound, then six laps older to the end.
    assert scoring.disagreement(race(), US, {26: HARD}) == pytest.approx(20 / LAPS)


def test_the_range_is_over_races_not_drivers():
    def row(number, gain):
        return {"race": number, "rules": {"gain": gain, "better": 0.5, "worse": 0.1}, "apart": gain}

    rows = [row(202501, 1.0), row(202501, 3.0), row(202502, -1.0)]
    result = scoring.summary(rows, {202501: "A", 202502: "B"})
    rules = result["all rules"]
    assert (rules["gain"], rules["races"], rules["drivers"]) == (0.5, 2, 3)
    assert rules["races_worse"] == 1
    assert rules["high"] - rules["gain"] == pytest.approx(1.96 * 1.5)
    assert [name for name, *_ in result["apart"]] == ["A", "B"]
