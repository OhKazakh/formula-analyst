import copy

import numpy as np
import pandas as pd
import pytest

from scripts import score_strategist as scoring
from scripts.train_strategist import starting_tyres
from src.race_sim import GREEN, HARD, MEDIUM, SC, SOFT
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


def test_a_plan_the_simulator_cannot_run_is_not_scored_as_the_teams():
    assert scoring.runs_as_written({20: HARD}, MEDIUM, LAPS)
    assert not scoring.runs_as_written({1: HARD}, MEDIUM, LAPS)  # the first choice is on lap 2
    assert not scoring.runs_as_written({LAPS: HARD}, MEDIUM, LAPS)
    assert not scoring.runs_as_written({9: HARD, 18: HARD, 27: HARD}, MEDIUM, LAPS)
    assert not scoring.runs_as_written({9: HARD, 18: HARD}, HARD, LAPS)
    assert not scoring.runs_as_written({20: MEDIUM}, MEDIUM, LAPS)
    assert scoring.runs_as_written({9: SOFT, 20: MEDIUM}, MEDIUM, LAPS)


def test_a_car_in_the_pits_under_a_safety_car_lost_the_safety_car_price(monkeypatch):
    real, seen = race(), []
    real["live"][3]["clock"][2] += 1000
    real["live"][3]["status"] = SC
    monkeypatch.setattr(
        scoring, "Strategist", lambda *_: lambda view: seen.append(view) or np.array([-1])
    )
    scoring.on_the_pit_wall(real, US)
    lost = seen[3].clock[2, 0] - lap_state(4)["clock"][2]
    assert lost == pytest.approx(0.8 * CTX["loss_sc"])


def test_the_compounds_of_2018_become_todays():
    names = ["HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "SOFT", "MEDIUM", "HARD", "WET"]
    laps = pd.DataFrame({"Driver": names, "LapNumber": 1, "Compound": names, "PitInTime": None})
    laps = pd.concat([laps, laps.assign(LapNumber=2)])
    kinds = starting_tyres(scoring.todays_names(laps, 2018), names)
    assert kinds == {0: SOFT, 1: SOFT, 2: SOFT, 3: MEDIUM, 4: HARD, 5: HARD}
    assert scoring.todays_names(laps, 2019) is laps


def test_a_missing_first_tyre_in_2018_is_the_next_one_seen_unless_the_car_stopped():
    laps = pd.DataFrame(
        {
            "Driver": ["A"] * 3 + ["B"] * 3,
            "LapNumber": [1, 2, 3] * 2,
            "Compound": [None, None, "SOFT", None, "ULTRASOFT", "ULTRASOFT"],
            "PitInTime": [None, None, None, 90.0, None, None],
        }
    )
    assert starting_tyres(scoring.todays_names(laps, 2018), ["A", "B"]) == {0: MEDIUM}


def test_the_summary_counts_whatever_seasons_it_is_given():
    rows = [
        {"race": n, "rules": {"gain": 1.0, "better": 1.0, "worse": 0.0}, "apart": 0.0}
        for n in (201801, 201802)
    ]
    result = scoring.summary(rows, {201801: "A", 201802: "B"})
    assert result["all rules"]["races"] == result["2018 rules"]["races"] == 2


def test_without_a_measured_pit_loss_the_app_has_no_plans():
    laps = pd.DataFrame(
        [
            {"Driver": driver, "LapNumber": lap, "Stint": 1, "TyreLife": lap, "Compound": kind}
            for driver, kind in enumerate(["SOFT", "SOFT", "MEDIUM", "MEDIUM"])
            for lap in range(1, 11)
        ]
    ).assign(TrackStatus="1", IsAccurate=True, LapTimeSeconds=90.0)
    laps = laps.assign(PitInTime=pd.NaT, PitOutTime=pd.NaT)
    assert scoring.app_plans(laps, CTX["wear"], LAPS, MEDIUM) == []
