import numpy as np
import pandas as pd
import pytest
from test_what_if import race_laps

from src import analysis, what_if

TRACK = pd.DataFrame({"X": [0.0, 100.0, 100.0], "Y": [0.0, 0.0, 100.0]})
CORNERS = pd.DataFrame({"X": [100.0], "Y": [0.0], "Label": ["1"]})
OFFSET = 1000.0  # the session clock already reads this when the race starts


@pytest.fixture(scope="module")
def laps():
    laps = race_laps()
    shift = pd.Timedelta(seconds=OFFSET)
    laps["Time"] += shift
    laps["LapStartTime"] = laps["Time"] - pd.to_timedelta(laps["LapTimeSeconds"], unit="s")
    laps["PitInTime"] += shift
    laps["PitOutTime"] += shift
    return laps


def replay(laps, radio=None):
    return analysis.replay_data(laps, TRACK, CORNERS, ["D0", "D5"], {}, total_laps=60, radio=radio)


def test_radio_is_on_the_replay_clock_and_keeps_to_the_race(laps):
    radio = pd.DataFrame(
        {"Time": [OFFSET + 90.04, OFFSET - 5, 1e6], "Driver": "D5", "Url": ["a", "b", "c"]}
    )
    assert replay(laps, radio)["radio"] == [[90.0, "D5", "a"]]


@pytest.mark.parametrize("to", [20, 34])
def test_the_ghost_ends_the_race_as_far_off_as_the_estimate(laps, to):
    model = what_if.fit(what_if.clean_laps(laps))
    stop = what_if.movable_stops(laps, "D5")[0]
    car = next(car for car in replay(laps)["cars"] if car["code"] == "D5")
    result = what_if.move(laps, model, "D5", stop, to)
    ghost = what_if.ghost_car(car, result, stop, to)

    assert ghost["laps"][-1][2] - car["laps"][-1][2] == pytest.approx(result.total, abs=0.01)
    before = min(stop.lap, to) - 1
    assert ghost["laps"][:before] == car["laps"][:before]
    assert [(c, a) for *_, c, a in ghost["laps"]] == [
        ("MEDIUM", lap) if lap <= to else ("HARD", lap - to) for lap in range(1, 61)
    ]
    entry, leave = ghost["stops"][0]
    assert entry == pytest.approx(ghost["laps"][to - 1][2] - 1, abs=0.1)
    assert leave - entry == pytest.approx(car["stops"][0][1] - car["stops"][0][0], abs=0.11)


def test_a_duel_runs_each_lap_on_its_own_trace_and_skips_a_trace_of_another_lap():
    laps = pd.DataFrame(
        {"Driver": ["A", "A", "B", "C"], "LapTimeSeconds": [82.0, 80.0, 81.0, 80.0]}
    )
    times = np.linspace(0.1, 79.9, 50)
    telemetry = pd.concat(
        pd.DataFrame(
            {
                "Driver": driver,
                "Time": times + extra,
                "Distance": times * 60,
                "Speed": 216,
                "Throttle": 100,
                "Brake": False,
            }
        )
        for driver, extra in (("A", 0), ("B", 1), ("C", 9))
    )
    duel = analysis.lap_duel(laps, telemetry, TRACK, CORNERS, ["A", "B", "C"], {})

    assert [car["code"] for car in duel["cars"]] == ["A", "B"]
    assert duel["end"] == 81.0
    for car in duel["cars"]:
        clock, distance = car["profile"]
        assert (clock[0], clock[-1], distance[0], distance[-1]) == (0, 1, 0, 1)
        assert len(clock) == len(distance) == len(car["speeds"]) == len(car["brakes"])
        assert np.all(np.diff(distance) >= 0)
