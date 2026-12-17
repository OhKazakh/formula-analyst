import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import races, what_if

WEAR = {"MEDIUM": 0.10, "HARD": 0.04}
OFFSET = {"MEDIUM": 0.0, "HARD": 0.5}
PIT_IN, PIT_OUT = 3.0, 18.0


def race_laps(total=60):
    """Ten cars whose lap times follow the model exactly, each stopping once, on its own lap."""
    rows = []
    for car in range(10):
        stop = 18 + 2 * car
        clock = 0.0
        for lap in range(1, total + 1):
            first = lap <= stop
            compound = "MEDIUM" if first else "HARD"
            age = lap if first else lap - stop
            time = 90 - 0.05 * lap + 0.2 * car + OFFSET[compound] + WEAR[compound] * age
            time += PIT_IN if lap == stop else PIT_OUT if lap == stop + 1 else 0
            clock += time
            rows.append(
                {
                    "Driver": f"D{car}",
                    "Team": "Team",
                    "LapNumber": float(lap),
                    "LapTimeSeconds": time,
                    "Stint": 1.0 if first else 2.0,
                    "Compound": compound,
                    "TyreLife": float(age),
                    "PitInTime": pd.Timedelta(seconds=clock - 1) if lap == stop else pd.NaT,
                    "PitOutTime": pd.Timedelta(seconds=clock - time + 15)
                    if lap == stop + 1
                    else pd.NaT,
                    "TrackStatus": "1",
                    "IsAccurate": True,
                    "Time": pd.Timedelta(seconds=clock),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def laps():
    return race_laps()


@pytest.fixture(scope="module")
def model(laps):
    return what_if.fit(what_if.clean_laps(laps))


def make_race(laps, session="Race", rain=False):
    return races.Race(
        year=2030,
        round_number=1,
        event="Test Grand Prix",
        total_laps=60,
        order=[],
        laps=laps,
        telemetry=pd.DataFrame(),
        corners=pd.DataFrame(),
        driver_styles={},
        compound_colors={},
        weather=pd.DataFrame({"Rainfall": [rain]}),
        session=session,
    )


def test_the_fit_recovers_wear_per_compound(model):
    assert model.wear["MEDIUM"] == pytest.approx(WEAR["MEDIUM"], abs=0.005)
    assert model.wear["HARD"] == pytest.approx(WEAR["HARD"], abs=0.005)


def test_a_dry_race_with_enough_laps_is_accepted(laps):
    assert what_if.refusal(make_race(laps)) is None


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda laps: make_race(laps, rain=True), "wet"),
        (lambda laps: make_race(laps.assign(Compound="INTERMEDIATE")), "wet"),
        (lambda laps: make_race(laps.assign(TrackStatus="15")), "red-flagged"),
        (lambda laps: make_race(laps[laps["LapNumber"] <= 25]), "clean green-flag laps"),
        (lambda laps: make_race(laps.assign(PitInTime=pd.NaT)), "no pit loss"),
        (lambda laps: make_race(laps, session="Sprint"), "Sprints"),
    ],
    ids=["rain", "intermediates", "red flag", "too few laps", "no stops", "sprint"],
)
def test_races_the_data_cant_support_are_refused(laps, change, reason):
    assert reason in what_if.refusal(change(laps))


def test_a_stop_can_move_between_its_neighbours(laps):
    (stop,) = what_if.movable_stops(laps, "D0")

    assert (stop.lap, stop.before, stop.after) == (18, "MEDIUM", "HARD")
    assert (stop.earliest, stop.latest) == (3, 57)


@pytest.mark.parametrize("to", [10, 30])
def test_the_time_change_matches_a_race_really_run_that_way(laps, model, to):
    (stop,) = what_if.movable_stops(laps, "D0")

    result = what_if.move(laps, model, "D0", stop, to)

    def tyres(pitted):
        return sum(
            OFFSET["MEDIUM"] + WEAR["MEDIUM"] * lap
            if lap <= pitted
            else OFFSET["HARD"] + WEAR["HARD"] * (lap - pitted)
            for lap in range(1, 61)
        )

    assert result.total == pytest.approx(tyres(to) - tyres(18), abs=0.3)
    estimated = result.laps.set_index("LapNumber")["Estimated"]
    assert estimated.sum() - result.laps["Actual"].sum() == pytest.approx(result.total, abs=0.3)
    # The slow out-lap is on the new lap now, and the old one is back to race pace.
    assert estimated[to + 1] - estimated[to + 3] > PIT_OUT - 5
    assert abs(estimated[19] - estimated[21]) < 5


def test_not_moving_the_stop_changes_nothing(laps, model):
    (stop,) = what_if.movable_stops(laps, "D0")

    result = what_if.move(laps, model, "D0", stop, stop.lap)

    assert result.total == 0
    np.testing.assert_allclose(result.laps["Estimated"], result.laps["Actual"])


def test_running_a_tyre_past_anything_seen_is_flagged(laps, model):
    (stop,) = what_if.movable_stops(laps, "D0")

    assert what_if.move(laps, model, "D0", stop, 50).beyond == {"MEDIUM": 50}


def test_a_compound_with_too_few_laps_is_refused(laps, model):
    stop = what_if.Stop(lap=18, before="SOFT", after="HARD", earliest=3, latest=57)

    with pytest.raises(what_if.CantEstimate, match="soft"):
        what_if.move(laps, model, "D0", stop, 25)


def test_moving_onto_a_safety_car_nobody_pitted_under_is_refused(laps, model):
    under = laps.copy()
    under.loc[under["LapNumber"].isin([50, 51]), "TrackStatus"] = "4"
    (stop,) = what_if.movable_stops(under, "D0")

    with pytest.raises(what_if.CantEstimate, match="safety car"):
        what_if.move(under, model, "D0", stop, 50)


def test_finishing_position_counts_the_cars_on_the_same_lap():
    finish = pd.DataFrame(
        {
            "Driver": ["AAA", "BBB", "CCC", "DDD"],
            "LapNumber": [60.0, 60.0, 60.0, 59.0],
            "Time": pd.to_timedelta([5400, 5403, 5410, 5405], unit="s"),
        }
    )
    order = ["AAA", "BBB", "CCC", "DDD"]

    assert what_if.finishing_position(finish, order, "CCC", -8.0) == (3, 2)
    assert what_if.finishing_position(finish, order, "AAA", 15.0) == (1, 3)
    assert what_if.finishing_position(finish, order, "DDD", -60.0) == (4, 4)
    assert what_if.finishing_position(finish, order[:2], "CCC", -8.0) is None


def open_strategy(race):
    app = AppTest.from_file("../app.py", default_timeout=120)
    app.query_params.update({"season": "2024", "race": race, "tab": "strategy"})
    app.run()
    assert not app.exception
    return app


def test_the_strategy_tab_shows_a_what_if_for_a_dry_race():
    app = open_strategy("bahrain-grand-prix")

    assert any(metric.label == "Estimated finish" for metric in app.metric)


def test_the_strategy_tab_explains_why_a_wet_race_has_none():
    app = open_strategy("canadian-grand-prix")

    assert any("This race was wet" in box.value for box in app.info)
