import shutil

import numpy as np
import pandas as pd
import pytest

from src import race_sim, races
from src.race_sim import Params

RACE = races.DATA_DIR / "2024" / "10-spanish-grand-prix"
ROUND, LAP = 10, 20


def weekend(root, change=lambda laps, results: (laps, results)):
    """A copy of one bundled weekend, after `change` has rewritten its laps and results."""
    season = root / "2024"
    folder = season / RACE.name
    shutil.copytree(RACE, folder)
    shutil.copy(RACE.parent / "schedule.parquet", season)
    laps = pd.read_parquet(folder / "laps.parquet")
    results = pd.read_parquet(RACE.parent / "results.parquet")
    laps, results = change(laps, results)
    laps.to_parquet(folder / "laps.parquet")
    results.to_parquet(season / "results.parquet")
    row = pd.Series({"Year": 2024, "Round": ROUND, "EventName": "Spain", "Path": folder})
    drivers = results[(results["Round"] == ROUND) & (results["Session"] == "Race")]["Driver"]
    # Fixed made-up features: `feature_table` reads whole seasons, and has its own tests.
    table = pd.DataFrame({"Driver": sorted(drivers)})
    table = table.assign(QualiPosition=range(1, len(table) + 1), QualiGap=0.1, LongRun=0.2)
    return race_sim.extract(row, table, root)


def spoil(laps, results):
    """Rewrite everything that happened after the leader finished LAP."""
    now = laps.loc[laps["LapNumber"] == LAP, "Time"].min()
    later = laps["Time"] > now
    rng = np.random.default_rng(1)
    # Each car's laps stay in order, but the back of the field is now the quickest.
    grid = laps.loc[laps["LapNumber"] == LAP].sort_values("Time")["Driver"]
    speed = pd.Series(np.linspace(1.5, 0.6, len(grid)), index=grid)
    factor = laps.loc[later, "Driver"].map(speed).fillna(1.0)
    laps.loc[later, "Time"] = now + (laps.loc[later, "Time"] - now) * factor
    laps.loc[later, "LapTimeSeconds"] = rng.uniform(60, 200, later.sum())
    laps.loc[later, "Compound"] = "WET"
    laps.loc[later, "TyreLife"] = 1.0
    laps.loc[later, "TrackStatus"] = "4"
    laps.loc[later, "Stint"] += 3
    laps.loc[later, ["PitInTime", "PitOutTime"]] = pd.NaT
    laps["IsAccurate"] = False
    order = results.index[(results["Session"] == "Race") & (results["Round"] == ROUND)]
    results.loc[order, "Position"] = results.loc[order, "Position"].to_numpy()[::-1]
    results.loc[order, "Status"] = "Retired"
    results.loc[order, "Points"] = 0.0
    return laps, results.iloc[::-1]


@pytest.fixture(scope="module")
def real_and_spoiled(tmp_path_factory):
    return (
        weekend(tmp_path_factory.mktemp("real")),
        weekend(tmp_path_factory.mktemp("spoiled"), spoil),
    )


def same(one, two):
    if isinstance(one, dict):
        return one.keys() == two.keys() and all(same(one[k], two[k]) for k in one)
    if isinstance(one, tuple):
        return all(same(a, b) for a, b in zip(one, two, strict=True))
    if isinstance(one, (np.ndarray, float)):
        return np.array_equal(one, two, equal_nan=True)
    return one == two


def test_the_result_does_not_reach_the_pre_race_inputs(real_and_spoiled):
    real, spoiled = real_and_spoiled
    assert real["after"]["winner"] != spoiled["after"]["winner"]
    assert same(real["before"], spoiled["before"])


def test_later_laps_do_not_reach_a_live_state(real_and_spoiled):
    real, spoiled = real_and_spoiled
    for lap in range(1, LAP + 1):
        assert same(real["live"][lap - 1], spoiled["live"][lap - 1]), lap
    # The check has teeth: the spoiling does show once those laps are run.
    assert not same(real["live"][LAP + 3], spoiled["live"][LAP + 3])


def test_later_laps_do_not_change_a_prediction(real_and_spoiled):
    chances = []
    for race in real_and_spoiled:
        ctx = race_sim.context([], race, race_sim.flat_wear())
        before = race_sim.simulate(race["before"], ctx, Params(), runs=200)
        live = race_sim.simulate(race["before"], ctx, Params(), race["live"][LAP - 1], runs=200)
        chances.append(np.concatenate([before, live]))
    assert np.array_equal(*chances)


def test_context_ignores_the_race_it_is_for(real_and_spoiled):
    real, spoiled = real_and_spoiled
    earlier = {**real, "x": np.zeros((len(real["before"]["drivers"]), len(race_sim.FEATURES)))}
    contexts = [race_sim.context([earlier], r, race_sim.flat_wear()) for r in (real, spoiled)]
    assert same(*contexts)


def test_a_faster_car_wins_more_and_the_leader_late_on_usually_holds(real_and_spoiled):
    real = real_and_spoiled[0]
    ctx = race_sim.context([], real, race_sim.flat_wear())
    n = len(real["before"]["drivers"])
    ctx = ctx | {"pace": np.where(np.arange(n) == 3, -1.5, 0.0)}
    chances = race_sim.simulate(real["before"], ctx, Params(), runs=500)
    assert chances.argmax() == 3
    assert chances.sum() == pytest.approx(1)
    last = real["live"][-1]
    assert race_sim.simulate(real["before"], ctx, Params(), last)[last["leader"]] > 0.8


def test_lap_chances_cover_the_start_and_every_lap_but_the_last(real_and_spoiled, monkeypatch):
    real = real_and_spoiled[0]
    monkeypatch.setattr(race_sim, "SITE_RUNS", 20)
    race = real | {"ctx": race_sim.context([], real, race_sim.flat_wear())}
    table = race_sim.lap_chances(race)
    assert table["Lap"].unique().tolist() == [0, *range(2, len(real["live"]) + 1)]
    assert table.groupby("Lap")["Chance"].sum().to_numpy() == pytest.approx(1)


def test_a_car_still_on_its_out_lap_has_made_its_stop():
    laps = pd.DataFrame(
        {
            "Driver": ["AAA"] * 4 + ["BBB"] * 3,
            "LapNumber": [1.0, 2, 3, 4, 1, 2, 3],
            "Time": pd.to_timedelta([90, 180, 270, 360, 89, 179, 269], unit="s"),
            "LapTimeSeconds": 90.0,
            "PitInTime": pd.to_timedelta([None] * 6 + [268], unit="s"),
            "PitOutTime": pd.NaT,
            "Compound": "MEDIUM",
            "TyreLife": [1.0, 2, 3, 4, 1, 2, 3],
            "Stint": 1.0,
            "TrackStatus": "1",
            "IsAccurate": True,
        }
    )
    state = race_sim.snapshot(laps, ["AAA", "BBB"], 4, 2024)
    assert (state["stops"][1], state["age"][1]) == (1, 1)
    assert state["clock"][1] > 900
