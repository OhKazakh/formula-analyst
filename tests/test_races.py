from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import races


def make_race(round_number: int = 16, event: str = "Italian Grand Prix") -> races.Race:
    no_time = pd.Series([pd.NaT] * 3, dtype="timedelta64[ns]")
    laps = pd.DataFrame(
        {
            "Driver": ["AAA", "AAA", "BBB"],
            "Team": ["Alpha", "Alpha", "Beta"],
            "LapNumber": [1.0, 2.0, 1.0],
            "LapTime": pd.to_timedelta([91000, 90000, 92000], unit="ms"),
            "LapTimeSeconds": [91.0, 90.0, 92.0],
            "Stint": [1.0, 1.0, 1.0],
            "Compound": ["SOFT", "SOFT", "HARD"],
            "TyreLife": [1.0, 2.0, 1.0],
            "PitInTime": no_time,
            "PitOutTime": no_time,
            "TrackStatus": ["1", "1", "1"],
            "IsAccurate": [True, True, True],
            "IsPersonalBest": [True, True, True],
            "LapStartTime": pd.to_timedelta([3600, 3691, 3600], unit="s"),
            "Time": pd.to_timedelta([3691, 3781, 3692], unit="s"),
        }
    )
    telemetry = pd.DataFrame(
        {
            "Driver": ["AAA", "AAA", "BBB"],
            "Distance": [0.0, 10.0, 0.0],
            "Speed": [300.0, 305.0, 290.0],
        }
    )
    return races.Race(
        year=2024,
        round_number=round_number,
        event=event,
        total_laps=2,
        order=["AAA", "BBB"],
        laps=laps,
        telemetry=telemetry,
        corners=pd.DataFrame({"Number": [1], "Letter": [""], "Distance": [850.0]}),
        driver_styles={"AAA": {"color": "#ff0000", "linestyle": "solid"}},
        compound_colors={"SOFT": "#da291c", "HARD": "#f0f0ec"},
        track=pd.DataFrame({"X": [0.0, 100.0, 100.0, 0.0], "Y": [0.0, 0.0, 50.0, 0.0]}),
        map_corners=pd.DataFrame({"Label": ["1"], "X": [105.0], "Y": [0.0]}),
    )


def square_circuit(rotation: float = 0.0) -> dict:
    side = np.arange(0, 1000, 250)
    return {
        "x": np.concatenate([side, np.full(4, 1000), 1000 - side, np.zeros(4), [0]]).tolist(),
        "y": np.concatenate([np.zeros(4), side, np.full(4, 1000), 1000 - side, [0]]).tolist(),
        "rotation": rotation,
        "corners": [
            {"number": 1, "length": 1000, "angle": 0.0, "trackPosition": {"x": 1000, "y": 0}},
            {"number": 2, "length": 2000, "angle": 90.0, "trackPosition": {"x": 1000, "y": 1000}},
        ],
    }


def test_save_and_read_round_trip(tmp_path):
    race = make_race()

    loaded = races.read_race(races.save_race(race, tmp_path))

    pd.testing.assert_frame_equal(loaded.laps, race.laps)
    pd.testing.assert_frame_equal(loaded.telemetry, race.telemetry)
    pd.testing.assert_frame_equal(loaded.corners, race.corners)
    assert (loaded.year, loaded.round_number, loaded.event, loaded.total_laps) == (
        2024,
        16,
        "Italian Grand Prix",
        2,
    )
    assert loaded.order == race.order
    assert loaded.driver_styles == race.driver_styles
    assert loaded.compound_colors == race.compound_colors
    pd.testing.assert_frame_equal(loaded.track, race.track, check_dtype=False)
    pd.testing.assert_frame_equal(loaded.map_corners, race.map_corners)


def test_read_race_without_track_data(tmp_path):
    path = races.save_race(make_race(), tmp_path)
    (path / "track.parquet").unlink()

    loaded = races.read_race(path)

    assert loaded.track.empty
    assert list(loaded.track.columns) == races.TRACK_COLUMNS


def test_saved_races_sorted_by_round(tmp_path):
    races.save_race(make_race(16, "Italian Grand Prix"), tmp_path)
    races.save_race(make_race(1, "Bahrain Grand Prix"), tmp_path)

    saved = races.saved_races(tmp_path)

    assert saved["EventName"].tolist() == ["Bahrain Grand Prix", "Italian Grand Prix"]
    assert saved["Round"].tolist() == [1, 16]


def test_saved_races_empty_without_data(tmp_path):
    saved = races.saved_races(tmp_path / "missing")

    assert saved.empty
    assert list(saved.columns) == races.SAVED_COLUMNS


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        ("Italian Grand Prix", "16-italian-grand-prix"),
        ("São Paulo Grand Prix", "16-sao-paulo-grand-prix"),
    ],
)
def test_race_dir_slug(event, expected):
    assert races.race_dir(Path("data"), 2024, 16, event) == Path("data", "2024", expected)


def test_load_race_reads_the_saved_copy(tmp_path):
    races.save_race(make_race(), tmp_path)

    race = races.load_race(2024, "Italian Grand Prix", root=tmp_path)

    assert race.event == "Italian Grand Prix"


def test_load_race_without_a_saved_copy(tmp_path):
    with pytest.raises(races.RaceDataUnavailable, match="Bahrain"):
        races.load_race(2024, "Bahrain Grand Prix", root=tmp_path)


def test_a_session_without_driver_names_is_not_saved(tmp_path):
    race = make_race()
    nameless = replace(race, laps=race.laps.assign(Driver=""), order=[""])

    with pytest.raises(races.RaceDataUnavailable, match="driver names"):
        races.save_race(nameless, tmp_path)
    assert races.saved_sessions(tmp_path).empty


def test_trace_returns_one_drivers_telemetry():
    trace = make_race().trace("AAA")

    assert trace["Speed"].tolist() == [300.0, 305.0]


def test_clean_compounds_turns_placeholders_into_missing_values():
    cleaned = races.clean_compounds(pd.Series(["SOFT", "nan", "None", "", "UNKNOWN"]))

    assert cleaned.isna().tolist() == [False, True, True, True, False]


def test_drivers_excludes_entrants_without_laps():
    race = make_race()
    race.order.append("CCC")

    assert race.drivers == ["AAA", "BBB"]


def test_bundle_version_changes_when_a_race_is_added_or_rewritten(tmp_path):
    empty = races.bundle_version(tmp_path)
    races.save_race(make_race(), tmp_path)
    saved = races.bundle_version(tmp_path)

    race = make_race()
    race.laps.loc[0, "Compound"] = None
    races.save_race(race, tmp_path)

    assert len({empty, saved, races.bundle_version(tmp_path)}) == 3


def test_track_map_starts_at_timing_line():
    corners = pd.DataFrame({"Number": [1, 2], "Letter": ["", ""], "Distance": [50.0, 150.0]})

    track, _ = races.track_map(square_circuit(), corners)

    assert track.iloc[0].tolist() == [50.0, 0.0]
    assert track.iloc[0].tolist() == track.iloc[-1].tolist()
    assert len(track) == 17


def test_track_map_without_corner_distances_keeps_outline_start():
    corners = pd.DataFrame(columns=races.CORNER_COLUMNS)

    track, map_corners = races.track_map(square_circuit(), corners)

    assert track.iloc[0].tolist() == [0.0, 0.0]
    assert map_corners["Label"].tolist() == ["1", "2"]


def test_track_map_applies_rotation():
    corners = pd.DataFrame(columns=races.CORNER_COLUMNS)

    track, map_corners = races.track_map(square_circuit(rotation=90.0), corners)

    np.testing.assert_allclose(track.iloc[1], [0.0, 25.0], atol=1e-9)
    np.testing.assert_allclose(
        map_corners.iloc[0][["X", "Y"]].astype(float), [0.0, 150.0], atol=1e-9
    )


def test_round_trip_keeps_weather_messages_and_radio(tmp_path):
    weather = pd.DataFrame(
        {
            "Time": [10.0],
            "AirTemp": [30.0],
            "TrackTemp": [45.0],
            "Humidity": [40.0],
            "Rainfall": [False],
            "WindSpeed": [1.0],
        }
    )
    messages = pd.DataFrame(
        {
            "Time": [20.0],
            "Lap": [1.0],
            "Category": ["Flag"],
            "Flag": ["GREEN"],
            "Message": ["GREEN LIGHT"],
        }
    )
    radio = pd.DataFrame({"Time": [30.0], "Driver": ["AAA"], "Url": ["https://example.com/a.mp3"]})
    race = make_race()
    race = races.Race(**{**race.__dict__, "weather": weather, "messages": messages, "radio": radio})

    path = races.save_race(race, tmp_path)
    loaded = races.read_race(path)

    pd.testing.assert_frame_equal(loaded.weather, weather)
    pd.testing.assert_frame_equal(loaded.messages, messages)
    pd.testing.assert_frame_equal(loaded.radio, radio)


def test_other_sessions_are_saved_beside_the_race_and_borrow_its_circuit(tmp_path):
    race = make_race()
    race = races.Race(
        **{**race.__dict__, "track": pd.DataFrame({"X": [0.0, 1.0], "Y": [0.0, 1.0]})}
    )
    qualifying = races.Race(
        **{
            **race.__dict__,
            "session": "Qualifying",
            "track": pd.DataFrame(columns=races.TRACK_COLUMNS),
        }
    )
    races.save_race(race, tmp_path)
    path = races.save_race(qualifying, tmp_path)

    saved = races.saved_sessions(tmp_path)
    loaded = races.load_race(race.year, race.event, "Qualifying", root=tmp_path)

    assert path.name == "qualifying"
    assert saved["Session"].tolist() == ["Qualifying", "Race"]
    assert len(races.saved_races(tmp_path)) == 1
    assert loaded.session == "Qualifying"
    assert loaded.track["X"].tolist() == [0.0, 1.0]


def test_stints_follow_tyre_sets_through_pit_lane_passes():
    laps = pd.DataFrame(
        {
            "Driver": ["AAA"] * 6,
            "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "Stint": [1.0, 2.0, 3.0, 3.0, 4.0, 4.0],
            "Compound": ["MEDIUM", "MEDIUM", "MEDIUM", "MEDIUM", "HARD", "HARD"],
            "TyreLife": [4.0, 5.0, 6.0, 7.0, 1.0, 2.0],
        }
    )

    assert races.tyre_stints(laps)["Stint"].tolist() == [1.0, 1.0, 1.0, 1.0, 2.0, 2.0]


def test_practice_order_puts_the_fastest_first():
    laps = pd.DataFrame(
        {
            "Driver": ["AAA", "AAA", "BBB", "CCC"],
            "LapTimeSeconds": [81.2, 79.0, 80.7, np.nan],
            "IsPersonalBest": [True, False, True, False],
        }
    )

    assert races.fastest_first(["AAA", "CCC", "BBB", "DDD"], laps) == ["BBB", "AAA", "CCC", "DDD"]


def qualifying_without_circuit(year: int, telemetry: pd.DataFrame | None = None) -> races.Race:
    race = make_race()
    return replace(
        race,
        year=year,
        session="Qualifying",
        telemetry=race.telemetry if telemetry is None else telemetry,
        track=pd.DataFrame(columns=races.TRACK_COLUMNS),
        corners=pd.DataFrame(columns=races.CORNER_COLUMNS),
        map_corners=pd.DataFrame(columns=races.MAP_CORNER_COLUMNS),
    )


def test_qualifying_before_its_race_borrows_the_circuit_from_another_year(tmp_path):
    races.save_race(make_race(), tmp_path)
    races.save_race(qualifying_without_circuit(2025), tmp_path)

    loaded = races.load_race(2025, "Italian Grand Prix", "Qualifying", root=tmp_path)

    assert loaded.year == 2025
    pd.testing.assert_frame_equal(loaded.track, make_race().track, check_dtype=False)
    pd.testing.assert_frame_equal(loaded.corners, make_race().corners)


def test_a_circuit_of_another_length_is_not_borrowed(tmp_path):
    races.save_race(make_race(), tmp_path)
    longer = pd.DataFrame(
        {"Driver": ["AAA", "AAA", "BBB"], "Distance": [0.0, 20.0, 0.0], "Speed": [300.0] * 3}
    )
    races.save_race(qualifying_without_circuit(2025, longer), tmp_path)

    loaded = races.load_race(2025, "Italian Grand Prix", "Qualifying", root=tmp_path)

    assert loaded.track.empty


def timed_race(year: int, round_number: int, winner_laps: int, total: int) -> races.Race:
    """A race between AAA, who wins, and BBB, with every lap a second apart."""
    rows = [(driver, lap) for driver in ("AAA", "BBB") for lap in range(1, winner_laps + 1)]
    laps = pd.DataFrame(rows, columns=["Driver", "LapNumber"]).astype({"LapNumber": float})
    seconds = laps["LapNumber"] * 90 + (laps["Driver"] == "BBB")
    laps = laps.assign(
        Time=pd.to_timedelta(seconds, unit="s"),
        LapStartTime=pd.to_timedelta(seconds - 90, unit="s"),
        IsPersonalBest=True,
    )
    return replace(make_race(), year=year, round_number=round_number, total_laps=total, laps=laps)


def no_results() -> pd.DataFrame:
    return pd.DataFrame(columns=["Round", "Session", "Driver", "Status"])


@pytest.mark.parametrize(
    "year, round_number, saved, total, counted",
    [
        (2024, 1, 64, 77, 64),  # a time limit ends the race early
        (2018, 7, 70, 70, 68),  # the chequered flag came two laps early
        (2024, 1, 57, 57, 57),
    ],
)
def test_the_race_is_as_long_as_the_laps_that_counted(year, round_number, saved, total, counted):
    race = races.official_record(timed_race(year, round_number, saved, total), no_results())

    assert race.total_laps == counted
    assert race.laps["LapNumber"].max() == counted


def test_a_disqualified_drivers_lap_is_not_the_fastest():
    results = no_results()
    results.loc[0] = [1, "Race", "AAA", "Disqualified"]

    laps = races.official_record(timed_race(2024, 1, 3, 3), results).laps

    assert laps.groupby("Driver")["IsPersonalBest"].any().to_dict() == {"AAA": False, "BBB": True}


def test_austria_2020_gets_its_missing_laps_back_on_the_clock():
    race = timed_race(2020, 1, 12, 71)
    race = replace(race, laps=race.laps.replace({"Driver": {"AAA": "BOT", "BBB": "HAM"}}))
    flags = np.where(race.laps["LapNumber"] == 8, "4", "1")

    laps = races.restore_austria_2020(race.laps.assign(TrackStatus=flags)).set_index("Driver")

    assert laps.loc["BOT", "LapNumber"].tolist()[8:] == [9, 14, 15, 16]
    assert laps.loc["HAM", "LapNumber"].tolist()[7:] == [8, 14, 15, 16, 17]
    bottas = laps.loc["BOT", "Time"].dt.total_seconds().tolist()
    assert bottas[8:10] == pytest.approx([9 * 90, 10 * 90 + 277.846])
    assert laps.loc[laps["TrackStatus"] == "4", "LapNumber"].tolist() == [8, 8]


def test_a_race_stopped_for_good_keeps_its_red_flag():
    race = timed_race(2021, 12, 3, 44)
    laps = race.laps.assign(TrackStatus=np.where(race.laps["LapNumber"] == 3, "5", "1"))

    fixed = races.official_record(replace(race, laps=laps), no_results())

    assert fixed.total_laps == 1
    assert fixed.laps["TrackStatus"].tolist() == ["15", "15"]


def pit_laps(stints: list[float], compounds: list[str], in_lap: int) -> pd.DataFrame:
    count = len(stints)
    pit_in = [pd.Timedelta(minutes=lap) if lap == in_lap else pd.NaT for lap in range(1, count + 1)]
    pit_out = [pd.NaT] * count
    pit_out[in_lap] = pd.Timedelta(minutes=in_lap, seconds=20)
    return pd.DataFrame(
        {
            "Driver": ["AAA"] * count,
            "LapNumber": np.arange(1.0, count + 1),
            "Stint": stints,
            "Compound": compounds,
            "TyreLife": [1.0, 2.0, 3.0, 4.0, 5.0, 1.0],
            "PitInTime": pit_in,
            "PitOutTime": pit_out,
        }
    )


def test_a_new_set_shown_late_is_fitted_at_the_pit_visit():
    laps = pit_laps([1, 1, 1, 1, 1, 2], ["SOFT"] * 5 + ["HARD"], in_lap=2)

    fixed = races.change_tyres_in_the_pits(laps)

    assert fixed["Stint"].tolist() == [1, 1, 2, 2, 2, 2]
    assert fixed["Compound"].tolist() == ["SOFT"] * 2 + ["HARD"] * 4
    assert fixed["TyreLife"].tolist() == [1, 2, 1, 2, 3, 4]


def test_stints_can_end_at_every_pit_exit():
    laps = pit_laps([1, 1, 1, 1, 1, 2], ["SOFT"] * 5 + ["HARD"], in_lap=2)

    fixed = races.stints_by_pit_exit(laps)

    assert fixed["Stint"].tolist() == [1, 1, 2, 2, 2, 2]
    assert fixed["Compound"].tolist() == ["SOFT"] * 2 + ["HARD"] * 4
    assert fixed["TyreLife"].isna().all()


def test_bahrain_2018_gets_its_missing_lap_back():
    race = timed_race(2018, 2, 14, 15)
    laps = race.laps.replace({"Driver": {"AAA": "VET", "BBB": "ERI"}})
    laps = laps.assign(LapTimeSeconds=90.0, LapTime=pd.Timedelta(seconds=90))
    laps.loc[(laps["Driver"] == "VET") & (laps["LapNumber"] == 14), "LapTimeSeconds"] = np.nan

    fixed = races.restore_bahrain_2018(laps.assign(PitInTime=pd.NaT, PitOutTime=pd.NaT))
    vettel = fixed[fixed["Driver"] == "VET"]

    # The untimed padding lap goes, and the lap it hid comes back in its place.
    assert vettel["LapNumber"].tolist() == list(range(1, 15))
    assert vettel["Time"].dt.total_seconds().iloc[-1] == pytest.approx(13 * 90 + 96.179)
    assert len(fixed[fixed["Driver"] == "ERI"]) == 14


def test_the_official_leader_of_a_lap_crosses_the_line_first():
    race = timed_race(2026, 21, 3, 3)

    fixed = races.lead_as_recorded(race.laps, {2: "BBB"})

    first = fixed.sort_values("Time").groupby("LapNumber")["Driver"].first()
    assert first.tolist() == ["AAA", "BBB", "AAA"]
