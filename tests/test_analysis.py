import numpy as np
import pandas as pd
import pytest

from src import analysis


@pytest.fixture
def laps() -> pd.DataFrame:
    rows = []
    for driver, stints in {"AAA": [("MEDIUM", 10), ("HARD", 12)], "BBB": [("HARD", 22)]}.items():
        lap_number = 1
        for stint_number, (compound, length) in enumerate(stints, start=1):
            for tyre_life in range(1, length + 1):
                rows.append(
                    {
                        "Driver": driver,
                        "LapNumber": float(lap_number),
                        "Stint": float(stint_number),
                        "Compound": compound,
                        "TyreLife": float(tyre_life),
                        "LapTimeSeconds": 90.0 + 0.1 * tyre_life,
                    }
                )
                lap_number += 1
    return pd.DataFrame(rows)


def lap(**overrides) -> dict:
    defaults = {
        "Driver": "AAA",
        "LapNumber": 1.0,
        "LapTime": pd.Timedelta(milliseconds=90000),
        "PitInTime": pd.NaT,
        "PitOutTime": pd.NaT,
        "TrackStatus": "1",
        "IsAccurate": True,
        "IsPersonalBest": True,
    }
    return defaults | overrides


def test_representative_laps_drops_pit_flagged_and_inaccurate_laps():
    laps = pd.DataFrame(
        [
            lap(LapNumber=1.0),
            lap(LapNumber=2.0, PitInTime=pd.Timedelta(minutes=30)),
            lap(LapNumber=3.0, PitOutTime=pd.Timedelta(minutes=31)),
            lap(LapNumber=4.0, TrackStatus="4"),
            lap(LapNumber=5.0, IsAccurate=False),
        ]
    )

    assert analysis.representative_laps(laps)["LapNumber"].tolist() == [1.0]


def test_fastest_lap_ignores_laps_not_marked_personal_best():
    laps = pd.DataFrame(
        [
            lap(LapNumber=1.0, LapTime=pd.Timedelta(milliseconds=91000)),
            lap(LapNumber=2.0, LapTime=pd.Timedelta(milliseconds=89000), IsPersonalBest=False),
            lap(LapNumber=3.0, LapTime=pd.Timedelta(milliseconds=90000)),
        ]
    )

    assert analysis.fastest_lap(laps, "AAA")["LapNumber"] == 3.0


def test_fastest_lap_is_none_without_timed_laps():
    laps = pd.DataFrame([lap(IsPersonalBest=False), lap(Driver="BBB", LapTime=pd.NaT)])

    assert analysis.fastest_lap(laps, "AAA") is None
    assert analysis.fastest_lap(laps, "BBB") is None
    assert analysis.fastest_lap(laps, "CCC") is None


def test_stint_summary_one_row_per_stint(laps):
    stints = analysis.stint_summary(laps)

    assert stints[["Driver", "Stint"]].values.tolist() == [["AAA", 1], ["AAA", 2], ["BBB", 1]]
    assert stints["Laps"].tolist() == [10, 12, 22]
    assert stints.loc[1, ["StartLap", "EndLap"]].tolist() == [11, 22]


def test_degradation_recovers_slope(laps):
    deg = analysis.degradation(laps, min_laps=5)

    assert len(deg) == 3
    assert deg["DegPerLap"].tolist() == pytest.approx([0.1, 0.1, 0.1])


def test_degradation_skips_short_stints(laps):
    deg = analysis.degradation(laps, min_laps=11)

    assert set(zip(deg["Driver"], deg["Stint"], strict=True)) == {("AAA", 2), ("BBB", 1)}


def test_degradation_skips_stints_with_constant_tyre_age(laps):
    flat = laps.assign(TyreLife=3.0)

    assert analysis.degradation(flat, min_laps=5).empty


def test_degradation_empty_when_nothing_qualifies(laps):
    deg = analysis.degradation(laps, min_laps=100)

    assert deg.empty
    assert list(deg.columns) == ["Driver", "Stint", "Compound", "Laps", "DegPerLap"]


def test_fuel_correction_removes_linear_fuel_gain():
    laps = pd.DataFrame({"LapNumber": [1.0, 2.0, 3.0], "LapTimeSeconds": [91.0, 90.95, 90.9]})

    corrected = analysis.fuel_corrected(laps, total_laps=3, fuel_effect=0.05)

    assert corrected.tolist() == pytest.approx([90.9, 90.9, 90.9])


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (pd.Timedelta(milliseconds=83226), "1:23.226"),
        (pd.Timedelta(milliseconds=59500), "0:59.500"),
        (pd.NaT, ""),
    ],
)
def test_format_lap_time(value, expected):
    assert analysis.format_lap_time(value) == expected


TEAMMATES = {
    "AAA": {"color": "#ff8000", "linestyle": "solid"},
    "BBB": {"color": "#ff8000", "linestyle": "dashed"},
}


def pace_laps(drivers: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Driver": driver,
                "LapNumber": float(number),
                "LapTimeSeconds": 90.0 - number,
                "Compound": "MEDIUM",
                "TyreLife": float(number),
            }
            for driver in drivers
            for number in (1, 2)
        ]
    )


def test_pace_figure_distinguishes_teammates():
    first, second = analysis.pace_figure(pace_laps(["AAA", "BBB"]), ["AAA", "BBB"], TEAMMATES).data

    assert first.line.color == second.line.color == "#ff8000"
    assert (first.line.dash, first.marker.symbol) == ("solid", "circle")
    assert (second.line.dash, second.marker.symbol) == ("dash", "square-open")
    assert first.customdata[0].tolist() == ["1:29.000", "MEDIUM, 1 laps old"]


def test_pace_figure_outlines_lines_that_vanish_on_white():
    styles = {"AAA": {"color": "#ffffff", "linestyle": "solid"}}

    halo, line = analysis.pace_figure(pace_laps(["AAA"]), ["AAA"], styles).data

    assert (halo.line.color, halo.hoverinfo, halo.showlegend) == (analysis.OUTLINE, "skip", False)
    assert (line.name, line.line.color) == ("AAA", "#ffffff")


def test_strategy_figure_one_bar_trace_per_compound():
    stints = pd.DataFrame(
        {
            "Driver": ["AAA", "AAA", "BBB"],
            "Stint": [1, 2, 1],
            "Compound": ["HARD", "SOFT", "HARD"],
            "StartLap": [1, 11, 1],
            "EndLap": [10, 20, 20],
            "Laps": [10, 10, 20],
        }
    )
    colors = {"SOFT": "#da291c", "MEDIUM": "#ffd12e", "HARD": "#f0f0ec"}

    figure = analysis.strategy_figure(stints, ["BBB", "AAA"], colors)

    assert [trace.name for trace in figure.data] == ["SOFT", "HARD"]
    assert figure.data[1].base.tolist() == [0, 0]
    assert list(figure.layout.yaxis.categoryarray) == ["BBB", "AAA"]


def test_stint_compound_ignores_missing_values_and_uses_majority():
    assert analysis.stint_compound(pd.Series([None, "SOFT", "MEDIUM", "SOFT"])) == "SOFT"
    assert analysis.stint_compound(pd.Series([None, None])) == analysis.UNKNOWN_COMPOUND


def test_stint_summary_labels_stint_with_known_compound(laps):
    laps.loc[laps["LapNumber"] == 1.0, "Compound"] = None

    stints = analysis.stint_summary(laps)

    assert stints["Compound"].tolist() == ["MEDIUM", "HARD", "HARD"]


def replay_laps() -> pd.DataFrame:
    laps = pd.DataFrame(
        {
            "Driver": ["AAA", "AAA", "BBB", "BBB"],
            "LapNumber": [1.0, 2.0, 1.0, 2.0],
            "LapStartTime": pd.to_timedelta([0, 100, 0, 120], unit="s"),
            "Time": pd.to_timedelta([100, 200, 120, 240], unit="s"),
        }
    )
    return laps


NO_CORNERS = pd.DataFrame(columns=["Label", "X", "Y"])
SQUARE = pd.DataFrame({"X": [0.0, 100.0, 100.0, 0.0, 0.0], "Y": [0.0, 0.0, 100.0, 100.0, 0.0]})


def test_lap_profile_is_linear_at_constant_speed():
    trace = pd.DataFrame({"Distance": np.arange(0.0, 1001.0, 100.0), "Speed": 200.0})

    time_fraction, distance_fraction = analysis.lap_profile(trace)

    np.testing.assert_allclose(time_fraction, distance_fraction, atol=1e-9)


def test_lap_profile_spends_longer_in_slow_sections():
    trace = pd.DataFrame(
        {"Distance": np.arange(0.0, 1001.0, 100.0), "Speed": [100.0] * 6 + [300.0] * 5}
    )

    assert np.interp(0.5, *analysis.lap_profile(trace)) < 0.4


def test_replay_data_gives_each_car_its_laps_from_the_start():
    retired = pd.DataFrame(
        {
            "Driver": ["CCC"],
            "LapNumber": [1.0],
            "LapStartTime": pd.to_timedelta([0], unit="s"),
            "Time": pd.to_timedelta([90], unit="s"),
        }
    )
    laps = pd.concat([replay_laps(), retired], ignore_index=True)
    laps["Compound"] = ["SOFT", None, "HARD", None, "MEDIUM"]
    laps["Stint"] = 1.0
    corners = pd.DataFrame({"Label": ["1"], "X": [100.0], "Y": [0.0]})

    replay = analysis.replay_data(
        laps, SQUARE, corners, ["AAA", "BBB", "CCC", "DDD"], {}, total_laps=2
    )

    cars = {car["code"]: car for car in replay["cars"]}
    assert list(cars) == ["AAA", "BBB", "CCC"]
    assert cars["AAA"]["laps"] == [
        [1, 0.0, 100.0, "SOFT", None],
        [2, 100.0, 200.0, "SOFT", None],
    ]
    # A lap without a compound takes its stint's.
    assert cars["BBB"]["laps"][1] == [2, 120.0, 240.0, "HARD", None]
    # CCC stopped before the winner took the flag.
    assert [cars[code]["out"] for code in cars] == [False, False, True]
    assert replay["end"] == 240.0
    assert replay["corners"] == [[100, 0, "1"]]
    assert replay["profile"][0][-1] == replay["profile"][1][-1] == 1.0


def test_replay_marks_the_key_moments_on_its_own_clock():
    def times(*seconds):
        return pd.to_timedelta(seconds, unit="s")

    laps = pd.DataFrame(
        {
            "Driver": ["AAA"] * 3 + ["BBB"] * 3 + ["CCC"],
            "LapNumber": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0],
            "LapStartTime": times(10, 110, 230, 10, 112, 211, 10),
            "Time": times(110, 230, 330, 112, 211, 312, 115),
            "LapTimeSeconds": [100.0, 120.0, 100.0, 102.0, 99.0, 101.0, 105.0],
            "TyreLife": [1.0, 2.0, 1.0, 1.0, 2.0, 3.0, 1.0],
            "PitInTime": times(None, 225, None, None, None, None, None),
            "PitOutTime": times(None, None, 247, None, None, None, None),
        }
    )
    messages = pd.DataFrame(
        [
            [-50.0, 1, "Flag", "RED", "RED FLAG"],
            [-20.0, 1, "Flag", "CLEAR", "TRACK CLEAR"],
            [120.0, 2, "SafetyCar", "", "VSC DEPLOYED"],
            [130.0, 2, "SafetyCar", "", "SAFETY CAR DEPLOYED"],
            [140.0, 2, "Flag", "CLEAR", "CLEAR IN TRACK SECTOR 4"],
            [180.0, 2, "Flag", "CLEAR", "TRACK CLEAR"],
            [300.0, 3, "Flag", "RED", "RED FLAG"],
        ],
        columns=["Time", "Lap", "Category", "Flag", "Message"],
    )

    replay = analysis.replay_data(
        laps, SQUARE, NO_CORNERS, ["BBB", "AAA", "CCC"], {}, total_laps=3, messages=messages
    )

    assert replay["phases"] == [["VSC", 110, 120], ["SC", 120, 170], ["RED", 290, 320]]
    assert [(moment["t"], moment["lap"], moment["text"]) for moment in replay["moments"]] == [
        (105, 1, "CCC is out"),
        (110, 2, "Virtual safety car"),
        (120, 2, "Safety car"),
        (201, 2, "BBB takes the lead from AAA"),
        (201, 2, "BBB sets the fastest lap, 1:39.000"),
        (290, 3, "Red flag"),
    ]
    cars = {car["code"]: car for car in replay["cars"]}
    assert cars["AAA"]["stops"] == [[215, 237]]
    assert cars["AAA"]["laps"][2][4] == 1


def test_a_crashed_car_never_takes_the_lead_with_its_cut_short_lap():
    seconds = lambda *values: pd.to_timedelta(values, unit="s")  # noqa: E731
    laps = pd.DataFrame(
        {
            "Driver": ["AAA", "AAA", "AAA", "BBB", "BBB", "CCC", "CCC"],
            "LapNumber": [1.0, 2.0, 3.0, 1.0, 2.0, 1.0, 2.0],
            "LapStartTime": seconds(0, 100, 200, 0, 101, 0, 102),
            # BBB is given up on 30 seconds into lap 2, CCC only after ten minutes.
            "Time": seconds(100, 200, 800, 101, 131, 102, 702),
            "LapTimeSeconds": [100.0, 100.0, 600.0, 101.0, None, 102.0, None],
        }
    )

    replay = analysis.replay_data(laps, SQUARE, NO_CORNERS, ["AAA", "BBB", "CCC"], {}, total_laps=3)

    assert [(moment["t"], moment["text"]) for moment in replay["moments"]] == [
        (100, "AAA sets the fastest lap, 1:40.000"),
        (131, "BBB is out"),
        (202, "CCC is out"),
    ]
    assert [car["unfinished"] for car in replay["cars"]] == [None, 100, 100]


def test_a_leader_with_an_untimed_lap_keeps_the_lead():
    timed = pd.DataFrame(
        {
            "Driver": ["AAA", "BBB", "BBB", "AAA", "BBB"],
            "LapNumber": [1, 1, 2, 3, 3],
            "Time": pd.to_timedelta([100, 101, 201, 300, 301], unit="s"),
        }
    )

    assert analysis.lead_changes(timed) == []


def test_track_points_follow_the_outline():
    x, y = analysis.track_points(SQUARE, np.array([0.0, 0.25, 0.5, 1.125]))

    np.testing.assert_allclose(x, [0.0, 100.0, 100.0, 50.0])
    np.testing.assert_allclose(y, [0.0, 0.0, 100.0, 0.0])


def test_lap_positions_rank_drivers_by_crossing_time():
    laps = pd.DataFrame(
        {
            "Driver": ["AAA", "BBB", "CCC", "AAA", "BBB"],
            "LapNumber": [1.0, 1.0, 1.0, 2.0, 2.0],
            "Time": pd.to_timedelta([100, 101, 105, 199, 198], unit="s"),
        }
    )

    positions = analysis.lap_positions(laps).set_index(["Driver", "LapNumber"])["Position"]

    assert positions.to_dict() == {
        ("AAA", 1.0): 1,
        ("AAA", 2.0): 2,
        ("BBB", 1.0): 2,
        ("BBB", 2.0): 1,
        ("CCC", 1.0): 3,
    }


def test_position_figure_mutes_drivers_not_highlighted():
    positions = pd.DataFrame(
        {
            "Driver": ["AAA", "AAA", "BBB", "BBB"],
            "LapNumber": [1, 2, 1, 2],
            "Position": [1, 2, 2, 1],
        }
    )

    figure = analysis.position_figure(positions, ["AAA", "BBB"], TEAMMATES, highlight=["AAA"])

    assert {trace.name: trace.line.color for trace in figure.data} == {
        "AAA": "#ff8000",
        "BBB": analysis.NEUTRAL,
    }
    assert [label.text for label in figure.layout.annotations] == ["BBB", "<b>AAA</b>"]


def racing_laps(times: dict[str, list[float]], teams: dict[str, str]) -> pd.DataFrame:
    rows = [
        lap(Driver=driver, LapNumber=float(n), LapTimeSeconds=seconds, Team=teams[driver])
        for driver, laps in times.items()
        for n, seconds in enumerate(laps, start=1)
    ]
    return pd.DataFrame(rows)


def test_quick_laps_drop_laps_slower_than_threshold():
    laps = racing_laps({"AAA": [90.0, 95.0, 100.0]}, {"AAA": "Alpha"})

    assert analysis.quick_laps(laps)["LapTimeSeconds"].tolist() == [90.0, 95.0]


def test_team_pace_orders_teams_by_median():
    laps = racing_laps(
        {"AAA": [91.0, 92.0], "BBB": [90.0, 90.5], "CCC": [93.0, 93.5]},
        {"AAA": "Alpha", "BBB": "Beta", "CCC": "Alpha"},
    )

    pace = analysis.team_pace(laps)

    assert pace["Team"].tolist() == ["Beta", "Alpha"]
    assert pace["Gap"].tolist() == pytest.approx([0.0, 2.25])


def test_mini_sector_times_add_up_to_the_lap():
    trace = pd.DataFrame({"Distance": np.linspace(0.0, 1000.0, 101), "Speed": 180.0})

    times = analysis.mini_sector_times(trace, sectors=4)

    assert times.sum() == pytest.approx(1000.0 / 50.0, rel=1e-2)
    np.testing.assert_allclose(times, times[0], rtol=1e-2)


def test_faster_by_sector_picks_the_quicker_driver():
    distance = np.linspace(0.0, 1000.0, 101)
    early = pd.DataFrame({"Distance": distance, "Speed": np.where(distance < 500, 300.0, 100.0)})
    late = pd.DataFrame({"Distance": distance, "Speed": np.where(distance < 500, 100.0, 300.0)})

    winners = analysis.faster_by_sector({"AAA": early, "BBB": late}, sectors=4)

    assert winners.tolist() == ["AAA", "AAA", "BBB", "BBB"]


def test_distinct_colors_shade_the_second_teammate():
    colors = analysis.distinct_colors(["AAA", "BBB"], TEAMMATES)

    assert colors["AAA"] == "#ff8000"
    assert colors["BBB"] != colors["AAA"]


def test_format_seconds():
    assert analysis.format_seconds(83.226) == "1:23.226"


def test_lap_distribution_groups_points_by_compound():
    laps = racing_laps({"AAA": [90.0, 90.5, 91.0], "BBB": [90.2, 90.8]}, {"AAA": "A", "BBB": "B"})
    laps["Compound"] = ["SOFT", "HARD", "HARD", "SOFT", "SOFT"]
    colors = {"SOFT": "#da291c", "HARD": "#f0f0ec"}

    figure = analysis.lap_distribution_figure(laps, ["AAA", "BBB"], TEAMMATES, colors)

    violins = [trace for trace in figure.data if trace.type == "violin"]
    points = [trace for trace in figure.data if trace.type == "scatter"]
    assert [violin.name for violin in violins] == ["AAA", "BBB"]
    assert [(trace.name, len(trace.y)) for trace in points] == [("SOFT", 3), ("HARD", 2)]
    assert list(figure.layout.xaxis.ticktext) == ["AAA", "BBB"]


def test_lap_distribution_draws_the_laps_it_is_given():
    laps = racing_laps({"AAA": [90.0, 90.5, 91.0]}, {"AAA": "A"})
    laps["Compound"] = "SOFT"
    laps["IsAccurate"] = False

    figure = analysis.lap_distribution_figure(laps, ["AAA"], TEAMMATES, {"SOFT": "#da291c"})

    assert [trace.name for trace in figure.data if trace.type == "violin"] == ["AAA"]


def test_dominance_map_lists_each_driver_once_in_the_legend():
    distance = np.linspace(0.0, 1000.0, 101)
    early = pd.DataFrame({"Distance": distance, "Speed": np.where(distance < 500, 300.0, 100.0)})
    late = pd.DataFrame({"Distance": distance, "Speed": np.where(distance < 500, 100.0, 300.0)})
    corners = pd.DataFrame({"Label": ["1"], "X": [100.0], "Y": [0.0]})

    figure = analysis.dominance_map_figure(
        SQUARE, corners, {"AAA": early, "BBB": late}, TEAMMATES, sectors=4
    )

    legend = [trace.name for trace in figure.data if trace.showlegend]
    assert legend == ["AAA (2 of 4)", "BBB (2 of 4)"]


def summary_laps() -> pd.DataFrame:
    def row(driver, number, seconds, status="1", personal_best=True, pit_in=None):
        return {
            "Driver": driver,
            "LapNumber": float(number),
            "Stint": 1.0 if number < 4 else 2.0,
            "LapTime": pd.Timedelta(milliseconds=int(seconds * 1000)),
            "IsPersonalBest": personal_best,
            "TrackStatus": status,
            "PitInTime": pd.Timedelta(minutes=number) if pit_in else pd.NaT,
            "Time": pd.Timedelta(milliseconds=int(seconds * 1000 * number)),
        }

    return pd.DataFrame(
        [
            row("AAA", 1, 90.0),
            row("AAA", 2, 95.0, status="4"),
            row("AAA", 3, 92.0, status="6", pit_in=True),
            row("AAA", 4, 88.5, status="5"),
            row("BBB", 1, 91.0),
            row("BBB", 2, 89.0, status="4"),
            row("BBB", 3, 87.0, personal_best=False, pit_in=True),
            row("BBB", 4, 93.0, status="5", pit_in=True),
        ]
    )


def test_race_summary_counts_track_status_and_pit_stops():
    summary = analysis.race_summary(summary_laps(), winner="AAA")

    assert summary.fastest == analysis.FastestLap("AAA", 4, pd.Timedelta(milliseconds=88500))
    assert (summary.safety_car_laps, summary.virtual_safety_car_laps) == (1, 1)
    assert summary.red_flag
    assert summary.pit_stops == 2


def test_race_summary_laps_led_and_lead_changes():
    summary = analysis.race_summary(summary_laps(), winner="AAA")

    assert summary.laps_led == {"AAA": 2, "BBB": 2}
    assert summary.lead_changes == 2


@pytest.mark.parametrize("after, led", [("AAA", {"AAA": 5}), ("BBB", {"AAA": 2, "BBB": 1})])
def test_laps_missing_from_the_timing_count_only_for_a_leader_on_both_sides(after, led):
    front = {1: "AAA", 2: "AAA", 5: after}
    laps = pd.DataFrame(
        {
            "Driver": list(front.values()),
            "LapNumber": [float(lap) for lap in front],
            "Stint": 1.0,
            "LapTime": pd.to_timedelta([90] * 3, unit="s"),
            "IsPersonalBest": True,
            "TrackStatus": "1",
            "PitInTime": pd.NaT,
            "Time": pd.to_timedelta([90, 180, 450], unit="s"),
        }
    )

    assert analysis.race_summary(laps, winner="AAA").laps_led == led


def test_gap_to_leader_is_measured_at_each_lap_end():
    laps = pd.DataFrame(
        {
            "Driver": ["AAA", "BBB", "AAA", "BBB"],
            "LapNumber": [1.0, 1.0, 2.0, 2.0],
            "Time": pd.to_timedelta([100.0, 101.5, 200.0, 199.0], unit="s"),
            "TrackStatus": ["1", "1", "4", "4"],
        }
    )

    gaps = analysis.gap_to_leader(laps).set_index(["Driver", "LapNumber"])["Gap"]

    assert gaps.to_dict() == {
        ("AAA", 1.0): 0.0,
        ("AAA", 2.0): 1.0,
        ("BBB", 1.0): 1.5,
        ("BBB", 2.0): 0.0,
    }
    assert analysis.neutralised_laps(laps) == {"SC": [2], "VSC": []}


def test_format_seconds_carries_into_the_next_minute():
    assert analysis.format_seconds(119.9996) == "2:00.000"


def test_a_car_that_stopped_short_gets_no_position_for_its_untimed_last_lap():
    laps = pd.DataFrame(
        {
            "Driver": ["AAA", "AAA", "AAA", "BBB", "BBB"],
            "LapNumber": [1.0, 2.0, 3.0, 1.0, 2.0],
            "Time": pd.to_timedelta([91, 181, 271, 90, 150], unit="s"),
            "LapTimeSeconds": [91.0, 90.0, 90.0, 90.0, np.nan],
        }
    )

    positions = analysis.lap_positions(laps)

    assert positions[positions["Position"] == 1]["LapNumber"].tolist() == [2.0, 3.0, 1.0]
    assert len(positions) == 4


def test_a_missed_crossing_is_put_back_between_its_two_laps():
    def laps(driver, *ends):
        times = pd.to_timedelta([0, *ends], unit="s")
        return pd.DataFrame(
            {
                "Driver": driver,
                "LapNumber": np.arange(1.0, len(ends) + 1),
                "LapStartTime": times[:-1],
                "Time": times[1:],
                "LapTimeSeconds": np.diff([0.0, *ends]),
            }
        )

    missed = laps("CCC", 100, 300, 300, 400)
    missed.loc[2, "LapTimeSeconds"] = np.nan
    everyone = pd.concat(
        [laps("AAA", 100, 200, 300, 400), laps("BBB", 100, 200, 300, 400), missed],
        ignore_index=True,
    )
    replay = analysis.replay_data(
        everyone, SQUARE, NO_CORNERS, ["AAA", "BBB", "CCC"], {}, total_laps=4
    )
    cars = {car["code"]: [lap[1:3] for lap in car["laps"]] for car in replay["cars"]}
    assert cars["CCC"] == cars["AAA"] == [[0, 100], [100, 200], [200, 300], [300, 400]]
