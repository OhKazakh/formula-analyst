import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import head_to_head, seasons


def results(rows):
    columns = ["Round", "Session", "Driver", "Team", "Position", "Classified", "Points", "Status"]
    return pd.DataFrame(rows, columns=columns)


def season(rows):
    schedule = pd.DataFrame(
        {"Round": [1, 2, 3], "EventName": ["One Grand Prix", "Two Grand Prix", "Three Grand Prix"]}
    )
    return seasons.Season(2030, schedule, results(rows))


def qualifying(rows):
    return pd.DataFrame(rows, columns=["Round", "Driver", "Position", "Q3", "Q2", "Q1"])


NONE = float("nan")
SEASON = season(
    [
        (1, "Race", "AAA", "Red", 1, True, 25.0, "Finished"),
        (1, "Race", "BBB", "Red", 2, True, 18.0, "Finished"),
        (1, "Sprint", "BBB", "Red", 1, True, 8.0, "Finished"),
        (2, "Race", "AAA", "Red", 18, False, 0.0, "Retired"),
        (2, "Race", "BBB", "Blue", 3, True, 15.0, "Finished"),
        (3, "Race", "BBB", "Blue", 4, True, 12.0, "Finished"),
    ]
)
QUALIFYING = qualifying(
    [
        (1, "AAA", 2, 80.3, 81.0, 82.0),
        (1, "BBB", 1, 80.1, 81.0, 82.0),
        (2, "AAA", 4, NONE, 81.2, 82.0),
        (2, "BBB", 9, NONE, 81.7, 82.0),
    ]
)


@pytest.fixture
def table():
    return head_to_head.rounds(SEASON, QUALIFYING, {1: -0.2}, "AAA", "BBB")


def test_a_round_only_one_driver_entered_is_still_listed(table):
    assert table["Round"].tolist() == [1, 2, 3]
    assert table["FinishA"].iloc[2] is None


def test_a_dnf_is_not_a_lost_head_to_head(table):
    summary = head_to_head.summarise(table)

    assert summary.races == (1, 0)
    assert summary.unfinished == 1
    assert table["FinishA"].iloc[1] == "DNF"


def test_a_mid_season_swap_counts_only_the_races_as_teammates(table):
    summary = head_to_head.summarise(table)

    assert (summary.shared, summary.teammates) == (2, 1)


def test_qualifying_uses_the_last_part_both_reached(table):
    summary = head_to_head.summarise(table)

    assert summary.quali == (1, 1)
    assert table["QualiGap"].iloc[:2].tolist() == pytest.approx([0.2, -0.5])


def test_points_include_sprints(table):
    assert head_to_head.summarise(table).points == (25.0, 53.0)


def test_drivers_who_never_shared_a_race():
    only = season(
        [
            (1, "Race", "AAA", "Red", 1, True, 25.0, "Finished"),
            (2, "Race", "BBB", "Red", 1, True, 25.0, "Finished"),
        ]
    )
    summary = head_to_head.summarise(head_to_head.rounds(only, qualifying([]), {}, "AAA", "BBB"))

    assert summary.shared == 0
    assert summary.quali == summary.races == (0, 0)
    assert summary.pace is None


def laps(seconds_a, seconds_b, compound_b="MEDIUM", count=12):
    frames = [
        pd.DataFrame(
            {
                "Driver": driver,
                "LapNumber": range(2, 2 + count),
                "LapTimeSeconds": seconds,
                "Compound": compound,
                "PitInTime": pd.NaT,
                "PitOutTime": pd.NaT,
                "TrackStatus": "1",
                "IsAccurate": True,
            }
        )
        for driver, seconds, compound in (
            ("AAA", seconds_a, "MEDIUM"),
            ("BBB", seconds_b, compound_b),
        )
    ]
    return pd.concat(frames, ignore_index=True)


def test_pace_is_the_median_gap_on_shared_laps():
    assert head_to_head.pace_gap(laps(90.0, 90.4), "AAA", "BBB") == pytest.approx(-0.4)


def test_no_pace_from_too_few_laps_or_mismatched_conditions():
    assert head_to_head.pace_gap(laps(90.0, 90.4, count=6), "AAA", "BBB") is None
    assert head_to_head.pace_gap(laps(90.0, 99.0, "INTERMEDIATE"), "AAA", "BBB") is None


def page():
    from views import head_to_head

    head_to_head.render()


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ({"season": "2024", "a": "NOR", "b": "PIA"}, "all as teammates"),
        ({"season": "2024", "a": "RIC", "b": "LAW"}, "never raced in the same Grand Prix"),
        ({"season": "2025", "a": "VER", "b": "TSU"}, "of them as teammates"),
        ({"season": "2021", "a": "VER", "b": "HAM"}, "never as teammates"),
        ({"season": "2024", "a": "<script>", "b": "nope"}, "They were both entered"),
    ],
    ids=["teammates", "never shared a race", "mid-season swap", "rivals", "a bad link"],
)
def test_the_page_opens_from_a_link(query, expected):
    app = AppTest.from_function(page, default_timeout=120)
    app.query_params.update(query)
    app.run()

    assert not app.exception
    assert any(expected in text.value for text in app.markdown)


def pages():
    import streamlit as st

    from views import circuits_page, head_to_head

    if st.session_state.get("elsewhere"):
        circuits_page.render()
    else:
        head_to_head.render()


def test_the_chosen_drivers_are_kept_when_you_leave_the_page():
    app = AppTest.from_function(pages, default_timeout=120)
    app.query_params.update({"season": "2021", "a": "HAM", "b": "VER"})
    app.run()
    app.selectbox(key="h2h_a-2021").select("LEC").run()
    app.selectbox(key="h2h_b-2021").select("SAI").run()
    app.session_state["elsewhere"] = True
    app.run()
    app.session_state["elsewhere"] = False
    app.run()

    chosen = [app.selectbox(key=f"h2h_{side}-2021") for side in "ab"]
    assert not app.exception
    assert [box.value for box in chosen] == ["LEC", "SAI"]
    # Picking again right after coming back has to stick too.
    chosen[0].select("NOR").run()
    assert app.selectbox(key="h2h_a-2021").value == "NOR"
    assert app.selectbox(key="h2h_b-2021").value == "SAI"
