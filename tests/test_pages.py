"""Pages opened on the bundled data that once crashed or showed the wrong thing."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from views import overview_tab

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def open_session(year: int, race: str, session: str | None, tab: str) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params.update({"season": str(year), "race": race, "tab": tab})
    if session:
        app.query_params["session"] = session
    app.run()
    assert not app.exception
    return app


def championship_page():
    from views import championship

    championship.render()


def open_championship(year: int, round_number: int, view: str) -> AppTest:
    app = AppTest.from_function(championship_page, default_timeout=120)
    app.session_state["shared:season"] = year
    app.session_state["shared:round"] = round_number
    app.session_state["shared:championship_view"] = view
    app.run()
    assert not app.exception
    return app


def with_column(app: AppTest, column: str):
    return next(table for table in app.dataframe if column in table.value.columns)


# Streamlit's grid prints "None" in an empty cell unless it's given a placeholder,
# whatever a Styler's na_rep says.
@pytest.mark.parametrize(
    ("year", "round_number", "view", "column"),
    [
        (2025, 10, "Compare", "2025 points"),
        (2018, 1, "Teams", "Pos"),
        (2018, 1, "Teammates", "Share"),
    ],
    ids=["a round one season didn't have", "a team with no position", "a pair with no points"],
)
def test_empty_championship_cells_are_not_shown_as_none(year, round_number, view, column):
    table = with_column(open_championship(year, round_number, view), column)

    assert table.value[column].isna().any()
    assert table.proto.placeholder == "–"


@pytest.mark.parametrize(
    ("year", "race", "session", "tab", "column", "placeholder"),
    [
        (2018, "australian-grand-prix", None, "overview", "Move", "–"),
        (2019, "australian-grand-prix", None, "overview", "Lap", "–"),
        (2018, "bahrain-grand-prix", None, "timing", "Tyre history", "–"),
        (2018, "australian-grand-prix", None, "timing", "HAM tyre", ""),
        (2018, "bahrain-grand-prix", "practice-3", "results", "Tyre", "–"),
        (2025, "spanish-grand-prix", "practice-3", "long runs", "Tyre", "–"),
        (2018, "azerbaijan-grand-prix", None, "telemetry", "Tyre age", "–"),
        (2020, "austrian-grand-prix", None, "telemetry", "Difference", "–"),
    ],
    ids=[
        "team position",
        "message lap",
        "tower tyre",
        "lap tyre",
        "practice tyre",
        "run tyre",
        "age",
        "corner",
    ],
)
def test_empty_race_cells_are_not_shown_as_none(year, race, session, tab, column, placeholder):
    app = open_session(year, race, session, tab)
    tables = [table for table in app.dataframe if column in table.value.columns]
    with_gaps = [table for table in tables if table.value.isna().any().any()]

    assert with_gaps
    assert all(table.proto.placeholder == placeholder for table in with_gaps)


@pytest.mark.parametrize("session", ["qualifying", "practice-1"])
def test_race_control_has_no_lap_column_outside_a_race(session):
    app = open_session(2024, "italian-grand-prix", session, "conditions")

    messages = with_column(app, "Message")
    assert "Lap" not in messages.value.columns


def test_race_control_keeps_the_lap_column_in_a_race():
    app = open_session(2024, "italian-grand-prix", None, "overview")

    assert "Lap" in with_column(app, "Message").value.columns


def test_practice_pace_is_over_the_session():
    app = open_session(2024, "italian-grand-prix", "practice-1", "pace")

    assert app.header[0].value == "How did each driver's pace change over the session?"


@pytest.mark.parametrize("tab", ["sectors", "telemetry"])
def test_qualifying_captions_do_not_talk_about_a_race(tab):
    app = open_session(2025, "australian-grand-prix", "qualifying", tab)

    captions = " ".join(caption.value for caption in app.caption)
    assert "in the session" in captions
    assert "the race" not in captions


def test_sectors_that_add_up_to_the_fastest_lap_are_not_called_quicker():
    app = open_session(2025, "mexico-city-grand-prix", "practice-2", "sectors")

    text = " ".join(markdown.value for markdown in app.markdown)
    assert "the same as their fastest lap" in text
    assert "0.000 s quicker" not in text


def test_a_race_without_representative_laps_has_no_empty_charts_or_tables():
    app = open_session(2021, "belgian-grand-prix", None, "pace")

    assert not [table for table in app.dataframe if table.value.empty]
    messages = [info.value for info in app.info]
    assert "Sector times aren't available for this session." in messages
    assert "None of these drivers have enough representative laps to compare." in messages


@pytest.mark.parametrize(
    ("order", "penalty", "expected"),
    [
        (["VET", "HAM", "LEC"], None, "**VET** won by 1.3 s from HAM."),
        (
            ["HAM", "VET", "LEC"],
            None,
            "**VET** took the flag first, but **HAM** won after penalties.",
        ),
        (
            ["VET", "LEC", "HAM"],
            None,
            "**VET** won. **HAM** was second over the line, but **LEC** was classified second "
            "after penalties.",
        ),
        (
            ["VET", "HAM", "LEC"],
            ("HAM", "5 s time penalty"),
            "**VET** won by 1.3 s from HAM. That's the gap on the road, before any time penalty.",
        ),
        (["VET", "HAM", "LEC"], ("LEC", "5 s time penalty"), "**VET** won by 1.3 s from HAM."),
        (["VET", "HAM", "LEC"], ("HAM", "Reprimand"), "**VET** won by 1.3 s from HAM."),
        (["BOT", "VET"], None, ""),
    ],
    ids=[
        "won on the road",
        "won on a penalty",
        "second place changed by a penalty",
        "time penalty for second",
        "time penalty further back",
        "reprimand",
        "winner's last lap missing",
    ],
)
def test_winning_margin(order, penalty, expected):
    gaps = pd.DataFrame(
        {"Driver": ["VET", "HAM", "LEC"], "LapNumber": 70, "Gap": [0.0, 1.342, 5.0]}
    )
    penalties = pd.DataFrame(
        [{"Driver": penalty[0], "Penalty": penalty[1]}] if penalty else [],
        columns=["Driver", "Penalty"],
    )

    assert overview_tab.winning_margin(gaps, order, penalties) == expected


def timing_without_lap_times():
    import pandas as pd

    from src import races
    from views.timing_tab import timing_tab

    laps = pd.DataFrame({"Driver": ["VER"], "LapNumber": [1.0], "Time": [pd.NaT]})
    race = races.Race(2026, 1, "Test", 1, ["VER"], laps, pd.DataFrame(), pd.DataFrame(), {}, {})
    timing_tab(race, None)


def test_timing_without_lap_times():
    app = AppTest.from_function(timing_without_lap_times, default_timeout=60).run()

    assert not app.exception
    assert [info.value for info in app.info] == ["Lap timing isn't available for this session."]


def telemetry_without_drivers():
    import pandas as pd

    from src import races
    from views.telemetry_tab import telemetry_tab

    laps = pd.DataFrame(columns=races.LAP_COLUMNS)
    race = races.Race(2026, 1, "Test", 1, [], laps, pd.DataFrame(), pd.DataFrame(), {}, {})
    telemetry_tab(race)


def test_telemetry_without_drivers():
    app = AppTest.from_function(telemetry_without_drivers, default_timeout=60).run()

    assert not app.exception
    assert [info.value for info in app.info] == ["No drivers are classified in this session."]
