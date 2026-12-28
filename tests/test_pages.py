"""Pages opened on the bundled data that once crashed or showed the wrong thing."""

import json
import re
from pathlib import Path

import pandas as pd
import pytest
from page_tables import page_tables
from streamlit.testing.v1 import AppTest

from src.charts import FALLBACK_COLOR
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
    return next(table for table in page_tables(app) if column in table.columns)


MISSING_TEXT = {"None", "nan", "NaN", "NaT", "<NA>"}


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

    assert "–" in table[column].tolist()
    assert not table.isin(MISSING_TEXT).any().any()


@pytest.mark.parametrize(
    ("year", "race", "session", "tab", "column", "placeholder"),
    [
        (2018, "australian-grand-prix", None, "overview", "Move", "–"),
        (2019, "australian-grand-prix", None, "overview", "Lap", "–"),
        (2018, "bahrain-grand-prix", None, "timing", "Tyre", "–"),
        (2018, "australian-grand-prix", None, "timing", "HAM tyre", ""),
        (2018, "bahrain-grand-prix", "practice-3", "results", "Tyre", "–"),
        (2025, "spanish-grand-prix", "practice-3", "long runs", "Tyre", "–"),
        (2020, "austrian-grand-prix", None, "telemetry", "Difference", "–"),
    ],
    ids=[
        "team position",
        "message lap",
        "tower tyre",
        "lap tyre",
        "practice tyre",
        "run tyre",
        "corner",
    ],
)
def test_empty_race_cells_are_not_shown_as_none(year, race, session, tab, column, placeholder):
    app = open_session(year, race, session, tab)
    tables = [table for table in page_tables(app) if column in table.columns]

    assert any(placeholder in table[column].tolist() for table in tables)
    assert not any(table.isin(MISSING_TEXT).any().any() for table in tables)


def test_a_lap_card_says_when_the_tyre_age_is_missing():
    app = open_session(2018, "azerbaijan-grand-prix", None, "telemetry")

    assert any("age not known" in block.proto.body for block in app.get("html"))


@pytest.mark.parametrize("session", ["qualifying", "practice-1"])
def test_race_control_has_no_lap_column_outside_a_race(session):
    app = open_session(2024, "italian-grand-prix", session, "conditions")

    messages = with_column(app, "Message")
    assert "Lap" not in messages.columns


def test_race_control_keeps_the_lap_column_in_a_race():
    app = open_session(2024, "italian-grand-prix", None, "overview")

    assert "Lap" in with_column(app, "Message").columns


def test_practice_pace_is_over_the_session():
    app = open_session(2024, "italian-grand-prix", "practice-1", "pace")

    assert app.header[0].value == "Lap times"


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

    assert not [table for table in page_tables(app) if table.empty]
    messages = [info.value for info in app.info]
    assert "Sector times aren't available for this session." in messages
    assert "None of these drivers have enough representative laps to compare." in messages


@pytest.mark.parametrize(
    ("year", "race", "tab", "shown", "hidden"),
    [
        (2025, "spanish-grand-prix", "pace", "best sectors add up", "were quickest"),
        (2025, "belgian-grand-prix", "strategy", "wet-weather tyres", "fastest plan"),
        (2021, "mexico-city-grand-prix", "strategy", " s faster in the same", "matches it"),
        (2024, "monaco-grand-prix", "strategy", "red-flagged, when tyres", "slower in the same"),
    ],
    ids=["few quick laps", "wet race", "faster than the plans", "red flag"],
)
def test_pace_and_strategy_claims_fit_the_race(year, race, tab, shown, hidden):
    app = open_session(year, race, None, tab)

    text = " ".join(element.value for element in [*app.markdown, *app.info])
    assert shown in text
    assert hidden not in text


def test_team_pace_leaves_out_teams_with_few_laps_near_the_pace():
    app = open_session(2025, "spanish-grand-prix", None, "pace")

    teams = with_column(app, "Median lap")["Team"].tolist()
    assert teams == ["Red Bull Racing", "McLaren", "Ferrari", "Mercedes"]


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


@pytest.mark.parametrize(
    ("lap", "stop", "status", "kept"),
    [(5, 27, "1", False), (43, 15, "1", True), (5, 27, "45", True)],
    ids=["served at a later stop", "no stop since", "only in for a red flag"],
)
def test_a_time_penalty_is_served_at_the_next_stop(lap, stop, status, kept):
    penalties = pd.DataFrame({"Driver": ["HAM"], "Lap": [lap], "Penalty": ["10 s time penalty"]})
    laps = pd.DataFrame(
        {
            "Driver": "HAM",
            "LapNumber": [stop, 50],
            "PitInTime": [pd.Timedelta(minutes=40), pd.NaT],
            "TrackStatus": [status, "1"],
        }
    )

    assert overview_tab.unserved(penalties, laps).empty != kept


def test_a_served_penalty_leaves_the_winning_margin_as_it_is():
    app = open_session(2021, "british-grand-prix", None, "overview")

    assert "**HAM** won by 3.9 s from LEC." in [text.value for text in app.markdown]


def test_a_session_without_driver_names_is_not_offered():
    app = open_session(2022, "austrian-grand-prix", "practice-2", "results")

    picker = next(box for box in app.selectbox if box.label == "Session")
    assert picker.options == ["Practice 1", "Qualifying", "Sprint", "Race"]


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


def session_tab(name: str, *where):
    from pathlib import Path

    from src import races
    from views.conditions_tab import conditions_tab
    from views.sectors_tab import sectors_tab

    race = races.read_race(races.session_dir(Path("data"), *where))
    {"sectors": sectors_tab, "conditions": conditions_tab}[name](race)


def open_tab(name: str, *where) -> AppTest:
    app = AppTest.from_function(session_tab, default_timeout=60, args=(name, *where)).run()
    assert not app.exception
    return app


def test_sectors_leave_out_deleted_laps():
    app = open_tab("sectors", 2024, 11, "Austrian Grand Prix", "Qualifying")

    best = page_tables(app)[1].set_index("Driver")
    assert best.loc["PIA", "Fastest lap"] == "1:05.048"


@pytest.mark.parametrize(
    ("race", "linked"),
    [("austrian-grand-prix", True), ("british-grand-prix", False)],
    ids=["the linked race", "another race"],
)
def test_a_replay_link_starts_only_its_own_race_at_its_lap(race, linked):
    def moment(race):
        from types import SimpleNamespace

        import streamlit as st

        from views import replay_tab

        shown = SimpleNamespace(year=2025, event=race.replace("-", " "), session="Race")
        cars = [{"laps": [[1, 0.0, 90.0], [2, 90.0, 180.0]]}, {"laps": [[2, 91.0, 182.0]]}]
        st.json(replay_tab.linked_moment({"cars": cars}, shown))

    app = AppTest.from_function(moment, args=(race,))
    link = {"season": "2025", "race": "austrian-grand-prix", "lap": "2", "follow": "NOR"}
    app.query_params.update(link)
    app.run()
    assert not app.exception
    expected = {"from": 90.0, "favourite": "NOR"} if linked else {}
    assert json.loads(app.json[0].value) == expected


GHOST_LINK = {"ghost": "NOR", "stop": "20", "to": "15", "lap": "30"}


def open_replay(race: str, link: dict) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params.update({"season": "2025", "race": race, "tab": "replay"} | link)
    app.run()
    app.run()
    assert not app.exception
    assert not app.warning
    return app


def test_a_shared_ghost_opens_with_its_stop_moved():
    app = open_replay("austrian-grand-prix", GHOST_LINK)

    assert app.toggle[0].value
    assert app.selectbox(key="race:ghost_driver:2025:11").value == "NOR"
    assert app.slider[0].value == 15
    page = app.get("iframe")[0].proto.srcdoc
    # The link copied from this replay carries the ghost, and the linked lap still wins.
    assert '"ghost": "NOR", "stop": "20", "to": "15"' in page
    data = json.loads(page.split("const DATA = ", 1)[1].split(";\n", 1)[0])
    norris = next(car for car in data["cars"] if car["code"] == "NOR")
    assert data["from"] == pytest.approx(norris["laps"][29][1], abs=3)


@pytest.mark.parametrize(
    ("race", "change"),
    [
        ("austrian-grand-prix", {"ghost": "XXX"}),
        ("austrian-grand-prix", {"stop": "3"}),
        ("austrian-grand-prix", {"to": "999"}),
        ("austrian-grand-prix", {"to": "soon"}),
        ("austrian-grand-prix", {"to": "20"}),
        ("british-grand-prix", {}),
    ],
    ids=["driver", "stop", "lap too late", "not a lap", "the real lap", "a wet race"],
)
def test_a_bad_ghost_link_opens_the_replay_without_a_ghost(race, change):
    app = open_replay(race, GHOST_LINK | change)

    assert not app.toggle[0].value
    assert not app.info
    assert '"ghost": {' not in app.get("iframe")[0].proto.srcdoc


def test_a_replay_from_races_worth_watching_hides_the_result_until_asked():
    link = {"season": "2025", "race": "austrian-grand-prix", "tab": "replay", "result": "hidden"}
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params.update(link)
    app.run()
    assert not app.exception

    def header():
        return next(
            block.proto.body for block in app.get("html") if "hero-frame" in block.proto.body
        )

    def ruler_colours():
        ruler = next(c for c in app.get("bidi_component") if "Austrian" in str(c.proto))
        return set(re.findall(r'"color": ?"(#\w+)"', ruler.proto.json))

    assert "Result hidden" in header()
    assert "Norris" not in header() and "Fastest lap" not in header()
    assert ruler_colours() == {FALLBACK_COLOR}
    drivers = app.selectbox(key="favourite_picker").options[1:]
    assert drivers == sorted(drivers)
    # Reloading the page must not bring the result back.
    assert app.query_params["result"] == ["hidden"]

    next(button for button in app.button if button.label == "Show result").click().run()
    assert not app.exception
    assert "Norris" in header()
    assert len(ruler_colours()) > 1
    assert "result" not in app.query_params
    assert app.session_state["race_tab:race"] == "Replay"


def test_races_worth_watching_links_hide_the_result():
    def page():
        from views import watch_page

        watch_page.render()

    app = AppTest.from_function(page, default_timeout=120).run()
    assert not app.exception
    links = re.findall(r'href="([^"]+)"', "".join(block.proto.body for block in app.get("html")))
    assert len(links) == 20
    assert all(link.endswith("&amp;tab=replay&amp;result=hidden") for link in links)


def test_win_chances_name_the_favourite_and_the_winners_lowest_point(monkeypatch):
    chances = pd.DataFrame(
        [(0, "NOR", 0.6), (0, "LEC", 0.2), (1, "NOR", 0.9), (1, "LEC", 0.004)],
        columns=["Lap", "Driver", "Chance"],
    ).assign(Year=2024, Round=16)
    monkeypatch.setattr(overview_tab, "win_chances", lambda version: chances)
    app = open_session(2024, "italian-grand-prix", None, "overview")

    assert (
        "Before the start, **NOR** was the favourite at 60%. "
        "The winner, **LEC**, was at under 1% at the lowest point, after lap 1."
    ) in [text.value for text in app.markdown]
