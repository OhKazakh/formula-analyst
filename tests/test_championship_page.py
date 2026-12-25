import pandas as pd
from page_tables import page_tables
from streamlit.testing.v1 import AppTest

from src import seasons
from views import championship, data


def page():
    from views import championship

    championship.render()


def test_opens_on_the_last_season_raced_before_the_new_one_starts(monkeypatch):
    last = seasons.load_season(2025)
    upcoming = seasons.Season(2026, last.schedule, pd.DataFrame(columns=seasons.RESULT_COLUMNS))
    saved = {2025: last, 2026: upcoming}
    monkeypatch.setattr(data, "bundled_seasons", lambda version: list(saved))
    monkeypatch.setattr(data, "season", lambda year, version: saved[year])

    app = AppTest.from_function(page, default_timeout=60).run()

    assert not app.exception
    assert any("<h1>2025 Championship</h1>" in block.proto.body for block in app.get("html"))
    monkeypatch.setattr(championship, "pick_season", lambda key, years, choose: 2026)
    app.run()
    assert [title.value for title in app.title] == ["2026 Championship"]


def test_counts_down_to_a_season_that_has_not_started(monkeypatch):
    last = seasons.load_season(2025)
    ahead = pd.Timestamp.now() + pd.Timedelta(days=60)
    upcoming = seasons.Season(
        2026, last.schedule.assign(Date=ahead), pd.DataFrame(columns=seasons.RESULT_COLUMNS)
    )
    saved = {2025: last, 2026: upcoming}
    monkeypatch.setattr(data, "bundled_seasons", lambda version: list(saved))
    monkeypatch.setattr(data, "season", lambda year, version: saved[year])

    app = AppTest.from_function(page, default_timeout=60).run()

    assert not app.exception
    assert "Next season starts with the" in app.info[0].value


def test_compares_a_driver_across_two_seasons():
    app = AppTest.from_function(page, default_timeout=60)
    app.session_state["shared:season"] = 2025
    app.session_state["shared:championship_view"] = "Compare"
    app.run()

    assert not app.exception
    driver = app.selectbox(key="compare-driver-2025-")
    other = app.selectbox(key=f"compare-season-2025-{driver.value}")
    assert other.value == 2024
    columns = list(page_tables(app)[0].columns)
    assert columns[:4] == ["Round", "2025 race", "2025 points", "2025 total"]
    assert columns[4:] == ["2024 race", "2024 points", "2024 total"]


def test_teams_view_renders():
    app = AppTest.from_function(page, default_timeout=60)
    app.session_state["shared:season"] = 2025
    app.session_state["shared:championship_view"] = "Teams"
    app.run()

    assert not app.exception
    assert "Team" in page_tables(app)[0].columns


def test_a_season_with_only_a_sprint_so_far_is_not_offered_for_comparison(monkeypatch):
    last = seasons.load_season(2025)
    sprint = last.results[(last.results["Round"] == 6) & (last.results["Session"] == "Sprint")]
    saved = {2025: last, 2026: seasons.Season(2026, last.schedule, sprint)}
    monkeypatch.setattr(data, "bundled_seasons", lambda version: list(saved))
    monkeypatch.setattr(data, "season", lambda year, version: saved[year])

    app = AppTest.from_function(page, default_timeout=60)
    app.session_state["shared:season"] = 2025
    app.session_state["shared:championship_view"] = "Compare"
    app.run()

    assert not app.exception
    driver = app.selectbox(key="compare-driver-2025-").value
    assert f"{driver} has no other season to compare with." in [i.value for i in app.info]


def rendered(year: int, after: int, view: str = "Drivers") -> tuple[str, str, list[str]]:
    app = AppTest.from_function(page, default_timeout=60)
    app.session_state["shared:season"] = year
    app.session_state["shared:championship_view"] = view
    app.query_params["season"] = str(year)
    app.query_params["round"] = str(after)
    app.run()
    assert not app.exception
    hero = next(b.proto.body for b in app.get("html") if f"{year} Championship" in b.proto.body)
    text = "\n".join(block.value for block in app.markdown)
    return hero, text, page_tables(app)[0]["What it takes"].tolist()


def test_the_header_names_the_champion_once_nobody_can_catch_them():
    hero, text, _ = rendered(2018, 20, "Teams")

    assert "have clinched the title" in text
    assert "Champion</" in hero and "Leader</" not in hero
    assert "won the teams" in hero and "lead the teams" not in hero


def test_what_it_takes_counts_sprints_and_fastest_laps():
    _, text, table = rendered(2024, 20)

    assert "is enough whatever" not in text
    assert any(
        line.startswith("Winning all 4 plus sprints and fastest laps, VER on 72") for line in table
    )


def test_level_on_points_before_the_last_race_the_leader_only_has_to_match_the_rival():
    _, text, table = rendered(2021, 21)

    assert "Verstappen is champion after the Abu Dhabi GP unless Hamilton gains 1 or more" in text
    assert table[0] == "Champion unless HAM gains 1+"
