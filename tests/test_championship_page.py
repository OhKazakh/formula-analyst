import pandas as pd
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
    columns = list(app.dataframe[0].value.columns)
    assert columns[:4] == ["Round", "2025 race", "2025 points", "2025 total"]
    assert columns[4:] == ["2024 race", "2024 points", "2024 total"]


def test_teams_view_renders():
    app = AppTest.from_function(page, default_timeout=60)
    app.session_state["shared:season"] = 2025
    app.session_state["shared:championship_view"] = "Teams"
    app.run()

    assert not app.exception
    assert "Team" in app.dataframe[0].value.columns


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
