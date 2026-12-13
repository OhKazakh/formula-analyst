import pandas as pd
from streamlit.testing.v1 import AppTest

from src import seasons
from views import data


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
    assert [title.value for title in app.title] == ["2025 Championship"]
    app.sidebar.selectbox[0].set_value(2026).run()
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
