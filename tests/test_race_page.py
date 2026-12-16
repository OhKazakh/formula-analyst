import pandas as pd
from streamlit.testing.v1 import AppTest

from src import races, seasons
from views import data, links, race


def test_the_podium_follows_the_official_results_after_a_late_penalty():
    # The session was saved in the order on track, then NOR was dropped behind PIA.
    on_track = ["NOR", "PIA", "VER"]
    laps = pd.DataFrame({"Driver": on_track, "Team": ["McLaren", "McLaren", "Red Bull"]})
    saved = races.Race(
        year=2026,
        round_number=1,
        event="Test Grand Prix",
        total_laps=1,
        order=on_track,
        laps=laps,
        telemetry=pd.DataFrame(),
        corners=pd.DataFrame(),
        driver_styles={},
        compound_colors={},
    )
    results = pd.DataFrame(
        {
            "Round": 1,
            "Session": "Race",
            "Driver": ["PIA", "NOR", "VER"],
            "Name": ["Oscar Piastri", "Lando Norris", "Max Verstappen"],
            "Team": ["McLaren", "McLaren", "Red Bull"],
            "Position": [1, 2, 3],
            "Classified": True,
        }
    )
    season = seasons.Season(2026, pd.DataFrame(), results)

    assert [driver for driver, *_ in race.podium(saved, season)] == ["PIA", "NOR", "VER"]
    assert [driver for driver, *_ in race.podium(saved, None)] == on_track


def test_a_number_that_int_cannot_read_is_ignored(monkeypatch):
    monkeypatch.setattr(links, "requested", lambda name: "²")

    assert links.requested_int("season") is None


def test_opens_on_the_last_season_raced_while_the_new_one_has_only_practice(monkeypatch):
    saved = pd.DataFrame(
        {
            "Year": [2026, 2027],
            "Round": [23, 1],
            "EventName": ["Abu Dhabi Grand Prix", "Bahrain Grand Prix"],
            "Session": ["Race", "Practice 1"],
        }
    )
    monkeypatch.setattr(data, "bundled_sessions", lambda version: saved)
    monkeypatch.setattr(data, "bundled_seasons", lambda version: [])

    def page():
        from views import race

        race.sidebar("")

    app = AppTest.from_function(page, default_timeout=60).run()

    assert not app.exception
    assert app.sidebar.selectbox(key="race_season").value == 2026
