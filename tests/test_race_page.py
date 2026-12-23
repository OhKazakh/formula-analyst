import base64

import pandas as pd
from streamlit.testing.v1 import AppTest

from src import races, seasons
from views import data, hero, links, race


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
        import streamlit as st

        from views import race

        st.text(" ".join(map(str, race.controls(st.container(), ""))))

    app = AppTest.from_function(page, default_timeout=60).run()

    assert not app.exception
    assert app.text[0].value == "2026 Abu Dhabi Grand Prix Race"


def test_choosing_a_favourite_driver_is_confirmed():
    def page():
        import streamlit as st

        from views import state

        state.pick_favourite(st, ["VER", "NOR"])

    app = AppTest.from_function(page).run()
    assert not app.toast

    app.selectbox[0].select("VER").run()
    assert [toast.value for toast in app.toast] == ["VER saved as your favourite"]

    app.selectbox[0].select("").run()
    assert [toast.value for toast in app.toast] == ["Favourite driver cleared"]


def test_the_header_circuit_points_north_and_closes_its_lap():
    track = pd.DataFrame({"X": [0, 900, 900], "Y": [0, 0, 450]})

    image = hero.track_image(track, "#15151E")

    svg = base64.b64decode(image.split(",", 1)[1]).decode()
    assert 'd="M0 0L900 0L900 -450Z"' in svg
    assert 'viewBox="-20 -470 940 490"' in svg


def test_changing_season_stays_at_the_same_grand_prix(monkeypatch):
    saved = pd.DataFrame(
        [
            (2025, 1, "Monaco Grand Prix"),
            (2025, 2, "Abu Dhabi Grand Prix"),
            (2026, 1, "Bahrain Grand Prix"),
            (2026, 2, "Monaco Grand Prix"),
            (2026, 3, "Abu Dhabi Grand Prix"),
        ],
        columns=["Year", "Round", "EventName"],
    ).assign(Session="Race")
    monkeypatch.setattr(data, "bundled_sessions", lambda version: saved)
    monkeypatch.setattr(data, "bundled_seasons", lambda version: [])

    def page():
        import streamlit as st

        from views import race

        st.text(" ".join(map(str, race.controls(st.container(), ""))))

    app = AppTest.from_function(page, default_timeout=60)
    app.query_params["race"] = "monaco-grand-prix"
    app.run()
    assert not app.exception
    assert app.text[0].value == "2026 Monaco Grand Prix Race"

    monkeypatch.setattr(race, "pick_season", lambda key, years, choose: 2025)
    app.run()
    assert app.text[0].value == "2025 Monaco Grand Prix Race"
