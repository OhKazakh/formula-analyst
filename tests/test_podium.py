import pandas as pd

from src import podium
from src.seasons import Season
from views.podium import clean


def test_exact_places_score_more_than_the_right_driver():
    real = ["VER", "NOR", "LEC"]
    assert podium.score(real, real) == 9
    assert podium.score(["NOR", "VER", "HAM"], real) == 2
    assert podium.score(["VER", "LEC", "HAM"], real) == 4


def test_picks_close_when_the_race_starts():
    schedule = pd.DataFrame(
        {"Round": [1, 2], "Date": pd.to_datetime(["2027-03-07 04:00", "2027-03-14 07:00"])}
    )
    season = Season(2027, schedule, pd.DataFrame())
    assert podium.next_start(season, pd.Timestamp("2027-03-07 03:59"))["Round"] == 1
    assert podium.next_start(season, pd.Timestamp("2027-03-07 04:00"))["Round"] == 2
    assert podium.next_start(season, pd.Timestamp("2027-03-14 07:00")) is None


def test_only_good_stored_picks_are_read():
    assert clean(None) == {}
    saved = {
        "2027-1": ["ver", "NOR", "LEC"],
        "2027-2": ["VER", "VER", "LEC"],
        "2027-3": ["<b>", "NOR", "LEC"],
        "x": ["VER", "NOR", "LEC"],
    }
    assert clean(saved) == {(2027, 1): ["VER", "NOR", "LEC"]}
