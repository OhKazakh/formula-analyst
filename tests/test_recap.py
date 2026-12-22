import io

import pandas as pd
import pytest
from PIL import Image

from src import championship, seasons
from views import recap, summary_image


def laps(first_over="VER", status="1", gap=0.4):
    second_over = "NOR" if first_over == "VER" else "VER"
    return pd.DataFrame(
        {
            "Driver": [first_over, second_over],
            "LapNumber": [57.0, 57.0],
            "Time": pd.to_timedelta([5400.0, 5400.0 + gap], unit="s"),
            "TrackStatus": [status, status],
        }
    )


def test_margin_is_the_gap_at_the_line():
    assert recap.margin(laps(), "VER", "NOR") == pytest.approx(0.4)


@pytest.mark.parametrize(
    "finish",
    [laps(first_over="NOR"), laps(status="4"), laps(status="15"), laps().iloc[:0]],
    ids=["won after a penalty", "behind the safety car", "red flag", "no timing"],
)
def test_no_margin_when_the_gap_says_nothing(finish):
    assert recap.margin(finish, "VER", "NOR") is None


def test_the_gap_is_measured_past_a_disqualified_winner_on_the_road():
    road = pd.DataFrame(
        {
            "Driver": ["RUS", "HAM", "PIA"],
            "LapNumber": [44.0] * 3,
            "Time": pd.to_timedelta([100.0, 100.5, 101.1], unit="s"),
            "TrackStatus": ["1"] * 3,
        }
    )

    assert recap.margin(road, "HAM", "PIA") is None
    assert recap.margin(road, "HAM", "PIA", struck=["RUS"]) == pytest.approx(0.6)


def test_the_closest_finish_of_2024_is_the_one_in_the_official_result():
    season = seasons.load_season(2024)

    stat = recap.closest_finish(season, 24)

    assert (stat.headline, stat.detail) == ("0.6 s", "Hamilton from Piastri, Belgian")


def wins(rows):
    return pd.DataFrame(rows, columns=["Round", "Name", "Grid"])


SEASON = seasons.Season(
    2030,
    pd.DataFrame({"Round": [1, 2], "EventName": ["First Grand Prix", "Second Grand Prix"]}),
    pd.DataFrame(),
)


def test_a_pit_lane_start_is_the_furthest_back():
    stat = recap.comeback(SEASON, wins([(1, "Lando Norris", 17), (2, "Max Verstappen", 0)]))

    assert (stat.headline, stat.detail) == ("Verstappen, from the pit lane", "Second")


def test_a_season_won_only_from_pole_has_no_comeback():
    assert recap.comeback(SEASON, wins([(1, "Lando Norris", 1)])).headline == "None"


def test_a_tie_for_most_wins_names_both():
    stat = recap._most("Most wins", wins([(1, "Lando Norris", 1), (2, "Max Verstappen", 1)]), "win")

    assert (stat.headline, stat.detail) == ("Norris and Verstappen", "1 win each")


@pytest.mark.parametrize("year", seasons.saved_seasons())
def test_every_saved_season_renders(year):
    season = seasons.load_season(year)
    after = season.completed_rounds[-1]
    found = recap.season_recap(season, after)

    assert found.finished and found.team
    assert all(stat.headline != "Not recorded" for stat in found.stats)
    colors = championship.team_colors(season.results, season.driver_styles)
    png = recap.render(found, after, colors, "#E10600")
    assert Image.open(io.BytesIO(png)).size == summary_image.SIZE
    assert len(png) < 900_000  # Bluesky refuses images over about 1 MB


def test_a_season_in_progress_names_leaders():
    season = seasons.load_season(2024)

    assert not recap.season_recap(season, 5).finished
