import io
from dataclasses import replace

import pandas as pd
import pytest
from PIL import Image, ImageChops

from src import analysis, races, seasons
from views import summary_image


def make_race(session="Race"):
    return races.Race(
        year=2026,
        round_number=3,
        event="Test Grand Prix",
        total_laps=57,
        order=["VER", "NOR", "LEC"],
        laps=pd.DataFrame(),
        telemetry=pd.DataFrame(),
        corners=pd.DataFrame(),
        driver_styles={"VER": {"color": "#3671c6", "linestyle": "solid"}},
        compound_colors={},
        session=session,
    )


def summary(led=None, fastest=None):
    return analysis.RaceSummary(
        fastest=fastest,
        pit_stops=31,
        safety_car_laps=0,
        virtual_safety_car_laps=0,
        red_flag=False,
        laps_led=led or {},
        lead_changes=0,
    )


def season(grid):
    results = pd.DataFrame({"Round": [3], "Session": ["Race"], "Driver": ["VER"], "Grid": [grid]})
    return seasons.Season(2026, pd.DataFrame(), results)


@pytest.mark.parametrize(
    ("grid", "led", "expected"),
    [
        (7, {}, ("Won from 7th", "on the grid")),
        (2, {}, ("Won from 2nd", "on the grid")),
        (0, {}, ("Won from the pit lane", "")),
        (1, {"VER": 57}, ("Led all 57 laps", "")),
        (1, {"VER": 40}, ("Led 40 of 57 laps", "")),
        (1, {}, ("31 pit stops", "across the field")),
    ],
)
def test_the_key_stat_is_the_most_telling_one_available(grid, led, expected):
    found = summary_image.key_stat(make_race(), summary(led), season(grid), "VER")

    assert found == expected


def test_a_race_of_one_lap_reads_as_one_lap():
    race = replace(make_race(), total_laps=1)

    found = summary_image.key_stat(race, summary({"VER": 1}), None, "VER")

    assert found == ("Led the only lap", "")


def test_the_key_stat_works_without_saved_results():
    found = summary_image.key_stat(make_race(), summary({"VER": 12}), None, "VER")

    assert found == ("Led 12 of 57 laps", "")


@pytest.mark.parametrize(
    "podium",
    [
        [("VER", "Max Verstappen", "Red Bull"), ("NOR", "Lando Norris", "McLaren")],
        [("HUL", "Nico Hülkenberg with an implausibly long name " * 3, "Sauber")] * 3,
        [],
    ],
)
@pytest.mark.parametrize(
    "fastest", [None, analysis.FastestLap("VER", 44, pd.Timedelta(seconds=92.608))]
)
def test_it_renders_a_png_of_the_right_size(podium, fastest):
    png = summary_image.render(make_race(), summary(fastest=fastest), None, podium)

    image = Image.open(io.BytesIO(png))
    assert (image.format, image.size) == ("PNG", summary_image.SIZE)
    assert len(png) < 900_000  # Bluesky refuses images over about 1 MB


def test_the_image_takes_the_winners_colour_and_draws_the_circuit():
    track = pd.DataFrame({"X": [0.0, 900.0, 900.0, 0.0], "Y": [0.0, 0.0, 400.0, 0.0]})
    podium = [("VER", "Max Verstappen", "Red Bull")]

    def picture(race):
        return Image.open(io.BytesIO(summary_image.render(race, summary(), None, podium)))

    plain = picture(make_race())
    drawn = picture(replace(make_race(), track=track))

    assert plain.getpixel((5, 5)) == (0x36, 0x71, 0xC6)
    assert ImageChops.difference(plain, drawn).getbbox()[0] >= 1000  # clear of the name
