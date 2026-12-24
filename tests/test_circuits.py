import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import circuits, seasons
from views import circuits_page


@pytest.fixture(scope="module")
def winners():
    return circuits.held(seasons.load_season(year) for year in seasons.saved_seasons())


def test_every_saved_location_has_a_circuit_name():
    for year in seasons.saved_seasons():
        unknown = set(seasons.load_season(year).schedule["Location"]) - set(circuits.CIRCUITS)
        assert not unknown, year


@pytest.mark.parametrize(
    ("circuit", "events"),
    [
        ("Red Bull Ring", {"Austrian Grand Prix", "Styrian Grand Prix"}),
        ("Silverstone", {"British Grand Prix", "70th Anniversary Grand Prix"}),
        ("Interlagos", {"Brazilian Grand Prix", "São Paulo Grand Prix"}),
        ("Autódromo Hermanos Rodríguez", {"Mexican Grand Prix", "Mexico City Grand Prix"}),
        ("Sepang", {"Bahrain Grand Prix"}),
    ],
    ids=["double-header", "anniversary race", "renamed", "renamed again", "a borrowed name"],
)
def test_races_are_matched_by_where_they_were_run(winners, circuit, events):
    assert set(winners.loc[winners["Circuit"] == circuit, "EventName"]) == events


def test_a_double_header_is_two_races(winners):
    here = winners[(winners["Circuit"] == "Red Bull Ring") & (winners["Year"] == 2020)]

    assert here["Name"].tolist() == ["Valtteri Bottas", "Lewis Hamilton"]


def test_the_spanish_name_moving_to_madrid_does_not_move_barcelona(winners):
    spanish = winners[winners["EventName"] == "Spanish Grand Prix"]

    assert spanish.loc[spanish["Year"] == 2026, "Circuit"].tolist() == ["Madring"]
    assert set(spanish.loc[spanish["Year"] < 2026, "Circuit"]) == {"Circuit de Barcelona-Catalunya"}


def test_a_race_without_saved_laps_keeps_its_winner(winners):
    table = circuits.history(winners, "Monza").set_index("Year")

    assert table.at[2018, "Name"] == "Lewis Hamilton"
    assert pd.isna(table.at[2018, "Stops"])
    assert table.at[2024, "Stops"] >= 1
    assert 75 < table.at[2024, "FastestLap"] < 95


def test_usual_stops_leaves_out_wet_and_red_flagged_races():
    history = pd.DataFrame(
        {
            "Stops": [1.0, 2.0, 5.0, 4.0, float("nan")],
            "Wet": [False, False, True, False, None],
            "RedFlag": [False, False, False, True, None],
        }
    )

    assert circuits.usual_stops(history) == 1.5


def test_usual_stops_uses_what_there_is():
    history = pd.DataFrame({"Stops": [3.0], "Wet": [True], "RedFlag": [False]})

    assert circuits.usual_stops(history) == 3
    assert circuits.usual_stops(history.iloc[:0]) is None


def test_a_few_drops_do_not_make_a_race_wet(winners):
    sochi = circuits.history(winners, "Sochi Autodrom").set_index("Year")["Wet"]

    # One rain sample in 2019; in 2021 the field ended the race on intermediates.
    assert sochi.to_dict() == {2018: False, 2019: False, 2020: False, 2021: True}


def test_a_race_run_only_behind_the_safety_car_counts_as_one(winners):
    table = circuits.history(winners, "Spa-Francorchamps")
    row = table[table["Year"] == 2021].iloc[0]

    # It rained throughout, though the saved laps don't know the tyres.
    assert row["Wet"]
    assert row["SafetyCar"]
    assert pd.isna(row["SafetyCarLaps"])
    assert ("7 of 9", "races with a safety car") in circuits_page.key_numbers(table)
    assert "Ran only behind the safety car" in circuits_page.notes(row)


def page():
    from views import circuits_page

    circuits_page.render()


@pytest.mark.parametrize(
    ("slug", "title"),
    [("monza", "Monza"), ("red-bull-ring", "Red Bull Ring"), ("sepang", "Sepang")],
)
def test_the_page_opens_from_a_link(slug, title):
    app = AppTest.from_function(page, default_timeout=120)
    app.query_params["circuit"] = slug
    app.run()

    assert not app.exception
    assert app.selectbox[0].value == title
    header = "".join(block.proto.body for block in app.get("html"))
    assert f"<h1>{title}</h1>" in header
    assert "won from pole" in header


def test_a_map_keeps_its_corner_numbers_when_the_newest_race_has_none():
    held = circuits.held(seasons.load_season(year) for year in seasons.saved_seasons())

    # The 2026 Monaco race was saved without corners.
    assert not circuits.latest_map(held, "Monaco").corners.empty
    assert circuits.place("Kuala Lumpur", "Malaysia") == ("Kuala Lumpur", "Malaysia")
