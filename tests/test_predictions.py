from base64 import b64decode

import numpy as np
import pandas as pd
import pytest
from page_tables import page_tables
from streamlit.testing.v1 import AppTest

from src import predictions, race_model, seasons
from views import data, predictions_page


def test_recent_form_uses_each_drivers_own_last_races():
    results = pd.DataFrame(
        {
            "Order": [202601, 202602, 202603, 202604, 202605, 202606, 202601, 202606],
            "Driver": ["VER"] * 6 + ["LAW", "LAW"],
            "Position": [9, 1, 1, 1, 1, 1, 4, 6],
        }
    )

    form = predictions.recent_form(results, "Driver", before=202607)

    # The first race drops out for VER; LAW's missed rounds don't count against him.
    assert form["VER"] == 1
    assert form["LAW"] == 5
    assert predictions.recent_form(results, "Driver", before=202601).empty


def test_scores_compare_an_order_with_the_result():
    race = pd.DataFrame(
        {
            "Year": 2026,
            "Round": 1,
            "Driver": ["NOR", "PIA", "VER", "RUS"],
            "Predicted": [1, 2, 3, 4],
            "QualiPosition": [4.0, 1.0, 2.0, 3.0],
            "Position": [1.0, 3.0, 4.0, 2.0],
        }
    )

    model = predictions.scores(race, "Predicted")
    grid = predictions.scores(race, "QualiPosition")

    assert model == {"winner": 1.0, "podium": round(2 / 3, 3), "position_error": 1.0}
    assert grid["winner"] == 0.0
    assert grid["position_error"] == 2.0


def test_every_race_gets_a_full_predicted_order():
    rng = np.random.default_rng(0)
    rows = []
    for round_number in range(1, 31):
        grid = rng.permutation(10) + 1
        rows.append(
            pd.DataFrame(
                {
                    "Year": 2026,
                    "Round": round_number,
                    "Driver": [f"D{n}" for n in range(10)],
                    "Team": "Team",
                    "QualiPosition": grid.astype(float),
                    "QualiGap": grid * 0.1,
                    "LongRun": grid * 0.2,
                    "Form": grid.astype(float),
                    "TeamForm": grid.astype(float),
                    # The last race hasn't been run yet.
                    "Position": grid.astype(float) if round_number < 30 else np.nan,
                }
            )
        )
    table = pd.concat(rows, ignore_index=True)

    predicted = race_model.predict_races(table, folds=3)

    for _, race in predicted.groupby("Round"):
        assert sorted(race["Predicted"]) == list(range(1, 11))
    upcoming = predicted[predicted["Round"] == 30]
    assert upcoming["Position"].isna().all()
    # Every leaf needs 40 results, so the front row shares one and can tie.
    assert upcoming.sort_values("Predicted")["QualiPosition"].iloc[0] <= 2


def weekends() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Year": 2026,
            "Round": [1, 1, 1, 2, 2, 2, 3, 3, 3],
            "Driver": ["NOR", "PIA", "VER"] * 3,
            "QualiPosition": [1.0, 2.0, 3.0, 2.0, 1.0, 3.0, 1.0, 3.0, 2.0],
            "Predicted": [1, 2, 3, 2, 1, 3, 1, 3, 2],
            # VER didn't start round 2, and round 3 hasn't been run.
            "Position": [1.0, 3.0, 2.0, 1.0, 2.0, np.nan, np.nan, np.nan, np.nan],
        }
    )


def test_upcoming_weekend_needs_every_finish_missing():
    assert predictions.upcoming_weekend(weekends()) == (2026, 3)
    assert predictions.upcoming_weekend(weekends()[weekends()["Round"] < 3]) is None


def test_season_record_compares_the_pick_with_the_winner():
    record = predictions.season_record(weekends(), 2026).set_index("Round")

    assert list(record.index) == [1, 2]
    assert record.loc[1, "Called"] and not record.loc[2, "Called"]
    assert (record.loc[2, "Picked"], record.loc[2, "Winner"]) == ("PIA", "NOR")
    assert record.loc[1, "Podium"] == 3
    assert record.loc[1, "ModelError"] == pytest.approx(2 / 3)
    assert record.loc[2, "GridError"] == pytest.approx(1.0)


# A cancelled race ran practice, then the next Grand Prix took over its round number.
def shared_round() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Year": 2027,
            "Round": 4,
            "EventName": ["Cancelled Grand Prix", "Miami Grand Prix", "Miami Grand Prix"],
            "Session": ["Practice 1", "Practice 1", "Qualifying"],
            "Path": ["cancelled-fp1", "miami-fp1", "miami-quali"],
        }
    )


def test_long_runs_come_from_the_grand_prix_that_qualified(monkeypatch):
    read = []
    results = pd.DataFrame(columns=[*seasons.RESULT_COLUMNS, "Year", "Order"])
    monkeypatch.setattr(predictions.races, "saved_sessions", lambda root: shared_round())
    monkeypatch.setattr(predictions, "all_race_results", lambda root: results)
    monkeypatch.setattr(
        predictions,
        "qualifying_features",
        lambda path: pd.DataFrame(
            {"Driver": ["NOR"], "Team": "McLaren", "QualiPosition": 1.0, "QualiGap": 0.0}
        ),
    )

    def long_runs(paths):
        read.extend(paths)
        return pd.Series(dtype=float)

    monkeypatch.setattr(predictions, "long_run_pace", long_runs)

    predictions.feature_table()

    assert read == ["miami-fp1"]


def test_the_forecast_is_named_after_the_grand_prix_that_qualified(monkeypatch):
    waiting = pd.DataFrame({"Year": [2027], "Round": [4], "Position": [np.nan]})
    monkeypatch.setattr(data, "race_predictions", lambda version: waiting)
    monkeypatch.setattr(data, "bundled_sessions", lambda version: shared_round())
    monkeypatch.setattr(data, "bundled_seasons", lambda version: [])

    assert predictions_page.next_race("")[1] == "Miami Grand Prix"


def test_the_review_opens_on_the_last_season_raced(monkeypatch):
    table = pd.DataFrame(
        {"Year": [2026, 2027], "Round": [23, 1], "Position": [1.0, np.nan], "Driver": "NOR"}
    )
    last = seasons.load_season(2025)
    monkeypatch.setattr(data, "race_predictions", lambda version: table)
    monkeypatch.setattr(data, "bundled_seasons", lambda version: [2026, 2027])
    monkeypatch.setattr(data, "season", lambda year, version: last)
    for name in ["overall", "forecast", "season_record", "review"]:
        monkeypatch.setattr(predictions_page, name, lambda *args: None)
    monkeypatch.setattr(predictions_page, "next_race", lambda version: None)
    monkeypatch.setattr(predictions, "season_record", lambda t, y: pd.DataFrame(columns=["Round"]))

    def page():
        from views import predictions_page

        predictions_page.render()

    app = AppTest.from_function(page, default_timeout=60).run()

    assert not app.exception
    assert app.selectbox(key="predictions_season").value == 2026


def open_review(year: int, round_number: int) -> AppTest:
    def page():
        from views import predictions_page

        predictions_page.render()

    app = AppTest.from_function(page, default_timeout=60)
    app.query_params["season"] = str(year)
    app.query_params["round"] = str(round_number)
    app.run()
    assert not app.exception
    return app


def test_the_page_says_its_places_are_from_qualifying():
    # Verstappen won from 17th on the grid, after qualifying 12th.
    app = open_review(2024, 21)

    row = page_tables(app)[-2].set_index("Round").loc["21"]
    assert row["Picked"] == "NOR, qualified P1"
    assert row["Winner"] == "VER, qualified P12"
    assert any("**VER** qualified P12 and won." in text.value for text in app.markdown)
    assert not any("from the grid" in text.value for text in app.markdown)
    assert "Grid penalties aren't applied" in app.caption[-1].value


def test_only_drivers_who_took_the_start_have_a_finish():
    table = predictions.load_predictions().set_index(["Year", "Round", "Driver"])["Position"]

    assert np.isnan(table[2026, 1, "PIA"])
    assert np.isnan(table[2022, 2, "MSC"])
    # Also "Withdrew" in the results, but he retired after 48 laps.
    assert table[2019, 18, "NOR"] == 20


def test_the_review_names_the_drivers_it_leaves_out():
    app = open_review(2026, 1)

    finished = page_tables(app)[-1]
    assert "Oscar Piastri" not in finished["Driver"].tolist()
    notes = " ".join(caption.value for caption in app.caption)
    assert "Didn't start: Oscar Piastri and Nico Hülkenberg." in notes
    assert "no prediction: Carlos Sainz (P15) and Lance Stroll (P17)." in notes


def test_badges_use_the_colour_of_the_team_raced_for():
    # Bearman stood in at Ferrari, then raced for Haas.
    finished = page_tables(open_review(2024, 2))[-1].set_index("Driver")["Team"]

    svg = b64decode(finished["Oliver Bearman"].split(",")[1]).decode()
    assert "#e80020" in svg
    assert finished["Oliver Bearman"] == finished["Charles Leclerc"]
