import pandas as pd

from src import driver, teammates


def test_the_record_is_seen_from_either_side():
    row = ["T", "AAA", "BBB", 3, 2, 1, 3, 0, 40.0, 10.0, -0.2]
    table = pd.DataFrame([row], columns=teammates.HEAD_TO_HEAD_COLUMNS)

    mine = driver.against_teammates(table, "BBB").iloc[0]

    assert (mine["Driver"], mine["Teammate"]) == ("BBB", "AAA")
    assert (mine["QualiAhead"], mine["QualiBehind"], mine["RaceAhead"]) == (1, 2, 0)
    assert (mine["Points"], mine["Gap"]) == (10.0, 0.2)
    assert driver.against_teammates(table, "AAA").iloc[0]["Gap"] == -0.2


def test_totals_and_best_races_count_classified_grands_prix_only():
    results = pd.DataFrame(
        {
            "Round": [1, 1, 2, 3, 4],
            "Session": ["Race", "Sprint", "Race", "Race", "Race"],
            "Driver": "AAA",
            "Position": [3, 1, 1, 2, 1],
            "Classified": [True, True, True, False, True],
            "Points": [15.0, 8.0, 25.0, 0.0, 25.0],
        }
    )

    assert driver.totals(results, "AAA", 3) == {"wins": 1, "podiums": 2}
    assert driver.best_races(results, "AAA", 3)["Round"].tolist() == [2, 1]


def test_finishes_tell_a_retirement_from_a_round_sat_out():
    results = pd.DataFrame(
        {
            "Round": [1, 1, 2, 3, 4],
            "Session": ["Race", "Sprint", "Race", "Race", "Race"],
            "Driver": ["AAA", "AAA", "AAA", "BBB", "AAA"],
            "Position": [3, 1, 18, 1, 1],
            "Classified": [True, True, False, True, True],
        }
    )

    places = driver.finishes(results, "AAA", 3)

    assert places.index.tolist() == [1, 2, 3]
    assert places.fillna(-1).tolist() == [3, 0, -1]
