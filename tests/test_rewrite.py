import pandas as pd
import pytest

from src import championship, rewrite, seasons
from src.rewrite import Change
from views import rewrite_tab

SYSTEM_1991 = "1991 to 2002: 10, 6, 4 down to sixth"


def session(number, order, points, kind="Race"):
    return pd.DataFrame(
        {
            "Round": number,
            "Session": kind,
            "Driver": list(order),
            "Name": list(order),
            "Team": "T",
            "Position": range(1, len(order) + 1),
            "Classified": True,
            "Points": [float(p) for p in points],
        }
    )


def points(results):
    return dict(zip(results["Driver"], results["Points"], strict=True))


def test_taking_a_driver_out_moves_others_up_and_keeps_the_fastest_lap():
    results = session(1, "ABC", [25, 19, 15])  # B set the fastest lap
    assert points(rewrite.rewrite(results, 2023, [Change(1, "Race", "A")])) == {"B": 26, "C": 18}


def test_swap_and_sprint_points():
    results = session(1, "ABC", [8, 7, 6], "Sprint")
    swapped = rewrite.rewrite(results, 2023, [Change(1, "Sprint", "A", "C")])
    assert points(swapped) == {"A": 6, "B": 7, "C": 8}
    assert points(rewrite.rewrite(results, 2023, system=SYSTEM_1991)) == {"A": 0, "B": 0, "C": 0}


def test_half_points_stay_half():
    results = session(1, "ABC", [12.5, 9, 7.5])
    swapped = rewrite.rewrite(results, 2021, [Change(1, "Race", "A", "B")])
    assert points(swapped) == {"A": 9, "B": 12.5, "C": 7.5}
    assert points(rewrite.rewrite(results, 2021, system=SYSTEM_1991)) == {"A": 5, "B": 3, "C": 2}


def test_a_tie_goes_to_more_wins():
    results = pd.concat(
        [session(1, "AB", [10, 6]), session(2, "BC", [10, 6]), session(3, "CA", [10, 6])]
    )
    changed = rewrite.rewrite(results, 2002, [Change(3, "Race", "C")], SYSTEM_1991)
    table = championship.standings(changed, 3)
    assert table["Driver"].tolist()[:2] == ["A", "B"]


@pytest.mark.parametrize("year", seasons.saved_seasons())
def test_rescoring_every_real_session_gives_the_real_points(year):
    results = seasons.load_season(year).results
    changes = [
        Change(number, kind, "nobody")
        for number, kind in set(zip(results["Round"], results["Session"], strict=True))
    ]
    again = rewrite.rewrite(results, year, changes)
    keys = ["Round", "Session", "Driver"]
    pd.testing.assert_series_equal(
        again.set_index(keys)["Points"].sort_index(), results.set_index(keys)["Points"].sort_index()
    )
    pd.testing.assert_frame_equal(
        championship.standings(rewrite.rewrite(results, year), 99),
        championship.standings(results, 99),
    )


def test_the_rewritten_table_says_who_moved_from_where():
    results = session(1, "ABC", [25, 18, 15])
    real = championship.standings(results, 1)
    changed = rewrite.rewrite(results, 2023, [Change(1, "Race", "A", "C")])
    rows = rewrite_tab.standings_rows(real, championship.standings(changed, 1), {})
    assert [(row["code"], row["moved"]) for row in rows] == [
        ("C", "▲ was P3"),
        ("B", "="),
        ("A", "▼ was P1"),
    ]
