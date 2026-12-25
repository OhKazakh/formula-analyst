import pandas as pd

from src import watch


def laps(orders, pits=(), status="1"):
    rows = []
    for lap, order in enumerate(orders, start=1):
        for place, driver in enumerate(order):
            rows.append(
                {
                    "Driver": driver,
                    "LapNumber": lap,
                    "Time": pd.Timedelta(seconds=90 * lap + place),
                    "TrackStatus": status,
                    "PitInTime": pd.Timedelta(seconds=1) if (lap, driver) in pits else pd.NaT,
                    "PitOutTime": pd.NaT,
                }
            )
    return pd.DataFrame(rows)


def test_counts_passes_and_lead_changes_after_lap_one():
    stats = watch.race_stats(laps(["AB", "BA", "AB"]), 3)
    assert (stats["Overtakes"], stats["LeadChanges"], stats["Gap"]) == (2, 2, 1.0)


def test_pit_stops_and_neutralised_laps_are_not_passes():
    pitted = watch.race_stats(laps(["AB", "BA"], pits={(2, "A")}), 2)
    assert (pitted["Overtakes"], pitted["LeadChanges"]) == (0, 0)
    caution = watch.race_stats(laps(["AB", "BA"], status="4"), 2)
    assert caution["Overtakes"] == 0
    assert pd.isna(caution["Gap"])


def test_rank_puts_the_busier_race_first_and_says_why():
    stats = pd.DataFrame(
        {"Overtakes": [1, 40], "LeadChanges": [0, 3], "Gap": [float("nan"), 0.5]}
    )
    ranked = watch.rank(stats)
    assert ranked.index.tolist() == [1, 0]
    assert ranked["Why"].tolist() == [
        "Lots of overtaking, many lead changes, close finish",
        "A quieter race",
    ]
