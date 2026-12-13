import pandas as pd

from src import countdown, seasons

NOW = pd.Timestamp("2027-01-10 12:00")


def season(year: int, winners: dict[str, str], date: str = "2026-01-01") -> seasons.Season:
    schedule = pd.DataFrame(
        {
            "Round": range(1, len(winners) + 1),
            "EventName": [f"{location} Grand Prix" for location in winners],
            "Location": list(winners),
            "Date": pd.Timestamp(date),
        }
    )
    results = pd.DataFrame(
        {
            "Round": range(1, len(winners) + 1),
            "Session": "Race",
            "Position": 1,
            "Name": list(winners.values()),
        }
    )
    return seasons.Season(year, schedule, results)


def test_only_a_season_yet_to_start_has_an_opener():
    ahead = season(2027, {"Melbourne": ""}, "2027-03-07 04:00")
    assert countdown.upcoming_opener(ahead, NOW)["EventName"] == "Melbourne Grand Prix"
    assert countdown.upcoming_opener(season(2026, {"Melbourne": "A"}), NOW) is None


def test_last_winner_skips_seasons_that_did_not_visit():
    earlier = [season(2026, {"Lusail": "A"}), season(2025, {"Melbourne": "B"})]
    assert countdown.last_winner(earlier, "Melbourne") == (2025, "B")
    assert countdown.last_winner(earlier, "Madrid") is None


def test_countdown_text():
    opener = countdown.upcoming_opener(season(2027, {"Melbourne": ""}, "2027-03-07 04:00"), NOW)
    assert countdown.countdown_text(opener, (2026, "George Russell"), NOW) == (
        "Next season starts with the **Melbourne Grand Prix** in Melbourne on 7 March 2027, "
        "in 56 days. George Russell won the last race there, in 2026."
    )
    assert countdown.countdown_text(opener, None, opener["Date"]).endswith("2027, today.")
