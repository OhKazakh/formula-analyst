import json

import pandas as pd
import pytest

from src import changes, testing
from views import testing_page


def stint(driver, team, times):
    return pd.DataFrame(
        {
            "Driver": driver,
            "Team": team,
            "LapNumber": range(1, len(times) + 1),
            "LapTimeSeconds": times,
            "Stint": 1.0,
            "PitInTime": pd.NaT,
            "PitOutTime": pd.NaT,
            "TrackStatus": "1",
        }
    )


def test_laps_add_up_over_a_teams_drivers_and_pace_comes_from_long_runs():
    laps = pd.concat(
        [
            stint("NOR", "McLaren", [95.0, 95.2, 95.4, 95.6, 95.8]),
            stint("PIA", "McLaren", [96.0, 96.0, 96.0]),
            stint("ALO", "Aston Martin", [97.0, 99.0]),
        ]
    )

    teams = {t["team"]: t for t in testing.summarise(laps, {"McLaren": "#f47600"})}

    assert teams["McLaren"] == {
        "team": "McLaren",
        "color": "#f47600",
        "laps": 8,
        "pace": 95.4,
        "long_run_laps": 5,
    }
    assert teams["Aston Martin"]["laps"] == 2
    assert teams["Aston Martin"]["pace"] is None


def fake_openf1(path, **params):
    if path == "meetings":
        return pd.DataFrame(
            {"meeting_key": [1, 2], "meeting_name": ["Pre-Season Testing", "Bahrain Grand Prix"]}
        )
    assert path == "sessions" and params == {"meeting_key": 1}
    return pd.DataFrame(
        {
            "session_key": [11, 12],
            "session_name": ["Day 1", "Day 2"],
            "date_start": ["2027-02-24T04:00:00+00:00", "2027-02-25T04:00:00+00:00"],
            "date_end": ["2027-02-24T12:00:00+00:00", "2027-02-25T12:00:00+00:00"],
            "is_cancelled": False,
        }
    )


@pytest.fixture
def downloads(monkeypatch):
    laps = {"count": 100, "days": []}

    def load_day(session, fetch):
        laps["days"].append(session["session_name"])
        return [
            {
                "team": "McLaren",
                "color": None,
                "laps": laps["count"],
                "pace": None,
                "long_run_laps": 0,
            }
        ]

    monkeypatch.setattr(testing, "load_day", load_day)
    return laps


def sync(root, now):
    return testing.sync([2027], root=root, fetch=fake_openf1, now=pd.Timestamp(now, tz="UTC"))


def test_only_days_that_have_ended_are_downloaded(tmp_path, downloads):
    assert sync(tmp_path, "2027-02-24 18:00") == 0

    assert downloads["days"] == ["Day 1"]
    assert testing.saved_days(tmp_path)["Day"].tolist() == ["Day 1"]


def test_a_recent_day_is_refreshed_but_never_with_fewer_laps(tmp_path, downloads):
    sync(tmp_path, "2027-02-24 18:00")
    path = tmp_path / "testing" / "2027" / "11.json"

    downloads["count"] = 60
    sync(tmp_path, "2027-02-24 20:00")
    assert json.loads(path.read_text())["teams"][0]["laps"] == 100

    downloads["count"] = 130
    sync(tmp_path, "2027-02-24 22:00")
    assert json.loads(path.read_text())["teams"][0]["laps"] == 130


def test_a_settled_day_is_left_alone(tmp_path, downloads):
    sync(tmp_path, "2027-03-10")
    downloads["days"].clear()

    sync(tmp_path, "2027-03-11")

    assert downloads["days"] == []


def test_a_day_openf1_cannot_serve_is_reported_and_the_rest_still_save(tmp_path, monkeypatch):
    def load_day(session, fetch):
        if session["session_name"] == "Day 1":
            raise ValueError("not published")
        return []

    monkeypatch.setattr(testing, "load_day", load_day)

    assert sync(tmp_path, "2027-03-10") == 1
    assert [p.name for p in (tmp_path / "testing" / "2027").iterdir()] == ["12.json"]


def test_the_page_puts_days_in_date_order_and_labels_the_test():
    test = pd.DataFrame(
        {
            "Day": ["Day 2", "Day 1"],
            "Date": pd.to_datetime(["2027-02-25", "2027-02-24"]),
            "Team": "McLaren",
            "Laps": [120, 100],
        }
    )

    assert testing_page.by_day(test, "Laps").columns.tolist() == ["Day 1", "Day 2"]
    assert testing_page.label(test) == "24–25 February 2027"


def test_the_update_commit_names_testing_data(tmp_path):
    path = tmp_path / "data" / "testing" / "2027" / "11.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")

    assert changes.describe([path]) == "Add 2027 preseason testing data"
