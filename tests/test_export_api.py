import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import export_api
from src import degradation, predictions, seasons, strategy

NOW = pd.Timestamp("2026-03-10")
METRICS = {"model": {}, "qualifying": {}, "folds": 5, "races": 100}


def read(path):
    return json.loads(path.read_text())


@pytest.fixture
def saved(monkeypatch):
    """A season with one round raced and one to come, predicted but without a finish."""
    schedule = pd.DataFrame(
        {
            "Round": [1, 2],
            "EventName": ["First Grand Prix", "Second Grand Prix"],
            "Country": ["A", "B"],
            "Sprint": [False, False],
            "Date": pd.to_datetime(["2026-03-08 04:00", "2026-03-15 07:00"]),
        }
    )
    results = pd.DataFrame(
        {
            "Round": 1,
            "Session": "Race",
            "Driver": ["NOR", "VER"],
            "Name": ["Lando Norris", "Max Verstappen"],
            "Team": ["McLaren", "Red Bull"],
            "Position": [1, 2],
            "Classified": True,
            "Points": [25.0, 18.0],
            "Grid": [1, 2],
            "Status": "Finished",
        }
    )
    table = pd.DataFrame(
        [
            (2026, 1, "NOR", "McLaren", 1.0, 1, 1.0),
            (2026, 1, "VER", "Red Bull", 2.0, 2, 2.0),
            (2026, 2, "NEW", "Audi", np.nan, 2, np.nan),
            (2026, 2, "VER", "Red Bull", 1.0, 1, np.nan),
        ],
        columns=predictions.PREDICTION_COLUMNS,
    )
    monkeypatch.setattr(seasons, "saved_seasons", lambda root: [2026])
    monkeypatch.setattr(
        seasons, "load_season", lambda year, root: seasons.Season(2026, schedule, results)
    )
    monkeypatch.setattr(predictions, "load_predictions", lambda root: table)
    monkeypatch.setattr(predictions, "load_metrics", lambda root: METRICS)


def test_export_flags_what_each_round_has(saved, tmp_path):
    assert export_api.export(tmp_path / "data", tmp_path / "v1", NOW) == 4

    index = read(tmp_path / "v1" / "index.json")
    assert index["schema_version"] == export_api.SCHEMA_VERSION
    assert index["next"] == {"year": 2026, "round": 2}
    first, second = index["seasons"][0]["rounds"]
    assert first["raced"] and not second["raced"]
    assert second["prediction"] and not second["tyres"] and not second["strategy"]
    assert not (tmp_path / "v1" / "2026" / "2" / "tyres.json").exists()

    upcoming = read(tmp_path / "v1" / "2026" / "2" / "prediction.json")
    assert [row["driver"] for row in upcoming["order"]] == ["VER", "NEW"]
    assert upcoming["order"][1] | {"team": ""} == {
        "predicted": 2,
        "driver": "NEW",
        "name": "NEW",
        "team": "",
        "qualified": None,
        "finished": None,
    }
    assert upcoming["season_record"]["winners_called"] == 1

    title = read(tmp_path / "v1" / "2026" / "title.json")
    assert title["decided"] is False
    assert title["contenders"][1]["must_outscore_leader_by"] is not None


def test_no_next_race_once_the_season_is_over(saved, tmp_path):
    export_api.export(tmp_path, tmp_path / "v1", pd.Timestamp("2026-12-23"))
    assert read(tmp_path / "v1" / "index.json")["next"] is None


def test_stint_loss_adds_up_the_laps_and_skips_tyres_past_their_range():
    ages = [degradation.FRESH_TYRE_AGE + lap for lap in range(4)]
    curves = pd.DataFrame(
        {
            "Compound": ["SOFT"] * 3 + ["HARD"] * 4,
            "TyreLife": ages[:3] + ages,
            "Predicted": [0.0, 0.2, 0.4, 0.0, 0.1, 0.2, 0.3],
        }
    )
    assert export_api.stint_loss(curves, 3) == {"HARD": {"last_lap": 0.3, "stint_total": 0.6}}


def test_no_strategies_without_two_dry_compounds(monkeypatch):
    monkeypatch.setattr(strategy, "compound_offsets", lambda *args: {"SOFT": 0.0})
    monkeypatch.setattr(strategy, "pit_stops", lambda laps: laps)
    monkeypatch.setattr(strategy, "pit_loss", lambda stops: 22.0)
    race = SimpleNamespace(laps=pd.DataFrame(), total_laps=50)
    assert export_api.strategies(race, pd.DataFrame(), {}, {}) is None
