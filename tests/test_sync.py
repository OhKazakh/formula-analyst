import fastf1
import pandas as pd
import pytest

from src import ideal_lap, model, race_model, races, seasons, sync, team_logos

WEEKEND = ["Practice 1", "Practice 2", "Practice 3", "Qualifying", races.RACE]
# Hours from now: practice and qualifying are done, the race starts in two hours.
HOURS = [-50, -46, -26, -22, 2]


def weekend(event: str, days_ahead: int) -> dict:
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    row = {"RoundNumber": 0, "EventName": event, "Country": "", "EventDate": now}
    for number, (session, hours) in enumerate(zip(WEEKEND, HOURS, strict=True), start=1):
        row[f"Session{number}"] = session
        row[f"Session{number}DateUtc"] = now + pd.Timedelta(days=days_ahead, hours=hours)
    return row


def test_qualifying_is_synced_before_the_race_starts(monkeypatch):
    schedule = pd.DataFrame([weekend("Qatar Grand Prix", 0), weekend("Abu Dhabi Grand Prix", 7)])
    monkeypatch.setattr(races, "event_schedule", lambda year: schedule)
    monkeypatch.setattr(
        races, "saved_sessions", lambda: pd.DataFrame(columns=races.SESSION_COLUMNS)
    )
    saved = []

    def save(race):
        saved.append(race)
        return races.DATA_DIR

    monkeypatch.setattr(races, "save_race", save)

    failures = sync.sync_sessions(2026, None, force=False, load=lambda *session: session)

    assert failures == 0
    assert saved == [(2026, "Qatar Grand Prix", session) for session in WEEKEND[:4]]


@pytest.mark.parametrize(("late_position", "rebuilds"), [(1, False), (2, True)])
def test_predictions_are_retrained_when_only_the_results_change(
    monkeypatch, late_position, rebuilds
):
    def season(position):
        results = pd.DataFrame({"Team": ["McLaren"], "Position": [position]})
        return seasons.Season(2026, pd.DataFrame(), results)

    # What's on disk before the run, and what the results service answers now.
    disk = [season(1)]
    built = []
    nothing_saved = pd.DataFrame(columns=races.SESSION_COLUMNS)
    monkeypatch.setattr(races, "enable_cache", lambda: None)
    monkeypatch.setattr(fastf1.Cache, "set_disabled", lambda: None)
    monkeypatch.setattr(races, "saved_races", lambda: nothing_saved)
    monkeypatch.setattr(races, "saved_sessions", lambda: nothing_saved)
    monkeypatch.setattr(seasons, "saved_seasons", lambda: [2026])
    monkeypatch.setattr(seasons, "load_season", lambda year: disk[-1])
    monkeypatch.setattr(seasons, "fetch_season", lambda year, saved: season(late_position))
    monkeypatch.setattr(seasons, "save_season", lambda new: disk.append(new) or races.DATA_DIR)
    monkeypatch.setattr(team_logos, "fetch_logos", lambda year, names: [])
    monkeypatch.setattr(sync, "sync_races", lambda *args: 0)
    monkeypatch.setattr(race_model, "build", lambda: built.append("race") or races.DATA_DIR)
    monkeypatch.setattr(ideal_lap, "build", lambda: built.append("lap") or races.DATA_DIR)

    assert sync.main(["2026"]) == 0

    assert built == (["race"] if rebuilds else [])


def test_a_refresh_keeps_the_saved_session_when_the_download_is_thinner(monkeypatch):
    def race(times):
        empty = pd.DataFrame()
        return races.Race(
            year=2026,
            round_number=1,
            event="Test Grand Prix",
            total_laps=2,
            order=[],
            laps=pd.DataFrame({"LapTimeSeconds": times, "Compound": ["SOFT", "SOFT"]}),
            telemetry=pd.DataFrame({"Driver": []}),
            corners=empty,
            driver_styles={},
            compound_colors={},
        )

    saved = pd.DataFrame(
        [[2026, 1, "Test Grand Prix", races.RACE, "path"]], columns=races.SESSION_COLUMNS
    )
    monkeypatch.setattr(races, "saved_sessions", lambda: saved)
    monkeypatch.setattr(races, "read_race", lambda path: race([90.0, 91.0]))

    thinner = sync.keep_fuller(lambda *args: race([90.0, None]))
    with pytest.raises(races.RaceDataUnavailable, match="lap times"):
        thinner(2026, "Test Grand Prix")

    fuller = race([90.0, 91.5])
    assert sync.keep_fuller(lambda *args: fuller)(2026, "Test Grand Prix") is fuller


@pytest.mark.parametrize(
    ("events_saved", "expected"),
    [(["First Grand Prix", "Last Grand Prix"], (["Last Grand Prix"], True)), ([], (None, False))],
)
def test_refresh_downloads_only_the_latest_saved_weekend(monkeypatch, events_saved, expected):
    saved = pd.DataFrame({"Year": [2026] * len(events_saved), "EventName": events_saved})
    asked = []
    monkeypatch.setattr(races, "enable_cache", lambda: None)
    monkeypatch.setattr(fastf1.Cache, "set_disabled", lambda: None)
    monkeypatch.setattr(races, "saved_races", lambda: saved)
    monkeypatch.setattr(races, "saved_sessions", lambda: saved)
    monkeypatch.setattr(
        sync, "sync_races", lambda year, names, force, *rest: asked.append((names, force)) or 0
    )
    monkeypatch.setattr(sync, "sync_sessions", lambda *args: 0)
    monkeypatch.setattr(seasons, "saved_seasons", lambda: [])
    season = seasons.Season(2026, pd.DataFrame(), pd.DataFrame({"Team": []}))
    monkeypatch.setattr(seasons, "fetch_season", lambda year, previous: season)
    monkeypatch.setattr(seasons, "save_season", lambda new: races.DATA_DIR)
    monkeypatch.setattr(team_logos, "fetch_logos", lambda year, names: [])
    for module in (model, race_model, ideal_lap):
        monkeypatch.setattr(module, "build", lambda: races.DATA_DIR)

    assert sync.main(["2026", "--refresh"]) == 0

    assert asked == [expected]
