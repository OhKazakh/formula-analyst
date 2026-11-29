import pandas as pd

from src import races, sync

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
