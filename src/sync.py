from __future__ import annotations

import argparse
import gc
from datetime import date

import fastf1
import pandas as pd
from fastf1.exceptions import ErgastError, RateLimitExceededError

from src import ideal_lap, model, openf1, predictions, race_model, race_sim, races, seasons


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.sync",
        description="Download races and championship results and save them to the bundle.",
    )
    parser.add_argument(
        "year", type=int, nargs="?", default=date.today().year, help="Defaults to this season."
    )
    parser.add_argument(
        "--event",
        action="append",
        help="Grand Prix to save, e.g. 'Monza'. Repeatable. Defaults to every completed race.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite races already saved.")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Download the latest saved weekend again, to pick up what was published or "
        "corrected since.",
    )
    parser.add_argument(
        "--sessions",
        action="store_true",
        help="Also download practice, qualifying and sprint sessions.",
    )
    return parser.parse_args(argv)


def find_events(year: int, names: list[str]) -> list[str]:
    return [
        fastf1.get_event(year, name, backend=races.SCHEDULE_BACKEND)["EventName"] for name in names
    ]


def _filled(race: races.Race) -> pd.Series:
    return pd.Series(
        {
            "lap times": race.laps["LapTimeSeconds"].count(),
            "tyres": race.laps["Compound"].count(),
            "weather": len(race.weather),
            "messages": len(race.messages),
            "radio": len(race.radio),
            "telemetry": race.telemetry["Driver"].nunique(),
            "track": len(race.track),
        }
    )


# A refresh runs unattended, so it mustn't swap saved data for a thinner download.
def keep_fuller(load):
    def checked(year: int, event: str, session: str = races.RACE) -> races.Race:
        new = load(year, event, session)
        saved = races.saved_sessions()
        same = (saved["Year"] == year) & (saved["EventName"] == event)
        for path in saved.loc[same & (saved["Session"] == session), "Path"]:
            less = _filled(new) < _filled(races.read_race(path))
            if less.any():
                missing = ", ".join(less[less].index)
                raise races.RaceDataUnavailable(f"the new download has fewer {missing}")
        return new

    return checked


def sync_races(
    year: int,
    names: list[str] | None,
    force: bool,
    load=openf1.load_session,
) -> int:
    events = find_events(year, names) if names else races.race_calendar(year)["EventName"].tolist()

    saved = races.saved_races()
    already_saved = set(saved.loc[saved["Year"] == year, "EventName"])

    failures = 0
    for event in events:
        if event in already_saved and not force:
            print(f"skip   {year} {event}")
            continue
        try:
            path = races.save_race(load(year, event))
        except (RateLimitExceededError, ErgastError):
            raise
        except Exception as exc:
            failures += 1
            print(f"failed {year} {event}: {exc}")
            continue
        print(f"saved  {path.relative_to(races.ROOT)}", flush=True)
        gc.collect()
    return failures


def weekend_sessions(schedule: pd.DataFrame, event: str) -> list[str]:
    weekend = schedule[schedule["EventName"] == event].iloc[0]
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    return [
        weekend[f"Session{number}"]
        for number in range(1, 6)
        if weekend[f"Session{number}"] in races.SESSIONS
        and weekend[f"Session{number}"] != races.RACE
        and weekend[f"Session{number}DateUtc"] < now
    ]


def sync_sessions(
    year: int,
    names: list[str] | None,
    force: bool,
    load=openf1.load_session,
) -> int:
    schedule = races.event_schedule(year)
    # Not race_calendar: it waits for the race to start, which is too late for the forecast.
    events = find_events(year, names) if names else schedule["EventName"].tolist()
    saved = races.saved_sessions()
    saved = saved[saved["Year"] == year]
    already_saved = set(zip(saved["EventName"], saved["Session"], strict=True))

    failures = 0
    for event in events:
        for session in weekend_sessions(schedule, event):
            if (event, session) in already_saved and not force:
                continue
            try:
                path = races.save_race(load(year, event, session))
            except (RateLimitExceededError, ErgastError):
                raise
            except Exception as exc:
                failures += 1
                print(f"failed {year} {event} {session}: {exc}")
                continue
            print(f"saved  {path.relative_to(races.ROOT)}", flush=True)
            gc.collect()
    return failures


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    fastf1.set_log_level("ERROR")
    races.enable_cache()
    fastf1.Cache.set_disabled()

    load = openf1.load_session
    if args.refresh:
        saved_now = races.saved_sessions()
        latest = saved_now.loc[saved_now["Year"] == args.year, "EventName"]
        # Before a season's first weekend there's nothing to refresh, and an empty list
        # would mean every event.
        if not latest.empty:
            args.event, args.force, args.sessions = [latest.iloc[-1]], True, True
            load = keep_fuller(load)
    races_before = len(races.saved_races())
    sessions_before = len(races.saved_sessions())
    try:
        failures = sync_races(args.year, args.event, args.force, load)
        if args.sessions:
            failures += sync_sessions(args.year, args.event, args.force, load)
        saved = seasons.load_season(args.year) if args.year in seasons.saved_seasons() else None
        season = seasons.fetch_season(
            args.year, saved.team_standings if saved is not None else None
        )
        path = seasons.save_season(season)
    except (RateLimitExceededError, ErgastError) as exc:
        print(f"stopped: {exc}. Run the same command again later to continue.")
        return 1
    print(f"saved  {path.relative_to(races.ROOT)} championship results", flush=True)
    # Results can arrive, or change with a penalty, runs after the session itself was saved.
    rescored = saved is None or not saved.results.equals(seasons.load_season(args.year).results)
    # The model only learns from races, so it's retrained when one was added or replaced.
    replaced = args.force or len(races.saved_races()) != races_before
    if replaced:
        path = model.build()
        print(f"saved  {path.relative_to(races.ROOT)} tyre model", flush=True)
    # Race predictions also use qualifying and practice, so a new session is enough.
    added = replaced or len(races.saved_sessions()) != sessions_before
    if added or rescored:
        path = race_model.build()
        print(f"saved  {path.relative_to(races.ROOT)} race predictions", flush=True)
    if added:
        path = ideal_lap.build()
        print(f"saved  {path.relative_to(races.ROOT)} computer lap tuning", flush=True)
    # Last, as it is the slowest. The first file takes too long for the scheduled job, so that one
    # is made by hand with `python -m src.race_sim`.
    if (added or rescored) and predictions.win_chances_path().exists():
        path = race_sim.build()
        print(f"saved  {path.relative_to(races.ROOT)} win chances", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
