import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import (
    analysis,
    degradation,
    ideal_lap,
    predictions,
    races,
    seasons,
    teammates,
    trivia,
    what_if,
)


# Stats every data file, too slow to repeat on each click.
@st.cache_data(ttl="1m", show_spinner=False)
def bundle_version() -> str:
    return races.bundle_version()


@st.cache_data(show_spinner=False)
def bundled_sessions(bundle_version: str) -> pd.DataFrame:
    return races.saved_sessions()


@st.cache_data(show_spinner=False, max_entries=16)
def race(year: int, event: str, session: str, bundle_version: str) -> races.Race:
    return races.load_race(year, event, session)


@st.cache_data(show_spinner=False, max_entries=8)
def replay_data(
    year: int, event: str, session: str, bundle_version: str, _race: races.Race
) -> dict:
    traces = (_race.trace(driver) for driver in _race.drivers)
    reference = next((trace for trace in traces if not trace.empty), _race.telemetry)
    return analysis.replay_data(
        _race.laps,
        _race.track,
        _race.map_corners,
        _race.drivers,
        _race.driver_styles,
        analysis.lap_profile(reference),
        _race.total_laps,
        starting_grid(_race, bundle_version),
        _race.messages,
        _race.radio,
    )


def starting_grid(race: races.Race, bundle_version: str) -> list[str]:
    if race.year not in seasons.saved_seasons() or race.session not in races.RACES:
        return []
    results = season(race.year, bundle_version).results
    start = results[(results["Round"] == race.round_number) & (results["Session"] == race.session)]
    # Grid 0 is a pit-lane start, behind everyone.
    return start.sort_values("Grid", key=lambda grid: grid.replace(0, 99))["Driver"].tolist()


@st.cache_data(show_spinner=False)
def bundled_seasons(bundle_version: str) -> list[int]:
    return seasons.saved_seasons()


# Room for every bundled season, as comparing and counting down read several.
@st.cache_data(show_spinner=False, max_entries=16)
def season(year: int, bundle_version: str) -> seasons.Season:
    return seasons.load_season(year)


@st.cache_data(show_spinner=False, max_entries=8)
def season_qualifying(year: int, bundle_version: str) -> pd.DataFrame:
    return teammates.season_qualifying(year)


@st.cache_data(show_spinner=False, max_entries=16)
def what_if_inputs(
    year: int, event: str, session: str, bundle_version: str, _race: races.Race
) -> tuple[str | None, dict[str, list[what_if.Stop]], what_if.Model | None]:
    """Why the race gets no what-if, or each driver's stops that can move and the fitted model."""
    if reason := what_if.refusal(_race):
        return reason, {}, None
    movable = {driver: what_if.movable_stops(_race.laps, driver) for driver in _race.drivers}
    return None, movable, what_if.fit(what_if.clean_laps(_race.laps))


@st.cache_data(show_spinner=False)
def tyre_curves(bundle_version: str) -> pd.DataFrame:
    return degradation.load_curves()


@st.cache_data(show_spinner=False)
def tyre_metrics(bundle_version: str) -> dict | None:
    return degradation.load_metrics()


@st.cache_data(show_spinner=False)
def race_predictions(bundle_version: str) -> pd.DataFrame:
    return predictions.load_predictions()


@st.cache_data(show_spinner=False)
def win_chances(bundle_version: str) -> pd.DataFrame:
    return predictions.load_win_chances()


@st.cache_data(show_spinner=False)
def prediction_metrics(bundle_version: str) -> dict:
    return predictions.load_metrics()


@st.cache_data(show_spinner=False)
def computer_levels(bundle_version: str) -> pd.DataFrame:
    return ideal_lap.saved_levels()


@st.cache_data(show_spinner=False, max_entries=16)
def computer_laps(
    year: int, event: str, session: str, bundle_version: str, _race: races.Race
) -> tuple[pd.Series, str]:
    """Each car's computer lap, or why there isn't one."""
    none = pd.Series(dtype=float)
    if ideal_lap.wet(_race.weather, _race.laps):
        return none, "it was wet, and the computer only drives in the dry"
    if _race.track.empty or _race.corners.empty:
        return none, "there's no track outline for this circuit yet"
    simulated = ideal_lap.simulated_laps(_race.laps, _race.telemetry, _race.track, _race.corners)
    if simulated.empty:
        return none, "the car data didn't line up with the track outline"
    length = races.lap_length(_race.telemetry)
    typical = float(simulated["Simulated"].median())
    level = ideal_lap.track_level(computer_levels(bundle_version), event, year, length, typical)
    if level is None:
        return none, "the simulation hasn't matched real laps at this circuit reliably enough"
    return ideal_lap.computer_laps(simulated, level), ""


@st.cache_data(show_spinner=False, max_entries=32)
def venue_facts(year: int, event: str, bundle_version: str) -> list[str]:
    loaded = [seasons.load_season(season) for season in seasons.saved_seasons()]
    results = pd.concat([s.results.assign(Year=s.year) for s in loaded], ignore_index=True)
    schedule = pd.concat([s.schedule.assign(Year=s.year) for s in loaded], ignore_index=True)
    return trivia.venue_facts(results, schedule, year, event) + trivia.season_facts(
        results, schedule, year
    )


def show(figure: go.Figure) -> None:
    st.plotly_chart(figure, config={"displayModeBar": False})
