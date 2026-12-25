import pandas as pd
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from src import analysis, races, seasons, sessions
from src.charts import FALLBACK_COLOR
from views import data, hero, summary_image
from views.conditions_tab import conditions_tab
from views.links import requested, requested_int
from views.loading import loading
from views.long_runs_tab import long_runs_tab
from views.overview_tab import overview_tab
from views.pace_tab import pace_tab, practice_pace_tab
from views.replay_tab import linked_race, replay_tab
from views.results_tab import practice_tab, qualifying_tab
from views.ruler import pick_round, pick_season, round_stops
from views.sectors_tab import sectors_tab
from views.state import (
    initial,
    keep_widget_state,
    pick_favourite,
    remember,
    remember_tab,
    remembered_round,
    remembered_season,
    remembered_tab,
)
from views.strategy_tab import strategy_tab
from views.telemetry_tab import telemetry_tab
from views.text import plural
from views.timing_tab import timing_tab

TABS = {
    "race": ["Overview", "Timing", "Replay", "Pace", "Strategy", "Telemetry"],
    "qualifying": ["Results", "Sectors", "Telemetry", "Conditions"],
    "practice": ["Results", "Long runs", "Pace", "Sectors", "Conditions"],
}
SESSION_CHOICE = "session_choice"
EVENT_CHOICE = "event_choice"
RESULT_HIDDEN = "hidden"


# Links from Races worth watching ask for this, until the result is asked for.
def hiding_result() -> bool:
    return requested("result") == RESULT_HIDDEN


def show_result() -> None:
    st.session_state["requested:result"] = ""


# The app opens on the most recent race, not a weekend still under way.
def latest_race(year: int, bundled: pd.DataFrame, events: list[str]) -> str:
    season = bundled[(bundled["Year"] == year) & (bundled["Session"] == races.RACE)]
    raced = set(season["EventName"])
    return next((event for event in reversed(events) if event in raced), events[-1])


def bundled_season(year: int, bundle_version: str) -> seasons.Season | None:
    if year not in data.bundled_seasons(bundle_version):
        return None
    return data.season(year, bundle_version)


def session_kind(session: str) -> str:
    if session in races.RACES:
        return "race"
    return "qualifying" if session in races.QUALIFYING else "practice"


def event_sessions(year: int, event: str, bundle_version: str) -> list[str]:
    saved = data.bundled_sessions(bundle_version)
    names = saved.loc[(saved["Year"] == year) & (saved["EventName"] == event), "Session"]
    return races.weekend_order(names.tolist(), year) or [races.RACE]


# The choice carries over to the next Grand Prix when it has the same session.
def pick_session(row: DeltaGenerator, year: int, event: str, names: list[str]) -> str:
    def choose() -> int:
        wanted = st.session_state.get(SESSION_CHOICE)
        if wanted is None:
            wanted = {races.slugify(name): name for name in names}.get(requested("session"))
        fallback = races.RACE if races.RACE in names else names[-1]
        return names.index(wanted if wanted in names else fallback)

    key = f"session:{year}:{event}"
    choice = row.selectbox("Session", names, index=initial(key, choose), key=key, width=200)
    st.session_state[SESSION_CHOICE] = choice
    return choice


def controls(row: DeltaGenerator, bundle_version: str) -> tuple[int, str, str]:
    bundled = data.bundled_sessions(bundle_version)
    if bundled.empty:
        st.error("No race data is available.")
        st.stop()
    years = sorted(set(bundled["Year"]), reverse=True)

    def choose_year() -> int:
        wanted = remembered_season() or requested_int("season")
        if wanted in years:
            return years.index(wanted)
        # A new season's practice is saved before its first race.
        raced = set(bundled.loc[bundled["Session"] == races.RACE, "Year"])
        return next((index for index, year in enumerate(years) if year in raced), 0)

    with row:
        year = pick_season("race_season", years, choose_year)

    season = bundled[bundled["Year"] == year].drop_duplicates("EventName")
    events = season["EventName"].tolist()

    def choose_event() -> str:
        # The round picked on the championship page wins over the race open in another season,
        # and that over the link the visit started from.
        chosen = season.loc[season["Round"] == remembered_round(year), "EventName"]
        requested_event = {races.slugify(name): name for name in events}.get(requested("race"))
        wanted = [next(iter(chosen), None), st.session_state.get(EVENT_CHOICE), requested_event]
        return next(
            (event for event in wanted if event in events), latest_race(year, bundled, events)
        )

    stops = round_stops(season, bundled_season(year, bundle_version))
    if hiding_result():
        # The colours are the winning teams'.
        stops = [stop | {"color": FALLBACK_COLOR} for stop in stops]
    event = pick_round(f"race_ruler:{year}", "Grand Prix", stops, events, choose_event)
    st.session_state[EVENT_CHOICE] = event
    names = event_sessions(year, event, bundle_version)
    return year, event, pick_session(row, year, event, names)


def podium(race: races.Race, season: seasons.Season | None) -> list[tuple[str, str, str]]:
    people: dict[str, tuple[str, str]] = {}
    order = race.order[:3]
    if season is not None:
        results = season.results
        held = results[results["Round"] == race.round_number]
        people = {
            row.Driver: (row.Name, row.Team)
            for row in held[held["Session"] == races.RACE].itertuples()
        }
        # The session's saved order can predate a penalty; the results are fetched again.
        official = held[(held["Session"] == race.session) & held["Classified"]]
        if not official.empty:
            order = official.sort_values("Position")["Driver"].head(3).tolist()
    teams = race.laps.drop_duplicates("Driver", keep="last").set_index("Driver")["Team"]
    return [(driver, *people.get(driver, (driver, str(teams.get(driver, ""))))) for driver in order]


def count_fact(count: int, noun: str) -> hero.Fact:
    value, label = plural(count, noun).split(" ", 1)
    return value, label


def red_flag_fact(race: races.Race) -> hero.Fact:
    return ("Red flag", "in this session") if sessions.red_flags(race.laps) else ("0", "red flags")


def qualifying_facts(race: races.Race) -> list[hero.Fact]:
    results = sessions.qualifying_results(race.laps, race.order, race.session)
    facts = []
    if not results.empty and pd.notna(results["Best"].iloc[0]):
        best = analysis.format_seconds(results["Best"].iloc[0])
        facts.append((best, f"Pole, {results['Driver'].iloc[0]}"))
    deleted = int(race.laps["Deleted"].sum()) if "Deleted" in race.laps else 0
    if deleted:
        value, label = count_fact(deleted, "lap")
        facts.append((value, f"{label} deleted"))
    facts.append(red_flag_fact(race))
    return facts


def practice_facts(race: races.Race) -> list[hero.Fact]:
    results = sessions.practice_results(race.laps)
    facts = []
    if not results.empty:
        best = analysis.format_seconds(results["Best"].iloc[0])
        facts.append((best, f"Fastest, {results['Driver'].iloc[0]}"))
    value, label = count_fact(len(race.laps), "lap")
    facts.append((value, f"{label} run"))
    facts.append(red_flag_fact(race))
    return facts


def race_facts(summary: analysis.RaceSummary) -> list[hero.Fact]:
    facts = []
    if summary.fastest is not None:
        fastest = summary.fastest
        label = f"Fastest lap, {fastest.driver} on lap {fastest.lap}"
        facts.append((analysis.format_lap_time(fastest.time), label))
    facts.append(count_fact(summary.pit_stops, "pit stop"))
    if summary.red_flag:
        facts.append(("Red flag", "in this race"))
    if summary.safety_car_laps:
        value, label = count_fact(summary.safety_car_laps, "lap")
        facts.append((value, f"{label} under the safety car"))
    if summary.virtual_safety_car_laps:
        value, label = count_fact(summary.virtual_safety_car_laps, "lap")
        facts.append((value, f"{label} under the virtual safety car"))
    if not (summary.red_flag or summary.safety_car_laps or summary.virtual_safety_car_laps):
        facts.append(("0", "safety cars"))
    return facts


def header(
    race: races.Race, facts: list[hero.Fact], season: seasons.Season | None, hidden: bool
) -> None:
    details = [f"Round {race.round_number}"]
    if season is not None:
        details[0] += f" of {int(season.schedule['Round'].max())}"
    if race.session != races.RACE:
        details.insert(0, race.session)
    elif season is not None:
        when = season.schedule.loc[season.schedule["Round"] == race.round_number, "Date"]
        if not when.empty and pd.notna(when.iloc[0]):
            details.append(f"{when.iloc[0].day} {when.iloc[0]:%B %Y}")
    if race.session in races.RACES:
        details.append(plural(race.total_laps, "lap"))

    places, colors = [], []
    leaders = podium(race, season)
    if hidden:
        leaders, places, facts = [], ['<div class="name">Result hidden</div>'], []
    for position, (driver, name, team) in enumerate(leaders, start=1):
        color = race.driver_styles.get(driver, {}).get("color", FALLBACK_COLOR)
        colors.append(color)
        places.append(hero.place(f"P{position}", name, team, color, team))
    color = colors[0] if colors else FALLBACK_COLOR
    aside = "" if race.track.empty else hero.track_map(race.track, color)
    hero.show(f"{race.year} {race.event}", " · ".join(details), color, places, facts, aside)


def summary_button(
    race: races.Race, summary: analysis.RaceSummary, season: seasons.Season | None
) -> None:
    name = races.slugify(f"{race.year} {race.event} {race.session}")
    st.download_button(
        "Download summary image",
        data=lambda: summary_image.render(race, summary, season, podium(race, season)),
        file_name=f"{name}.png",
        mime="image/png",
        icon=":material/download:",
        on_click=st.toast,
        args=("Downloading the summary image",),
        kwargs={"icon": ":material/check:"},
    )


def requested_tab(labels: list[str]) -> str | None:
    return {label.lower(): label for label in labels}.get(requested("tab"))


def render() -> None:
    keep_widget_state()
    bundle_version = data.bundle_version()
    row = st.container(horizontal=True)
    year, event, session = controls(row, bundle_version)
    title = event if session == races.RACE else f"{event} {session.lower()}"

    with loading(
        f"Loading the {year} {title}",
        lambda: data.venue_facts(year, event, bundle_version),
    ):
        try:
            race = data.race(year, event, session, bundle_version)
        except races.RaceDataUnavailable as exc:
            st.title(f"{year} {title}")
            st.error(str(exc))
            st.button("Try again")
            st.stop()
        except Exception as exc:
            st.title(f"{year} {title}")
            st.error(f"Couldn't load this session: {exc}")
            st.button("Try again")
            st.stop()

    remember(year, race.round_number)
    hidden = hiding_result() and linked_race(race)
    # The drivers are in finishing order.
    favourite = pick_favourite(row, sorted(race.drivers) if hidden else race.drivers)
    season = bundled_season(year, bundle_version)
    kind = session_kind(session)
    summary = analysis.race_summary(race.laps, race.order[0] if race.order else "")
    if kind == "race":
        facts = race_facts(summary)
    else:
        facts = qualifying_facts(race) if kind == "qualifying" else practice_facts(race)
    header(race, facts, season, hidden)
    if hidden:
        st.button("Show result", icon=":material/visibility:", on_click=show_result)
    elif kind == "race":
        summary_button(race, summary, season)

    clean = analysis.representative_laps(race.laps)
    labels = TABS[kind]
    key = f"race_tab:{kind}"
    default = initial(
        key, lambda: remembered_tab(key, labels) or requested_tab(labels), context=tuple(labels)
    )
    tabs = st.tabs(labels, default=default, key=key, on_change="rerun")
    remember_tab(key, st.session_state.get(key, default or labels[0]))
    # The replay's link says where to start; read it before the address is rewritten without it.
    for name in ("lap", "follow", "ghost", "stop", "to"):
        requested(name)
    params = {"season": str(year), "race": races.slugify(event)}
    if session != races.RACE:
        params["session"] = races.slugify(session)
    params["tab"] = st.session_state.get(key, labels[0]).lower()
    if hidden:
        params["result"] = RESULT_HIDDEN
    st.query_params.from_dict(params | ({"driver": favourite} if favourite else {}))

    views = {
        "Overview": lambda: overview_tab(race, summary, season),
        "Timing": lambda: timing_tab(race, season),
        "Replay": lambda: replay_tab(race, bundle_version),
        "Pace": lambda: pace_tab(race, clean) if kind == "race" else practice_pace_tab(race, clean),
        "Strategy": lambda: strategy_tab(race, clean, bundle_version),
        "Telemetry": lambda: telemetry_tab(race),
        "Results": lambda: (
            qualifying_tab(race, bundle_version) if kind == "qualifying" else practice_tab(race)
        ),
        "Long runs": lambda: long_runs_tab(race),
        "Sectors": lambda: sectors_tab(race),
        "Conditions": lambda: conditions_tab(race),
    }
    for label, tab in zip(labels, tabs, strict=True):
        if tab.open:
            with tab:
                views[label]()
