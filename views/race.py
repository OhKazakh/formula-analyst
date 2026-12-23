import html

import pandas as pd
import streamlit as st

from src import analysis, races, seasons, sessions
from src.charts import FALLBACK_COLOR
from views import data, logos, summary_image, theme
from views.conditions_tab import conditions_tab
from views.links import requested, requested_int
from views.loading import loading
from views.long_runs_tab import long_runs_tab
from views.overview_tab import overview_tab
from views.pace_tab import pace_tab, practice_pace_tab
from views.replay_tab import replay_tab
from views.results_tab import practice_tab, qualifying_tab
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
HEADER_STYLE = f"""<style>
.race-podium {{ display: flex; flex-wrap: wrap; gap: 12px; }}
.race-place {{
  flex: 1 1 180px; border-left: 4px solid; border-radius: 0 10px 10px 0;
  background: {theme.SURFACE}; padding: 8px 14px;
}}
.race-place .position {{ font-size: 13px; font-weight: 600; color: {theme.SECONDARY_TEXT}; }}
.race-place .name {{ font-size: 18px; font-weight: 600; }}
.race-place .team {{ font-size: 14px; color: {theme.SECONDARY_TEXT}; }}
.race-place .team img {{ width: 20px; height: 20px; vertical-align: -5px; margin-right: 6px; }}
.race-facts {{
  display: flex; flex-wrap: wrap; gap: 4px 24px; margin-top: 12px;
  font-size: 15px; font-variant-numeric: tabular-nums;
}}
.race-facts .label {{ color: {theme.SECONDARY_TEXT}; }}
@media (max-width: 640px) {{
  .race-podium {{ gap: 6px; }}
  .race-place {{
    flex-basis: 100%; display: flex; flex-wrap: wrap; align-items: baseline;
    column-gap: 10px; padding: 6px 12px;
  }}
  .race-place .name {{ font-size: 16px; }}
}}
</style>"""
COUNTRY_CODES = {
    "Abu Dhabi": "AE",
    "Australia": "AU",
    "Austria": "AT",
    "Azerbaijan": "AZ",
    "Bahrain": "BH",
    "Belgium": "BE",
    "Brazil": "BR",
    "Canada": "CA",
    "China": "CN",
    "France": "FR",
    "Germany": "DE",
    "Great Britain": "GB",
    "Hungary": "HU",
    "Italy": "IT",
    "Japan": "JP",
    "Mexico": "MX",
    "Monaco": "MC",
    "Netherlands": "NL",
    "Portugal": "PT",
    "Qatar": "QA",
    "Russia": "RU",
    "Saudi Arabia": "SA",
    "Singapore": "SG",
    "Spain": "ES",
    "Turkey": "TR",
    "United Arab Emirates": "AE",
    "United Kingdom": "GB",
    "United States": "US",
}


def flag(country: str | None) -> str:
    code = COUNTRY_CODES.get(country or "", "")
    return "".join(chr(0x1F1E6 + ord(letter) - ord("A")) for letter in code)


# The app opens on the most recent race, not a weekend still under way.
def latest_race(year: int, bundled: pd.DataFrame, events: list[str]) -> str:
    season = bundled[(bundled["Year"] == year) & (bundled["Session"] == races.RACE)]
    raced = set(season["EventName"])
    return next((event for event in reversed(events) if event in raced), events[-1])


def bundled_season(year: int, bundle_version: str) -> seasons.Season | None:
    if year not in data.bundled_seasons(bundle_version):
        return None
    return data.season(year, bundle_version)


def event_countries(year: int, bundle_version: str) -> dict[str, str]:
    season = bundled_season(year, bundle_version)
    if season is not None and "Country" in season.schedule.columns:
        return dict(zip(season.schedule["EventName"], season.schedule["Country"], strict=True))
    return {}


def session_kind(session: str) -> str:
    if session in races.RACES:
        return "race"
    return "qualifying" if session in races.QUALIFYING else "practice"


def event_sessions(year: int, event: str, bundle_version: str) -> list[str]:
    saved = data.bundled_sessions(bundle_version)
    names = saved.loc[(saved["Year"] == year) & (saved["EventName"] == event), "Session"]
    return races.weekend_order(names.tolist(), year) or [races.RACE]


# The choice carries over to the next Grand Prix when it has the same session.
def pick_session(year: int, event: str, names: list[str]) -> str:
    def choose() -> int:
        wanted = st.session_state.get(SESSION_CHOICE)
        if wanted is None:
            wanted = {races.slugify(name): name for name in names}.get(requested("session"))
        fallback = races.RACE if races.RACE in names else names[-1]
        return names.index(wanted if wanted in names else fallback)

    key = f"session:{year}:{event}"
    choice = st.sidebar.selectbox("Session", names, index=initial(key, choose), key=key)
    st.session_state[SESSION_CHOICE] = choice
    return choice


def sidebar(bundle_version: str) -> tuple[int, str, str]:
    bundled = data.bundled_sessions(bundle_version)
    if bundled.empty:
        st.sidebar.error("No race data is available.")
        st.stop()
    years = sorted(set(bundled["Year"]), reverse=True)

    def choose_year() -> int:
        wanted = remembered_season() or requested_int("season")
        if wanted in years:
            return years.index(wanted)
        # A new season's practice is saved before its first race.
        raced = set(bundled.loc[bundled["Session"] == races.RACE, "Year"])
        return next((index for index, year in enumerate(years) if year in raced), 0)

    year = st.sidebar.selectbox(
        "Season", years, index=initial("race_season", choose_year), key="race_season"
    )

    events = bundled.loc[bundled["Year"] == year, "EventName"].unique().tolist()
    countries = event_countries(year, bundle_version)

    def choose_event() -> int:
        # The round picked on the championship page wins over the link the visit started from.
        chosen = bundled[(bundled["Year"] == year) & (bundled["Round"] == remembered_round(year))]
        remembered_event = next(iter(chosen["EventName"]), None)
        requested_event = {races.slugify(name): name for name in events}.get(requested("race"))
        wanted = remembered_event if remembered_event in events else requested_event
        return events.index(wanted or latest_race(year, bundled, events))

    default = initial("race_event", choose_event, context=year)
    event = st.sidebar.selectbox(
        "Grand Prix",
        events,
        index=default,
        key="race_event",
        format_func=lambda name: f"{flag(countries.get(name))} {name}".strip(),
    )
    return year, event, pick_session(year, event, event_sessions(year, event, bundle_version))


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


def lap_fact(label: str, driver: str, seconds: float) -> str:
    return (
        f'<span class="label">{label}</span> <b>{html.escape(driver)}</b> '
        f"{analysis.format_seconds(seconds)}"
    )


def qualifying_facts(race: races.Race) -> list[str]:
    results = sessions.qualifying_results(race.laps, race.order, race.session)
    facts = []
    if not results.empty and pd.notna(results["Best"].iloc[0]):
        facts.append(lap_fact("Pole", results["Driver"].iloc[0], results["Best"].iloc[0]))
    deleted = int(race.laps["Deleted"].sum()) if "Deleted" in race.laps else 0
    if deleted:
        facts.append(f"{plural(deleted, 'lap')} deleted")
    facts.append("Red flag" if sessions.red_flags(race.laps) else "No red flag")
    return facts


def practice_facts(race: races.Race) -> list[str]:
    results = sessions.practice_results(race.laps)
    facts = []
    if not results.empty:
        facts.append(lap_fact("Fastest", results["Driver"].iloc[0], results["Best"].iloc[0]))
    facts.append(f"{plural(len(race.laps), 'lap')} run")
    facts.append("Red flag" if sessions.red_flags(race.laps) else "No red flag")
    return facts


def race_facts(summary: analysis.RaceSummary) -> list[str]:
    facts = []
    if summary.fastest is not None:
        fastest = summary.fastest
        facts.append(
            f'<span class="label">Fastest lap</span> <b>{html.escape(fastest.driver)}</b> '
            f"{analysis.format_lap_time(fastest.time)} on lap {fastest.lap}"
        )
    facts.append(plural(summary.pit_stops, "pit stop"))
    if summary.red_flag:
        facts.append("Red flag")
    if summary.safety_car_laps:
        facts.append(f"Safety car for {plural(summary.safety_car_laps, 'lap')}")
    if summary.virtual_safety_car_laps:
        facts.append(f"Virtual safety car for {plural(summary.virtual_safety_car_laps, 'lap')}")
    if not (summary.red_flag or summary.safety_car_laps or summary.virtual_safety_car_laps):
        facts.append("No safety car")
    return facts


def header(race: races.Race, facts: list[str], season: seasons.Season | None) -> None:
    st.title(f"{race.year} {race.event}")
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
    st.caption(" · ".join(details))

    places = []
    for position, (driver, name, team) in enumerate(podium(race, season), start=1):
        color = race.driver_styles.get(driver, {}).get("color", FALLBACK_COLOR)
        places.append(
            f'<div class="race-place" style="border-left-color:{color}">'
            f'<div class="position">P{position}</div>'
            f'<div class="name">{html.escape(name)}</div>'
            f'<div class="team"><img src="{logos.badge(team, color)}" alt="">'
            f"{html.escape(team)}</div>"
            "</div>"
        )
    facts = "".join(f"<span>{fact}</span>" for fact in facts)
    st.html(
        f'{HEADER_STYLE}<div class="race-podium">{"".join(places)}</div>'
        f'<div class="race-facts">{facts}</div>'
    )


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
    year, event, session = sidebar(bundle_version)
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
    favourite = pick_favourite(race.drivers)
    season = bundled_season(year, bundle_version)
    kind = session_kind(session)
    summary = analysis.race_summary(race.laps, race.order[0] if race.order else "")
    if kind == "race":
        facts = race_facts(summary)
    else:
        facts = qualifying_facts(race) if kind == "qualifying" else practice_facts(race)
    header(race, facts, season)
    if kind == "race":
        summary_button(race, summary, season)

    clean = analysis.representative_laps(race.laps)
    labels = TABS[kind]
    key = f"race_tab:{kind}"
    default = initial(
        key, lambda: remembered_tab(key, labels) or requested_tab(labels), context=tuple(labels)
    )
    tabs = st.tabs(labels, default=default, key=key, on_change="rerun")
    remember_tab(key, st.session_state.get(key, default or labels[0]))
    params = {"season": str(year), "race": races.slugify(event)}
    if session != races.RACE:
        params["session"] = races.slugify(session)
    params["tab"] = st.session_state.get(key, labels[0]).lower()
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
