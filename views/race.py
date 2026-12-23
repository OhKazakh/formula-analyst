import base64
import html

import pandas as pd
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from src import analysis, races, seasons, sessions
from src.charts import FALLBACK_COLOR
from views import data, logos, summary_image
from views.conditions_tab import conditions_tab
from views.links import requested, requested_int
from views.loading import loading
from views.long_runs_tab import long_runs_tab
from views.overview_tab import overview_tab
from views.pace_tab import pace_tab, practice_pace_tab
from views.race_ruler import pick_race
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
EVENT_CHOICE = "event_choice"
HEADER_STYLE = """<style>
.race-hero-frame { container-type: inline-size; }
.race-hero {
  display: grid; grid-template-columns: minmax(0, 1fr) 44%; column-gap: 24px;
  grid-template-areas: "title track" "winner track" "chasers track" "facts facts";
  background: var(--team); color: var(--ink); border-radius: 16px; padding: 28px 32px;
}
.race-hero .title { grid-area: title; }
.race-hero h1 { font-size: 28px; line-height: 1.15; padding: 0; margin: 0; color: inherit; }
.race-hero .details { font-size: 15px; margin-top: 4px; }
.race-hero .track { grid-area: track; width: 100%; height: 100%; min-height: 0; contain: size; }
.race-hero .winner { grid-area: winner; margin-top: 28px; }
.race-hero .winner .name {
  font-size: clamp(44px, 9cqi, 84px); font-weight: 700; line-height: 0.95;
  letter-spacing: -0.02em; margin: 4px 0 10px;
}
.race-hero .position { font-weight: 700; }
.race-hero .team { font-size: 15px; }
.race-hero .team img {
  width: 20px; height: 20px; vertical-align: -5px; margin-right: 6px;
  border-radius: 5px; box-shadow: 0 0 0 1.5px var(--ink);
}
.race-hero .chasers {
  grid-area: chasers; display: flex; flex-wrap: wrap; gap: 12px 36px; margin-top: 22px;
}
.race-hero .chasers .name { font-size: 20px; font-weight: 600; }
.race-hero .facts {
  grid-area: facts; display: flex; flex-wrap: wrap; gap: 12px 40px;
  border-top: 2px solid; margin-top: 24px; padding-top: 14px;
}
.race-hero .value {
  font-size: 32px; font-weight: 700; line-height: 1.1; font-variant-numeric: tabular-nums;
}
.race-hero .label { font-size: 14px; }
@container (max-width: 640px) {
  .race-hero {
    grid-template-columns: minmax(0, 1fr); padding: 20px;
    grid-template-areas: "title" "track" "winner" "chasers" "facts";
  }
  .race-hero h1 { font-size: 24px; }
  .race-hero .track { height: 170px; margin-top: 16px; }
  .race-hero .winner { margin-top: 16px; }
  .race-hero .facts { gap: 12px 28px; }
  .race-hero .value { font-size: 26px; }
}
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


def winner_colors(year: int, bundle_version: str) -> dict[int, str]:
    season = bundled_season(year, bundle_version)
    if season is None:
        return {}
    results = season.results
    won = results[(results["Session"] == races.RACE) & (results["Position"] == 1)]
    return {
        int(row.Round): season.driver_styles.get(row.Driver, {}).get("color", FALLBACK_COLOR)
        for row in won.itertuples()
    }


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

    year = row.selectbox(
        "Season", years, index=initial("race_season", choose_year), key="race_season", width=120
    )

    season = bundled[bundled["Year"] == year].drop_duplicates("EventName")
    events = season["EventName"].tolist()
    countries = event_countries(year, bundle_version)
    colors = winner_colors(year, bundle_version)

    def choose_event() -> str:
        # The round picked on the championship page wins over the race open in another season,
        # and that over the link the visit started from.
        chosen = season.loc[season["Round"] == remembered_round(year), "EventName"]
        requested_event = {races.slugify(name): name for name in events}.get(requested("race"))
        wanted = [next(iter(chosen), None), st.session_state.get(EVENT_CHOICE), requested_event]
        return next(
            (event for event in wanted if event in events), latest_race(year, bundled, events)
        )

    stops = [
        {
            "round": str(row.Round),
            "event": row.EventName,
            "label": f"{flag(countries.get(row.EventName))}\u2002{row.EventName}".strip(),
            "color": colors.get(row.Round, FALLBACK_COLOR),
        }
        for row in season.itertuples()
    ]
    event = pick_race(year, stops, choose_event)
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


# Each fact is a value to show large and the words that explain it.
Fact = tuple[str, str]


def count_fact(count: int, noun: str) -> Fact:
    value, label = plural(count, noun).split(" ", 1)
    return value, label


def red_flag_fact(race: races.Race) -> Fact:
    return ("Red flag", "in this session") if sessions.red_flags(race.laps) else ("0", "red flags")


def qualifying_facts(race: races.Race) -> list[Fact]:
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


def practice_facts(race: races.Race) -> list[Fact]:
    results = sessions.practice_results(race.laps)
    facts = []
    if not results.empty:
        best = analysis.format_seconds(results["Best"].iloc[0])
        facts.append((best, f"Fastest, {results['Driver'].iloc[0]}"))
    value, label = count_fact(len(race.laps), "lap")
    facts.append((value, f"{label} run"))
    facts.append(red_flag_fact(race))
    return facts


def race_facts(summary: analysis.RaceSummary) -> list[Fact]:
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


# As an image, the circuit keeps its animation styles out of the page.
def track_image(track: pd.DataFrame, color: str) -> str:
    x, y = track["X"], -track["Y"]
    width, height = x.max() - x.min(), y.max() - y.min()
    stroke = max(width, height) / 45
    box = f"{x.min() - stroke:.0f} {y.min() - stroke:.0f} "
    box += f"{width + 2 * stroke:.0f} {height + 2 * stroke:.0f}"
    points = "L".join(f"{px:.0f} {py:.0f}" for px, py in zip(x, y, strict=True))
    path = f'<path d="M{points}Z" pathLength="1"'
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}" fill="none" stroke="{color}" '
        f'stroke-width="{stroke:.0f}" stroke-linejoin="round"><style>'
        "@media (prefers-reduced-motion: no-preference) {"
        ".lap { stroke-dasharray: 1; animation: lap 2.4s ease-in-out both; } }"
        "@keyframes lap { from { stroke-dashoffset: 1; } to { stroke-dashoffset: 0; } }"
        f'</style>{path} opacity="0.25"/>{path} class="lap"/></svg>'
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def header(race: races.Race, facts: list[Fact], season: seasons.Season | None) -> None:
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
    for position, (driver, name, team) in enumerate(podium(race, season), start=1):
        color = race.driver_styles.get(driver, {}).get("color", FALLBACK_COLOR)
        colors.append(color)
        places.append(
            f'<div class="{"winner" if position == 1 else "place"}">'
            f'<div class="position">P{position}</div>'
            f'<div class="name">{html.escape(name)}</div>'
            f'<div class="team"><img src="{logos.badge(team, color)}" alt="">'
            f"{html.escape(team)}</div>"
            "</div>"
        )
    fill, ink = logos.tile(colors[0] if colors else FALLBACK_COLOR)
    track = ""
    if not race.track.empty:
        track = f'<img class="track" src="{track_image(race.track, ink)}" alt="Circuit map">'
    figures = "".join(
        f'<div><div class="value">{html.escape(value)}</div>'
        f'<div class="label">{html.escape(label)}</div></div>'
        for value, label in facts
    )
    st.html(
        f'{HEADER_STYLE}<div class="race-hero-frame">'
        f'<div class="race-hero" style="--team:{fill};--ink:{ink}">'
        f'<div class="title"><h1>{html.escape(f"{race.year} {race.event}")}</h1>'
        f'<div class="details">{html.escape(" · ".join(details))}</div></div>'
        f"{track}{''.join(places[:1])}"
        f'<div class="chasers">{"".join(places[1:])}</div>'
        f'<div class="facts">{figures}</div></div></div>'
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
    favourite = pick_favourite(row, race.drivers)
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
