import pandas as pd
import streamlit as st

from src import analysis, championship, conditions, races, seasons
from views import logos, tables, theme
from views.data import bundle_version, show, win_chances
from views.links import driver_links
from views.state import favourite, race_key, with_favourite
from views.text import lap_ranges, listing, plural

ALL_DRIVERS = "All drivers"
BADGE = st.column_config.ImageColumn("Team")
STANDINGS_HEIGHT = 423
DECISIONS = {
    "Penalty": ("penalty", "penalties"),
    "Investigation": ("investigation", "investigations"),
    "Track limits": ("lap time deleted for track limits", "lap times deleted for track limits"),
}


def laps_led_text(summary: analysis.RaceSummary) -> str:
    leaders = list(summary.laps_led.items())
    if not leaders:
        return ""
    first, laps = leaders[0]
    if len(leaders) == 1:
        return f"**{first}** led every lap."
    others = listing([f"{driver} {count}" for driver, count in leaders[1:5]])
    changes = "once" if summary.lead_changes == 1 else f"{summary.lead_changes} times"
    return f"**{first}** led {laps} laps, {others}. The lead changed hands {changes}."


def running_order(race: races.Race, summary: analysis.RaceSummary) -> list[str]:
    st.header("Running order")
    if text := laps_led_text(summary):
        st.markdown(text)
    highlight = st.multiselect(
        "Highlight drivers",
        race.drivers,
        default=with_favourite(race.drivers[:3], race.drivers),
        key=race_key(race, f"position_highlight-{favourite() or ''}"),
    )
    positions = analysis.lap_positions(race.laps)
    show(analysis.position_figure(positions, race.drivers, race.driver_styles, highlight))
    return highlight


def winning_margin(gaps: pd.DataFrame, order: list[str], penalties: pd.DataFrame) -> str:
    final = gaps[gaps["LapNumber"] == gaps["LapNumber"].max()].set_index("Driver")["Gap"]
    if len(order) < 2 or not {order[0], order[1]} <= set(final.index):
        return ""
    road = final.sort_values().index
    # After a penalty the classified order differs from the order over the line, and the gap
    # between the classified top two isn't a margin.
    if road[0] != order[0]:
        return f"**{road[0]}** took the flag first, but **{order[0]}** won after penalties."
    if road[1] != order[1]:
        return (
            f"**{order[0]}** won. **{road[1]}** was second over the line, but **{order[1]}** "
            "was classified second after penalties."
        )
    text = f"**{order[0]}** won by {final[order[1]]:.1f} s from {order[1]}."
    timed = penalties[
        penalties["Driver"].isin(order[:2]) & penalties["Penalty"].str.contains("time penalty")
    ]
    if not timed.empty:
        text += " That's the gap on the road, before any time penalty."
    return text


def unserved(penalties: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    # A time penalty is served at the driver's next stop, but not while the race is stopped.
    red = laps["TrackStatus"].str.contains(analysis.RED_FLAG, na=False)
    stops = laps[laps["PitInTime"].notna() & ~red]
    last_stop = stops.groupby("Driver")["LapNumber"].max()
    return penalties[~(penalties["Driver"].map(last_stop) > penalties["Lap"])]


def gaps_section(race: races.Race, highlight: list[str]) -> None:
    st.header("Gap to the leader")
    gaps = analysis.gap_to_leader(race.laps)
    penalties = unserved(conditions.penalties(race.messages), race.laps)
    if text := winning_margin(gaps, race.order, penalties):
        st.markdown(text)
    neutralised = analysis.neutralised_laps(race.laps)
    show(analysis.gap_figure(gaps, race.drivers, race.driver_styles, highlight, neutralised))
    if any(neutralised.values()):
        st.caption("Shaded laps ran behind the safety car (SC) or the virtual safety car (VSC).")


def win_chance_text(chances: pd.DataFrame, winner: str) -> str:
    start = chances[chances["Lap"] == 0].set_index("Driver")["Chance"]
    favourite = start.idxmax()
    text = f"Before the start, **{favourite}** was the favourite at {start.max():.0%}."
    own = chances[chances["Driver"] == winner].reset_index(drop=True)
    if own.empty:
        return text
    low = own.loc[own["Chance"].idxmin()]
    when = f"after lap {low['Lap']:.0f}" if low["Lap"] else "before the start"
    chance = "under 1%" if low["Chance"] < 0.01 else f"{low['Chance']:.0%}"
    return f"{text} The winner, **{winner}**, was at {chance} at the lowest point, {when}."


def win_chance_section(race: races.Race, season: seasons.Season | None) -> None:
    chances = win_chances(bundle_version())
    chances = chances[(chances["Year"] == race.year) & (chances["Round"] == race.round_number)]
    if chances.empty or season is None:
        return
    results = season.results
    result = results[(results["Round"] == race.round_number) & (results["Session"] == races.RACE)]
    winner = result.loc[result["Position"] == 1, "Driver"].iloc[0]
    st.header("Who looked like winning?")
    st.markdown(win_chance_text(chances, winner))
    best = chances.groupby("Driver")["Chance"].max().sort_values(ascending=False)
    shown = [driver for driver in best.index if best[driver] >= 0.1 or driver == winner]
    neutralised = analysis.neutralised_laps(race.laps)
    show(analysis.win_chance_figure(chances, shown, race.driver_styles, neutralised))
    st.caption(
        "An estimate: a simulator plays out the rest of the race 2,000 times after each lap, "
        "using only what was known by then. Before the start it picked 27 of the 47 winners of "
        "2025-2026, fewer than pole position's 31. Drivers who never reached 10% are left out."
    )


def move_text(moved: float) -> str:
    if pd.isna(moved) or moved == 0:
        return "–"
    return f"▲{int(moved)}" if moved > 0 else f"▼{int(-moved)}"


def previous_round(season: seasons.Season, round_number: int) -> int | None:
    earlier = [completed for completed in season.completed_rounds if completed < round_number]
    return earlier[-1] if earlier else None


def driver_impact(season: seasons.Season, round_number: int) -> pd.DataFrame:
    after = championship.standings(season.results, round_number)
    before_round = previous_round(season, round_number)
    before = (
        championship.standings(season.results, before_round) if before_round else after.iloc[0:0]
    )
    return championship.standings_change(after, before, "Driver")


def team_impact(season: seasons.Season, round_number: int) -> pd.DataFrame:
    after = championship.team_standings(season.team_standings, round_number)
    before_round = previous_round(season, round_number)
    before = championship.team_standings(season.team_standings, before_round or 0)
    return championship.standings_change(after, before, "Team")


def impact_text(drivers: pd.DataFrame, teams: pd.DataFrame) -> str:
    parts = []
    for table, key, verb, label in (
        (drivers, "Name", "leads", "drivers"),
        (teams, "Team", "lead", "teams"),
    ):
        if len(table) > 1:
            first, second = table.iloc[0], table.iloc[1]
            margin = first["Points"] - second["Points"]
            parts.append(
                f"**{first[key]}** {verb} the {label} by {margin:g} "
                f"{'point' if margin == 1 else 'points'} over {second[key]}"
            )
    return f"After this race, {listing(parts)}." if parts else ""


def standings_frame(
    table: pd.DataFrame, key: str, label: str, colors: dict[str, str], year: int, previous: bool
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Pos": table["Position"],
            "Badge": [logos.badge(team, colors.get(team)) for team in table["Team"]],
            label: table[key],
            "Points": table["Points"],
            "This race": table["Gained"],
            "Move": table["Moved"].map(move_text) if previous else "",
        }
    )


def championship_section(race: races.Race, season: seasons.Season | None) -> None:
    if season is None or race.round_number not in season.completed_rounds:
        st.info("Championship standings aren't available for this race yet.")
        return
    drivers = driver_impact(season, race.round_number)
    teams = team_impact(season, race.round_number)
    if text := impact_text(drivers, teams):
        st.markdown(text)
    styles = season.driver_styles | race.driver_styles
    colors = championship.team_colors(season.results, styles)
    previous = previous_round(season, race.round_number) is not None
    config = {
        "Badge": BADGE,
        "Points": st.column_config.NumberColumn(format="%g"),
        "This race": st.column_config.NumberColumn(format="+%g"),
    }
    left, right = st.columns(2)
    left.html(
        tables.markup(
            theme.favourite_rows(
                standings_frame(drivers, "Name", "Driver", colors, race.year, previous),
                drivers["Driver"].eq(favourite()),
            ),
            links=driver_links(race.year, drivers["Driver"], drivers["Name"]),
            height=STANDINGS_HEIGHT,
            column_config=config,
        )
    )
    if not teams.empty:
        right.html(
            tables.markup(
                standings_frame(teams, "Team", "Team", colors, race.year, previous),
                height=STANDINGS_HEIGHT,
                column_config=config,
            )
        )
    st.caption(
        "Standings after this round, with the points scored here, sprint included, and the "
        "places gained or lost. Team standings are the official ones, so they include any "
        "points deductions."
    )


def weather_facts(summary: dict, by_lap: bool = True) -> list[tuple[str, str]]:
    rain = summary["rain"]
    if not rain:
        wet = ("Dry", "no rain")
    elif by_lap:
        wet = (plural(len(rain), "lap"), f"of rain, on {lap_ranges(rain)}")
    else:
        wet = (plural(len(rain), "minute"), "of rain")
    return [
        wet,
        (f"{summary['track_start']:.0f}° → {summary['track_end']:.0f}°", "track, start to finish"),
        (f"{summary['air_start']:.0f}°", "air at the start"),
        (f"{summary['humidity']:.0f}%", "humidity"),
        (f"{summary['wind']:.1f} m/s", "strongest wind"),
    ]


def conditions_section(race: races.Race) -> None:
    by_lap = race.session in races.RACES
    if by_lap:
        frame, x = conditions.weather_by_lap(race.weather, race.laps), "LapNumber"
    else:
        frame, x = conditions.weather_by_minute(race.weather), "Minute"
    if frame.empty:
        st.info("Weather data isn't available for this session.")
        return
    st.html(theme.figures(weather_facts(conditions.weather_summary(frame, x), by_lap)))
    show(conditions.weather_figure(frame, x))


def decision_facts(counts: pd.Series) -> list[tuple[str, str]]:
    return [
        (str(counts[kind]), one if counts[kind] == 1 else many)
        for kind, (one, many) in DECISIONS.items()
        if counts.get(kind, 0)
    ]


def track_limits_text(limits: pd.DataFrame) -> str:
    deleted = limits[limits["Deleted"] > 0]
    warned = limits.loc[limits["Warned"], "Driver"].tolist()
    parts = []
    if not deleted.empty:
        counts = listing([f"{row.Driver} {row.Deleted}" for row in deleted.itertuples()])
        parts.append(f"**Laps deleted for track limits:** {counts}.")
    if warned:
        parts.append(f"**Black-and-white flag:** {listing(warned)}.")
    return " ".join(parts)


def penalties_table(race: races.Race, penalties: pd.DataFrame) -> pd.DataFrame:
    teams = race.laps.drop_duplicates("Driver").set_index("Driver")["Team"]
    return pd.DataFrame(
        {
            "Lap": penalties["Lap"],
            "Badge": [
                logos.badge(
                    str(teams.get(driver, "")),
                    race.driver_styles.get(driver, {}).get("color"),
                )
                for driver in penalties["Driver"]
            ],
            "Driver": penalties["Driver"],
            "Penalty": penalties["Penalty"],
            "Reason": penalties["Reason"],
        }
    )


def race_control_section(race: races.Race) -> None:
    table = conditions.race_control(race.messages)
    if table.empty:
        st.info("Race control messages aren't available for this session.")
        return
    counts = table["Type"].value_counts()
    if facts := decision_facts(counts):
        st.html(theme.figures(facts))
    else:
        st.markdown("No penalties or investigations.")
    penalties = conditions.penalties(race.messages)
    if not penalties.empty:
        decided = penalties_table(race, penalties)
        if decided["Lap"].isna().all():
            decided = decided.drop(columns="Lap")
        tables.show(
            decided,
            column_config={
                "Lap": st.column_config.NumberColumn(format="%d"),
                "Badge": BADGE,
            },
        )
    if text := track_limits_text(conditions.track_limits(race.messages)):
        st.markdown(text)
    present = [kind for kind in conditions.MESSAGE_TYPES if kind in counts.index]
    default = [kind for kind in ("Penalty", "Investigation", "Safety car") if kind in present]
    chosen = st.pills(
        "Show",
        present,
        selection_mode="multi",
        default=default or present,
        key=race_key(race, "message_types"),
    )
    shown = table[table["Type"].isin(chosen or present)]
    if shown["Lap"].isna().all():
        shown = shown.drop(columns="Lap")
    tables.show(
        shown,
        height=460,
    )


def team_radio_section(race: races.Race) -> None:
    clips = conditions.radio_by_lap(race.radio, race.laps)
    if clips.empty:
        st.info("Team radio isn't available for this session.")
        return
    speakers = [driver for driver in race.drivers if driver in set(clips["Driver"])]
    options = [ALL_DRIVERS, *speakers]
    liked = favourite()
    chosen = st.selectbox(
        "Driver",
        options,
        index=options.index(liked) if liked in speakers else 0,
        key=race_key(race, f"radio_driver-{liked or ''}"),
    )
    shown = clips if chosen == ALL_DRIVERS else clips[clips["Driver"] == chosen]
    shown = shown.reset_index(drop=True)
    table = pd.DataFrame(
        {
            "Lap": shown["Lap"].map(lambda lap: "Before the start" if lap == 0 else str(lap)),
            "Driver": shown["Driver"],
        }
    )
    picked = st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=min(320, 35 * (len(table) + 1) + 3),
        on_select="rerun",
        selection_mode="single-row",
        key=f"radio:{race.year}:{race.round_number}:{chosen}",
    )
    rows = picked.selection.rows
    if rows:
        clip = shown.iloc[rows[0]]
        st.audio(clip["Url"], format="audio/mpeg")
    st.caption(
        f"{plural(len(shown), 'clip')}. Pick one to play it; the audio streams from the "
        "official timing service."
    )


def overview_tab(
    race: races.Race, summary: analysis.RaceSummary, season: seasons.Season | None
) -> None:
    if "Time" not in race.laps.columns:
        st.info("Lap timing isn't available for this session.")
        return
    highlight = running_order(race, summary)
    gaps_section(race, highlight)
    if race.session == races.RACE:
        win_chance_section(race, season)
        with st.expander("Championship after this race", icon=":material/trophy:"):
            championship_section(race, season)
    with st.expander("Weather", icon=":material/partly_cloudy_day:"):
        conditions_section(race)
    with st.expander("Penalties and race control", icon=":material/flag:"):
        race_control_section(race)
    with st.expander("Team radio", icon=":material/headset_mic:"):
        team_radio_section(race)
