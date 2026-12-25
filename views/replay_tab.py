import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src import analysis, circuits, races, what_if
from views import data
from views.links import requested, requested_int
from views.loading import loading
from views.state import favourite, race_key
from views.what_if import choose_stop

TEMPLATE = Path(__file__).with_name("replay.html")
HEIGHT = 740
# Metres above each track's lowest point, at even steps round the lap from the timing line, by
# circuit. Written by `python -m scripts.measure_heights`.
HEIGHTS = json.loads(Path(__file__).with_name("elevation.json").read_text())
RACE, QUALIFYING = "The race", "Qualifying laps"


def track_heights(track: pd.DataFrame, location: str) -> list[float] | None:
    """The circuit's heights, unless this race ran on a different layout of it."""
    saved = HEIGHTS.get(circuits.CIRCUITS.get(location))
    if not saved:
        return None
    length = np.hypot(*np.diff(track[["X", "Y"]].to_numpy(dtype=float), axis=0).T).sum()
    return saved["heights"] if abs(length / saved["length"] - 1) < 0.02 else None


def race_location(race: races.Race, bundle_version: str) -> str:
    if race.year not in data.bundled_seasons(bundle_version):
        return ""
    schedule = data.season(race.year, bundle_version).schedule
    return next(iter(schedule.loc[schedule["Round"] == race.round_number, "Location"]), "")


def qualifying_duel(race: races.Race, bundle_version: str) -> dict | None:
    """Two drivers' fastest qualifying laps, as the replay draws them, or None if there's no
    pair to compare."""
    session = data.race(race.year, race.event, "Qualifying", bundle_version)
    drivers = list(analysis.traced_laps(session.laps, session.telemetry, session.drivers))
    if len(drivers) < 2:
        st.info("There aren't two qualifying laps with speed data to compare.")
        return None
    left, right = st.columns(2)
    chosen = favourite()
    first = left.selectbox(
        "Driver",
        drivers,
        index=drivers.index(chosen) if chosen in drivers else 0,
        key=race_key(race, "duel_first"),
    )
    second = right.selectbox(
        "Against",
        [driver for driver in drivers if driver != first],
        key=race_key(race, "duel_second"),
    )
    return analysis.lap_duel(
        session.laps,
        session.telemetry,
        race.track,
        race.map_corners,
        [first, second],
        session.driver_styles,
    ) | {"compounds": session.compound_colors, "favourite": first}


def linked_race(race: races.Race) -> bool:
    params = share_params(race)
    return all(requested(name) == params.get(name, "") for name in ("season", "race", "session"))


def linked_ghost(race: races.Race, bundle_version: str) -> tuple[str, what_if.Stop, int] | None:
    """The moved stop a shared link asks for, or None if this race can't estimate it."""
    driver = requested("ghost")
    if not driver or not linked_race(race):
        return None
    reason, movable, model = data.what_if_inputs(
        race.year, race.event, race.session, bundle_version, race
    )
    if reason:
        return None
    lap, to = requested_int("stop"), requested_int("to")
    stop = next((stop for stop in movable.get(driver, []) if stop.lap == lap), None)
    if stop is None or to is None or to == stop.lap or not stop.earliest <= to <= stop.latest:
        return None
    try:
        what_if.move(race.laps, model, driver, stop, to)
    except what_if.CantEstimate:
        return None
    return driver, stop, to


def add_ghost(
    replay: dict,
    race: races.Race,
    bundle_version: str,
    linked: tuple[str, what_if.Stop, int] | None = None,
) -> dict:
    """The replay with a ghost of a driver whose pit stop is moved, once one has been moved."""
    reason, movable, model = data.what_if_inputs(
        race.year, race.event, race.session, bundle_version, race
    )
    if reason:
        st.info(f"No ghost car for this race. {reason}")
        return replay
    chosen = choose_stop(race, movable, "ghost", linked=linked)
    if chosen is None:
        return replay
    driver, stop, to = chosen
    if to == stop.lap:
        st.caption(f"Lap {to} is when {driver} really stopped. Move the slider to add the ghost.")
        return replay
    car = next((car for car in replay["cars"] if car["code"] == driver), None)
    try:
        result = what_if.move(race.laps, model, driver, stop, to)
        ghost = what_if.ghost_car(car, result, stop, to) if car else None
    except what_if.CantEstimate as why:
        st.info(str(why))
        return replay
    if ghost is None:
        st.info(f"{driver}'s laps weren't timed well enough to draw a ghost.")
        return replay
    st.caption(
        f"The ghost is {driver} stopping on lap {to} instead of lap {stop.lap}. It's an estimate "
        "from tyre wear: the other cars and any safety cars stay as they were."
    )
    pits = [visit[0] for visit in car["stops"] + ghost["stops"] if visit not in car["stops"]]
    first_change = min([lap[1] for lap in car["laps"] if lap[0] == min(stop.lap, to)] + pits)
    return replay | {
        "ghost": ghost,
        "favourite": driver,
        "end": max(replay["end"], ghost["laps"][-1][2]),
        "from": max(first_change, 0),
        "link": replay["link"] | {"ghost": driver, "stop": str(stop.lap), "to": str(to)},
    }


def share_params(race: races.Race) -> dict[str, str]:
    params = {"season": str(race.year), "race": races.slugify(race.event)}
    if race.session != races.RACE:
        params["session"] = races.slugify(race.session)
    return params | {"tab": "replay"}


def linked_moment(replay: dict, race: races.Race) -> dict:
    """Where a shared link starts this replay, and who it follows; empty on any other race."""
    if not linked_race(race):
        return {}
    lap = requested_int("lap")
    starts = [row[1] for car in replay["cars"] for row in car["laps"] if row[0] == lap]
    if not starts:
        return {}
    follow = {"favourite": requested("follow")} if requested("follow") else {}
    return {"from": max(min(starts), 0)} | follow


@st.fragment
def replay_tab(race: races.Race, bundle_version: str) -> None:
    st.header("How did the race unfold on track?")
    if race.track.empty or not {"LapStartTime", "Time"} <= set(race.laps.columns):
        st.info("A track map isn't available for this session.")
        return
    sessions = data.bundled_sessions(bundle_version)
    weekend = sessions[(sessions["Year"] == race.year) & (sessions["EventName"] == race.event)]
    mode, moved, ghost = RACE, False, None
    if race.session == races.RACE:
        with st.container(horizontal=True, vertical_alignment="center"):
            if "Qualifying" in set(weekend["Session"]):
                mode = (
                    st.segmented_control(
                        "Replay",
                        [RACE, QUALIFYING],
                        default=RACE,
                        key=race_key(race, "replay_mode"),
                        label_visibility="collapsed",
                    )
                    or RACE
                )
            if mode == RACE:
                ghost = linked_ghost(race, bundle_version)
                moved = st.toggle(
                    "Ghost car with a moved pit stop",
                    value=ghost is not None,
                    key=race_key(race, "replay_ghost"),
                )
    if mode == QUALIFYING:
        replay = qualifying_duel(race, bundle_version)
        if replay is None:
            return
    else:
        with loading(
            "Building the replay", lambda: data.venue_facts(race.year, race.event, bundle_version)
        ):
            replay = data.replay_data(race.year, race.event, race.session, bundle_version, race)
        if not replay:
            st.info("There are no lap times to replay for this session.")
            return
        replay = replay | {"compounds": race.compound_colors, "favourite": favourite() or ""}
        moment = linked_moment(replay, race)
        replay |= moment | {"link": share_params(race)}
        if moved:
            replay = add_ghost(replay, race, bundle_version, ghost)
            # The linked lap wins over the ghost's own start, while it shows the linked stop.
            link = replay["link"]
            if ghost and (link.get("ghost"), link.get("to")) == (ghost[0], str(ghost[2])):
                replay |= moment
    heights = track_heights(race.track, race_location(race, bundle_version))
    replay |= {"heights": heights}
    # The data sits inside a script tag, so a "</" in it must not close the tag.
    payload = json.dumps(replay).replace("</", "<\\/")
    page = TEMPLATE.read_text().replace("/*DATA*/", payload).replace("/*HEIGHT*/", str(HEIGHT))
    with st.container(key="replay-ghost" if moved else "replay-frame"):
        st.iframe(page, height=HEIGHT + 8)
    with st.expander("How the replay works"):
        st.markdown(
            (
                "Both drivers' fastest qualifying laps start together, though they were set at "
                "different times. Each car follows its own speed trace, sampled about four times "
                "a second, so treat the gap in the middle of a lap as approximate; the "
                "lap times at the line are exact."
                if mode == QUALIFYING
                else "At 20×, a race minute takes three seconds; red-flag stoppages play 15 times "
                "faster still. The arrow keys move a lap at a time.\n\n"
                "Positions within a lap are estimated from lap times and the winner's fastest-lap "
                "speed profile. Gaps are measured at the same point on track, and the order is "
                "the order on track, before any penalties. Hover over or tap a car for its "
                "details. Pit stops are placed near the start line, since the exact pit lane "
                "isn't in the data.\n\n"
                "Red dots on the timeline are team radio, at the moment F1 published it. F1 only "
                "releases some of the messages."
            )
            + (
                "\n\nIn 3D, drag the map to turn it, or press Ride along to follow a car. The "
                "heights come from the cars' own positions and are drawn three times taller than "
                "they are."
                if heights
                else ""
            )
        )
