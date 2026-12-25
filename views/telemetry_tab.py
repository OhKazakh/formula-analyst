import pandas as pd
import streamlit as st

from src import analysis, races, telemetry
from views import lap_ride, tables
from views.data import show
from views.state import favourite, race_key

FASTER_WHERE = "Who's faster where"


def corners_section(race: races.Race, traces: dict[str, pd.DataFrame]) -> None:
    table = telemetry.corner_comparison(traces, race.corners)
    config = {"Difference": st.column_config.NumberColumn(format="%+.0f km/h")}
    for driver in traces:
        config[f"{driver} min"] = st.column_config.NumberColumn(format="%.0f km/h")
        braking = table[f"{driver} brakes"]
        table[f"{driver} brakes"] = braking.map(
            lambda metres: "–" if pd.isna(metres) else f"{metres:.0f} m"
        )
    tables.show(table, column_config=config)
    st.caption(
        "Minimum speed through each corner, and where braking started in metres before the "
        "corner marker. A dash means the driver didn't brake for it."
    )


def track_map_section(
    race: races.Race, traces: dict[str, pd.DataFrame], first: str, second: str
) -> None:
    if race.track.empty:
        return
    st.header("Track map")
    options = [f"{driver} speed" for driver in traces]
    if "Gear" in telemetry.channels(traces):
        options += [f"{driver} gears" for driver in traces]
    if len(traces) == 2:
        options.append(FASTER_WHERE)
    view = st.radio(
        "Colour the track by",
        options,
        horizontal=True,
        key=race_key(race, f"track_map_view-{first}-{second}"),
    )
    if view == FASTER_WHERE:
        show(
            analysis.dominance_map_figure(race.track, race.map_corners, traces, race.driver_styles)
        )
        st.caption(
            f"The lap is split into {analysis.MINI_SECTORS} equal mini-sectors, each coloured "
            "by the driver who was quicker through it."
        )
    elif view.endswith(" gears"):
        driver = view.removesuffix(" gears")
        show(telemetry.gear_map_figure(race.track, race.map_corners, traces[driver]))
    else:
        driver = view.removesuffix(" speed")
        show(analysis.speed_map_figure(race.track, race.map_corners, traces[driver]))


def telemetry_tab(race: races.Race) -> None:
    st.header("Fastest laps compared")
    if not race.drivers:
        st.info("No drivers are classified in this session.")
        return
    liked = favourite()
    first_index = race.drivers.index(liked) if liked in race.drivers else 0
    second_index = 0 if first_index else min(1, len(race.drivers) - 1)
    left, right = st.columns(2)
    first = left.selectbox(
        "Driver A", race.drivers, index=first_index, key=race_key(race, f"driver_a-{liked or ''}")
    )
    second = right.selectbox(
        "Driver B",
        race.drivers,
        index=second_index,
        key=race_key(race, f"driver_b-{liked or ''}"),
    )

    drivers = list(dict.fromkeys([first, second]))
    laps = {driver: analysis.fastest_lap(race.laps, driver) for driver in drivers}
    timed = {driver: lap for driver, lap in laps.items() if lap is not None}
    if missing := [driver for driver in drivers if driver not in timed]:
        st.warning(f"No timed lap for {', '.join(missing)}.")
    if not timed:
        return

    traces = {driver: race.trace(driver).reset_index(drop=True) for driver in timed}
    traces = {driver: trace for driver, trace in traces.items() if not trace.empty}
    colors = analysis.distinct_colors(list(timed), race.driver_styles)
    st.html(lap_ride.lap_cards(race, timed, traces, colors))
    if len({int(lap["LapNumber"]) for lap in timed.values()}) > 1:
        st.caption(
            "These laps were set at different points in the session, so fuel load and tyre age "
            "differ."
        )
    if not traces:
        st.warning("Telemetry isn't available for these laps.")
        return
    lap_times = {driver: timed[driver]["LapTime"].total_seconds() for driver in traces}
    if not race.track.empty:
        st.header("Ride the lap")
        lap_ride.ride(
            race_key(race, f"lap_ride-{first}-{second}"),
            lap_ride.ride_data(race.track, traces, lap_times, colors),
        )
    st.header("Speed and pedals")
    show(telemetry.telemetry_figure(traces, race.driver_styles, race.corners, lap_times))
    if len(traces) == 2:
        st.caption(
            f"The gap line shows how far {drivers[1]} was behind {drivers[0]} (above zero) or "
            "ahead (below zero) at each point of the lap, shaded in the colour of whoever was in "
            "front. Car data is sampled about four times "
            "a second, so short brake taps can be missed."
        )

    track_map_section(race, traces, first, second)
    if len(traces) == 2 and not race.corners.empty:
        with st.expander("Corner by corner"):
            corners_section(race, traces)
