import json
from pathlib import Path

import streamlit as st

from src import races
from views import data
from views.loading import loading
from views.state import favourite

TEMPLATE = Path(__file__).with_name("replay.html")
HEIGHT = 740
# Metres above each track's lowest point, at even steps round the lap from the timing line:
# the median of the five quickest drivers' best 2025 qualifying laps, from OpenF1's car positions.
# shortcut: Spa only, add a track by measuring it the same way once the 3D map is kept.
HEIGHTS = json.loads(Path(__file__).with_name("elevation.json").read_text())


def replay_tab(race: races.Race, bundle_version: str) -> None:
    st.header("How did the race unfold on track?")
    if race.track.empty or not {"LapStartTime", "Time"} <= set(race.laps.columns):
        st.info("A track map isn't available for this session.")
        return
    with loading(
        "Building the replay", lambda: data.venue_facts(race.year, race.event, bundle_version)
    ):
        replay = data.replay_data(race.year, race.event, race.session, bundle_version, race)
    if not replay:
        st.info("There are no lap times to replay for this session.")
        return
    heights = HEIGHTS.get(race.event)
    replay |= {
        "compounds": race.compound_colors,
        "favourite": favourite() or "",
        "heights": heights,
    }
    # The data sits inside a script tag, so a "</" in it must not close the tag.
    payload = json.dumps(replay).replace("</", "<\\/")
    page = TEMPLATE.read_text().replace("/*DATA*/", payload).replace("/*HEIGHT*/", str(HEIGHT))
    st.iframe(page, height=HEIGHT + 8)
    with st.expander("How the replay works"):
        st.markdown(
            "At 20×, a race minute takes three seconds; red-flag stoppages play 15 times faster "
            "still. The arrow keys move a lap at a time.\n\n"
            "Positions within a lap are estimated from lap times and the winner's fastest-lap "
            "speed profile. Gaps are measured at the same point on track, and the order is the "
            "order on track, before any penalties. Hover over or tap a car for its details. Pit "
            "stops are placed near the start line, since the exact pit lane isn't in the data."
            + (
                "\n\nIn 3D, drag the map to turn it. The heights come from the cars' own positions "
                "and are drawn three times taller than they are."
                if heights
                else ""
            )
        )
