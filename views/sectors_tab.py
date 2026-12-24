from dataclasses import replace

import streamlit as st

from src import races
from views.pace_tab import sectors_section, speed_profile_section


def sectors_tab(race: races.Race) -> None:
    laps = race.laps
    if "Deleted" in laps:
        laps = laps[~laps["Deleted"].fillna(False).astype(bool)]
    sectors_section(replace(race, laps=laps))
    if not race.telemetry.empty:
        st.divider()
        speed_profile_section(race)
