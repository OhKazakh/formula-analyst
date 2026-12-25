"""The coming season's session times as a file for a phone's calendar."""

import logging

import pandas as pd
import streamlit as st

from src import ics, races

log = logging.getLogger(__name__)


# A failure is cached too, so an unpublished season isn't asked for on every view.
@st.cache_data(ttl="6h", show_spinner=False)
def schedule_for(year: int) -> pd.DataFrame | None:
    try:
        return races.event_schedule(year)
    except Exception as error:  # FastF1 raises many kinds for a schedule it can't get
        log.warning("No %s schedule: %s", year, error)
        return None


def calendar_download() -> None:
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    wanted = now.year
    for year in (now.year, now.year + 1):
        schedule = schedule_for(year)
        if schedule is None or schedule.empty:
            continue
        if (schedule["Session5DateUtc"] > now).any():
            st.download_button(
                f"Add {year} to your calendar",
                ics.calendar(schedule, year, now),
                file_name=f"f1-{year}.ics",
                mime="text/calendar",
                icon=":material/calendar_month:",
                on_click="ignore",
            )
            st.caption(
                "Qualifying, sprints and races, shown in your phone's local time. "
                "The file doesn't update itself: download it again if times change."
            )
            return
        wanted = year + 1
    st.caption(f"The {wanted} race times aren't available yet, so there's no calendar to download.")
