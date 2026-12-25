"""Guess the podium. Picks live in the visitor's browser; the server only reads them to score."""

import pandas as pd
import streamlit as st

from src import podium
from views import data
from views.state import driver_code

# Sends the stored picks to the page, after adding the ones just saved.
SCRIPT = """
export default function ({ data, setStateValue }) {
  let stored = {};
  try {
    stored = JSON.parse(localStorage.getItem("podium-picks")) || {};
    if (data.save) {
      stored[data.save.race] = data.save.picks;
      localStorage.setItem("podium-picks", JSON.stringify(stored));
    }
  } catch {}
  if (JSON.stringify(stored) !== JSON.stringify(data.known)) setStateValue("picks", stored);
}
"""
KEY = "podium_browser"
SAVE = "podium_save"
PLACES = ("Winner", "Second", "Third")


def clean(saved: object) -> dict[tuple[int, int], list[str]]:
    """Picks by (year, round). Browser storage can hold anything, so only good entries pass."""
    picks = {}
    for race, drivers in saved.items() if isinstance(saved, dict) else []:
        year, _, number = str(race).partition("-")
        if year.isdecimal() and number.isdecimal() and isinstance(drivers, list):
            codes = [driver_code(driver) for driver in drivers]
            if len(codes) == 3 and all(codes) and len(set(codes)) == 3:
                picks[int(year), int(number)] = codes
    return picks


def stored_picks() -> dict[tuple[int, int], list[str]]:
    component = st.components.v2.component("podium_picks", js=SCRIPT)
    known = st.session_state.get(KEY, {}).get("picks")
    result = component(
        key=KEY,
        data={"known": known, "save": st.session_state.pop(SAVE, None)},
        on_picks_change=lambda: None,
        height=1,
    )
    return clean(result.picks)


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def _save(race: str, start: pd.Timestamp) -> None:
    drivers = [st.session_state[f"podium_{place}-{race}"] for place in PLACES]
    if _now() >= start:
        st.toast("Picks are closed: the race has started.")
    elif None in drivers or len(set(drivers)) < 3:
        st.toast("Pick three different drivers.")
    else:
        st.session_state[SAVE] = {"race": race, "picks": drivers}
        st.toast("Picks saved in this browser", icon=":material/check:")


def _listed(codes: list[str]) -> str:
    return ", ".join(codes)


def form(bundle_version: str, saved: dict) -> None:
    years = sorted(data.bundled_seasons(bundle_version), reverse=True)
    season = data.season(years[0], bundle_version)
    race = podium.next_start(season, _now())
    if race is None:
        st.info(
            f"No race is open for picks. The {season.year} season is over, and picks open again "
            "when next season's calendar is in."
        )
        return
    number, start = int(race["Round"]), race["Date"]
    key = f"{season.year}-{number}"
    entered = next(
        data.season(year, bundle_version).results
        for year in years
        if not data.season(year, bundle_version).results.empty
    )
    latest = entered[entered["Round"] == entered["Round"].max()].drop_duplicates("Driver")
    names = latest.set_index("Driver")["Name"].sort_values()
    drivers = names.index.tolist()

    st.markdown(
        f"**{race['EventName']}** · picks close when the race starts, {start:%-d %B at %H:%M} UTC."
    )
    mine = saved.get((season.year, number), [None] * 3)
    for column, place, pick in zip(st.columns(3), PLACES, mine, strict=True):
        column.selectbox(
            place,
            drivers,
            index=drivers.index(pick) if pick in drivers else None,
            format_func=names.get,
            placeholder="Pick a driver",
            key=f"podium_{place}-{key}",
        )
    st.button("Save picks", on_click=_save, args=(key, start), type="primary")
    app = podium.predicted(data.race_predictions(bundle_version), season.year, number)
    st.caption(
        f"The app's pick: {_listed(app)}."
        if app
        else "The app makes its prediction after qualifying, so there's none to show yet."
    )


def history(bundle_version: str, saved: dict) -> None:
    bundled = data.bundled_seasons(bundle_version)
    table = data.race_predictions(bundle_version)
    for (year, number), mine in sorted(saved.items(), reverse=True):
        if year not in bundled:
            continue
        season = data.season(year, bundle_version)
        real = podium.result(season, number)
        title = f"**{season.event_name(number)} {year}**"
        if not real:
            st.markdown(f"{title} · you picked {_listed(mine)}. The result isn't in yet.")
            continue
        app = podium.predicted(table, year, number)
        against = (
            f"the app **{podium.score(app, real)}** ({_listed(app)})"
            if app
            else "the app made no prediction"
        )
        st.markdown(
            f"{title} · you **{podium.score(mine, real)} of 9** ({_listed(mine)}), {against}. "
            f"Result: {_listed(real)}."
        )


def guess_the_podium(bundle_version: str) -> None:
    st.header("Guess the podium")
    st.markdown(
        f"Pick the top three. Each driver in the right place scores {podium.EXACT} points, "
        f"each one on the podium in another place scores {podium.ON_PODIUM}."
    )
    saved = stored_picks()
    form(bundle_version, saved)
    history(bundle_version, saved)
    st.caption("Your picks are kept in this browser only. There are no accounts or leaderboard.")
