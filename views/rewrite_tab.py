"""What if: change results or the points system and see who'd be champion."""

import pandas as pd
import streamlit as st

from src import championship, rewrite, seasons

OWN_RULES = "This season's own"
REMOVE = "Take a driver out"
SWAP = "Swap two drivers"


def change_text(season: seasons.Season, change: rewrite.Change) -> str:
    where = season.event_name(change.round_number) + (
        " sprint" if change.session == "Sprint" else ""
    )
    if change.swap_with:
        return f"{where}: {change.driver} and {change.swap_with} swap places"
    return f"{where}: {change.driver} taken out"


def change_form(season: seasons.Season, after: int, changes: list[rewrite.Change]) -> None:
    held = season.results[season.results["Round"] <= after]
    sessions = sorted(
        set(zip(held["Round"], held["Session"], strict=True)),
        key=lambda item: (item[0], item[1] == "Race"),
    )
    number, session = st.selectbox(
        "Race",
        sessions,
        index=len(sessions) - 1,
        format_func=lambda item: (
            f"{item[0]}. {season.event_name(item[0])}" + (" sprint" if item[1] == "Sprint" else "")
        ),
        key=f"rewrite_race-{season.year}",
    )
    action = st.radio("Change", [REMOVE, SWAP], horizontal=True, key="rewrite_action")
    # The finishing order as it stands, earlier changes included.
    now = rewrite.rewrite(season.results, season.year, changes)
    now = now[(now["Round"] == number) & (now["Session"] == session)].sort_values("Position")
    places = dict(zip(now["Driver"], now["Position"], strict=True))
    names = dict(zip(now["Driver"], now["Name"], strict=True))

    def label(code: str) -> str:
        return f"P{places[code]} {names[code]}"

    key = f"{season.year}-{number}-{session}"
    driver = st.selectbox("Driver", list(places), format_func=label, key=f"rewrite_driver-{key}")
    other = None
    if action == SWAP:
        others = [code for code in places if code != driver]
        other = st.selectbox("With", others, format_func=label, key=f"rewrite_other-{key}")
    if st.button("Make this change", disabled=driver is None):
        changes.append(rewrite.Change(int(number), session, driver, other))
        st.rerun()


def rewrite_view(season: seasons.Season, after: int) -> None:
    changes = st.session_state.setdefault(f"rewrite:{season.year}", [])
    choice = st.selectbox(
        "Points system",
        [OWN_RULES, *rewrite.PAST_SYSTEMS],
        key=f"rewrite_system-{season.year}",
    )
    system = None if choice == OWN_RULES else choice
    with st.expander("Change a result", expanded=True):
        change_form(season, after, changes)
    for change in changes:
        st.markdown(f"- {change_text(season, change)}")
    if changes and st.button("Undo all changes"):
        changes.clear()
        st.rerun()

    real = championship.standings(season.results, after)
    new = championship.standings(
        rewrite.rewrite(season.results, season.year, changes, system), after
    )
    before = real.set_index("Driver")
    finished = after == season.schedule["Round"].max()
    word = "Champion" if finished else "Leader"
    first, was = new.iloc[0], real.iloc[0]
    if first["Driver"] == was["Driver"]:
        st.subheader(f"{word}: {first['Name']}, as in real life")
    else:
        st.subheader(f"{word}: {first['Name']} (really {was['Name']})")
    st.dataframe(
        pd.DataFrame(
            {
                "Pos": new["Position"],
                "Driver": new["Name"],
                "Points": new["Points"],
                # One column, so the real season still fits on a phone.
                "Real": [
                    f"P{before.at[code, 'Position']}, {before.at[code, 'Points']:g}"
                    if code in before.index
                    else ""
                    for code in new["Driver"]
                ],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    note = "Drivers' standings only. A tie on points goes to whoever has more wins, then seconds."
    if system:
        note += (
            " Every race counts, though before 1991 only a driver's best results did. "
            "Sprints didn't exist then, so they score nothing."
        )
    else:
        note += (
            " A changed race is scored again by place, and the fastest-lap point stays with "
            "whoever set it while they're still in the top ten."
        )
    st.caption(note)
