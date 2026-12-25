"""What if: change results or the points system and see who'd be champion."""

import html

import pandas as pd
import streamlit as st

from src import championship, rewrite, seasons
from src.charts import FALLBACK_COLOR
from views import logos, theme, title_replay
from views.text import surname

OWN_RULES = "This season's own"
REMOVE = "Take a driver out"
SWAP = "Swap two drivers"
VERDICT_STYLE = """<style>
.verdict { padding: 24px 28px; border-radius: 16px; container-type: inline-size; }
.verdict .name {
  font-size: clamp(32px, 9cqi, 56px); font-weight: 800; line-height: 1; letter-spacing: -0.02em;
  margin: 6px 0 14px;
}
.verdict .points { font-size: 28px; font-weight: 700; }
@media (prefers-reduced-motion: no-preference) {
  .verdict { animation: verdict-in 0.55s cubic-bezier(0.2, 0.8, 0.2, 1) backwards; }
}
@keyframes verdict-in {
  from { clip-path: inset(0 100% 0 0 round 16px); } to { clip-path: inset(0); }
}
</style>"""
ROWS_STYLE = (
    title_replay.STYLE
    + f"""
.rows {{ max-width: none; }}
.rows li {{ grid-template-columns: 24px 100px 1fr 40px 72px; }}
.moved {{ font-size: 13px; color: {theme.SECONDARY_TEXT}; white-space: nowrap; }}
.moved.changed {{ color: inherit; font-weight: 700; }}
"""
)
# The rows stay on the page between changes, so each driver slides to the new place.
ROWS_SCRIPT = """
export default function ({ data, parentElement }) {
  const rows = parentElement.querySelector(".rows");
  rows.items ??= new Map();
  const top = Math.max(1, ...data.map((driver) => driver.points));
  const listed = new Set(data.map((driver) => driver.code));
  for (const [code, item] of rows.items) {
    if (!listed.has(code)) { item.remove(); rows.items.delete(code); }
  }
  rows.style.height = `${data.length * 26}px`;
  data.forEach((driver, place) => {
    let item = rows.items.get(driver.code);
    if (!item) {
      item = document.createElement("li");
      item.innerHTML = '<span class="place"></span><span class="name"></span>'
        + '<span><span class="bar" style="width:0"></span></span>'
        + '<span class="points"></span><span class="moved"></span>';
      rows.append(item);
      rows.items.set(driver.code, item);
      item.style.transform = `translateY(${place * 26}px)`;
      item.getBoundingClientRect();
    }
    item.style.transform = `translateY(${place * 26}px)`;
    item.querySelector(".place").textContent = driver.place;
    item.querySelector(".name").textContent = driver.name;
    item.querySelector(".points").textContent = driver.points;
    const bar = item.querySelector(".bar");
    bar.style.background = driver.color;
    bar.style.width = `${(driver.points / top) * 100}%`;
    const moved = item.querySelector(".moved");
    moved.textContent = driver.moved;
    moved.classList.toggle("changed", /[▲▼]/.test(driver.moved));
  });
}
"""


def moved_text(place: int, real: int | None) -> str:
    if real is None:
        return ""
    if place == real:
        return "="
    return f"{'▲' if place < real else '▼'} was P{real}"


def standings_rows(real: pd.DataFrame, new: pd.DataFrame, colors: dict[str, str]) -> list[dict]:
    before = real.set_index("Driver")["Position"]
    return [
        {
            "code": row.Driver,
            "name": surname(row.Name),
            "color": colors.get(row.Team, FALLBACK_COLOR),
            "points": float(row.Points),
            "place": int(row.Position),
            "moved": moved_text(
                int(row.Position), int(before[row.Driver]) if row.Driver in before else None
            ),
        }
        for row in new.itertuples()
    ]


def verdict(word: str, first: pd.Series, was: pd.Series, colors: dict[str, str]) -> str:
    color = colors.get(first["Team"], FALLBACK_COLOR)
    fill, ink = logos.tile(color)
    same = first["Driver"] == was["Driver"]
    note = "As in real life" if same else f"In real life it was {was['Name']}, on {was['Points']:g}"
    return (
        f'{VERDICT_STYLE}<div class="verdict" style="background:{fill};color:{ink}">'
        f"<div>{word if same else 'New ' + word.lower()}</div>"
        f'<div class="name">{html.escape(first["Name"])}</div>'
        f'<div class="points">{first["Points"]:g} points</div><div>{html.escape(note)}</div></div>'
    )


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


def rewrite_view(season: seasons.Season, after: int, colors: dict[str, str]) -> None:
    changes = st.session_state.setdefault(f"rewrite:{season.year}", [])
    controls, outcome = st.columns([2, 3], gap="large")
    with controls:
        st.subheader("Change history")
        choice = st.selectbox(
            "Points system",
            [OWN_RULES, *rewrite.PAST_SYSTEMS],
            key=f"rewrite_system-{season.year}",
        )
        system = None if choice == OWN_RULES else choice
        with st.container(border=True):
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
    word = "Champion" if after == season.schedule["Round"].max() else "Leader"
    with outcome:
        st.html(verdict(word, new.iloc[0], real.iloc[0], colors))
        component = st.components.v2.component(
            "rewritten_standings", html='<ol class="rows"></ol>', css=ROWS_STYLE, js=ROWS_SCRIPT
        )
        component(key=f"rewritten_standings-{season.year}", data=standings_rows(real, new, colors))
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
