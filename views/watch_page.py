"""Past races worth watching, ranked without giving any result away."""

import html

import pandas as pd
import streamlit as st

from src import races, watch
from views import data, hero, theme
from views.text import plural

SHOWN = 20
ALL_SEASONS = "All seasons"
RED = "#E10600"
STYLE = f"""<style>
.hero .go {{
  display: inline-block; margin-top: 8px; padding: 10px 20px; border-radius: 999px;
  background: var(--ink); color: var(--team); font-weight: 700; text-decoration: none;
}}
.hero:has(.go) .winner .name {{ font-size: clamp(36px, 7cqi, 68px); }}
.races {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 14px; }}
.races a {{
  display: flex; flex-direction: column; padding: 18px; border-radius: 14px;
  background: {theme.SURFACE}; border: 1px solid light-dark(#E0DEDC, #2A2A34);
  color: inherit; text-decoration: none;
}}
.races a:hover {{ border-color: {RED}; }}
.races .top {{ display: flex; justify-content: space-between; height: 110px; }}
.races .rank {{ font-size: 40px; font-weight: 800; line-height: 0.9; letter-spacing: -0.04em; }}
.races img {{ width: 65%; height: 100%; object-fit: contain; object-position: right; }}
.races .name {{ font-size: 20px; font-weight: 700; line-height: 1.2; margin-top: 14px; }}
.races .why {{ font-size: 14px; color: {theme.SECONDARY_TEXT}; margin: 4px 0 auto; }}
.races .meter {{ font-size: 13px; margin-top: 10px; }}
.races .meter div {{
  height: 6px; margin-top: 4px; border-radius: 3px;
  background: linear-gradient({RED}, {RED}) 0 0 / var(--share) 100% no-repeat
    light-dark(#E0DEDC, #303037);
}}
@media (prefers-reduced-motion: no-preference) {{
  .races a {{ animation: race-in 0.45s ease-out calc(var(--at) * 40ms) backwards; }}
  .races .meter div {{ animation: fill 0.8s ease-out calc(0.2s + var(--at) * 40ms) backwards; }}
}}
@keyframes race-in {{ from {{ opacity: 0; transform: translateY(16px); }} }}
@keyframes fill {{ from {{ background-size: 0 100%, auto; }} }}
</style>"""


@st.cache_data(show_spinner="Ranking the races, once", max_entries=1)
def ranked_races(bundle_version: str) -> pd.DataFrame:
    rows = []
    for saved in races.saved_races().itertuples():
        race = races.read_race(saved.Path, telemetry=False)
        # A handful of laps behind the safety car isn't a race to rate.
        if race.total_laps < 10:
            continue
        stats = watch.race_stats(race.laps, race.total_laps)
        # Every fourth point still draws the circuit at the size of a card.
        track = race.track.iloc[::4]
        rows.append({"Season": saved.Year, "Grand Prix": saved.EventName, "Track": track} | stats)
    # Ranked once over everything, so a season's list keeps the same reasons.
    for row in rows:
        # A race saved without its circuit borrows the outline from the nearest year.
        if row["Track"].empty:
            same = [
                other
                for other in rows
                if other["Grand Prix"] == row["Grand Prix"] and not other["Track"].empty
            ]
            if same:
                row["Track"] = min(same, key=lambda other: abs(other["Season"] - row["Season"]))[
                    "Track"
                ]
    return watch.rank(pd.DataFrame(rows))


def replay_link(row: dict) -> str:
    slug = races.slugify(row["Grand Prix"])
    return f"./?season={row['Season']}&race={slug}&tab=replay&result=hidden"


def top_pick(row: dict) -> None:
    link = html.escape(replay_link(row))
    name = html.escape(f"{row['Season']} {row['Grand Prix']}")
    hero.show(
        "Watch this one first",
        row["Why"],
        RED,
        [
            f'<div class="name">{name}</div>'
            f'<a class="go lift" href="{link}" target="_self">Watch the replay</a>'
        ],
        [
            (str(row["Overtakes"]), "overtakes on track"),
            (str(row["LeadChanges"]), "lead change" if row["LeadChanges"] == 1 else "lead changes"),
        ],
        "" if row["Track"].empty else hero.track_map(row["Track"], RED),
    )


def cards(rows: list[dict], most: pd.Series) -> str:
    """The rest of the list. The bars compare each race with the busiest one of all."""
    shown = []
    for at, row in enumerate(rows):
        image = "" if row["Track"].empty else hero.track_image(row["Track"], RED)
        track = f'<img src="{image}" alt="">' if image else ""
        meters = "".join(
            f'<div class="meter">{plural(int(row[column]), noun)}'
            f'<div style="--share:{row[column] / max(most[column], 1):.0%}"></div></div>'
            for column, noun in (("Overtakes", "overtake"), ("LeadChanges", "lead change"))
        )
        name = html.escape(f"{row['Season']} {row['Grand Prix'].removesuffix(' Grand Prix')}")
        shown.append(
            f'<a class="lift" href="{html.escape(replay_link(row))}" target="_self" '
            f'style="--at:{at}">'
            f'<div class="top"><span class="rank">{at + 2}</span>{track}</div>'
            f'<div class="name">{name}</div><div class="why">{html.escape(row["Why"])}</div>'
            f"{meters}</a>"
        )
    return f'<div class="races">{"".join(shown)}</div>'


def render() -> None:
    st.title("Races worth watching")
    st.write(
        "Past races, best to watch first. No results here, and the replays open with theirs hidden."
    )
    table = ranked_races(data.bundle_version())
    if table.empty:
        st.info("No races are saved yet.")
        return
    most = table[["Overtakes", "LeadChanges"]].max()
    years = sorted(table["Season"].unique().tolist(), reverse=True)
    year = st.pills("Season", [ALL_SEASONS, *years], default=ALL_SEASONS, required=True)
    if year != ALL_SEASONS:
        table = table[table["Season"] == year]
    first, *rest = table.head(SHOWN).to_dict("records")
    st.html(STYLE)
    top_pick(first)
    st.html(cards(rest, most))
    st.caption(
        "Ranked on overtakes, changes of lead and how close the finish was. Only passes on the "
        "track count, worked out from the order at the end of each lap, so a pass undone on the "
        "same lap is missed. Lap 1, pit stops, retirements and laps under a safety car or red "
        "flag don't count."
    )
