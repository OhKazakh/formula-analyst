import html

import pandas as pd
import streamlit as st

from src import championship, head_to_head, seasons
from views import data, theme
from views.links import requested, requested_int
from views.state import driver_code, favourite, initial, remembered_season
from views.text import plural, surname

STYLE = f"""<style>
.h2h {{ display: flex; flex-direction: column; gap: 8px; }}
.h2h-row {{
  display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; gap: 12px;
  background: {theme.SURFACE}; border-radius: 10px; padding: 10px 16px;
}}
.h2h-row .value {{ font-size: 24px; font-weight: 600; font-variant-numeric: tabular-nums; }}
.h2h-row .value:last-child {{ text-align: right; }}
.h2h-row .label {{
  text-align: center; font-size: 14px; color: {theme.SECONDARY_TEXT}; max-width: 220px;
}}
.h2h-row.names .value {{ font-size: 18px; }}
@media (max-width: 640px) {{
  .h2h-row {{ padding: 8px 10px; gap: 8px; }}
  .h2h-row .value {{ font-size: 19px; }}
  .h2h-row.names .value {{ font-size: 15px; }}
  .h2h-row .label {{ font-size: 12px; max-width: 120px; }}
}}
</style>"""


@st.cache_data(show_spinner=False, max_entries=64)
def race_paces(
    year: int, rounds: tuple[int, ...], first: str, second: str, bundle_version: str
) -> dict[int, float]:
    return head_to_head.race_paces(year, rounds, first, second)


def quicker_by(gap: float | None, decimals: int) -> tuple[str, str]:
    """The gap as text on the side of whoever was quicker; a negative gap favours the first."""
    if gap is None:
        return "–", "–"
    text = f"{abs(gap):.{decimals}f} s"
    if round(gap, decimals) == 0:
        return "Level", "Level"
    return (text, "") if gap < 0 else ("", text)


def scoreboard(summary: head_to_head.Summary, names: tuple[str, str]) -> str:
    pace_label = "Race pace, quicker by"
    if summary.pace_races:
        pace_label += f" (median of {plural(summary.pace_races, 'race')})"
    rows = [
        ("Qualified ahead", *map(str, summary.quali)),
        ("Qualifying, quicker by (median)", *quicker_by(summary.quali_gap, 3)),
        ("Finished ahead", *map(str, summary.races)),
        (pace_label, *quicker_by(summary.pace, 2)),
        ("Points", *(f"{points:g}" for points in summary.points)),
    ]
    cells = [
        '<div class="h2h-row names">'
        f'<span class="value">{html.escape(names[0])}</span><span class="label">vs</span>'
        f'<span class="value">{html.escape(names[1])}</span></div>'
    ] + [
        f'<div class="h2h-row"><span class="value">{left}</span>'
        f'<span class="label">{label}</span><span class="value">{right}</span></div>'
        for label, left, right in rows
    ]
    return f'{STYLE}<div class="h2h">{"".join(cells)}</div>'


def context_line(summary: head_to_head.Summary, names: tuple[str, str], year: int) -> str:
    first, second = (surname(name) for name in names)
    if not summary.shared:
        return f"{first} and {second} never raced in the same Grand Prix in {year}."
    text = f"They were both entered in {plural(summary.shared, 'Grand Prix', 'Grands Prix')}"
    if not summary.teammates:
        text += ", never as teammates."
    elif summary.teammates == summary.shared:
        text += ", all as teammates."
    else:
        text += f", {summary.teammates} of them as teammates."
    return text


def round_table(table: pd.DataFrame, codes: tuple[str, str]) -> pd.DataFrame:
    def position(value: float) -> str | None:
        return None if pd.isna(value) else f"P{int(value)}"

    def pace(gap: float) -> str | None:
        if pd.isna(gap):
            return None
        if round(gap, 2) == 0:
            return "Level"
        return f"{codes[0] if gap < 0 else codes[1]} by {abs(gap):.2f} s"

    def teams(row) -> str:
        entered = [team for team in (row.TeamA, row.TeamB) if isinstance(team, str)]
        return " / ".join(dict.fromkeys(entered))

    first, second = codes
    return pd.DataFrame(
        {
            "Round": table["Round"],
            "Grand Prix": table["Event"].str.removesuffix(" Grand Prix"),
            f"{first} quali": table["QualiA"].map(position),
            f"{second} quali": table["QualiB"].map(position),
            f"{first} race": table["FinishA"],
            f"{second} race": table["FinishB"],
            "Race pace": table["Pace"].map(pace),
            f"{first} points": table["PointsA"].map(lambda p: None if pd.isna(p) else f"{p:g}"),
            f"{second} points": table["PointsB"].map(lambda p: None if pd.isna(p) else f"{p:g}"),
            "Team": [teams(row) for row in table.itertuples()],
        }
    )


def default_pair(season: seasons.Season, drivers: list[str], year: int) -> tuple[str, str]:
    """The link's drivers, else the favourite against their main teammate, else the top two."""
    linked = requested_int("season") == year
    first = driver_code(requested("a")) if linked else ""
    second = driver_code(requested("b")) if linked else ""
    if first not in drivers:
        first = favourite() if favourite() in drivers else drivers[0]
    if second not in drivers or second == first:
        second = next(driver for driver in drivers if driver != first)
        if first == favourite():
            race = season.results
            mine = race.loc[race["Driver"] == first, ["Round", "Team"]]
            mates = race.merge(mine, on=["Round", "Team"])["Driver"]
            mates = mates[mates != first].value_counts()
            second = mates.index[0] if not mates.empty else second
    return first, second


def render() -> None:
    bundle_version = data.bundle_version()
    years = [
        year
        for year in sorted(data.bundled_seasons(bundle_version), reverse=True)
        if data.season(year, bundle_version).completed_rounds
    ]
    st.title("Driver head-to-head")
    if not years:
        st.info("No races have been run yet.")
        return

    def choose_year() -> int:
        wanted = remembered_season() or requested_int("season")
        return years.index(wanted) if wanted in years else 0

    picker = "h2h_season"
    year = st.selectbox("Season", years, index=initial(picker, choose_year), key=picker, width=120)
    season = data.season(year, bundle_version)
    standings = championship.standings(season.results, season.completed_rounds[-1])
    drivers = standings["Driver"].tolist()
    names = standings.set_index("Driver")["Name"]

    defaults = initial(f"h2h_defaults-{year}", lambda: default_pair(season, drivers, year), year)
    left, right = st.columns(2)
    first = left.selectbox(
        "Driver",
        drivers,
        index=drivers.index(defaults[0]),
        format_func=names.get,
        key=f"h2h_a-{year}",
    )
    second = right.selectbox(
        "Against",
        drivers,
        index=drivers.index(defaults[1]),
        format_func=names.get,
        key=f"h2h_b-{year}",
    )
    st.query_params.from_dict({"season": str(year), "a": first, "b": second})
    if first == second:
        st.info("Pick two different drivers.")
        return

    qualifying = data.season_qualifying(year, bundle_version)
    with st.spinner("Comparing their laps"):
        paces = race_paces(year, tuple(season.completed_rounds), first, second, bundle_version)
    table = head_to_head.rounds(season, qualifying, paces, first, second)
    summary = head_to_head.summarise(table)
    pair = (names[first], names[second])

    st.markdown(context_line(summary, pair, year))
    if summary.shared:
        st.html(scoreboard(summary, pair))
        note = (
            "Qualifying counts the Grands Prix both set a classified position in, and the gap "
            "is from the last part both reached. Finishes count only races both were classified "
            "in"
        )
        if summary.unfinished:
            note += f" ({plural(summary.unfinished, 'race')} left out for a DNF, DNS or DSQ)"
        note += (
            f". Race pace is the median gap over green-flag laps both completed, in races with at "
            f"least {head_to_head.MIN_SHARED_LAPS} such laps. Points include sprints."
        )
        if summary.teammates < summary.shared:
            note += " In different cars, the gaps say as much about the cars as the drivers."
        st.caption(note)

    st.header("Points over the season")
    last = season.completed_rounds[-1]
    st.plotly_chart(
        championship.comparison_figure(
            {name: championship.season_points(season.results, name, last) for name in pair}
        ),
        config={"displayModeBar": False},
    )

    st.header("Round by round")
    shown = round_table(table, (first, second))
    st.dataframe(
        shown,
        placeholder="–",
        hide_index=True,
        width="stretch",
        height=35 * (len(shown) + 1) + 3,
    )
