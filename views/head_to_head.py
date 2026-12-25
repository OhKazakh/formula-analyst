import html

import pandas as pd
import streamlit as st

from src import championship, head_to_head, seasons
from src.charts import FALLBACK_COLOR, rgb
from views import data, logos, tables, theme
from views.links import driver_href, requested, requested_int
from views.ruler import pick_season
from views.state import driver_code, favourite, initial, remembered_season
from views.text import plural, surname

STYLE = f"""<style>
.h2h {{ container-type: inline-size; font-variant-numeric: tabular-nums; }}
.h2h-names {{
  display: grid; grid-template-columns: 1fr 1fr; border-radius: 16px; overflow: hidden;
}}
.h2h-side {{ padding: 28px 32px; min-width: 0; display: flex; flex-direction: column; }}
.h2h-side:last-child {{ text-align: right; }}
.h2h-side .name {{
  font-size: clamp(22px, 5.4cqi, 60px); font-weight: 800; line-height: 1; letter-spacing: -0.02em;
  overflow-wrap: anywhere;
}}
.h2h-side .team {{ font-size: 16px; margin-top: 8px; }}
.h2h-side .points {{
  font-size: clamp(48px, 12cqi, 128px); font-weight: 800; line-height: 0.9;
  letter-spacing: -0.04em; margin-top: auto; padding-top: 32px;
}}
.h2h-row {{ padding: 18px 0 0; }}
.h2h-row .line {{
  display: grid; grid-template-columns: 1fr auto 1fr; align-items: baseline; gap: 12px;
}}
.h2h-row .value {{ font-size: 28px; font-weight: 700; white-space: nowrap; }}
.h2h-row .value:last-child {{ text-align: right; }}
.h2h-row .label {{ text-align: center; font-size: 15px; color: {theme.SECONDARY_TEXT}; }}
.h2h-row .bars {{ display: grid; grid-template-columns: 1fr 1fr; gap: 4px; margin-top: 6px; }}
.h2h-row .half {{ height: 10px; background: {theme.SURFACE}; display: flex; }}
.h2h-row .half:first-child {{ justify-content: flex-end; border-radius: 5px 0 0 5px; }}
.h2h-row .half:last-child {{ border-radius: 0 5px 5px 0; }}
.h2h-row .bar {{ border-radius: inherit; box-shadow: inset 0 0 0 1px {theme.SECONDARY_TEXT}; }}
@container (max-width: 640px) {{
  .h2h-side {{ padding: 20px 16px; }}
  .h2h-side .team {{ font-size: 13px; }}
  .h2h-row .value {{ font-size: 20px; }}
  .h2h-row .label {{ font-size: 13px; }}
}}
@media (prefers-reduced-motion: no-preference) {{
  .h2h-side {{ animation: from-left 0.5s cubic-bezier(0.2, 0.8, 0.2, 1) backwards; }}
  .h2h-side:last-child {{ animation-name: from-right; }}
  .h2h-row .bar {{ animation: widen 0.7s ease-out 0.3s backwards; }}
}}
@keyframes from-left {{ from {{ transform: translateX(-100%); }} }}
@keyframes from-right {{ from {{ transform: translateX(100%); }} }}
@keyframes widen {{ from {{ width: 0; }} }}
</style>"""
# The gap in seconds that fills a side of its bar.
FULL_QUALI_GAP = 0.5
FULL_PACE_GAP = 1.0
# Streamlit drops the pickers' state when you leave the page, so the pair is kept here.
PAIR = "shared:h2h"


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


def gap_shares(gap: float | None, full: float) -> tuple[float, float]:
    size = min(abs(gap or 0) / full, 1)
    return (size, 0) if (gap or 0) < 0 else (0, size)


def count_shares(first: float, second: float) -> tuple[float, float]:
    total = first + second
    return (first / total, second / total) if total else (0, 0)


def side_colors(first: str, second: str) -> tuple[str, str]:
    """Teammates share a colour, so the second one gets a pale version of it."""
    if first != second or not first.startswith("#"):
        return first, second
    pale = "".join(f"{round(channel * 0.35 + 255 * 0.65):02X}" for channel in rgb(second))
    return first, f"#{pale}"


def scoreboard(
    summary: head_to_head.Summary,
    names: tuple[str, str],
    teams: tuple[str, str],
    colors: tuple[str, str],
    hrefs: tuple[str, str],
) -> str:
    tiles = [logos.tile(color) for color in side_colors(*colors)]
    sides = "".join(
        f'<div class="h2h-side" style="background:{fill};color:{ink}">'
        f'<div class="name"><a href="{html.escape(href)}" target="_self" '
        f'style="color:inherit;text-decoration:none">{html.escape(name)}</a></div>'
        f'<div class="team">{html.escape(team)}</div>'
        f'<div class="points">{points:g}</div><div class="team">points</div></div>'
        for name, href, team, points, (fill, ink) in zip(
            names, hrefs, teams, summary.points, tiles, strict=True
        )
    )
    pace_label = "Race pace, quicker by"
    if summary.pace_races:
        pace_label += f" (median of {plural(summary.pace_races, 'race')})"
    rows = [
        ("Qualified ahead", map(str, summary.quali), count_shares(*summary.quali)),
        (
            "Qualifying, quicker by (median)",
            quicker_by(summary.quali_gap, 3),
            gap_shares(summary.quali_gap, FULL_QUALI_GAP),
        ),
        ("Finished ahead", map(str, summary.races), count_shares(*summary.races)),
        (pace_label, quicker_by(summary.pace, 2), gap_shares(summary.pace, FULL_PACE_GAP)),
    ]
    cells = ""
    for label, (left, right), shares in rows:
        bars = "".join(
            '<div class="half">'
            + (
                f'<div class="bar" style="width:{share:.0%};background:{fill}"></div>'
                if share
                else ""
            )
            + "</div>"
            for share, (fill, _) in zip(shares, tiles, strict=True)
        )
        cells += (
            f'<div class="h2h-row"><div class="line"><span class="value">{left}</span>'
            f'<span class="label">{label}</span><span class="value">{right}</span></div>'
            f'<div class="bars">{bars}</div></div>'
        )
    return f'{STYLE}<div class="h2h"><div class="h2h-names">{sides}</div>{cells}</div>'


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


def remember_pair(year: int) -> None:
    st.session_state[f"{PAIR}-{year}"] = tuple(
        st.session_state[f"h2h_{side}-{year}"] for side in "ab"
    )


def default_pair(season: seasons.Season, drivers: list[str], year: int) -> tuple[str, str]:
    """The pair last picked, else the link's, else the favourite and teammate, else the top two."""
    if picked := st.session_state.get(f"{PAIR}-{year}"):
        return picked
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
    year = pick_season(picker, years, choose_year)
    season = data.season(year, bundle_version)
    standings = championship.standings(season.results, season.completed_rounds[-1])
    drivers = standings["Driver"].tolist()
    names = standings.set_index("Driver")["Name"]

    defaults = initial(f"h2h_a-{year}", lambda: default_pair(season, drivers, year), year)
    left, right = st.columns(2)
    first = left.selectbox(
        "Driver",
        drivers,
        index=drivers.index(defaults[0]),
        format_func=names.get,
        key=f"h2h_a-{year}",
        on_change=remember_pair,
        args=(year,),
    )
    second = right.selectbox(
        "Against",
        drivers,
        index=drivers.index(defaults[1]),
        format_func=names.get,
        key=f"h2h_b-{year}",
        on_change=remember_pair,
        args=(year,),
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
        teams = standings.set_index("Driver")["Team"]
        colors = tuple(
            season.driver_styles.get(code, {}).get("color", FALLBACK_COLOR)
            for code in (first, second)
        )
        hrefs = (driver_href(year, first), driver_href(year, second))
        st.html(scoreboard(summary, pair, (teams[first], teams[second]), colors, hrefs))
        note = (
            "Qualifying counts the Grands Prix both set a time in, and the gap "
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
    tables.show(
        shown,
    )
