"""One driver's season: their results, their record against their teammate, their best races."""

import html

import pandas as pd
import streamlit as st

from src import championship, driver, races, seasons, teammates
from src.charts import FALLBACK_COLOR
from views import data, hero, tables
from views.championship import pick_season
from views.links import race_href, requested, requested_int
from views.state import favourite, initial, remembered_season
from views.teammates import quicker
from views.text import surname

STYLE = """<style>
.hero .season { display: flex; flex-direction: column; height: 100%; min-height: 200px; }
.hero .bars { flex: 1; display: flex; gap: 3px; }
.hero .round {
  flex: 1; min-width: 0; display: flex; flex-direction: column; justify-content: flex-end;
  text-align: center; font-size: 11px; font-weight: 700; line-height: 1.5;
  color: inherit !important; text-decoration: none !important;
}
.hero .bar { background: var(--ink); opacity: 0.35; border-radius: 3px 3px 0 0; min-height: 3px; }
.hero .podium .bar { opacity: 1; }
.hero .bar { transition: opacity 0.15s; }
.hero .round:is(:hover, :focus-visible) .bar { opacity: 0.7; }
.hero .round:focus-visible { outline-color: var(--ink); }
@container (max-width: 640px) {
  .hero .bars { gap: 2px; }
  .hero .round { font-size: 10px; letter-spacing: -0.04em; }
}
.hero .season .label { border-top: 2px solid; padding-top: 8px; }
@media (prefers-reduced-motion: no-preference) {
  .hero:has(.season) { animation: card-in 0.55s cubic-bezier(0.2, 0.8, 0.2, 1) backwards; }
  .hero:has(.season) :is(.title, .winner, .facts > div) {
    animation: rise 0.45s ease-out 0.15s backwards;
  }
  .hero:has(.season) .facts > div:nth-child(2) { animation-delay: 0.22s; }
  .hero:has(.season) .facts > div:nth-child(3) { animation-delay: 0.29s; }
  .hero .round {
    animation: grow 0.5s cubic-bezier(0.2, 0.8, 0.2, 1) calc(0.2s + var(--at) * 25ms) backwards;
  }
  /* These two outlive a change of driver, and only a new animation name plays them again. */
  .st-key-driver-body { animation: rise-WHO 0.45s ease-out 0.2s backwards; }
  .st-key-driver-body .scatterlayer { animation: draw-WHO 1.1s ease-in-out 0.3s backwards; }
}
@keyframes card-in { from { clip-path: inset(0 100% 0 0 round 16px); } to { clip-path: inset(0); } }
@keyframes rise { from { opacity: 0; transform: translateY(14px); } }
@keyframes grow { from { clip-path: inset(100% 0 0 0); } to { clip-path: inset(0); } }
@keyframes rise-WHO { from { opacity: 0; transform: translateY(14px); } }
@keyframes draw-WHO {
  from { clip-path: inset(-10px 100% -10px -10px); } to { clip-path: inset(-10px); }
}
</style>"""


def season_bars(
    finishes: pd.Series, events: list[str], who: str, year: int, saved: set[str]
) -> str:
    """Every Grand Prix finish as a bar, the taller the better, for the side of the card."""
    lowest = max(finishes.max(), 20)
    bars = []
    for at, (place, event) in enumerate(zip(finishes, events, strict=True)):
        if pd.isna(place):
            mark, result, height = "", "did not race", None
        elif place == 0:
            mark, result, height = "×", "not classified", 0
        else:
            mark, result = f"{place:g}", f"P{place:g}"
            height = (lowest + 1 - place) / lowest * 88
        bar = "" if height is None else f'<div class="bar" style="height:{height:.0f}%"></div>'
        spoken = html.escape(f"{event}: {result}")
        podium = " podium" if 1 <= place <= 3 else ""
        # Without lap timing there is no race page to open.
        href = f' href="{html.escape(race_href(year, event))}"' if event in saved else ""
        bars.append(
            f'<a class="round{podium}"{href} target="_self" '
            f'style="--at:{at}" title="{spoken}" aria-label="{spoken}">{mark}{bar}</a>'
        )
    return (
        f'{STYLE.replace("WHO", who)}<div class="aside"><div class="season">'
        f'<div class="bars">{"".join(bars)}</div>'
        '<div class="label">Finish in every Grand Prix, podiums in solid, × not classified</div>'
        "</div></div>"
    )


def render() -> None:
    # Read before the address is rewritten below.
    wanted_season, wanted_driver = requested_int("season"), requested("who")
    bundle_version = data.bundle_version()
    years = [
        year
        for year in sorted(data.bundled_seasons(bundle_version), reverse=True)
        if data.season(year, bundle_version).completed_rounds
    ]
    if not years:
        st.title("Driver")
        st.info("No races have been run yet.")
        return

    def choose_year() -> int:
        wanted = remembered_season() or wanted_season
        return years.index(wanted) if wanted in years else 0

    left, right = st.columns(2)
    with left:
        year = pick_season("driver_season", years, choose_year)
    season = data.season(year, bundle_version)
    after = season.completed_rounds[-1]
    standings = championship.standings(season.results, after).set_index("Driver")
    codes = standings.index.tolist()

    def choose_driver() -> str:
        return next((code for code in (wanted_driver, favourite()) if code in codes), codes[0])

    picker = f"driver_who-{year}"
    default = initial(picker, choose_driver, year)
    code = right.selectbox(
        "Driver",
        codes,
        index=codes.index(default),
        format_func=lambda code: standings.at[code, "Name"],
        key=picker,
    )
    st.query_params.from_dict({"season": str(year), "who": code})
    row = standings.loc[code]
    color = championship.team_colors(season.results, season.driver_styles).get(
        row["Team"], FALLBACK_COLOR
    )
    counts = driver.totals(season.results, code, after)
    finishes = driver.finishes(season.results, code, after)
    events = [season.event_name(number) for number in finishes.index]
    sessions = data.bundled_sessions(bundle_version)
    raced = sessions[(sessions["Year"] == year) & (sessions["Session"] == races.RACE)]
    saved = set(raced["EventName"])
    hero.show(
        row["Name"],
        f"{year} season, after round {after} · {season.event_name(after)}",
        color,
        [hero.place("Championship", f"P{row['Position']}", row["Team"], color, row["Team"])],
        [
            (f"{row['Points']:g}", "points"),
            (str(counts["wins"]), "Grand Prix win" if counts["wins"] == 1 else "Grand Prix wins"),
            (str(counts["podiums"]), "podium" if counts["podiums"] == 1 else "podiums"),
        ],
        season_bars(finishes, events, f"{code}-{year}", year, saved),
    )
    with st.container(key="driver-body"):
        body(season, standings, code, after, bundle_version)


def body(
    season: seasons.Season, standings: pd.DataFrame, code: str, after: int, bundle_version: str
) -> None:
    row = standings.loc[code]
    st.header("Points over the season")
    line = championship.season_points(season.results, row["Name"], after)
    figure = championship.comparison_figure({row["Name"]: line}).update_layout(showlegend=False)
    st.plotly_chart(figure, config={"displayModeBar": False})

    st.header("Against their teammate")
    table = driver.against_teammates(
        teammates.head_to_head(
            season.results, data.season_qualifying(season.year, bundle_version), after
        ),
        code,
    )
    if table.empty:
        st.info("No teammate to compare with.")
    for pair in table.itertuples():
        mate = standings.at[pair.Teammate, "Name"]
        races = "race" if pair.Rounds == 1 else "races"
        st.subheader(f"{surname(mate)} · {pair.Rounds} {races} together")
        for column, (label, value) in zip(
            st.columns(4),
            [
                ("Qualified ahead", f"{pair.QualiAhead}–{pair.QualiBehind}"),
                ("Finished ahead", f"{pair.RaceAhead}–{pair.RaceBehind}"),
                ("Points", f"{pair.Points:g}–{pair.TeammatePoints:g}"),
                ("Quicker over a lap", quicker(pair)),
            ],
            strict=True,
        ):
            column.metric(label, value)

    st.header("Best races")
    best = driver.best_races(season.results, code, after)
    if best.empty:
        st.info("No classified finish yet.")
        return
    tables.show(
        pd.DataFrame(
            {
                "Round": best["Round"].tolist(),
                "Grand Prix": [season.event_name(number) for number in best["Round"]],
                "Finish": [f"P{position:g}" for position in best["Position"]],
                "Points": best["Points"].tolist(),
            }
        )
    )
    st.caption("Highest Grand Prix finishes. Points on this table leave out that round's sprint.")
