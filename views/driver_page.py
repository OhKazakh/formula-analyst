"""One driver's season: their results, their record against their teammate, their best races."""

import streamlit as st

from src import championship, driver, teammates
from src.charts import FALLBACK_COLOR
from views import data, hero
from views.championship import pick_season
from views.links import requested, requested_int
from views.state import favourite, initial, remembered_season
from views.teammates import quicker
from views.text import surname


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
    )

    st.header("Points over the season")
    line = championship.season_points(season.results, row["Name"], after)
    figure = championship.comparison_figure({row["Name"]: line}).update_layout(showlegend=False)
    st.plotly_chart(figure, config={"displayModeBar": False})

    st.header("Against their teammate")
    table = driver.against_teammates(
        teammates.head_to_head(season.results, data.season_qualifying(year, bundle_version), after),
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
    st.dataframe(
        {
            "Round": best["Round"].tolist(),
            "Grand Prix": [season.event_name(number) for number in best["Round"]],
            "Finish": [f"P{position:g}" for position in best["Position"]],
            "Points": best["Points"].tolist(),
        },
        hide_index=True,
        width="stretch",
    )
    st.caption("Highest Grand Prix finishes. Points on this table leave out that round's sprint.")
