import pandas as pd
import streamlit as st

from src import championship, seasons
from views import data
from views.state import favourite


def side(season: seasons.Season, name: str, upto_round: int) -> pd.DataFrame:
    """One season's half of the table, indexed by round."""
    table = championship.season_points(season.results, name, upto_round).set_index("Round")
    events = [season.event_name(r).removesuffix(" Grand Prix") for r in table.index]
    return pd.DataFrame(
        {
            f"{season.year} race": events,
            f"{season.year} points": table["Points"],
            f"{season.year} total": table["Total"],
        },
        index=table.index,
    )


def compare_view(season: seasons.Season, after: int, bundle_version: str) -> None:
    standings = championship.standings(season.results, after)
    names = standings["Name"].tolist()
    liked = standings.loc[standings["Driver"] == favourite(), "Name"]
    name = st.selectbox(
        "Driver",
        names,
        index=names.index(liked.iloc[0]) if not liked.empty else 0,
        key=f"compare-driver-{season.year}-{favourite() or ''}",
    )
    others = [
        year
        for year in sorted(data.bundled_seasons(bundle_version), reverse=True)
        if year != season.year
        and data.season(year, bundle_version).completed_rounds
        and (data.season(year, bundle_version).results["Name"] == name).any()
    ]
    if not others:
        st.info(f"{name} has no other season to compare with.")
        return
    year = st.selectbox(
        "Compare with",
        others,
        index=next((i for i, other in enumerate(others) if other < season.year), 0),
        key=f"compare-season-{season.year}-{name}",
    )
    other = data.season(year, bundle_version)
    # The other season is shown in full, so it's clear where the driver ended up.
    halves = {season.year: (season, after), year: (other, max(other.completed_rounds))}
    st.plotly_chart(
        championship.comparison_figure(
            {
                str(key): championship.season_points(value.results, name, upto)
                for key, (value, upto) in halves.items()
            }
        ),
        config={"displayModeBar": False},
    )
    table = pd.concat([side(value, name, upto) for value, upto in halves.values()], axis=1)
    table = table.sort_index().rename_axis("Round").reset_index()
    st.dataframe(
        table.style.format(
            {column: "{:g}" for column in table if column.endswith(("points", "total"))},
        ),
        # A Styler's na_rep doesn't reach Streamlit's grid, which prints "None" on its own.
        placeholder="–",
        hide_index=True,
        width="stretch",
        height=35 * (len(table) + 1) + 3,
    )
    st.caption(
        "Race and sprint points by round number, so the two columns can be different races. "
        "Sprints and the fastest-lap point differ between seasons."
    )
