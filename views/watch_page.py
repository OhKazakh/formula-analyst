"""Past races worth watching, ranked without giving any result away."""

import pandas as pd
import streamlit as st

from src import races, watch
from views import data

SHOWN = 20
ALL_SEASONS = "All seasons"


@st.cache_data(show_spinner="Ranking the races, once", max_entries=1)
def ranked_races(bundle_version: str) -> pd.DataFrame:
    rows = []
    for saved in races.saved_races().itertuples():
        race = races.read_race(saved.Path, telemetry=False)
        # A handful of laps behind the safety car isn't a race to rate.
        if race.total_laps < 10:
            continue
        stats = watch.race_stats(race.laps, race.total_laps)
        rows.append({"Season": saved.Year, "Grand Prix": saved.EventName} | stats)
    # Ranked once over everything, so a season's list keeps the same reasons.
    return watch.rank(pd.DataFrame(rows))


def render() -> None:
    st.title("Races worth watching")
    st.write("Past races, best to watch first. No results here.")
    table = ranked_races(data.bundle_version())
    if table.empty:
        st.info("No races are saved yet.")
        return
    years = sorted(table["Season"].unique().tolist(), reverse=True)
    year = st.selectbox("Season", [ALL_SEASONS, *years], width=200)
    if year != ALL_SEASONS:
        table = table[table["Season"] == year]
    table = table.head(SHOWN)
    st.warning(
        "The replay's page shows the result at the top. Look away until the race starts playing.",
        icon=":material/visibility_off:",
    )
    # A list, not a table: on a phone a table cuts the reasons off.
    lines = []
    for row in table.to_dict("records"):
        name, slug = row["Grand Prix"], races.slugify(row["Grand Prix"])
        link = f"./?season={row['Season']}&race={slug}&tab=replay"
        lines.append(
            f"1. **{row['Season']} {name.removesuffix(' Grand Prix')}** · [Watch]({link})  \n"
            f"   {row['Why']}"
        )
    st.markdown("\n".join(lines))
    st.caption(
        "Ranked on overtakes, changes of lead and how close the finish was. Only passes on the "
        "track count, worked out from the order at the end of each lap, so a pass undone on the "
        "same lap is missed. Lap 1, pit stops, retirements and laps under a safety car or red "
        "flag don't count."
    )
