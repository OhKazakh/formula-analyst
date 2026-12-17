import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import analysis, circuits, races
from src.charts import ACCENT, NEUTRAL, finish
from views import data
from views.links import requested
from views.state import initial, remembered_season
from views.text import listing, plural


@st.cache_data(show_spinner=False)
def winners(bundle_version: str) -> pd.DataFrame:
    years = data.bundled_seasons(bundle_version)
    return circuits.held(data.season(year, bundle_version) for year in years)


@st.cache_data(show_spinner=False, max_entries=64)
def history(circuit: str, bundle_version: str) -> pd.DataFrame:
    return circuits.history(winners(bundle_version), circuit)


def headline(table: pd.DataFrame) -> str:
    wins = table["Name"].value_counts()
    if len(table) == 1:
        only = table.iloc[0]
        return f"One Grand Prix here so far, won by **{only['Name']}** in {only['Year']}."
    leaders = sorted(wins[wins == wins.iloc[0]].index)
    if wins.iloc[0] == 1:
        return f"{plural(len(table), 'Grand Prix', 'Grands Prix')} here, each with its own winner."
    names = listing([f"**{name}**" for name in leaders])
    each = " each" if len(leaders) > 1 else ""
    return (
        f"{plural(len(table), 'Grand Prix', 'Grands Prix')} here. {names} won the most, "
        f"with {wins.iloc[0]}{each}."
    )


def share(count: int, total: int) -> str:
    return f"{count} of {total}" if total else "–"


def key_numbers(table: pd.DataFrame) -> None:
    timed = table.dropna(subset=["Stops"])
    stops = circuits.usual_stops(table)
    left, middle, right = st.columns(3)
    poles = int((table["Grid"] == 1).sum())
    left.metric(
        "Pole-to-win rate",
        f"{poles / len(table):.0%}",
        help=f"The car starting first won {share(poles, len(table))} Grands Prix here.",
    )
    cars = int(timed["SafetyCar"].astype(bool).sum())
    middle.metric(
        "Races with a safety car",
        share(cars, len(timed)),
        help="Full safety cars, from the races with saved lap timing. Virtual ones aren't counted.",
    )
    right.metric(
        "Usual pit stops",
        "–" if stops is None else f"{stops:g}",
        help=(
            "Tyre stops per car that ran the distance, in the median dry race without a red "
            "flag. Tyres changed under a red flag aren't counted."
        ),
    )


def notes(row) -> str:
    parts = []
    if row.Wet is True:
        parts.append("Wet")
    if row.RedFlag is True:
        parts.append("Red flag")
    if (row.Year, row.EventName) in circuits.OTHER_LAYOUTS:
        parts.append(circuits.OTHER_LAYOUTS[(row.Year, row.EventName)])
    if pd.isna(row.Stops):
        parts.append("No lap timing saved")
    return " · ".join(parts)


def winners_table(table: pd.DataFrame) -> None:
    newest = table.iloc[::-1]
    shown = pd.DataFrame(
        {
            "Year": newest["Year"].astype(str),
            "Grand Prix": newest["EventName"].str.removesuffix(" Grand Prix"),
            "Winner": newest["Name"],
            "Team": newest["Team"],
            "Started": [
                "Pit lane" if grid == 0 else "Pole" if grid == 1 else f"P{grid}"
                for grid in newest["Grid"]
            ],
            "Safety car laps": newest["SafetyCarLaps"].astype("Int64"),
            "Stops": newest["Stops"].map(lambda s: None if pd.isna(s) else f"{s:g}"),
            "Fastest lap": newest["FastestLap"].map(
                lambda s: None if pd.isna(s) else analysis.format_seconds(s)
            ),
            "By": newest["FastestDriver"],
            "Note": [notes(row) for row in newest.itertuples()],
        }
    )
    st.dataframe(
        shown,
        placeholder="–",
        hide_index=True,
        width="stretch",
        height=35 * (len(shown) + 1) + 3,
        column_config={
            "Stops": st.column_config.TextColumn(help="Median tyre stops per finishing car"),
        },
    )


def fastest_laps_figure(table: pd.DataFrame) -> go.Figure | None:
    timed = table.dropna(subset=["FastestLap"])
    comparable = [
        key not in circuits.OTHER_LAYOUTS
        for key in zip(timed["Year"], timed["EventName"], strict=True)
    ]
    timed = timed[comparable]
    if len(timed) < 2:
        return None
    wet = timed["Wet"].astype(bool)
    figure = go.Figure()
    for name, rows, color in (("Dry", ~wet, ACCENT), ("Wet", wet, NEUTRAL)):
        part = timed[rows]
        if part.empty:
            continue
        figure.add_trace(
            go.Scatter(
                x=part["Year"],
                y=part["FastestLap"],
                name=name,
                mode="markers",
                marker={"size": 11, "color": color},
                customdata=[
                    [analysis.format_seconds(seconds), driver, event]
                    for seconds, driver, event in zip(
                        part["FastestLap"], part["FastestDriver"], part["EventName"], strict=True
                    )
                ],
                hovertemplate=(
                    "%{x} %{customdata[2]}<br>%{customdata[0]}, %{customdata[1]}<extra></extra>"
                ),
            )
        )
    figure.update_xaxes(dtick=1, tickformat="d")
    figure.update_yaxes(title="Fastest race lap (s)")
    return finish(figure, 340, legend={"orientation": "h", "y": 1.15, "x": 0})


def default_circuit(table: pd.DataFrame, names: list[str]) -> int:
    wanted = {races.slugify(name): name for name in names}.get(requested("circuit"))
    if wanted is None:
        season = remembered_season()
        recent = table[table["Year"] == season] if season in set(table["Year"]) else table
        wanted = recent["Circuit"].iloc[-1]
    return names.index(wanted)


def render() -> None:
    bundle_version = data.bundle_version()
    st.title("Circuits")
    if not data.bundled_seasons(bundle_version):
        st.info("No races have been run yet.")
        return
    everything = winners(bundle_version)
    names = sorted(everything["Circuit"].unique())
    picker = "circuit"
    circuit = st.selectbox(
        "Circuit",
        names,
        index=initial(picker, lambda: default_circuit(everything, names)),
        key=picker,
    )
    st.query_params.from_dict({"circuit": races.slugify(circuit)})

    with st.spinner(f"Reading the races at {circuit}"):
        table = history(circuit, bundle_version)
    st.markdown(headline(table))
    key_numbers(table)

    st.header("Who won here")
    winners_table(table)
    st.caption(
        f"Grands Prix from {int(everything['Year'].min())} to {int(everything['Year'].max())}, "
        "sprints not included. Races are matched by where they were run, so a circuit keeps its "
        "history when the race changes its name, and shows both races of a double-header."
    )

    st.header("How quick is it?")
    figure = fastest_laps_figure(table)
    if figure is None:
        st.info("There aren't two races here with comparable lap times yet.")
        return
    data.show(figure)
    st.caption(
        "The fastest lap of each race. Regulations, fuel, tyres and small changes to the track "
        "move it between years as much as the cars do."
    )
