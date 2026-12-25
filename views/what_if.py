import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import races, what_if
from src.charts import ACCENT, NEUTRAL, finish
from views import data
from views.data import show
from views.state import favourite, race_key
from views.text import listing

# From `python -m src.what_if` on the 2018-2026 data; rerun it after changing the model.
VALIDATION = (
    "Tested by hiding each of 5,456 real stints from 133 races and predicting it from the rest "
    "of its race, the model was off by 0.50 s on a typical lap (0.58 s if tyre wear is ignored), "
    "and a stint's average lap time by 0.31 s. So an answer for a stop moved five laps can "
    "easily be a second or two out. Moving every real stop by up to ten laps either way, the "
    "median answer was 2 s and 99 in 100 were under 17 s."
)


FINISH_HELP = (
    "Not validated. No race was run both ways, so nothing can confirm which cars would really "
    "have been passed or held up. Treat it as a rough guide."
)


def classified(race: races.Race, bundle_version: str) -> list[str]:
    if race.year not in data.bundled_seasons(bundle_version):
        return race.order
    results: pd.DataFrame = data.season(race.year, bundle_version).results
    official = results[
        (results["Round"] == race.round_number)
        & (results["Session"] == races.RACE)
        & results["Classified"]
    ]
    return official.sort_values("Position")["Driver"].tolist() if not official.empty else race.order


def stop_label(stop: what_if.Stop) -> str:
    return f"Lap {stop.lap}: {stop.before.title()} → {stop.after.title()}"


def change_text(seconds: float) -> str:
    if round(seconds, 1) == 0:
        return "about the same race time"
    return f"**{abs(seconds):.1f} s {'slower' if seconds > 0 else 'quicker'}**"


def lap_times_figure(result: what_if.WhatIf, stop: what_if.Stop, to: int) -> go.Figure:
    figure = go.Figure()
    for name, column, color, dash in (
        ("What happened", "Actual", NEUTRAL, "solid"),
        ("Estimate", "Estimated", ACCENT, "dot"),
    ):
        figure.add_trace(
            go.Scatter(
                x=result.laps["LapNumber"],
                y=result.laps[column],
                name=name,
                mode="lines",
                line={"color": color, "width": 2, "dash": dash},
                hovertemplate=f"{name} · lap %{{x}}<br>%{{y:.2f}} s<extra></extra>",
            )
        )
    figure.add_vline(x=stop.lap, line={"color": NEUTRAL, "width": 1, "dash": "dash"})
    figure.add_vline(x=to, line={"color": ACCENT, "width": 1, "dash": "dash"})
    figure.update_xaxes(title="Lap")
    figure.update_yaxes(title="Lap time (s)")
    return finish(figure, 380, legend={"orientation": "h", "y": 1.12, "x": 0})


def assumptions(model: what_if.Model, stop: what_if.Stop) -> str:
    wear = listing(
        [
            f"{max(model.wear[c], 0):.3f} s on the {c.lower()}"
            for c in dict.fromkeys([stop.before, stop.after])
        ]
    )
    return f"""**What this assumes**

- **Tyre wear** is a steady loss per lap of tyre age, measured from this race's clean laps: {wear}.
  No cliff, no warm-up, and a tyre doesn't care how hard it was pushed.
- **Fuel and track evolution** are measured lap by lap from how the whole field's times moved.
  The car is as heavy on lap 30 whichever tyres it's on, so moving a stop doesn't change them.
- **The pit stop** costs what it really cost, slow or quick. Moving it onto or off a safety car
  or VSC lap changes that by this race's median difference between the two.
- **Everything else stays as it was**: the other cars, their stops, the safety cars, and the
  driver's other stops. Traffic, undercuts and defending aren't modelled, and time gained before
  a safety car would in reality have been wiped out by it.
- **Some moves get no number**: one that runs a tyre older than anyone's in that race, one that
  swaps a green-flag stop for a safety car one when too few cars stopped under it to price it,
  and any that would change the race by more than a whole pit stop (25 s).
- **The finishing position is a rough guide, not a validated result.** It takes the time change
  off their time at the flag and counts the cars on the same lap they'd pass or fall behind,
  with the other cars assumed not to react. No race was ever run both ways, so it can't be
  tested.

{VALIDATION}"""


def choose_stop(
    race: races.Race,
    movable: dict[str, list[what_if.Stop]],
    name: str,
    moved_by: int = 5,
    linked: tuple[str, what_if.Stop, int] | None = None,
) -> tuple[str, what_if.Stop, int] | None:
    """The driver, the stop and the lap to move it to, or None once it has said why not."""
    drivers = [driver for driver, stops in movable.items() if stops]
    if not drivers:
        st.info("No tyre stops in this race can be moved.")
        return None

    first, first_stop, first_to = linked or (favourite(), None, None)
    left, right = st.columns(2)
    driver = left.selectbox(
        "Driver",
        drivers,
        index=drivers.index(first) if first in drivers else 0,
        key=race_key(race, f"{name}_driver"),
    )
    stop = right.selectbox(
        "Stop to move",
        movable[driver],
        index=movable[driver].index(first_stop) if driver == first and first_stop else 0,
        format_func=stop_label,
        key=race_key(race, f"{name}_stop_{driver}"),
    )
    if stop.earliest == stop.latest:
        st.info("This stop has no room to move between the laps around it.")
        return None
    earlier = max(stop.earliest, stop.lap - moved_by)
    start = min(earlier if earlier != stop.lap else stop.lap + moved_by, stop.latest)
    if (driver, stop) == (first, first_stop):
        start = first_to
    to = st.slider(
        "Pits at the end of lap",
        stop.earliest,
        max(stop.latest, stop.earliest),
        start,
        key=race_key(race, f"{name}_lap_{driver}_{stop.lap}"),
    )
    return driver, stop, to


@st.fragment
def what_if_section(race: races.Race, bundle_version: str) -> None:
    reason, movable, model = data.what_if_inputs(
        race.year, race.event, race.session, bundle_version, race
    )
    if reason:
        st.info(f"No what-if for this race. {reason}")
        return
    chosen = choose_stop(race, movable, "whatif")
    if chosen is None:
        return
    driver, stop, to = chosen

    try:
        result = what_if.move(race.laps, model, driver, stop, to)
    except what_if.CantEstimate as reason:
        st.info(str(reason))
        return

    if to == stop.lap:
        st.markdown(f"Lap {to} is when **{driver}** really stopped. Move the slider to compare.")
    else:
        by = abs(to - stop.lap)
        when = f"{by} lap{'' if by == 1 else 's'} {'earlier' if to < stop.lap else 'later'}"
        text = f"Stopping {when}, **{driver}**'s race would have been {change_text(result.total)}"
        if round(result.pit, 1):
            text += (
                f" ({abs(result.tyres):.1f} s {'lost' if result.tyres > 0 else 'gained'} on the "
                f"tyres, {abs(result.pit):.1f} s {'lost' if result.pit > 0 else 'saved'} on the "
                "stop itself)"
            )
        st.markdown(text + ".")

    margin = what_if.STINT_ERROR * result.tyre_laps
    places = what_if.finishing_position(
        race.laps, classified(race, bundle_version), driver, result.total, margin
    )
    time_column, real, estimate = st.columns(3)
    time_column.metric("Race time", f"{result.total:+.1f} s")
    real.metric("Really finished", f"P{places[0]}" if places else "Not classified")
    estimate.metric(
        "Rough finish guide",
        f"P{places[1]}" if places else "–",
        help=FINISH_HELP,
    )
    if places and places[2] != places[3]:
        st.caption(
            f"Allowing for the model's usual error ({margin:.1f} s over the laps that changed), "
            f"anywhere from P{places[2]} to P{places[3]}."
        )
    elif places:
        st.caption("The same place whether the estimate is a little too quick or too slow.")

    show(lap_times_figure(result, stop, to))
    st.caption(
        "Lap times as driven, and as estimated with the stop moved. The dashed lines mark the "
        "real stop and the new one."
    )
    st.markdown(assumptions(model, stop))
