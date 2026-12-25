import pandas as pd
import streamlit as st

from src import analysis, degradation, ideal_lap, races, strategy
from src.charts import FALLBACK_COLOR
from views import data, tyres
from views.data import show
from views.state import race_key
from views.text import listing, plural
from views.what_if import what_if_section

TYRE = st.column_config.ImageColumn("Tyre", width="small")
PER_LAP = st.column_config.NumberColumn(format="%.3f s/lap")
SHOWN_PLANS = 6


def with_badges(table: pd.DataFrame, colors: dict[str, str]) -> pd.DataFrame:
    badges = [tyres.badge(compound, colors) for compound in table["Compound"]]
    position = table.columns.get_loc("Compound")
    return table.assign(Tyre=badges)[[*table.columns[:position], "Tyre", *table.columns[position:]]]


def tyre_strategy(race: races.Race) -> None:
    st.header("Tyre strategy")
    stints = analysis.stint_summary(race.laps)
    show(analysis.strategy_figure(stints, race.drivers, race.compound_colors))
    with st.expander("Stint table"):
        st.dataframe(
            with_badges(stints, race.compound_colors).rename(
                columns={"StartLap": "Start lap", "EndLap": "End lap"}
            ),
            hide_index=True,
            width="stretch",
            column_config={"Tyre": TYRE},
        )


def pit_stops_section(race: races.Race) -> None:
    st.header("Pit stops")
    stops = strategy.pit_stops(race.laps)
    if stops.empty:
        st.info("No pit stops were recorded in this session.")
        return
    quickest = stops.loc[stops["PitLane"].idxmin()]
    text = (
        f"The quickest stop was **{quickest['Driver']}**'s on lap {quickest['Lap']}, "
        f"{quickest['PitLane']:.1f} s in the pit lane."
    )
    if (loss := strategy.pit_loss(stops)) is not None:
        text += f" A stop cost about {loss:.0f} s against staying out."
    st.markdown(text)
    show(strategy.pit_stop_figure(stops, analysis.team_colors(race.laps, race.driver_styles)))
    st.caption(
        "Time from the pit entry line to the pit exit line, so slow pit lanes and penalties "
        "served in the box count too."
    )

    attempts = strategy.undercuts(race.laps, stops)
    if attempts.empty:
        return
    worked = int(attempts["Worked"].sum())
    st.markdown(f"**Undercuts.** {worked} of {plural(len(attempts), 'attempt')} worked.")
    st.dataframe(
        attempts.assign(Result=attempts["Worked"].map({True: "Worked", False: "Failed"})).drop(
            columns="Worked"
        ),
        hide_index=True,
        width="stretch",
        column_config={"Gap": st.column_config.NumberColumn("Gap before", format="%.1f s")},
    )
    st.caption(
        f"A driver within {strategy.UNDERCUT_GAP:.0f} s of the car ahead pitted first, and that "
        f"car pitted within {strategy.UNDERCUT_WINDOW} laps. The undercut worked if the driver "
        "came out ahead once both had stopped."
    )


# The sections with their own controls rerun alone, so moving a slider answers quickly.
@st.fragment
def rejoin_section(race: races.Race) -> None:
    stops = strategy.pit_stops(race.laps)
    if strategy.pit_loss(stops) is None or race.total_laps < 3:
        st.info("This session has no pit stops to measure a pit loss from.")
        return
    left, right = st.columns([1, 2])
    driver = left.selectbox("Driver", race.drivers, key=race_key(race, "rejoin_driver"))
    own = stops[stops["Driver"] == driver]["Lap"]
    lap = right.slider(
        "Pits at the end of lap",
        1,
        race.total_laps - 1,
        int(own.iloc[0]) if not own.empty else race.total_laps // 2,
        key=race_key(race, f"rejoin_lap_{driver}"),
    )
    result = strategy.rejoin(race.laps, stops, driver, lap)
    if result is None:
        st.info(f"{driver} has no timed lap {lap}.")
        return
    text = (
        f"If **{driver}** had pitted at the end of lap {lap}, a {result.loss:.1f} s stop "
        f"puts them **P{result.position_after}** (from P{result.position_before})"
    )
    if result.ahead:
        text += f", {result.ahead[1]:.1f} s behind {result.ahead[0]}"
    if result.behind:
        text += f" and {result.behind[1]:.1f} s ahead of {result.behind[0]}"
    text += "."
    if result.actual_position is not None:
        text += f" {driver} did stop on that lap and came out P{result.actual_position}."
    st.markdown(text)
    lap_time = analysis.representative_laps(race.laps)["LapTimeSeconds"].median()
    show(strategy.rejoin_figure(result, race.driver_styles, lap_time))
    conditions = "under a safety car or VSC" if result.neutralised else "under green flags"
    st.caption(
        f"The ring is one lap at race pace ({lap_time:.1f} s), with the leader at the top and "
        f"every car clockwise by its gap at the line. The pit loss is the median time lost of "
        f"{plural(result.stops, 'stop')} made {conditions}. Cars that pitted on the same lap "
        "lose it too, and the rest are assumed to keep their gaps."
    )


@st.fragment
def wear_rates(race: races.Race, clean: pd.DataFrame) -> None:
    left, right = st.columns(2)
    min_laps = left.slider("Minimum laps per stint", 3, 20, 8, key=race_key(race, "min_laps"))
    fuel_effect = right.slider(
        "Fuel effect (s per lap of fuel)",
        0.0,
        0.1,
        analysis.DEFAULT_FUEL_EFFECT,
        0.005,
        key=race_key(race, "fuel_effect"),
    )

    laps = clean.copy()
    laps["FuelCorrected"] = analysis.fuel_corrected(laps, race.total_laps, fuel_effect)
    deg = analysis.degradation(laps, "FuelCorrected", min_laps)
    if deg.empty:
        st.info("No stints long enough to fit.")
        return

    summary, table = st.columns([2, 3])
    summary.markdown("**By compound**")
    summary.dataframe(
        with_badges(
            analysis.degradation_by_compound(deg)
            .reset_index()
            .rename(columns={"count": "Stints", "mean": "Mean", "median": "Median"}),
            race.compound_colors,
        ),
        hide_index=True,
        width="stretch",
        column_config={"Tyre": TYRE, "Mean": PER_LAP, "Median": PER_LAP},
    )
    table.markdown("**By stint**")
    table.dataframe(
        with_badges(deg.rename(columns={"DegPerLap": "Degradation"}), race.compound_colors),
        hide_index=True,
        width="stretch",
        column_config={"Tyre": TYRE, "Degradation": PER_LAP},
    )
    st.caption(
        "Seconds lost per lap of tyre age, after fuel correction. A negative rate means the "
        "laps got quicker through the stint, for example as the track rubbered in or "
        "traffic cleared."
    )

    row = st.selectbox(
        "Inspect stint",
        deg.index,
        format_func=lambda i: (
            f"{deg.at[i, 'Driver']} · stint {deg.at[i, 'Stint']} · {deg.at[i, 'Compound']}"
        ),
    )
    driver, stint = deg.at[row, "Driver"], deg.at[row, "Stint"]
    stint_laps = laps[(laps["Driver"] == driver) & (laps["Stint"] == stint)]
    color = race.driver_styles.get(driver, {}).get("color", FALLBACK_COLOR)
    show(analysis.stint_fit_figure(stint_laps, "FuelCorrected", color))


def model_takeaway(expected: dict[str, float]) -> str:
    phrases = listing([f"{loss:+.1f} s on the {compound}" for compound, loss in expected.items()])
    return (
        f"After {degradation.HORIZON} laps on a fresh set, the model expects lap times to "
        f"change by {phrases}."
    )


def race_curves(race: races.Race, bundle_version: str) -> pd.DataFrame:
    return degradation.race_curves(data.tyre_curves(bundle_version), race.year, race.round_number)


def tyre_model(race: races.Race, bundle_version: str) -> None:
    if race.year < degradation.FIRST_SEASON:
        st.info(
            "The tyre model covers 2019 onwards, when every race used tyres named soft, "
            "medium and hard."
        )
        return
    metrics = data.tyre_metrics(bundle_version)
    curves = race_curves(race, bundle_version)
    if metrics is None or curves.empty:
        st.info("The tyre model hasn't been trained on this race yet.")
        return

    losses = degradation.stint_losses(race.laps, race.total_laps)
    used = [
        compound for compound in degradation.DRY_COMPOUNDS if compound in set(losses["Compound"])
    ]
    curves = curves[curves["Compound"].isin(used or degradation.DRY_COMPOUNDS)]
    if expected := degradation.loss_after(curves):
        st.markdown(model_takeaway(expected))
    show(analysis.tyre_model_figure(curves, losses, race.compound_colors))
    mae = metrics["mae"]
    st.caption(
        "Lines come from a gradient-boosted model trained on dry-tyre stints from "
        f"{metrics['first_season']}–{metrics['last_season']} races, with this race held out. "
        "Dots are this race's laps. On races it hasn't seen, the model is off by "
        f"{mae['model']:.2f} s a lap on average, against {mae['baseline']:.2f} s for a "
        f"straight line per compound and {mae['no_wear']:.2f} s for assuming no wear."
    )


def describe(plan: strategy.Plan) -> str:
    tyres_used = " → ".join(compound.title() for compound in plan.compounds)
    laps = listing([str(lap) for lap in plan.pit_laps])
    stops = "one-stop" if len(plan.pit_laps) == 1 else f"{len(plan.pit_laps)}-stop"
    return f"a {stops}, {tyres_used}, stopping on lap {laps}"


@st.fragment
def simulator_section(race: races.Race, bundle_version: str) -> None:
    if race.session != races.RACE:
        st.info("Sprints are run without a pit stop, so there's no strategy to compare.")
        return
    if race.year < degradation.FIRST_SEASON:
        st.info("The strategy simulator uses the tyre model, which covers 2019 onwards.")
        return
    if race.laps["Compound"].isin(ideal_lap.WET_TYRES).any():
        st.info(
            "Cars used wet-weather tyres in this race, and the simulator only knows how dry "
            "tyres wear."
        )
        return
    curves = race_curves(race, bundle_version)
    offsets = strategy.compound_offsets(race.laps, race.total_laps, list(degradation.DRY_COMPOUNDS))
    if curves.empty or len(offsets) < 2:
        st.info("This race didn't have enough dry running on two compounds to compare strategies.")
        return
    measured = strategy.pit_loss(strategy.pit_stops(race.laps))
    loss = st.slider(
        "Time lost to a pit stop (s)",
        10.0,
        40.0,
        round(measured or 22.0, 1),
        0.5,
        key=race_key(race, "pit_loss"),
        help="Measured from this race's stops. Change it to see when an extra stop pays off.",
    )
    plans = strategy.plans(curves, offsets, race.total_laps, loss)
    if not plans:
        st.info("No strategy fits within how long the tyres were run at this circuit.")
        return
    best = plans[0]
    text = f"The model's fastest plan is {describe(best)}."
    winner = race.order[0] if race.order else None
    red_flagged = race.laps["TrackStatus"].fillna("").astype(str).str.contains(analysis.RED_FLAG)
    if winner and red_flagged.any():
        text += (
            f" {winner}'s winning strategy isn't compared, because the race was red-flagged, "
            "when tyres can be changed without a pit stop."
        )
    elif winner:
        actual = strategy.driver_plan(race.laps, winner)
        actual_time = strategy.plan_time(actual, curves, offsets, race.total_laps, loss)
        if actual_time is not None:
            behind = actual_time - best.time
            if actual == (best.compounds, best.pit_laps):
                text += f" {winner}'s winning strategy matches it."
            elif abs(behind) < 0.05:
                text += f" {winner}'s winning strategy comes out level with it in the same model."
            elif behind > 0:
                text += (
                    f" {winner}'s winning strategy comes out {behind:.1f} s slower in the "
                    "same model."
                )
            else:
                text += (
                    f" {winner}'s winning strategy comes out {-behind:.1f} s faster in the same "
                    "model. It isn't among the plans compared, which stop once or twice and never "
                    "run a tyre for longer than the wear curve reaches."
                )
    st.markdown(text)
    shown = plans[:SHOWN_PLANS]
    st.dataframe(
        pd.DataFrame(
            {
                "Tyres": [tyres.badges(plan.compounds, race.compound_colors) for plan in shown],
                "Stops": [len(plan.pit_laps) for plan in shown],
                "Pit laps": [", ".join(str(lap) for lap in plan.pit_laps) for plan in shown],
                "Gap": [
                    "Fastest" if plan is best else f"+{plan.time - best.time:.1f} s"
                    for plan in shown
                ],
            }
        ),
        hide_index=True,
        width="stretch",
        column_config={"Tyres": st.column_config.ImageColumn(width="medium")},
    )
    pace = listing(
        [f"{compound.title()} +{offset:.2f} s" for compound, offset in offsets.items() if offset]
    )
    st.caption(
        "Each stint adds up this race's fresh-tyre pace per compound"
        + (f" ({pace} a lap against the quickest)" if pace else "")
        + " and the tyre model's wear curve, and every stop adds the pit loss. Traffic, safety "
        "cars and tyre warm-up aren't modelled, so treat gaps of a few seconds as a tie."
    )


def strategy_tab(race: races.Race, clean: pd.DataFrame, bundle_version: str) -> None:
    tyre_strategy(race)
    pit_stops_section(race)
    with st.expander("Where would a stop have put them?"):
        rejoin_section(race)
    with st.expander("What if they'd pitted on another lap?"):
        what_if_section(race, bundle_version)
    with st.expander("Tyre wear"):
        wear_rates(race, clean)
    with st.expander("Tyre wear against other races"):
        tyre_model(race, bundle_version)
    with st.expander("Fastest possible strategy"):
        simulator_section(race, bundle_version)
