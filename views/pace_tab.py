import pandas as pd
import streamlit as st

from src import analysis, races, sectors
from views import tables
from views.data import show
from views.links import driver_links
from views.state import favourite, race_key, with_favourite

MIN_QUICK_SHARE = 0.5  # with fewer of its laps near the pace, a team is judged on its best ones
CLEAR_SHARE = 0.75  # below this, no team is named quickest
SECONDS = st.column_config.NumberColumn(format="%.3f")


def driver_pace(race: races.Race, clean: pd.DataFrame) -> None:
    st.header("Lap times")
    drivers = st.multiselect(
        "Drivers",
        race.drivers,
        default=with_favourite(race.drivers[:3], race.drivers),
        key=race_key(race, f"pace_drivers-{favourite() or ''}"),
    )
    with st.container(horizontal=True):
        representative = st.toggle(
            "Representative laps only",
            value=True,
            key=race_key(race, "representative"),
            help="Excludes pit in/out laps, laps under safety car or flags, "
            "and laps FastF1 marks as inaccurate.",
        )
        fuel = st.toggle(
            "Fuel-corrected",
            value=False,
            key=race_key(race, "fuel_corrected"),
            help="Normalises every lap to an empty tank so tyre wear isn't hidden "
            "by the car getting lighter.",
        )

    if not drivers:
        st.info("Pick at least one driver.")
        return

    source = clean if representative else race.laps
    laps = source[source["Driver"].isin(drivers)].copy()
    if laps.empty:
        st.info(
            "None of these drivers have representative laps in this session. "
            "Turn off “Representative laps only” to see every lap."
            if representative
            else "No laps to show for these drivers."
        )
        return

    column = "LapTimeSeconds"
    if fuel:
        laps["FuelCorrected"] = analysis.fuel_corrected(laps, race.total_laps)
        column = "FuelCorrected"
    show(analysis.pace_figure(laps, drivers, race.driver_styles, column))


def team_pace(race: races.Race, clean: pd.DataFrame) -> None:
    st.header("Team pace")
    quick = analysis.quick_laps(race.laps)
    share = quick.groupby("Team").size() / clean.groupby("Team").size()
    quick = quick[quick["Team"].map(share) >= MIN_QUICK_SHARE]
    pace = analysis.team_pace(quick)
    if pace.empty:
        st.info("This race has too few representative laps near the fastest to compare teams.")
        return
    if len(pace) > 1 and share[pace["Team"].iloc[:2]].min() >= CLEAR_SHARE:
        st.markdown(
            f"**{pace['Team'].iloc[0]}** were quickest, {pace['Gap'].iloc[1]:.3f} s a lap "
            f"faster than {pace['Team'].iloc[1]}."
        )
    chart, table = st.columns([2, 1])
    with chart:
        show(analysis.team_pace_figure(quick, race.driver_styles))
    table.html(
        tables.markup(
            pd.DataFrame(
                {
                    "Team": pace["Team"],
                    "Median lap": pace["Median"].map(analysis.format_seconds),
                    "Gap": pace["Gap"].map(lambda gap: f"+{gap:.3f} s" if gap else "–"),
                }
            ),
        )
    )
    st.caption(
        "Racing laps within 107% of the fastest, without pit laps, safety car periods or "
        "inaccurate laps. Teams are ordered by their median lap time, leaving out any with "
        "fewer than half their racing laps in that range."
    )


def lap_distribution(race: races.Race) -> None:
    drivers = st.multiselect(
        "Drivers",
        race.drivers,
        default=with_favourite(race.drivers[:10], race.drivers),
        key=race_key(race, f"distribution_drivers-{favourite() or ''}"),
    )
    if not drivers:
        st.info("Pick at least one driver.")
        return
    figure = analysis.lap_distribution_figure(
        analysis.quick_laps(race.laps), drivers, race.driver_styles, race.compound_colors
    )
    if not figure.data:
        st.info("None of these drivers have enough representative laps to compare.")
        return
    show(figure)
    st.caption(
        "Each dot is one lap, coloured by tyre compound; the shape shows how lap times spread."
    )


def sectors_section(race: races.Race) -> None:
    has_sectors = sectors.has_sectors(race.laps)
    leaders = sectors.sector_leaders(race.laps) if has_sectors else pd.DataFrame()
    if leaders.empty:
        st.info("Sector times aren't available for this session.")
        return
    best = sectors.theoretical_best(race.laps)
    if not best.empty:
        top = best.iloc[0]
        gain = top["Gain"]
        against = f"{gain:.3f} s quicker than" if gain >= 0.0005 else "the same as"
        st.markdown(
            f"**{top['Driver']}**'s best sectors add up to "
            f"{analysis.format_seconds(top['Theoretical'])}, {against} their fastest lap."
        )
    left, right = st.columns([2, 3])
    left.markdown("**Fastest sectors**")
    left.html(
        tables.markup(
            leaders,
            column_config={"Time": SECONDS},
        )
    )
    right.markdown("**Theoretical best laps**")
    right.html(
        tables.markup(
            pd.DataFrame(
                {
                    "Driver": best["Driver"],
                    "Theoretical": best["Theoretical"].map(analysis.format_seconds),
                    "Fastest lap": best["Fastest"].map(analysis.format_seconds),
                    "Gain": best["Gain"],
                    "S1": best["Sector1"],
                    "S2": best["Sector2"],
                    "S3": best["Sector3"],
                }
            ),
            links=driver_links(race.year, best["Driver"]),
            column_config={"Gain": SECONDS, "S1": SECONDS, "S2": SECONDS, "S3": SECONDS},
        )
    )
    st.caption(
        "A theoretical best adds up a driver's best first, second and third sectors from "
        "any of their laps."
    )


def speed_profile_section(race: races.Race) -> None:
    traces = {driver: race.trace(driver) for driver in race.drivers}
    profile = sectors.speed_profile(race.laps, traces, race.corners)
    if race.corners.empty or profile.empty:
        st.info("Corner data isn't available for this session.")
        return
    fastest = profile.loc[profile["TopSpeed"].idxmax()]
    cornering = profile.loc[profile["CornerSpeed"].idxmax()]
    st.markdown(
        f"**{fastest['Driver']}** was quickest through the speed trap at "
        f"{fastest['TopSpeed']:.0f} km/h, and **{cornering['Driver']}** carried the most "
        "speed through the corners."
    )
    show(sectors.speed_profile_figure(profile, race.driver_styles))
    st.caption(
        "Top speed is each driver's best speed-trap reading in the session. Corner speed averages "
        "their minimum speed through every corner on their fastest lap. Cars further right "
        "trade cornering grip for straight-line speed."
    )


def practice_pace_tab(race: races.Race, clean: pd.DataFrame) -> None:
    driver_pace(race, clean)
    with st.expander("Consistency"):
        lap_distribution(race)


def pace_tab(race: races.Race, clean: pd.DataFrame) -> None:
    driver_pace(race, clean)
    team_pace(race, clean)
    with st.expander("Consistency"):
        lap_distribution(race)
    with st.expander("Sectors"):
        sectors_section(race)
    with st.expander("Top speed and cornering"):
        speed_profile_section(race)
