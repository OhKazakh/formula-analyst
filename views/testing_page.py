import pandas as pd
import streamlit as st

from src import analysis, sessions, testing
from views import data, logos
from views.state import keep_widget_state


@st.cache_data(show_spinner=False)
def saved_days(bundle_version: str) -> pd.DataFrame:
    return testing.saved_days()


def label(test: pd.DataFrame) -> str:
    first, last = test["Date"].min(), test["Date"].max()
    start = f"{first.day}" if first.month == last.month else f"{first.day} {first:%B}"
    if first == last:
        return f"{last.day} {last:%B %Y}"
    return f"{start}–{last.day} {last:%B %Y}"


def by_day(test: pd.DataFrame, value: str) -> pd.DataFrame:
    days = test.sort_values("Date")["Day"].unique()
    return test.pivot(index="Team", columns="Day", values=value)[list(days)]


def show(table: pd.DataFrame, test: pd.DataFrame) -> None:
    colors = test.drop_duplicates("Team").set_index("Team")["Color"]
    table = table.reset_index()
    table.insert(0, "Badge", [logos.badge(team, colors[team]) for team in table["Team"]])
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height="content",
        column_config={"Badge": st.column_config.ImageColumn("Badge", width=52)},
    )


def render() -> None:
    keep_widget_state()
    st.title("Preseason testing")
    days = saved_days(data.bundle_version())
    if days.empty:
        st.info("No testing data yet. Each day appears here once OpenF1 has published it.")
        return

    tests = {
        meeting: label(test)
        for meeting, test in sorted(
            days.groupby("Meeting"), key=lambda pair: pair[1]["Date"].max(), reverse=True
        )
    }
    meeting = st.selectbox("Test", list(tests), format_func=tests.get, width=320)
    test = days[days["Meeting"] == meeting]
    st.caption(tests[meeting])

    st.header("How many laps did each team complete?")
    laps = by_day(test, "Laps").astype("Int64")
    laps["Total"] = laps.sum(axis=1).astype("Int64")
    show(laps.sort_values("Total", ascending=False), test)

    st.header("Who looked quickest on a long run?")
    pace = by_day(test, "Pace")
    order = pace.rank().mean(axis=1).sort_values().index
    pace = pace.loc[order].map(analysis.format_seconds, na_action="ignore").fillna("No long run")
    show(pace, test)
    st.caption(
        "Each time is the median of the team's long-run laps that day, and teams are listed by "
        "their average rank across the days. A long run is at least "
        f"{sessions.LONG_RUN_LAPS} unbroken laps on one set of tyres, each within "
        f"{sessions.RUN_SPREAD:.1%} of that stint's typical lap. Fuel loads, engine modes and "
        "run plans aren't public and tyres differ, so read this as a rough guide."
    )
