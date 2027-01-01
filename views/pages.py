"""The app's pages, in one place so that one page can link to another."""

import streamlit as st

from views import (
    championship,
    circuits_page,
    driver_page,
    head_to_head,
    predictions_page,
    race,
    strategist_page,
    testing_page,
    watch_page,
)

RACE = st.Page(race.render, title="Race", icon=":material/flag:", url_path="race", default=True)
CHAMPIONSHIP = st.Page(
    championship.render,
    title="Championship",
    icon=":material/emoji_events:",
    url_path="championship",
)
HEAD_TO_HEAD = st.Page(
    head_to_head.render,
    title="Head-to-head",
    icon=":material/compare_arrows:",
    url_path="head-to-head",
)
DRIVER = st.Page(driver_page.render, title="Driver", icon=":material/person:", url_path="driver")
CIRCUITS = st.Page(
    circuits_page.render,
    title="Circuits",
    icon=":material/route:",
    url_path="circuits",
)
PREDICTIONS = st.Page(
    predictions_page.render,
    title="Predictions",
    icon=":material/insights:",
    url_path="predictions",
)
WATCH = st.Page(
    watch_page.render,
    title="Watch",
    icon=":material/visibility:",
    url_path="watch",
)
TESTING = st.Page(
    testing_page.render,
    title="Testing",
    icon=":material/speed:",
    url_path="testing",
)
STRATEGIST = st.Page(
    strategist_page.render,
    title="AI strategist",
    icon=":material/smart_toy:",
    url_path="strategist",
)
ALL = [
    RACE,
    WATCH,
    CHAMPIONSHIP,
    HEAD_TO_HEAD,
    DRIVER,
    CIRCUITS,
    PREDICTIONS,
    STRATEGIST,
    TESTING,
]
