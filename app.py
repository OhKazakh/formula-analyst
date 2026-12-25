import logging
import os

import requests
import streamlit as st

from src import data_store
from views import pages, tables, theme

FRONT_PAGE = "https://ohkazakh.github.io/formula-analyst/"
CONTACT = "https://github.com/OhKazakh/formula-analyst/issues"
log = logging.getLogger(__name__)


@st.cache_resource(ttl="10m", show_spinner="Loading the latest data")
def refresh_data(token: str) -> None:
    try:
        data_store.sync(token)
    except requests.RequestException as error:
        log.warning("Data refresh failed, keeping the data on disk: %s", error)


page = st.navigation(pages.ALL, position="top")
st.set_page_config(
    page_title=f"{page.title} · Formula Analyst",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="collapsed",  # on phones it holds the page menu, over the page
)
if token := os.environ.get("DATA_REPO_TOKEN"):
    if not data_store.DATA_DIR.exists():
        refresh_data.clear()  # a redeploy that deletes data/ keeps this cache
    refresh_data(token)
st.html(theme.GLOBAL_STYLE)
st.html(tables.STYLE)
st.html(tables.SORT_SCRIPT, unsafe_allow_javascript=True)

page.run()
st.caption(
    "Timing data via [FastF1](https://github.com/theOehrly/Fast-F1) and "
    "[OpenF1](https://openf1.org); results via "
    "[Jolpica F1](https://github.com/jolpica/jolpica-f1).  \n"
    "Unofficial, non-commercial fan project, not affiliated with, endorsed or sponsored by "
    "Formula 1, the FIA or any team. F1, FORMULA 1 and related marks belong to "
    "Formula One Licensing B.V.; team and driver names belong to their owners.  \n"
    f"[Privacy]({FRONT_PAGE}privacy.html) · [Terms]({FRONT_PAGE}terms.html) · [Contact]({CONTACT})"
)
