import streamlit as st

from views import pages, theme

st.set_page_config(page_title="Formula Analyst", page_icon="🏁", layout="wide")
st.html(theme.GLOBAL_STYLE)

page = st.navigation(pages.ALL)
page.run()
st.caption(
    "Unofficial fan project, not affiliated with, endorsed or sponsored by Formula 1, "
    "the FIA or any team. F1, FORMULA 1 and related marks belong to Formula One Licensing B.V.; "
    "team and driver names belong to their owners."
)
st.sidebar.caption(
    "Timing data via [FastF1](https://github.com/theOehrly/Fast-F1) and "
    "[OpenF1](https://openf1.org); results via "
    "[Jolpica F1](https://github.com/jolpica/jolpica-f1). "
    "Unofficial and non-commercial."
)
