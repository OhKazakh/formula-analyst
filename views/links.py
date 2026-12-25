import streamlit as st


# Read once per session: if a widget's default changes between reruns, Streamlit resets it.
def requested(name: str) -> str:
    key = f"requested:{name}"
    if key not in st.session_state:
        st.session_state[key] = st.query_params.get(name, "")
    return st.session_state[key]


def requested_int(name: str) -> int | None:
    value = requested(name)
    return int(value) if value.isdecimal() else None


def driver_href(year: int, code: str) -> str:
    # Relative, so it still works where the app is served under a path.
    return f"driver?season={year}&who={code}"
