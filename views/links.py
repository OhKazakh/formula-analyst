from collections.abc import Iterable

import streamlit as st

from src import races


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


def race_href(year: int, event: str) -> str:
    return f"./?season={year}&race={races.slugify(event)}"


def driver_links(
    year: int, codes: Iterable[str], names: Iterable[str] | None = None
) -> dict[str, str]:
    """Each driver's page, keyed by the text a table shows for them."""
    codes = list(codes)
    shown = codes if names is None else names
    return {name: driver_href(year, code) for name, code in zip(shown, codes, strict=True)}
