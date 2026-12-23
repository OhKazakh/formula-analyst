from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import pandas as pd
import streamlit as st

from src import races, seasons
from src.charts import FALLBACK_COLOR
from views.hero import flag
from views.state import initial

T = TypeVar("T", str, int)
SCRIPT = Path(__file__).with_name("ruler.js")
STYLE = """
:host { display: block; }
.now {
  display: flex; align-items: center; justify-content: center; gap: 14px; min-height: 48px;
  color: var(--st-text-color); font-family: var(--st-font);
}
.round {
  font-size: 48px; font-weight: 700; line-height: 1; letter-spacing: -0.02em;
  font-variant-numeric: tabular-nums;
}
.name { font-size: 20px; font-weight: 600; line-height: 1.2; }
.window { position: relative; margin-top: 6px; }
.window::after {
  content: ""; position: absolute; left: 50%; top: 0; width: 6px; height: 36px;
  margin-left: -3px; border-radius: 3px; background: var(--marker); pointer-events: none;
  transition: background-color 0.2s;
}
.strip {
  display: flex; overflow-x: auto; scroll-snap-type: x mandatory; scrollbar-width: none;
  overscroll-behavior-x: contain; padding: 0 calc(50% - var(--tick) / 2); height: 60px;
  cursor: grab;
  outline: none; user-select: none; -webkit-user-select: none;
  -webkit-mask-image: linear-gradient(90deg, transparent, #000 25%, #000 75%, transparent);
  mask-image: linear-gradient(90deg, transparent, #000 25%, #000 75%, transparent);
}
.strip::-webkit-scrollbar { display: none; }
.strip.dragging { cursor: grabbing; scroll-snap-type: none; }
.window:has(.strip:focus-visible) {
  outline: 2px solid #E10600; outline-offset: 2px; border-radius: 8px;
}
.tick {
  flex: 0 0 var(--tick); scroll-snap-align: center; box-sizing: border-box; padding-top: 38px;
  text-align: center; font: 600 14px var(--st-font); font-variant-numeric: tabular-nums;
  color: light-dark(#606066, #AAAAAA);
  background:
    linear-gradient(currentColor, currentColor) 50% 0 / 2px 28px no-repeat,
    repeating-linear-gradient(90deg, currentColor 0 1px, transparent 1px 11px) 0 0 / 100% 12px
    no-repeat;
}
.tick.on { color: var(--st-text-color); font-weight: 700; }
/* The season ruler sits in a row of menus, so it is as tall as they are. */
.caption { display: none; }
.compact .now { display: none; }
.compact .caption {
  display: block; font: 400 14px var(--st-font); color: var(--st-text-color);
}
.compact .window { margin-top: 4px; }
.compact .window::after {
  top: auto; bottom: 2px; width: 32px; height: 4px; margin-left: -16px; border-radius: 2px;
}
.compact .strip { height: 40px; }
.compact .tick { padding-top: 7px; font-size: 16px; background: none; }
.compact .tick.on { font-size: 20px; padding-top: 4px; }
@media (max-width: 640px) {
  .round { font-size: 40px; }
  .name { font-size: 18px; }
}
@media (prefers-reduced-motion: reduce) { .window::after { transition: none; } }
"""
MARKUP = """
<div class="ruler">
<div class="caption"></div>
<div class="now"><span class="round"></span><span class="name"></span></div>
<div class="window">
<div class="strip" role="slider" tabindex="0"></div>
</div>
</div>
"""


def round_stops(rounds: pd.DataFrame, season: seasons.Season | None) -> list[dict[str, str]]:
    """A tick per Grand Prix, in the colour of the team that won it."""
    countries, colors = {}, {}
    if season is not None:
        if "Country" in season.schedule.columns:
            schedule = season.schedule
            countries = dict(zip(schedule["EventName"], schedule["Country"], strict=True))
        results = season.results
        won = results[(results["Session"] == races.RACE) & (results["Position"] == 1)]
        colors = {
            row.Round: season.driver_styles.get(row.Driver, {}).get("color", FALLBACK_COLOR)
            for row in won.itertuples()
        }
    return [
        {
            "tick": str(row.Round),
            "label": f"{flag(countries.get(row.EventName))}\u2002{row.EventName}".strip(),
            "spoken": f"Round {row.Round}, {row.EventName}",
            "color": colors.get(row.Round, FALLBACK_COLOR),
        }
        for row in rounds.itertuples()
    ]


def pick_round(
    key: str, name: str, stops: list[dict[str, str]], values: list[T], choose: Callable[[], T]
) -> T:
    """A season as a ruler, with one stop for each value."""
    return _pick(key, name, stops, values, choose)


def pick_season(key: str, years: list[int], choose: Callable[[], int]) -> int:
    """The seasons as a small ruler, oldest first. `choose` gives an index into `years`."""
    values = sorted(years)
    stops = [
        {"tick": str(year), "label": "", "spoken": str(year), "color": "#E10600"} for year in values
    ]
    return _pick(key, "Season", stops, values, lambda: years[choose()], compact=True)


def _pick(
    key: str,
    name: str,
    stops: list[dict[str, str]],
    values: list[T],
    choose: Callable[[], T],
    compact: bool = False,
) -> T:
    # Registering the same code again does nothing.
    ruler = st.components.v2.component("ruler", html=MARKUP, css=STYLE, js=SCRIPT.read_text())
    default = initial(key, choose, context=tuple(values))
    chosen = st.session_state.get(key, {}).get("value", default)
    stops = [stop | {"value": value} for stop, value in zip(stops, values, strict=True)]
    result = ruler(
        key=key,
        data={"stops": stops, "value": chosen, "name": name, "compact": compact},
        default={"value": default},
        on_value_change=lambda: None,
        width=280 if compact else "stretch",
    )
    return result.value if result.value in values else default
