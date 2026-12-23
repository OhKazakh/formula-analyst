from collections.abc import Callable
from pathlib import Path

import streamlit as st

from views.state import initial

SCRIPT = Path(__file__).with_name("race_ruler.js")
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
  overscroll-behavior-x: contain; padding: 0 calc(50% - 22px); height: 60px; cursor: grab;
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
  flex: 0 0 44px; scroll-snap-align: center; box-sizing: border-box; padding-top: 38px;
  text-align: center; font: 600 14px var(--st-font); font-variant-numeric: tabular-nums;
  color: light-dark(#606066, #AAAAAA);
  background:
    linear-gradient(currentColor, currentColor) 50% 0 / 2px 28px no-repeat,
    repeating-linear-gradient(90deg, currentColor 0 1px, transparent 1px 11px) 0 0 / 100% 12px
    no-repeat;
}
.tick.on { color: var(--st-text-color); font-weight: 700; }
@media (max-width: 640px) {
  .round { font-size: 40px; }
  .name { font-size: 18px; }
}
@media (prefers-reduced-motion: reduce) { .window::after { transition: none; } }
"""
MARKUP = """
<div class="now"><span class="round"></span><span class="name"></span></div>
<div class="window">
<div class="strip" role="slider" tabindex="0" aria-label="Grand Prix"></div>
</div>
"""


def pick_race(year: int, stops: list[dict[str, str]], choose: Callable[[], str]) -> str:
    """A season as a ruler, one tick per Grand Prix. Each stop has a round, event, label, color."""
    # Registering again with the same code is a no-op, and a fresh registry needs it.
    ruler = st.components.v2.component("race_ruler", html=MARKUP, css=STYLE, js=SCRIPT.read_text())
    key = f"race_ruler:{year}"
    events = [stop["event"] for stop in stops]
    default = initial(key, choose, context=tuple(events))
    chosen = st.session_state.get(key, {}).get("event", default)
    result = ruler(
        key=key,
        data={"stops": stops, "event": chosen},
        default={"event": default},
        on_event_change=lambda: None,
    )
    return result.event if result.event in events else default
