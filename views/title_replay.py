"""The title race played round by round, in the browser so that playing it reruns nothing."""

import streamlit as st

from src import championship, seasons
from src.charts import FALLBACK_COLOR
from views import theme
from views.links import driver_href
from views.text import surname

MARKUP = """
<div class="replay">
<div class="controls">
<button type="button" class="play">Play</button>
<input type="range" aria-label="Round">
</div>
<div class="now" aria-live="polite"></div>
<ol class="rows"></ol>
</div>
"""
STYLE = f"""
:host {{ display: block; color: var(--st-text-color); font-family: var(--st-font); }}
.controls {{ display: flex; gap: 14px; align-items: center; max-width: 640px; }}
button {{
  min-width: 88px; min-height: 44px; border: 0; border-radius: 999px; cursor: pointer;
  background: #E10600; color: #FFFFFF; font: 600 15px var(--st-font);
}}
input {{ flex: 1; min-width: 0; min-height: 44px; accent-color: #E10600; }}
:is(a, button, input):focus-visible {{ outline: 2px solid #E10600; outline-offset: 2px; }}
.now {{ font-weight: 700; margin: 10px 0 8px; }}
.rows {{
  position: relative; max-width: 640px; margin: 0; padding: 0; list-style: none;
  font-size: 14px; font-variant-numeric: tabular-nums;
}}
.rows li {{
  position: absolute; left: 0; right: 0; top: 0; height: 26px; display: grid;
  grid-template-columns: 24px 110px 1fr 48px; gap: 8px; align-items: center; margin: 0; padding: 0;
  transition: transform 0.6s, opacity 0.6s;
}}
.place, .points {{ text-align: right; }}
.place {{ color: {theme.SECONDARY_TEXT}; }}
a {{
  color: inherit; text-decoration: none; overflow: hidden; white-space: nowrap;
  text-overflow: ellipsis;
}}
.bar {{
  display: block; height: 14px; border-radius: 4px; transition: width 0.6s;
  box-shadow: inset 0 0 0 1px {theme.SECONDARY_TEXT};
}}
@media (prefers-reduced-motion: reduce) {{ .rows li, .bar {{ transition: none; }} }}
"""
SCRIPT = """
export default function ({ data, parentElement }) {
  const rows = parentElement.querySelector(".rows");
  const key = JSON.stringify(data);
  if (rows.key === key) return;
  rows.key = key;
  clearInterval(rows.timer);

  const { frames, drivers } = data;
  const play = parentElement.querySelector(".play");
  const range = parentElement.querySelector("input");
  const now = parentElement.querySelector(".now");
  const top = Math.max(1, ...frames.at(-1).order.map(([, points]) => points));
  let shown = frames.length - 1;

  const items = Object.fromEntries(drivers.map((driver) => {
    const item = document.createElement("li");
    item.innerHTML = '<span class="place"></span><a></a><span><span class="bar"></span></span>'
      + '<span class="points"></span>';
    const link = item.querySelector("a");
    link.textContent = driver.name;
    link.href = driver.href;
    link.target = "_self";
    item.querySelector(".bar").style.background = driver.color;
    return [driver.code, item];
  }));
  rows.replaceChildren(...Object.values(items));
  rows.style.height = `${drivers.length * 26}px`;

  function show(index) {
    shown = index;
    const frame = frames[index];
    const places = new Map(frame.order.map(([code, points], place) => [code, [place, points]]));
    for (const [code, item] of Object.entries(items)) {
      const [place, points] = places.get(code) ?? [drivers.length - 1, 0];
      item.style.transform = `translateY(${place * 26}px)`;
      // Not on the grid yet.
      item.style.opacity = places.has(code) ? 1 : 0;
      item.style.visibility = places.has(code) ? "visible" : "hidden";
      item.querySelector(".place").textContent = place + 1;
      item.querySelector(".points").textContent = points;
      item.querySelector(".bar").style.width = `${(points / top) * 100}%`;
    }
    range.value = index;
    now.textContent = `Round ${frame.round} · ${frame.event}`;
    range.setAttribute("aria-valuetext", now.textContent);
  }

  function stop() {
    clearInterval(rows.timer);
    play.textContent = "Play";
    now.setAttribute("aria-live", "polite");
  }

  play.onclick = () => {
    if (play.textContent === "Pause") return stop();
    play.textContent = "Pause";
    now.setAttribute("aria-live", "off");
    if (shown === frames.length - 1) show(0);
    rows.timer = setInterval(() => {
      if (!rows.isConnected || shown >= frames.length - 1) return stop();
      show(shown + 1);
      if (shown === frames.length - 1) stop();
    }, 1200);
  };
  range.min = 0;
  range.max = frames.length - 1;
  range.oninput = () => {
    stop();
    show(Number(range.value));
  };
  stop();
  show(shown);
}
"""


def season_replay(season: seasons.Season, after: int, colors: dict[str, str]) -> None:
    frames = championship.replay_frames(season.results, season.schedule, after)
    latest = championship.standings(season.results, after)
    drivers = [
        {
            "code": row.Driver,
            "name": surname(row.Name),
            "color": colors.get(row.Team, FALLBACK_COLOR),
            "href": driver_href(season.year, row.Driver),
        }
        for row in latest.itertuples()
    ]
    component = st.components.v2.component("title_replay", html=MARKUP, css=STYLE, js=SCRIPT)
    component(key=f"title_replay-{season.year}", data={"frames": frames, "drivers": drivers})
