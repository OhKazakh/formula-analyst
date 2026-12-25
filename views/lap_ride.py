"""Two fastest laps driven side by side, in the browser so that playing them reruns nothing."""

import html

import numpy as np
import pandas as pd
import streamlit as st

from src import analysis, races, telemetry
from src.charts import track_points
from views import logos, theme, title_replay, tyres

STEP = 0.1
OUTLINE_POINTS = 400
WIDTH = 1000
MARGIN = 40

CARDS_STYLE = """<style>
.laps { display: flex; flex-wrap: wrap; gap: 12px; }
.lap {
  flex: 1 1 300px; display: flex; align-items: flex-end; gap: 16px; padding: 16px 20px 0;
  border-radius: 14px; overflow: hidden; font-variant-numeric: tabular-nums;
}
.lap + .lap { flex-direction: row-reverse; text-align: right; }
.lap .facts { flex: 1; min-width: 0; padding-bottom: 14px; font-size: 14px; }
.lap .time { font-size: 38px; line-height: 1.1; font-weight: 800; }
.lap .tyre { display: flex; align-items: center; gap: 8px; margin-top: 6px; }
.lap + .lap .tyre { justify-content: flex-end; }
.lap .tyre img { height: 24px; }
.lap .numbers { display: flex; flex-wrap: wrap; gap: 4px 18px; margin-top: 8px; }
.lap + .lap .numbers { justify-content: flex-end; }
@media (prefers-reduced-motion: no-preference) {
  .lap { animation: lap-in 0.5s cubic-bezier(0.2, 0.8, 0.2, 1) both; }
  .lap + .lap { --from: 40px; }
  @keyframes lap-in {
    from { opacity: 0; transform: translateX(var(--from, -40px)); }
    to { opacity: 1; transform: none; }
  }
}
</style>"""

MARKUP = """
<div class="ride">
<svg role="img" aria-label="Both cars on the track"></svg>
<div class="controls">
<button type="button" class="play">Play</button>
<input type="range" aria-label="Time into the lap">
<span class="clock"></span>
<button type="button" class="rate"></button>
</div>
<div class="cars"></div>
<div class="gap"></div>
</div>
"""
STYLE = (
    title_replay.STYLE
    + f"""
svg {{ display: block; width: 100%; max-height: 420px; }}
.road {{ fill: none; stroke: {theme.SECONDARY_TEXT}; stroke-opacity: 0.35; stroke-width: 14;
  stroke-linejoin: round; }}
.grab {{ fill: none; stroke: transparent; stroke-width: 70; stroke-linejoin: round;
  pointer-events: stroke; cursor: grab; touch-action: pan-y; }}
.grab:active {{ cursor: grabbing; }}
:is(.trail, .car) {{ pointer-events: none; }}
button.rate {{ min-width: 56px; background: var(--st-secondary-background-color);
  color: var(--st-text-color); }}
button:hover {{ filter: brightness(1.15); }}
@media (prefers-reduced-motion: no-preference) {{
  button {{ transition: scale 0.2s cubic-bezier(0.2, 0.8, 0.2, 1), filter 0.2s; }}
  button:active {{ scale: 0.94; transition-duration: 0.08s; }}
}}
.trail {{ fill: none; stroke-width: 6; stroke-linecap: round; stroke-linejoin: round; }}
.car circle {{ stroke: var(--st-background-color); stroke-width: 4; }}
.car text {{ fill: var(--st-text-color); font: 700 26px var(--st-font);
  paint-order: stroke; stroke: var(--st-background-color); stroke-width: 6px; }}
.controls {{ max-width: none; }}
.clock {{ min-width: 64px; text-align: right; font-weight: 700;
  font-variant-numeric: tabular-nums; }}
.cars {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }}
.live {{ display: grid; grid-template-columns: auto 1fr auto; gap: 4px 14px; align-items: center;
  padding: 12px 16px; border-radius: 12px; border-left: 6px solid var(--car);
  background: var(--st-secondary-background-color); font-variant-numeric: tabular-nums; }}
.speed {{ font-size: 30px; font-weight: 800; min-width: 118px; }}
.speed small, .pedal {{ font-size: 13px; font-weight: 400; color: {theme.SECONDARY_TEXT}; }}
.gear {{ font-size: 30px; font-weight: 800; }}
.meter {{ height: 8px; border-radius: 4px; background: rgb(128 128 128 / 0.3);
  overflow: hidden; }}
.meter span {{ display: block; height: 100%; width: 0; background: var(--car); }}
.braking .meter span {{ background: #E10600; width: 100% !important; }}
.gap {{ font-weight: 700; margin-top: 10px; min-height: 1.5em; }}
"""
)
SCRIPT = """
export default function ({ data, parentElement }) {
  const ride = parentElement.querySelector(".ride");
  const key = JSON.stringify(data);
  if (ride.key === key) return;
  ride.key = key;
  cancelAnimationFrame(ride.frame);

  const { cars, step, road, width, height, gap } = data;
  const svg = ride.querySelector("svg");
  const play = ride.querySelector(".play");
  const range = ride.querySelector("input");
  const clock = ride.querySelector(".clock");
  const space = "http://www.w3.org/2000/svg";
  const draw = (name, attributes, parent) => {
    const node = document.createElementNS(space, name);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    parent.append(node);
    return node;
  };
  const line = (points) => points.map((point) => point.join(",")).join(" ");
  const end = Math.max(...cars.map((car) => car.time));
  let shown = 0;
  let playing = false;
  let rate = 1;

  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  draw("polygon", { class: "road", points: line(road) }, svg);
  const grab = draw("polygon", { class: "grab", points: line(road) }, svg);
  const panels = ride.querySelector(".cars");
  panels.replaceChildren();
  const parts = cars.map((car, index) => {
    const trail = draw("polyline", { class: "trail", stroke: car.color }, svg);
    const group = draw("g", { class: "car" }, svg);
    draw("circle", { r: 15, fill: car.color }, group);
    draw("text", { x: 0, y: index ? 46 : -24, "text-anchor": "middle" }, group).textContent
      = car.code;
    const panel = document.createElement("div");
    panel.className = "live";
    panel.style.setProperty("--car", car.color);
    panel.innerHTML = '<b class="code"></b><span></span><span class="pedal">Gear</span>'
      + '<span class="speed"><span></span> <small>km/h</small></span>'
      + '<span><span class="pedal"></span><div class="meter"><span></span></div></span>'
      + '<span class="gear"></span>';
    panel.querySelector(".code").textContent = car.code;
    panels.append(panel);
    return { trail, group, panel };
  });

  function show(time) {
    shown = Math.min(end, Math.max(0, time));
    cars.forEach((car, index) => {
      const last = car.points.length - 1;
      const at = Math.min(last, shown / step);
      const from = Math.floor(at);
      const to = Math.min(last, from + 1);
      const [x, y] = car.points[from].map(
        (value, axis) => value + (car.points[to][axis] - value) * (at - from)
      );
      const { trail, group, panel } = parts[index];
      group.setAttribute("transform", `translate(${x} ${y})`);
      const tail = car.points.slice(Math.max(0, from - 15), from + 1);
      trail.setAttribute("points", line([...tail, [x, y]]));
      panel.querySelector(".speed span").textContent = car.speed[from];
      panel.querySelector(".gear").textContent = car.gear ? car.gear[from] : "–";
      const braking = Boolean(car.brake?.[from]);
      panel.classList.toggle("braking", braking);
      panel.querySelector("span .pedal").textContent = braking ? "Brake" : "Throttle";
      panel.querySelector(".meter span").style.width = `${car.throttle?.[from] ?? 0}%`;
    });
    range.value = shown;
    clock.textContent = `${shown.toFixed(1)} s`;
    range.setAttribute("aria-valuetext", clock.textContent);
    if (gap) {
      const now = gap[Math.min(gap.length - 1, Math.floor(shown / step))];
      const [first, second] = cars;
      const ahead = now > 0 ? first.code : second.code;
      ride.querySelector(".gap").textContent = Math.abs(now) < 0.005
        ? "Level" : `${ahead} is ${Math.abs(now).toFixed(2)} s ahead`;
    }
  }

  function stop() {
    playing = false;
    cancelAnimationFrame(ride.frame);
    play.textContent = "Play";
  }

  play.onclick = () => {
    if (playing) return stop();
    playing = true;
    play.textContent = "Pause";
    if (shown >= end) show(0);
    let before = performance.now();
    const tick = (now) => {
      if (!ride.isConnected) return stop();
      show(shown + (now - before) / 1000 * rate);
      before = now;
      if (shown >= end) return stop();
      ride.frame = requestAnimationFrame(tick);
    };
    ride.frame = requestAnimationFrame(tick);
  };
  // The track is a scrubber too: press anywhere on it, or drag the cars round.
  const seek = (event, reach) => {
    const { x, y } = new DOMPoint(event.clientX, event.clientY)
      .matrixTransform(svg.getScreenCTM().inverse());
    const points = cars[0].points;
    const now = Math.round(shown / step);
    let best = Math.min(now, points.length - 1);
    const away = (at) => Math.hypot(points[at][0] - x, points[at][1] - y);
    // A drag only looks nearby, so it can't jump to another part of the track that runs close.
    const last = Math.min(points.length - 1, now + reach);
    for (let at = Math.max(0, now - reach); at <= last; at += 1) {
      if (away(at) < away(best)) best = at;
    }
    show(best * step);
  };
  grab.onpointerdown = (event) => {
    stop();
    grab.setPointerCapture(event.pointerId);
    seek(event, Infinity);
  };
  grab.onpointermove = (event) => {
    if (grab.hasPointerCapture(event.pointerId)) seek(event, 60);
  };
  const faster = ride.querySelector(".rate");
  const setRate = (value) => {
    rate = value;
    faster.textContent = `${rate}×`;
    faster.setAttribute("aria-label", `Playback speed ${rate}×`);
  };
  faster.onclick = () => setRate({ 1: 2, 2: 4, 4: 0.5, 0.5: 1 }[rate]);
  setRate(1);
  range.min = 0;
  range.max = end;
  range.step = step;
  range.oninput = () => {
    stop();
    show(Number(range.value));
  };
  stop();
  show(0);
}
"""


def ride_data(
    track: pd.DataFrame,
    traces: dict[str, pd.DataFrame],
    lap_times: dict[str, float],
    colors: dict[str, str],
) -> dict:
    left, top = track["X"].min(), track["Y"].max()
    scale = (WIDTH - 2 * MARGIN) / (track["X"].max() - left)

    def place(fractions: np.ndarray) -> list[list[float]]:
        x, y = track_points(track, fractions)
        x, y = (x - left) * scale + MARGIN, (top - y) * scale + MARGIN
        return np.column_stack([x, y]).round(1).tolist()

    cars = []
    for driver, trace in traces.items():
        clock = telemetry.elapsed(trace, lap_times[driver])
        times = np.arange(0, clock[-1] + STEP, STEP)
        distance = np.interp(times, [0, *clock], [0, *trace["Distance"]])
        nearest = np.searchsorted(clock, times, side="right").clip(1, len(clock)) - 1
        car = {
            "code": driver,
            "color": colors[driver],
            "time": float(clock[-1]),
            # Just short of a full lap: exactly 1 would wrap round to the start.
            "points": place(np.minimum(distance / trace["Distance"].max(), 0.9999)),
            "speed": np.interp(times, clock, trace["Speed"]).round().astype(int).tolist(),
        }
        for key, channel in (("throttle", "Throttle"), ("brake", "Brake"), ("gear", "Gear")):
            if channel in telemetry.channels({driver: trace}):
                held = trace[channel].astype(float).fillna(0).to_numpy()[nearest]
                car[key] = held.round().astype(int).tolist()
        cars.append(car)

    gap = None
    if len(traces) == 2:
        first, second = traces
        delta = telemetry.lap_delta(
            traces[first], traces[second], (lap_times[first], lap_times[second])
        )
        clock = telemetry.elapsed(traces[first], lap_times[first])
        times = np.arange(0, max(lap_times.values()) + STEP, STEP)
        distance = np.interp(times, [0, *clock], [0, *traces[first]["Distance"]])
        gap = np.interp(distance, delta["Distance"], delta["Delta"]).round(3).tolist()
    return {
        "cars": cars,
        "step": STEP,
        "road": place(np.linspace(0, 1, OUTLINE_POINTS, endpoint=False)),
        "width": WIDTH,
        "height": round((top - track["Y"].min()) * scale + 2 * MARGIN),
        "gap": gap,
    }


def ride(key: str, data: dict) -> None:
    component = st.components.v2.component("lap_ride", html=MARKUP, css=STYLE, js=SCRIPT)
    component(key=key, data=data)


def lap_cards(
    race: races.Race,
    timed: dict[str, pd.Series],
    traces: dict[str, pd.DataFrame],
    colors: dict[str, str],
) -> str:
    best = min(lap["LapTime"] for lap in timed.values())
    cards = []
    for driver, lap in timed.items():
        fill, ink = logos.tile(colors[driver])
        compound = lap["Compound"] if pd.notna(lap["Compound"]) else analysis.UNKNOWN_COMPOUND
        age = f"{int(lap['TyreLife'])} laps old" if pd.notna(lap["TyreLife"]) else "age not known"
        behind = (lap["LapTime"] - best).total_seconds()
        note = f"+{behind:.3f} s" if behind else "Quicker lap" if len(timed) == 2 else "Best lap"
        numbers = ""
        if (trace := traces.get(driver)) is not None:
            numbers = f"<span><b>{trace['Speed'].max():.0f}</b> km/h top speed</span>"
            if "Throttle" in telemetry.channels({driver: trace}):
                share = (trace["Throttle"] >= telemetry.FULL_THROTTLE).mean()
                numbers += f"<span><b>{share:.0%}</b> full throttle</span>"
        cards.append(
            f'<div class="lap" style="background:{fill};color:{ink}">'
            f'<div class="facts"><div><b>{html.escape(driver)}</b> · Lap {int(lap["LapNumber"])}'
            f'</div><div class="time">{analysis.format_lap_time(lap["LapTime"])}</div>'
            f"<div>{note}</div>"
            f'<div class="tyre"><img src="{tyres.badge(compound, race.compound_colors)}" alt="">'
            f"{html.escape(compound.capitalize())}, {age}</div>"
            f'<div class="numbers">{numbers}</div></div></div>'
        )
    return f'{CARDS_STYLE}<div class="laps">{"".join(cards)}</div>'
