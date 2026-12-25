"""The large coloured header that opens the race, championship and circuit pages."""

import base64
import html

import numpy as np
import pandas as pd
import streamlit as st

from views import logos

# Each fact is a value to show large and the words that explain it.
Fact = tuple[str, str]
STYLE = """<style>
.hero-frame { container-type: inline-size; }
.hero {
  display: grid; grid-template-columns: minmax(0, 1fr) 44%; column-gap: 24px;
  grid-template-areas: "title track" "winner track" "chasers track" "facts facts";
  background: var(--team); color: var(--ink); border-radius: 16px; padding: 28px 32px;
}
.hero .title { grid-area: title; }
.hero h1 { font-size: 28px; line-height: 1.15; padding: 0; margin: 0; color: inherit; }
.hero .details { font-size: 15px; margin-top: 4px; }
.hero .aside { grid-area: track; }
.hero .track { width: 100%; height: 100%; min-height: 0; contain: size; display: block; }
.hero .total { align-self: center; text-align: right; }
.hero .total .value {
  font-size: clamp(72px, 19cqi, 176px); line-height: 0.85; letter-spacing: -0.04em;
}
.hero .total .label { font-size: 18px; margin-top: 10px; }
.hero .winner { grid-area: winner; margin-top: 28px; }
.hero .winner .name {
  font-size: clamp(44px, 9cqi, 84px); font-weight: 700; line-height: 0.95;
  letter-spacing: -0.02em; margin: 4px 0 10px;
}
.hero .position { font-weight: 700; }
.hero .team { font-size: 15px; }
.hero .team img {
  width: 20px; height: 20px; vertical-align: -5px; margin-right: 6px;
  border-radius: 5px; box-shadow: 0 0 0 1.5px var(--ink);
}
.hero .chasers {
  grid-area: chasers; display: flex; flex-wrap: wrap; gap: 12px 36px; margin-top: 22px;
}
.hero .chasers .name { font-size: 20px; font-weight: 600; }
.hero .facts {
  grid-area: facts; display: flex; flex-wrap: wrap; gap: 12px 40px;
  border-top: 2px solid; margin-top: 24px; padding-top: 14px;
}
.hero .value {
  font-size: 32px; font-weight: 700; line-height: 1.1; font-variant-numeric: tabular-nums;
}
.hero .label { font-size: 14px; }
@container (max-width: 640px) {
  .hero {
    grid-template-columns: minmax(0, 1fr); padding: 20px;
    grid-template-areas: "title" "track" "winner" "chasers" "facts";
  }
  .hero h1 { font-size: 24px; }
  .hero .track { height: 200px; margin-top: 16px; }
  .hero .total { text-align: left; margin-top: 16px; }
  .hero .winner { margin-top: 16px; }
  .hero .facts { gap: 12px 28px; }
  .hero .value { font-size: 26px; }
}
</style>"""
COUNTRY_CODES = {
    "Abu Dhabi": "AE",
    "Australia": "AU",
    "Austria": "AT",
    "Azerbaijan": "AZ",
    "Bahrain": "BH",
    "Belgium": "BE",
    "Brazil": "BR",
    "Canada": "CA",
    "China": "CN",
    "France": "FR",
    "Germany": "DE",
    "Great Britain": "GB",
    "Hungary": "HU",
    "Italy": "IT",
    "Japan": "JP",
    "Malaysia": "MY",
    "Mexico": "MX",
    "Monaco": "MC",
    "Netherlands": "NL",
    "Portugal": "PT",
    "Qatar": "QA",
    "Russia": "RU",
    "Saudi Arabia": "SA",
    "Singapore": "SG",
    "Spain": "ES",
    "Turkey": "TR",
    "United Arab Emirates": "AE",
    "United Kingdom": "GB",
    "United States": "US",
}


def flag(country: str | None) -> str:
    code = COUNTRY_CODES.get(country or "", "")
    return "".join(chr(0x1F1E6 + ord(letter) - ord("A")) for letter in code)


# As an image, the circuit keeps its animation styles out of the page.
def track_image(track: pd.DataFrame, color: str, corners: pd.DataFrame | None = None) -> str:
    x, y = track["X"].to_numpy(float), 0 - track["Y"].to_numpy(float)
    width, height = x.max() - x.min(), y.max() - y.min()
    stroke = max(width, height) / 45
    numbered = corners is not None and not corners.empty
    edge = stroke * (4 if numbered else 1)
    box = f"{x.min() - edge:.0f} {y.min() - edge:.0f} "
    box += f"{width + 2 * edge:.0f} {height + 2 * edge:.0f}"
    points = "L".join(f"{px:.0f} {py:.0f}" for px, py in zip(x, y, strict=True))
    path = f'<path d="M{points}Z" pathLength="1"'
    labels = corner_labels(x, y, corners, color, stroke) if numbered else ""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}" fill="none" stroke="{color}" '
        f'stroke-width="{stroke:.0f}" stroke-linejoin="round"><style>'
        "@media (prefers-reduced-motion: no-preference) {"
        ".lap { stroke-dasharray: 1; animation: lap 2.4s ease-in-out both; } }"
        "@keyframes lap { from { stroke-dashoffset: 1; } to { stroke-dashoffset: 0; } }"
        f'</style>{path} opacity="0.25"/>{path} class="lap"/>{labels}</svg>'
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def corner_labels(
    x: np.ndarray, y: np.ndarray, corners: pd.DataFrame, color: str, stroke: float
) -> str:
    """Corner numbers just outside the bends, and a bar across the start line."""
    run = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    # Both the outline and the corner distances are in metres from the start line.
    at = corners["Distance"].to_numpy(float)
    reach = stroke * 6
    bend_x, bend_y = np.interp(at, run, x), np.interp(at, run, y)
    # The road curves towards the middle of its neighbours, so the number goes the other way.
    away_x = bend_x - (np.interp(at - reach, run, x) + np.interp(at + reach, run, x)) / 2
    away_y = bend_y - (np.interp(at - reach, run, y) + np.interp(at + reach, run, y)) / 2
    size = np.maximum(np.hypot(away_x, away_y), 1e-6)
    label_x, label_y = bend_x + away_x / size * stroke * 2.2, bend_y + away_y / size * stroke * 2.2
    labels = "".join(
        f'<text x="{px:.0f}" y="{py:.0f}" dy="0.35em">{int(number)}</text>'
        for px, py, number in zip(label_x, label_y, corners["Number"], strict=True)
    )
    ahead = np.array([np.interp(reach, run, x) - x[0], np.interp(reach, run, y) - y[0]])
    across = np.array([-ahead[1], ahead[0]]) / max(np.hypot(*ahead), 1e-6) * stroke * 1.8
    return (
        f'<path d="M{x[0] - across[0]:.0f} {y[0] - across[1]:.0f}'
        f'L{x[0] + across[0]:.0f} {y[0] + across[1]:.0f}"/>'
        f'<g fill="{color}" stroke="none" text-anchor="middle" font-family="Arial, sans-serif" '
        f'font-weight="700" font-size="{stroke * 1.9:.0f}">{labels}</g>'
    )


def track_map(
    track: pd.DataFrame,
    color: str,
    corners: pd.DataFrame | None = None,
    name: str = "Circuit map",
) -> str:
    image = track_image(track, logos.tile(color)[1], corners)
    return f'<div class="aside"><img class="track" src="{image}" alt="{html.escape(name)}"></div>'


def place(label: str, name: str, note: str, color: str, team: str, href: str = "") -> str:
    shown = html.escape(name)
    if href:
        shown = (
            f'<a href="{html.escape(href)}" target="_self" '
            f'style="color:inherit;text-decoration:none">{shown}</a>'
        )
    return (
        f'<div class="position">{html.escape(label)}</div>'
        f'<div class="name">{shown}</div>'
        f'<div class="team"><img src="{logos.badge(team, color)}" alt="">{html.escape(note)}</div>'
    )


def show(
    title: str, details: str, color: str, places: list[str], facts: list[Fact], aside: str = ""
) -> None:
    """The first place is drawn large and the others beneath it."""
    fill, ink = logos.tile(color)
    winner = f'<div class="winner">{places[0]}</div>' if places else ""
    chasers = "".join(f'<div class="place">{place}</div>' for place in places[1:])
    figures = "".join(
        f'<div><div class="value">{html.escape(value)}</div>'
        f'<div class="label">{html.escape(label)}</div></div>'
        for value, label in facts
    )
    figures = f'<div class="facts">{figures}</div>' if facts else ""
    st.html(
        f'{STYLE}<div class="hero-frame"><div class="hero" style="--team:{fill};--ink:{ink}">'
        f'<div class="title"><h1>{html.escape(title)}</h1>'
        f'<div class="details">{html.escape(details)}</div></div>'
        f'{aside}{winner}<div class="chasers">{chasers}</div>'
        f"{figures}</div></div>"
    )
