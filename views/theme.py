import base64
import html

import numpy as np
import pandas as pd
from pandas.io.formats.style import Styler

SURFACE = "light-dark(#F7F4F1, #1C1C25)"
SECONDARY_TEXT = "light-dark(#606066, #AAAAAA)"

# Tabs read as pill buttons, the selected one filled with the formula1.com red: white on that
# red is 4.8:1, where red text on carbon was too faint. Slider values keep the text colour.
GLOBAL_STYLE = """<style>
[data-testid="stSliderThumbValue"] { color: inherit; }
[data-testid="stTabs"] [role="tablist"] { gap: 8px; flex-wrap: wrap; padding: 6px; margin: 0 -6px; }
[data-testid="stTabs"] [role="tablist"]::after,
[data-testid="stTab"] .react-aria-SelectionIndicator { display: none; }
[data-testid="stTab"] {
  height: 34px; padding: 0 16px; border-radius: 999px; outline: none;
  border: 1px solid light-dark(#E0DEDC, #47464C);
  background: light-dark(#F7F4F1, #1C1C25); color: light-dark(#606066, #AAAAAA);
  transition: background-color 0.15s, border-color 0.15s, color 0.15s;
}
[data-testid="stTab"] p { font-weight: 600; color: inherit; }
[data-testid="stTab"]:hover {
  color: light-dark(#15151E, #FFFFFF); border-color: light-dark(#909094, #8A8A90);
}
[data-testid="stTab"][aria-selected="true"] {
  background: #E10600; border-color: #E10600; color: #FFFFFF;
}
/* Streamlit's own halo is a 50% red glow, about 2.5:1 on the page; a solid ring clears 3:1. */
:is(a, button, [role="button"]):focus-visible { outline: 2px solid #E10600; outline-offset: 2px; }
[data-testid="stTab"]:is(:focus, [data-focus-visible]) { box-shadow: none; }
[data-testid="stTab"][data-focus-visible] { outline: 2px solid #E10600; outline-offset: 2px; }
/* Secondary sections are cards that open, so a tab isn't one long page. */
[data-testid="stExpander"] details {
  border: 1px solid light-dark(#E0DEDC, #2A2A34); border-radius: 14px;
  background: light-dark(#F7F4F1, #1C1C25); transition: border-color 0.15s;
}
[data-testid="stExpander"] details:hover { border-color: light-dark(#909094, #8A8A90); }
[data-testid="stExpander"] summary { padding: 16px 20px; background: none; }
[data-testid="stExpander"] summary p { font-size: 1.125rem; font-weight: 700; }
[data-testid="stExpanderDetails"] { padding: 18px 20px 24px; }
/* Key numbers look the same in a block of our own and in Streamlit's metrics. */
.figures { display: flex; flex-wrap: wrap; gap: 20px 40px; }
.figures .value, [data-testid="stMetricValue"] {
  font-size: 2.25rem; font-weight: 700; line-height: 1.1; letter-spacing: -0.02em;
  font-variant-numeric: tabular-nums;
}
.figures .label {
  font-size: 0.9375rem; margin-top: 4px; max-width: 15rem; color: light-dark(#606066, #AAAAAA);
}
@media (max-width: 640px) {
  .figures { gap: 16px 24px; }
  .figures .value, [data-testid="stMetricValue"] { font-size: 1.625rem; }
  [data-testid="stExpander"] summary { padding: 14px; }
  [data-testid="stExpanderDetails"] { padding: 14px 14px 18px; }
}
/* "Nothing here yet" is a quiet note, not a bright blue box. */
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
  background: light-dark(#F7F4F1, #1C1C25); color: light-dark(#606066, #AAAAAA);
  border-left: 4px solid #E10600;
}
/* Chosen drivers are quiet chips: solid red is kept for the open tab. */
[data-tag] {
  background: light-dark(#EDEAE7, #303037) !important;
  color: light-dark(#15151E, #FFFFFF) !important;
}
/* Whatever opens a page rises to meet the pointer and gives under a press. Rows only tint. */
.lift {
  transition: box-shadow 0.25s, border-color 0.25s, scale 0.25s cubic-bezier(0.2, 0.8, 0.2, 1);
}
.lift:focus-visible { position: relative; z-index: 1; }
@media (hover: hover) {
  .lift:hover {
    position: relative; z-index: 1;
    box-shadow: 0 14px 32px light-dark(rgba(21, 21, 30, 0.22), rgba(0, 0, 0, 0.65));
  }
  .hero .name a:hover {
    text-decoration: underline !important; text-decoration-thickness: 3px !important;
  }
}
@media (prefers-reduced-motion: no-preference) {
  @media (hover: hover) { .lift:hover { scale: 1.045; } }
  .lift:focus-visible { scale: 1.045; }
  .lift:active { scale: 0.97; transition-duration: 0.08s; }
}
/* A season of columns doesn't fit a phone, so the points-per-round grid scrolls sideways. */
@media (max-width: 640px) {
  [class*="st-key-heatmap-"] { overflow-x: auto; }
  [class*="st-key-heatmap-"] > * { min-width: 800px; }
  .st-key-replay-ghost > *, .st-key-replay-ghost iframe { flex-basis: 848px; height: 848px; }
}
/* The cross on a chosen driver is only 15 by 7 px, so its tap area is made bigger. */
[data-tag] button { position: relative; }
[data-tag] button::after { content: ""; position: absolute; inset: -12px -6px -12px -5px; }
/* On a phone the sidebar opens over the page, so the page behind it is dimmed and can't be
   tapped by accident: a tap there only closes the sidebar. */
@media (max-width: 768px) {
  [data-testid="stSidebar"] { transition: transform 0.3s, box-shadow 0.3s !important; }
  [data-testid="stSidebar"][aria-expanded="true"] {
    box-shadow: 0 0 0 100vmax rgba(0, 0, 0, 0.55) !important;
  }
  [data-testid="stSidebar"][aria-expanded="true"] ~ * { pointer-events: none; }
  [data-testid="stSidebarContent"] { overscroll-behavior: contain; }
  [data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapseButton"] button,
  [data-testid="stExpandSidebarButton"] { min-width: 44px; min-height: 44px; }
}
@media (prefers-reduced-motion: reduce) {
  [data-testid="stSidebar"], [data-testid="stTab"], .lift { transition: none !important; }
}
/* On touch screens Plotly's drag layer swallows swipes, so the page can't be scrolled from a
   chart, and the table toolbar is always shown, on top of whatever is above the table. */
@media (hover: none) {
  .js-plotly-plot .draglayer * { pointer-events: none !important; }
  [data-testid="stElementContainer"]:has(> * > [data-testid="stDataFrame"]) { margin-top: 28px; }
}
</style>"""

# formula1.com's sector purple and positive green, used for the fastest and personal-best laps.
FASTEST = "background-color: #5300A6; color: #FFFFFF"
PERSONAL_BEST = "background-color: #28973E; color: #15151E"
FAVOURITE_ROW = "background-color: rgba(225, 6, 0, 0.12)"
# Each tint also gets a mark in the cell text, so none of them is colour alone.
FASTEST_MARK = " ◆"
PERSONAL_BEST_MARK = " ●"
FAVOURITE_MARK = " ★"

# The AI strategist page: your plan to scale, and everyone's results in the simulated races.
STRATEGIST_STYLE = """<style>
.plan { display: flex; margin-top: 4px; }
.plan span {
  container-type: inline-size;
  display: flex; align-items: center; gap: 6px; min-width: 0; height: 30px; padding: 0 3px;
  border-radius: 15px; overflow: hidden; background: #15151E; color: #FFFFFF;
  box-shadow: inset 0 0 0 1px light-dark(transparent, #47464C);
}
.plan img { width: 24px; height: 24px; flex: none; }
.plan i { font: 700 13px var(--st-font, inherit); font-variant-numeric: tabular-nums; }
@container (max-width: 47px) { .plan i { display: none; } }
.st-key-beat .sr {
  position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%);
  white-space: nowrap;
}
.verdict { font-size: 1.5rem; font-weight: 700; line-height: 1.25; margin: 0; }
.verdict + p { margin: 2px 0 20px; }
.ends {
  display: grid; grid-template-columns: minmax(0, 288px) minmax(80px, 1fr); gap: 16px;
  padding: 0 12px 6px; font-size: 14px; color: light-dark(#606066, #AAAAAA);
}
.ends > :last-child:not(:first-child) { display: flex; justify-content: space-between; }
.ends i { font-style: normal; }
p.ends { display: block; padding: 0; margin: 24px 0 0; }
ol.places { list-style: none; margin: 0; padding: 0; }
.places li {
  display: grid; grid-template-columns: 72px minmax(0, 200px) minmax(80px, 1fr); gap: 16px;
  align-items: center; margin: 0; padding: 10px 12px;
  border-top: 1px solid light-dark(#E0DEDC, #47464C);
}
.places li:last-child { border-bottom: 1px solid light-dark(#E0DEDC, #47464C); }
.places .you { background: rgba(225, 6, 0, 0.12); }
.places .value {
  font-size: 2.25rem; font-weight: 700; line-height: 1.1; letter-spacing: -0.02em;
  font-variant-numeric: tabular-nums;
}
.places small {
  display: block; font-size: 14px; line-height: 1.35; color: light-dark(#606066, #AAAAAA);
}
.places .you small { color: inherit; }
.places .scale { position: relative; height: 2px; background: light-dark(#77777D, #8A8A90); }
.places .scale i {
  position: absolute; top: -6px; width: 14px; height: 14px; margin-left: -7px; border-radius: 50%;
  background: light-dark(#15151E, #FFFFFF);
}
.places .you .scale i { background: #E10600; border-radius: 2px; rotate: 45deg; }
.st-key-beat .who { font-size: 1rem; margin: 14px 0 0; padding: 0; }
.split { display: flex; gap: 2px; height: 16px; margin: 6px 0; }
.split i { min-width: 2px; border-radius: 3px; }
.counts { display: flex; flex-wrap: wrap; gap: 4px 24px; font-size: 15px; }
.counts b { font-variant-numeric: tabular-nums; }
.counts i {
  display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px;
}
:is(.split, .counts) .ahead { background: #E10600; }
:is(.split, .counts) .level { background: light-dark(#909094, #6A6A74); }
:is(.split, .counts) .behind {
  background: repeating-linear-gradient(45deg, currentColor 0 2px, transparent 2px 6px);
  box-shadow: inset 0 0 0 1px currentColor;
}
/* The choice made is filled like an open tab: Streamlit's red on pink, also its hover, is under
   4.5:1. */
.st-key-beat [role="radio"][aria-checked="true"] {
  background: #E10600 !important; border-color: #E10600 !important; color: #FFFFFF !important;
}
/* High contrast: these mean something by their fill. */
@media (forced-colors: active) {
  .st-key-beat [role="radio"][aria-checked="true"],
  :is(.split, .counts, .scale) i, .scale, .plan span { forced-color-adjust: none; }
  .places .you { outline: 2px solid; outline-offset: -2px; }
}
@media (hover: none) {
  .st-key-beat :is(button, [data-testid="stNumberInputContainer"]) { min-height: 44px; }
  .st-key-beat :is([role="radio"], [data-testid="stNumberInputContainer"] button) {
    min-width: 44px;
  }
  .st-key-beat input[type="number"] { padding-right: 0; }
}
@media (max-width: 640px) {
  .ends { grid-template-columns: 1fr; }
  .ends > :last-child:not(:first-child), .places .scale { display: none; }
  .places li { grid-template-columns: 64px minmax(0, 1fr); }
  .places .value { font-size: 1.625rem; }
}
</style>"""

TILES_STYLE = """<style>
.tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(128px, 1fr)); gap: 8px; }
.tiles .tile {
  padding: 12px 14px; border-radius: 12px; min-width: 0; text-decoration: none !important;
}
.tiles .over, .tiles .under { font-size: 13px; }
.tiles .main { font-size: 18px; font-weight: 700; line-height: 1.2; overflow-wrap: anywhere; }
@media (prefers-reduced-motion: no-preference) {
  .tiles .tile { animation: tile-in 0.4s ease-out calc(var(--at) * 25ms) backwards; }
}
@keyframes tile-in { from { opacity: 0; transform: translateY(12px); } }
</style>"""


def tiles(items: list[tuple[str, str, str, str, str, str]]) -> str:
    """Coloured tiles: fill, ink, the line above, the name, the line below and a link or ""."""
    cells = "".join(
        (
            f'<a class="tile lift" href="{html.escape(href)}" target="_self"'
            if href
            else '<div class="tile"'
        )
        + f' style="--at:{at};background:{fill};color:{ink}">'
        f'<div class="over">{html.escape(over)}</div><div class="main">{html.escape(main)}</div>'
        f'<div class="under">{html.escape(under)}</div>' + ("</a>" if href else "</div>")
        for at, (fill, ink, over, main, under, href) in enumerate(items)
    )
    return f'{TILES_STYLE}<div class="tiles">{cells}</div>'


def pill(text: str, fill: str, ink: str, width: int) -> str:
    """A rounded label as an image, for table columns that can only hold images or text."""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="22" '
        f'viewBox="0 0 {width} 22"><rect width="{width}" height="22" rx="11" '
        f'fill="{fill}"/><text x="{width / 2:g}" y="15" text-anchor="middle" '
        f'font-family="Arial, Helvetica, sans-serif" font-size="11" font-weight="700" '
        f'fill="{ink}">{html.escape(text)}</text></svg>'
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def mark(table: pd.DataFrame, rows: object, column: str, symbol: str) -> pd.DataFrame:
    """A copy of the table with a symbol after the text of one column, on the chosen rows."""
    rows = np.asarray(rows, dtype=bool)
    table = table.copy()
    table.loc[rows, column] = table.loc[rows, column].astype(str) + symbol
    return table


def favourite_rows(table: pd.DataFrame, marked: pd.Series, column: str | None = "Driver") -> Styler:
    rows = marked.to_numpy()
    if column:
        table = mark(table, rows, column, FAVOURITE_MARK)
    return table.style.apply(
        lambda frame: pd.DataFrame(
            [[FAVOURITE_ROW if mark else ""] * frame.shape[1] for mark in rows],
            index=frame.index,
            columns=frame.columns,
        ),
        axis=None,
    )


def figures(facts: list[tuple[str, str]]) -> str:
    """Key numbers in a row, each large with the words that explain it beneath."""
    cells = "".join(
        f'<div><div class="value">{html.escape(value)}</div>'
        f'<div class="label">{html.escape(label)}</div></div>'
        for value, label in facts
    )
    return f'<div class="figures">{cells}</div>'
