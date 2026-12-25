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
/* Chosen drivers are quiet chips: solid red is kept for the open tab. */
[data-tag] {
  background: light-dark(#EDEAE7, #303037) !important;
  color: light-dark(#15151E, #FFFFFF) !important;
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
  [data-testid="stSidebar"], [data-testid="stTab"] { transition: none !important; }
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
