"""Tables as page content: roomy rows, bars and badges in the cells, and headers that sort."""

import hashlib
import html
from collections.abc import Callable, Sequence

import pandas as pd
import streamlit as st
from pandas.io.formats.style import Styler

from views import theme

MISSING = "–"
# Longer text than this wraps; anything shorter stays on one line.
WRAP_AFTER = 34
STYLE = (
    """<style>
.table-scroll {
  overflow: auto; border: 1px solid light-dark(#E0DEDC, #2A2A34); border-radius: 14px;
}
.table-scroll:focus-visible { outline: 2px solid #E10600; outline-offset: 2px; }
.table-scroll table {
  border-collapse: separate; border-spacing: 0; margin: 0; font-size: 15px;
  font-variant-numeric: tabular-nums;
}
.table-scroll table.wide { width: 100%; }
.table-scroll :is(th, td) {
  border: 0; padding: 9px 12px; text-align: left; white-space: nowrap; vertical-align: middle;
}
.table-scroll td { border-top: 1px solid light-dark(#EDEAE7, #2A2A34); height: 46px; }
.table-scroll th {
  position: sticky; top: 0; z-index: 1; padding: 0; background: light-dark(#F7F4F1, #1C1C25);
}
.table-scroll th button {
  all: unset; box-sizing: border-box; width: 100%; padding: 11px 12px; cursor: pointer;
  font-size: 13px; font-weight: 600; color: light-dark(#606066, #AAAAAA);
}
.table-scroll th button:hover { color: light-dark(#15151E, #FFFFFF); }
.table-scroll th button:focus-visible { outline: 2px solid #E10600; outline-offset: -2px; }
.table-scroll th button[title] { text-decoration: underline dotted; text-underline-offset: 4px; }
.table-scroll th[aria-sort="ascending"] button::after { content: " ↑"; }
.table-scroll th[aria-sort="descending"] button::after { content: " ↓"; }
.table-scroll td.number { text-align: right; }
.table-scroll th:has(.number) button { text-align: right; }
.table-scroll td.place { font-size: 19px; font-weight: 700; }
.table-scroll td.name { font-weight: 600; }
.table-scroll td.long { white-space: normal; min-width: 240px; }
.table-scroll tbody tr { cursor: pointer; }
.table-scroll td { transition: box-shadow 0.12s; }
.table-scroll tbody tr:hover td { box-shadow: inset 0 0 0 99px rgba(128, 128, 136, 0.16); }
.table-scroll tbody tr.picked td { box-shadow: inset 0 0 0 99px rgba(225, 6, 0, 0.2); }
.table-scroll tbody tr:is(:hover, .picked) td:first-child {
  box-shadow: inset 4px 0 var(--color, #E10600), inset 0 0 0 99px var(--tint);
}
.table-scroll tbody tr { --tint: rgba(128, 128, 136, 0.16); }
.table-scroll tbody tr.picked { --tint: rgba(225, 6, 0, 0.2); }
.table-scroll td a {
  color: inherit !important; text-decoration: underline; text-underline-offset: 4px;
  text-decoration-color: rgba(128, 128, 136, 0.6); padding: 10px 6px 10px 0;
}
.table-scroll td a:hover { text-decoration-color: currentColor; }
.table-scroll td img { display: inline-block; vertical-align: middle; max-width: none; }
.table-scroll .meter { display: flex; align-items: center; gap: 10px; min-width: 130px; }
.table-scroll .meter b { min-width: 3ch; text-align: right; }
.table-scroll .meter i {
  flex: 1; height: 8px; border-radius: 4px; background: light-dark(#E0DEDC, #303037);
}
.table-scroll .meter i::before {
  content: ""; display: block; height: 100%; width: var(--share); border-radius: inherit;
  background: var(--color, #E10600);
}
@media (max-width: 640px) {
  .table-scroll :is(th button, td) { padding-left: 8px; padding-right: 8px; }
  .table-scroll td.name { white-space: normal; }
  .table-scroll, .table-scroll td.pin { background: light-dark(#FFFFFF, #15151E); }
  /* A pixel past the edge, or scrolled text shows beside it. */
  .table-scroll :is(td.pin, th:has(.pin)) { position: sticky; left: -1px; }
  .table-scroll th:has(.pin) { z-index: 2; }
}
@media (prefers-reduced-motion: no-preference) {
  .table-scroll table:not(.still) tbody tr { animation: row-in 0.35s ease-out backwards; }
  .table-scroll table:not(.still) .meter i::before {
    animation: meter-in 0.7s ease-out 0.2s backwards;
  }
"""
    + "".join(
        f"  .table-scroll table tbody tr:nth-child({row}) {{ animation-delay: {row * 22}ms; }}\n"
        for row in range(2, 23)
    )
    + """}
@keyframes row-in { from { opacity: 0; transform: translateY(8px); } }
@keyframes meter-in { from { width: 0; } }
</style>"""
)
# One listener for the whole app: Streamlit redraws tables, and theirs would be lost.
SORT_SCRIPT = """<script>
if (!window.tableSorting) {
  window.tableSorting = true;
  const value = (row, at) => {
    const cell = row.cells[at], held = cell.querySelector("[data-v]");
    const text = held ? held.dataset.v : cell.textContent.trim().replace("−", "-");
    const time = text.match(/^(\\d+):(\\d+(?:\\.\\d+)?)/);
    if (time) return time[1] * 60 + Number(time[2]);
    if (text === "" || text === "–") return null;
    return /^[+-]?\\.?\\d/.test(text) ? parseFloat(text) : text;
  };
  document.addEventListener("click", (event) => {
    const row = event.target.closest?.(".table-scroll tbody tr");
    // A click marks the row to follow it across, unless it opened a link or selected text.
    if (row && !event.target.closest("a") && getSelection().isCollapsed) {
      row.classList.toggle("picked");
    }
    const button = event.target.closest?.(".table-scroll th button");
    if (!button) return;
    const head = button.closest("th"), table = head.closest("table"), body = table.tBodies[0];
    const down = head.getAttribute("aria-sort") === "ascending";
    const rows = [...body.rows].map((row) => [value(row, head.cellIndex), row]);
    rows.sort(([a], [b]) => {
      if (a === null || b === null) return (a === null) - (b === null);
      const order = typeof a === "number" && typeof b === "number"
        ? a - b : String(a).localeCompare(String(b), undefined, { numeric: true });
      return down ? -order : order;
    });
    for (const other of head.parentElement.cells) other.removeAttribute("aria-sort");
    head.setAttribute("aria-sort", down ? "descending" : "ascending");
    table.classList.add("still");
    body.append(...rows.map(([, row]) => row));
  });
}
</script>"""


def cell_writer(config: dict, placeholder: str, links: dict[str, str]) -> Callable[[object], str]:
    kind = config.get("type_config") or {}
    pattern = kind.get("format")

    def write(value: object) -> str:
        if value is None or pd.isna(value) or value == "":
            return placeholder
        if kind.get("type") == "image":
            return f'<img src="{html.escape(str(value))}" alt="">'
        number = isinstance(value, (int, float)) or hasattr(value, "dtype")
        if not number:
            text = html.escape(str(value))
            href = links.get(str(value).removesuffix(theme.FAVOURITE_MARK))
            if href:
                return f'<a href="{html.escape(href)}" target="_self">{text}</a>'
            return text
        text = html.escape(pattern % value if pattern else f"{value:g}")
        if kind.get("type") == "progress":
            low, high = kind.get("min_value") or 0, kind.get("max_value") or 100
            share = min(max((value - low) / (high - low), 0), 1) if high > low else 0
            return (
                f'<span class="meter" data-v="{value}"><b>{text}</b>'
                f'<i style="--share:{share:.1%}"></i></span>'
            )
        return f'<span data-v="{value}">{text}</span>'

    return write


def cell_class(name: str, column: pd.Series, config: dict) -> list[str]:
    kind = (config.get("type_config") or {}).get("type")
    if name in ("Pos", "Position"):
        return ["place"] * len(column)
    if kind not in ("image", "progress") and pd.api.types.is_numeric_dtype(column):
        return ["number"] * len(column)
    names = "name" if name in ("Driver", "Teammate") else ""
    return [
        "long" if kind != "image" and isinstance(value, str) and len(value) > WRAP_AFTER else names
        for value in column
    ]


def markup(
    table: pd.DataFrame | Styler,
    column_config: dict | None = None,
    placeholder: str = MISSING,
    height: int | None = None,
    wide: bool = True,
    colors: Sequence[str] = (),
    links: dict[str, str] | None = None,
) -> str:
    """The table as HTML; colors fill each row's bar, and links open the names they are keyed by."""
    styler = table if isinstance(table, Styler) else table.style
    frame = styler.data
    configs = {name: (column_config or {}).get(name) or {} for name in frame.columns}
    classes = pd.DataFrame(
        {name: cell_class(name, frame[name], configs[name]) for name in frame.columns},
        index=frame.index,
    )
    # What names the race stays in view while a phone scrolls the rest.
    pinned = next((name for name in ("Year", "Grand Prix") if name in frame), None)
    if pinned:
        classes[pinned] += " pin"
    for name in frame.columns:
        named = links if links and name in ("Driver", "Teammate") else {}
        styler.format(cell_writer(configs[name], placeholder, named), subset=[name])
    heads = []
    for name in frame.columns:
        label = configs[name].get("label")
        label = str(name) if label is None else label
        tip = configs[name].get("help")
        tip = f' title="{html.escape(tip)}"' if tip else ""
        if not label:
            tip = f' aria-label="{html.escape(str(name))}"'
        kinds = [k for k in ("number", "pin") if classes[name].str.contains(k).any()]
        kind = f' class="{" ".join(kinds)}"' if kinds else ""
        heads.append(f"<button{tip}><span{kind}>{html.escape(label)}</span></button>")
    styler.set_td_classes(classes).hide(axis="index")
    styler.format_index(dict(zip(frame.columns, heads, strict=True)).get, axis=1)
    styler.set_table_attributes(f'class="{"wide" if wide else ""}"')
    styler.set_uuid("0")
    body = styler.to_html()
    head, *rows = body.split("<tbody>")[1].split("<tr>")
    if len(colors):
        rows = [
            f'<tr style="--color:{color}">{row}' for color, row in zip(colors, rows, strict=True)
        ]
        body = body.split("<tbody>")[0] + "<tbody>" + head + "".join(rows)
    # The id follows the contents, so an unchanged table isn't drawn, or animated, again.
    body = body.replace("T_0", "T_" + hashlib.md5(body.encode()).hexdigest()[:10])
    limit = f' style="max-height:{height}px"' if height else ""
    return (
        f'<div class="table-scroll" tabindex="0" role="region" aria-label="Table"{limit}>'
        f"{body}</div>"
    )


def show(
    table: pd.DataFrame | Styler, column_config: dict | None = None, **options: object
) -> None:
    st.html(markup(table, column_config, **options))
