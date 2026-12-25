from html.parser import HTMLParser

import pandas as pd
from streamlit.testing.v1 import AppTest


class _Tables(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self.cell: str | None = None
        self.image = ""

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "table":
            self.tables.append([])
        elif tag == "tr":
            self.tables[-1].append([])
        elif tag in ("th", "td"):
            self.cell, self.image = "", ""
        elif tag == "img":
            self.image = attrs["src"]
        elif tag == "button":
            self.image = attrs.get("aria-label", "")

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag in ("th", "td"):
            self.tables[-1][-1].append(self.cell.strip() or self.image)
            self.cell = None


def read_tables(markup: str) -> list[pd.DataFrame]:
    parser = _Tables()
    parser.feed(markup)
    return [pd.DataFrame(rows[1:], columns=rows[0]) for rows in parser.tables]


def page_tables(app: AppTest) -> list[pd.DataFrame]:
    """Every table on the page as shown: text, or the picture where a cell has only that."""
    blocks = [block.proto.body for block in app.get("html")]
    return [table for body in blocks if "<table" in body for table in read_tables(body)]
