import pandas as pd
import streamlit as st
from page_tables import read_tables

from views import tables, theme
from views.links import driver_links


def test_a_table_escapes_text_and_marks_missing_values():
    table = pd.DataFrame({"Driver": ["<b>VER</b>", None], "Lap": [3.0, None]})

    markup = tables.markup(table)

    assert "<b>VER" not in markup
    assert read_tables(markup)[0].to_numpy().tolist() == [["<b>VER</b>", "3"], ["–", "–"]]


def test_bars_are_sized_and_coloured_by_row():
    table = pd.DataFrame({"Driver": ["VER", "NOR"], "Points": [50, 25]})
    config = {"Points": st.column_config.ProgressColumn(max_value=50, format="%d")}

    markup = tables.markup(table, config, colors=["#111111", "#222222"])

    first, second = markup.split("<tr ")[1:]
    assert "#111111" in first and "--share:100.0%" in first
    assert "#222222" in second and "--share:50.0%" in second


def test_the_race_name_is_pinned_in_the_heading_and_every_row():
    markup = tables.markup(pd.DataFrame({"Round": [1, 2], "Grand Prix": ["Miami", "Monaco"]}))

    assert markup.count('<span class="pin">') == 1
    assert markup.count(" pin") == 2


def test_the_year_is_pinned_when_every_row_is_the_same_race():
    markup = tables.markup(pd.DataFrame({"Year": ["2026"], "Grand Prix": ["Monaco"]}))

    assert '<span class="pin">Year</span>' in markup
    assert '<span class="pin">Grand Prix</span>' not in markup


def test_drivers_link_to_their_page_even_when_marked_as_the_favourite():
    links = driver_links(2025, ["VER", "NOR"], ["Max Verstappen", "Lando Norris"])
    table = pd.DataFrame({"Driver": [f"Max Verstappen{theme.FAVOURITE_MARK}", "Someone Else"]})

    first, second = tables.markup(table, links=links).split("<tr>")[2:]

    assert 'href="driver?season=2025&amp;who=VER"' in first
    assert "<a " not in second


def test_only_tiles_with_a_page_are_links():
    opens = ("#111111", "#FFFFFF", "Spain", "VER", "from pole", "./?season=2025&race=spain")

    linked, plain = theme.tiles([opens]), theme.tiles([(*opens[:5], "")])

    assert 'href="./?season=2025&amp;race=spain"' in linked
    assert "href" not in plain
