import pandas as pd

from views import results_tab, theme, timing_tab


def test_mark_adds_a_symbol_to_the_chosen_rows_only():
    table = pd.DataFrame({"Driver": ["VER", "NOR"]}, index=[5, 9])
    marked = theme.mark(table, pd.Series([False, True]), "Driver", theme.FASTEST_MARK)
    assert marked["Driver"].tolist() == ["VER", "NOR ◆"]
    assert table["Driver"].tolist() == ["VER", "NOR"]


def test_favourite_rows_tint_and_star_the_same_rows():
    table = pd.DataFrame({"Driver": ["VER", "NOR"], "Points": [1, 2]})
    styler = theme.favourite_rows(table, pd.Series([True, False]))
    assert styler.data["Driver"].tolist() == ["VER ★", "NOR"]
    assert theme.favourite_rows(table, pd.Series([True, False]), column=None).data.equals(table)


def test_tower_marks_fastest_and_personal_best_laps_as_well_as_colouring_them():
    standing = pd.DataFrame(
        {
            "Driver": ["VER", "NOR", "LEC"],
            "LastFastest": [True, False, False],
            "LastPersonalBest": [True, True, False],
            "BestFastest": [True, False, False],
        }
    )
    table = pd.DataFrame(
        {
            "Driver": standing["Driver"],
            "Last lap": ["1:21.000", "1:22.000", "1:23.000"],
            "Best lap": ["1:21.000", "1:22.000", "1:23.000"],
        }
    )
    shown = timing_tab.tower_style(table, standing, "LEC").data
    assert shown["Last lap"].tolist() == ["1:21.000 ◆", "1:22.000 ●", "1:23.000"]
    assert shown["Best lap"].tolist() == ["1:21.000 ◆", "1:22.000", "1:23.000"]
    assert shown["Driver"].tolist() == ["VER", "NOR", "LEC ★"]


def test_qualifying_table_keeps_the_favourite_tint_after_the_star_is_added(monkeypatch):
    monkeypatch.setattr(results_tab, "favourite", lambda: "LEC")
    table = pd.DataFrame({"Driver": ["NOR", "LEC"], "Q1": ["1:19.9", "1:20.0"]})
    times = pd.DataFrame({"Q1": [79.9, 80.0]})
    styler = results_tab.fastest_cells(table, ["Q1"], times)
    html = styler.to_html()
    assert styler.data["Driver"].tolist() == ["NOR", "LEC ★"]
    assert styler.data["Q1"].tolist() == ["1:19.9 ◆", "1:20.0"]
    assert "rgba(225, 6, 0, 0.12)" in html
    assert "#5300A6" in html
