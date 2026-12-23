from views import head_to_head


def test_bars_lean_towards_whoever_is_ahead():
    assert head_to_head.gap_shares(-0.25, 0.5) == (0.5, 0)
    assert head_to_head.gap_shares(2.0, 0.5) == (0, 1)
    assert head_to_head.gap_shares(None, 0.5) == (0, 0)
    assert head_to_head.count_shares(3, 1) == (0.75, 0.25)
    assert head_to_head.count_shares(0, 0) == (0, 0)


def test_teammates_get_different_shades():
    first, second = head_to_head.side_colors("#FF8000", "#FF8000")

    assert first == "#FF8000"
    assert second != first
