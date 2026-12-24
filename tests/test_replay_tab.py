import pytest

from views.replay_tab import HEIGHTS


@pytest.mark.parametrize("event", HEIGHTS)
def test_track_heights_join_up_and_start_from_the_lowest_point(event):
    heights = HEIGHTS[event]
    assert heights[0] == heights[-1]
    assert min(heights) == 0
