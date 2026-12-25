import numpy as np
import pandas as pd
import pytest

from src import circuits
from views.replay_tab import HEIGHTS, track_heights


@pytest.mark.parametrize("circuit", HEIGHTS)
def test_track_heights_join_up_and_start_from_the_lowest_point(circuit):
    assert circuit in circuits.CIRCUITS.values()
    heights = HEIGHTS[circuit]["heights"]
    assert heights[0] == heights[-1]
    assert min(heights) == 0


def test_another_layout_of_a_circuit_gets_no_heights():
    length = HEIGHTS["Yas Marina"]["length"]
    location = next(place for place, name in circuits.CIRCUITS.items() if name == "Yas Marina")

    def straight(metres):
        return pd.DataFrame({"X": np.linspace(0, metres, 50), "Y": 0.0})

    assert track_heights(straight(length), location) == HEIGHTS["Yas Marina"]["heights"]
    assert track_heights(straight(length * 1.05), location) is None
    assert track_heights(straight(length), "Nowhere") is None
