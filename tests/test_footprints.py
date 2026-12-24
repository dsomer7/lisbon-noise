from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from lisnoise.day import is_military
from lisnoise.footprints import calculate, fingerprint, load_footprints
from lisnoise.grid import Grid, footprint
from test_grid import take_off

GRID = Grid.cover(-1000, 1000, 0, 4000, 500)


def two_flights():
    first = take_off()
    return [first, replace(first, segments=first.segments.assign(z1=first.segments["z1"] + 300))]


def test_calculate_keeps_the_order():
    movements = two_flights()
    result = calculate(movements, GRID, workers=2)
    assert result.shape == (2, 2, *GRID.shape)
    for i, movement in enumerate(movements):
        sel, lamax = footprint(movement, GRID)
        assert result[0, i] == pytest.approx(sel)
        assert result[1, i] == pytest.approx(lamax)


def test_fingerprint_notices_changes():
    movements = two_flights()
    same = fingerprint(movements, GRID)
    assert fingerprint(two_flights(), GRID) == same
    assert fingerprint(movements[::-1], GRID) != same
    assert fingerprint(movements, Grid.cover(-1000, 1000, 0, 4000, 250)) != same
    assert fingerprint([replace(movements[0], kind="arrival"), movements[1]], GRID) != same


def test_the_second_time_comes_from_the_disk(tmp_path, capsys):
    cache = tmp_path / "footprints.npy"
    first = load_footprints(two_flights(), GRID, cache)
    assert "calculating" in capsys.readouterr().out
    second = load_footprints(two_flights(), GRID, cache)
    assert capsys.readouterr().out == ""
    assert np.array_equal(first, second)


def test_is_military():
    registrations = pd.Series(["CS-TUA", "16805", "N833MH", None])
    assert is_military(registrations).tolist() == [False, True, False, False]
