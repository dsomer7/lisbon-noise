import numpy as np
import pandas as pd
import pytest

from lisnoise.anp import Proxy, load_aircraft
from lisnoise.day import Movement
from lisnoise.event import movement_levels
from lisnoise.flightpath import Point, build_segments
from lisnoise.grid import LISBON, Grid, footprint, gap, within_reach
from lisnoise.thrust import Air


def take_off() -> Movement:
    """A straight climb to the north, one segment per kilometre."""
    s = np.arange(0, 30_001, 1000.0)
    profile = [Point(d, 0.08 * d, 90.0, 18000.0) for d in s]
    segments = build_segments(profile, s, np.zeros(len(s)), s)
    aircraft = load_aircraft("A320-211")
    return Movement("departure", aircraft, Proxy("A320-211", 0, 0, "test"), Air(15, 1013.25, 0), profile, segments)


def test_shape_and_cells():
    grid = Grid.cover(west=0, east=400, south=-100, north=100, step=100)
    assert grid.shape == (3, 5)  # both edges are included
    assert grid.cell_km2 == pytest.approx(0.01)


def test_the_blocks_cover_every_listener_once():
    times_seen = np.zeros(LISBON.shape, dtype=int)
    for block in LISBON.blocks():
        times_seen[block] += 1
    assert (times_seen == 1).all()


def test_gap():
    assert gap(0, 10, 15, 20) == 5
    assert gap(15, 20, 0, 10) == 5
    assert gap(0, 10, 5, 20) == 0


def test_within_reach_never_loses_a_near_segment():
    rng = np.random.default_rng(1)
    ends = pd.DataFrame(rng.uniform(-20_000, 20_000, (300, 4)), columns=["x1", "y1", "x2", "y2"])
    x, y = np.meshgrid(np.arange(0, 3200.0, 100), np.arange(0, 3200.0, 100))
    near = within_reach(ends, x, y, 5000)
    for name in ("1", "2"):  # whatever has an end near one of the listeners must be in
        distance = np.hypot(ends[f"x{name}"].to_numpy()[:, None, None] - x,
                            ends[f"y{name}"].to_numpy()[:, None, None] - y).min(axis=(1, 2))
        assert near[distance < 5000].all()
    assert 0 < near.sum() < 300


def test_footprint_is_the_same_as_asking_every_listener():
    grid = Grid.cover(-3000, 3000, -2000, 9000, 250)
    x, y = np.meshgrid(grid.x, grid.y)
    sel, lamax = movement_levels(take_off(), x, y)
    got_sel, got_lamax = footprint(take_off(), grid, reach=np.inf)
    assert got_sel == pytest.approx(sel, abs=1e-4)
    assert got_lamax == pytest.approx(lamax, abs=1e-4)


def test_reach():
    grid = Grid.cover(-60_000, 5000, 0, 5000, 1000)
    exact, _ = footprint(take_off(), grid, reach=np.inf)
    quick, _ = footprint(take_off(), grid)
    assert (quick <= exact + 1e-4).all()  # leaving things out can only make it quieter
    assert np.abs(exact - quick)[exact > 60].max() < 0.05
    assert np.isneginf(quick[0, 0])  # 60 km to the side: nothing at all
