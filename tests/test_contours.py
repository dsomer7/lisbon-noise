import json

import numpy as np
import pytest

from lisnoise.airport import ARP_LAT, ARP_LON
from lisnoise.contours import Contour, coarser, find_contour, signed_area, write_geojson
from lisnoise.grid import Grid

GRID = Grid.cover(-5000, 5000, -5000, 5000, 100)
X, Y = np.meshgrid(GRID.x, GRID.y)
R = np.hypot(X, Y)


def test_signed_area():
    square = np.array([[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]], dtype=float)
    assert signed_area(square) == 4
    assert signed_area(square[::-1]) == -4
    assert signed_area(square + 1e7) == 4


def test_a_round_hill():
    contour = find_contour(GRID, 80 - R / 100, 60)  # 60 dB at exactly 2 km
    assert len(contour.lines) == 1
    assert contour.area_km2 == pytest.approx(np.pi * 2**2, rel=0.002)
    assert contour.length_km == pytest.approx(2 * np.pi * 2, rel=0.002)


def test_a_quiet_island_is_not_counted():
    ring = 80 - np.abs(R - 2000) / 50  # loudest at 2 km; 70 dB at 1.5 and 2.5 km
    contour = find_contour(GRID, ring, 70)
    assert len(contour.lines) == 2
    assert contour.area_km2 == pytest.approx(np.pi * (2.5**2 - 1.5**2), rel=0.003)


def test_right_next_to_silence():
    values = np.where(R < 2000, 70, -np.inf)  # a cliff: the line has to pass between 70 and nothing
    assert find_contour(GRID, values, 60).area_km2 == pytest.approx(np.pi * 2**2, rel=0.06)


def test_nothing_that_loud():
    assert find_contour(GRID, 80 - R / 100, 90).area_km2 == 0


def test_a_contour_that_leaves_the_grid():
    with pytest.raises(ValueError, match="make the grid larger"):
        find_contour(GRID, 80 - R / 100, 20)


def test_coarser():
    grid, values = coarser(GRID, R, 2)
    assert grid.shape == values.shape == (51, 51)
    assert grid.x[1] - grid.x[0] == 200


def test_geojson(tmp_path):
    path = tmp_path / "test.geojson"
    write_geojson([Contour(55, [np.array([[0.0, 0], [1000, 0], [0, 1000], [0, 0]])])], path, "Lden")
    feature = json.loads(path.read_text())["features"][0]
    assert feature["properties"] == {"metric": "Lden", "level_db": 55, "area_km2": 0.5}
    lon, lat = feature["geometry"]["coordinates"][0][0]  # longitude comes first in GeoJSON
    assert (lat, lon) == pytest.approx((ARP_LAT, ARP_LON))
