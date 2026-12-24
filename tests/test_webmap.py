import json

import numpy as np
import pytest

from lisnoise.airport import TO_LOCAL
from lisnoise.grid import Grid
from lisnoise.webmap import Layer, band, lonlat_grid, write_page

GRID = Grid.cover(west=-3000, east=3000, south=-3000, north=3000, step=50)
X, Y = np.meshgrid(GRID.x, GRID.y)
HILL = 80 - np.hypot(X, Y) / 100  # a cone: 80 dB in the middle, 10 dB less for every kilometre
LAYER = Layer("Lden", "dB", "loud </script> louder", HILL, [55, 60, 65, 70, 75])


def test_a_band_of_a_cone_is_a_ring():
    polygons, area = band(GRID, HILL, 60, 70)
    assert len(polygons) == 1 and len(polygons[0]) == 2  # one polygon: the outside and one hole
    assert area == pytest.approx(np.pi * (2**2 - 1**2), rel=0.002)


def test_the_loudest_band_has_no_upper_end():
    polygons, area = band(GRID, HILL, 75, np.inf)
    assert len(polygons[0]) == 1
    assert area == pytest.approx(np.pi * 0.5**2, rel=0.01)


def test_a_click_finds_the_right_listener():
    description, row, column = lonlat_grid(GRID, 200)
    lon, lat = TO_LOCAL.transform(1230, -870, direction="INVERSE")  # the same sums as in map.html
    c = round((lon - description["west"]) / description["step_lon"])
    r = round((lat - description["south"]) / description["step_lat"])
    x, y = GRID.x[column[r, c]], GRID.y[row[r, c]]
    assert np.hypot(x - 1230, y + 870) < 200


def test_the_page_can_be_read_back(tmp_path):
    texts = {"date": "2 December 2026", "summary": "s", "caveat": "c"}
    write_page(tmp_path / "maps" / "map.html", GRID, [LAYER], [], texts)
    page = (tmp_path / "maps" / "map.html").read_text(encoding="utf-8")
    text = page.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    data = json.loads(text)
    assert data["metrics"]["Lden"]["meaning"] == "loud </script> louder"
    grid = data["grid"]
    assert len(data["metrics"]["Lden"]["levels"]) == grid["rows"] * grid["columns"]
    assert max(data["metrics"]["Lden"]["levels"]) == 80
    assert "ODbL" in data["credits"]
