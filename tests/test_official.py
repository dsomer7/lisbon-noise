import numpy as np
import pandas as pd
import pytest

from lisnoise.contours import Contour
from lisnoise.official import (
    LDEN_2023,
    MOVEMENTS_2023,
    fit_placement,
    group_marks,
    inside,
    like_2023,
    official_contours,
)
from lisnoise.stations import load_stations


def test_fit_placement_finds_scale_turn_and_shift():
    page = np.array([[0.0, 0], [100, 0], [100, 50], [20, 80]])
    angle = np.radians(30)
    turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    placement = fit_placement(page, 2.5 * page @ turn + [1000, -500])
    assert placement.scale == pytest.approx(2.5)
    assert placement.turn_deg == pytest.approx(30)
    assert placement(np.array([[0.0, 0]]))[0] == pytest.approx([1000, -500])


def test_group_marks():
    slices = [np.array([[x, y], [x + 10, y + 5]], dtype=float) for x, y in [(0, 0), (900, 0), (0, 10), (900, 10)]]
    assert group_marks(slices).tolist() == [[5, 7.5], [905, 7.5]]


def test_inside():
    square = Contour(55, [np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], dtype=float)])
    assert inside(square, [5, 15], [5, 5]).tolist() == [True, False]


@pytest.mark.parametrize("metric, scale", [("Lden", 120_000), ("Ln", 150_000)])
def test_the_official_maps_land_in_place(metric, scale):
    contours, placement, errors = official_contours(metric)
    assert placement.scale / (0.06 / 72 * 0.0254) == pytest.approx(scale, rel=0.001)
    assert errors.max() < 5  # metres
    areas = [contour.area_km2 for contour in contours.values()]
    assert areas == sorted(areas, reverse=True)


def test_stations_are_in_the_contours_the_report_says():
    contours, _, _ = official_contours("Lden")
    for name, place in load_stations().iterrows():
        for level, contour in contours.items():
            assert inside(contour, place["x"], place["y"]) == (LDEN_2023.loc[name, "map 2023"] > level), (name, level)


def test_like_2023():
    moves = pd.DataFrame({"kind": ["arrival", "arrival", "arrival", "departure"], "runway": "02"})
    periods = pd.Series(["day", "day", "night", "day"])
    weights = like_2023(moves, periods, np.array([True, True, True, False]))
    assert weights[:2].sum() * 365 == pytest.approx(MOVEMENTS_2023.loc[("arrival", "02"), "day"])
    assert weights[2] * 365 == pytest.approx(MOVEMENTS_2023.loc[("arrival", "02"), "night"])
    assert weights[3] == 0
