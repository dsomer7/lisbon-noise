"""Contour lines of a noise map: where they run, how much they enclose, and a file for other programs."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from contourpy import contour_generator

from lisnoise.airport import TO_LOCAL
from lisnoise.grid import Grid

SILENCE = -100.0  # dB: stands in for -inf, which can't be interpolated


def signed_area(line: np.ndarray) -> float:
    """The area inside a closed line of (x, y) points: positive counter-clockwise, negative clockwise.

    The "shoelace formula": half the sum of x1·y2 − x2·y1 over all the pieces.
    """
    x, y = (line - line[0]).T  # near zero, so that nothing gets lost in rounding
    return 0.5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))


@dataclass(frozen=True)
class Contour:
    """All the lines of one level. The loud side is always on their left."""
    level: float
    lines: list[np.ndarray]  # each closed, with a row (x, y) in metres per point

    @property
    def area_km2(self) -> float:
        """The area that is louder. A quiet island's line runs clockwise, so it subtracts itself."""
        return sum(signed_area(line) for line in self.lines) / 1e6

    @property
    def length_km(self) -> float:
        return sum(np.hypot(*np.diff(line, axis=0).T).sum() for line in self.lines) / 1000


def find_contour(grid: Grid, values: np.ndarray, level: float) -> Contour:
    """The lines where a map has exactly this level, straight between neighbouring listeners."""
    lines = contour_generator(grid.x, grid.y, np.maximum(values, SILENCE)).lines(level)
    for line in lines:
        if not np.array_equal(line[0], line[-1]):
            raise ValueError(f"the {level:g} dB contour runs out of the grid: make the grid larger")
    return Contour(level, lines)


def coarser(grid: Grid, values: np.ndarray, every: int) -> tuple[Grid, np.ndarray]:
    """The same map with only every 2nd, 3rd... row and column."""
    return Grid(grid.x[::every], grid.y[::every]), values[::every, ::every]


def write_geojson(contours: list[Contour], path: Path, metric: str) -> None:
    """The contours in longitude and latitude, in a format that nearly every map program reads."""
    features = []
    for contour in contours:
        lines = []
        for line in contour.lines:
            lon, lat = TO_LOCAL.transform(*line.T, direction="INVERSE")
            lines.append(np.column_stack([lon, lat]).round(6).tolist())  # 6 decimals: 0.1 m
        features.append({
            "type": "Feature",
            "properties": {"metric": metric, "level_db": contour.level, "area_km2": round(contour.area_km2, 2)},
            "geometry": {"type": "MultiLineString", "coordinates": lines},
        })
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
