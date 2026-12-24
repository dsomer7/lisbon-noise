"""An interactive map as one HTML file: our numbers and drawings on top of OpenStreetMap."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from contourpy import FillType, contour_generator

from lisnoise.airport import TO_LOCAL
from lisnoise.contours import SILENCE, signed_area
from lisnoise.grid import Grid

TEMPLATE = Path(__file__).with_name("map.html")
COLOURS = ["#fed976", "#fd8d3c", "#f03b20", "#bd0026", "#67001f"]  # from pale yellow to dark red

CREDITS = " | ".join([
    'Contains data from <a href="https://adsb.lol">adsb.lol</a>, '
    '<a href="https://opendatacommons.org/licenses/odbl/1-0/">ODbL</a>',
    "Noise: ECAC Doc 29, EASA ANP database v2.3",
    'Measurement: <a href="https://lisbonfinals.com">Lisbon Finals</a>, '
    '<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>',
])  # the base map adds its own


@dataclass(frozen=True)
class Layer:
    """One thing that the map can show: a value for every listener, and where the colours change."""
    name: str
    unit: str
    meaning: str  # a sentence for people who haven't taken this course
    values: np.ndarray
    limits: list[float]  # one per colour, from low to high


def to_lonlat(points: np.ndarray) -> list:
    """Rows of (x, y) in metres as [longitude, latitude]."""
    lon, lat = TO_LOCAL.transform(*points.T, direction="INVERSE")
    return np.column_stack([lon, lat]).round(5).tolist()  # 5 decimals: 1 m


def band(grid: Grid, values: np.ndarray, low: float, high: float) -> tuple[list, float]:
    """The area with values between low and high: GeoJSON polygons, and their size in km²."""
    generator = contour_generator(grid.x, grid.y, np.maximum(values, SILENCE), fill_type=FillType.OuterOffset)
    polygons, area = [], 0.0
    for points, offsets in zip(*generator.filled(low, high)):
        rings = [points[start:end] for start, end in zip(offsets[:-1], offsets[1:])]  # the outside, then the holes
        polygons.append([to_lonlat(ring) for ring in rings])
        area += sum(signed_area(ring) for ring in rings) / 1e6
    return polygons, area


def bands(grid: Grid, layer: Layer) -> dict:
    """All the coloured bands of a layer, as GeoJSON."""
    features = []
    for low, high, colour in zip(layer.limits, [*layer.limits[1:], np.inf], COLOURS):
        polygons, area = band(grid, layer.values, low, high)
        label = f"{low:g} to {high:g} {layer.unit}" if np.isfinite(high) else f"over {low:g} {layer.unit}"
        features.append({"type": "Feature",
                         "properties": {"label": label, "colour": colour, "area_km2": round(area, 1)},
                         "geometry": {"type": "MultiPolygon", "coordinates": polygons}})
    return {"type": "FeatureCollection", "features": features}


def lonlat_grid(grid: Grid, step: float) -> tuple[dict, np.ndarray, np.ndarray]:
    """Points at regular steps of longitude and latitude, and the row and column of the listener next to each.

    A page has no pyproj. With regular degrees, a click becomes a row and a column by one division.
    """
    corners = np.array([[x, y] for x in (grid.x[0], grid.x[-1]) for y in (grid.y[0], grid.y[-1])])
    lon, lat = TO_LOCAL.transform(*corners.T, direction="INVERSE")
    columns, rows = round((grid.x[-1] - grid.x[0]) / step) + 1, round((grid.y[-1] - grid.y[0]) / step) + 1
    lons, lats = np.linspace(lon.min(), lon.max(), columns), np.linspace(lat.min(), lat.max(), rows)
    x, y = TO_LOCAL.transform(*np.meshgrid(lons, lats))
    column = np.clip(np.rint((x - grid.x[0]) / (grid.x[1] - grid.x[0])), 0, len(grid.x) - 1).astype(int)
    row = np.clip(np.rint((y - grid.y[0]) / (grid.y[1] - grid.y[0])), 0, len(grid.y) - 1).astype(int)
    description = {"west": lons[0], "south": lats[0], "step_lon": lons[1] - lons[0], "step_lat": lats[1] - lats[0],
                   "columns": columns, "rows": rows}
    return description, row, column


def write_page(path: Path, grid: Grid, layers: list[Layer], places: list[dict], texts: dict, step: float = 200) -> None:
    """Fill the template with everything the page needs. `texts` has the date, the summary and the caveat."""
    description, row, column = lonlat_grid(grid, step)
    metrics = {}
    for layer in layers:
        levels = layer.values[row, column].ravel()
        metrics[layer.name] = {"meaning": layer.meaning, "unit": layer.unit, "bands": bands(grid, layer),
                               "levels": [round(float(v)) if np.isfinite(v) else None for v in levels]}
    data = {**texts, "credits": CREDITS, "metrics": metrics, "places": places, "grid": description,
            "bounds": [[-9.25, 38.66], [-9.03, 38.86]]}
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    text = text.replace("</", "<\\/")  # or a "</script>" in the data would end the script early
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", text), encoding="utf-8")
