"""The official noise map of 2023 (APA, ANA Aeroportos): its contours, read out of the PDF."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as Polygon
from pypdf import PdfReader
from pypdf.generic import ContentStream

from lisnoise.contours import Contour, signed_area
from lisnoise.stations import load_stations

APA_DIR = Path("data/apa")
MAPS = {metric: APA_DIR / f"lppt_{metric.lower()}_global_2023_lisboa.pdf" for metric in ("Lden", "Ln")}
STATION_GREEN = (0.68627, 0.85098, 0.66667)  # the fill colour of the monitoring stations
MAP_EDGE = 17_500  # in the page's units: further right there's only the legend

# "Mapa Estratégico de Ruído 2023", table 1: the movements of the year, by runway and period.
MOVEMENTS_2023 = pd.DataFrame(
    [("arrival", "02", 59839, 13191, 11117), ("arrival", "20", 21075, 4337, 3380),
     ("departure", "02", 63605, 12539, 7473), ("departure", "20", 22272, 4322, 2228)],
    columns=["kind", "runway", "day", "evening", "night"]).set_index(["kind", "runway"])

# Tables 3 and 4: Lden at the stations, calculated for the map and measured by the microphones.
LDEN_2023 = pd.DataFrame(
    {"map 2023": [60.7, 67.9, 72.7, 70.1, 66.7, 61.6], "measured 2023": [57.4, 69.6, 70.1, 70.9, 65.3, 61.8]},
    index=["Pirescoxe", "Camarate", "Aeroporto", "Cidade Universitária", "Campolide", "Alcântara"])


@dataclass
class Drawing:
    """What we need from a page, in the page's own units."""
    lines: dict[str, list[np.ndarray]]  # by the name of their layer
    marks: np.ndarray  # the middle of every filled station mark


def read_drawing(path: Path) -> Drawing:
    """Follow the page's drawing instructions, like a PDF viewer does, and note the lines."""
    reader = PdfReader(path)
    page = reader.pages[0]
    names = {key: str(value["/Name"]) for key, value in page["/Resources"]["/Properties"].items()}
    lines, patches = {}, []
    layer, fill, points = "", (), []
    for operands, operator in ContentStream(page.get_contents(), reader).operations:
        match operator:
            case b"BDC":  # a piece of a layer begins...
                layer = names.get(operands[1], "")
            case b"EMC":  # ...and ends
                layer = ""
            case b"rg":  # the colour to fill with: red, green, blue
                fill = tuple(float(value) for value in operands)
            case b"m":  # move the pen
                points = [operands]
            case b"l":  # draw a line to
                points.append(operands)
            case b"S":  # done: a line
                lines.setdefault(layer, []).append(np.array(points, dtype=float))
            case b"b" if np.allclose(fill, STATION_GREEN, atol=0.001):  # done: a filled patch
                patches.append(np.array(points, dtype=float))
    return Drawing(lines, group_marks(patches))


def group_marks(patches: list[np.ndarray], size: float = 100) -> np.ndarray:
    """The middles of the round marks, each of which is drawn as dozens of thin slices."""
    marks = []
    for patch in patches:
        for mark in marks:
            if np.abs(mark[0][0] - patch[0]).max() < size:
                mark.append(patch)
                break
        else:
            marks.append([patch])
    corners = [np.concatenate(mark) for mark in marks]
    return np.array([(c.min(axis=0) + c.max(axis=0)) / 2 for c in corners])


@dataclass(frozen=True)
class Placement:
    """Turns page units into our metres: scale, turn and shift, all in one complex multiplication."""
    factor: complex
    shift: complex

    @property
    def scale(self) -> float:
        """Metres per page unit."""
        return abs(self.factor)

    @property
    def turn_deg(self) -> float:
        return float(np.degrees(np.angle(self.factor)))

    def __call__(self, points: np.ndarray) -> np.ndarray:
        place = self.factor * as_complex(points) + self.shift
        return np.column_stack([place.real, place.imag])


def as_complex(points: np.ndarray) -> np.ndarray:
    return points[:, 0] + 1j * points[:, 1]


def fit_placement(page: np.ndarray, ground: np.ndarray) -> Placement:
    """The placement that brings some points on the page closest to where they really are (least squares)."""
    table = np.column_stack([as_complex(page), np.ones(len(page))])
    (factor, shift), *_ = np.linalg.lstsq(table, as_complex(ground))
    return Placement(factor, shift)


def place_drawing(drawing: Drawing) -> tuple[Placement, np.ndarray]:
    """Where the drawing lies, from its six stations, and how far (m) each one is off after that."""
    marks = drawing.marks[drawing.marks[:, 0] < MAP_EDGE]  # the legend has a mark too
    marks = marks[marks[:, 1].argsort()[::-1]]  # from north to south, like our table
    ground = load_stations()[["x", "y"]].to_numpy()
    placement = fit_placement(marks, ground)
    return placement, np.hypot(*(placement(marks) - ground).T)


def official_contours(metric: str) -> tuple[dict[int, Contour], Placement, np.ndarray]:
    """The contours of the official "Lden" or "Ln" map in our metres, and how well it fits."""
    drawing = read_drawing(MAPS[metric])
    placement, errors = place_drawing(drawing)
    contours = {}
    for layer, pieces in drawing.lines.items():
        if found := re.fullmatch(rf"xref-{metric}\|(\d+)", layer):
            lines = [placement(piece) for piece in pieces]
            lines = [line if signed_area(line) > 0 else line[::-1] for line in lines]  # the loud side on the left
            contours[int(found[1])] = Contour(float(found[1]), lines)
    return dict(sorted(contours.items())), placement, errors


def inside(contour: Contour, x, y) -> np.ndarray:
    """Which of these places are within the contour (lines without islands)."""
    x, y = np.asarray(x), np.asarray(y)
    places = np.column_stack([x.ravel(), y.ravel()])
    return np.any([Polygon(line).contains_points(places) for line in contour.lines], axis=0).reshape(x.shape)


def like_2023(moves: pd.DataFrame, periods: pd.Series, counts: np.ndarray) -> np.ndarray:
    """A weight per flight that turns our day into an average day of 2023, as far as its runway was used.

    For every kind and period: the year's movements per day on that runway, divided by ours. What
    used the other runway end that year is missing. `counts` says which flights count at all.
    """
    group = [moves["kind"], moves["runway"], periods]
    ours = pd.Series(counts * 1.0, index=moves.index).groupby(group).transform("sum")
    year = [MOVEMENTS_2023.loc[(kind, runway), period] for kind, runway, period in zip(*group)]
    return np.where(counts, np.array(year) / 365 / ours, 0.0)
