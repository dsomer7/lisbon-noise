"""A grid of listeners over the city, and the footprint of one flight on it."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from lisnoise.day import Movement
from lisnoise.event import movement_levels

BLOCK = 32  # listeners along each side of a block: 1024 at a time
REACH_M = 15_000  # segments further away than this from a whole block are left out


@dataclass(frozen=True)
class Grid:
    """Listeners at every crossing of the columns x and the rows y (metres from the reference point)."""
    x: np.ndarray
    y: np.ndarray

    @classmethod
    def cover(cls, west: float, east: float, south: float, north: float, step: float) -> "Grid":
        return cls(np.arange(west, east + step / 2, step), np.arange(south, north + step / 2, step))

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.y), len(self.x)  # rows first, like every numpy table

    @property
    def cell_km2(self) -> float:
        """The piece of ground that belongs to each listener."""
        return (self.x[1] - self.x[0]) * (self.y[1] - self.y[0]) / 1e6

    def blocks(self, size: int = BLOCK) -> Iterator[tuple[slice, slice]]:
        """The grid cut into squares, as (rows, columns)."""
        for row in range(0, len(self.y), size):
            for column in range(0, len(self.x), size):
                yield slice(row, row + size), slice(column, column + size)


LISBON = Grid.cover(west=-10_000, east=12_000, south=-22_000, north=16_000, step=100)


def gap(low1, high1, low2, high2):
    """How far apart two intervals are; 0 if they overlap."""
    return np.maximum(np.maximum(low2 - high1, low1 - high2), 0)


def within_reach(segments: pd.DataFrame, x: np.ndarray, y: np.ndarray, reach: float) -> np.ndarray:
    """Which segments come closer than reach to the rectangle that the listeners x, y fill.

    Measured between rectangles, so never more than the true distance: nothing near gets lost.
    """
    x1, y1, x2, y2 = (segments[name].to_numpy() for name in ("x1", "y1", "x2", "y2"))
    dx = gap(np.minimum(x1, x2), np.maximum(x1, x2), x.min(), x.max())
    dy = gap(np.minimum(y1, y2), np.maximum(y1, y2), y.min(), y.max())
    return np.hypot(dx, dy) < reach


def footprint(movement: Movement, grid: Grid, reach: float = REACH_M) -> tuple[np.ndarray, np.ndarray]:
    """SEL and LAmax of one movement at every point of the grid; -inf where it's out of reach."""
    sel = np.full(grid.shape, -np.inf, dtype=np.float32)
    lamax = sel.copy()
    for rows, columns in grid.blocks():
        x, y = np.meshgrid(grid.x[columns], grid.y[rows])
        near = within_reach(movement.segments, x, y, reach)
        if near.any():
            part = replace(movement, segments=movement.segments[near])
            sel[rows, columns], lamax[rows, columns] = movement_levels(part, x, y)
    return sel, lamax
