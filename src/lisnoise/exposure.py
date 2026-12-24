"""Adding up flights: from the levels of single events to the level of a period."""

import numpy as np
import pandas as pd

from lisnoise.day import Movement
from lisnoise.event import movement_levels

DAY_S = 24 * 3600


def average_level(sel, seconds: float, weights=None) -> np.ndarray:
    """LAeq: the steady level with the same energy as all these events within so many seconds.

    `sel` has one entry per event along its first axis. `weights` says how often each one counts:
    1 if left out, 0 to leave an event out.
    """
    weights = np.ones(len(sel)) if weights is None else np.asarray(weights, dtype=float)
    energy = np.zeros(np.shape(sel)[1:])
    for levels, weight in zip(sel, weights, strict=True):  # one at a time, to save memory
        if weight > 0:
            energy += weight * 10 ** (np.asarray(levels, dtype=float) / 10)
    with np.errstate(divide="ignore"):  # no events at all: log10(0) is -inf, as it should be
        return 10 * np.log10(energy / seconds)


def number_above(lamax, level: float, weights=None) -> np.ndarray:
    """How many events are louder than a level at their loudest: N70, for example, with level=70."""
    weights = np.ones(len(lamax)) if weights is None else np.asarray(weights, dtype=float)
    count = np.zeros(np.shape(lamax)[1:])
    for levels, weight in zip(lamax, weights, strict=True):
        count += weight * (np.asarray(levels) > level)
    return count


def levels_at(movements: list[Movement], places: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SEL and LAmax of every movement exactly at some places: a row per movement, a column per place."""
    x, y = places["x"].to_numpy(), places["y"].to_numpy()
    both = np.array([movement_levels(movement, x, y) for movement in movements])
    return tuple(pd.DataFrame(both[:, i], columns=places.index) for i in (0, 1))
