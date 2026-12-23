"""A flight path as Doc 29 wants it: straight segments, each with a height, a speed and a power."""

import math
from typing import NamedTuple

import numpy as np
import pandas as pd

from lisnoise.airport import FEET

# Doc 29 Volume 2, §3.6.4: the heights at which climbs and descents near the ground are cut.
CUT_HEIGHTS = np.array([62, 136, 224, 335, 484, 705, 1099, 2000, 4231]) * FEET
SPEED_STEP = 10.0  # m/s: §3.6.2 and §3.6.5, the most the speed may change along a segment


class Point(NamedTuple):
    """One point of a flight profile: what the aircraft is doing after s metres along its track."""
    s: float  # distance along the ground track (m)
    z: float  # height above the runway (m)
    v: float  # ground speed (m/s)
    p: float  # power, in the unit of the aircraft's NPD curves
    bank: float = 0.0  # degrees, positive with the left wing down


def between(a: Point, b: Point, f: float) -> Point:
    """The point a fraction f of the way from a to b: equations 3-2a to 3-2d.

    Height and bank change steadily with distance; the *squares* of speed and power do.
    """
    def squares(x, y):
        x, y = max(x, 0.0), max(y, 0.0)
        return math.sqrt(x**2 + f * (y**2 - x**2))

    return Point(a.s + f * (b.s - a.s), a.z + f * (b.z - a.z), squares(a.v, b.v), squares(a.p, b.p),
                 a.bank + f * (b.bank - a.bank))


def cut_by_height(a: Point, b: Point) -> list[Point]:
    """The points to insert in a climb or descent below 4231 ft: equation 3-4."""
    low, high = sorted((a.z, b.z))
    if low == high or low >= CUT_HEIGHTS[-1]:
        return []
    top = min(high, CUT_HEIGHTS[-1])
    nearest = np.argmin(np.abs(CUT_HEIGHTS - top))
    heights = top * CUT_HEIGHTS[: nearest + 1] / CUT_HEIGHTS[nearest]
    fractions = [(z - a.z) / (b.z - a.z) for z in heights if low + 0.01 < z < high - 0.01]
    return [between(a, b, f) for f in sorted(fractions)]


def cut_by_speed(a: Point, b: Point) -> list[Point]:
    """The points to insert so the speed changes by at most 10 m/s: equations 3-3e to 3-3i.

    With a constant acceleration, equal steps of speed are unequal steps of distance.
    """
    n = int(1 + abs(b.v - a.v) / SPEED_STEP)
    points = []
    for k in range(1, n):
        v = a.v + (b.v - a.v) * k / n
        f = (v**2 - a.v**2) / (b.v**2 - a.v**2)
        points.append(between(a, b, f)._replace(v=v, p=a.p + (b.p - a.p) * k / n))
    return points


def subdivide(profile: list[Point]) -> list[Point]:
    """The same profile with extra points wherever Doc 29's §3.6 asks for them."""
    for cut in (cut_by_height, cut_by_speed):
        longer = [profile[0]]
        for a, b in zip(profile, profile[1:]):
            longer += [*cut(a, b), b]
        profile = longer
    return profile


def track_distance(x, y) -> np.ndarray:
    """Distance (m) along a ground track, from its first point to each of the others."""
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])


def build_segments(profile: list[Point], track_s, track_x, track_y) -> pd.DataFrame:
    """The 3D segments: the points of the profile and of the ground track, merged (§3.6.6).

    One row per segment: x1, y1, z1, v1, p1, bank1 at its start, the same with a 2 at its end.
    """
    profile_s = np.array([point.s for point in profile])
    nodes = list(profile)
    for s in np.unique(track_s[(track_s > profile_s[0]) & (track_s < profile_s[-1])]):
        i = np.searchsorted(profile_s, s, side="right") - 1
        a, b = profile[i], profile[i + 1]
        if a.s + 0.01 < s < b.s - 0.01:  # unless the profile already has a point here
            nodes.append(between(a, b, (s - a.s) / (b.s - a.s)))
    nodes = pd.DataFrame(sorted(nodes))  # by s, the first field

    nodes["x"] = np.interp(nodes["s"], track_s, track_x)
    nodes["y"] = np.interp(nodes["s"], track_s, track_y)
    starts = nodes.iloc[:-1].reset_index(drop=True).add_suffix("1")
    ends = nodes.iloc[1:].reset_index(drop=True).add_suffix("2")
    segments = pd.concat([starts, ends], axis=1)
    segments["on_ground"] = (segments["z1"] == 0) & (segments["z2"] == 0)
    return segments
