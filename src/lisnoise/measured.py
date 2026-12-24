"""What a microphone under the approach really heard: the measurements of Lisbon Finals.

Data: Lisbon Finals (lisbonfinals.com), CC BY 4.0.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from lisnoise.airport import to_local

FLIGHTS_FILE = Path("data/lisbonfinals/flights_2026-12.csv")
LEVELS_FILE = Path("data/lisbonfinals/continuous_spl_2026-12-01_10.zip")

TERRACE = to_local(38.755039, -9.149986)  # x, y in metres: the position the station itself publishes
TERRACE_ELEVATION_M = 80.0  # above sea level, "approx.", from the same source

WINDOW_S = 15  # an event: this long before and after the closest approach
MAX_GAP_S = 1.6  # a longer hole near the peak, and we don't trust the measurement


def load_levels(path: Path, date: str) -> pd.DataFrame:
    """The sound level meter's reading about once per second: `time` (UTC, in seconds) and `level` (dB(A))."""
    table = pd.read_csv(path)  # pandas looks inside a zip file by itself
    table = table[table["date"] == date].sort_values("timestamp", ignore_index=True)
    return table.rename(columns={"timestamp": "time", "spl_db": "level"})[["time", "level"]]


def load_heard(path: Path, date: str) -> pd.DataFrame:
    """The aircraft that the station noticed, one row per pass, with the time it was closest (UTC, s)."""
    table = pd.read_csv(path, low_memory=False)
    table = table[table["date"] == date]
    heard = table[["hex", "callsign", "registration", "aircraft_type", "direction"]].rename(columns={"hex": "icao"})
    return heard.assign(time=table["cpa_unix_time"], lafmax=table["spl_db"]).sort_values("time", ignore_index=True)


def closest_approach(track: pd.DataFrame, x: float, y: float) -> tuple[float, float]:
    """When a flight passed a place, and how far off (m, on the map), between its positions too."""
    px, py = track["x"].to_numpy() - x, track["y"].to_numpy() - y
    seconds = (track["time"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy()
    dx, dy = np.diff(px), np.diff(py)
    along = -(px[:-1] * dx + py[:-1] * dy) / np.maximum(dx**2 + dy**2, 1e-9)
    along = np.clip(along, 0, 1)  # 0 at the start of each piece of the track, 1 at its end
    distance = np.hypot(px[:-1] + along * dx, py[:-1] + along * dy)
    i = distance.argmin()
    return float(seconds[i] + along[i] * (seconds[i + 1] - seconds[i])), float(distance[i])


def match_passes(ours: pd.DataFrame, heard: pd.DataFrame, tolerance_s: float = 30) -> pd.DataFrame:
    """Every pass that was heard, with the `flight` it belongs to: the same aircraft at the same time.

    `ours` has a row per flight, with `flight`, `icao` and `time`. NaN where we have no such flight.
    """
    ours = ours[["flight", "icao", "time"]].sort_values("time").assign(our_time=ours["time"])
    return pd.merge_asof(heard.sort_values("time"), ours, on="time", by="icao",
                         direction="nearest", tolerance=tolerance_s)


class Event(NamedTuple):
    sel: float  # dB(A)
    highest: float  # the highest of the readings, one per second
    gap_s: float  # the longest hole between two readings around the peak


def measure_event(levels: pd.DataFrame, time: float) -> Event:
    """The sound of one pass, from the readings around its closest approach."""
    all_times = levels["time"].to_numpy()
    first, last = np.searchsorted(all_times, [time - WINDOW_S, time + WINDOW_S])
    times, level = all_times[first:last], levels["level"].to_numpy()[first:last]
    near = times[np.abs(times - time) < 6]
    if len(near) < 2:
        return Event(np.nan, np.nan, np.inf)
    exposure = np.trapezoid(10 ** (level / 10), times)  # the energy, added up over the seconds
    return Event(float(10 * np.log10(exposure)), float(level.max()), float(np.diff(near).max()))
