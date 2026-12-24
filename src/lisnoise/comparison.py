"""Our predictions against the measurements on the terrace, flight by flight."""

from dataclasses import replace

import numpy as np
import pandas as pd

from lisnoise.anp import OUR_TYPES
from lisnoise.day import Day, Movement
from lisnoise.event import movement_levels
from lisnoise.measured import (MAX_GAP_S, TERRACE, TERRACE_ELEVATION_M, closest_approach, match_passes,
                               measure_event)
from lisnoise.quality import go_arounds

FAST_S, SLOW_S = 0.125, 1.0  # the time constants of sound level meters


def seen_from(movement: Movement, below_runway_m: float) -> Movement:
    """The same movement for a listener whose ground lies so many metres lower than the runway."""
    segments = movement.segments
    return replace(movement, segments=segments.assign(z1=segments["z1"] + below_runway_m,
                                                      z2=segments["z2"] + below_runway_m))


def compare_day(day: Day, levels: pd.DataFrame, heard: pd.DataFrame) -> pd.DataFrame:
    """One row per civil arrival that can be compared, with the predicted and the measured SEL, in dB(A).

    Without go-arounds, which pass twice, and without events that have a hole in the readings.
    """
    arrivals = day.moves[(day.moves["kind"] == "arrival") & ~day.moves["military"]]
    twice = go_arounds(pd.concat([day.flying[flight] for flight in arrivals.index]))
    arrivals = arrivals.drop(index=twice)

    rows = []
    for flight, move in arrivals.iterrows():
        time, _ = closest_approach(day.flying[flight], *TERRACE)
        event = measure_event(levels, time)
        if event.gap_s <= MAX_GAP_S:
            movement = day.movement(flight)
            below = day.ends[move["runway"]].elevation_m - TERRACE_ELEVATION_M
            sel, lamax = movement_levels(seen_from(movement, below), *TERRACE)
            flat, _ = movement_levels(movement, *TERRACE)  # as in our maps
            rows.append({"flight": flight, "icao": move["icao"], "callsign": move["callsign"],
                         "type": OUR_TYPES.get(move["icao"], move["type"]), "proxy": movement.proxy.acft_id,
                         "time": time, "predicted": float(sel), "predicted_max": float(lamax),
                         "predicted_flat": float(flat), "measured": event.sel})
    table = pd.DataFrame(rows)
    matched = match_passes(table, heard).dropna(subset="flight")
    table = table.merge(matched[["flight", "lafmax"]], on="flight", how="left")
    return table.assign(residual=table["predicted"] - table["measured"])


def within_groups(values: pd.Series, groups: pd.Series) -> float:
    """The standard deviation inside the groups, all of them pooled: what's left when each has its own mean."""
    deviations = values - values.groupby(groups).transform("mean")
    return float(np.sqrt((deviations**2).sum() / (len(values) - groups.nunique())))


def by_type(table: pd.DataFrame) -> pd.DataFrame:
    """The mean residual of every type, and how uncertain it is (95 %, ±)."""
    result = table.groupby("type").agg(flights=("residual", "size"), proxy=("proxy", "first"),
                                       predicted=("predicted", "mean"), measured=("measured", "mean"),
                                       residual=("residual", "mean"))
    # The spread of a type with 2 flights says little, so every type gets the pooled one.
    spread = within_groups(table["residual"], table["type"])
    return result.assign(uncertainty=1.96 * spread / np.sqrt(result["flights"])).sort_values("flights", ascending=False)


def sampling_error(levels: pd.DataFrame, times: pd.Series) -> float:
    """How much (dB, one standard deviation) an SEL depends on *when* the readings happened to be taken.

    Every event is measured twice, with every other reading each time. Halves of the readings are
    √2 times as uncertain as all of them, and a difference of two values √2 times as much as one.
    """
    even, odd = levels[::2], levels[1::2]
    differences = [measure_event(even, t).sel - measure_event(odd, t).sel for t in times]
    return float(np.std(differences) / 2)


def average_pass(levels: pd.DataFrame, times: pd.Series, seconds: np.ndarray) -> np.ndarray:
    """The average pass: the share of an event's energy per second, at these seconds after the closest approach."""
    shapes = []
    for time in times:
        near = levels[(levels["time"] - time).abs() < 20]
        energy = np.interp(seconds, near["time"] - time, 10 ** (near["level"] / 10))
        shapes.append(energy / np.trapezoid(energy, seconds))
    return np.mean(shapes, axis=0)


def smooth_pass(height: float, speed: float, time_constant: float, step: float = 0.01) -> tuple[float, float]:
    """The maximum and the SEL that a meter shows for a simple steady source flying straight overhead.

    Relative to the level at 1 m. A meter's reading follows the sound with a delay: at every step,
    it moves part of the way from where it is to where the sound is.
    """
    seconds = np.arange(-60, 60, step)
    energy = 1 / (height**2 + (speed * seconds) ** 2)
    reading, highest = energy[0], 0.0
    for value in energy:
        reading += (value - reading) * step / time_constant
        highest = max(highest, reading)
    return float(10 * np.log10(highest)), float(10 * np.log10(energy.sum() * step))
