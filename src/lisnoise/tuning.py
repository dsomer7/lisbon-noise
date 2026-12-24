"""Corrections learned from some days, and tested on another."""

from pathlib import Path

import numpy as np
import pandas as pd

from lisnoise.comparison import within_groups
from lisnoise.measured import MAX_GAP_S, measure_event

LANDING_HEADINGS = (10, 35)  # degrees: over the terrace towards runway 02
SPIKE_DB = 3  # a reading this far above the pass's own maximum isn't sound


def measure_landings(flights_file: Path, levels_file: Path, first: str, last: str) -> pd.DataFrame:
    """The measured SEL of every landing over the terrace, from the first to the last date (local time)."""
    levels = pd.read_csv(levels_file).rename(columns={"timestamp": "time", "spl_db": "level"}).sort_values("time")
    flights = pd.read_csv(flights_file, low_memory=False)
    flights = flights[flights["date"].between(first, last) & flights["heading_deg"].between(*LANDING_HEADINGS)]
    flights = flights.dropna(subset="spl_peak_unix_time")
    events = [measure_event(levels, time) for time in flights["spl_peak_unix_time"]]
    events = pd.DataFrame(events, index=flights.index)
    good = (events["gap_s"] <= MAX_GAP_S) & (events["highest"] <= flights["spl_db"] + SPIKE_DB)
    table = flights[["date", "hex", "aircraft_type"]].rename(columns={"hex": "icao", "aircraft_type": "name"})
    return table.assign(measured=events["sel"], good=good)


def fit_corrections(residuals: pd.Series, groups: pd.Series) -> pd.DataFrame:
    """What to subtract for every group: its mean residual, pulled towards the overall mean.

    The fewer flights a group has, the harder the pull. `weight` is how much we trust its own mean:
    n / (n + spread² / variety²), where spread is the scatter inside a group and variety the scatter
    of the groups' true means.
    """
    overall, spread = residuals.mean(), within_groups(residuals, groups)
    table = residuals.groupby(groups).agg(["size", "mean"])
    large = table[table["size"] >= 20]
    variety2 = max(large["mean"].var() - (spread**2 / large["size"]).mean(), 1e-9)
    table["weight"] = table["size"] / (table["size"] + spread**2 / variety2)
    table["correction"] = overall + table["weight"] * (table["mean"] - overall)
    return table


def rms(errors) -> float:
    """The typical size of an error: the root of the mean square. Counts bias and scatter alike."""
    return float(np.sqrt(np.mean(np.square(errors))))


def bootstrap(table: pd.DataFrame, by: str, statistic, times: int = 1000, seed: int = 0) -> np.ndarray:
    """A 95 % interval for a statistic, by pretending that other days (or flights...) had been drawn.

    Whole groups of rows are drawn with replacement, because rows of the same day aren't independent.
    """
    random = np.random.default_rng(seed)
    groups = [rows for _, rows in table.groupby(by)]
    results = []
    for _ in range(times):
        drawn = random.integers(len(groups), size=len(groups))
        results.append(statistic(pd.concat([groups[i] for i in drawn])))
    return np.nanpercentile(results, [2.5, 97.5], axis=0)
