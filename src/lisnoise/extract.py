"""Extract the positions near Lisbon airport from a whole day of asdb.lol traces."""

import argparse
import math
import time
from pathlib import Path

import pandas as pd

from lisnoise.airport import ARP_LAT, ARP_LON
from lisnoise.geo import EARTH_RADIUS_M, distance_m
from lisnoise.trace import load_trace, trace_table

RADIUS_M = 30_000


def passes_near(trace: list, radius_m: float) -> bool:
    """A quick first check: does any point fall inside a box around the airport?

    The box is just big enough to hold the circle of `radius_m`, so nothing inside the
    circle is ever missed. Plain comparisons, no trigonometry: fast enough for every point.
    """
    half_lat = math.degrees(radius_m / EARTH_RADIUS_M)
    half_lon = half_lat / math.cos(math.radians(ARP_LAT))
    return any(abs(p[1] - ARP_LAT) < half_lat and abs(p[2] - ARP_LON) < half_lon for p in trace)


def near_points(data: dict, radius_m: float) -> pd.DataFrame:
    """The aircraft's positions within `radius_m` of the airport, with who it is on every row."""
    info, points = trace_table(data)
    points = points[distance_m(points["lat"], points["lon"], ARP_LAT, ARP_LON) <= radius_m].copy()
    points.insert(0, "icao", info["icao"])
    points.insert(1, "registration", info.get("r"))
    points.insert(2, "type", info.get("t"))
    return points


def extract_day(day_dir: Path, radius_m: float = RADIUS_M) -> pd.DataFrame:
    """Every position within `radius_m` of the airport, from every trace file of one day."""
    files = sorted(day_dir.glob("traces/*/trace_full_*.json"))
    tables = []
    start = time.perf_counter()
    for i, path in enumerate(files, start=1):
        data = load_trace(path)
        if passes_near(data["trace"], radius_m):
            points = near_points(data, radius_m)
            if len(points) > 0:
                tables.append(points)
        if i % 1000 == 0 or i == len(files):
            elapsed = time.perf_counter() - start
            print(f"\r{i:6d} / {len(files)} files, {len(tables)} aircraft near Lisbon, {elapsed:4.0f} s",
                  end="", flush=True)
    print()
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day_dir", type=Path, help="the extracted archive, e.g. data/raw/2026-12-02")
    parser.add_argument("output", type=Path, help="the Parquet file to write, e.g. data/lppt-2026-12-02.parquet")
    args = parser.parse_args()

    points = extract_day(args.day_dir)
    points.to_parquet(args.output)
    size_mb = args.output.stat().st_size / 1e6
    print(f"{len(points)} positions of {points['icao'].nunique()} aircraft -> {args.output} ({size_mb:.1f} MB)")