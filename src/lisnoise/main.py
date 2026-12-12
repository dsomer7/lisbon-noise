import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lisnoise.airport import ARP_LAT, ARP_LON, load_runway_ends, to_local
from lisnoise.geo import distance_m

POINTS_FILE = Path("data/lppt-2026-12-02.parquet")
RUNWAYS_FILE = Path("data/runways.csv")


def main() -> None:
    ends = load_runway_ends(RUNWAYS_FILE)
    for end in ends:
        tx, ty = end.threshold
        print(f"runway {end.name}: heading {end.heading:6.2f}°, end at ({end.x:7.1f}, {end.y:7.1f}) m, "
              f"threshold {end.displaced_m:3.0f} m further, at ({tx:7.1f}, {ty:7.1f}) m, "
              f"elevation {end.elevation_m:.1f} m")
    a, b = ends
    print(f"runway length: {math.hypot(b.x - a.x, b.y - a.y):.0f} m")

    points = pd.read_parquet(POINTS_FILE)
    points["x"], points["y"] = to_local(points["lat"], points["lon"])
    far = points.loc[np.hypot(points["x"], points["y"]).idxmax()]
    print(f"farthest point: {far['lat']:.5f}, {far['lon']:.5f} -> ({far['x']:.1f}, {far['y']:.1f}) m")
    print(f"  distance from the projection: {math.hypot(far['x'], far['y']):.1f} m")
    print(f"  distance from haversine:      {distance_m(far['lat'], far['lon'], ARP_LAT, ARP_LON):.1f} m")

    fig, (ax_all, ax_zoom) = plt.subplots(1, 2, figsize=(14, 6.5))
    air = points[~points["on_ground"]].sort_values("alt_baro", ascending=False)
    for ax, size in [(ax_all, 0.5), (ax_zoom, 2)]:
        dots = ax.scatter(air["x"] / 1000, air["y"] / 1000, c=air["alt_baro"], s=size, cmap="viridis",
                          vmax=6000)
        ax.plot([a.x / 1000, b.x / 1000], [a.y / 1000, b.y / 1000], "r-", lw=3, label="runway 02/20")
        ax.set_aspect("equal")
        ax.set_xlabel("East of the reference point [km]")
        ax.set_ylabel("North [km]")
    fig.colorbar(dots, ax=ax_zoom, label="Barometric altitude [ft]", extend="max")

    for end in ends:
        tx, ty = end.threshold
        ax_zoom.plot(tx / 1000, ty / 1000, "wo", markeredgecolor="k")
        ax_zoom.annotate(end.name, (tx / 1000, ty / 1000), xytext=(8, -4), textcoords="offset points")
        back = math.radians(end.heading + 180)  # the extended centreline, behind the threshold
        ax_zoom.plot([tx / 1000, (tx + 10_000 * math.sin(back)) / 1000],
                     [ty / 1000, (ty + 10_000 * math.cos(back)) / 1000], "k--", lw=0.8)
    ax_all.set_title("Everything airborne within 30 km")
    ax_zoom.set_xlim(-8, 6)
    ax_zoom.set_ylim(-10, 6)
    ax_zoom.set_title("Around the runway, with its extended centre line")
    ax_zoom.legend(loc="upper left")

    fig.suptitle("Lisbon airport, 2 December 2026, in metres")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/03-local-grid.png", dpi=150)
    print("Saved plots/03-local-grid.png")