from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lisnoise.airport import ARP_LAT, ARP_LON
from lisnoise.extract import RADIUS_M
from lisnoise.geo import EARTH_RADIUS_M

POINTS_FILE = Path("data/lppt-2026-12-02.parquet")


def main() -> None:
    points = pd.read_parquet(POINTS_FILE)
    print(f"{len(points)} positions of {points['icao'].nunique()} aircraft")
    print(f"on the ground: {points['on_ground'].sum()}")
    print("sources:")
    print(points["source"].value_counts().to_string())
    print("types (aircraft, not positions):")
    types = points.drop_duplicates("icao")["type"].value_counts(dropna=False)
    print(types.head(8).to_string())

    fig, (ax_all, ax_zoom) = plt.subplots(1, 2, figsize=(14, 6.5))
    aspect = 1 / np.cos(np.radians(ARP_LAT))

    air = points[~points["on_ground"]].sort_values("alt_baro", ascending=False)
    dots = ax_all.scatter(air["lon"], air["lat"], c=air["alt_baro"], s=0.5, cmap="viridis", vmax=10000)
    angle = np.linspace(0, 2 * np.pi, 200)
    radius_deg = np.degrees(RADIUS_M / EARTH_RADIUS_M)
    ax_all.plot(ARP_LON + radius_deg * aspect * np.cos(angle), ARP_LAT + radius_deg * np.sin(angle), "k--", lw=0.8)
    ax_all.set_aspect(aspect)
    ax_all.set_title(f"In the air: within {RADIUS_M / 1000:.0f} km of the airport")
    ax_all.set_xlabel("Longitude [°]")
    ax_all.set_ylabel("Latitude [°]")
    fig.colorbar(dots, ax=ax_all, label="Barometric altitude [ft]", extend="max")

    ground = points[points["on_ground"]]
    for source, color in [("adsb_icao_nt", "tab:orange"), ("adsb_icao", "tab:blue")]:
        some = ground[ground["source"] == source]
        ax_zoom.scatter(some["lon"], some["lat"], s=0.3, color=color, label=source)
    ax_zoom.set_xlim(ARP_LON - 0.03, ARP_LON + 0.03)
    ax_zoom.set_ylim(ARP_LAT - 0.025, ARP_LAT + 0.025)
    ax_zoom.set_aspect(aspect)
    ax_zoom.set_title("On the ground: the airport itself")
    ax_zoom.set_xlabel("Longitude [°]")
    ax_zoom.legend(loc="upper left", markerscale=10)

    fig.suptitle("Lisbon airport, 2 December 2026")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/02-near-lisbon.png", dpi=150)
    print("Saved plots/02-near-lisbon.png")