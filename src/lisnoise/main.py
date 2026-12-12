from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from lisnoise.airport import load_runway_ends
from lisnoise.flights import classify_flights, number_flights

POINTS_FILE = Path("data/lppt-2026-12-02.parquet")
RUNWAYS_FILE = Path("data/runways.csv")

COLOURS = {"arrival": "tab:blue", "departure": "tab:red", "other": "tab:grey"}


def main() -> None:
    ends = load_runway_ends(RUNWAYS_FILE)
    points = pd.read_parquet(POINTS_FILE)
    air = number_flights(points)
    flights = classify_flights(air, ends)

    print(f"{len(air)} airborne positions in {len(flights)} flights")
    print(flights["kind"].value_counts().to_string())
    print("by runway:")
    print(flights.groupby(["kind", "runway"]).size().to_string())
    columns = ["registration", "type", "callsign", "start", "end", "positions", "kind", "runway"]
    print(flights[columns].iloc[100:108].to_string(formatters={"start": "{:%H:%M:%S}".format,
                                                               "end": "{:%H:%M:%S}".format}))

    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5), sharex=True, sharey=True)
    a, b = ends
    for ax, kind in zip(axes, ["arrival", "departure", "other"]):
        ids = flights.index[flights["kind"] == kind]
        for _, flight in air[air["flight"].isin(ids)].groupby("flight"):
            ax.plot(flight["x"] / 1000, flight["y"] / 1000, color=COLOURS[kind], lw=0.4, alpha=0.5)
        ax.plot([a.x / 1000, b.x / 1000], [a.y / 1000, b.y / 1000], "k-", lw=2)
        ax.set_title(f"{len(ids)} {kind}s")
        ax.set_aspect("equal")
        ax.set_xlabel("East [km]")
    axes[0].set_ylabel("North [km]")

    fig.suptitle("Flights within 30 km of Lisbon airport, 2 December 2026")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/04-flights.png", dpi=150)
    print("Saved plots/04-flights.png")