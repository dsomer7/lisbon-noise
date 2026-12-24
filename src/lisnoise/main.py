import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lisnoise.day import load_day
from lisnoise.event import movement_levels
from lisnoise.grid import LISBON, footprint
from lisnoise.stations import load_stations

POINTS_FILE = Path("data/lppt-2026-12-02.parquet")
RUNWAYS_FILE = Path("data/runways.csv")
METAR_FILE = Path("data/metar-lppt-2026-12-02.csv")

FLIGHTS = ["TAP15NC", "TAP16LN", "DTA651"]  # an A320neo landing, one taking off, and a 777-300ER
LEVELS = np.arange(60, 111, 5)  # dB, the colours of the map


def main() -> None:
    day = load_day(POINTS_FILE, RUNWAYS_FILE, METAR_FILE)
    movements = {callsign: day.movement(day.find(callsign)) for callsign in FLIGHTS}
    grid, stations = LISBON, load_stations()
    print(f"{grid.shape[0]} rows x {grid.shape[1]} columns = {grid.x.size * grid.y.size} listeners, "
          f"{len(list(grid.blocks()))} blocks")

    # 1. The same footprint, calculated three ways.
    movement = movements[FLIGHTS[1]]
    x, y = np.meshgrid(grid.x, grid.y)
    ways = {
        "all at once": lambda: movement_levels(movement, x, y),
        "in blocks": lambda: footprint(movement, grid, reach=np.inf),
        "in blocks, within reach": lambda: footprint(movement, grid),
    }
    results = {}
    for name, calculate in ways.items():
        start = time.perf_counter()
        results[name], _ = calculate()
        print(f"  {name:24s} {time.perf_counter() - start:5.1f} s")
    exact, quick = results["all at once"], results["in blocks, within reach"]
    print(f"  blocks change the SEL by at most {np.abs(exact - results['in blocks']).max():.5f} dB")
    for low in (40, 50, 60, 70):
        print(f"  the reach costs at most {(exact - quick)[exact > low].max():.4f} dB where the SEL is over {low} dB")

    # 2. The footprints.
    footprints = {callsign: footprint(movement, grid) for callsign, movement in movements.items()}
    print("\nSEL over        70 dB      80 dB      90 dB")
    for callsign, (sel, _) in footprints.items():
        areas = [(sel > level).sum() * grid.cell_km2 for level in (70, 80, 90)]
        print(f"{callsign}  " + "".join(f"{area:7.1f} km2" for area in areas))

    print("\nSEL / LAmax at the monitoring stations")
    print(" " * 22 + "".join(f"{callsign:>14s}" for callsign in FLIGHTS))
    for name, station in stations.iterrows():
        levels = [movement_levels(movements[callsign], station["x"], station["y"]) for callsign in FLIGHTS]
        print(f"{name:22s}" + "".join(f"{sel:8.1f} /{lamax:4.0f}" for sel, lamax in levels))

    fig, axes = plt.subplots(1, 3, figsize=(16, 9), sharex=True, sharey=True, layout="constrained")
    for ax, (callsign, (sel, _)) in zip(axes, footprints.items()):
        picture = ax.contourf(grid.x / 1000, grid.y / 1000, sel, levels=LEVELS, cmap="YlOrRd", extend="max")
        segments = movements[callsign].segments
        ax.plot(segments["x1"] / 1000, segments["y1"] / 1000, color="black", lw=0.8)
        ax.plot(stations["x"] / 1000, stations["y"] / 1000, "^", color="tab:blue", ms=6)
        for name, station in stations.iterrows():
            ax.annotate(name, (station["x"] / 1000, station["y"] / 1000), xytext=(6, -3),
                        textcoords="offset points", fontsize=8)
        aircraft = movements[callsign].aircraft.acft_id
        ax.set_title(f"{callsign}, {movements[callsign].kind} (as an ANP {aircraft})")
        ax.set_xlabel("km east of the airport's reference point")
        ax.set_aspect("equal")
    axes[0].set_xlim(grid.x[0] / 1000, grid.x[-1] / 1000)
    axes[0].set_ylim(grid.y[0] / 1000, grid.y[-1] / 1000)
    axes[0].set_ylabel("km north")
    fig.colorbar(picture, ax=axes, label="SEL [dB]", shrink=0.7)
    fig.suptitle("Three footprints, 2 December 2026. Data: ECAC Doc 29, EASA ANP database v2.3; "
                 "contains data from adsb.lol, ODbL")
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/12-a-grid-of-listeners.png", dpi=130)
    print("Saved plots/12-a-grid-of-listeners.png")
