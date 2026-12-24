from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lisnoise.day import load_day
from lisnoise.exposure import DAY_S, average_level, levels_at
from lisnoise.footprints import load_footprints
from lisnoise.grid import LISBON
from lisnoise.periods import PERIODS, hours_of, lden, penalty_weights, period_of
from lisnoise.stations import load_stations

POINTS_FILE = Path("data/lppt-2026-12-02.parquet")
RUNWAYS_FILE = Path("data/runways.csv")
METAR_FILE = Path("data/metar-lppt-2026-12-02.csv")

# The limits for "mixed zones" (homes and shops) in Portugal's noise law, Decree-Law 9/2007, article 11.
LIMITS = {"Lden": 65, "Ln": 55}
COLOURS = {"day": "gold", "evening": "tab:orange", "night": "midnightblue"}


def by_period(sel, periods: np.ndarray, civil: np.ndarray) -> dict[str, np.ndarray]:
    """Ld, Le, Ln, and the Lden they make, for a map or for a list of places."""
    levels = {name: average_level(sel, hours_of(name) * 3600, civil & (periods == name)) for name in PERIODS}
    return {"Ld": levels["day"], "Le": levels["evening"], "Ln": levels["night"],
            "Lden": lden(levels["day"], levels["evening"], levels["night"])}


def main() -> None:
    day = load_day(POINTS_FILE, RUNWAYS_FILE, METAR_FILE)
    grid, stations, moves = LISBON, load_stations(), day.moves
    movements = day.all_movements()
    sel, _ = load_footprints(movements, grid)
    civil = ~moves["military"].to_numpy()
    periods = period_of(moves["time"])

    # 1. At the stations.
    station_sel = levels_at(movements, stations)[0].to_numpy()
    table = pd.DataFrame(by_period(station_sel, periods.to_numpy(), civil), index=stations.index)
    table["LAeq,24h"] = average_level(station_sel, DAY_S, civil)
    weights = penalty_weights(periods)
    table["Lden again"] = average_level(station_sel, DAY_S, civil * weights)
    print(table.round(1).to_string())

    # 2. How much of it comes from each period?
    name = "Cidade Universitária"
    energy = 10 ** (station_sel[:, stations.index.get_loc(name)] / 10)
    shares = pd.DataFrame({"hours": [hours_of(period) for period in PERIODS]}, index=list(PERIODS))
    for column, amount in {"flights": civil * 1.0, "LAeq": civil * energy, "Lden": civil * energy * weights}.items():
        shares[column] = pd.Series(amount).groupby(periods.to_numpy()).sum()
    shares = 100 * shares / shares.sum()
    print(f"\npercent of each period, for {name}:")
    print(shares.round(1).to_string())

    # 3. The maps.
    maps = by_period(sel, periods.to_numpy(), civil)
    print()
    for metric, limit in LIMITS.items():
        for level in (limit - 10, limit):
            print(f"{metric} over {level} dB: {(maps[metric] > level).sum() * grid.cell_km2:5.1f} km2")

    fig, axes = plt.subplots(1, 3, figsize=(17, 9), layout="constrained", width_ratios=[1, 1, 0.8])
    for ax, (metric, limit) in zip(axes, LIMITS.items()):
        levels = np.arange(limit - 20, limit + 16, 5)
        picture = ax.contourf(grid.x / 1000, grid.y / 1000, maps[metric], levels=levels, cmap="YlOrRd", extend="max")
        ax.contour(grid.x / 1000, grid.y / 1000, maps[metric], levels=[limit], colors="black", linewidths=1.5)
        ax.plot(stations["x"] / 1000, stations["y"] / 1000, "^", color="tab:blue", ms=6)
        ax.set_aspect("equal")
        ax.set_title(f"{metric} (black: {limit} dB, the limit for mixed zones)")
        ax.set_xlabel("km east of the airport's reference point")
        fig.colorbar(picture, ax=ax, label=f"{metric} [dB]", shrink=0.6)
    axes[0].set_ylabel("km north")

    bottom = np.zeros(len(shares.columns))
    for period, row in shares.iterrows():
        axes[2].bar(shares.columns, row, bottom=bottom, color=COLOURS[period], label=period)
        for i, (value, start) in enumerate(zip(row, bottom)):
            axes[2].text(i, start + value / 2, f"{value:.0f}", ha="center", va="center",
                         color="white" if period == "night" else "black")
        bottom += row.to_numpy()
    axes[2].set_ylabel("percent")
    axes[2].set_title(f"{name}: what counts when")
    axes[2].legend(loc="upper center", ncols=3, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Aircraft noise, 2 December 2026. Data: ECAC Doc 29, EASA ANP database v2.3; "
                 "contains data from adsb.lol, ODbL")
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/14-lden.png", dpi=130)
    print("Saved plots/14-lden.png")
