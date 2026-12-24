from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lisnoise.day import load_day
from lisnoise.exposure import DAY_S, average_level, levels_at, number_above
from lisnoise.footprints import load_footprints
from lisnoise.grid import LISBON
from lisnoise.periods import LOCAL_TIME
from lisnoise.stations import load_stations

POINTS_FILE = Path("data/lppt-2026-12-02.parquet")
RUNWAYS_FILE = Path("data/runways.csv")
METAR_FILE = Path("data/metar-lppt-2026-12-02.csv")

LEVELS = np.arange(40, 81, 5)  # dB, the colours of the map
FAR_M = 8000  # where an airport's map shouldn't have any hot spots


def main() -> None:
    day = load_day(POINTS_FILE, RUNWAYS_FILE, METAR_FILE)
    grid, stations, moves = LISBON, load_stations(), day.moves
    movements = day.all_movements()
    sel, lamax = load_footprints(movements, grid)

    # 1. Everything that flew.
    everything = average_level(sel, DAY_S)
    print(f"{len(moves)} movements, LAeq over 24 hours: up to {everything.max():.1f} dB")
    x, y = np.meshgrid(grid.x, grid.y)
    far = np.where(np.hypot(x, y) > FAR_M, everything, -np.inf)
    row, column = np.unravel_index(far.argmax(), grid.shape)
    print(f"the loudest place over {FAR_M / 1000:.0f} km from the airport: {far.max():.1f} dB "
          f"at x = {grid.x[column] / 1000:.1f} km, y = {grid.y[row] / 1000:.1f} km. Who was it?")
    for i in np.argsort(sel[:, row, column])[::-1][:3]:
        move = moves.iloc[i]
        print(f"  {move['callsign']:8s} {move['type']:4s} {move['registration']:7s} {move['kind']:9s} "
              f"{move['time']:%H:%M}  SEL {sel[i, row, column]:5.1f} dB")

    # 2. Without the military ones, like the official map.
    civil = ~moves["military"].to_numpy()
    print(f"\nwithout {moves['military'].sum()} military movements: {civil.sum()}")
    laeq = average_level(sel, DAY_S, civil)
    station_sel, station_lamax = levels_at(movements, stations)
    table = pd.DataFrame({
        "LAeq,24h": average_level(station_sel.to_numpy(), DAY_S, civil),
        "from arrivals": average_level(station_sel.to_numpy(), DAY_S, civil & (moves["kind"] == "arrival")),
        "from departures": average_level(station_sel.to_numpy(), DAY_S, civil & (moves["kind"] == "departure")),
        "N70": number_above(station_lamax.to_numpy(), 70, civil),
    }, index=stations.index)
    print(table.round(1).to_string())

    # 3. Who makes the noise?
    energy = pd.DataFrame({
        "type": moves["type"].fillna("?").to_numpy(),
        "flights": civil / civil.sum(),
        "Camarate": civil * 10 ** (station_sel["Camarate"] / 10),
        "Cid. Univ.": civil * 10 ** (station_sel["Cidade Universitária"] / 10),
    }).groupby("type").sum()
    share = 100 * energy / energy.sum()
    print("\npercent of the flights, and of the sound energy at two stations:")
    print(share.sort_values("Camarate", ascending=False).head(8).round(1).to_string())
    loudest = np.sort(civil * 10 ** (station_sel["Camarate"] / 10))[::-1]
    half = np.searchsorted(loudest.cumsum(), loudest.sum() / 2) + 1
    print(f"half of the energy at Camarate comes from {half} of {civil.sum()} flights")

    fig, (ax_all, ax_civil, ax_hours) = plt.subplots(1, 3, figsize=(17, 9), layout="constrained")
    for ax, values, title in [(ax_all, everything, f"all {len(moves)} movements"),
                              (ax_civil, laeq, f"the {civil.sum()} civil movements")]:
        picture = ax.contourf(grid.x / 1000, grid.y / 1000, values, levels=LEVELS, cmap="YlOrRd", extend="max")
        ax.plot(stations["x"] / 1000, stations["y"] / 1000, "^", color="tab:blue", ms=6)
        ax.set_aspect("equal")
        ax.set_title(f"LAeq,24h of {title}")
        ax.set_xlabel("km east of the airport's reference point")
    ax_all.set_ylabel("km north")
    fig.colorbar(picture, ax=[ax_all, ax_civil], label="LAeq,24h [dB]", shrink=0.7)

    hours = moves["time"].dt.tz_convert(LOCAL_TIME).dt.hour.to_numpy()
    for name, colour in [("Camarate", "tab:orange"), ("Cidade Universitária", "tab:blue")]:
        by_hour = [average_level(station_sel[name].to_numpy(), 3600, civil & (hours == h)) for h in range(24)]
        by_hour = np.maximum(by_hour, 0)  # an hour without flights is -inf, which can't be drawn
        ax_hours.stairs(by_hour, np.arange(25), baseline=None, color=colour, lw=2, label=name)
        ax_hours.axhline(table.loc[name, "LAeq,24h"], ls=":", color=colour, label="its average over 24 hours")
    ax_hours.set_ylim(40, 80)
    ax_hours.set_xlim(0, 24)
    ax_hours.set_xticks(range(0, 25, 3))
    ax_hours.set_xlabel("hour of the day in Lisbon")
    ax_hours.set_ylabel("LAeq of the hour [dB]")
    ax_hours.set_title("Hour by hour")
    ax_hours.legend(loc="lower right")
    fig.suptitle("Aircraft noise, 2 December 2026. Data: ECAC Doc 29, EASA ANP database v2.3; "
                 "contains data from adsb.lol, ODbL")
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/13-a-whole-day.png", dpi=130)
    print("Saved plots/13-a-whole-day.png")
