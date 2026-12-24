from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lisnoise.contours import find_contour
from lisnoise.day import load_day
from lisnoise.exposure import DAY_S, average_level, levels_at
from lisnoise.footprints import load_footprints
from lisnoise.grid import LISBON
from lisnoise.official import LDEN_2023, MOVEMENTS_2023, inside, like_2023, official_contours
from lisnoise.periods import hours_of, penalty_weights, period_of
from lisnoise.stations import load_stations

POINTS_FILE = Path("data/lppt-2026-12-02.parquet")
RUNWAYS_FILE = Path("data/runways.csv")
METAR_FILE = Path("data/metar-lppt-2026-12-02.csv")

PAGE_UNIT_MM = 0.06 / 72 * 25.4  # the page's units: 0.06 points of 1/72 inch
COLOURS = {55: "orange", 65: "red", 75: "blue"}


def main() -> None:
    day = load_day(POINTS_FILE, RUNWAYS_FILE, METAR_FILE)
    grid, stations, moves = LISBON, load_stations(), day.moves
    movements = day.all_movements()
    sel, _ = load_footprints(movements, grid)
    civil = ~moves["military"].to_numpy()
    periods = period_of(moves["time"])
    penalties = penalty_weights(periods)
    ours = {
        "Lden": average_level(sel, DAY_S, civil * penalties),
        "Ln": average_level(sel, hours_of("night") * 3600, civil & (periods == "night")),
    }

    # 1. The official map: does it land in the right place?
    official = {}
    for metric in ours:
        official[metric], placement, errors = official_contours(metric)
        print(f"{metric} map: 1:{placement.scale / PAGE_UNIT_MM * 1000:,.0f}, turned by {placement.turn_deg:.2f}°, "
              f"its stations are off by {errors.mean():.1f} m on average, {errors.max():.1f} m at most")
    for name, level in LDEN_2023["map 2023"].items():
        place = stations.loc[name]
        classes = [limit for limit, line in official["Lden"].items() if inside(line, place["x"], place["y"])]
        print(f"  {name:21s} {level:.1f} dB in the report, inside the {max(classes)} dB contour")

    # 2. Areas.
    x, y = np.meshgrid(grid.x, grid.y)
    print(f"\n{'area [km2]':14s} official 2023   our day   in both")
    for metric, contours in official.items():
        for level, contour in contours.items():
            theirs, louder = inside(contour, x, y), ours[metric] > level
            our_area = find_contour(grid, ours[metric], level).area_km2
            both = (theirs & louder).sum() * grid.cell_km2
            print(f"{metric:4s} > {level} dB {contour.area_km2:13.1f} {our_area:9.1f} {both:9.1f}")

    # 3. The stations, and our day with the traffic of 2023.
    per_day = MOVEMENTS_2023.sum(axis=1) / 365
    print(f"\nmovements per day in 2023: {per_day.sum():.0f}, of which on runway 02: "
          f"{per_day.xs('02', level='runway').sum():.0f}; ours: {civil.sum()}, all on runway 02")
    station_sel = levels_at(movements, stations)[0].to_numpy()
    table = LDEN_2023.copy()
    table["our day"] = average_level(station_sel, DAY_S, civil * penalties)
    table["our 02 part"] = average_level(station_sel, DAY_S, like_2023(moves, periods, civil) * penalties)
    table["part - map"] = table["our 02 part"] - table["map 2023"]
    print("Lden [dB]")
    print(table.round(1).to_string())

    fig, (ax_map, ax_stations) = plt.subplots(1, 2, figsize=(16, 12), layout="constrained")
    for level, colour in COLOURS.items():
        for style, contour, whose in [("-", find_contour(grid, ours["Lden"], level), "2 December 2026, ours"),
                                      ("--", official["Lden"][level], "2023, official")]:
            for i, line in enumerate(contour.lines):
                ax_map.plot(*line.T / 1000, style, color=colour, lw=2,
                            label=f"{level} dB, {whose}: {contour.area_km2:.1f} km²" if i == 0 else None)
    ax_map.plot(stations["x"] / 1000, stations["y"] / 1000, "k^", ms=6)
    for name, station in stations.iterrows():
        ax_map.annotate(name, (station["x"] / 1000, station["y"] / 1000), xytext=(8, -3), textcoords="offset points")
    ax_map.set_aspect("equal")
    ax_map.set_xlim(-10, 12)
    ax_map.set_xlabel("km east of the airport's reference point")
    ax_map.set_ylabel("km north")
    ax_map.set_title("Lden")
    ax_map.legend(loc="lower right")

    for column, marker, colour in [("map 2023", "s", "tab:red"), ("measured 2023", "D", "black"),
                                   ("our day", "o", "tab:blue"), ("our 02 part", "x", "tab:cyan")]:
        ax_stations.plot(table[column], range(len(table)), marker, ms=9, mew=2, color=colour, label=column)
    ax_stations.set_yticks(range(len(table)), table.index)
    ax_stations.invert_yaxis()
    ax_stations.grid(alpha=0.3)
    ax_stations.set_xlabel("Lden [dB]")
    ax_stations.set_title("At the monitoring stations, from north to south")
    ax_stations.legend()
    fig.suptitle("Our day and the official year. Official map: APA / ANA Aeroportos, Mapa Estratégico de Ruído 2023. "
                 "Contains data from adsb.lol, ODbL")
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/16-the-official-map.png", dpi=120)
    print("Saved plots/16-the-official-map.png")
