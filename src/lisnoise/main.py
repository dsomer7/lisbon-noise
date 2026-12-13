from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lisnoise.airport import FEET, load_runway_ends
from lisnoise.flights import classify_flights, number_flights
from lisnoise.metar import load_metars
from lisnoise.quality import (
    CATEGORIES,
    add_qnh,
    altitude_above_sea,
    distance_to_threshold,
    emitter_categories,
    glide_path_ft,
    go_arounds,
    offset_from_centre_line,
    time_steps,
)
from lisnoise.trace import load_trace, trace_path

DAY_DIR = Path("data/raw/2026-12-02")
POINTS_FILE = Path("data/lppt-2026-12-02.parquet")
RUNWAYS_FILE = Path("data/runways.csv")
METAR_FILE = Path("data/metar-lppt-2026-12-02.csv")


def main() -> None:
    ends = load_runway_ends(RUNWAYS_FILE)
    runway_02 = ends[0]
    air = number_flights(pd.read_parquet(POINTS_FILE))
    flights = classify_flights(air, ends)
    air = air.join(flights["kind"], on="flight")
    air["step"] = time_steps(air)
    air = add_qnh(air, load_metars(METAR_FILE))

    # 1. How often do positions arrive?
    moves = air[air["kind"].isin(["arrival", "departure"])]
    print("positions of arrivals and departures, by source:")
    print(moves.groupby("source")["step"].agg(["size", "median"]).to_string())
    print(f"steps over 10 s: {(moves['step'] > 10).sum()} of {moves['step'].count()}, "
          f"over 30 s: {(moves['step'] > 30).sum()}")

    # 2. Which pressure do the aircraft measure their altitude from?
    print("QNH set in the aircraft:")
    print(moves["qnh"].value_counts().head(6).to_string())
    print(f"QNH in the weather reports: {air['metar_qnh'].min()} to {air['metar_qnh'].max()} hPa")

    # 3. The final approach: altitudes against the 3° glide path.
    arrivals = air[air["kind"] == "arrival"].copy()
    arrivals["distance"] = distance_to_threshold(arrivals["x"], arrivals["y"], runway_02)
    arrivals["offset"] = offset_from_centre_line(arrivals["x"], arrivals["y"], runway_02)
    arrivals["above_sea"] = altitude_above_sea(arrivals["alt_baro"], arrivals["metar_qnh"])
    arrivals["glide"] = glide_path_ft(arrivals["distance"], runway_02)
    on_line = arrivals[arrivals["offset"].abs() < 500]
    final = on_line[on_line["distance"].between(2000, 10000)]
    print(f"on final, 2-10 km before the threshold: {final['flight'].nunique()} arrivals, "
          f"90% of positions within {final['offset'].abs().quantile(0.9):.0f} m of the centre line")
    print("median height above the glide path:")
    for column in ["alt_baro", "above_sea", "alt_geom"]:
        print(f"  {column:9}: {(final[column] - final['glide']).median():5.0f} ft")
    print(f"geometric minus corrected: {((final['alt_geom'] - final['above_sea']) * FEET).median():.0f} m")
    within = (final["above_sea"] - final["glide"]).abs() < 100
    print(f"corrected altitude within 100 ft of the glide path: {within.mean():.1%}")

    for flight in go_arounds(arrivals):
        row = flights.loc[flight]
        print(f"go-around: {row['callsign']} {row['registration']} {row['type']}, "
              f"arrival from {row['start']:%H:%M} to {row['end']:%H:%M}")

    # 4. Two flights that don't look right.
    tap087 = air[air["callsign"] == "TAP087"]
    first_altitude = tap087["alt_baro"].first_valid_index()
    print(f"TAP087: first position {tap087['time'].iloc[0]:%H:%M:%S} at {tap087['gs'].iloc[0]} kt "
          f"with no altitude; first altitude {tap087.loc[first_altitude, 'alt_baro']:.0f} ft "
          f"at {tap087.loc[first_altitude, 'time']:%H:%M:%S}")

    mystery = air[air["registration"] == "9H-IRI"]
    slowest = mystery.loc[mystery["gs"].idxmin()]
    print(f"9H-IRI: slowest {slowest['gs']} kt at {slowest['alt_baro']:.0f} ft, "
          f"({slowest['x'] / 1000:.1f}, {slowest['y'] / 1000:.1f}) km, {slowest['lat']:.4f}, {slowest['lon']:.4f}")
    for icao in ["4d211c", "4403a7"]:
        data = load_trace(trace_path(DAY_DIR, icao))
        for category in sorted(emitter_categories(data)):
            print(f"{icao} {data['r']} {data['t']}: the transponder says {category}, {CATEGORIES[category]}")

    fig, (ax_steps, ax_final, ax_map) = plt.subplots(1, 3, figsize=(17, 5.5), width_ratios=[1, 1.4, 1])

    bins = np.arange(0, 20.5, 0.5)
    for source, colour in [("adsb_icao", "tab:blue"), ("mlat", "tab:orange")]:
        steps = moves.loc[moves["source"] == source, "step"]
        ax_steps.hist(steps, bins=bins, density=True, alpha=0.6, color=colour, label=source)
    ax_steps.set_xlabel("Time since the previous position [s]")
    ax_steps.set_ylabel("Share of positions (per second)")
    ax_steps.legend()

    near = on_line[on_line["distance"].between(-500, 15000)]
    ax_final.scatter(near["distance"] / 1000, near["alt_baro"], s=1, color="grey", label="barometric, as sent")
    ax_final.scatter(near["distance"] / 1000, near["above_sea"], s=1, color="tab:blue",
                     label="corrected with the QNH")
    line = np.array([0, 15000])
    ax_final.plot(line / 1000, glide_path_ft(line, runway_02), "r-", lw=1.5, label="3° glide path")
    ax_final.set_xlim(15, -0.5)
    ax_final.set_ylim(-500, 4000)
    ax_final.set_xlabel("Distance before the threshold of runway 02 [km]")
    ax_final.set_ylabel("Altitude [ft]")
    ax_final.legend(loc="upper left", markerscale=8)

    b = ends[1]
    ax_map.plot([runway_02.x / 1000, b.x / 1000], [runway_02.y / 1000, b.y / 1000], "k-", lw=3)
    dots = ax_map.scatter(mystery["x"] / 1000, mystery["y"] / 1000, c=mystery["gs"], s=6, cmap="viridis")
    fig.colorbar(dots, ax=ax_map, label="Ground speed [kt]")
    ax_map.plot(slowest["x"] / 1000, slowest["y"] / 1000, "rx", ms=10)
    ax_map.set_xlim(-8, 4)
    ax_map.set_ylim(-9, 3)
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("East [km]")
    ax_map.set_ylabel("North [km]")
    ax_map.set_title("9H-IRI, 18:31-19:51 UTC")

    fig.suptitle("How good is the data? Lisbon, 2 December 2026")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/06-data-quality.png", dpi=150)
    print("Saved plots/06-data-quality.png")