from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from lisnoise.day import load_day
from lisnoise.motion import KNOT

POINTS_FILE = Path("data/lppt-2026-12-02.parquet")
RUNWAYS_FILE = Path("data/runways.csv")
METAR_FILE = Path("data/metar-lppt-2026-12-02.csv")

LANDING, TAKE_OFF = "TAP15NC", "TAP16LN"  # two A320neos


def main() -> None:
    day = load_day(POINTS_FILE, RUNWAYS_FILE, METAR_FILE)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for callsign, row in zip([LANDING, TAKE_OFF], axes):
        flight = day.find(callsign)
        movement = day.movement(flight)
        air, segments = movement.air, movement.segments
        profile = pd.DataFrame(movement.profile)
        positions = day.flying[flight]
        on_ground = segments["on_ground"].sum()
        print(f"{callsign}, {movement.kind}, as an {movement.aircraft.acft_id}; "
              f"{air.temperature_c:.0f} °C, QNH {air.qnh_hpa:.0f} hPa")
        print(f"  {len(positions)} positions -> {len(profile)} profile points -> "
              f"{len(segments)} segments, {on_ground} of them on the runway")
        print("  distance  height  ground speed   power   bank")
        near = profile[-12:] if movement.kind == "arrival" else profile[:12]
        for p in near.itertuples():
            print(f"  {p.s / 1000:5.2f} km  {p.z:4.0f} m  {p.v / KNOT:9.0f} kt  {p.p:5.0f} lb  {round(p.bank):+4d}°")

        ax_map, ax_height, ax_power = row
        ax_map.plot(positions["x"] / 1000, positions["y"] / 1000, ".", color="lightgrey", label="positions")
        for s in segments.itertuples():
            ax_map.plot([s.x1 / 1000, s.x2 / 1000], [s.y1 / 1000, s.y2 / 1000], "-", lw=2,
                        color="black" if s.on_ground else "tab:blue")
        ax_map.plot(segments["x1"] / 1000, segments["y1"] / 1000, "o", ms=3, color="tab:blue",
                    label=f"{len(segments)} segments")
        ax_map.set_aspect("equal")
        ax_map.set_xlabel("km east of the airport")
        ax_map.set_ylabel("km north")
        ax_map.set_title(f"{callsign}: the ground track")
        ax_map.legend(loc="best" if movement.kind == "departure" else (1.05, 0.85))

        ax_height.plot(profile["s"] / 1000, profile["z"], "-", color="tab:blue")
        ax_height.plot(segments["s1"] / 1000, segments["z1"], "o", ms=3, color="tab:blue",
                       label="ends of the segments")
        ax_height.set_ylabel("Height above the runway [m]")
        speed = ax_height.twinx()
        speed.plot(profile["s"] / 1000, profile["v"] / KNOT, color="tab:orange")
        speed.set_ylabel("Ground speed [kt]", color="tab:orange")
        ax_height.set_title("Height and speed")
        ax_height.legend(loc="upper center")

        ax_power.plot(segments["s1"] / 1000, segments["p1"], ".-", color="tab:red")
        ax_power.set_ylabel("Corrected net thrust [lb per engine]")
        ax_power.set_ylim(0)
        ax_power.set_title("Engine power (computed, not measured)")
        for ax in (ax_height, ax_power):
            ax.set_xlabel("km from touchdown" if movement.kind == "arrival" else "km from start of roll")

    # The whole day.
    counts = {flight: len(day.movement(flight).segments) for flight in day.moves.index}
    print(f"the day: {len(counts)} movements, {sum(counts.values())} segments")

    fig.suptitle("Two flights as segments. Data: EASA ANP database v2.3; contains data from adsb.lol, ODbL")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/09-a-flight-as-segments.png", dpi=150)
    print("Saved plots/09-a-flight-as-segments.png")
