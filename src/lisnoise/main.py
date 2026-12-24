from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lisnoise.comparison import (FAST_S, SLOW_S, average_pass, by_type, compare_day, sampling_error, seen_from,
                                 smooth_pass, within_groups)
from lisnoise.day import load_day
from lisnoise.event import movement_levels
from lisnoise.exposure import DAY_S, average_level
from lisnoise.measured import FLIGHTS_FILE, LEVELS_FILE, TERRACE, TERRACE_ELEVATION_M, load_heard, load_levels

DATE = "2026-12-02"
POINTS_FILE = Path("data/lppt-2026-12-02.parquet")
RUNWAYS_FILE = Path("data/runways.csv")
METAR_FILE = Path("data/metar-lppt-2026-12-02.csv")

TYPICAL_HEIGHT_M, TYPICAL_SPEED = 108, 69  # of an arrival over the terrace: metres, m/s


def main() -> None:
    day = load_day(POINTS_FILE, RUNWAYS_FILE, METAR_FILE)
    levels = load_levels(LEVELS_FILE, DATE)
    table = compare_day(day, levels, load_heard(FLIGHTS_FILE, DATE))

    # 1. All of them together.
    residual, flat = table["residual"], table["predicted_flat"] - table["measured"]
    print(f"{len(table)} civil arrivals, SEL predicted − measured:")
    print(f"  as in our maps, on flat ground:  mean {flat.mean():+.2f} dB, standard deviation {flat.std():.2f} dB")
    print(f"  with the terrace's own height:   mean {residual.mean():+.2f} dB, "
          f"standard deviation {residual.std():.2f} dB")
    print(f"  now {(residual.abs() < 3).mean():.0%} are within 3 dB; the energy of all of them together: "
          f"{average_level(table['predicted'], DAY_S) - average_level(table['measured'], DAY_S):+.2f} dB")
    lamax = table["predicted_max"] - table["lafmax"]
    print(f"LAmax predicted (SLOW) − measured (FAST): mean {lamax.mean():+.2f} dB, "
          f"standard deviation {lamax.std():.2f} dB")
    fast, sel = smooth_pass(TYPICAL_HEIGHT_M, TYPICAL_SPEED, FAST_S)
    slow, _ = smooth_pass(TYPICAL_HEIGHT_M, TYPICAL_SPEED, SLOW_S)
    print(f"  FAST − SLOW for a smooth pass: {fast - slow:.1f} dB")
    print(f"  maximum − SEL: smooth pass, FAST {fast - sel:.1f}; model {(table['predicted_max'] - table['predicted']).mean():.1f}; "
          f"measured {(table['lafmax'] - table['measured']).mean():.1f} dB")

    # 2. Where does the scatter come from?
    inside = within_groups(residual, table["type"])
    sampling = sampling_error(levels, table["time"])
    print(f"\nstandard deviation of the residuals inside a type: {inside:.2f} dB; "
          f"the station's one reading per second explains {sampling:.2f}, which leaves "
          f"{np.sqrt(inside**2 - sampling**2):.2f}")

    # 3. Type by type.
    types = by_type(table)
    print("\nmean SEL at the terrace [dB(A)], types with two or more flights")
    print(types[types["flights"] >= 2].round(1).to_string())

    # 4. The odd one out in lesson 16.
    below = day.ends["02"].elevation_m - TERRACE_ELEVATION_M
    swt = seen_from(day.movement(day.find("SWT131")), below)
    print(f"\nSWT131, an ATR 72: we predict an SEL of {float(movement_levels(swt, *TERRACE)[0]):.1f} dB")
    month = pd.read_csv(FLIGHTS_FILE, low_memory=False)
    month = month[month["heading_deg"].between(10, 35)]  # landing on runway 02, not taking off from 20
    for name in ("ATR 72 500F", "Airbus A320neo"):
        peaks = month.loc[month["aircraft_type"] == name, "spl_db"]
        print(f"  measured LAFmax of {len(peaks):3d} {name:14s} landings in December: median {peaks.median():.1f} dB")

    # 5. The shape of a pass.
    seconds = np.arange(-15, 15.01, 0.25)
    shape = average_pass(levels, table["time"], seconds)
    before = seconds <= 0
    print(f"\n{100 * np.trapezoid(shape[before], seconds[before]):.0f} % of the measured energy comes before the "
          f"aircraft is overhead")

    fig, (ax_all, ax_types, ax_shape) = plt.subplots(1, 3, figsize=(18, 7), layout="constrained")
    big = table["type"].isin(["A332", "A333", "A339", "B762", "B764", "B772", "B77W", "A306"])
    boeing_787 = table["type"].isin(["B788", "B789", "B78X"])
    for chosen, name, colour in [(~big & ~boeing_787, "one aisle", "tab:blue"), (big, "two aisles", "tab:orange"),
                                 (boeing_787, "Boeing 787", "tab:red")]:
        ax_all.scatter(table["measured"][chosen], table["predicted"][chosen], s=14, color=colour, label=name)
    ends = np.array([83, 105])
    ax_all.plot(ends, ends, color="black", lw=1)
    ax_all.fill_between(ends, ends - 3, ends + 3, color="grey", alpha=0.15, label="±3 dB")
    ax_all.set_aspect("equal")
    ax_all.set_xlabel("measured SEL [dB(A)]")
    ax_all.set_ylabel("predicted SEL [dB(A)]")
    ax_all.set_title(f"{len(table)} arrivals")
    ax_all.legend()

    shown = types[types["flights"] >= 2][::-1]
    ax_types.errorbar(shown["residual"], np.arange(len(shown)), xerr=shown["uncertainty"], fmt="o", capsize=3)
    ax_types.set_yticks(np.arange(len(shown)), [f"{name} ({n})" for name, n in shown["flights"].items()])
    ax_types.axvline(0, color="black", lw=1)
    ax_types.axvline(residual.mean(), color="tab:blue", ls=":", label="mean of all flights")
    ax_types.set_xlabel("predicted − measured SEL [dB], with 95 % intervals")
    ax_types.set_title("Too quiet  ←  the model is  →  too loud")
    ax_types.legend()

    ax_shape.plot(seconds, 10 * np.log10(shape / shape.max()), color="tab:blue", label="measured, the average pass")
    smooth = 1 / (TYPICAL_HEIGHT_M**2 + (TYPICAL_SPEED * seconds) ** 2)
    ax_shape.plot(seconds, 10 * np.log10(smooth / smooth.max()), color="grey", ls="--", label="a simple steady source")
    ax_shape.axvline(0, color="black", lw=0.8)
    ax_shape.set_ylim(-45, 2)
    ax_shape.set_xlabel("seconds after the closest approach")
    ax_shape.set_ylabel("dB below the maximum")
    ax_shape.set_title("The terrace faces south")
    ax_shape.legend(loc="lower center")
    for ax in (ax_all, ax_types, ax_shape):
        ax.grid(alpha=0.3)
    fig.suptitle("Predicted and measured, 2 December 2026. Data: ECAC Doc 29, EASA ANP database v2.3; "
                 "Lisbon Finals (lisbonfinals.com), CC BY 4.0; contains data from adsb.lol, ODbL")
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/18-predicted-and-measured.png", dpi=120)
    print("Saved plots/18-predicted-and-measured.png")
