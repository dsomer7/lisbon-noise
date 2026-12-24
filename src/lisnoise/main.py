from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lisnoise.airport import RunwayEnd
from lisnoise.day import load_day
from lisnoise.event import (
    installation_effect,
    lateral_attenuation,
    movement_levels,
    segment_terms,
    start_of_roll_directivity,
)
from lisnoise.motion import on_runway

POINTS_FILE = Path("data/lppt-2026-12-02.parquet")
RUNWAYS_FILE = Path("data/runways.csv")
METAR_FILE = Path("data/metar-lppt-2026-12-02.csv")

LANDING, TAKE_OFF = "TAP15NC", "TAP16LN"  # two A320neos
LISTENERS = [  # flight, name, metres past the threshold of runway 02, metres to the right of it
    (LANDING, "under the approach", -4000, 0),
    (LANDING, "1 km to the side", -4000, 1000),
    (TAKE_OFF, "beside the runway", 800, 300),
    (TAKE_OFF, "behind, at 45°", -350, 350),
    (TAKE_OFF, "under the climb", 5000, 0),
]
TERMS = ["distance", "power", "elevation", "baseline", "speed", "installation", "lateral", "fraction",
         "start_of_roll", "SEL"]


def place(end: RunwayEnd, past_threshold_m, right_m) -> tuple:
    """The x, y of a listener, given along and across the runway."""
    angle = np.radians(end.heading)
    x, y = on_runway(end, past_threshold_m)
    return x + right_m * np.cos(angle), y - right_m * np.sin(angle)


def main() -> None:
    day = load_day(POINTS_FILE, RUNWAYS_FILE, METAR_FILE)
    runway = day.ends["02"]
    movements = {callsign: day.movement(day.find(callsign)) for callsign in (LANDING, TAKE_OFF)}

    fig = plt.figure(figsize=(16, 11))
    ax_segments, ax_across, ax_terms = (fig.add_subplot(2, 2, i) for i in (1, 2, 3))
    ax_round = fig.add_subplot(2, 2, 4, projection="polar")

    # 1. The levels, and the loudest segment's terms.
    print("flight   listener              SEL  LAmax  difference")
    breakdown = []
    for callsign, name, past, right in LISTENERS:
        movement = movements[callsign]
        x, y = place(runway, past, right)
        sel, lamax = movement_levels(movement, x, y)
        print(f"{callsign}  {name:19s} {sel:5.1f}  {lamax:5.1f}  {sel - lamax:10.1f}")
        terms = segment_terms(movement.segments, movement.aircraft.curves(movement.kind),
                              movement.aircraft.mounting, movement.kind, x, y)
        loudest = terms["SEL"].argmax()
        breakdown.append([terms[term][loudest] for term in TERMS])
        if callsign == LANDING:
            middle = (movement.segments["s1"] + movement.segments["s2"]) / 2000
            ax_segments.plot(middle, terms["SEL"], "o-", ms=4, label=f"{name}: {sel:.1f} dB in all")

    print("\nthe loudest segment, term by term:")
    print(f"{'':14s}" + "".join(f"{name.split(',')[0]:>20s}" for _, name, _, _ in LISTENERS))
    for term, values in zip(TERMS, np.array(breakdown).T):
        print(f"{term:14s}" + "".join(f"{value:20.1f}" for value in values))

    # 2. Across the flight path.
    right = np.linspace(-3000, 3000, 241)
    for callsign, past, colour in [(LANDING, -4000, "tab:blue"), (TAKE_OFF, 5000, "tab:orange")]:
        sel, lamax = movement_levels(movements[callsign], *place(runway, past, right))
        ax_across.plot(right, sel, color=colour, label=f"{callsign}, SEL")
        ax_across.plot(right, lamax, "--", color=colour, label=f"{callsign}, LAmax")
        print(f"{callsign}: SEL above 80 dB over a width of {(sel > 80).mean() * 6000:.0f} m")

    # 3. All around the start of the take-off roll.
    around = np.radians(np.arange(0, 361, 2))
    x, y = place(runway, 700 * np.cos(around), 700 * np.sin(around))
    ax_round.plot(around, movement_levels(movements[TAKE_OFF], x, y)[0], color="tab:orange")
    ax_round.set_theta_zero_location("N")
    ax_round.set_theta_direction(-1)
    ax_round.set_rlim(50, 100)
    ax_round.set_title(f"{TAKE_OFF}: SEL [dB] 700 m from the threshold (up: the way it takes off)")

    angles = np.linspace(0, 90, 181)
    ax_terms.plot(angles, -lateral_attenuation(angles, 1000), label="lateral attenuation, 1 km to the side")
    ax_terms.plot(angles, installation_effect(angles, "Wing"), label="installation, engines under the wings")
    ax_terms.plot(angles, installation_effect(angles, "Fuselage"), label="installation, engines at the tail")
    ax_terms.plot(angles, start_of_roll_directivity(90 + angles, 500, "Wing"), ":",
                  label="start of roll (angle beyond 90°)")
    ax_terms.set_xlabel("Angle [°]: above the horizon; for the start of roll, from the side towards the tail")
    ax_terms.set_ylabel("Correction [dB]")
    ax_terms.set_title("What the curves don't know")
    ax_terms.legend(loc="lower center")

    ax_segments.set_xlim(-20, 1.5)
    ax_segments.set_ylim(20, 90)
    ax_segments.set_xlabel("km from touchdown (middle of the segment)")
    ax_segments.set_ylabel("SEL of the segment [dB]")
    ax_segments.set_title(f"{LANDING}: every segment's share, 4 km before the threshold")
    ax_segments.legend(loc="lower center")
    ax_across.set_xlabel("m to the right of the centre line")
    ax_across.set_ylabel("Level [dB]")
    ax_across.set_title("4 km before the threshold (landing), 5 km past it (take-off)")
    ax_across.legend()

    fig.suptitle("One flight, one listener. Data: ECAC Doc 29, EASA ANP database v2.3; "
                 "contains data from adsb.lol, ODbL")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/10-one-flight-one-listener.png", dpi=150)
    print("Saved plots/10-one-flight-one-listener.png")