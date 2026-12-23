from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lisnoise.airport import FEET, load_runway_ends
from lisnoise.anp import NPD_DISTANCES_FT, NPD_DISTANCES_M, OUR_TYPES, find_proxy, load_aircraft
from lisnoise.flights import classify_flights, number_flights

POINTS_FILE = Path("data/lppt-2026-12-02.parquet")
RUNWAYS_FILE = Path("data/runways.csv")

EXAMPLE = ("A20N", 213.0)  # lesson 07's landing A320neo, and its height above the listener in metres


def main() -> None:
    ends = load_runway_ends(RUNWAYS_FILE)
    flights = classify_flights(number_flights(pd.read_parquet(POINTS_FILE)), ends)
    moves = flights[flights["kind"].isin(["arrival", "departure"])].copy()

    # 1. Which ANP aircraft stands in for each type?
    moves["proxy"] = [find_proxy(icao, icao_type) for icao, icao_type in zip(moves["icao"], moves["type"])]
    our_type = moves["icao"].isin(OUR_TYPES)
    our_proxy = moves["proxy"].map(lambda proxy: proxy.source == "ours")
    moves["source"] = np.where(our_type, "our type", np.where(our_proxy, "our proxy", "EASA"))
    print("type  movements  proxy       departure  arrival  source")
    for icao_type, group in sorted(moves.groupby("type", dropna=False), key=lambda item: -len(item[1])):
        proxy = group["proxy"].iloc[0]
        print(f"{icao_type if pd.notna(icao_type) else '?':4s}  {len(group):9d}  {proxy.acft_id:10s}  "
              f"{proxy.departure_db:+6.1f} dB  {proxy.arrival_db:+4.1f} dB  {group['source'].iloc[0]}")
    official = moves["source"] == "EASA"
    print(f"{len(moves)} movements: {official.sum()} covered by EASA's table ({official.mean():.1%}), "
          f"{(~official).sum()} by our own choices")

    # 2. Reading a level off the curves.
    icao_type, height = EXAMPLE
    proxy = find_proxy("", icao_type)
    aircraft = load_aircraft(proxy.acft_id)
    curves = aircraft.curves("arrival")
    print(f"\n{icao_type} -> {aircraft.acft_id}: {aircraft.engines} engines, mounting: {aircraft.mounting}, "
          f"power in {aircraft.power_unit}")
    print(f"landing, {height:.0f} m away ({height / FEET:.0f} ft):")
    for power in [2000, 3000, 4000, 5000, 6000]:
        sel, lamax = (curves.level(m, power, height) + proxy.arrival_db for m in ("SEL", "LAmax"))
        print(f"  {power} lb per engine: SEL {sel:.1f} dB, LAmax {lamax:.1f} dB, difference {sel - lamax:.1f} dB")

    # 3. The curves.
    fig, (ax_d, ax_p) = plt.subplots(1, 2, figsize=(15, 6))
    d = np.geomspace(100, 40000, 300) * FEET
    for kind, colours in [("departure", plt.cm.Oranges), ("arrival", plt.cm.Blues)]:
        curves = aircraft.curves(kind)
        for k, power in enumerate(curves.powers):
            colour = colours(0.4 + 0.5 * k / (len(curves.powers) - 1))
            ax_d.plot(d / FEET, curves.level("SEL", power, d), color=colour, lw=1.5)
            ax_d.plot(NPD_DISTANCES_FT, curves.levels["SEL"][k], "o", color=colour, ms=4,
                      label=f"{kind}, {power:.0f} lb")
        span = np.linspace(500 if kind == "arrival" else 8000, 7500 if kind == "arrival" else 25000, 100)
        for metric, style in [("SEL", "-"), ("LAmax", "--")]:
            colour = colours(0.8)
            ax_p.plot(span, curves.level(metric, span, 1000 * FEET), style, color=colour,
                      label=f"{metric}, {kind}")
            ax_p.plot(curves.powers, curves.levels[metric][:, 3], "o", color=colour)
    for edge in NPD_DISTANCES_M[[0, -1]] / FEET:
        ax_d.axvline(edge, color="grey", ls=":", lw=1)
    ax_d.set_xscale("log")
    ax_d.set_xlabel("Distance [ft]")
    ax_d.set_ylabel("SEL [dB(A)]")
    ax_d.set_title(f"{aircraft.acft_id}: noise-power-distance curves (dots: the table)")
    ax_d.legend(fontsize=9)
    ax_p.set_xlabel("Power: corrected net thrust [lb per engine]")
    ax_p.set_ylabel("Level at 1000 ft [dB(A)]")
    ax_p.set_title(f"{aircraft.acft_id}: level at 1000 ft against power")
    ax_p.legend(fontsize=9)
    fig.suptitle("The ANP database. Data: EASA ANP database v2.3")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/08-anp-database.png", dpi=150)
    print("Saved plots/08-anp-database.png")