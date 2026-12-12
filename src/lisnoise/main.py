from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lisnoise.airport import load_runway_ends
from lisnoise.flights import classify_flights, number_flights
from lisnoise.metar import load_metars
from lisnoise.periods import LOCAL_TIME, period_of

POINTS_FILE = Path("data/lppt-2026-12-02.parquet")
RUNWAYS_FILE = Path("data/runways.csv")
METAR_FILE = Path("data/metar-lppt-2026-12-02.csv")


def main() -> None:
    ends = load_runway_ends(RUNWAYS_FILE)
    flights = classify_flights(number_flights(pd.read_parquet(POINTS_FILE)), ends)

    moves = flights[flights["kind"].isin(["arrival", "departure"])].copy()
    # The moment that counts: touchdown for an arrival, lift-off for a departure.
    moves["time"] = moves["end"].where(moves["kind"] == "arrival", moves["start"])
    moves["hour"] = moves["time"].dt.tz_convert(LOCAL_TIME).dt.hour
    moves["period"] = period_of(moves["time"])
    moves["airline"] = moves["callsign"].str[:3]

    print(f"{len(moves)} movements: {(moves['kind'] == 'arrival').sum()} arrivals, "
          f"{(moves['kind'] == 'departure').sum()} departures")
    print(f"for comparison: 227 000 movements in 2025 = {227_000 / 365:.0f} a day on average")
    print("by period:")
    print(moves.groupby(["period", "kind"]).size().unstack().loc[["day", "evening", "night"]].to_string())
    print("busiest hours:")
    print(moves["hour"].value_counts().head(3).to_string())

    in_a_row = moves.sort_values("time").groupby("icao")["kind"].apply(lambda k: (k == k.shift()).sum())
    print(f"aircraft with two arrivals or two departures in a row: {(in_a_row > 0).sum()}")

    print("types:")
    print(moves["type"].value_counts(dropna=False).head(10).to_string())
    print(f"movements without a type: {moves['type'].isna().sum()}")
    print("airlines:")
    print(moves["airline"].value_counts().head(8).to_string())

    metars = load_metars(METAR_FILE)
    runway_02 = ends[0].heading
    angle = np.radians(metars["wind_dir"] - runway_02)
    metars["headwind"] = metars["wind_kt"] * np.cos(angle)
    metars["crosswind"] = metars["wind_kt"] * np.sin(angle)
    print(f"wind: from {metars['wind_dir'].min()}° to {metars['wind_dir'].max()}°, "
          f"{metars['wind_kt'].min()} to {metars['wind_kt'].max()} kt; on runway 02, headwind "
          f"{metars['headwind'].min():.1f} to {metars['headwind'].max():.1f} kt, crosswind up to "
          f"{metars['crosswind'].abs().max():.1f} kt")
    print(f"QNH: {metars['qnh'].min()} to {metars['qnh'].max()} hPa")

    fig, (ax_hour, ax_wind, ax_type) = plt.subplots(1, 3, figsize=(17, 5), width_ratios=[1.3, 1.3, 1])

    per_hour = moves.groupby(["hour", "kind"]).size().unstack(fill_value=0).reindex(range(24), fill_value=0)
    ax_hour.bar(per_hour.index, per_hour["arrival"], color="tab:blue", label="arrivals")
    ax_hour.bar(per_hour.index, per_hour["departure"], bottom=per_hour["arrival"], color="tab:red",
                label="departures")
    ax_hour.axvspan(19.5, 22.5, color="orange", alpha=0.15, label="evening", zorder=0)
    ax_hour.axvspan(-0.5, 6.5, color="grey", alpha=0.2, label="night", zorder=0)
    ax_hour.axvspan(22.5, 23.5, color="grey", alpha=0.2, zorder=0)
    ax_hour.set_xlabel("Hour (local time)")
    ax_hour.set_ylabel("Movements")
    ax_hour.legend(loc="upper left")

    ax_wind.plot(metars["time"], metars["headwind"], "o-", label="headwind on runway 02")
    ax_wind.plot(metars["time"], metars["crosswind"], "o-", label="crosswind (from the right)")
    ax_wind.axhline(0, color="grey", lw=0.8)
    ax_wind.set_xlabel("Time (UTC)")
    ax_wind.set_ylabel("Wind [kt]")
    ax_wind.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    ax_wind.legend(loc="lower left")

    types = moves["type"].fillna("unknown").value_counts().head(12).iloc[::-1]
    ax_type.barh(types.index, types.values)
    ax_type.set_xlabel("Movements")

    fig.suptitle(f"Lisbon airport, 2 December 2026: {len(moves)} movements")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/05-the-day.png", dpi=150)
    print("Saved plots/05-the-day.png")