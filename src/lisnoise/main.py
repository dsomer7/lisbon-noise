from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lisnoise.anp import OUR_TYPES
from lisnoise.comparison import compare_day
from lisnoise.day import load_day
from lisnoise.exposure import DAY_S, average_level, levels_at
from lisnoise.measured import FLIGHTS_FILE, LEVELS_FILE, load_heard, load_levels
from lisnoise.periods import penalty_weights, period_of
from lisnoise.stations import load_stations
from lisnoise.tuning import bootstrap, fit_corrections, measure_landings, rms

DATE = "2026-12-02"
POINTS_FILE = Path("data/lppt-2026-12-02.parquet")
RUNWAYS_FILE = Path("data/runways.csv")
METAR_FILE = Path("data/metar-lppt-2026-12-02.csv")


def main() -> None:
    # 1. The test: our day, as in lesson 18. We only take the *predictions* from it for now.
    day = load_day(POINTS_FILE, RUNWAYS_FILE, METAR_FILE)
    heard = load_heard(FLIGHTS_FILE, DATE)
    test = compare_day(day, load_levels(LEVELS_FILE, DATE), heard)
    typical = test.groupby("type")["predicted"].median()
    print(f"typical predictions for {len(typical)} types; the flights of a type scatter around theirs "
          f"by {rms(test['predicted'] - test['type'].map(typical)):.1f} dB")

    # 2. The training: the other nine days.
    landings = measure_landings(FLIGHTS_FILE, LEVELS_FILE, "2026-12-01", "2026-12-10")
    landings = landings[landings["date"] != DATE]
    names = heard.assign(type=heard["icao"].map(test.set_index("icao")["type"].to_dict()))  # what they call our types
    names = names.dropna(subset="type").groupby("aircraft_type")["type"].agg(lambda types: types.mode()[0])
    train = landings[landings["good"]].assign(type=landings["name"].map(names)).dropna(subset="type")
    train = train.assign(residual=train["type"].map(typical) - train["measured"])
    print(f"{len(landings)} landings on {landings['date'].nunique()} other days, {(~landings['good']).sum()} measured badly, "
          f"{len(train)} of a type that we have a prediction for")
    print("mean residual of each day:", " ".join(f"{r:+.1f}" for r in train.groupby("date")["residual"].mean()))

    # 3. Three ways to correct, from simple to complicated.
    overall = train["residual"].mean()
    types = fit_corrections(train["residual"], train["type"])
    aircraft = fit_corrections(train["residual"], train["icao"])
    corrections = {
        "nothing": lambda table: 0.0 * table["predicted"],
        "one number": lambda table: 0.0 * table["predicted"] + overall,
        "every type": lambda table: table["type"].map(types["correction"]).fillna(overall),
        "every aircraft": lambda table: table["icao"].map(train.groupby("icao")["residual"].mean()).fillna(
            table["type"].map(types["correction"])).fillna(overall),
    }
    train = train.assign(predicted=train["type"].map(typical))
    print(f"\n{'correction':15s} numbers   error on the nine days   error on {DATE}   (rms, dB)")
    sizes = {"nothing": 0, "one number": 1, "every type": len(types), "every aircraft": len(aircraft)}
    errors = {}
    for name, correction in corrections.items():
        errors[name] = test["residual"] - correction(test)
        print(f"{name:15s} {sizes[name]:7d} {rms(train['residual'] - correction(train)):15.2f} {rms(errors[name]):25.2f}")
    paired = pd.DataFrame(errors).assign(flight=test["flight"])
    for better, worse in [("one number", "nothing"), ("every type", "one number"), ("every aircraft", "every type")]:
        low, high = bootstrap(paired, "flight", lambda rows: rms(rows[better]) - rms(rows[worse]))
        print(f"  {better} instead of {worse}: {rms(errors[better]) - rms(errors[worse]):+.2f} dB ({low:+.2f} to {high:+.2f})")

    # 4. The types, relative to the average aircraft.
    shown = types[types["size"] >= 15].index
    low, high = bootstrap(train, "date", lambda rows: (rows.groupby("type")["residual"].mean().reindex(shown)
                                                       - rows["residual"].mean()).to_numpy())
    relative = pd.DataFrame({"landings": types.loc[shown, "size"], "too loud by": types.loc[shown, "mean"] - overall,
                             "from": low, "to": high,
                             "on our day": test.groupby("type")["residual"].mean() - test["residual"].mean()},
                            index=shown).sort_values("too loud by")
    print("\nthe model's error, compared with the average aircraft [dB]")
    print(relative.round(1).to_string())
    freight = landings[landings["good"] & landings["name"].eq("ATR 72 500F")]["measured"]
    neo = train.loc[train["type"] == "A20N", "measured"]
    print(f"SEL of {len(freight)} landings of an ATR 72: {freight.mean():.1f} dB (we predict 95.0 for SWT131), "
          f"of {len(neo)} A320neos: {neo.mean():.1f} (we predict {typical['A20N']:.1f})")

    # 5. What would it change in the city?
    stations, moves = load_stations(), day.moves
    civil = ~moves["military"].to_numpy()
    weights = civil * penalty_weights(period_of(moves["time"]))
    sel = levels_at(day.all_movements(), stations)[0].to_numpy()
    kinds = moves["icao"].map(OUR_TYPES).fillna(moves["type"])
    change = -(kinds.map(types["correction"]) - overall).fillna(0.0).where(moves["kind"] == "arrival", 0.0)
    table = pd.DataFrame({"Lden": average_level(sel, DAY_S, weights),
                          "types corrected": average_level(sel + change.to_numpy()[:, None], DAY_S, weights)},
                         index=stations.index)
    print("\nLden of our day [dB], and with the relative corrections of the types on every landing")
    print(table.assign(change=table["types corrected"] - table["Lden"]).round(2).to_string())

    fig, (ax_types, ax_errors) = plt.subplots(1, 2, figsize=(15, 7), layout="constrained")
    at = np.arange(len(relative))
    ax_types.errorbar(relative["too loud by"], at, fmt="o", capsize=3, label="nine other days, 95 % interval",
                      xerr=[relative["too loud by"] - relative["from"], relative["to"] - relative["too loud by"]])
    ax_types.plot(relative["on our day"], at, "x", color="tab:red", label="our day, never used for this")
    ax_types.axvline(0, color="black", lw=1)
    ax_types.set_yticks(at, [f"{name} ({n})" for name, n in relative["landings"].items()])
    ax_types.set_xlabel("model − measurement, compared with the average aircraft [dB]")
    ax_types.set_title("Do the errors of a type repeat?")
    bins = np.arange(-9, 9.1, 0.5)
    for name, colour in [("nothing", "grey"), ("one number", "tab:orange"), ("every type", "tab:blue")]:
        ax_errors.hist(errors[name], bins=bins, histtype="step", lw=2, color=colour,
                       label=f"{name}: {rms(errors[name]):.2f} dB")
    ax_errors.axvline(0, color="black", lw=1)
    ax_errors.set_xlabel("predicted − measured SEL [dB]")
    ax_errors.set_ylabel("flights")
    ax_errors.set_title(f"{DATE}, corrected with what the other days say")
    for ax in (ax_types, ax_errors):
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("Tuning, and testing it on another day. Data: ECAC Doc 29, EASA ANP database v2.3; "
                 "Lisbon Finals (lisbonfinals.com), CC BY 4.0; contains data from adsb.lol, ODbL")
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/19-tuning.png", dpi=120)
    print("Saved plots/19-tuning.png")
