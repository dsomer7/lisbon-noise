import numpy as np
import pandas as pd
import pytest

from lisnoise.tuning import bootstrap, fit_corrections, measure_landings, rms


def test_rms_counts_bias_and_scatter():
    assert rms([3.0, 3.0, 3.0]) == 3
    assert rms([4.0, -3.0, 0.0, 0.0]) == pytest.approx(2.5)


def three_groups():
    random = np.random.default_rng(2)
    groups = pd.Series(["a"] * 400 + ["b"] * 400 + ["c"] * 2)
    truth = groups.map({"a": 1.0, "b": -3.0, "c": 5.0})
    return truth + random.normal(0, 2, len(groups)), groups


def test_large_groups_are_believed_and_small_ones_pulled():
    residuals, groups = three_groups()
    table = fit_corrections(residuals, groups)
    assert table.loc["a", "correction"] == pytest.approx(1, abs=0.3)
    assert table.loc["b", "correction"] == pytest.approx(-3, abs=0.3)
    assert residuals.mean() < table.loc["c", "correction"] < table.loc["c", "mean"]
    assert table.loc["a", "weight"] > 0.98 > table.loc["c", "weight"]


def test_bootstrap_by_group_sees_that_days_differ():
    # Two days with 100 identical flights each: that's two independent numbers, not 200.
    table = pd.DataFrame({"day": [1] * 100 + [2] * 100, "x": [0.0] * 100 + [1.0] * 100})
    low, high = bootstrap(table, "day", lambda rows: rows["x"].mean())
    assert (low, high) == (0, 1)


def test_spikes_and_other_directions_are_left_out(tmp_path):
    levels = pd.DataFrame({"date": "2026-12-01", "timestamp": np.arange(300.0), "spl_db": 60.0})
    levels.loc[200, "spl_db"] = 120
    levels.to_csv(tmp_path / "levels.csv", index=False)
    pd.DataFrame({"date": ["2026-12-01"] * 3 + ["2026-12-05"], "hex": ["a", "b", "c", "d"], "aircraft_type": "X",
                  "heading_deg": [22.0, 22.0, 200.0, 22.0], "spl_peak_unix_time": [100.0, 200.0, 50.0, 100.0],
                  "spl_db": [61.0, 62.0, 60.0, 61.0]}).to_csv(tmp_path / "flights.csv", index=False)
    table = measure_landings(tmp_path / "flights.csv", tmp_path / "levels.csv", "2026-12-01", "2026-12-03")
    assert table["icao"].tolist() == ["a", "b"]
    assert table["good"].tolist() == [True, False]
