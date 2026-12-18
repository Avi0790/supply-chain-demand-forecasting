"""Checks on the metrics, the safety-stock logic and the numbers quoted in the README."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from calibrate_safety_stock import VALIDATION_START, VALIDATION_WEEKS, lead_time_shortfalls, score_holdout  # noqa: E402
from forecast import HOLDOUT_START, Z_95, mape, wape  # noqa: E402


@pytest.fixture(scope="module")
def holdout():
    return pd.read_csv(ROOT / "outputs" / "holdout_forecasts.csv.gz", parse_dates=["week_start"])


@pytest.fixture(scope="module")
def summary():
    return json.loads((ROOT / "outputs" / "summary.json").read_text())


@pytest.fixture(scope="module")
def calibration():
    return json.loads((ROOT / "outputs" / "safety_stock_calibration.json").read_text())


def test_metrics_by_hand():
    actual, forecast = np.array([100.0, 0.0, 50.0]), np.array([80.0, 10.0, 60.0])
    assert mape(actual, forecast) == pytest.approx(20.0)  # the zero-sales week is left out
    assert wape(actual, forecast) == pytest.approx(100 * 40 / 150)


def test_shortfall_covers_every_full_lead_time_window():
    assert lead_time_shortfalls([5, 5, 5, 9], [4, 4, 4, 4], 2).tolist() == [2, 2, 6]


def test_validation_ends_where_the_holdout_starts(holdout):
    assert VALIDATION_START + pd.Timedelta(weeks=VALIDATION_WEEKS) == HOLDOUT_START
    assert holdout.week_start.min() >= HOLDOUT_START


def test_bigger_multiplier_never_adds_stockouts():
    g = pd.DataFrame({"sku": "A", "actual": [10, 30, 10], "ma4": 10.0, "prophet": 10.0,
                      "ss_ma4": 5.0, "ss_prophet": 5.0, "unit_cost_usd": 2.0})
    low = score_holdout(g, {"A": 1}, {"ma4": Z_95, "prophet": Z_95})["ma4"]
    high = score_holdout(g, {"A": 1}, {"ma4": Z_95 * 10, "prophet": Z_95 * 10})["ma4"]
    assert low["stockout_rate_pct"] == 33.3
    assert high["stockout_rate_pct"] == 0
    assert low["safety_stock_value_usd"] == 10


def test_summary_matches_the_saved_forecasts(holdout, summary):
    assert holdout.sku.nunique() == summary["skus"] == 2500
    for model in ("ma4", "prophet"):
        assert wape(holdout.actual.values, holdout[model].values) == pytest.approx(summary[f"wape_{model}_pct"], abs=0.06)


def test_both_scripts_agree_at_1_65(summary, calibration):
    for model in ("ma4", "prophet"):
        assert calibration["assumed_multiplier"][model]["stockout_rate_pct"] == summary[f"stockout_rate_{model}_pct"]


def test_readme_quotes_current_numbers(summary, calibration):
    readme = (ROOT / "README.md").read_text()
    quoted = [f"{summary['mape_prophet_pct']}%", f"{summary['mape_ma4_pct']}%"]
    for m in calibration["measured_multiplier"].values():
        quoted += [f"{m['stockout_rate_pct']}%", f"${m['safety_stock_value_usd'] / 1e6:.2f}M", f"{m['multiplier']:.2f}"]
    for text in quoted:
        assert text in readme, text
