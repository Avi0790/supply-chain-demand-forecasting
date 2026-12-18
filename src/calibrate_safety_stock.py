"""Check the 95% service target, and fix the safety-stock multiplier when it is missed.

forecast.py sizes safety stock as 1.65 x in-sample error SD x sqrt(lead time). That assumes normal,
independent errors that are no larger out of sample than in sample. The holdout shows more stockouts than
the 5% this should give.

Here the multiplier is measured instead of assumed:
  1. Refit on weeks up to 12 weeks before the holdout and forecast those 12 validation weeks.
  2. For every lead-time window, divide the shortfall by (in-sample SD x sqrt(lead time)).
  3. Use the 95th percentile of that ratio, across all SKUs, in place of 1.65.
  4. Score the new multiplier once on the holdout, which played no part in steps 1-3.

Run after forecast.py:  python src/calibrate_safety_stock.py   (about a minute on 2 cores)
"""
import json
import logging
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from forecast import HOLDOUT_START, OUT, ROOT, Z_95

VALIDATION_WEEKS = 12
VALIDATION_START = HOLDOUT_START - pd.Timedelta(weeks=VALIDATION_WEEKS)
TARGET = 0.95
MODELS = ("ma4", "prophet")


def lead_time_shortfalls(actual, forecast, lead):
    """Demand minus forecast, summed over every full lead-time window."""
    gap = np.asarray(actual, float) - np.asarray(forecast, float)
    return np.convolve(gap, np.ones(lead), mode="valid")


def validate_one(args):
    logging.getLogger("cmdstanpy").disabled = True
    logging.getLogger("prophet").disabled = True
    from prophet import Prophet
    sku, g, lead = args
    g = g.rename(columns={"week_start": "ds", "units_sold": "y"}).sort_values("ds")
    train, val = g[g.ds < VALIDATION_START], g[(g.ds >= VALIDATION_START) & (g.ds < HOLDOUT_START)]

    # Same settings as forecast.py
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
                seasonality_mode="multiplicative", changepoint_prior_scale=0.05)
    m.add_regressor("on_promo")
    m.fit(train[["ds", "y", "on_promo"]])
    yhat = m.predict(pd.concat([train, val])[["ds", "on_promo"]]).yhat.clip(lower=0).values
    fitted = {"prophet": yhat[:len(train)], "ma4": train.y.rolling(4).mean().shift(1).values}
    ahead = {"prophet": yhat[len(train):], "ma4": np.full(len(val), train.y.tail(4).mean())}

    rows = []
    for model in MODELS:
        scale = np.nanstd(train.y.values - fitted[model]) * np.sqrt(lead)
        for shortfall in lead_time_shortfalls(val.y.values, ahead[model], lead):
            rows.append({"sku": sku, "model": model, "ratio": shortfall / scale if scale > 0 else np.nan})
    return pd.DataFrame(rows)


def score_holdout(holdout, lead, multipliers):
    """Stockout rate and safety-stock value on the holdout for a multiplier per model."""
    result = {}
    for model in MODELS:
        stockouts = windows = value = 0
        for sku, g in holdout.groupby("sku"):
            stock = g[f"ss_{model}"].iloc[0] * multipliers[model] / Z_95
            short = lead_time_shortfalls(g.actual.values, g[model].values, int(lead[sku]))
            stockouts += int((short > stock).sum())
            windows += len(short)
            value += stock * g.unit_cost_usd.iloc[0]
        result[model] = {"multiplier": round(float(multipliers[model]), 2),
                         "stockout_rate_pct": round(100 * stockouts / windows, 1),
                         "safety_stock_value_usd": round(float(value))}
    return result


def main():
    os.chdir(ROOT)
    sales = pd.read_csv("data/weekly_sales.csv.gz", parse_dates=["week_start"])
    lead = pd.read_csv("data/sku_master.csv").set_index("sku").lead_time_weeks
    with Pool(os.cpu_count()) as pool:
        ratios = pd.concat(pool.map(validate_one, [(s, g, int(lead[s])) for s, g in sales.groupby("sku")],
                                    chunksize=25), ignore_index=True)
    measured = ratios.groupby("model").ratio.quantile(TARGET)

    holdout = pd.read_csv(OUT / "holdout_forecasts.csv.gz", parse_dates=["week_start"]).sort_values(["sku", "week_start"])
    report = {
        "target_stockout_rate_pct": round(100 * (1 - TARGET), 1),
        "validation_weeks": [str(VALIDATION_START.date()), str(HOLDOUT_START.date())],
        "assumed_multiplier": score_holdout(holdout, lead, dict.fromkeys(MODELS, Z_95)),
        "measured_multiplier": score_holdout(holdout, lead, measured),
    }
    (OUT / "safety_stock_calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
