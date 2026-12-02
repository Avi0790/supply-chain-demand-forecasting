"""Backtest Prophet vs a 4-week moving-average baseline for every SKU, then size safety stock.

Train: Jan 2024 - Aug 2026.  Holdout: last 12 weeks (Sep - Nov 2026).
Planned promotions are known in advance, so `on_promo` is used as a Prophet regressor.
"""
from pathlib import Path
import json, logging, os, warnings
from multiprocessing import Pool
import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
SQL, OUT = ROOT / "sql", ROOT / "outputs"
HOLDOUT_START = pd.Timestamp("2026-09-01")
Z_95 = 1.65  # 95% cycle service level


def fit_one(args):
    logging.getLogger("cmdstanpy").disabled = True
    logging.getLogger("prophet").disabled = True
    from prophet import Prophet
    sku, g, lead = args
    g = g.rename(columns={"week_start": "ds", "units_sold": "y"}).sort_values("ds")
    train, test = g[g.ds < HOLDOUT_START], g[g.ds >= HOLDOUT_START]

    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
                seasonality_mode="multiplicative", changepoint_prior_scale=0.05)
    m.add_regressor("on_promo")
    m.fit(train[["ds", "y", "on_promo"]])
    fc = m.predict(pd.concat([train, test])[["ds", "on_promo"]])
    fc["yhat"] = fc["yhat"].clip(lower=0)
    p_train, p_test = fc.yhat.values[: len(train)], fc.yhat.values[len(train):]

    # Baseline: 4-week moving average of the last observed weeks, held flat over the horizon
    ma_test = np.full(len(test), train.y.tail(4).mean())
    ma_train = train.y.rolling(4).mean().shift(1).values

    # Safety stock from each method's own in-sample error
    sd_p = np.nanstd(train.y.values - p_train)
    sd_ma = np.nanstd(train.y.values - ma_train)
    ss_p, ss_ma = Z_95 * sd_p * np.sqrt(lead), Z_95 * sd_ma * np.sqrt(lead)

    # Stockout check: rolling lead-time demand vs (forecast over lead time + safety stock)
    y = test.y.values
    so_p = so_ma = n = 0
    for i in range(len(y) - lead + 1):
        actual = y[i:i + lead].sum()
        so_p += actual > p_test[i:i + lead].sum() + ss_p
        so_ma += actual > ma_test[i:i + lead].sum() + ss_ma
        n += 1
    return pd.DataFrame({"sku": sku, "week_start": test.ds.values, "actual": y,
                         "prophet": p_test.round(1), "ma4": ma_test.round(1),
                         "ss_prophet": ss_p, "ss_ma4": ss_ma,
                         "stockout_windows_prophet": so_p, "stockout_windows_ma4": so_ma, "windows": n})


def mape(a, f):
    mask = a > 0
    return float(np.mean(np.abs(a[mask] - f[mask]) / a[mask]) * 100)


def wape(a, f):
    return float(np.abs(a - f).sum() / a.sum() * 100)


def main():
    os.chdir(ROOT)
    con = duckdb.connect()
    con.execute("CREATE VIEW weekly_sales AS SELECT * FROM read_csv_auto('data/weekly_sales.csv.gz')")
    con.execute("CREATE VIEW sku_master AS SELECT * FROM read_csv_auto('data/sku_master.csv')")
    profile = con.execute((SQL / "01_sku_profile.sql").read_text()).df()
    con.execute((SQL / "02_category_weekly.sql").read_text()).df().to_csv(OUT / "category_weekly.csv", index=False)
    profile.to_csv(OUT / "sku_profile.csv", index=False)

    sales = con.execute("SELECT * FROM weekly_sales").df()
    lead = profile.set_index("sku").lead_time_weeks
    jobs = [(sku, g, int(lead[sku])) for sku, g in sales.groupby("sku")]
    with Pool(os.cpu_count()) as pool:
        res = pd.concat(pool.map(fit_one, jobs, chunksize=25), ignore_index=True)
    res = res.merge(profile[["sku", "category", "abc_class", "unit_cost_usd"]], on="sku")
    res.to_csv(OUT / "holdout_forecasts.csv.gz", index=False, compression="gzip")

    # Per-SKU MAPE then averaged (each SKU weighted equally)
    per_sku = res.groupby("sku").apply(lambda g: pd.Series({
        "mape_prophet": mape(g.actual.values, g.prophet.values),
        "mape_ma4": mape(g.actual.values, g.ma4.values)})).reset_index()
    per_sku = per_sku.merge(profile[["sku", "category", "abc_class"]], on="sku")
    per_sku.to_csv(OUT / "sku_accuracy.csv", index=False)

    k = res.drop_duplicates("sku")
    m_p, m_ma = per_sku.mape_prophet.mean(), per_sku.mape_ma4.mean()
    summary = {
        "skus": int(res.sku.nunique()), "holdout_weeks": int(res.week_start.nunique()),
        "mape_ma4_pct": round(m_ma, 1), "mape_prophet_pct": round(m_p, 1),
        "mape_relative_reduction_pct": round(100 * (1 - m_p / m_ma), 1),
        "wape_ma4_pct": round(wape(res.actual.values, res.ma4.values), 1),
        "wape_prophet_pct": round(wape(res.actual.values, res.prophet.values), 1),
        "skus_where_prophet_wins_pct": round(100 * (per_sku.mape_prophet < per_sku.mape_ma4).mean(), 1),
        "stockout_rate_ma4_pct": round(100 * k.stockout_windows_ma4.sum() / k.windows.sum(), 1),
        "stockout_rate_prophet_pct": round(100 * k.stockout_windows_prophet.sum() / k.windows.sum(), 1),
        "safety_stock_value_ma4_usd": round(float((k.ss_ma4 * k.unit_cost_usd).sum()), 0),
        "safety_stock_value_prophet_usd": round(float((k.ss_prophet * k.unit_cost_usd).sum()), 0),
    }
    by_cat = per_sku.groupby("category")[["mape_ma4", "mape_prophet"]].mean().round(1)
    by_abc = per_sku.groupby("abc_class")[["mape_ma4", "mape_prophet"]].mean().round(1)
    by_cat.to_csv(OUT / "mape_by_category.csv"); by_abc.to_csv(OUT / "mape_by_abc.csv")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2)); print(by_cat); print(by_abc)


if __name__ == "__main__":
    main()
