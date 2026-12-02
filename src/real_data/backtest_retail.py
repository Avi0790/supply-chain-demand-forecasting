"""Backtest Prophet against two simple baselines on real weekly demand (Online Retail II).

Train: 2009-12-07 to 2011-09-05 (92 weeks).  Holdout: 2011-09-12 to 2011-11-28 (12 weeks, the run-up to Christmas).
Models
  ma4       4-week moving average of the last training weeks, held flat
  snaive    same week last year (52 weeks earlier)
  prophet   Prophet with yearly seasonality, fit on training weeks
Large one-off wholesale orders are capped in the training data only (per product, at Q3 + 3*IQR);
holdout actuals are left exactly as recorded.
"""
from pathlib import Path
import json, logging, os, warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "data" / "real", ROOT / "outputs" / "real"
HOLDOUT_START = pd.Timestamp("2011-09-12")


def cap_outliers(y):
    q1, q3 = np.percentile(y, [25, 75])
    return np.minimum(y, q3 + 3 * (q3 - q1)) if q3 > q1 else y


def fit_one(args):
    logging.getLogger("cmdstanpy").disabled = True
    logging.getLogger("prophet").disabled = True
    from prophet import Prophet
    sku, g = args
    g = g.sort_values("week_start")
    train, test = g[g.week_start < HOLDOUT_START], g[g.week_start >= HOLDOUT_START]
    y_train = cap_outliers(train.units.values.astype(float))

    m = Prophet(yearly_seasonality=5, weekly_seasonality=False, daily_seasonality=False,
                changepoint_prior_scale=0.05)
    m.fit(pd.DataFrame({"ds": train.week_start.values, "y": y_train}))
    prophet = m.predict(pd.DataFrame({"ds": test.week_start.values})).yhat.clip(lower=0).values

    ma4 = np.full(len(test), y_train[-4:].mean())
    by_week = dict(zip(g.week_start, cap_outliers(g.units.values.astype(float))))
    snaive = np.array([by_week.get(w - pd.Timedelta(weeks=52), np.nan) for w in test.week_start])
    return pd.DataFrame({"sku": sku, "week_start": test.week_start.values, "actual": test.units.values,
                         "prophet": prophet.round(1), "ma4": ma4.round(1), "snaive": snaive.round(1)})


def mape(a, f):
    m = a > 0
    return float(np.mean(np.abs(a[m] - f[m]) / a[m]) * 100)


def wape(a, f):
    return float(np.abs(a - f).sum() / a.sum() * 100)


def bias(a, f):
    return float((f.sum() - a.sum()) / a.sum() * 100)


def main():
    os.chdir(ROOT); OUT.mkdir(parents=True, exist_ok=True)
    weekly = pd.read_csv(DATA / "retail_weekly.csv.gz", parse_dates=["week_start"], dtype={"sku": str})
    with Pool(os.cpu_count()) as pool:
        res = pd.concat(pool.map(fit_one, list(weekly.groupby("sku")), chunksize=10), ignore_index=True)
    res.to_csv(OUT / "holdout_forecasts.csv.gz", index=False, compression="gzip")

    models = ["ma4", "snaive", "prophet"]
    per_sku = res.groupby("sku").apply(
        lambda g: pd.Series({f"mape_{k}": mape(g.actual.values, g[k].values) for k in models})).reset_index()
    no_sales = int(per_sku.isna().any(axis=1).sum())  # discontinued: zero holdout sales, MAPE undefined
    per_sku = per_sku.dropna()
    per_sku["best"] = per_sku[[f"mape_{k}" for k in models]].idxmin(axis=1).str.replace("mape_", "")
    per_sku.to_csv(OUT / "sku_accuracy.csv", index=False)

    a = res.actual.values
    summary = {"products": int(res.sku.nunique()), "holdout_weeks": int(res.week_start.nunique()),
               "holdout_units": int(a.sum()),
               "products_with_no_holdout_sales": no_sales}
    for k in models:
        summary[f"mape_{k}_pct"] = round(per_sku[f"mape_{k}"].median(), 1)
        summary[f"wape_{k}_pct"] = round(wape(a, res[k].values), 1)
        summary[f"bias_{k}_pct"] = round(bias(a, res[k].values), 1)
        summary[f"best_model_share_{k}_pct"] = round(100 * (per_sku.best == k).mean(), 1)
    tot = res.groupby("week_start")[["actual"] + models].sum()
    for k in models:  # error on total weekly units across all 500 products (aggregate planning view)
        summary[f"total_level_wape_{k}_pct"] = round(wape(tot.actual.values, tot[k].values), 1)
    summary["prophet_vs_ma4_wape_reduction_pct"] = round(
        100 * (1 - summary["wape_prophet_pct"] / summary["wape_ma4_pct"]), 1)
    summary["note"] = ("mape_* is the median per-product MAPE over weeks with sales; wape_* is product-level error "
                       "pooled over all products; total_level_wape_* is error on the 500-product weekly total.")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # Charts
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (OUT / "figures").mkdir(exist_ok=True)
    hist = weekly.groupby("week_start").units.sum()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(hist.index, hist.values, color="#999", lw=1.2, label="Actual (training)")
    ax.plot(tot.index, tot.actual, color="black", lw=2, label="Actual (holdout)")
    for k, c, lab in [("ma4", "#E07B39", "4-week moving avg"), ("snaive", "#8E6BBF", "Same week last year"),
                      ("prophet", "#1F6FB2", "Prophet")]:
        ax.plot(tot.index, tot[k], color=c, lw=2, ls="--", label=f"{lab} (error on total {summary[f'total_level_wape_{k}_pct']}%)")
    ax.axvline(HOLDOUT_START, color="#666", ls=":", lw=1)
    ax.set_title("Real data: total weekly units for 500 products, with 12-week holdout forecasts")
    ax.set_ylabel("Units per week"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "retail_holdout_total.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = ["4-week moving avg", "Same week last year", "Prophet"]
    x = np.arange(len(models)); w = 0.38
    b1 = ax.bar(x - w / 2, [summary[f"wape_{k}_pct"] for k in models], w, color="#1F6FB2", label="Per product")
    b2 = ax.bar(x + w / 2, [summary[f"total_level_wape_{k}_pct"] for k in models], w, color="#9BC2E6",
                label="Total of all 500 products")
    ax.bar_label(b1, fmt="%.1f%%", padding=3, fontsize=9); ax.bar_label(b2, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xticks(x, labels); ax.set_ylabel("WAPE (lower is better)")
    ax.set_title("Real retail data, 12-week holdout: error per product vs on the total")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "retail_wape_by_model.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
