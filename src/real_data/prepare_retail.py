"""Clean the UCI Online Retail II transactions and build a weekly demand table per product.

Source: Online Retail II, UCI Machine Learning Repository (Chen, 2019), CC BY 4.0.
https://archive.ics.uci.edu/dataset/502/online+retail+ii

Usage:
    python src/real_data/prepare_retail.py path/to/online_retail_II.csv

Writes data/real/retail_weekly.csv.gz (weekly units per selected product) and
outputs/real/cleaning_log.json (how many rows each rule removed).
"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "data" / "real", ROOT / "outputs" / "real"

FIRST_WEEK = pd.Timestamp("2009-12-07")   # first full Monday-start week
LAST_WEEK = pd.Timestamp("2011-11-28")    # last full week (data ends Fri 2011-12-09)
HOLDOUT_START = pd.Timestamp("2011-09-12")  # final 12 weeks are the test set
N_PRODUCTS = 500                           # top products by training revenue
MIN_ACTIVE_SHARE = 0.80                    # must sell in >= 80% of training weeks


def main(raw_path):
    DATA.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(raw_path, dtype={"Invoice": str, "StockCode": str})
    log = {"raw_rows": len(df)}

    def drop(mask, rule):
        nonlocal df
        log[rule] = int(mask.sum())
        df = df[~mask]

    drop(df.Invoice.str.startswith("C"), "removed_cancellations")
    drop(df.Quantity <= 0, "removed_non_positive_quantity")
    drop(df.Price <= 0, "removed_zero_price")
    # Keep real products only: codes start with 5 digits (85048, 79323P). Drops POST, DOT, M, BANK CHARGES, gift cards.
    drop(~df.StockCode.str.match(r"^\d{5}"), "removed_non_product_codes")
    drop(df.duplicated(), "removed_exact_duplicates")
    log["clean_rows"] = len(df)

    df["InvoiceDate"] = pd.to_datetime(df.InvoiceDate)
    df["week_start"] = df.InvoiceDate.dt.to_period("W-SUN").dt.start_time
    df = df[(df.week_start >= FIRST_WEEK) & (df.week_start <= LAST_WEEK)]
    df["revenue"] = df.Quantity * df.Price

    weekly = df.groupby(["StockCode", "week_start"], as_index=False).agg(
        units=("Quantity", "sum"), revenue=("revenue", "sum"), orders=("Invoice", "nunique"))

    # Fill weeks with no sales as zero demand
    weeks = pd.date_range(FIRST_WEEK, LAST_WEEK, freq="W-MON")
    full = pd.MultiIndex.from_product([weekly.StockCode.unique(), weeks], names=["StockCode", "week_start"])
    weekly = weekly.set_index(["StockCode", "week_start"]).reindex(full, fill_value=0).reset_index()

    # Select products using training weeks only (no peeking at the holdout)
    train = weekly[weekly.week_start < HOLDOUT_START]
    stats = train.groupby("StockCode").agg(train_revenue=("revenue", "sum"),
                                           active_share=("units", lambda s: (s > 0).mean()))
    eligible = stats[stats.active_share >= MIN_ACTIVE_SHARE]
    chosen = eligible.nlargest(N_PRODUCTS, "train_revenue").index
    weekly = weekly[weekly.StockCode.isin(chosen)]

    desc = (df[df.StockCode.isin(chosen)].groupby("StockCode").Description
            .agg(lambda s: s.mode().iat[0] if not s.mode().empty else ""))
    avg_price = df[df.StockCode.isin(chosen)].groupby("StockCode").Price.median()
    weekly = weekly.merge(desc.rename("description"), on="StockCode").merge(
        avg_price.rename("median_price"), on="StockCode")
    weekly = weekly.rename(columns={"StockCode": "sku"})[
        ["sku", "description", "week_start", "units", "revenue", "orders", "median_price"]]
    weekly.to_csv(DATA / "retail_weekly.csv.gz", index=False, compression="gzip")

    log.update({
        "weeks": len(weeks), "first_week": str(FIRST_WEEK.date()), "last_week": str(LAST_WEEK.date()),
        "products_with_sales": int(stats.shape[0]),
        "products_meeting_80pct_active": int(eligible.shape[0]),
        "products_selected": int(len(chosen)),
        "selected_share_of_train_revenue_pct": round(
            100 * stats.loc[chosen, "train_revenue"].sum() / stats.train_revenue.sum(), 1),
    })
    (OUT / "cleaning_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
