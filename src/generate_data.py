"""Generate synthetic weekly demand for 2,500 SKUs across 4 warehouses (Jan 2024 - Nov 2026).

Each SKU has a base level, trend, yearly seasonality (strength varies by category), holiday bumps,
promotions and noise. Seeded for reproducibility.
"""
from pathlib import Path
import numpy as np
import pandas as pd

RNG = np.random.default_rng(2026)
OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(exist_ok=True)
N_SKU = 2500
WEEKS = pd.date_range("2024-01-01", "2026-11-23", freq="W-MON")
CATS = {  # category: (seasonal amplitude, peak week-of-year)
    "Outdoor & Garden": (0.45, 22), "Heating & Cooling": (0.55, 30), "Holiday Decor": (0.80, 48),
    "Office Supplies": (0.20, 34), "Kitchen": (0.15, 47), "Cleaning": (0.08, 10), "Electronics": (0.30, 47),
}
WAREHOUSES = ["Memphis, TN", "Dallas, TX", "Columbus, OH", "Reno, NV"]


def main():
    cats = RNG.choice(list(CATS), N_SKU)
    skus = pd.DataFrame({
        "sku": [f"SKU-{i:05d}" for i in range(1, N_SKU + 1)],
        "category": cats,
        "warehouse": RNG.choice(WAREHOUSES, N_SKU),
        "unit_cost_usd": np.round(RNG.lognormal(3, 0.8, N_SKU), 2),
        "lead_time_weeks": RNG.choice([1, 2, 3, 4], N_SKU, p=[0.2, 0.4, 0.3, 0.1]),
    })
    woy = WEEKS.isocalendar().week.to_numpy().astype(float)
    t = np.arange(len(WEEKS))
    rows = []
    for _, s in skus.iterrows():
        amp, peak = CATS[s.category]
        amp = min(amp * RNG.uniform(0.6, 1.4), 0.9)
        base = RNG.lognormal(4.2, 0.9)
        trend = RNG.normal(0.0015, 0.003)
        season = np.clip(1 + amp * np.cos(2 * np.pi * (woy - peak) / 52), 0.1, None)
        holiday = 1 + 0.25 * ((woy >= 47) & (woy <= 51)) * (s.category in ("Electronics", "Kitchen", "Holiday Decor"))
        promo = np.where(RNG.random(len(WEEKS)) < 0.06, RNG.uniform(1.2, 1.7), 1.0)
        mean = base * (1 + trend) ** t * season * holiday * promo
        units = RNG.negative_binomial(8, 8 / (8 + mean))
        rows.append(pd.DataFrame({"sku": s.sku, "week_start": WEEKS, "units_sold": units,
                                  "on_promo": (promo > 1).astype(int)}))
    sales = pd.concat(rows, ignore_index=True)
    skus.to_csv(OUT / "sku_master.csv", index=False)
    sales.to_csv(OUT / "weekly_sales.csv.gz", index=False, compression="gzip")
    print(f"skus={len(skus):,} weekly_rows={len(sales):,}")


if __name__ == "__main__":
    main()
