# Supply Chain Inventory & Demand Forecasting Model

**Tools:** Python (Prophet, pandas) · SQL (DuckDB) · Excel

A distributor stocks 2,500 SKUs across four warehouses and plans replenishment from a 4-week moving average.
This project backtests a Prophet forecast against that baseline for every SKU, then turns the forecasts into safety
stock and reorder points in an Excel planning workbook.

> **Data note:** the dataset is synthetic. `src/generate_data.py` simulates 152 weeks (Jan 2024 – Nov 2026) of demand
> per SKU with trend, category seasonality, holiday peaks, planned promotions and noise. It is seeded, so every number
> below can be reproduced.

## Method

1. **SQL profiling** (`sql/01_sku_profile.sql`): ABC classification with a running-sum window, demand
   variability (CV) per SKU. `sql/02_category_weekly.sql`: category trends with `LAG(…, 52)` YoY and moving averages.
2. **Backtest**: train on Jan 2024 – Aug 2026, forecast the last 12 weeks (Sep – Nov 2026).
   - Baseline: 4-week moving average.
   - Prophet: multiplicative yearly seasonality plus planned promotions as a regressor.
     2,500 models fit in parallel (~90 seconds on 2 cores).
3. **Inventory**: safety stock = 1.65 × forecast error SD × √lead time (95% service level).
   Stockout = lead-time demand exceeding forecast + safety stock.

## Results (12-week holdout, 2,500 SKUs)

| Metric | 4-week moving avg | Prophet |
|---|---|---|
| MAPE (mean per SKU) | 54.9% | **41.5%** (24% lower) |
| WAPE | 42.0% | **32.3%** |
| Stockout rate (lead-time windows) | 18.5% | **15.5%** |
| Safety stock value | $9.21M | **$6.99M** |

- Prophet was more accurate on 62.8% of SKUs, with the biggest gains on strongly seasonal categories:
  Outdoor & Garden (97% → 45% MAPE) and Heating & Cooling (83% → 42%).
- On flat-demand categories (Cleaning, Kitchen, Electronics) the moving average is as good or slightly better.
  The workbook's *MAPE by Category* sheet picks the better model per category.
- A-class SKUs (80% of inventory value) improved from 52.2% to 38.4% MAPE.

![MAPE by category](outputs/figures/mape_by_category.png)
![Example SKU](outputs/figures/example_sku_forecast.png)

## What I'd recommend

1. **Use Prophet for seasonal categories and keep the moving average for flat ones.** Prophet cut forecast error
   in half for Outdoor & Garden and Heating & Cooling, but did no better than a moving average for Cleaning, Kitchen
   and Electronics. The workbook already picks the better model per category.
2. **Start with A-class items.** They hold 80% of inventory value, and error dropped from 52.2% to 38.4% MAPE on them.
3. **Recalculate safety stock from the new forecast.** Lower error means less buffer is needed: about $2.2M less
   safety stock ($9.21M to $6.99M) while stockouts also fell from 18.5% to 15.5% of lead-time windows.
4. **Re-run the backtest every quarter.** 41.5% MAPE is still high, so check which items keep missing and look at
   adding promotions and price changes as inputs.

## Excel planning workbook

`outputs/demand_forecast_planning.xlsx`
- **Summary**: backtest KPIs
- **MAPE by Category**: improvement and recommended model (live formulas)
- **Reorder Plan**: per-SKU forecast demand, safety stock, reorder point `=demand × lead time + safety stock`
- **SKU Accuracy**: MAPE per SKU for both models

## Project structure

```
data/            sku_master.csv, weekly_sales.csv.gz (380K SKU-weeks)
sql/             SKU profile / ABC (window functions), category weekly trends
src/
  generate_data.py   synthetic demand generator (seeded)
  forecast.py        Prophet vs moving-average backtest, safety stock, stockout check
  build_outputs.py   charts + Excel workbook
outputs/         forecasts, accuracy tables, summary.json, workbook, figures
```

## Run it

```bash
pip install -r requirements.txt
python src/forecast.py
python src/build_outputs.py
```
