# Supply Chain Inventory & Demand Forecasting Model

![tests](https://github.com/Avi0790/supply-chain-demand-forecasting/actions/workflows/tests.yml/badge.svg)

**Tools:** Python (Prophet, pandas) · SQL (DuckDB) · Excel

A distributor stocks 2,500 SKUs across four warehouses and plans replenishment from a 4-week moving average.
This project backtests a Prophet forecast against that baseline for every SKU, then turns the forecasts into safety
stock and reorder points in an Excel planning workbook.

> **Data note:** the dataset is synthetic. `src/generate_data.py` simulates 152 weeks (Jan 2024 – Nov 2026) of demand
> per SKU with trend, category seasonality, holiday peaks, planned promotions and noise. It is seeded, so every number
> below can be reproduced. To test the method on real sales, the same comparison is also run on the public
> **Online Retail II** dataset; see [Real-data check](#real-data-check-online-retail-ii).

## Method

1. **SQL profiling** (`sql/01_sku_profile.sql`): ABC classification with a running-sum window, demand
   variability (CV) per SKU. `sql/02_category_weekly.sql`: category trends with `LAG(…, 52)` YoY and moving averages.
2. **Backtest**: train on Jan 2024 – Aug 2026, forecast the last 12 weeks (Sep – Nov 2026).
   - Baseline: 4-week moving average.
   - Prophet: multiplicative yearly seasonality plus planned promotions as a regressor.
     2,500 models fit in parallel (~90 seconds on 2 cores).
3. **Inventory**: safety stock = 1.65 × forecast error SD × √lead time (95% service level).
   Stockout = lead-time demand exceeding forecast + safety stock.
4. **Safety stock check** (`src/calibrate_safety_stock.py`): measure the multiplier on 12 earlier weeks instead of
   assuming 1.65, then score it once on the holdout.

## Results (12-week holdout, 2,500 SKUs)

| Metric | 4-week moving avg | Prophet |
|---|---|---|
| MAPE (mean per SKU) | 54.9% | **41.5%** (24% lower) |
| WAPE | 42.0% | **32.3%** |
| Stockout rate (lead-time windows) | 18.5% | **15.5%** |
| Safety stock value | $9.21M | **$6.99M** |

### The 1.65 formula misses its own target

A 95% service level should mean about 5% stockouts, and neither method gets close with 1.65 (18.5% and 15.5% above).
The formula assumes errors on new weeks are no bigger than errors on weeks the model was fitted to, and they are.
So I measured the multiplier on the 12 weeks before the holdout and tested it on the holdout:

| Same 95% target | 4-week moving avg | Prophet |
|---|---|---|
| Measured multiplier (instead of 1.65) | 2.77 | 2.70 |
| Stockout rate on the holdout | 8.3% | **6.7%** |
| Safety stock value | $15.47M | **$11.46M** |

It still falls a little short of 5%. One likely reason is that the validation weeks are in summer and the holdout runs
into the holiday season. At the same target, Prophet needs about $4.0M less safety stock than the moving average and has fewer stockouts.

### Accuracy by category

- Prophet was more accurate on 62.8% of SKUs, with the biggest gains on strongly seasonal categories:
  Outdoor & Garden (97% → 45% MAPE) and Heating & Cooling (83% → 42%).
- On flat-demand categories (Cleaning, Kitchen, Electronics) the moving average is as good or slightly better.
  The workbook's *MAPE by Category* sheet picks the better model per category.
- A-class SKUs (80% of inventory value) improved from 52.2% to 38.4% MAPE.

![MAPE by category](outputs/figures/mape_by_category.png)
![Example SKU](outputs/figures/example_sku_forecast.png)

## Real-data check (Online Retail II)

Synthetic data is built to have clean seasonality, so I reran the comparison on real transactions:
the [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) dataset (UCI, CC BY 4.0),
which covers about 1.07M invoice lines from a UK online gift wholesaler, Dec 2009 – Dec 2011.

**Cleaning** (`src/real_data/prepare_retail.py`, counts in `outputs/real/cleaning_log.json`): removed 19,494
cancellations, 3,457 non-positive quantities, 2,750 zero-price lines, 4,793 non-product codes (postage, fees, manual
adjustments) and 33,663 exact duplicates, leaving 1.0M lines. I rolled sales up to weekly units and kept the 500
highest-revenue products that sold in at least 80% of training weeks (52.5% of training revenue). Products were chosen
using training weeks only.

**Backtest** (`src/real_data/backtest_retail.py`): train on 92 weeks, forecast the last 12 full weeks
(12 Sep – 28 Nov 2011, the run-up to Christmas). Large one-off wholesale orders are capped in training data only.

| WAPE, 12-week holdout | 4-week moving avg | Same week last year | Prophet |
|---|---|---|---|
| Per product (500 products) | **63.5%** | 91.6% | 70.5% |
| Total weekly units (all 500 summed) | 23.4% | 32.0% | **19.6%** |
| Bias on total (forecast vs actual) | -23.4% | +32.0% | +11.4% |

What the real data shows, and how it differs from the synthetic result:

- **For each product on its own, the simple moving average was more accurate.** Weekly sales per product are lumpy
  (a few large trade orders), and Prophet chases that noise. The moving average was the best of the three models for
  69.5% of products.
- **For total demand, Prophet was more accurate.** It picked up the pre-Christmas ramp. The moving average stayed
  flat and under-forecast the holdout by 23%.
- **Forecasting the total first and then splitting it across products** by recent share gave 77% per-product WAPE,
  worse than both, so I did not use it.
- **Limitations:** there are only 92 training weeks, so Prophet sees fewer than two Christmas seasons, and there are no
  promotion or price-change inputs.

![Real data holdout](outputs/real/figures/retail_holdout_total.png)
![Real data error by model](outputs/real/figures/retail_wape_by_model.png)

## What I'd recommend

1. **Use Prophet where it earns its place, not everywhere.** In the synthetic data it cut error in half for strongly
   seasonal categories (Outdoor & Garden, Heating & Cooling) but not for flat ones. On the real retail data it was
   better for total demand but worse product by product. So use Prophet for category and total-level planning
   (purchasing budgets, warehouse and staffing capacity), keep the moving average for item-level reorders, and let the
   backtest pick per category. The workbook already does that per category.
2. **Start with A-class items.** They hold 80% of inventory value, and error dropped from 52.2% to 38.4% MAPE on them.
3. **Set safety stock from measured errors, not the textbook 1.65.** With 1.65, stock looks cheap ($6.99M) but 15.5% of
   lead-time windows run out. The measured multiplier costs $11.46M and cuts that to 6.7%. Use it before quoting any
   saving; the fair comparison is $4.0M less than the moving average at the same target.
4. **Re-run the backtest every quarter.** Error is still high (41.5% MAPE on synthetic data, 63.5% WAPE per product
   on real data). Check which items keep missing, and add promotions and price changes as inputs.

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
  real_data/         Online Retail II cleaning + backtest
data/real/       retail_weekly.csv.gz (cleaned weekly units, 500 real products)
outputs/         forecasts, accuracy tables, summary.json, workbook, figures
outputs/real/    real-data backtest results and figures
```

## Run it

```bash
pip install -r requirements.txt
python src/forecast.py
python src/build_outputs.py
python src/calibrate_safety_stock.py

pip install -r requirements-dev.txt && python -m pytest

# Real-data check (download online_retail_II.csv from the UCI link above first)
python src/real_data/prepare_retail.py path/to/online_retail_II.csv   # optional: cleaned data is committed
python src/real_data/backtest_retail.py
```
