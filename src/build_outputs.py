"""Charts + Excel planning workbook (reorder points as live Excel formulas)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "outputs", ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def charts(res, cat, sales):
    sns.set_theme(style="white")
    c = cat.reset_index().melt(id_vars="category", var_name="model", value_name="MAPE")
    c["model"] = c.model.map({"mape_ma4": "4-week moving avg", "mape_prophet": "Prophet"})
    plt.figure(figsize=(9, 4.5))
    sns.barplot(data=c, y="category", x="MAPE", hue="model", palette=["#9aa5b1", "#2a6fdb"])
    plt.title("Holdout MAPE by category (lower is better)"); plt.xlabel("MAPE (%)"); plt.ylabel("")
    plt.tight_layout(); plt.savefig(FIG / "mape_by_category.png", dpi=150); plt.close()

    # example SKU: highest-volume Outdoor & Garden item
    top = res[res.category == "Outdoor & Garden"].groupby("sku").actual.sum().idxmax()
    hist = sales[sales.sku == top]
    r = res[res.sku == top]
    plt.figure(figsize=(11, 4.5))
    plt.plot(hist.week_start, hist.units_sold, color="#333", lw=1, label="actual")
    plt.plot(r.week_start, r.prophet, color="#2a6fdb", lw=2, label="Prophet")
    plt.plot(r.week_start, r.ma4, color="#d9534f", lw=2, ls="--", label="4-week MA")
    plt.axvline(pd.Timestamp("2026-09-01"), color="grey", ls=":")
    plt.title(f"{top} (Outdoor & Garden): holdout forecast"); plt.ylabel("units / week"); plt.legend()
    plt.tight_layout(); plt.savefig(FIG / "example_sku_forecast.png", dpi=150); plt.close()


def workbook(res, per_sku, cat, summary, profile):
    wb = Workbook()
    hdr = PatternFill("solid", fgColor="1F3864"); white = Font(bold=True, color="FFFFFF")

    ws = wb.active; ws.title = "Summary"
    ws["A1"] = "Demand forecasting backtest: Prophet vs 4-week moving average"; ws["A1"].font = Font(bold=True, size=14)
    labels = {"skus": "SKUs forecast", "holdout_weeks": "Holdout weeks", "mape_ma4_pct": "MAPE, moving average (%)",
              "mape_prophet_pct": "MAPE, Prophet (%)", "mape_relative_reduction_pct": "MAPE reduction (%)",
              "wape_ma4_pct": "WAPE, moving average (%)", "wape_prophet_pct": "WAPE, Prophet (%)",
              "skus_where_prophet_wins_pct": "SKUs where Prophet is more accurate (%)",
              "stockout_rate_ma4_pct": "Stockout rate, moving average (%)", "stockout_rate_prophet_pct": "Stockout rate, Prophet (%)",
              "safety_stock_value_ma4_usd": "Safety stock value, moving average ($)",
              "safety_stock_value_prophet_usd": "Safety stock value, Prophet ($)"}
    for i, (k, lab) in enumerate(labels.items(), start=3):
        ws.cell(i, 1, lab); ws.cell(i, 2, summary[k])
        if k.endswith("usd"): ws.cell(i, 2).number_format = "$#,##0"
    ws.column_dimensions["A"].width = 44; ws.column_dimensions["B"].width = 16

    ws = wb.create_sheet("MAPE by Category")
    ws.append(["Category", "MAPE moving avg (%)", "MAPE Prophet (%)", "Improvement (pts)", "Recommended model"])
    for r, (k, row) in enumerate(cat.iterrows(), start=2):
        ws.append([k, row.mape_ma4, row.mape_prophet, f"=B{r}-C{r}", f'=IF(C{r}<B{r},"Prophet","Moving average")'])

    ws = wb.create_sheet("Reorder Plan")
    ws.append(["SKU", "Category", "ABC", "Warehouse", "Unit cost ($)", "Lead time (wks)",
               "Fcst weekly demand", "Safety stock (units)", "Reorder point (units)", "Safety stock value ($)"])
    k = res.groupby("sku").agg(fcst=("prophet", "mean"), ss=("ss_prophet", "first")).reset_index()
    k = k.merge(profile, on="sku").sort_values(["abc_class", "inventory_value_moved"], ascending=[True, False])
    for r, row in enumerate(k.itertuples(), start=2):
        ws.append([row.sku, row.category, row.abc_class, row.warehouse, row.unit_cost_usd, row.lead_time_weeks,
                   round(row.fcst, 1), round(row.ss, 1), f"=ROUND(G{r}*F{r}+H{r},0)", f"=H{r}*E{r}"])
        ws.cell(r, 10).number_format = "$#,##0"

    ws = wb.create_sheet("SKU Accuracy")
    ws.append(list(per_sku.columns))
    for row in per_sku.round(1).itertuples(index=False):
        ws.append(list(row))

    for s in wb.worksheets[1:]:
        for cell in s[1]:
            cell.fill, cell.font = hdr, white
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        for i in range(1, s.max_column + 1):
            s.column_dimensions[get_column_letter(i)].width = 18
        s.freeze_panes = "A2"
    wb.save(OUT / "demand_forecast_planning.xlsx")


def main():
    res = pd.read_csv(OUT / "holdout_forecasts.csv.gz", parse_dates=["week_start"])
    per_sku = pd.read_csv(OUT / "sku_accuracy.csv")
    cat = pd.read_csv(OUT / "mape_by_category.csv", index_col=0)
    profile = pd.read_csv(OUT / "sku_profile.csv")
    sales = pd.read_csv(ROOT / "data" / "weekly_sales.csv.gz", parse_dates=["week_start"])
    summary = json.loads((OUT / "summary.json").read_text())
    charts(res, cat, sales)
    workbook(res, per_sku, cat, summary, profile)
    print("built")


if __name__ == "__main__":
    main()
