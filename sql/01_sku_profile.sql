-- SKU profile: ABC class by revenue share (running SUM window) and demand variability (CV).
WITH train AS (
    SELECT * FROM weekly_sales WHERE week_start < DATE '2026-09-01'
),
sku_stats AS (
    SELECT s.sku, m.category, m.warehouse, m.unit_cost_usd, m.lead_time_weeks,
           AVG(units_sold)                          AS avg_weekly_units,
           STDDEV_SAMP(units_sold)                  AS sd_weekly_units,
           SUM(units_sold * m.unit_cost_usd)        AS inventory_value_moved
    FROM train s JOIN sku_master m USING (sku)
    GROUP BY ALL
),
ranked AS (
    SELECT *,
           SUM(inventory_value_moved) OVER (ORDER BY inventory_value_moved DESC
                                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
             / SUM(inventory_value_moved) OVER ()   AS cum_value_share
    FROM sku_stats
)
SELECT sku, category, warehouse, unit_cost_usd, lead_time_weeks,
       ROUND(avg_weekly_units, 1)                     AS avg_weekly_units,
       ROUND(sd_weekly_units / NULLIF(avg_weekly_units, 0), 3) AS demand_cv,
       ROUND(inventory_value_moved, 0)               AS inventory_value_moved,
       CASE WHEN cum_value_share <= 0.80 THEN 'A'
            WHEN cum_value_share <= 0.95 THEN 'B' ELSE 'C' END AS abc_class
FROM ranked
ORDER BY inventory_value_moved DESC;
