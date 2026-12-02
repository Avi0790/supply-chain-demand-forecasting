-- Category-level weekly demand with year-over-year change (LAG 52) and 4-week moving average.
WITH cat_week AS (
    SELECT m.category, s.week_start, SUM(s.units_sold) AS units
    FROM weekly_sales s JOIN sku_master m USING (sku)
    GROUP BY ALL
)
SELECT category, week_start, units,
       ROUND(AVG(units) OVER (PARTITION BY category ORDER BY week_start ROWS BETWEEN 3 PRECEDING AND CURRENT ROW), 0) AS units_ma4,
       ROUND(100.0 * (units - LAG(units, 52) OVER (PARTITION BY category ORDER BY week_start))
             / NULLIF(LAG(units, 52) OVER (PARTITION BY category ORDER BY week_start), 0), 1) AS yoy_change_pct
FROM cat_week
ORDER BY category, week_start;
