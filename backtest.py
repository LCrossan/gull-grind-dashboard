"""Compare forecasts with recorded sales on complete store-weeks."""
from model import read, predict
import pandas as pd


def evaluate(year):
    sales = read("daily_sales")
    past = sales[sales.date.dt.year < year]
    actual = sales[sales.date.dt.year == year].reset_index(drop=True)
    actual = actual[actual.store_id.isin(past.store_id)].reset_index(drop=True)
    calendar = actual[read("calendar_2026").columns]
    for method in ["original", "adaptive"]:
        plan, _ = predict(past, calendar.copy(), method=method)
        actual["estimate"] = plan.forecast_total_sales
        actual["missing"] = actual.total_sales.isna()
        weeks = actual.groupby(["store_id", actual.date.dt.to_period("W-SUN")])
        sums = weeks[["total_sales","estimate","missing"]].sum()
        valid = sums[(sums.total_sales > 0) & (sums.missing == 0)]
        error = 100 * (valid.estimate / valid.total_sales - 1).abs()
        print(year, method, len(error), round(error.mean(),2), error.groupby(level=0).mean().round(2).to_dict())


if __name__ == "__main__":
    evaluate(2024)
    evaluate(2025)
