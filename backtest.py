"""Compare forecasts with recorded sales on complete store-weeks."""
from model import read, predict
import pandas as pd

# Test forecast accuracy using a year of historical sales
def evaluate(year):
    sales = read("daily_sales")
        # Use only data available before the year being predicted
    past = sales[sales.date.dt.year < year]
        # Separate actual sales for comparison with predicted sales
    actual = sales[sales.date.dt.year == year].reset_index(drop=True)
    actual = actual[actual.store_id.isin(past.store_id)].reset_index(drop=True)
    calendar = actual[read("calendar_2026").columns]
        # Compare the baseline model with the revised forecasting model
    for method in ["original", "adaptive"]:
        plan, _ = predict(past, calendar.copy(), method=method)
        actual["estimate"] = plan.forecast_total_sales
        actual["missing"] = actual.total_sales.isna()
                # Group actual and forecasted sales by store and week
        weeks = actual.groupby(["store_id", actual.date.dt.to_period("W-SUN")])
        sums = weeks[["total_sales","estimate","missing"]].sum()
                # Exclude weeks with missing sales or zero revenue
        valid = sums[(sums.total_sales > 0) & (sums.missing == 0)]
                # Calculate absolute percentage error using the project's grading formula
        error = 100 * (valid.estimate / valid.total_sales - 1).abs()
        print(year, method, len(error), round(error.mean(),2), error.groupby(level=0).mean().round(2).to_dict())

# Evaluate forecast performance for 2024 and 2025
if __name__ == "__main__":
    evaluate(2024)
    evaluate(2025)
