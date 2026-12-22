"""Run python model.py from the project root to regenerate the baseline."""
# Import libraries for data manipulation and OLS regression
import numpy as np
import pandas as pd
import statsmodels.formula.api as sm

# Load CSV files and identify days without holidays or events
def read(name):
    frame = pd.read_csv(f"data/gull_grind_{name}.csv", parse_dates=["date"])
    return frame.fillna({"holiday": "No holiday", "event": "No festival"})

# Load historical sales and the 2026 calendar to generate forecasts
def forecast(summer_change=0):
    return predict(read("daily_sales"), read("calendar_2026"), summer_change)

# Estimate daily sales using historical data and future calendar information
def predict(history, future, summer_change=0, method="adaptive"):
    last = history.date.dt.year.max()
    # One regional observation per date avoids overweighting days with more stores.
    weather = history.drop_duplicates("date")
        # Calculate the historical average temperature for each calendar date
    normal = weather.groupby(weather.date.dt.strftime("%m-%d")).temp_high_c.mean()
    future["temp_high_c"] = future.date.dt.strftime("%m-%d").map(normal)
        # Apply temperature adjustments to June, July and August only
    future.loc[future.date.dt.month.between(6, 8), "temp_high_c"] += summer_change
        # Calculate the historical frequency of each weather condition by month
    mix = pd.crosstab(weather.date.dt.month, weather.weather, normalize="index")
        # Initialize forecasts at zero so closed days remain at zero
    future["forecast_total_sales"] = 0.0
    scores = []
        # Estimate a separate regression for each store
    for store, days in future[future.open == 1].groupby("store_name"):
        past = history[(history.store_name == store) & (history.open == 1)]
                # Remove observations with missing sales or temperature values
        past = past.dropna(subset=["temp_high_c", "total_sales"])
                # Use the two most recent years to reflect current business conditions
        if method == "adaptive":
            past = past[past.date.dt.year >= last - 1]
        # Share tourist seasonality for the newer Falls store.
        use_peer = method == "adaptive" and days.store_id.iloc[0] == "S05" and past.date.dt.month.nunique() < 12
        if use_peer:
            peer = history[(history.store_id == "S03") & (history.open == 1)]
            past = pd.concat([past, peer.dropna(subset=["temp_high_c", "total_sales"])])
        # Create the same calendar and temperature inputs for training and prediction.
        past = past.copy()
        plan = days.copy()
        for frame in [past, plan]:
            frame["month"] = frame.date.dt.month
            frame["weekday"] = frame.date.dt.weekday
            frame["year"] = frame.date.dt.year.clip(upper=last)
            frame["warmth"] = (frame.temp_high_c - 15).clip(lower=0)

        # C() gives each category its own effect. Use a familiar category for unseen labels.
        for column in ["month", "weekday", "holiday", "event", "brock_session"]:
            unseen = ~plan[column].isin(past[column])
            plan.loc[unseen, column] = past[column].mode().iloc[0]

        # Use log sales to model proportional changes in daily revenue
        formula = ("np.log(total_sales) ~ temp_high_c + warmth + promo + C(month)"
                   " + C(weekday) + C(year) + C(holiday) + C(event)"
                   " + C(brock_session) + C(weather)")
        if use_peer:
            formula += " + C(store_id)"
                # Estimate the regression using ordinary least squares
        model = sm.ols(formula, data=past).fit()

        # Convert log sales back to dollars and match the observed average.
        fitted = np.exp(model.fittedvalues)
        correction = past.total_sales.mean() / fitted.mean()
        error = past.total_sales - fitted * correction
                # Calculate R-squared to evaluate model fit in dollar terms
        r2 = 1 - (error**2).sum() / ((past.total_sales - past.total_sales.mean())**2).sum()
        scores.append({"Store": store, "Training days": len(past), "Sales R²": round(r2, 3)})

        # Weight each weather scenario by its historical share of that month.
        estimate = pd.Series(0.0, index=plan.index)
        for condition in mix.columns:
            plan["weather"] = condition if condition in past.weather.values else past.weather.mode().iloc[0]
            prediction = np.exp(model.predict(plan))
            estimate += prediction * plan.month.map(mix[condition])

        # Apply the planned price increase once. Cap traffic growth at +/-5%.
        price = np.where(days.date >= "2026-04-01", 1.03, 1)
        if method == "adaptive":
                        # Estimate customer growth using average daily customer counts
            traffic = past.groupby(past.date.dt.year).customers.mean()
            if len(traffic) >= 2 and days.store_id.iloc[0] != "S05":
                estimate *= np.clip(traffic.iloc[-1] / traffic.iloc[-2], .95, 1.05)
        future.loc[days.index, "forecast_total_sales"] = (estimate * correction * price).round(2)
    return future, pd.DataFrame(scores)

# Format the forecast using the three required submission columns
def export(frame):
    return frame[["date", "store_id", "forecast_total_sales"]].to_csv(
        index=False, float_format="%.2f")

# Generate and save the default forecast when this file is run directly
if __name__ == "__main__":
    result, fit = forecast()
    assert len(result) == 1825 and result.forecast_total_sales.notna().all()
    print(fit)
    with open("forecast_2026.csv", "w") as output:
        output.write(export(result))
