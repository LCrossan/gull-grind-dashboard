"""Run python model.py from the project root to regenerate the baseline."""
import numpy as np
import pandas as pd
import statsmodels.api as sm


def read(name):
    frame = pd.read_csv(f"data/gull_grind_{name}.csv", parse_dates=["date"])
    return frame.fillna({"holiday": "No holiday", "event": "No festival"})


def forecast(summer_change=0):
    return predict(read("daily_sales"), read("calendar_2026"), summer_change)


def predict(history, future, summer_change=0, method="adaptive"):
    last = history.date.dt.year.max()
    # One regional observation per date avoids overweighting days with more stores.
    weather = history.drop_duplicates("date")
    normal = weather.groupby(weather.date.dt.strftime("%m-%d")).temp_high_c.mean()
    future["temp_high_c"] = future.date.dt.strftime("%m-%d").map(normal)
    future.loc[future.date.dt.month.between(6, 8), "temp_high_c"] += summer_change
    mix = pd.crosstab(weather.date.dt.month, weather.weather, normalize="index")
    future["forecast_total_sales"] = 0.0
    scores = []
    for store, days in future[future.open == 1].groupby("store_name"):
        past = history[(history.store_name == store) & (history.open == 1)]
        past = past.dropna(subset=["temp_high_c", "total_sales"])
        if method == "adaptive":
            past = past[past.date.dt.year >= last - 1]
        # Share tourist seasonality for the newer Falls store.
        use_peer = method == "adaptive" and days.store_id.iloc[0] == "S05" and past.date.dt.month.nunique() < 12
        if use_peer:
            peer = history[(history.store_id == "S03") & (history.open == 1)]
            past = pd.concat([past, peer.dropna(subset=["temp_high_c", "total_sales"])])
        # Build matching indicator columns. Hold the annual level at the last observed year.
        both = pd.concat([past, days], ignore_index=True)
        temp = both.temp_high_c
        features = pd.DataFrame(dict(
            month=both.date.dt.month, weekday=both.date.dt.weekday,
            year=both.date.dt.year.clip(upper=last), holiday=both.holiday,
            festival=both.event, session=both.brock_session))
        x = pd.get_dummies(features, columns=list(features), dtype=float)
        if use_peer:
            x["Falls"] = (both.store_id == "S05").astype(float) * 5
        x["promo"] = both.promo
        x["temperature"] = temp / 10
        x["warmth"] = (temp - 15).clip(lower=0) / 10
        for condition in mix.columns:
            x[condition] = (both.weather == condition).astype(float)
        # A small ridge penalty stabilizes estimates for rare holidays.
        n = len(past)
        train = x.iloc[:n]
        y = np.log(past.total_sales.to_numpy())
        model = sm.OLS(y, sm.add_constant(train, has_constant="add"))
        penalty = np.full(x.shape[1] + 1, 3 / n)
        penalty[0] = 0
        weights = model.fit_regularized(alpha=penalty, L1_wt=0).params
        fitted = np.exp(model.predict(weights))
        correction = past.total_sales.mean() / fitted.mean()
        error = past.total_sales - fitted * correction
        r2 = 1 - (error**2).sum() / ((past.total_sales - past.total_sales.mean())**2).sum()
        scores.append({"Store": store, "Training days": n, "Sales R²": round(r2, 3)})
        # Average dollar predictions across the historical monthly weather mix.
        plan = x.iloc[n:].copy()
        estimate = np.zeros(len(days))
        for condition in mix.columns:
            plan[condition] = 1
            prediction = np.exp(weights[0] + plan.to_numpy() @ weights[1:])
            estimate += prediction * days.date.dt.month.map(mix[condition]).to_numpy()
            plan[condition] = 0
        price = np.where(days.date >= "2026-04-01", 1.03, 1)
        if method == "adaptive":
            traffic = past.groupby(past.date.dt.year).customers.mean()
            if len(traffic) >= 2 and days.store_id.iloc[0] != "S05":
                estimate *= np.clip(traffic.iloc[-1] / traffic.iloc[-2], .95, 1.05)
        future.loc[days.index, "forecast_total_sales"] = (estimate * correction * price).round(2)
    return future, pd.DataFrame(scores)


def export(frame):
    return frame[["date", "store_id", "forecast_total_sales"]].to_csv(
        index=False, float_format="%.2f")


if __name__ == "__main__":
    result, fit = forecast()
    assert len(result) == 1825 and result.forecast_total_sales.notna().all()
    print(fit)
    with open("forecast_2026.csv", "w") as output:
        output.write(export(result))
