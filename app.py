# Import libraries for data analysis and visualization
import pandas as pd
import plotly.express as px
import streamlit as st
# Import functions used to load data and generate forecasts
from model import read, forecast, export

# Set up the dashboard layout and sidebar navigation
st.set_page_config(page_title="Gull & Grind", layout="wide")
st.sidebar.title("Gull & Grind")
st.sidebar.caption("CAFÉ & CREAMERY  /  NIAGARA")
page = st.sidebar.radio("Workspace", ["Overview", "Trends", "Patterns", "Weather",
                                      "Efficiency", "2026 forecast", "About the data"])
st.title(page)
# Load historical sales data and store information
history = read("daily_sales")
stores = pd.read_csv("data/gull_grind_stores.csv")
names = stores.store_name.tolist()
# Assign a consistent colour to each store across charts
palette = dict(zip(names, ["#00766F", "#DA712B", "#5065B1", "#AB426A", "#887022"]))
# Match dashboard measures with their corresponding dataset columns
measures = {"Total sales": "total_sales", "Customers": "customers",
            "Coffee sales": "coffee_sales", "Ice cream sales": "ice_cream_sales",
            "Food sales": "food_sales"}
week = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()

# Create a reusable function for displaying interactive charts
def chart(data, kind, x, y, title, xlabel, ylabel, caption, color="store_name", **options):
    labels = {"store_name": "Store", color: color, x: xlabel, y: ylabel}
    labels["store_name"] = "Store"
    fig = kind(data, x=x, y=y, color=color, labels=labels, title=title,
               color_discrete_map=palette, **options)
    fig.update_layout(legend=dict(orientation="h", y=-0.32), height=490)
    st.plotly_chart(fig, width="stretch")
    st.caption(caption)

# Avoid division by zero when calculating ratios
def ratio(a, b):
    return a / b if b > 0 else None

# Calculate total sales, customers and operating efficiency measures
def metrics(frame):
    complete = frame.dropna(subset=["customers", "total_sales"])
    sales = complete.total_sales.sum(min_count=1)
    customers = complete.customers.sum(min_count=1)
    return [sales, customers, ratio(sales, customers), ratio(customers, complete.staff_hours.sum())]

# Save forecast results to avoid repeating calculations
@st.cache_data
def predict(change):
    return forecast(change)

# Generate the 2026 forecast and allow users to adjust summer temperatures
def planner():
    change = st.slider("June–August change in daily high (°C)", -5, 5, 0)
    st.caption("Zero uses the 2022–25 average high for each calendar date and typical monthly weather frequencies.")
    plan, scores = predict(change)
    base, _ = predict(0)
    selected = plan[plan.store_name.isin(chosen)]
    total = selected.forecast_total_sales.sum()
    normal = base[base.store_name.isin(chosen)].forecast_total_sales.sum()
    recorded = history.loc[history.store_name.isin(chosen) & (history.date.dt.year == 2025), "total_sales"].sum()
    left, middle, right = st.columns(3)
    left.metric("2025 recorded", f"${recorded:,.0f}")
    right.metric("Change vs 2025", f"{total / recorded - 1:+.1%}")
    middle.metric("Selected stores · 2026 sales", f"${total:,.0f}", f"${total-normal:,.0f} vs typical")
    interval = st.radio("Compare totals", ["Monthly", "Weekly"], horizontal=True)
    old = history[history.store_name.isin(chosen) & (history.date.dt.year == 2025)]
    rows = []
    for frame, column, label in [(old, "total_sales", "2025 actual"), (selected, "forecast_total_sales", "2026 plan")]:
        # Number weeks from the partial week containing January 1.
        period = frame.date.dt.month
        if interval == "Weekly":
            period = (frame.date.dt.day_of_year - 1 + frame.date.iloc[0].weekday()) // 7 + 1
        sums = frame.groupby([period.rename("Period"), "store_name"])[column].sum(min_count=1)
        rows.append(sums.rename(label))
    table = pd.concat(rows, axis=1).reset_index()
    axis = "Month (1 = January)" if interval == "Monthly" else "Week (Monday–Sunday)"
    chart(table.melt(["Period", "store_name"], var_name="Series"), px.line, "Period", "value",
          "Sales by store · actual and planned", axis, "Sales (CAD)",
          "Compare solid actuals with dashed forecasts of the same colour. First and last weeks include only days inside each year.",
          line_dash="Series", markers=True)
    st.caption("2025 totals exclude three missing store-days. No history appears before a store opened.")
    st.dataframe(table.rename(columns={"store_name": "Store", "Period": axis}).round(2), hide_index=True)
    st.download_button("Download typical forecast · all five stores", export(base), "forecast_2026.csv", "text/csv")
    st.subheader("How well does the model fit?")
    st.dataframe(scores[scores.Store.isin(chosen)], hide_index=True)
    st.write("An R² of 0.90 means the model explains 90% of historical daily sales variation on the open days used for fitting. Future error can differ.")
    st.write("Each shop has its own regression for calendar patterns, promotions and weather. We adjust the 2025 level for customer traffic growth capped at ±5% (flat for Niagara Falls), then multiply by 1.03 once from April 1, assuming unchanged purchasing behaviour. Closed days earn zero.")

# Explain the dataset and how missing values and closures are handled
if page == "About the data":
    st.write("The course simulation covers 6,438 store-days in 2022–25. Of these, 1,111 were closed. Those zeros count in totals and are excluded from open-day averages and model fitting.")
    st.write("Port Dalhousie closes November–March. Niagara Falls opened May 17, 2024. Earlier Falls dates have no records.")
    st.write("Eight rows lack customers, total sales and all three product sales. Totals show known amounts only. Ratios omit the corresponding staff hours. The 30 missing high temperatures are skipped for temperature analysis, training and climate averages.")
    st.write("Blank holidays and events mean ordinary days. All money is Canadian dollars. Forecasts use the supplied 2026 schedule.")
    st.stop()

# Allow users to select one or more stores
chosen = st.sidebar.multiselect("Stores", names, default=names)
if not chosen:
    st.info("Select at least one store in the sidebar.")
    st.stop()
if page == "2026 forecast":
    planner()
    st.stop()
# Allow users to select a historical date range
dates = st.sidebar.date_input("History range", (pd.Timestamp("2025-01-01").date(), history.date.max().date()),
                              min_value=history.date.min().date(), max_value=history.date.max().date())
if len(dates) != 2:
    st.info("Choose an end date.")
    st.stop()
start, end = map(pd.Timestamp, dates)
history = history[history.store_name.isin(chosen)]
# Filter sales data by the selected dates and stores
current = history[history.date.between(start, end)].copy()
# Exclude closed days when calculating daily averages
opened = current[current.open == 1].copy()
if current.empty:
    st.info("No records for these stores and dates.")
    st.stop()
if current.total_sales.isna().any():
    st.warning(f"{current.total_sales.isna().sum()} store-days lack sales and customer counts. Totals are partial.")
if page in ["Trends", "Patterns", "Weather", "Efficiency"]:
    label = st.sidebar.selectbox("Measure", list(measures))
    field = measures[label]
    unit = label + (" (people)" if field == "customers" else " (CAD)")
if page not in ["Overview", "Trends"] and opened.total_sales.count() == 0:
    st.info("No open days with recorded sales. Try a longer range.")
    st.stop()

# Compare current performance with the same period last year
if page == "Overview":
    previous = history[history.date.between(start - pd.DateOffset(years=1), end - pd.DateOffset(years=1))]
    titles = ["Sales", "Customers", "Sales / customer", "Customers / staff hour"]
    new, old = metrics(current), metrics(previous)
    for i, col in enumerate(st.columns(4)):
        value = ["${:,.0f}", "{:,.0f}", "${:.2f}", "{:.2f}"][i].format(new[i]) if pd.notna(new[i]) else "—"
        delta = f"{new[i]/old[i]-1:+.1%}" if pd.notna(new[i]) and pd.notna(old[i]) and old[i] else None
        col.metric(titles[i], value, delta)
    st.caption("Changes compare available records with the same dates one year earlier. Missing or zero baselines have no percentage. Store openings can affect comparisons.")
    st.subheader("Niagara locations")
        # Display selected store locations using latitude and longitude
    st.map(stores[stores.store_name.isin(current.store_name)], latitude="latitude", longitude="longitude", zoom=9)
    st.caption("Each marker shows a selected location with records during the period.")
    summary = current.groupby("store_name")[["total_sales", "customers"]].sum(min_count=1)
    summary["Prior sales (CAD)"] = previous.groupby("store_name").total_sales.sum(min_count=1)
    st.dataframe(summary.rename_axis("Store").rename(columns={"total_sales":"Sales (CAD)", "customers":"Customers"}))
# Calculate daily, weekly or monthly totals for each store
elif page == "Trends":
    freq = st.radio("Frequency", ["Monthly", "Weekly", "Daily"], horizontal=True)
    current["Period"] = current.date.dt.to_period({"Monthly":"M", "Weekly":"W-SUN", "Daily":"D"}[freq]).dt.start_time
    totals = current.groupby(["Period", "store_name"])[field].sum(min_count=1).reset_index()
    chart(totals, px.line, "Period", field, freq + " totals by store", "Period start", unit,
          "Each point adds the days inside your range, so edge periods may be partial.", markers=len(totals)<250)
# Compare average open-day sales and customer activity across calendar categories
elif page == "Patterns":
    opened["Weekday"] = opened.date.dt.day_name()
    opened["Month"] = opened.date.dt.month_name()
    opened["Brock session"] = opened.brock_session.str.replace("_"," ").str.title()
    opened = opened.rename(columns={"holiday":"Holiday", "event":"Festival"})
    group = st.selectbox("Compare by", ["Weekday", "Month", "Holiday", "Festival", "Brock session"])
    avg = opened.groupby([group, "store_name"])[field].mean().reset_index()
    chart(avg, px.bar, group, field, "Average open day", group, unit + " per open day",
          "Taller bars indicate higher averages. Rare events may represent only a few dates.",
          barmode="group", category_orders={"Weekday":week, "Month":pd.date_range("2025-01-01",periods=12,freq="MS").month_name().tolist()})

# Examine the relationship between weather conditions and store performance
elif page == "Weather":
    chart(opened.dropna(subset=["temp_high_c"]), px.scatter, "temp_high_c", field,
          "Temperature and demand", "Daily high (°C)", unit, "Each dot represents one open store-day. Look for a slope within each colour.", opacity=0.45)
    opened["Conditions"] = opened.weather.map({"rain":"Rain","sunny":"Dry","cloudy":"Dry","snow":"Snow"})
    avg = opened.groupby(["Conditions","store_name"])[field].mean().reset_index()
    chart(avg, px.bar, "Conditions", field, "Weather comparison", "Conditions", unit + " per open day",
          "Compare each store across weather types. Seasonal differences can also affect these averages.", barmode="group")
# Calculate sales per customer and customers per staff hour
else:
    valid = opened.dropna(subset=["customers","total_sales"]).copy()
    valid["Month"] = valid.date.dt.to_period("M").dt.start_time
    sums = valid.groupby(["Month","store_name"])[["customers","total_sales","staff_hours"]].sum().reset_index()
    for numerator, denominator, title in [("total_sales","customers","Sales per customer (CAD)"), ("customers","staff_hours","Customers per staff hour")]:
        sums["Rate"] = sums[numerator] / sums[denominator].replace(0,float("nan"))
        chart(sums, px.line, "Month", "Rate", title, "Month", title,
              "Each point divides the store's monthly totals using only complete open days.", markers=True)
       # Compare promotional and non-promotional days on the same weekday
    day = st.selectbox("Promotion comparison · weekday", week, index=1)
    subset = valid[valid.date.dt.day_name()==day].copy()
    subset["Offer"] = subset.promo.map({0:"Ordinary",1:"Promotion"})
    avg = subset.groupby(["store_name","Offer"])[field].mean().reset_index()
    chart(avg, px.bar, "store_name", field, day + " averages", "Store", unit + " per open day",
          "Compare both bars within each store. A missing bar means no matching days. Differences alone cannot establish profit or causation.",
          color="Offer", barmode="group")
