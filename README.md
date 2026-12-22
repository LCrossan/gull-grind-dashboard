# Gull & Grind Sales Dashboard

## What the app does

Explore sales, demand and staffing at five Niagara cafés from 2022 through 2025 and plan 2026 using the [course simulation](https://github.com/Brainologist/Python-For-Data-Analytics/blob/main/Data/gull_grind_README.md). All amounts are CAD.

From the repository root in Codespaces run

```bash
pip install -r requirements.txt
streamlit run app.py
```

If the shell cannot find Streamlit, use `python3 -m streamlit run app.py`.

Open the forwarded port 8501. Run `python model.py` to regenerate the committed baseline if needed.

## How to use each page

Select one or more stores in the sidebar. History defaults to 2025. Pick two dates to change the range.

- **Overview** compares sales, traffic, spending per customer and staffing productivity with the same dates a year earlier. Check the map and store totals for differences in coverage.
- **Trends** switches between daily, Monday-based weekly and monthly totals for the selected measure. Click a legend entry to hide a store.
- **Patterns** compares open-day averages by weekday, month, holiday, festival or academic session.
- **Weather** shows how demand moves with the daily high and compares rain with dry conditions and snow.
- **Efficiency** tracks spending and throughput using ratios of monthly totals. Select a weekday to compare promotions with ordinary days at each store. Costs are unavailable, so higher revenue alone cannot establish profitability.
- **2026 forecast** compares full-year plans with 2025 by week or month. Move the summer slider to test a different daily high. The summary shows the change for selected stores. The CSV download always contains the original all-store baseline.
- **About the data** explains closures, missing values and coverage.

## Forecast method and model fit

Using 2024–25 open days, each store gets a separate ordinary least squares (OLS) regression on the logarithm of open-day sales. This allows a warm day or a class day to matter differently at the waterfront and on campus. Month, weekday, year, holiday, festival, academic session and weather type have indicator columns. Other inputs are promotions, temperature and extra degrees above 15°C. Unseen categories use the most frequent training category.

The model converts predictions back to dollars and scales them so their training average matches recorded sales. Daily sales R² measures the fraction of historical variation explained on training days.

| Store | Training days | R² |
|---|---:|---:|
| Downtown | 724 | 0.797 |
| Port Dalhousie | 425 | 0.941 |
| Niagara-on-the-Lake | 726 | 0.933 |
| Brock | 488 | 0.930 |
| Niagara Falls | 589 | 0.947 |

These scores describe historical fit. Weekly forecast error requires actual 2026 sales. Niagara Falls has a shorter track record starting May 17, 2024.

The plan uses the supplied calendar, the 2022–25 average high for each month and day, and a weighted average of predictions for sunny, cloudy, rainy and snowy conditions using each month's historical frequencies. The slider changes only June through August highs. Unusual weather and shifts in demand remain uncertain.

The forecast scales sales by the change in average daily customers between the last two years, capped at ±5%. Niagara Falls uses flat traffic because its first year is incomplete. The annual effect stays at 2025 levels to avoid projecting past price growth forward. From April 1, 2026 the forecast applies a single 1.03 multiplier, assuming no change in quantities purchased.

## Closed days and missing values

The 6,438 records include 1,111 closed store-days. They contribute zero to totals and are excluded from averages and training. Planned closures also receive zero. Eight store-days lack customers and all four sales fields. Totals use observed amounts only and ratios exclude unmatched hours. The 30 missing highs are omitted from temperature comparisons, climate means and model fitting. Blank holiday and festival names indicate ordinary dates.

## AI-use statement

I used OpenAI ChatGPT (GPT-6, Codex) to interpret the brief, inspect the course data, write the Streamlit dashboard and forecasting code, generate the forecast CSV, run local checks and backtests and draft this README.

## Historical checks

Run `python backtest.py` to compare an all-history OLS baseline without traffic growth or peer information with the revised OLS model. Each test trains on earlier years, uses known calendar fields and typical weather and excludes weeks with missing sales or zero revenue. No 2026 price adjustment applies to earlier tests. Error is the mean absolute percentage difference across Monday–Sunday store totals, including partial boundary weeks.

- 2024, 187 store-weeks, excluding Niagara Falls because it had no prior history. Error fell from 10.35% to 9.41%.
- 2025, 238 store-weeks. Error fell from 18.12% to 9.48%. For this test only, Falls lacked a full seasonal cycle, so the revised model shared Niagara-on-the-Lake patterns with a separate Falls sales level. The 2026 forecast uses Falls' own full seasonal history.

These comparisons informed model selection and cannot guarantee future accuracy.
