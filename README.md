# EMS Forecast · Lebanon County, PA

Bogdan Dribnokhod - Team Lead

Brock DeJesus - Tech Lead

A concept dashboard for the Penn State Nittany AI Challenge that forecasts 911 EMS call volume
by 6-hour block for the next three days, using the weather forecast, day of week, time of day and holidays.

**Live app:** https://lebanon-ems-forecast.streamlit.app

**This is a demo.** The model was trained on synthetic dispatch data, so the percentages show how the
tool works, not real call volumes. Designed for planning conversations, not operational decisions.

## What's here

| Path | What it is |
|---|---|
| `app.py` | The Streamlit dashboard |
| `county_model.json` | The trained model the dashboard uses (coefficients and call-mix shares) |
| `requirements.txt` | Packages for the dashboard |
| `notebooks/01_prepare_data.ipynb` | Cleans the dispatch data, counts calls per 6-hour block, attaches weather |
| `notebooks/02_train_model.ipynb` | Trains and tests the model, saves `models/county_model.json` |
| `data/` | Where the dispatch spreadsheet goes (not stored on GitHub) |

## Run the dashboard

```
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

## Rebuild the model from data

1. Put the dispatch spreadsheet in `data/` as `synthetic_dispatches_3_months.xlsx`.
2. `py -m pip install jupyterlab pandas openpyxl requests statsmodels scikit-learn scipy`
3. `py -m jupyterlab`, then run `notebooks/01_prepare_data.ipynb` and `notebooks/02_train_model.ipynb` (Run → Run All Cells).
4. Notebook 02 saves `models/county_model.json`. To update the live app, upload that file to the **top level** of this repo,
   replacing `county_model.json`.

## How the forecast works

1. A count regression predicts expected county calls for each 6-hour block from time of day,
   day of week, holidays, temperature, precipitation, snowfall, wind and calls in the same block last week.
2. Probabilities (chance of a busy block, at least one call of each class or type, two or more
   calls in an hour, at least one call per municipality) come from splitting that expected count
   by historical shares.

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). Boundaries from the U.S. Census Bureau TIGERweb.
