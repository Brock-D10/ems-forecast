# EMS Forecast · Lebanon County, PA

A concept dashboard for the Penn State Nittany AI Challenge that forecasts 911 EMS call volume
by 6-hour block for the next three days, using the weather forecast, day of week, time of day and holidays.

**This is a demo.** The model was trained on synthetic dispatch data, so the percentages show how the
tool works, not real call volumes. Designed for planning conversations, not operational decisions.

## What's here

| File | What it is |
|---|---|
| `app.py` | The Streamlit dashboard |
| `county_model.json` | The trained model (regression coefficients and call-mix shares) |
| `requirements.txt` | Python packages |

## Run it locally

```
pip install -r requirements.txt
streamlit run app.py
```

Internet is needed for the weather forecast (Open-Meteo) and, the first time, the municipality
boundaries (U.S. Census TIGERweb). Both are cached in `data/` after that.

## How the forecast works

1. A count regression predicts expected county calls for each 6-hour block from time of day,
   day of week, holidays, temperature, precipitation, snowfall, wind and calls in the same block last week.
2. Probabilities (chance of a busy block, at least one call of each class or type, two or more
   calls in an hour, at least one call per municipality) come from splitting that expected count
   by historical shares.

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).
