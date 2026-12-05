# data/

Put the dispatch spreadsheet here as `synthetic_dispatches_3_months.xlsx`, then run the notebooks.

**Never upload call data to GitHub.** The repo's `.gitignore` keeps `.xlsx` and `.csv` files in this folder
out of commits made with Git or GitHub Desktop. If you upload files through the GitHub website, don't add anything from this folder except this README.

Files the notebooks create here (all ignored):

- `processed/` – cleaned calls and block counts (notebook 01)
- `weather_hourly.csv` – historical weather, downloaded once (notebook 01)
- `forecast_latest.csv`, `lebanon_municipalities.geojson` – saved by the dashboard
