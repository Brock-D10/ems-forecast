"""
EMS Forecast dashboard (Streamlit)

Run from the project folder:
    pip install -r requirements.txt
    streamlit run app.py

Needs models/county_model.json from notebook 02 (plain JSON, so it works on any Python version).
Internet is used only for the weather forecast and, the first time, the municipality boundaries.
Both are saved to data/ so the app keeps working offline with the last copy.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy.stats import nbinom

ROOT = Path(__file__).parent
MODEL_FILE = next((p for p in [ROOT / "models" / "county_model.json", ROOT / "county_model.json"] if p.exists()),
                  ROOT / "models" / "county_model.json")
FORECAST_CACHE = ROOT / "data" / "forecast_latest.csv"
BOUNDARY_FILE = ROOT / "data" / "lebanon_municipalities.geojson"
LAT, LON = 40.3409, -76.4113          # Lebanon, PA
TZ = "America/New_York"
BLOCK_LABELS = ["12 AM - 6 AM", "6 AM - 12 PM", "12 PM - 6 PM", "6 PM - 12 AM"]
DAY_NAMES = ["Today", "Tomorrow", "Day after"]

st.set_page_config(page_title="EMS Forecast · Lebanon County", page_icon="🚑", layout="wide")

# ---------------------------------------------------------------- look and feel (matches the mockup)
st.markdown("""
<style>
.stApp{background:radial-gradient(ellipse at 85% 12%,#ff5742 0,transparent 42%),
  radial-gradient(ellipse at 12% 42%,#c12418 0,transparent 55%),linear-gradient(145deg,#89150e,#c42517 45%,#3a1210);
  background-attachment:fixed;color:#fff}
[data-testid="stHeader"]{background:transparent}
h1,h2,h3,h4,p,label,span,div{color:#fff}
.small{color:#ffe1de;font-size:13px}
.hero{text-align:center;padding:8px 0 4px}
.hero .big{font-size:76px;font-weight:300;letter-spacing:-4px;line-height:1.1}
.hero .lvl{font-size:22px;font-weight:500}
.pill{display:inline-block;padding:6px 12px;margin:4px;border-radius:30px;background:#ffffff1a;border:1px solid #ffffff33;font-size:12px}
.card{background:rgba(255,255,255,.09);border:1px solid rgba(255,255,255,.2);border-radius:18px;padding:18px 20px;margin-bottom:14px}
.bar{display:flex;justify-content:space-between;font-size:13px;margin:10px 0 4px}
.track{height:7px;background:#0003;border-radius:8px;overflow:hidden}
.fill{height:100%;border-radius:8px;background:linear-gradient(90deg,#ffb9a4,#fff1db)}
.blue .fill{background:linear-gradient(90deg,#58aff5,#c2edff)}
.blk{text-align:center;border-radius:14px;padding:10px 4px}
.blk.sel{background:#ffffff2a;border:1px solid #ffffff66}
.blk .pct{font-size:26px;font-weight:500}
div[data-testid="stButton"] button{background:#65190f88;color:#fff;border:1px solid #ffffff44;width:100%}
div[data-baseweb="select"]>div{background:#6a160e99;color:#fff}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data loading
@st.cache_resource
def load_bundle():
    b = json.loads(MODEL_FILE.read_text())
    b["class_share"] = pd.DataFrame(b["class_share"]).T.rename(index=int)
    b["nature_share"] = pd.DataFrame(b["nature_share"]).T.rename(index=int)
    b["hour_share"] = pd.Series(b["hour_share"]).rename(index=int)
    b["municipality_share"] = pd.Series(b["municipality_share"])
    lw = pd.Series(b["last_week_calls"])
    lw.index = pd.to_datetime(lw.index)
    b["last_week_calls"] = lw
    return b


def predict(params, blocks):
    """Expected calls from the regression coefficients: exp(sum of effects)."""
    eta = np.full(len(blocks), params["Intercept"])
    eta += blocks["block_of_day"].map(lambda v: params.get(f"C(block_of_day)[T.{v}]", 0.0)).to_numpy()
    eta += blocks["weekday"].map(lambda v: params.get(f"C(weekday)[T.{v}]", 0.0)).to_numpy()
    for col in ["is_holiday", "temp_mean_f", "precip_in", "snowfall_in", "wind_max_mph", "calls_last_week"]:
        eta += params.get(col, 0.0) * blocks[col].to_numpy(dtype=float)
    return np.exp(eta)


@st.cache_data(ttl=3600, show_spinner="Getting the weather forecast…")
def load_forecast_weather():
    """Hourly forecast for 3 days from Open-Meteo (same variables as the training data). Falls back to the last saved copy."""
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=20, params={
            "latitude": LAT, "longitude": LON, "forecast_days": 3, "timezone": TZ,
            "hourly": "temperature_2m,precipitation,snowfall,wind_speed_10m",
            "temperature_unit": "fahrenheit", "precipitation_unit": "inch", "wind_speed_unit": "mph"})
        r.raise_for_status()
        w = pd.DataFrame(r.json()["hourly"])
        w["time"] = pd.to_datetime(w["time"])
        FORECAST_CACHE.parent.mkdir(exist_ok=True)
        w.to_csv(FORECAST_CACHE, index=False)
        return w, "live"
    except Exception:
        if FORECAST_CACHE.exists():
            return pd.read_csv(FORECAST_CACHE, parse_dates=["time"]), "saved"
        return None, "none"


@st.cache_data(show_spinner="Getting municipality boundaries…")
def load_boundaries():
    """Lebanon County municipalities from the Census TIGERweb service, saved after the first download."""
    if not BOUNDARY_FILE.exists():
        r = requests.get(
            "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/tigerWMS_Current/MapServer/22/query",
            timeout=60, params={"where": "STATE='42' AND COUNTY='075'", "outFields": "BASENAME,NAME,GEOID",
                                "outSR": 4326, "f": "geojson"})
        r.raise_for_status()
        BOUNDARY_FILE.parent.mkdir(exist_ok=True)
        BOUNDARY_FILE.write_text(r.text)
    gj = json.loads(BOUNDARY_FILE.read_text())
    for f in gj["features"]:
        f["id"] = f["properties"]["BASENAME"].upper()      # matches muni_key from notebook 01
    return gj


def muni_key(name: str) -> str:
    key = name.upper()
    for word in ["CITY OF ", " TOWNSHIP", " BOROUGH", " CITY"]:
        key = key.replace(word, "")
    return key.replace("MT ", "MOUNT ").strip()


# ---------------------------------------------------------------- model maths
def prob_at_least(k, mu, alpha):
    n = 1.0 / alpha
    return float(nbinom.sf(k - 1, n, n / (n + mu)))


def county_forecast(bundle, weather):
    """Expected county calls for each 6-hour block over the next 3 days."""
    today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize()
    blocks = pd.DataFrame({"block_start": pd.date_range(today, periods=12, freq="6h")})
    blocks["block_of_day"] = blocks["block_start"].dt.hour // 6
    blocks["weekday"] = blocks["block_start"].dt.day_of_week
    hol = USFederalHolidayCalendar().holidays(today, today + pd.Timedelta(days=3))
    blocks["is_holiday"] = blocks["block_start"].dt.normalize().isin(hol).astype(int)

    if weather is not None:
        w = weather.set_index("time").resample("6h").agg(
            {"temperature_2m": "mean", "precipitation": "sum", "snowfall": "sum", "wind_speed_10m": "max"})
        w.columns = ["temp_mean_f", "precip_in", "snowfall_in", "wind_max_mph"]
        blocks = blocks.merge(w, left_on="block_start", right_index=True, how="left")
    for col, typical in [("temp_mean_f", 40.0), ("precip_in", 0.0), ("snowfall_in", 0.0), ("wind_max_mph", 10.0)]:
        if col not in blocks:
            blocks[col] = typical
        blocks[col] = blocks[col].fillna(typical)

    # "Same time last week": until live call data is connected, use the matching block from the end of the training data
    lw = bundle["last_week_calls"]
    lw = pd.Series(lw.values, index=pd.MultiIndex.from_arrays([lw.index.day_of_week, lw.index.hour // 6]))
    blocks["calls_last_week"] = [lw.get((d, b), lw.mean()) for d, b in zip(blocks["weekday"], blocks["block_of_day"])]

    blocks["expected"] = predict(bundle["params"], blocks)
    blocks["day"] = (blocks["block_start"].dt.normalize() - today).dt.days
    return blocks


def area_threshold(bundle, share):
    return max(1, int(round(bundle["threshold"] * share)))


def level(p):
    return ("Higher demand", "🏃") if p >= .6 else ("Moderate demand", "🚶") if p >= .3 else ("Lower demand", "🧍")


def bar(label, p, blue=False):
    return (f'<div class="{"blue" if blue else ""}"><div class="bar"><span>{label}</span><span>{p:.0%}</span></div>'
            f'<div class="track"><div class="fill" style="width:{p*100:.0f}%"></div></div></div>')


def clock(h):
    return f"{h % 12 or 12} {'AM' if h < 12 else 'PM'}"


# ---------------------------------------------------------------- page
if not MODEL_FILE.exists():
    st.error(f"No model found at {MODEL_FILE}. Run notebooks 01 and 02 first.")
    st.stop()

bundle = load_bundle()
alpha = bundle["alpha"]
shares = bundle["municipality_share"]
weather, weather_status = load_forecast_weather()
fc = county_forecast(bundle, weather)

left, right = st.columns([3, 1])
left.markdown("### 🚑 EMS Forecast")
right.markdown('<div style="text-align:right"><span class="pill">Concept demo · synthetic training data</span></div>',
               unsafe_allow_html=True)

c1, c2 = st.columns([2, 3])
areas = ["Lebanon County · All areas"] + list(shares.sort_values(ascending=False).index)
area = c1.selectbox("Forecast area", areas, label_visibility="collapsed")
day = c2.radio("Forecast day", DAY_NAMES, index=1, horizontal=True, label_visibility="collapsed")
d = DAY_NAMES.index(day)

share = 1.0 if area.startswith("Lebanon County") else float(shares[area])
threshold = bundle["threshold"] if share == 1.0 else area_threshold(bundle, share)
day_blocks = fc[fc["day"] == d].reset_index(drop=True)
day_blocks["mu"] = day_blocks["expected"] * share
day_blocks["p"] = [prob_at_least(threshold, m, alpha) for m in day_blocks["mu"]]

if "block" not in st.session_state:
    st.session_state.block = 2
b = st.session_state.block
row = day_blocks.iloc[b]
lvl, icon = level(row["p"])
date_txt = row["block_start"].strftime("%a %b %d")

wx = (f'{row.temp_mean_f:.0f}°F · {row.precip_in:.2f} in precip'
      + (f' · {row.snowfall_in:.1f} in snow' if row.snowfall_in > 0.05 else ''))
st.markdown(f"""
<div class="hero">
  <h2 style="margin:0">{area.replace(' · All areas', '')}</h2>
  <div class="small">{day} · {date_txt} · {BLOCK_LABELS[b]}</div>
  <div style="font-size:54px;margin-top:6px">{icon}</div>
  <div class="big">{row.p:.0%}</div>
  <div class="lvl">{lvl} possible</div>
  <div class="small" style="max-width:560px;margin:8px auto 0">
    Chance of {threshold} or more 911 EMS incidents in this area during the selected six-hour block.</div>
  <div><span class="pill">Expected incidents: {row.mu:.1f}</span><span class="pill">Weather: {wx}</span>
  <span class="pill">Forecast weather: {weather_status}</span></div>
</div>""", unsafe_allow_html=True)

# time blocks
st.markdown('<div class="small" style="margin-top:10px">◷ DEMAND THROUGH THE DAY · select a 6-hour block</div>',
            unsafe_allow_html=True)
cols = st.columns(4)
for i, col in enumerate(cols):
    r = day_blocks.iloc[i]
    l, ic = level(r["p"])
    col.markdown(f'<div class="blk {"sel" if i == b else ""}"><div class="small">{BLOCK_LABELS[i]}</div>'
                 f'<div style="font-size:30px">{ic}</div><div class="pct">{r.p:.0%}</div><div class="small">{l}</div></div>',
                 unsafe_allow_html=True)
    if col.button("Select" if i != b else "Selected", key=f"blk{i}"):
        st.session_state.block = i
        st.rerun()

# detail cards
k1, k2, k3 = st.columns([1.1, 1, 1])
cls = bundle["class_share"].loc[b].sort_values(ascending=False)
k1.markdown('<div class="card"><div class="small">DISPATCH CLASS</div><h4>What could come in?</h4>'
            '<div class="small">Chance of at least one call in each class</div>'
            + "".join(bar(c, prob_at_least(1, row.mu * s, alpha)) for c, s in cls.items())
            + '<div class="small" style="margin-top:12px">Class definitions need county confirmation.</div></div>',
            unsafe_allow_html=True)

nat = bundle["nature_share"].loc[b].drop("Unknown", errors="ignore").sort_values(ascending=False).head(6)
k2.markdown('<div class="card"><div class="small">CALL NATURE</div><h4>A closer look</h4>'
            '<div class="small">Chance of at least one call of each type</div>'
            + "".join(bar(c, prob_at_least(1, row.mu * s, alpha), blue=True) for c, s in nat.items())
            + '<div class="small" style="margin-top:12px">Types can happen together, so these don\'t add to 100%.</div></div>',
            unsafe_allow_html=True)

with k3:
    hrs = list(range(b * 6, b * 6 + 6))
    hr = st.selectbox("Hour", hrs, format_func=lambda h: f"{clock(h)} - {clock((h + 1) % 24)}")
    p2 = prob_at_least(2, row.mu * bundle["hour_share"][hr], alpha)
    st.markdown(f'<div class="card"><div class="small">MULTIPLE INCIDENTS</div><h4>When calls cluster</h4>'
                f'<div style="font-size:54px;font-weight:300">{p2:.0%}</div>'
                f'<div class="small">Chance of 2 or more incidents arriving within this hour</div>'
                f'{bar("", p2, blue=True)}'
                f'<div class="small" style="margin-top:12px">Two calls in one hour doesn\'t always mean two ambulances '
                f'at once; that also depends on how long each call takes.</div></div>', unsafe_allow_html=True)

# map
st.markdown(f"#### Chance of at least one call by municipality · {day} {BLOCK_LABELS[b]}")
try:
    gj = load_boundaries()
    county_mu = float(day_blocks.iloc[b]["expected"])
    mdf = pd.DataFrame({"Municipality": shares.index, "share": shares.values})
    mdf["key"] = mdf["Municipality"].map(muni_key)
    mdf["Expected calls"] = (county_mu * mdf["share"]).round(2)
    mdf["Chance of a call"] = [prob_at_least(1, m, alpha) for m in county_mu * mdf["share"]]
    fig = px.choropleth_map(
        mdf, geojson=gj, locations="key", color="Chance of a call", hover_name="Municipality",
        hover_data={"key": False, "Expected calls": True, "Chance of a call": ":.0%"},
        color_continuous_scale=["#fff1db", "#ffb9a4", "#ff463b", "#7a0f08"], range_color=(0, 1),
        map_style="carto-positron", center={"lat": 40.37, "lon": -76.46}, zoom=9.2, opacity=0.75, height=520)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      coloraxis_colorbar=dict(tickformat=".0%", title=""))
    if area in shares.index:
        fig.update_traces(marker_line_width=[3 if k == muni_key(area) else 0.5 for k in mdf["key"]])
    st.plotly_chart(fig, width="stretch")
except Exception as e:
    st.warning(f"Map unavailable ({e}). It needs internet the first time to download the boundaries.")

st.markdown(f"""<div class="small" style="margin-top:8px">
Designed for planning conversations, not operational decisions. The model was trained on synthetic dispatch data through
{bundle['trained_through'][:10]}; "same time last week" uses training data until live calls are connected.
Weather forecast by <a href="https://open-meteo.com/" style="color:#fff">Open-Meteo.com</a> (CC BY 4.0).
Boundaries from the U.S. Census Bureau TIGERweb.</div>""", unsafe_allow_html=True)
