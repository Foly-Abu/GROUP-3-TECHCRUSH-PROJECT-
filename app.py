from datetime import date, timedelta
from pathlib import Path
import streamlit as st
from PIL import Image as image
from pipeline import fetch_open_meteo_range, load_model, reverse_geocode_location, score_risk_for_date
st.set_page_config(page_title="Early Warning System", layout="wide")
MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "early_warning_system.pkl"
CUSTOM_LOCATIONS = {
    "Custom Coordinates": None,
    "Ikorodu, Lagos (6.62, 3.51)": (6.62, 3.51),
    "Port Harcourt, Rivers (4.78, 7.01)": (4.78, 7.01),
    "Warri, Delta (5.52, 5.75)": (5.52, 5.75),
    "Benin City, Edo (6.34, 5.62)": (6.34, 5.62),
    "Akure, Ondo (7.25, 5.19)": (7.25, 5.19),
    "Uyo, Akwa Ibom (5.03, 7.93)": (5.03, 7.93),
    "Ibadan, Oyo (7.38, 3.95)": (7.38, 3.95),
    "Enugu, Enugu (6.45, 7.50)": (6.45, 7.50),
    "Makurdi, Benue (7.73, 8.53)": (7.73, 8.53),
    "Ilorin, Kwara (8.48, 4.54)": (8.48, 4.54),
    "Minna, Niger (9.61, 6.55)": (9.61, 6.55),
    "Zaria, Kaduna (11.08, 7.72)": (11.08, 7.72),
    "Jos, Plateau (9.89, 8.86)": (9.89, 8.86),
    "Kano, Kano (12.00, 8.52)": (12.00, 8.52),
    "Sokoto, Sokoto (13.06, 5.24)": (13.06, 5.24),
    "Maiduguri, Borno (11.83, 13.15)": (11.83, 13.15),
}


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model(str(MODEL_PATH))


@st.cache_data(ttl=3600, show_spinner=False)
def get_forecast(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str
):
    # forecast_days: int = 7
    return fetch_open_meteo_range(
        lat=lat,
        lon=lon,
        start_date=date.fromisoformat(start_date),
        end_date=date.fromisoformat(end_date)
    )


@st.cache_data(ttl=86400, show_spinner=False)
def get_location_name(lat: float, lon: float) -> str:
    return reverse_geocode_location(lat, lon)


ASSETS_DIR = Path(__file__).parent / "assets"


st.title("Pest & Pathogen Risk Predictor")
image_banner = image.open(
    ASSETS_DIR / "banner.jpeg")
small_banner = image_banner.resize((700, 160), image.Resampling.LANCZOS)
st.image(small_banner, width="content")
st.sidebar.title("About")
image_sidebar = image.open(
    ASSETS_DIR / "sidebar.jpeg")
st.sidebar.image(image_sidebar)
st.sidebar.write("**Early Warning System for Crop Disease & Pest Outbreaks**\n\n"
                 "This tool predicts the risk of pest and pathogen outbreaks in crops based on weather and soil conditions. It uses a machine learning model trained on historical data to provide a 5-day risk outlook for your farm location.\n\n"
                 "To use the tool, select a pre-labeled location or enter your farm's coordintes")
st.write("Choose one of the 16 pre-labeled locations or enter custom farm coordinates.")
selected_label = st.selectbox(
    "Labeled Location",
    options=list(CUSTOM_LOCATIONS.keys()),
    index=1,  # defaults to Ikorodu, Lagos
)


preset_coords = CUSTOM_LOCATIONS[selected_label]
default_lat = preset_coords[0] if preset_coords else 8.48
default_lon = preset_coords[1] if preset_coords else 4.54
col_a, col_b = st.columns(2)
lat = col_a.number_input(
    "Latitude",
    value=float(default_lat),
    format="%.2f",
    key=f"lat_{selected_label}",
)
lon = col_b.number_input(
    "Longitude",
    value=float(default_lon),
    format="%.2f",
    key=f"lon_{selected_label}",
)
if preset_coords and (round(lat, 2), round(lon, 2)) == preset_coords:
    display_location = selected_label
else:
    display_location = f"{get_location_name(round(lat, 4), round(lon, 4))} ({lat:.2f}, {lon:.2f})"
st.info(f"Selected Farm Location: **{display_location}**")


MAX_FORECAST_DAYS = 16
INTERVAL_DAYS = 7
latest_valid_start = date.today() + timedelta(days=MAX_FORECAST_DAYS - INTERVAL_DAYS)
selected_start_date = st.date_input(
    "Start Date (7-Day Window)",
    value=date.today(),
    max_value=latest_valid_start,
    key="start_date_input",
)
selected_end_date = selected_start_date + timedelta(days=INTERVAL_DAYS - 1)
st.caption(
    f"Exact 7-day fetch window: **{selected_start_date.isoformat()}** to **{selected_end_date.isoformat()}**"
)


if st.button("Check 5-Day Risk", type="primary"):
    try:
        with st.spinner("Predicting....."):
            model = get_model()
            raw_df = get_forecast(
                round(lat, 2),
                round(lon, 2),
                selected_start_date.isoformat(),
                selected_end_date.isoformat(),
                # forecast_days=7
            )
            result = score_risk_for_date(
                raw_df,
                model=model,
                as_of_date=selected_start_date,
                horizon_days=5
            )
        status = "High Risk!" if result["pred_risk_5days"] == 1 else "Low Risk!"
        st.subheader(
            f"Outlook as of {result['as_of_date']} — {display_location}")
        st.caption(
            f"Next 5 days window: {result['window_start']} to {result['window_end']}"
        )
        m1, m2 = st.columns(2)
        m1.metric("5-Day Risk Flag", status)
        m2.metric("Risk Probability",
                  f"{result['risk_probability']:.1%} chance of pathogen growth.")
        f = result["features"]
        st.markdown("**Daily Weather & Soil Drivers Used**")
        st.write(
            f"- Mean Temp: `{f['temp_mean']:.2f} °C` | Max Temp: `{f['temp_max']:.2f} °C`\n"
            f"- Mean RH: `{f['rh_mean']:.2f} %` | Max RH: `{f['rh_max']:.2f} %`\n"
            f"- Dew Point: `{f['dewpoint_mean']:.2f} °C` | Precip Sum: `{f['precip_sum']:.2f} mm`\n"
            f"- Soil Temp (0–7 cm): `{f['soil_temp_mean']:.2f} °C` | Soil Moisture (0–7 cm): `{f['soil_moist_mean']:.3f}`"
        )
    except Exception as e:
        if Exception:
            st.error(f"Could not generate prediction: {e}")
        else:
            st.error("Unable to generate prediction")
