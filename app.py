"""FlightSense — Complete AI/ML Flight Delay Prediction, Compensation & Travel Planner Dashboard."""

from __future__ import annotations

from pathlib import Path
import datetime as dt
import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

from dataset import (
    AIRPORT_COORDS,
    DEFAULT_DATASET,
    REVIEWS_FILE,
    clean_dataset,
    engineer_airline_features,
    haversine_km,
    load_airports,
    load_dataset,
)
from google_travel import (
    GoogleTravelService,
    OpenRouteService,
    WeatherService,
    google_maps_embed_url,
    google_maps_route_url,
)
from main import policy_assistant

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="FlightSense — Flight Prediction & Travel Planner",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1280px; }
.hero {
    background: linear-gradient(120deg, #0b1f3a 0%, #163e6c 55%, #1d5f8a 100%);
    color: #ffffff;
    border-radius: 18px;
    padding: 28px 34px;
    margin-bottom: 18px;
    box-shadow: 0 10px 28px rgba(11, 31, 58, 0.18);
}
.hero h1 { color: #ffffff; margin: 4px 0 6px 0; font-size: 2.1rem; }
.hero p { color: #dbeafe; margin: 0; font-size: 1.02rem; }
.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.16);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 11px;
    letter-spacing: 1.4px;
    font-weight: 700;
}
.status-card {
    border-radius: 12px;
    padding: 13px 16px;
    margin: 7px 0;
    border-left: 5px solid #2563eb;
    background: #f0f6ff;
    color: #0f172a;
}
.status-card.ok { border-left-color: #16a34a; background: #f0fdf4; }
.status-card.warn { border-left-color: #d97706; background: #fffbeb; }
.status-card.info { border-left-color: #2563eb; background: #eff6ff; }
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    margin-right: 6px;
}
.badge-low { background: #dcfce7; color: #166534; }
.badge-mod { background: #fef3c7; color: #92400e; }
.badge-high { background: #fee2e2; color: #991b1b; }
</style>
""",
    unsafe_allow_html=True,
)


def format_clock_minutes(minutes: float) -> str:
    minutes = int(round(minutes)) % (24 * 60)
    hour, minute = divmod(minutes, 60)
    period = "AM" if hour < 12 else "PM"
    display_hour = hour % 12 or 12
    return f"{display_hour}:{minute:02d} {period}"


def format_duration(minutes: float) -> str:
    minutes = max(0, int(round(minutes)))
    hours, mins = divmod(minutes, 60)
    if hours and mins:
        return f"{hours} hr {mins} min"
    if hours:
        return f"{hours} hr"
    return f"{mins} min"


def estimated_block_minutes(origin_code: str, destination_code: str) -> tuple[int, int]:
    dist = haversine_km(origin_code, destination_code)
    flying = round(dist / 760.0 * 60)
    return max(45, flying + 20), dist


@st.cache_data
def get_airports() -> pd.DataFrame:
    return load_airports()


def airport_select(label: str, default_code: str, key: str) -> str:
    airports = get_airports()
    if airports.empty:
        return st.text_input(label, value=default_code, key=key).strip().upper()
    options = airports.apply(lambda r: f"{r['city']} ({r['code']}) — {r['airport_name']}", axis=1).tolist()
    default_idx = 0
    for idx, row in airports.iterrows():
        if row["code"] == default_code:
            default_idx = int(idx)
            break
    chosen = st.selectbox(label, options, index=default_idx, key=key)
    return chosen.split("(", 1)[1].split(")", 1)[0] if "(" in chosen else default_code


@st.cache_data(show_spinner=False)
def load_cached_dataset(path_str: str, mtime: float) -> pd.DataFrame:
    return load_dataset(path_str)


@st.cache_resource
def load_model_bundle(mtime: float) -> dict | None:
    req = [
        "kmeans_model.joblib",
        "scaler.joblib",
        "delay_classifier.joblib",
        "delay_duration.joblib",
        "airline_clusters.csv",
        "training_summary.joblib",
    ]
    if any(not (MODEL_DIR / name).exists() for name in req):
        return None
    return {
        "classifier": joblib.load(MODEL_DIR / "delay_classifier.joblib"),
        "regressor": joblib.load(MODEL_DIR / "delay_duration.joblib"),
        "clusters": pd.read_csv(MODEL_DIR / "airline_clusters.csv"),
        "summary": joblib.load(MODEL_DIR / "training_summary.joblib"),
    }


def load_reviews() -> pd.DataFrame:
    cols = ["date", "name", "airline", "route", "rating", "delay_minutes", "compensation_received", "comment"]
    if REVIEWS_FILE.exists():
        try:
            return pd.read_csv(REVIEWS_FILE)
        except Exception:
            pass
    return pd.DataFrame(columns=cols)


def save_review(entry: dict) -> None:
    df = load_reviews()
    df = pd.concat([pd.DataFrame([entry]), df], ignore_index=True)
    df.to_csv(REVIEWS_FILE, index=False)


def predict_flight_delay(
    bundle: dict,
    airline: str,
    origin: str,
    destination: str,
    hour: int,
    weather: int,
    congestion: int,
    date: dt.date,
    hist_route_delay: float,
) -> tuple[float, int]:
    payload = pd.DataFrame([{
        "airline": airline,
        "origin": origin,
        "destination": destination,
        "scheduled_hour": int(hour),
        "distance_km": haversine_km(origin, destination),
        "weather_severity": int(weather),
        "airport_congestion": int(congestion),
        "day_of_week": int(date.weekday()),
        "month": int(date.month),
        "historical_route_delay_min": float(hist_route_delay),
    }])
    proba = bundle["classifier"].predict_proba(payload)[0]
    prob = float(proba[1]) if len(proba) > 1 else 0.0
    delay_min = max(0, int(round(float(bundle["regressor"].predict(payload)[0]))))
    return prob, delay_min


# Initialize session state
if "saved_trips" not in st.session_state:
    st.session_state.saved_trips = []
if "live_weather" not in st.session_state:
    st.session_state.live_weather = None

# Hero banner
st.markdown(
    """
<div class="hero">
  <span class="hero-tag">AI-POWERED AVIATION DECISION SUPPORT</span>
  <h1>FlightSense ✈️</h1>
  <p>Multi-model flight delay prediction, live airport weather risk, DGCA & international passenger compensation guide, onward travel planner, and community reviews.</p>
</div>
""",
    unsafe_allow_html=True,
)

# Sidebar controls
with st.sidebar:
    st.header("Control Panel")
    uploaded = st.file_uploader("Upload real flight CSV", type=["csv"], help="Supports Kaggle, BTS, DGCA or custom CSVs.")
    data_source_label = "Default dataset"

    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            data = clean_dataset(raw_df)
            data_source_label = f"Uploaded: {uploaded.name}"
            st.success(f"Loaded {len(data):,} cleaned records.")
        except Exception as exc:
            st.error(f"Could not parse CSV: {exc}")
            data = None
    elif DEFAULT_DATASET.exists():
        data = load_cached_dataset(str(DEFAULT_DATASET), DEFAULT_DATASET.stat().st_mtime)
        data_source_label = "flightsense_dataset.csv"
    else:
        data = None
        st.warning("Dataset missing. Click **Generate dataset** below.")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Regenerate data", use_container_width=True):
            with st.spinner("Generating realistic dataset..."):
                subprocess.run([sys.executable, str(BASE_DIR / "dataset.py")], cwd=str(BASE_DIR), check=True)
            st.cache_data.clear()
            st.success("Dataset ready!")
            st.rerun()
    with col_b:
        if st.button("Train models", type="primary", use_container_width=True):
            if data is not None:
                data.to_csv(DEFAULT_DATASET, index=False)
            with st.spinner("Training & comparing ML models..."):
                subprocess.run([sys.executable, str(BASE_DIR / "train.py")], cwd=str(BASE_DIR), check=True)
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success("Models trained!")
            st.rerun()

    st.divider()
    st.subheader("Optional Travel API Key")
    google_key = st.text_input(
        "Google Maps API key",
        value=os.getenv("GOOGLE_MAPS_API_KEY", ""),
        type="password",
        help="Optional. Without a key, FlightSense uses free OpenStreetMap, OSRM, Overpass & Open-Meteo APIs.",
    )
    if google_key:
        st.caption("Google Maps live traffic, transit & Places enabled.")
    else:
        st.caption("Using free key-less APIs: Open-Meteo Weather, OpenStreetMap, OSRM & Overpass.")

    if st.session_state.saved_trips:
        st.divider()
        st.subheader(f"Saved Journeys ({len(st.session_state.saved_trips)})")
        for idx, t in enumerate(st.session_state.saved_trips[-5:]):
            st.caption(f"• {t['airline']} ({t['route']}) — ₹{t['fare']:,.0f} • Risk {t['prob']:.0%}")
        if st.button("Clear saved", use_container_width=True):
            st.session_state.saved_trips = []
            st.rerun()

if data is None:
    st.stop()

summary_path = MODEL_DIR / "training_summary.joblib"
bundle = load_model_bundle(summary_path.stat().st_mtime) if summary_path.exists() else None
if bundle is None:
    st.warning("ML models are not trained yet. Click **Train models** in the sidebar to run the multi-model training pipeline.")

profiles = engineer_airline_features(data)
if bundle is not None:
    clusters = bundle["clusters"][["airline", "cluster_id", "cluster_label"]]
    airline_table = profiles.merge(clusters, on="airline", how="left")
else:
    airline_table = profiles.assign(cluster_id=0, cluster_label="Untrained")

tabs = st.tabs([
    "📊 Overview & Analytics",
    "✈️ Flight Search & Prediction",
    "🛡️ Compensation & Rights",
    "🗺️ Travel Planner",
    "💬 Passenger Reviews",
    "🧠 Model Performance",
])

# ---------------------------------------------------------------------------
# TAB 1: Overview & Analytics
# ---------------------------------------------------------------------------
with tabs[0]:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Flight Records", f"{len(data):,}")
    c2.metric("Airlines", f"{data['airline'].nunique()}")
    c3.metric("On-Time Rate", f"{(100 - data['delayed_status'].mean()*100 - data['cancelled'].mean()*100):.1f}%")
    c4.metric("Average Delay", f"{data['departure_delay_min'].mean():.1f} min")
    c5.metric("Cancellation Rate", f"{data['cancelled'].mean()*100:.2f}%")
    st.caption(f"Active data source: `{data_source_label}` • Delay threshold: ≥ 30 min")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Airline Reliability vs Fare")
        fig = px.scatter(
            airline_table,
            x="average_departure_delay",
            y="average_price",
            size="flight_count",
            color="cluster_label",
            text="airline",
            color_discrete_map={"Low Delay": "#16a34a", "Medium Delay": "#d97706", "High Delay": "#dc2626"},
            labels={
                "average_departure_delay": "Average Departure Delay (min)",
                "average_price": "Average Fare (₹)",
                "cluster_label": "Performance Cluster",
            },
        )
        fig.update_traces(textposition="top center")
        fig.update_layout(height=360, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Best Time to Fly (Delay by Hour)")
        hourly = data[data["cancelled"] == 0].groupby("scheduled_hour", as_index=False).agg(
            avg_delay=("departure_delay_min", "mean"),
            delay_rate=("delayed_status", lambda s: s.mean() * 100),
        )
        fig_hr = px.area(
            hourly,
            x="scheduled_hour",
            y="avg_delay",
            markers=True,
            labels={"scheduled_hour": "Scheduled Departure Hour (24h)", "avg_delay": "Avg Delay (min)"},
            color_discrete_sequence=["#2563eb"],
        )
        fig_hr.update_layout(height=360, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig_hr, use_container_width=True)

    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.subheader("Top Causes of Flight Delays")
        reasons = data[data["delay_reason"] != "None (On Time)"]["delay_reason"].value_counts().reset_index()
        reasons.columns = ["reason", "count"]
        fig_rs = px.bar(
            reasons.head(8),
            x="count",
            y="reason",
            orientation="h",
            color="count",
            color_continuous_scale="Blues",
            labels={"count": "Flights", "reason": "Delay Reason"},
        )
        fig_rs.update_layout(height=320, yaxis=dict(autorange="reversed"), showlegend=False, coloraxis_showscale=False, margin=dict(t=15, b=15))
        st.plotly_chart(fig_rs, use_container_width=True)

    with col_r2:
        st.subheader("Seasonal Delay Trend (by Month)")
        monthly = data[data["cancelled"] == 0].groupby("month", as_index=False)["departure_delay_min"].mean()
        month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
        monthly["month_name"] = monthly["month"].map(month_names)
        fig_mo = px.bar(
            monthly,
            x="month_name",
            y="departure_delay_min",
            labels={"month_name": "Month", "departure_delay_min": "Avg Delay (min)"},
            color="departure_delay_min",
            color_continuous_scale="Oranges",
        )
        fig_mo.update_layout(height=320, coloraxis_showscale=False, margin=dict(t=15, b=15))
        st.plotly_chart(fig_mo, use_container_width=True)

    st.subheader("Airline Performance Cluster Summary")
    disp = airline_table[[
        "airline", "cluster_label", "flight_count", "average_departure_delay",
        "median_delay", "p90_delay", "on_time_rate", "delay_frequency",
        "cancellation_rate", "average_price", "passenger_rating",
    ]].sort_values("average_departure_delay").copy()
    st.dataframe(
        disp.style.format({
            "average_departure_delay": "{:.1f} min",
            "median_delay": "{:.1f} min",
            "p90_delay": "{:.1f} min",
            "on_time_rate": "{:.1f}%",
            "delay_frequency": "{:.1f}%",
            "cancellation_rate": "{:.2f}%",
            "average_price": "₹{:,.0f}",
            "passenger_rating": "{:.1f}/5",
        }),
        use_container_width=True,
        hide_index=True,
    )

# ---------------------------------------------------------------------------
# TAB 2: Flight Search & Delay Prediction
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Plan & Predict Your Flight")
    s1, s2, s3 = st.columns(3)
    with s1:
        origin = airport_select("Departure Airport", "MAA", "search_origin")
        destination = airport_select("Arrival Airport", "DEL", "search_destination")
        travel_date = st.date_input("Departure Date", dt.date.today() + dt.timedelta(days=1))
    with s2:
        dep_time = st.time_input("Scheduled Departure Time", dt.time(18, 30))
        budget = st.number_input("Max Budget per Passenger (₹)", min_value=1500, max_value=100000, value=9500, step=500)
        passengers = st.number_input("Passengers", min_value=1, max_value=9, value=1)
    with s3:
        preference = st.selectbox("Ranking Priority", ["Balanced", "Lowest budget", "Highest reliability", "Passenger rating"])
        travel_class = st.selectbox("Cabin Class", ["Economy", "Premium Economy", "Business"])
        congestion = st.slider("Expected Airport Congestion", 0, 2, 1, help="0 = Low, 1 = Moderate, 2 = Heavy peak")

    # Live Open-Meteo weather integration
    w_col1, w_col2 = st.columns([2, 1])
    with w_col2:
        fetch_wx = st.button("🌦️ Fetch Live Airport Weather", use_container_width=True)
    if fetch_wx:
        coords = AIRPORT_COORDS.get(origin)
        if coords is None:
            ap_df = get_airports()
            ap_row = ap_df[ap_df["code"] == origin]
            if not ap_row.empty and "latitude" in ap_row.columns and "longitude" in ap_row.columns:
                try:
                    coords = (float(ap_row.iloc[0]["latitude"]), float(ap_row.iloc[0]["longitude"]))
                except (ValueError, TypeError):
                    coords = None
        if coords:
            wx = WeatherService().get_current_weather(coords[0], coords[1])
            wx["airport"] = origin
            st.session_state.live_weather = wx
        else:
            st.info(f"Coordinates for {origin} not cached; adjust weather slider manually.")

    default_weather = 1
    if st.session_state.live_weather and st.session_state.live_weather.get("airport") == origin and st.session_state.live_weather.get("status") == "OK":
        wx = st.session_state.live_weather
        default_weather = int(wx["weather_severity"])
        with w_col1:
            st.info(
                f"**Live {origin} Weather (Open-Meteo):** {wx['condition']} • "
                f"{wx['temperature_c']}°C • Wind {wx['wind_kmh']} km/h • "
                f"Precip {wx['precipitation_mm']} mm • Visibility {wx['visibility_km']} km → "
                f"Severity **{default_weather}/3**"
            )
    else:
        with w_col1:
            st.caption("Tip: Click **Fetch Live Airport Weather** to auto-fill weather severity from Open-Meteo (free, no API key).")

    weather = st.slider("Weather Severity (0 = Clear, 3 = Severe)", 0, 3, default_weather)

    if origin == destination:
        st.warning("Please choose two different airports.")
    elif st.button("🔍 Analyze Flights & Predict Delay", type="primary"):
        class_mult = {"Economy": 1.0, "Premium Economy": 1.35, "Business": 2.2}[travel_class]
        options = airline_table.copy()

        # Route-specific pricing when available
        route_fares = data[(data["origin"] == origin) & (data["destination"] == destination)].groupby("airline")["ticket_price"].mean()
        options["estimated_fare"] = options.apply(
            lambda r: float(route_fares.get(r["airline"], r["average_price"])) * class_mult,
            axis=1,
        )
        route_hist_map = data[(data["origin"] == origin) & (data["destination"] == destination)].groupby("airline")["departure_delay_min"].mean()

        preds = []
        for _, row in options.iterrows():
            hist_delay = float(route_hist_map.get(row["airline"], row["average_departure_delay"]))
            if bundle is not None:
                prob, pred_min = predict_flight_delay(
                    bundle, row["airline"], origin, destination,
                    dep_time.hour, weather, congestion, travel_date, hist_delay,
                )
            else:
                prob, pred_min = min(0.95, row["delay_frequency"] / 100), int(round(hist_delay))
            preds.append((prob, pred_min))

        options["delay_prob"] = [p[0] for p in preds]
        options["pred_delay_min"] = [p[1] for p in preds]
        affordable = options[options["estimated_fare"] <= budget].copy()

        if affordable.empty:
            st.warning(f"No {travel_class} options within ₹{budget:,.0f}. Showing all airlines sorted by lowest fare.")
            affordable = options.sort_values("estimated_fare")
        else:
            if preference == "Lowest budget":
                affordable = affordable.sort_values("estimated_fare")
            elif preference == "Highest reliability":
                affordable = affordable.sort_values(["delay_prob", "pred_delay_min"])
            elif preference == "Passenger rating":
                affordable = affordable.sort_values("passenger_rating", ascending=False)
            else:
                f_norm = affordable["estimated_fare"] / max(affordable["estimated_fare"].max(), 1)
                d_norm = affordable["delay_prob"]
                r_norm = 1 - (affordable["passenger_rating"] / 5.0)
                affordable = affordable.assign(score=0.35 * f_norm + 0.45 * d_norm + 0.20 * r_norm).sort_values("score")

        block_min, dist_km = estimated_block_minutes(origin, destination)
        dep_min_total = dep_time.hour * 60 + dep_time.minute
        sched_arr_min = dep_min_total + block_min

        # Side-by-side comparison bar chart
        st.markdown("### Airline Comparison Snapshot")
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(name="Estimated Delay (min)", x=affordable["airline"], y=affordable["pred_delay_min"], marker_color="#f59e0b"))
        fig_cmp.add_trace(go.Bar(name="Historical Avg Delay (min)", x=affordable["airline"], y=affordable["average_departure_delay"], marker_color="#3b82f6"))
        fig_cmp.update_layout(barmode="group", height=290, margin=dict(t=20, b=20), yaxis_title="Minutes")
        st.plotly_chart(fig_cmp, use_container_width=True)

        st.markdown(f"### Recommended Flights: `{origin}` → `{destination}` ({dist_km:,} km • Block time ~{format_duration(block_min)})")
        for _, row in affordable.iterrows():
            risk_label = "Low" if row["delay_prob"] < 0.35 else ("Moderate" if row["delay_prob"] < 0.65 else "High")
            badge_cls = "badge-low" if risk_label == "Low" else ("badge-mod" if risk_label == "Moderate" else "badge-high")
            pred_arr_min = sched_arr_min + row["pred_delay_min"]

            sub_hist = data[(data["airline"] == row["airline"]) & (data["origin"] == origin) & (data["destination"] == destination)]
            if sub_hist.empty:
                sub_hist = data[data["airline"] == row["airline"]]
            n_total = len(sub_hist)
            n_del = int(sub_hist["delayed_status"].sum())
            n_can = int(sub_hist["cancelled"].sum())

            with st.container(border=True):
                h1, h2, h3, h4, h5 = st.columns([2.2, 1.1, 1.1, 1.1, 1.0])
                h1.markdown(
                    f"#### {row['airline']}\n"
                    f"<span class='badge {badge_cls}'>{risk_label} Delay Risk</span> "
                    f"<span style='color:#475569;font-size:13px'>Cluster: <b>{row['cluster_label']}</b></span>",
                    unsafe_allow_html=True,
                )
                h2.metric("Fare / pax", f"₹{row['estimated_fare']:,.0f}")
                h3.metric("Total fare", f"₹{row['estimated_fare'] * passengers:,.0f}")
                h4.metric("Delay Prob.", f"{row['delay_prob']:.0%}")
                h5.metric("Est. Delay", format_duration(row["pred_delay_min"]))

                t1, t2, t3, t4, t5 = st.columns(5)
                t1.caption(f"**Departure:** {format_clock_minutes(dep_min_total)}")
                t2.caption(f"**Sched. Arrival:** {format_clock_minutes(sched_arr_min)}")
                t3.caption(f"**Pred. Arrival:** {format_clock_minutes(pred_arr_min)}")
                t4.caption(f"**Rating:** ⭐ {row['passenger_rating']:.1f}/5")
                t5.caption(f"**History:** {n_total} recs | {n_del} delayed | {n_can} cancel")

                # Automatic care hint if predicted delay is significant
                if row["pred_delay_min"] >= 120:
                    block_cat = "short" if block_min <= 150 else ("medium" if block_min <= 300 else "long")
                    care = policy_assistant(row["pred_delay_min"] / 60.0, block_cat, dep_time.hour, True, "delay", row["estimated_fare"])
                    hints = []
                    if care["meal_eligible"]:
                        hints.append("Food/Refreshments")
                    if care["hotel_eligible"]:
                        hints.append("Hotel Room & Transfer")
                    if care["refund_eligible"]:
                        hints.append("Refund/Rebooking")
                    if hints:
                        st.warning(f"Disruption care note: If actual delay reaches this level, check eligibility for **{' + '.join(hints)}** in the Compensation tab.")

                b1, b2 = st.columns([1, 4])
                if b1.button("Save journey", key=f"save_{row['airline']}_{origin}_{destination}"):
                    st.session_state.saved_trips.append({
                        "airline": row["airline"],
                        "route": f"{origin}-{destination}",
                        "fare": row["estimated_fare"] * passengers,
                        "prob": row["delay_prob"],
                        "pred_delay": row["pred_delay_min"],
                        "date": str(travel_date),
                    })
                    st.toast(f"Saved {row['airline']} ({origin}→{destination})")

# ---------------------------------------------------------------------------
# TAB 3: Compensation & Passenger Rights
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Passenger Rights & Delay Compensation Estimator")
    st.caption("Covers food/refreshments, hotel room & transfers, rebooking/refunds, denied boarding, missed connections, and baggage issues (India DGCA + EU261 reference).")

    sit_map = {
        "Flight Delayed": "delay",
        "Flight Cancelled": "cancelled",
        "Denied Boarding (Overbooking)": "denied_boarding",
        "Missed Connection": "missed_connection",
        "Baggage Lost / Delayed": "baggage",
    }
    sit_label = st.radio("Select disruption situation", list(sit_map.keys()), horizontal=True)
    situation = sit_map[sit_label]

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        delay_hrs = st.number_input("Delay / Wait Duration (hours)", 0.0, 48.0, 4.0, 0.5)
    with r2:
        block_cat = st.selectbox(
            "Scheduled Block Time",
            ["short", "medium", "long"],
            index=1,
            format_func=lambda x: {"short": "≤ 2.5 hours", "medium": "2.5 – 5 hours", "long": "> 5 hours"}[x],
        )
    with r3:
        dep_hr = st.number_input("Scheduled Departure Hour (0–23)", 0, 23, 21)
    with r4:
        fare_val = st.number_input("Ticket One-Way Fare (₹)", 500, 150000, 6500, 500)

    r5, r6, r7, r8 = st.columns(4)
    with r5:
        flight_scope = st.radio("Flight Type", ["Domestic (India)", "International"], horizontal=True)
    with r6:
        notice_hrs = st.number_input("Advance Notice Given (hours)", 0, 720, 2, help="Relevant mainly for cancellations.")
    with r7:
        dist_for_eu = st.number_input("Approx. Route Distance (km)", 100, 15000, 1740, 100)
    with r8:
        extraordinary = st.checkbox("Extraordinary event? (severe weather / ATC / security)")

    res = policy_assistant(
        delay_hours=delay_hrs,
        block_time=block_cat,
        departure_hour=int(dep_hr),
        domestic=(flight_scope == "Domestic (India)"),
        situation=situation,
        fare_inr=fare_val,
        notice_hours=notice_hrs,
        extraordinary=extraordinary,
        distance_km=int(dist_for_eu),
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("🍽️ Food & Refreshments", "Likely Eligible" if res["meal_eligible"] else "Not Reached")
    k2.metric("🏨 Hotel Room & Transfer", "Likely Eligible" if res["hotel_eligible"] else "Not Reached")
    k3.metric("💳 Refund / Rebooking", "Likely Eligible" if res["refund_eligible"] else "Monitor Status")

    for ent in res["entitlements"]:
        cls = "ok" if "Likely" in ent["status"] or "Action" in ent["status"] else ("warn" if "Caution" in ent["status"] or "Check" in ent["status"] else "info")
        st.markdown(
            f"<div class='status-card {cls}'><b>{ent['category']} — {ent['status']}</b><br>{ent['detail']}</div>",
            unsafe_allow_html=True,
        )

    st.info(f"**💰 Cash Compensation Guidance:** {res['cash_compensation']}")

    c_doc, c_esc = st.columns(2)
    with c_doc:
        st.markdown("#### Documents Checklist")
        for i, doc in enumerate(res["documents"]):
            st.checkbox(doc, key=f"doc_chk_{situation}_{i}")
    with c_esc:
        st.markdown("#### Escalation Steps")
        for step in res["escalation"]:
            st.markdown(f"- {step}")
        l1, l2, l3 = st.columns(3)
        l1.link_button("DGCA India", "https://www.dgca.gov.in/", use_container_width=True)
        l2.link_button("AirSewa Portal", "https://www.airsewa.gov.in/", use_container_width=True)
        l3.link_button("MoCA", "https://www.civilaviation.gov.in/", use_container_width=True)

    st.caption(res["disclaimer"])

    # Historical compensation summary from dataset
    if "compensation_provided" in data.columns:
        st.markdown("#### Typical Care Provided in Dataset (Historical Pattern)")
        comp_counts = data[data["compensation_provided"] != "None Required"]["compensation_provided"].value_counts().reset_index()
        comp_counts.columns = ["care", "count"]
        fig_c = px.bar(comp_counts, x="count", y="care", orientation="h", color="count", color_continuous_scale="Teal")
        fig_c.update_layout(height=250, yaxis=dict(autorange="reversed"), coloraxis_showscale=False, margin=dict(t=10, b=10))
        st.plotly_chart(fig_c, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 4: Travel Planner
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Complete Onward Travel Planner")
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        arr_code = airport_select("Arrival Airport", "DEL", "planner_arrival")
    with p_col2:
        final_dest = st.text_input("Final Destination / Hotel / Landmark", "Taj Mahal, Agra", key="planner_dest")

    airports_df = get_airports()
    match_row = airports_df[airports_df["code"] == arr_code]
    if not match_row.empty:
        ap = match_row.iloc[0]
        origin_addr = f"{ap['airport_name']}, {ap['city']}, {ap['state']}, India"
    else:
        origin_addr = f"{arr_code} Airport, India"
    dest_addr = f"{final_dest}, India"

    travel_mode = st.radio(
        "Preferred Transport Mode",
        ["🚕 Cab / Car", "🚌 Bus", "🚆 Train", "🚲 Bike", "🚶 Walk", "✈️ Connecting Flight"],
        horizontal=True,
    )

    if st.button("🗺️ Plan Route & Find Nearby Places", type="primary"):
        g_travel = GoogleTravelService(google_key)
        osm = OpenRouteService()

        if g_travel.configured():
            st.markdown("### Route Comparison (Google Maps API)")
            results = []
            for label, gmode, note in [
                ("🚕 Cab / Car", "driving", "Door-to-door; traffic aware"),
                ("🚌 Bus", "transit", "Public transit timetable"),
                ("🚆 Train", "transit", "Intercity / metro rail"),
                ("🚲 Bike", "bicycling", "Short local trips"),
                ("🚶 Walk", "walking", "Nearby stops only"),
            ]:
                r = g_travel.directions(origin_addr, dest_addr, gmode)
                if r["status"] == "OK" and r["routes"]:
                    rt = r["routes"][0]
                    results.append({
                        "label": label,
                        "dist": rt["distance"],
                        "dur": rt["duration_in_traffic"] or rt["duration"],
                        "sec": rt["duration_seconds"],
                        "note": note,
                        "mode": gmode,
                        "steps": rt["steps"],
                    })
            if results:
                fastest = min(results, key=lambda x: x["sec"] or 10**12)
                cols = st.columns(min(3, len(results)))
                for c, item in zip(cols, results[:3]):
                    badge = " ⭐ FASTEST" if item == fastest else ""
                    with c:
                        st.markdown(f"**{item['label']}**{badge}")
                        st.metric("Distance", item["dist"])
                        st.metric("Est. Time", item["dur"])
                        st.caption(item["note"])
                        st.link_button("Open Route", google_maps_route_url(origin_addr, dest_addr, item["mode"]))

            geo_dest = g_travel.geocode(dest_addr)
            hotels = g_travel.search_places(f"hotels near {dest_addr}", geo_dest if geo_dest["status"] == "OK" else None)
            sights = g_travel.search_places(f"tourist attractions near {dest_addr}", geo_dest if geo_dest["status"] == "OK" else None)
        else:
            st.info("Using free **OpenStreetMap (Nominatim + OSRM + Overpass)** for routing & nearby places. Add a Google Maps API key in the sidebar for live traffic and transit timetables.")
            st_loc = osm.geocode(origin_addr)
            en_loc = osm.geocode(dest_addr)

            if st_loc["status"] == "OK" and en_loc["status"] == "OK":
                cards = []
                for label, rmode, note in [
                    ("🚕 Cab / Car", "driving", "Fastest door-to-door road option"),
                    ("🚲 Bike", "bicycling", "Practical for short local distances"),
                    ("🚶 Walk", "walking", "Suitable only for nearby stops"),
                ]:
                    rr = osm.route(st_loc, en_loc, rmode)
                    if rr["status"] == "OK":
                        rt = rr["routes"][0]
                        cards.append((label, rt["distance_text"], rt["duration_text"], note, rmode, rt["steps"]))

                if cards:
                    cols = st.columns(len(cards))
                    for col, (label, dt_txt, tm_txt, note, rmode, _) in zip(cols, cards):
                        with col:
                            st.markdown(f"**{label}**")
                            st.metric("Distance", dt_txt)
                            st.metric("Est. Time", tm_txt)
                            st.caption(note)
                            st.link_button("Google Maps", google_maps_route_url(origin_addr, dest_addr, rmode))

                    if cards[0][5]:
                        with st.expander("Step-by-step road directions"):
                            for i, stp in enumerate(cards[0][5][:15], 1):
                                st.markdown(f"{i}. {stp['instruction']} — `{stp['distance']} · {stp['duration']}`")

                hotels = osm.nearby_places(en_loc["latitude"], en_loc["longitude"], category="hotel", radius_m=6000, limit=5)
                sights = osm.nearby_places(en_loc["latitude"], en_loc["longitude"], category="attraction", radius_m=8000, limit=5)
            else:
                st.warning("Could not automatically geocode one of the addresses. Use the embedded map and direct link below.")
                hotels = {"status": "ERROR", "places": []}
                sights = {"status": "ERROR", "places": []}

        st.markdown("### Nearby Hotels & Attractions")
        np1, np2 = st.columns(2)
        with np1:
            st.markdown("**🏨 Hotels near destination**")
            if hotels["status"] == "OK" and hotels["places"]:
                for p in hotels["places"][:5]:
                    rating = f" • ⭐ {p['rating']}" if p.get("rating") else ""
                    link = f" ([Map]({p['url']}))" if p.get("url") else ""
                    st.markdown(f"- **{p['name']}**{rating}{link}  \n  <small>{p['address']}</small>", unsafe_allow_html=True)
            else:
                st.caption("No hotel data returned for this query.")
        with np2:
            st.markdown("**📸 Tourist Attractions**")
            if sights["status"] == "OK" and sights["places"]:
                for p in sights["places"][:5]:
                    rating = f" • ⭐ {p['rating']}" if p.get("rating") else ""
                    link = f" ([Map]({p['url']}))" if p.get("url") else ""
                    st.markdown(f"- **{p['name']}**{rating}{link}  \n  <small>{p['address']}</small>", unsafe_allow_html=True)
            else:
                st.caption("No attraction data returned for this query.")

        if travel_mode == "✈️ Connecting Flight":
            fl_url = "https://www.google.com/travel/flights?q=" + requests.utils.quote(f"flights from {arr_code} to {final_dest}")
            st.link_button("Search Connecting Flights on Google Flights", fl_url)

        g_embed_mode = "driving" if "Cab" in travel_mode or "Flight" in travel_mode else ("transit" if "Bus" in travel_mode or "Train" in travel_mode else ("bicycling" if "Bike" in travel_mode else "walking"))
        components.iframe(google_maps_embed_url(origin_addr, dest_addr, g_embed_mode), height=420)
        st.link_button("Open full directions in Google Maps", google_maps_route_url(origin_addr, dest_addr, g_embed_mode))

# ---------------------------------------------------------------------------
# TAB 5: Passenger Reviews (Community)
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Passenger Stories & Real Delay Feedback")
    reviews_df = load_reviews()

    rev_left, rev_right = st.columns([1.15, 1])
    with rev_left:
        filter_airline = st.selectbox("Filter by airline", ["All"] + sorted(data["airline"].unique().tolist()))
        shown = reviews_df if filter_airline == "All" else reviews_df[reviews_df["airline"] == filter_airline]
        if shown.empty:
            st.info("No reviews yet for this filter. Be the first to share your experience!")
        else:
            for _, rv in shown.iterrows():
                with st.container(border=True):
                    stars = "⭐" * int(min(5, max(1, rv.get("rating", 4))))
                    st.markdown(f"**{rv['name']}** • `{rv['airline']}` ({rv['route']}) — {stars}")
                    st.write(rv["comment"])
                    st.caption(f"Date: {rv['date']} • Delay: {int(rv['delay_minutes'])} min • Care received: {rv['compensation_received']}")

    with rev_right:
        st.markdown("#### Share Your Flight Experience")
        with st.form("review_form", clear_on_submit=True):
            r_name = st.text_input("Your Name", placeholder="e.g. Suresh K.")
            r_air = st.selectbox("Airline", sorted(data["airline"].unique().tolist()))
            r_route = st.text_input("Route (e.g. MAA-DEL)", value="MAA-DEL")
            r_rate = st.slider("Overall Rating", 1, 5, 4)
            r_delay = st.number_input("Delay Experienced (min)", 0, 2000, 0, 15)
            r_comp = st.selectbox(
                "Compensation / Care Received",
                [
                    "None Required",
                    "Updates & Priority Assistance",
                    "Complimentary Meals / Refreshments",
                    "Meals + Alternate Flight / Full Refund",
                    "Hotel Room + Transfer + Meals",
                    "Full Refund",
                ],
            )
            r_comment = st.text_area("Your review / tip for future travellers")
            submitted = st.form_submit_button("Submit Review", type="primary")
            if submitted:
                if not r_name.strip() or not r_comment.strip():
                    st.warning("Please enter both your name and review comment.")
                else:
                    save_review({
                        "date": str(dt.date.today()),
                        "name": r_name.strip(),
                        "airline": r_air,
                        "route": r_route.strip().upper(),
                        "rating": r_rate,
                        "delay_minutes": int(r_delay),
                        "compensation_received": r_comp,
                        "comment": r_comment.strip(),
                    })
                    st.success("Thank you! Your review has been saved to passenger_reviews.csv.")
                    st.rerun()

# ---------------------------------------------------------------------------
# TAB 6: Model Performance
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("ML Pipeline & Model Evaluation")
    if bundle is None:
        st.warning("Train models first using the sidebar button.")
    else:
        sm = bundle["summary"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best Classifier", sm.get("best_classifier", "—"))
        m2.metric("Best Regressor", sm.get("best_regressor", "—"))
        m3.metric("K-Means Silhouette", f"{sm.get('silhouette_score', 0):.3f}")
        m4.metric("Training Records", f"{sm.get('records', 0):,}")
        st.caption(f"Last trained: {sm.get('trained_at', 'Unknown')} • Active non-cancelled records: {sm.get('active_records', 0):,}")

        mc1, mc2 = st.columns(2)
        with mc1:
            st.markdown("#### Classification Comparison (Delay ≥ 30 min)")
            cls_df = pd.DataFrame(sm.get("classifier_comparison", []))
            if not cls_df.empty:
                st.dataframe(cls_df, use_container_width=True, hide_index=True)
                fig_cls = px.bar(
                    cls_df.melt(id_vars="model", value_vars=["accuracy", "precision", "recall", "f1_score", "roc_auc"]),
                    x="variable", y="value", color="model", barmode="group",
                    labels={"variable": "Metric", "value": "Score"},
                )
                fig_cls.update_layout(height=300, margin=dict(t=15, b=15), yaxis_range=[0, 1])
                st.plotly_chart(fig_cls, use_container_width=True)

        with mc2:
            st.markdown("#### Regression Comparison (Delay Duration)")
            reg_df = pd.DataFrame(sm.get("regressor_comparison", []))
            if not reg_df.empty:
                st.dataframe(reg_df, use_container_width=True, hide_index=True)
                fig_reg = px.bar(
                    reg_df, x="model", y="mae_min", color="model",
                    labels={"model": "Model", "mae_min": "Mean Absolute Error (min)"},
                )
                fig_reg.update_layout(height=300, margin=dict(t=15, b=15), showlegend=False)
                st.plotly_chart(fig_reg, use_container_width=True)

        fi1, fi2 = st.columns(2)
        with fi1:
            st.markdown("#### Feature Importance (%)")
            fi_df = pd.DataFrame(sm.get("feature_importance", []))
            if not fi_df.empty:
                fig_fi = px.bar(
                    fi_df.sort_values("importance"),
                    x="importance", y="feature", orientation="h",
                    color="importance", color_continuous_scale="Viridis",
                )
                fig_fi.update_layout(height=320, coloraxis_showscale=False, margin=dict(t=10, b=10))
                st.plotly_chart(fig_fi, use_container_width=True)

        with fi2:
            st.markdown("#### Confusion Matrix (Best Classifier)")
            cm = np.array(sm.get("confusion_matrix", [[0, 0], [0, 0]]))
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Pred: On-Time", "Pred: Delayed"],
                y=["Actual: On-Time", "Actual: Delayed"],
                color_continuous_scale="Blues",
            )
            fig_cm.update_layout(height=320, coloraxis_showscale=False, margin=dict(t=10, b=10))
            st.plotly_chart(fig_cm, use_container_width=True)
