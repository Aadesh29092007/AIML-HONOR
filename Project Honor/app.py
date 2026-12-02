"""Interactive Streamlit demo for the Smart Delivery ETA project."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from delivery_eta.config import HUB_LATITUDE, HUB_LONGITUDE, MODEL_DIR, PROCESSED_DATA_DIR, PLOT_DIR
from delivery_eta.routing import optimize_route
from delivery_eta.stats_ml import predict_one

st.set_page_config(page_title="Smart Delivery ETA", page_icon="🛵", layout="wide")
st.title("Smart Delivery Management")
st.caption("Educational prototype using synthetic courier, traffic, and weather data.")

model_path = MODEL_DIR / "eta_model.joblib"
training_path = PROCESSED_DATA_DIR / "training_table.csv"
if not model_path.exists() or not training_path.exists():
    st.warning("Project model/data not found. Run `python scripts/run_pipeline.py` in the project terminal first.")
    st.stop()

model = joblib.load(model_path)
data = pd.read_csv(training_path)

st.subheader("1. Predict delivery time")
left, right = st.columns(2)
with left:
    distance = st.slider("Delivery distance (km)", min_value=0.5, max_value=20.0, value=5.0, step=0.5)
    traffic = st.slider("Traffic level (0 = low, 10 = heavy)", min_value=0.0, max_value=10.0, value=4.5, step=0.5)
    hour = st.slider("Order hour", min_value=0, max_value=23, value=18)
with right:
    weather = st.selectbox("Weather condition", ["clear", "cloudy", "rain", "windy"])
    weather_score = st.slider("Weather severity (0–1)", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
    initial_speed = st.slider("Initial courier speed (km/h)", min_value=5.0, max_value=55.0, value=25.0, step=1.0)
peak_hour = int(hour in (8, 9, 10, 17, 18, 19, 20))

if st.button("Predict ETA", type="primary"):
    eta = predict_one(model, distance, peak_hour, traffic, weather_score, initial_speed, hour, weather)
    st.metric("Estimated delivery duration", f"{eta:.1f} minutes")
    if eta <= 60:
        st.success("Estimated delivery is within the sample 60-minute service target.")
    else:
        st.warning("Estimated delivery may exceed the sample 60-minute service target.")

st.divider()
st.subheader("2. Optimize a demonstration courier route")
number_of_stops = st.slider("Number of sample delivery stops", min_value=2, max_value=15, value=8)
if st.button("Optimize sample route"):
    sample = data.head(number_of_stops)
    coordinates = np.vstack(
        [[HUB_LATITUDE, HUB_LONGITUDE], sample[["destination_lat", "destination_lon"]].to_numpy(dtype=float)]
    )
    route, before, after = optimize_route(coordinates)
    m1, m2, m3 = st.columns(3)
    m1.metric("Initial route", f"{before:.2f} km")
    m2.metric("Optimized route", f"{after:.2f} km")
    m3.metric("Distance saved", f"{before - after:.2f} km")
    st.write("Visit order: Hub → " + " → ".join(str(int(x)) for x in route[1:-1]) + " → Hub")
    ordered = coordinates[route]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ordered[:, 1], ordered[:, 0], marker="o", linewidth=1.8)
    ax.scatter(coordinates[0, 1], coordinates[0, 0], marker="s", s=100, label="Hub")
    for stop_index, point in enumerate(coordinates[1:], start=1):
        ax.annotate(str(stop_index), (point[1], point[0]), xytext=(4, 4), textcoords="offset points")
    ax.set_title("Optimized route for selected demo stops")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend()
    ax.grid(alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

st.divider()
st.subheader("3. Sample project analytics")
col1, col2, col3 = st.columns(3)
col1.metric("Orders in synthetic dataset", f"{len(data):,}")
col2.metric("Average observed duration", f"{data['actual_duration_min'].mean():.1f} min")
col3.metric("Sample SLA completion", f"{100 * data['service_level_met'].mean():.1f}%")
plot_path = PLOT_DIR / "eta_diagnostics.png"
if plot_path.exists():
    st.image(str(plot_path), use_container_width=True)
