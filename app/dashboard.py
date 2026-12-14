from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import json

ROOT = Path(__file__).resolve().parents[1]

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="AquaForecast AI",
    page_icon="💧",
    layout="wide"
)

st.title("💧 AquaForecast AI")

st.caption(
    "Intelligent Water Demand Forecasting Platform"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Model Comparison",
        "Demand Prediction",
        "Explainable AI"
    ]
)


if page == "Overview":

    df = pd.read_csv(
        ROOT / "reports/test_predictions.csv"
    )

    df["date"] = pd.to_datetime(df["date"])

    with open(
        ROOT / "reports/test_metrics.json"
    ) as f:

        metrics = json.load(f)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Test MAE",
        f"{metrics['MAE']:.2f} m³"
    )

    c2.metric(
        "Test RMSE",
        f"{metrics['RMSE']:.2f} m³"
    )

    c3.metric(
        "Test R²",
        f"{metrics['R2']:.3f}"
    )

    fig = px.line(
        df,
        x="date",
        y=[
            "actual_demand",
            "predicted_demand"
        ],
        title="Actual vs Predicted Demand"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.dataframe(df.tail(20))


elif page == "Model Comparison":

    df = pd.read_csv(
        ROOT / "reports/model_comparison.csv"
    )

    st.subheader("Regression Model Leaderboard")

    st.dataframe(
        df.sort_values("RMSE"),
        width="stretch"
    )

    fig = px.bar(
        df.sort_values("RMSE"),
        x="Model",
        y="RMSE",
        title="Validation RMSE by Model"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


elif page == "Demand Prediction":

    st.subheader("Next-Day Demand Prediction")

    data = pd.read_csv(
        ROOT / "data/processed/forecast_input.csv"
    )

    forecast = pd.read_csv(
        ROOT / "reports/future_forecast.csv"
    )

    st.write(
        "Forecast date:",
        forecast.iloc[0]["forecast_date"]
    )

    st.caption(
        "Historical dataset forecast. "
        "Weather inputs refer to the previous day."
    )

    features = {
        key: None if pd.isna(value) else float(value)
        for key, value in data.iloc[0].items()
    }

    if features["temperature_mean_lag_1"] is not None:

        features["temperature_mean_lag_1"] = (
            st.number_input(
                "Previous-day mean temperature (°C)",
                value=features[
                    "temperature_mean_lag_1"
                ]
            )
        )

    if features["rainfall_lag_1"] is not None:

        features["rainfall_lag_1"] = (
            st.number_input(
                "Previous-day rainfall (source units)",
                min_value=0.0,
                value=features["rainfall_lag_1"]
            )
        )

    st.caption(
        "Edited inputs are sensitivity experiments, "
        "not physically validated weather scenarios."
    )

    if st.button("Predict Water Demand"):

        try:

            response = requests.post(
                f"{API_URL}/predict",
                json={"features": features},
                timeout=30
            )

            response.raise_for_status()

            result = response.json()

            st.metric(
                "Predicted Demand",
                f"{result['predicted_demand_m3']:,.2f} m³"
            )

            st.write(
                "Model:", result["model"]
            )

        except requests.RequestException as error:

            st.error(
                f"Prediction failed: {error}"
            )


elif page == "Explainable AI":

    st.subheader("SHAP Feature Importance")

    st.image(
        str(
            ROOT /
            "reports/figures/shap_importance.png"
        )
    )

    st.info(
        "Feature importance describes model behaviour, "
        "not necessarily causal effects."
    )