# 💧 AquaForecast AI — Intelligent Water Demand Forecasting

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)
![Databricks](https://img.shields.io/badge/Databricks-Free_Edition-FF3621?style=flat&logo=databricks&logoColor=white)
![Delta Lake](https://img.shields.io/badge/Delta_Lake-Medallion-00ADD4?style=flat&logo=delta&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Tracking_%26_Registry-0194E2?style=flat&logo=mlflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=flat&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat&logo=streamlit&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end machine learning project that forecasts **next-day water demand (m³)** from five years of hourly consumption and weather data. Data engineering, model training, explainability, registration and monitoring run on **Databricks** (Unity Catalog, Delta Lake, MLflow). The champion model is served locally through a **FastAPI** REST API and explored in an interactive **Streamlit** dashboard.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Business Objective](#business-objective)
- [Technology Stack](#technology-stack)
- [Project Architecture](#project-architecture)
- [Dataset](#dataset)
- [Data Engineering](#data-engineering)
- [Machine Learning](#machine-learning)
- [Model Performance](#model-performance)
- [Explainable AI](#explainable-ai)
- [MLOps](#mlops)
- [Automated Workflow](#automated-workflow)
- [Dashboard](#dashboard)
- [REST API](#rest-api)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Limitations](#limitations)
- [License](#license)
- [Author](#author)

---

## Project Overview

| | |
|---|---|
| **Goal** | Predict tomorrow's total water demand (m³) |
| **Data** | 46,031 hourly records, Jan 2016 – Apr 2021, with temperature, rainfall and sunshine |
| **Models compared** | 14 regression models + 2 naive baselines |
| **Champion model** | Lasso Regression (26 engineered features) |
| **Test performance** | MAE **2,082 m³** · RMSE **3,069 m³** · R² **0.833** |
| **Serving** | FastAPI (`/predict`) + Streamlit dashboard |

## Business Objective

Water utilities plan pumping schedules, treatment capacity and reservoir levels a day ahead. Under-forecasting risks supply shortfalls at peak times; over-forecasting wastes energy and chemicals. AquaForecast AI gives operators a reliable, explainable next-day demand estimate, and it flags when model accuracy starts to drift.

## Technology Stack

| Layer | Tools |
|---|---|
| Data platform | Databricks Free Edition (serverless), Unity Catalog, Volumes |
| Storage | Delta Lake (Bronze → Silver → Gold medallion architecture) |
| Processing | PySpark, pandas, NumPy |
| Modelling | scikit-learn, XGBoost, LightGBM, CatBoost |
| Tuning | Optuna (TPE sampler, `TimeSeriesSplit` cross-validation) |
| Explainability | SHAP |
| MLOps | MLflow experiment tracking, Unity Catalog Model Registry, Databricks Jobs |
| Serving | FastAPI, Uvicorn, Pydantic |
| Visualisation | Streamlit, Plotly, Matplotlib, Seaborn |
| Testing | pytest |

## Project Architecture

```mermaid
flowchart LR
    RAW["Raw CSV<br/>hourly consumption + weather"]

    subgraph DBX["Databricks Free Edition · Unity Catalog: aquaforecast"]
        direction LR
        VOL[("Volume<br/>bronze.raw_data")]
        BRONZE[("Bronze<br/>water_consumption")]
        SILVER[("Silver<br/>daily_consumption")]
        GOLD[("Gold<br/>training_features")]
        TRAIN["Train 14 models<br/>+ 2 naive baselines"]
        TUNE["Optuna tuning<br/>TimeSeriesSplit CV"]
        SHAP["SHAP<br/>explainability"]
        REG["UC Model Registry<br/>alias: Champion"]
        FC["Next-day forecast"]
        MON["Monitoring<br/>rolling 30-day MAE"]
        MLF[["MLflow<br/>experiments"]]
        ART[("Volume<br/>ml.artifacts")]

        VOL --> BRONZE --> SILVER --> GOLD --> TRAIN --> TUNE --> SHAP --> REG
        GOLD --> FC --> MON
        TRAIN -. logs runs .-> MLF
        TUNE -- best_model.joblib<br/>metadata · reports --> ART
        SHAP --> ART
        FC --> ART
    end

    subgraph LOCAL["Local serving · this repository"]
        direction LR
        FILES[("models/ · reports/<br/>data/processed/")]
        API["FastAPI<br/>/health · /features · /predict"]
        UI["Streamlit dashboard<br/>4 pages"]
        FILES --> API --> UI
        FILES --> UI
    end

    RAW --> VOL
    ART == "databricks fs cp" ==> FILES
```

**How it works**

1. **Ingest:** the raw CSV is uploaded to a Unity Catalog volume and loaded into a **Bronze** Delta table with ingestion metadata.
2. **Clean:** the **Silver** layer validates types, removes invalid hours, negative values and duplicates, then aggregates hourly readings into daily demand.
3. **Engineer features:** the **Gold** layer builds 26 leakage-safe features: calendar and cyclical encodings, demand lags, rolling statistics and lagged weather.
4. **Train & select:** 16 candidates are tracked in **MLflow** on a chronological 70 / 15 / 15 split. Optuna then tries to beat the best model with a tuned Random Forest or XGBoost.
5. **Explain & register:** SHAP explains the champion, which is registered in the **Unity Catalog Model Registry** with the `Champion` alias.
6. **Forecast & monitor:** a scheduled **Databricks Job** refreshes the data, produces the next-day forecast and checks for accuracy drift.
7. **Serve:** the model artifacts are pulled into this repo, served by **FastAPI**, and visualised in **Streamlit**.

## Dataset

| Property | Value |
|---|---|
| File | `data/raw/waterconsumption_rawdata.csv` |
| Granularity | Hourly → aggregated to daily |
| Period | 1 Jan 2016 – 1 Apr 2021 (1,918 days) |
| Rows | 46,031 |
| Columns | `Date`, `Time`, `Consumption`, `Temperature`, `Rain`, `Sun` |
| Target | `demand_m3`: total daily consumption |

## Data Engineering

| Notebook | Layer | What it does |
|---|---|---|
| [`00_project_setup`](notebooks/00_project_setup.ipynb) | Setup | Creates the `aquaforecast` catalog, the `bronze` / `silver` / `gold` / `ml` schemas and the volumes |
| [`01_bronze_ingestion`](notebooks/01_bronze_ingestion.ipynb) | 🥉 Bronze | Loads the raw CSV as strings, adds `ingestion_timestamp` and `source_file`, writes a Delta table |
| [`02_silver_cleaning`](notebooks/02_silver_cleaning.ipynb) | 🥈 Silver | Parses dates and numbers, drops invalid hours, nulls negative readings, de-duplicates, aggregates to daily demand. A day only counts if all 24 hours are present. |
| [`03_exploratory_analysis`](notebooks/03_exploratory_analysis.ipynb) | EDA | Trend, distribution, correlation heatmap, temperature effect, monthly and weekday seasonality. Uses only the first 70% of the data to avoid look-ahead bias. |
| [`04_gold_features`](notebooks/04_gold_features.ipynb) | 🥇 Gold | Builds the 26 model features listed below |

**Engineered features (26)**

- **Calendar:** `day_of_week`, `month`, `day_of_year`, `is_weekend`, plus `sin` / `cos` encodings of month and weekday
- **Demand lags:** `lag_1`, `lag_2`, `lag_3`, `lag_7`, `lag_14`, `lag_30`
- **Rolling statistics:** mean and standard deviation over 7, 14 and 30 days, computed only on past values
- **Lagged weather:** previous-day mean, max and min temperature, rainfall, sunshine, and a 7-day rolling temperature

## Machine Learning

| Notebook | What it does |
|---|---|
| [`05_regression_training`](notebooks/05_regression_training.ipynb) | Chronological 70 / 15 / 15 train / validation / test split. Trains 14 models and 2 naive baselines, each logged as an MLflow run. |
| [`06_model_optimisation`](notebooks/06_model_optimisation.ipynb) | Optuna search (20 trials) over Random Forest and XGBoost with `TimeSeriesSplit` CV. Keeps the tuned model only if it beats the best baseline. Refits on train + validation and evaluates once on the test set. |

**Models compared:** Simple Linear, Multiple Linear, Polynomial, Ridge, Lasso, Elastic Net, KNN, SVR, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM, CatBoost, plus the *Naive Yesterday* and *Naive Last Week* baselines.

Every model runs inside a scikit-learn `Pipeline` with median imputation, plus scaling for distance-based and linear models. This makes the saved artifact self-contained.

## Model Performance

**Validation leaderboard (top 8 of 16)**

| Rank | Model | MAE (m³) | RMSE (m³) | R² |
|---:|---|---:|---:|---:|
| 1 | **Lasso Regression** | **1,985.3** | **2,808.2** | **0.861** |
| 2 | Multiple Linear Regression | 1,985.5 | 2,808.4 | 0.861 |
| 3 | Ridge Regression | 1,985.9 | 2,809.0 | 0.861 |
| 4 | Elastic Net | 2,013.0 | 2,866.4 | 0.856 |
| 5 | LightGBM | 2,061.4 | 3,067.2 | 0.835 |
| 6 | Gradient Boosting | 2,012.0 | 3,081.7 | 0.833 |
| 7 | XGBoost | 2,109.3 | 3,200.2 | 0.820 |
| 8 | Naive Yesterday (baseline) | 2,382.0 | 3,236.6 | 0.816 |

The full leaderboard is in [`reports/model_comparison.csv`](reports/model_comparison.csv).

**Held-out test set (276 days, 22 Jun 2020 – 1 Apr 2021)**

| Metric | Value |
|---|---:|
| MAE | 2,082.0 m³ |
| RMSE | 3,069.3 m³ |
| R² | 0.833 |

The champion cuts validation RMSE by **13%** compared with the naive "same as yesterday" forecast.

![Actual vs predicted demand on the test set](reports/figures/actual_vs_predicted.png)

![Validation RMSE for all models](reports/figures/model_comparison.png)

## Explainable AI

[`07_explainable_ai`](notebooks/07_explainable_ai.ipynb) uses a model-agnostic SHAP permutation explainer to show which features drive the forecasts. It produces bar, beeswarm and waterfall plots.

![SHAP feature importance](reports/figures/shap_importance.png)

> Feature importance describes model behaviour, not necessarily causal effects.

## MLOps

| Notebook | What it does |
|---|---|
| [`08_model_registration`](notebooks/08_model_registration.ipynb) | Logs the champion with an inferred signature and registers it in Unity Catalog as `aquaforecast.ml.water_demand_model`, with the `Champion` alias |
| [`09_demand_forecasting`](notebooks/09_demand_forecasting.ipynb) | Builds tomorrow's feature row from recent history, predicts demand and writes `gold.future_forecast` |
| [`10_model_monitoring`](notebooks/10_model_monitoring.ipynb) | Tracks a rolling 30-day MAE and raises **INVESTIGATE** when it exceeds 1.25× the reference error |

## Automated Workflow

The production steps run as the **`AquaForecast_Daily_Pipeline`** Databricks Job on serverless compute: Bronze ingestion → Silver cleaning → Gold features → Demand forecasting → Model monitoring.

![Databricks daily pipeline run](docs/images/databricks_daily_pipeline.png)

## Dashboard

The Streamlit dashboard ([`app/dashboard.py`](app/dashboard.py)) has four pages.

**Overview:** test metrics and actual vs predicted demand.
![Dashboard overview](docs/images/dashboard_overview.png)

**Model Comparison:** the regression leaderboard.
![Model leaderboard](docs/images/dashboard_model_leaderboard.png)

**Validation RMSE by model.**
![RMSE by model](docs/images/dashboard_rmse_by_model.png)

**Demand Prediction:** next-day forecast through the API, with editable weather inputs for sensitivity testing.
![Demand prediction](docs/images/dashboard_demand_prediction.png)

**Explainable AI:** SHAP feature importance (shown above).

## REST API

[`app/api.py`](app/api.py) loads `models/best_model.joblib` and validates every request against the feature list in `models/model_metadata.json`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status and model name |
| `GET` | `/features` | The 26 features the model expects |
| `POST` | `/predict` | Next-day demand in m³ |

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"lag_1": 60935, "lag_7": 60014, "...": "..."}}'
# {"predicted_demand_m3": 60998.62, "model": "Lasso_Regression"}
```

The API rejects requests with missing features, missing demand history (`lag_1`, `lag_7`) or infinite values. Other missing values are imputed by the model pipeline. Interactive docs are at `http://127.0.0.1:8000/docs`.

## Project Structure

```text
AquaForecast-AI/
├── app/
│   ├── api.py                    # FastAPI service
│   └── dashboard.py              # Streamlit dashboard
├── data/
│   ├── raw/                      # Source CSV
│   └── processed/                # Next-day feature row (forecast_input.csv)
├── docs/images/                  # README screenshots
├── models/
│   ├── best_model.joblib         # Champion pipeline (Lasso)
│   ├── model_metadata.json       # Feature list, target, horizon
│   └── *.joblib                  # All 14 trained candidates
├── notebooks/                    # Databricks notebooks 00–10
├── reports/
│   ├── figures/                  # Charts (actual vs predicted, RMSE, SHAP)
│   ├── model_comparison.csv
│   ├── test_metrics.json
│   ├── test_predictions.csv
│   └── future_forecast.csv
├── src/
│   ├── inspect_data.py           # Raw-data sanity checks
│   ├── linear_regression_scratch.py  # Gradient-descent regression from scratch
│   ├── test_api_client.py        # Example API client
│   └── train_model.py            # Optional local baseline (writes to local_baseline/)
├── tests/
│   └── test_regression.py
└── requirements.txt
```

## How to Run

**Prerequisites:** Python 3.12. Some packages, such as CatBoost, don't yet ship wheels for newer Python versions.

```bash
# 1. Clone and set up the environment
git clone https://github.com/HEMANTHREDDYDS/AquaForecast-AI.git
cd AquaForecast-AI
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Start the API (terminal 1)
python -m uvicorn app.api:app --reload

# 3. Start the dashboard (terminal 2)
streamlit run app/dashboard.py        # opens http://localhost:8501

# 4. Try a prediction and run the tests (terminal 3)
python src/test_api_client.py
python -m pytest tests/ -v
```

> `scikit-learn` is pinned to **1.7.2**, the version the model was trained with on Databricks. Other versions can fail to load `best_model.joblib`.

**Reproducing the Databricks pipeline:** import the notebooks in `notebooks/` into a Databricks workspace, upload the CSV to `/Volumes/aquaforecast/bronze/raw_data/`, and run them in order from `00` to `10`. To refresh the local artifacts afterwards, run:

```bash
databricks fs cp -r dbfs:/Volumes/aquaforecast/ml/artifacts ./artifacts
```

## Limitations

- **Historical forecast:** the data ends on 1 Apr 2021, so the "next day" forecast is for 2 Apr 2021, not today.
- **Weather inputs are lagged:** the model uses the previous day's weather rather than a weather forecast. Editing them in the dashboard is a sensitivity test, not a validated scenario.
- **Rolling features in the forecast row:** the current `forecast_input.csv` leaves the six rolling statistics empty, so the pipeline fills them with training medians. Fixing this in `09_demand_forecasting` would make the live forecast more accurate.
- **Single horizon:** only one-day-ahead forecasts. Multi-day forecasting would need a recursive or direct multi-output approach.

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Hemanth Kumar Reddy Bogathi**, Data Engineer & AI/ML Engineer · MSc Data Science

[![GitHub](https://img.shields.io/badge/GitHub-HEMANTHREDDYDS-181717?style=flat&logo=github&logoColor=white)](https://github.com/HEMANTHREDDYDS)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Hemanth_Kumar_Reddy_Bogathi-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/hemanth-kumar-reddy-bogathi-70314821b/)
[![Portfolio](https://img.shields.io/badge/Portfolio-portfoliohkr.vercel.app-000000?style=flat&logo=vercel&logoColor=white)](https://portfoliohkr.vercel.app)

- GitHub: https://github.com/HEMANTHREDDYDS
- LinkedIn: https://www.linkedin.com/in/hemanth-kumar-reddy-bogathi-70314821b/
- Project repository: https://github.com/HEMANTHREDDYDS/AquaForecast-AI
