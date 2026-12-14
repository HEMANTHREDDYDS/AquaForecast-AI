"""Local baseline: train simple daily water-demand models without Databricks.

The real production model comes from the Databricks notebooks
(notebooks/05-09) and lives in models/, reports/ and data/processed/.
This script never touches those; everything it writes goes under
OUT_DIR (local_baseline/) so it can be compared side by side.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/raw/waterconsumption_rawdata.csv"
OUT_DIR = ROOT / "local_baseline"
MODELS_DIR = OUT_DIR / "models"

FEATURES = [
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "temperature",
    "rain",
    "sun",
    "day_of_week",
    "month",
]
TARGET = "consumption"


def load_daily() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, sep=None, engine="python")
    df.columns = df.columns.str.strip()
    df["Date"] = pd.to_datetime(df["Date"].str.strip(), format="%m/%d/%Y")

    daily = (
        df.groupby("Date")
        .agg(
            consumption=("Consumption", lambda s: s.sum(min_count=1)),
            temperature=("Temperature", "mean"),
            rain=("Rain", "sum"),
            sun=("Sun", "sum"),
        )
        .asfreq("D")
    )
    return daily


def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    out = daily.copy()
    out["lag_1"] = out[TARGET].shift(1)
    out["lag_7"] = out[TARGET].shift(7)
    out["rolling_mean_7"] = out[TARGET].shift(1).rolling(7, min_periods=1).mean()
    out["day_of_week"] = out.index.day_of_week
    out["month"] = out.index.month
    return out.dropna(subset=[TARGET, "lag_1", "lag_7"])


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)),
    }


def main() -> None:
    data = build_features(load_daily())

    # Chronological split: last 20% of days for testing.
    split = int(len(data) * 0.8)
    train, test = data.iloc[:split], data.iloc[split:]
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    candidates = {
        "ridge": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0)
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=42),
    }

    results = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        results[name] = evaluate(model, X_test, y_test)
        print(f"{name:24s} {results[name]}")

    best_name = min(results, key=lambda n: results[n]["mae"])
    best_model = candidates[best_name]
    print(f"\nBest model: {best_name}")

    save_reports(best_model, results, test, X_train, X_test)

    # Refit the winner on all data before saving.
    best_model.fit(data[FEATURES], data[TARGET])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")

    metadata = {
        "model_name": best_name,
        "features": FEATURES,
        "target": "daily_consumption_m3",
        "test_metrics": results[best_name],
        "all_results": results,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
    }
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved model and metadata to {MODELS_DIR}")

    save_forecast_input(load_daily())


def save_reports(model, results, test, X_train, X_test) -> None:
    """Write metrics, predictions and a SHAP chart for the baseline."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    reports = OUT_DIR / "reports"
    (reports / "figures").mkdir(parents=True, exist_ok=True)

    # Test-period predictions from the model trained on the train split only.
    pd.DataFrame(
        {
            "date": test.index.date,
            "actual_demand": test[TARGET].to_numpy(),
            "predicted_demand": model.predict(X_test),
        }
    ).to_csv(reports / "test_predictions.csv", index=False)

    best = results[min(results, key=lambda n: results[n]["mae"])]
    with open(reports / "test_metrics.json", "w") as f:
        json.dump({"MAE": best["mae"], "RMSE": best["rmse"], "R2": best["r2"]}, f, indent=2)

    pd.DataFrame(
        [
            {"Model": name, "MAE": m["mae"], "RMSE": m["rmse"], "R2": m["r2"]}
            for name, m in results.items()
        ]
    ).to_csv(reports / "model_comparison.csv", index=False)

    # Model-agnostic SHAP values on a sample of the test period.
    background = X_train.sample(min(100, len(X_train)), random_state=42)
    explain = X_test.sample(min(200, len(X_test)), random_state=42)
    explainer = shap.Explainer(model.predict, background)
    shap_values = explainer(explain)
    shap.plots.bar(shap_values, max_display=len(FEATURES), show=False)
    plt.title("Mean |SHAP value| per feature")
    plt.tight_layout()
    plt.savefig(reports / "figures/shap_importance.png", dpi=150)
    plt.close("all")

    print(f"Saved dashboard reports to {reports}")


def save_forecast_input(daily: pd.DataFrame) -> None:
    """Write one feature row for the day after the data ends.

    Weather for that day is unknown, so it is left empty; the API
    accepts missing weather values and the model imputes them.
    """
    y = daily[TARGET]
    next_day = daily.index[-1] + pd.Timedelta(days=1)

    row = {
        "lag_1": y.iloc[-1],
        "lag_7": y.iloc[-7],
        "rolling_mean_7": y.iloc[-7:].mean(),
        "temperature": np.nan,
        "rain": np.nan,
        "sun": np.nan,
        "day_of_week": next_day.day_of_week,
        "month": next_day.month,
    }

    out_dir = OUT_DIR / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row])[FEATURES].to_csv(out_dir / "forecast_input.csv", index=False)
    pd.DataFrame([{"forecast_date": next_day.date()}]).to_csv(
        OUT_DIR / "reports/future_forecast.csv", index=False
    )
    print(f"Saved forecast input for {next_day.date()} to {out_dir / 'forecast_input.csv'}")


if __name__ == "__main__":
    main()
