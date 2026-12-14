from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data/processed/forecast_input.csv"
)

features = {
    key: None if pd.isna(value) else float(value)
    for key, value in df.iloc[0].items()
}

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"features": features},
    timeout=30
)

response.raise_for_status()

print(response.json())