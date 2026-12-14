from pathlib import Path
from typing import Optional

import json
import joblib
import pandas as pd
import numpy as np

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]

model = joblib.load(
    ROOT / "models/best_model.joblib"
)

with open(
    ROOT / "models/model_metadata.json"
) as f:

    metadata = json.load(f)

FEATURES = metadata["features"]

app = FastAPI(
    title="AquaForecast AI",
    version="1.0.0"
)


class PredictionRequest(BaseModel):

    features: dict[str, Optional[float]]


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": metadata["model_name"]
    }


@app.get("/features")
def get_features():

    return {"features": FEATURES}


@app.post("/predict")
def predict(request: PredictionRequest):

    missing = [
        feature for feature in FEATURES
        if feature not in request.features
    ]

    if missing:

        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing
            }
        )

    if any(
        request.features[key] is None
        for key in ["lag_1", "lag_7"]
    ):

        raise HTTPException(
            status_code=422,
            detail="Required demand history missing"
        )

    data = pd.DataFrame(
        [request.features]
    )[FEATURES]

    data = data.astype(float)

    if np.isinf(data.to_numpy()).any():

        raise HTTPException(
            status_code=422,
            detail="Infinite values not allowed"
        )

    prediction = float(
        model.predict(data)[0]
    )

    if not np.isfinite(prediction):

        raise HTTPException(
            status_code=500,
            detail="Invalid model prediction"
        )

    return {
        "predicted_demand_m3": prediction,
        "model": metadata["model_name"]
    }