# UrbanFlow AI - FastAPI Application

from datetime import timezone
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, AwareDatetime, field_validator


from pathlib import Path
import json

import xgboost as xgb
from fastapi import FastAPI


# Locate the project directory relative to this application file.
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "Models"

# Load the trained XGBoost forecasting model.
model = xgb.XGBRegressor()
model.load_model(
    str(MODEL_DIR / "urbanflow_xgboost_candidate.json")
)

# Load the original training configuration.
with open(
    MODEL_DIR / "urbanflow_xgboost_metadata.json",
    encoding="utf-8"
) as file:
    metadata = json.load(file)

# Ensure the model and metadata are compatible.
assert model.get_booster().feature_names == metadata["feature_order"]

# Initialize the FastAPI application.
app = FastAPI(
    title="UrbanFlow AI",
    description="NYC Zone-Level Taxi Demand Forecasting API",
    version="1.0.0"
)


@app.get("/health")
def health_check():
    """Confirm that the forecasting API and model are available."""

    return {
        "status": "healthy",
        "model": "XGBoost",
        "input_features": len(metadata["feature_order"]),
        "interval_minutes": metadata["interval_minutes"]
    }


# Restore the training-derived taxi zone categories.
FEATURE_ORDER = metadata["feature_order"]
ZONE_CATEGORIES = metadata["zone_categories"]
KNOWN_ZONES = frozenset(int(zone) for zone in ZONE_CATEGORIES)

PickupCount = Annotated[int, Field(ge=0, strict=True)]


# Validate incoming forecasting requests.
class ForecastRequest(BaseModel):
    zone_id: int = Field(strict=True)
    forecast_time_utc: AwareDatetime
    historical_pickups: list[PickupCount] = Field(
        min_length=336, max_length=336
    )

    @field_validator("zone_id")
    @classmethod
    def validate_zone(cls, value):
        if value not in KNOWN_ZONES:
            raise ValueError("Unknown taxi zone ID.")
        return value

    @field_validator("forecast_time_utc")
    @classmethod
    def validate_time(cls, value):
        value = value.astimezone(timezone.utc)

        if value.minute not in (0, 30) or value.second or value.microsecond:
            raise ValueError("Forecast time must align to 30 minutes.")

        return value


# Define the forecasting response structure.
class ForecastResponse(BaseModel):
    zone_id: int
    forecast_time_utc: AwareDatetime
    predicted_pickups: float = Field(ge=0)
    interval_minutes: Literal[30] = 30
    model_name: Literal["XGBoost"] = "XGBoost"


def build_features(request: ForecastRequest) -> pd.DataFrame:
    """Reconstruct the original 17 XGBoost forecasting features."""

    local_time = pd.Timestamp(
        request.forecast_time_utc
    ).tz_convert("America/New_York")

    day = local_time.day_of_week
    slot = local_time.hour * 2 + local_time.minute // 30
    history = np.asarray(request.historical_pickups, dtype=np.float64)

    features = {
        "hour": local_time.hour,
        "day_of_week": day,
        "month": local_time.month,
        "is_weekend": int(day >= 5),
        "half_hour_slot": slot,
        "slot_sin": np.sin(2 * np.pi * slot / 48),
        "slot_cos": np.cos(2 * np.pi * slot / 48),
        "day_sin": np.sin(2 * np.pi * day / 7),
        "day_cos": np.cos(2 * np.pi * day / 7),
        "lag_1": history[-1],
        "lag_2": history[-2],
        "lag_48": history[-48],
        "lag_336": history[-336],
        "rolling_mean_3": history[-3:].mean(),
        "rolling_mean_6": history[-6:].mean(),
        "rolling_mean_48": history[-48:].mean(),
        "PULocationID": request.zone_id
    }

    model_input = pd.DataFrame([features], columns=FEATURE_ORDER)

    model_input["PULocationID"] = pd.Categorical(
        model_input["PULocationID"],
        categories=ZONE_CATEGORIES
    )

    return model_input


# Enable the saved model's categorical feature handling.
model.set_params(enable_categorical=True)


@app.post("/predict", response_model=ForecastResponse)
def predict_demand(request: ForecastRequest):
    """Predict pickup demand for the requested 30-minute interval."""

    model_input = build_features(request)

    prediction = max(
        float(model.predict(model_input)[0]), 0.0
    )

    return ForecastResponse(
        zone_id=request.zone_id,
        forecast_time_utc=request.forecast_time_utc,
        predicted_pickups=prediction
    )

