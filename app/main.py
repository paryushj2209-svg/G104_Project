"""FastAPI prediction service for the MP184 champion model."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from mp184.data import FEATURE_COLUMNS, clean_frame

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("mp184.api")

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).resolve().parents[1] / "models/model.joblib"))
model = joblib.load(MODEL_PATH)
app = FastAPI(title="MP184 Picking Time API", version="1.0.0")


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items_in_order: int = Field(..., le=70, description="Order item count; maximum is 70")
    aisle_distance_m: float
    picker_exp_months: float = Field(..., ge=0, description="Picker experience in months")
    shelf_height_m: float
    shift_hour: int
    order_weight_kg: float
    zone_type: str
    shift: str


class PredictionResponse(BaseModel):
    prediction: float


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict_pick_time(request: PredictionRequest) -> PredictionResponse:
    values = clean_frame(pd.DataFrame([request.model_dump()]))
    prediction = float(model.predict(values[FEATURE_COLUMNS])[0])
    logger.info("prediction_created", extra={"prediction": prediction})
    return PredictionResponse(prediction=prediction)

