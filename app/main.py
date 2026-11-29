"""FastAPI prediction service for the MP184 champion model."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import time

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from mp184.data import FEATURE_COLUMNS, clean_frame


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON objects for stdout."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in ("event", "prediction", "latency_ms", "zone_type", "shift"):
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        return json.dumps(payload)


class _StdoutJsonHandler(logging.Handler):
    """Write formatted log lines to the active sys.stdout stream."""

    def emit(self, record: logging.LogRecord) -> None:
        sys.stdout.write(self.format(record) + "\n")
        sys.stdout.flush()


def _configure_logger() -> logging.Logger:
    configured = logging.getLogger("mp184.api")
    configured.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    configured.handlers.clear()
    handler = _StdoutJsonHandler()
    handler.setFormatter(JsonFormatter())
    configured.addHandler(handler)
    configured.propagate = False
    return configured


logger = _configure_logger()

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
    started = time.perf_counter()
    values = clean_frame(pd.DataFrame([request.model_dump()]))
    prediction = float(model.predict(values[FEATURE_COLUMNS])[0])
    latency_ms = round((time.perf_counter() - started) * 1000, 3)
    logger.info(
        "prediction_created",
        extra={
            "event": "prediction_created",
            "prediction": round(prediction, 4),
            "latency_ms": latency_ms,
            "zone_type": str(values.loc[0, "zone_type"]),
            "shift": str(values.loc[0, "shift"]),
        },
    )
    return PredictionResponse(prediction=prediction)

