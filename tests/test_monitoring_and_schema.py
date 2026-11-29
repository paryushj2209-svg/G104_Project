"""Additional unit tests for monitoring metrics, feature views, and schema bounds."""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from app.main import PredictionRequest
from mp184.data import NUMERIC_FEATURES, numeric_feature_view
from mp184.monitoring import mae_by_group


def test_numeric_feature_view_excludes_leaking_and_target_columns():
    df = pd.DataFrame(
        [
            {
                "record_id": "R1",
                "items_in_order": 5,
                "aisle_distance_m": 60.0,
                "picker_exp_months": 12.0,
                "shelf_height_m": 1.4,
                "shift_hour": 10,
                "order_weight_kg": 7.5,
                "zone_type": "ambient",
                "shift": "Morning",
                "pick_time_from_scanner": 190.0,
                "pick_seconds": 192.0,
            }
        ]
    )
    view = numeric_feature_view(df)
    assert list(view.columns) == NUMERIC_FEATURES
    assert "pick_time_from_scanner" not in view.columns
    assert "pick_seconds" not in view.columns


def test_mae_by_group_computes_shift_errors():
    frame = pd.DataFrame(
        {
            "shift": ["Morning", "Evening", "Morning", "Night"],
            "pick_seconds": [100.0, 200.0, 150.0, 300.0],
        }
    )
    preds = [110.0, 190.0, 140.0, 320.0]
    grouped = mae_by_group(frame, preds)
    assert grouped["Morning"] == pytest.approx(10.0)
    assert grouped["Evening"] == pytest.approx(10.0)
    assert grouped["Night"] == pytest.approx(20.0)


def test_prediction_request_boundary_validation():
    base = {
        "items_in_order": 70,
        "aisle_distance_m": 100.0,
        "picker_exp_months": 0.0,
        "shelf_height_m": 1.2,
        "shift_hour": 8,
        "order_weight_kg": 4.0,
        "zone_type": "ambient",
        "shift": "Morning",
    }
    valid = PredictionRequest(**base)
    assert valid.items_in_order == 70
    assert valid.picker_exp_months == 0.0

    with pytest.raises(ValidationError):
        PredictionRequest(**{**base, "items_in_order": 71})

    with pytest.raises(ValidationError):
        PredictionRequest(**{**base, "picker_exp_months": -0.1})
