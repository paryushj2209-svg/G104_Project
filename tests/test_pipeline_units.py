import numpy as np
import pandas as pd

from mp184.data import audit_data_issues, clean_frame, clean_training_frame
from mp184.monitoring import chronological_check_split, population_stability_index


def test_clean_frame_fixes_units_sentinel_and_zones():
    df = pd.DataFrame(
        [
            {
                "items_in_order": 10,
                "aisle_distance_m": 120,
                "picker_exp_months": 12,
                "shelf_height_m": 150.0,
                "shift_hour": 9,
                "order_weight_kg": 999.0,
                "zone_type": " amb. ",
                "shift": "morning",
            },
            {
                "items_in_order": 10,
                "aisle_distance_m": 120,
                "picker_exp_months": 12,
                "shelf_height_m": 1.5,
                "shift_hour": 21,
                "order_weight_kg": 8.5,
                "zone_type": "CHI.",
                "shift": "Night",
            },
        ]
    )
    cleaned = clean_frame(df)
    assert cleaned.loc[0, "shelf_height_m"] == 1.5
    assert np.isnan(cleaned.loc[0, "order_weight_kg"])
    assert cleaned.loc[0, "zone_type"] == "ambient"
    assert cleaned.loc[1, "zone_type"] == "chilled"
    assert cleaned.loc[0, "shift"] == "Morning"


def test_clean_training_frame_drops_exact_duplicates():
    row = {
        "record_id": "R1",
        "date": "2026-01-01",
        "items_in_order": 5,
        "aisle_distance_m": 50,
        "picker_exp_months": 10,
        "shelf_height_m": 1.2,
        "shift_hour": 14,
        "order_weight_kg": 4.2,
        "zone_type": "bulky",
        "shift": "Evening",
        "pick_seconds": 210,
    }
    cleaned = clean_training_frame(pd.DataFrame([row, row]))
    assert len(cleaned) == 1


def test_audit_data_issues_detects_expected_problems():
    train = pd.DataFrame(
        [
            {
                "record_id": "R1",
                "date": "2026-01-01",
                "items_in_order": 10,
                "aisle_distance_m": 100,
                "picker_exp_months": 12,
                "shelf_height_m": 150.0,
                "shift_hour": 9,
                "order_weight_kg": 999.0,
                "zone_type": "amb.",
                "shift": "Morning",
                "pick_time_from_scanner": 200,
                "pick_seconds": 202,
            },
            {
                "record_id": "R2",
                "date": "2026-01-02",
                "items_in_order": 12,
                "aisle_distance_m": 110,
                "picker_exp_months": 15,
                "shelf_height_m": 1.5,
                "shift_hour": 22,
                "order_weight_kg": 5.0,
                "zone_type": "chilled",
                "shift": "Night",
                "pick_time_from_scanner": 180,
                "pick_seconds": 182,
            },
            {
                "record_id": "R3",
                "date": "2026-01-03",
                "items_in_order": 8,
                "aisle_distance_m": 90,
                "picker_exp_months": 20,
                "shelf_height_m": 1.3,
                "shift_hour": 16,
                "order_weight_kg": 4.0,
                "zone_type": "bulky",
                "shift": "Evening",
                "pick_time_from_scanner": 160,
                "pick_seconds": 162,
            },
            {
                "record_id": "R4",
                "date": "2026-01-04",
                "items_in_order": 9,
                "aisle_distance_m": 95,
                "picker_exp_months": 18,
                "shelf_height_m": 1.4,
                "shift_hour": 18,
                "order_weight_kg": 6.0,
                "zone_type": "ambient",
                "shift": "Evening",
                "pick_time_from_scanner": 170,
                "pick_seconds": 171,
            },
        ]
    )
    holdout = train.drop(columns=["pick_time_from_scanner", "pick_seconds"]).copy()
    issues = audit_data_issues(train, holdout)
    assert issues["leaking_column"]["present"] is True
    assert issues["leaking_column"]["column"] == "pick_time_from_scanner"
    assert issues["unit_mixup"]["present"] is True
    assert issues["sentinel_value"]["present"] is True
    assert issues["spelling_variants"]["present"] is True


def test_psi_and_chronological_split():
    ref = pd.Series(np.linspace(1, 40, 100))
    same = pd.Series(np.linspace(1, 40, 100))
    shifted = pd.Series(np.linspace(30, 70, 100))
    assert population_stability_index(ref, same) < 0.05
    assert population_stability_index(ref, shifted) > 1.0

    later = pd.DataFrame(
        {"date": ["2026-08-03", "2026-07-01", "2026-07-15", "2026-08-10"], "val": [3, 1, 2, 4]}
    )
    fit_part, check_part = chronological_check_split(later, train_fraction=0.5)
    assert list(fit_part["date"]) == ["2026-07-01", "2026-07-15"]
    assert list(check_part["date"]) == ["2026-08-03", "2026-08-10"]
