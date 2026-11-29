"""Data quality checks and deterministic cleaning for MP184."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "items_in_order",
    "aisle_distance_m",
    "picker_exp_months",
    "shelf_height_m",
    "shift_hour",
    "order_weight_kg",
    "zone_type",
    "shift",
]
NUMERIC_FEATURES = [
    "items_in_order",
    "aisle_distance_m",
    "picker_exp_months",
    "shelf_height_m",
    "shift_hour",
    "order_weight_kg",
]
CATEGORICAL_FEATURES = ["zone_type", "shift"]
TARGET = "pick_seconds"
POST_EVENT_COLUMNS = {"pick_time_from_scanner"}
ZONE_ALIASES = {
    "amb.": "ambient",
    "chi.": "chilled",
    "bul.": "bulky",
}


def canonical_zone(value: object) -> object:
    """Normalize storage zone labels to canonical lowercase names."""
    if pd.isna(value):
        return value
    cleaned = str(value).strip().lower()
    return ZONE_ALIASES.get(cleaned, cleaned)


def clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the issues confirmed in train.csv to any matching dataset."""
    data = frame.copy()
    if "zone_type" in data:
        data["zone_type"] = data["zone_type"].map(canonical_zone)
    if "shift" in data:
        data["shift"] = data["shift"].astype("string").str.strip().str.title()

    # Morning shelf heights were entered in centimetres, while the other
    # shifts use metres. The conversion is deliberately gated by shift.
    if {"shift", "shelf_height_m"}.issubset(data.columns):
        morning_cm = data["shift"].eq("Morning") & data["shelf_height_m"].gt(3)
        data.loc[morning_cm, "shelf_height_m"] = (
            data.loc[morning_cm, "shelf_height_m"] / 100.0
        )

    # 999 kg is the typed missing-value marker, not a real order weight.
    if "order_weight_kg" in data:
        data.loc[data["order_weight_kg"].eq(999), "order_weight_kg"] = np.nan
    return data


def clean_training_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove extra exact copies, then apply unit/category/sentinel fixes."""
    return clean_frame(frame.drop_duplicates(keep="first")).reset_index(drop=True)


def _longest_daily_plateau(frame: pd.DataFrame, column: str) -> tuple[int, str, str] | None:
    """Return a constant run spanning adjacent observation dates, if any."""
    if not {"date", column}.issubset(frame.columns):
        return None
    daily = frame.groupby("date", sort=True)[column].agg(["nunique", "first"])
    daily = daily[daily["nunique"].eq(1)]
    best: list[tuple[pd.Timestamp, object]] = []
    run: list[tuple[pd.Timestamp, object]] = []
    previous_date: pd.Timestamp | None = None
    previous_value: object = None
    for raw_date, row in daily.iterrows():
        date = pd.to_datetime(raw_date)
        value = row["first"]
        if (
            run
            and previous_date is not None
            and (date - previous_date).days <= 2
            and value == previous_value
        ):
            run.append((date, value))
        else:
            if len(run) > len(best):
                best = run
            run = [(date, value)]
        previous_date, previous_value = date, value
    if len(run) > len(best):
        best = run
    if len(best) >= 4 and (best[-1][0] - best[0][0]).days >= 5:
        return len(best), best[0][0].date().isoformat(), best[-1][0].date().isoformat()
    return None


def audit_data_issues(
    train: pd.DataFrame, holdout: pd.DataFrame
) -> dict[str, dict[str, object]]:
    """Inspect the supplied train/holdout files and return the seven findings."""
    result: dict[str, dict[str, object]] = {}

    unavailable = [
        c for c in POST_EVENT_COLUMNS if c in train.columns and c not in holdout.columns
    ]
    result["leaking_column"] = {
        "present": bool(unavailable),
        "column": sorted(unavailable)[0] if unavailable else None,
    }

    # Compare shift medians for fields whose order of magnitude changes within
    # a shift, while requiring the other shift medians to remain plausible.
    unit_issue: tuple[str, str, int] | None = None
    for column in [c for c in NUMERIC_FEATURES if c in train.columns]:
        medians = train.groupby("shift", dropna=True)[column].median().dropna()
        if len(medians) < 2:
            continue
        reference = float(medians.median())
        for group, median in medians.items():
            if reference and float(median) / reference >= 20:
                factor = int(round(float(median) / reference / 10) * 10)
                if factor >= 20:
                    unit_issue = (column, str(group), factor)
                    break
        if unit_issue:
            break
    result["unit_mixup"] = {
        "present": unit_issue is not None,
        "column": unit_issue[0] if unit_issue else None,
        "group_value": unit_issue[1] if unit_issue else None,
        "factor": unit_issue[2] if unit_issue else None,
    }

    sentinel = None
    for column in NUMERIC_FEATURES:
        if column not in train.columns:
            continue
        count = int(train[column].eq(999).sum())
        if count:
            sentinel = (column, 999, count)
            break
    result["sentinel_value"] = {
        "present": sentinel is not None,
        "column": sentinel[0] if sentinel else None,
        "value": sentinel[1] if sentinel else None,
        "count": sentinel[2] if sentinel else None,
    }

    extra_copies = int(train.duplicated(keep="first").sum())
    result["duplicate_rows"] = {
        "present": extra_copies > 0,
        "count": extra_copies if extra_copies else None,
    }

    stuck = None
    deduplicated = train.drop_duplicates(keep="first")
    for column in [*NUMERIC_FEATURES, *POST_EVENT_COLUMNS]:
        plateau = _longest_daily_plateau(deduplicated, column)
        if plateau:
            stuck = (column, plateau[1], plateau[2])
            break
    result["stuck_sensor"] = {
        "present": stuck is not None,
        "column": stuck[0] if stuck else None,
        "start_date": stuck[1] if stuck else None,
        "end_date": stuck[2] if stuck else None,
    }

    target_typo_count = 0
    if {TARGET, "pick_time_from_scanner"}.issubset(train.columns):
        scanner = pd.to_numeric(train["pick_time_from_scanner"], errors="coerce")
        target = pd.to_numeric(train[TARGET], errors="coerce")
        target_typo_count = int((target >= scanner * 8).sum())
    result["target_typos"] = {
        "present": target_typo_count > 0,
        "count": target_typo_count if target_typo_count else None,
    }

    if "zone_type" in train:
        levels = {canonical_zone(value) for value in train["zone_type"].dropna()}
        levels.discard("")
    else:
        levels = set()
    result["spelling_variants"] = {
        "present": len(train["zone_type"].dropna().unique()) > len(levels)
        if "zone_type" in train
        else False,
        "column": "zone_type" if len(train["zone_type"].dropna().unique()) > len(levels) else None
        if "zone_type" in train
        else None,
        "true_levels": len(levels) if len(train["zone_type"].dropna().unique()) > len(levels) else None
        if "zone_type" in train
        else None,
    }
    return result


def numeric_feature_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Return only the six numeric, prediction-time monitoring features."""
    return frame.loc[:, [c for c in NUMERIC_FEATURES if c in frame.columns]].copy()

