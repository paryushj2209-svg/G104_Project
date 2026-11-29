"""Drift and evaluation calculations used by the reproducible pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from .data import NUMERIC_FEATURES, TARGET


def population_stability_index(
    reference: pd.Series, comparison: pd.Series, bins: int = 10
) -> float:
    """Calculate PSI using reference quantile cut points and 0.0001 smoothing."""
    reference = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    comparison = pd.to_numeric(comparison, errors="coerce").dropna().to_numpy()
    if not len(reference) or not len(comparison):
        raise ValueError("PSI requires non-empty reference and comparison values")
    quantiles = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges = np.unique(quantiles)
    if len(edges) < 2:
        edges = np.array([-np.inf, np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    reference_counts = np.histogram(reference, bins=edges)[0].astype(float)
    comparison_counts = np.histogram(comparison, bins=edges)[0].astype(float)
    eps = 0.0001
    expected = (reference_counts + eps) / (len(reference) + eps * len(reference_counts))
    actual = (comparison_counts + eps) / (len(comparison) + eps * len(comparison_counts))
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_by_feature(reference: pd.DataFrame, comparison: pd.DataFrame) -> dict[str, float]:
    """Compute 10-bin PSI for each numeric prediction-time feature."""
    return {
        column: population_stability_index(reference[column], comparison[column], bins=10)
        for column in NUMERIC_FEATURES
    }


def mae(actual, predicted) -> float:
    """Compute Mean Absolute Error in seconds."""
    return float(mean_absolute_error(actual, predicted))


def mae_by_group(frame: pd.DataFrame, predictions, group: str = "shift") -> dict[str, float]:
    """Compute MAE separately for each category of the specified grouping column."""
    scored = frame[[group, TARGET]].copy()
    scored["prediction"] = predictions
    return {
        str(value): mae(part[TARGET], part["prediction"])
        for value, part in scored.groupby(group, sort=False)
    }


def chronological_check_split(frame: pd.DataFrame, train_fraction: float = 0.7):
    """Sort rows by date and split into early training slice and late check slice."""
    ordered = frame.sort_values("date", kind="mergesort").reset_index(drop=True)
    split_index = int(len(ordered) * train_fraction)
    return ordered.iloc[:split_index].copy(), ordered.iloc[split_index:].copy()

