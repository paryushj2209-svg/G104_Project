"""Compare configured regression models on a chronological holdout.

Run from the repository root with ``python test_models.py``. The configured
training CSV must be available locally (for DVC-managed data, materialize it
before running this script).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mp184.data import FEATURE_COLUMNS, TARGET, clean_training_frame  # noqa: E402
from mp184.modeling import make_model  # noqa: E402


def _load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or "model" not in config or "paths" not in config:
        raise ValueError(f"Invalid pipeline configuration: {config_path}")
    return config


def _chronological_split(
    frame: pd.DataFrame, test_fraction: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    if "date" not in frame.columns:
        raise ValueError("Training data must contain a 'date' column for the split")

    ordered = frame.assign(_parsed_date=pd.to_datetime(frame["date"], errors="raise"))
    ordered = ordered.sort_values("_parsed_date", kind="mergesort").drop(
        columns="_parsed_date"
    )
    split_index = int(len(ordered) * (1 - test_fraction))
    if split_index < 1 or split_index >= len(ordered):
        raise ValueError("Not enough rows to create non-empty train and test sets")
    return ordered.iloc[:split_index].copy(), ordered.iloc[split_index:].copy()


def _configured_models(config: dict[str, Any]) -> dict[str, Any]:
    model_settings = config["model"]
    random_state = int(model_settings.get("random_state", 42))
    models: dict[str, Any] = {}

    for candidate in model_settings.get("candidates", []):
        name = str(candidate["name"])
        estimator = str(candidate["estimator"])
        params = {
            key: value
            for key, value in candidate.items()
            if key not in {"name", "estimator"}
        }
        models[name] = make_model(
            estimator=estimator, random_state=random_state, **params
        )

    # Ridge supplies the project's shared preprocessing pipeline; replace only
    # its final estimator to add an ordinary least-squares linear baseline.
    linear = make_model(estimator="Ridge", random_state=random_state)
    linear.set_params(regressor=LinearRegression())
    models["linear_regression"] = linear
    return models


def compare_models(
    data_path: Path,
    config_path: Path = PROJECT_ROOT / "params.yaml",
    test_fraction: float = 0.2,
) -> pd.DataFrame:
    """Train configured regressors and return holdout metrics, best first."""
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Training data not found: {data_path}. Materialize the DVC data or "
            "pass an existing CSV with --data."
        )

    config = _load_config(config_path)
    raw = pd.read_csv(data_path)
    required = {*FEATURE_COLUMNS, TARGET, "date"}
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"Training data is missing required columns: {missing}")

    cleaned = clean_training_frame(raw)
    train, test = _chronological_split(cleaned, test_fraction)
    x_train, y_train = train[FEATURE_COLUMNS], train[TARGET]
    x_test, y_test = test[FEATURE_COLUMNS], test[TARGET]

    rows: list[dict[str, Any]] = []
    for name, model in _configured_models(config).items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        mse = float(mean_squared_error(y_test, predictions))
        rows.append(
            {
                "model": name,
                "mse": mse,
                "rmse": float(np.sqrt(mse)),
                "mae": float(mean_absolute_error(y_test, predictions)),
                "r2": float(r2_score(y_test, predictions)),
            }
        )

    return pd.DataFrame(rows).sort_values("mae", ascending=True).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        help="Training CSV (defaults to the train path in params.yaml)",
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "params.yaml"
    )
    parser.add_argument(
        "--test-fraction", type=float, default=0.2,
        help="Fraction of latest dated rows reserved for evaluation (default: 0.2)",
    )
    args = parser.parse_args()

    config = _load_config(args.config)
    data_path = args.data or (args.config.resolve().parent / config["paths"]["train"])
    results = compare_models(data_path, args.config, args.test_fraction)
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(results.to_string(index=False, na_rep="N/A", float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
