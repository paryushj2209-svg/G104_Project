"""Training and inference model definitions."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, TARGET


def _build_regressor(estimator: str, random_state: int, params: dict[str, object]):
    if estimator == "ExtraTreesRegressor":
        return ExtraTreesRegressor(
            n_estimators=int(params.get("n_estimators", 500)),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            max_features=float(params.get("max_features", 1.0)),
            n_jobs=-1,
            random_state=random_state,
        )
    if estimator == "RandomForestRegressor":
        return RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 200)),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            n_jobs=-1,
            random_state=random_state,
        )
    if estimator == "GradientBoostingRegressor":
        return GradientBoostingRegressor(
            n_estimators=int(params.get("n_estimators", 250)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_depth=int(params.get("max_depth", 4)),
            random_state=random_state,
        )
    if estimator == "HistGradientBoostingRegressor":
        return HistGradientBoostingRegressor(
            max_iter=int(params.get("max_iter", 300)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            random_state=random_state,
        )
    if estimator == "Ridge":
        return Ridge(alpha=float(params.get("alpha", 1.0)))
    raise ValueError(f"Unsupported estimator: {estimator}")


def make_model(
    estimator: str = "GradientBoostingRegressor",
    random_state: int = 42,
    **params: object,
) -> Pipeline:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preparation = ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    regressor = _build_regressor(estimator, random_state, params)
    return Pipeline([("preparation", preparation), ("regressor", regressor)])


def fit_model(
    frame,
    estimator: str = "GradientBoostingRegressor",
    random_state: int = 42,
    **params: object,
) -> Pipeline:
    model = make_model(estimator=estimator, random_state=random_state, **params)
    model.fit(frame[FEATURE_COLUMNS], frame[TARGET])
    return model


def predict(model: Pipeline, frame):
    return model.predict(frame[FEATURE_COLUMNS])
