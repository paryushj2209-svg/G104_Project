"""Training and inference model definitions."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES


def make_model(
    random_state: int = 184,
    n_estimators: int = 500,
    min_samples_leaf: int = 1,
) -> Pipeline:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preparation = ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    regressor = ExtraTreesRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features=1.0,
        n_jobs=-1,
        random_state=random_state,
    )
    return Pipeline([("preparation", preparation), ("regressor", regressor)])


def fit_model(
    frame,
    random_state: int = 184,
    n_estimators: int = 500,
    min_samples_leaf: int = 1,
) -> Pipeline:
    model = make_model(
        random_state=random_state,
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
    )
    model.fit(frame[FEATURE_COLUMNS], frame["pick_seconds"])
    return model


def predict(model: Pipeline, frame):
    return model.predict(frame[FEATURE_COLUMNS])

