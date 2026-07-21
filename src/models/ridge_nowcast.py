"""Minimal Ridge helpers for Phase 4A feasibility experiments."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class RidgeFoldFit:
    prediction: float
    feature_means: dict[str, float]
    feature_stds: dict[str, float]
    coefficients: dict[str, float]
    intercept: float
    train_target_mean: float
    train_target_std: float


def fit_predict_ridge_fold(
    *,
    train_df: pd.DataFrame,
    test_row: pd.Series,
    feature_names: list[str],
    target_column: str,
    alpha: float = 1.0,
    fit_intercept: bool = True,
) -> RidgeFoldFit:
    """Fit StandardScaler and Ridge on the current training fold only."""

    if not feature_names:
        raise ValueError("feature_names must not be empty")
    missing = [column for column in feature_names if column not in train_df.columns]
    missing.extend(column for column in feature_names if column not in test_row.index)
    if target_column not in train_df.columns:
        missing.append(target_column)
    if missing:
        raise ValueError(f"Missing required Ridge fold columns: {missing}")

    train_features = train_df[feature_names].apply(pd.to_numeric, errors="coerce")
    test_features = pd.DataFrame([test_row[feature_names]]).apply(
        pd.to_numeric, errors="coerce"
    )
    train_target = pd.to_numeric(train_df[target_column], errors="coerce")
    if train_features.isna().any().any():
        raise ValueError("Ridge train features contain missing values")
    if test_features.isna().any().any():
        raise ValueError("Ridge test features contain missing values")
    if train_target.isna().any():
        raise ValueError("Ridge train target contains missing values")

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_features)
    test_scaled = scaler.transform(test_features)

    model = Ridge(alpha=alpha, fit_intercept=fit_intercept)
    model.fit(train_scaled, train_target)
    prediction = float(model.predict(test_scaled)[0])

    return RidgeFoldFit(
        prediction=prediction,
        feature_means={
            feature: float(value) for feature, value in zip(feature_names, scaler.mean_)
        },
        feature_stds={
            feature: float(value**0.5) for feature, value in zip(feature_names, scaler.var_)
        },
        coefficients={
            feature: float(value) for feature, value in zip(feature_names, model.coef_)
        },
        intercept=float(model.intercept_),
        train_target_mean=float(train_target.mean()),
        train_target_std=float(train_target.std(ddof=0)),
    )
