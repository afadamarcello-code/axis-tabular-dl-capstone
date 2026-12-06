"""Reusable preprocessing for the two capstone notebooks.

Both pipelines follow the same rule the notebooks do: fit on the training
partition only, then transform validation and test with the fitted object.
Nothing here is fitted on the full frame.

Used by:
    notebooks/01_stroke_classification.ipynb
    notebooks/02_used_cars_regression.ipynb
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler, TargetEncoder

# --------------------------------------------------------------------------
# Stroke dataset
# --------------------------------------------------------------------------

STROKE_NUM = ["age", "avg_glucose_level", "bmi"]
STROKE_BIN = ["hypertension", "heart_disease"]
STROKE_CAT = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
STROKE_KNN_FEATURES = ["age", "hypertension", "heart_disease", "bmi", "avg_glucose_level"]


def stroke_knn_imputer(n_neighbors: int = 5) -> KNNImputer:
    """Clinical KNN imputation, fitted on the training partition only.

    A column mean is wrong here: bmi depends on age and comorbidity, so a
    global mean puts an adult BMI on a child.
    """
    return KNNImputer(n_neighbors=n_neighbors, weights="distance")


def stroke_preprocessor() -> ColumnTransformer:
    """Robust scaling on the clinical numerics, one-hot on the categoricals,
    binaries passed through untouched. Produces 16 features."""
    return ColumnTransformer(
        [
            ("num", RobustScaler(), STROKE_NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), STROKE_CAT),
        ],
        remainder="passthrough",
    )


# --------------------------------------------------------------------------
# Used-car dataset
# --------------------------------------------------------------------------

USED_CARS_NUM = ["cylinders", "vehicle_age", "miles_per_year"]
USED_CARS_LOW_CAT = ["fuel", "transmission", "drive", "condition", "title_status"]
USED_CARS_HIGH_CAT = ["paint_color", "state", "type", "manufacturer"]


def _most_common(series: pd.Series):
    mode = series.mode()
    return mode.iat[0] if len(mode) else np.nan


def _fill_with_cascade(
    frame: pd.DataFrame,
    column: str,
    fine_keys: list[str],
    coarse_keys: list[str],
    fine_table: pd.Series,
    coarse_table: pd.Series,
    fallback,
) -> pd.DataFrame:
    """Fill one column: fine group -> coarse group -> global fallback."""
    frame = frame.copy()

    def keys_for(subset: pd.DataFrame, cols: list[str]):
        if len(cols) == 1:
            return subset[cols[0]]
        return subset[cols].apply(tuple, axis=1)

    missing = frame[column].isna()
    if missing.any():
        frame.loc[missing, column] = keys_for(frame.loc[missing], fine_keys).map(fine_table)

    missing = frame[column].isna()
    if missing.any():
        frame.loc[missing, column] = keys_for(frame.loc[missing], coarse_keys).map(coarse_table)

    missing = frame[column].isna()
    if missing.any():
        frame.loc[missing, column] = fallback

    return frame


class UsedCarsCascadeImputer:
    """Three-tier grouped imputation for the Craigslist data.

    fuel      : mode by (manufacturer, model) -> manufacturer -> global mode
    cylinders : 0 for electric vehicles, then the same cascade
    odometer  : median by (year, type) -> year -> global median

    Every table is built from the training frame passed to fit(), so the
    validation and test partitions never influence a filled value.
    """

    def fit(self, X_train: pd.DataFrame) -> "UsedCarsCascadeImputer":
        fuel = X_train.dropna(subset=["fuel"])
        self.fuel_fine = fuel.groupby(["manufacturer", "model"], observed=True)["fuel"].apply(_most_common)
        self.fuel_coarse = fuel.groupby(["manufacturer"], observed=True)["fuel"].apply(_most_common)
        self.fuel_fallback = _most_common(fuel["fuel"])

        cyl = X_train.dropna(subset=["cylinders"])
        self.cyl_fine = cyl.groupby(["manufacturer", "model"], observed=True)["cylinders"].apply(_most_common)
        self.cyl_coarse = cyl.groupby(["manufacturer"], observed=True)["cylinders"].apply(_most_common)
        self.cyl_fallback = _most_common(cyl["cylinders"])

        odo = X_train.dropna(subset=["odometer"])
        self.odo_fine = odo.groupby(["year", "type"], observed=True)["odometer"].median()
        self.odo_coarse = odo.groupby(["year"], observed=True)["odometer"].median()
        self.odo_fallback = odo["odometer"].median()
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = _fill_with_cascade(
            frame, "fuel", ["manufacturer", "model"], ["manufacturer"],
            self.fuel_fine, self.fuel_coarse, self.fuel_fallback,
        )
        # an electric car has no cylinders; override before the cascade runs
        out.loc[out["fuel"] == "electric", "cylinders"] = 0
        out = _fill_with_cascade(
            out, "cylinders", ["manufacturer", "model"], ["manufacturer"],
            self.cyl_fine, self.cyl_coarse, self.cyl_fallback,
        )
        out = _fill_with_cascade(
            out, "odometer", ["year", "type"], ["year"],
            self.odo_fine, self.odo_coarse, self.odo_fallback,
        )
        out["miles_per_year"] = out["odometer"] / (out["vehicle_age"] + 1)
        return out

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X_train).transform(X_train)


def used_cars_preprocessor() -> ColumnTransformer:
    """Robust scaling on the three numerics, one-hot on the low-cardinality
    columns, target encoding on the high-cardinality ones. 34 features."""
    return ColumnTransformer(
        [
            ("num", RobustScaler(), USED_CARS_NUM),
            ("low", OneHotEncoder(handle_unknown="ignore"), USED_CARS_LOW_CAT),
            (
                "high",
                TargetEncoder(target_type="continuous", smooth=50.0),
                USED_CARS_HIGH_CAT,
            ),
        ],
        remainder="drop",
    )
