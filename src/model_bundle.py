"""Deployed readmission model: fold-safe preprocessor, classifier, and Platt map.

The class lives in this module so joblib can unpickle it when ``src`` is on the path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class RareGrouper(BaseEstimator, TransformerMixin):
    """Map infrequent categories to ``other``. Frequencies come from ``fit`` only."""

    def __init__(self, columns: list[str] | None = None, min_count: int = 25):
        self.columns = columns or []
        self.min_count = min_count

    def fit(self, X, y=None):
        frame = pd.DataFrame(X).copy()
        self.feature_names_in_ = list(frame.columns)
        self.keep_: dict[str, set[str]] = {}
        for col in self.columns:
            counts = frame[col].astype("string").fillna("missing").value_counts()
            self.keep_[col] = set(counts[counts >= self.min_count].index.astype(str))
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        frame.columns = self.feature_names_in_
        for col, keep in self.keep_.items():
            values = frame[col].astype("string").fillna("missing").astype(str)
            frame[col] = np.where(values.isin(keep), values, "other")
        return frame


def make_preprocessor(numeric: list[str], categorical: list[str], rare_columns: list[str]) -> Pipeline:
    """Median-impute and scale numerics; one-hot encode categoricals. Fit inside each fold."""
    transformer = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("rare", RareGrouper(columns=rare_columns, min_count=25)),
            ("columns", transformer),
        ]
    )


class CalibratedBundle(ClassifierMixin, BaseEstimator):
    """Preprocessor plus classifier, with a Platt map fit on training-fold scores only."""

    def __init__(self, pipeline=None, platt: LogisticRegression | None = None, medians: dict | None = None, model_name: str = ""):
        self.pipeline = pipeline
        self.platt = platt
        self.medians = medians or {}
        self.model_name = model_name

    def _frame(self, X) -> pd.DataFrame:
        frame = pd.DataFrame(X).copy()
        missing = [col for col in self.feature_names_ if col not in frame.columns]
        if missing:
            raise KeyError(f"Missing model columns: {missing[:8]}")
        return frame[self.feature_names_]

    @property
    def feature_names_(self) -> list[str]:
        preprocessor = self.pipeline.named_steps["prep"]
        return list(preprocessor.named_steps["rare"].feature_names_in_)

    def fit(self, X, y=None):
        """Joblib compatibility. The bundle is fitted inside ``train_eval.py``."""
        return self

    def decision_function(self, X) -> np.ndarray:
        return self.predict_proba(X)[:, 1]

    def predict(self, X) -> np.ndarray:
        return (self.decision_function(X) >= 0.5).astype(int)

    def predict_proba(self, X) -> np.ndarray:
        frame = self._frame(X)
        raw = self.pipeline.predict_proba(frame)[:, 1]
        if self.platt is None:
            calibrated = raw
        else:
            calibrated = self.platt.predict_proba(raw.reshape(-1, 1))[:, 1]
        calibrated = np.clip(calibrated, 1e-6, 1 - 1e-6)
        return np.column_stack([1.0 - calibrated, calibrated])

    def _categorical_reference(self) -> dict[str, str]:
        """Most frequent category from the training-fold imputer. Used only for explanations."""
        columns = self.pipeline.named_steps["prep"].named_steps["columns"]
        names: list[str] = []
        for name, _transformer, cols in columns.transformers_:
            if name == "cat":
                names = list(cols)
        if not names:
            return {}
        stats = columns.named_transformers_["cat"].named_steps["impute"].statistics_
        return {col: str(stats[i]) for i, col in enumerate(names)}

    def explain_row(self, X) -> list[tuple[str, float]]:
        """Probability change versus the training median or the most common category."""
        frame = self._frame(X)
        base = float(self.predict_proba(frame)[0, 1])
        contributions: list[tuple[str, float]] = []

        def _swap(col: str, value) -> None:
            swapped = frame.copy()
            swapped.iloc[0, swapped.columns.get_loc(col)] = value
            shifted = float(self.predict_proba(swapped)[0, 1])
            delta = base - shifted
            if abs(delta) >= 0.001:
                contributions.append((col, delta))

        for col in frame.columns:
            if col not in self.medians:
                continue
            current = frame.iloc[0][col]
            if pd.isna(current):
                continue
            _swap(col, self.medians[col])
        for col, reference in self._categorical_reference().items():
            current = frame.iloc[0][col]
            if pd.isna(current) or str(current) == reference:
                continue
            _swap(col, reference)
        contributions.sort(key=lambda item: abs(item[1]), reverse=True)
        return contributions


class EnsembleBundle(CalibratedBundle):
    """Average of the two strongest fitted models. Explanations use that averaged score."""

    def __init__(self, bundles: list[CalibratedBundle] | None = None):
        members = bundles or []
        first = members[0] if members else CalibratedBundle()
        super().__init__(
            pipeline=getattr(first, "pipeline", None),
            platt=None,
            medians=getattr(first, "medians", {}) or {},
            model_name="ensemble",
        )
        self.bundles = members

    def predict_proba(self, X) -> np.ndarray:
        probabilities = np.mean([bundle.predict_proba(X)[:, 1] for bundle in self.bundles], axis=0)
        return np.column_stack([1.0 - probabilities, probabilities])

    def explain_row(self, X) -> list[tuple[str, float]]:
        return CalibratedBundle.explain_row(self, X)
