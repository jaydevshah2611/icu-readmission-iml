"""Clinically constrained wrapper around the trained tree model.

Inside the training range the score is the tree's probability. Outside a normal
band, an added penalty raises risk. The penalty is zero when a vital or lab is
inside its band, so ordinary patients are unchanged, and moving further outside
the band cannot lower the score.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

# low, high, scale, side. Scale is the step that counts as one severity unit.
# Names match the eICU last-24h features. Older mean-feature names are accepted too.
BANDS: dict[str, tuple[float, float, float, str]] = {
    "hr_last": (60.0, 100.0, 20.0, "both"),
    "hr_mean": (60.0, 100.0, 20.0, "both"),
    "spo2_last": (94.0, 100.0, 5.0, "low"),
    "spo2_mean": (94.0, 100.0, 5.0, "low"),
    "sbp_last": (90.0, 160.0, 25.0, "both"),
    "sbp_mean": (90.0, 160.0, 25.0, "both"),
    "map_last": (65.0, 110.0, 15.0, "both"),
    "dbp_mean": (60.0, 90.0, 15.0, "both"),
    "rr_last": (12.0, 24.0, 8.0, "both"),
    "rr_mean": (12.0, 24.0, 8.0, "both"),
    "temp_last": (36.1, 37.8, 1.0, "both"),
    "temp_mean": (36.1, 37.8, 1.0, "both"),
    "lactate_last": (0.5, 2.0, 1.0, "high"),
    "lactate_mean": (0.5, 2.0, 1.0, "high"),
    "creatinine_last": (0.5, 1.3, 0.6, "high"),
    "creatinine_mean": (0.5, 1.3, 0.6, "high"),
    "wbc_last": (4.0, 11.0, 6.0, "both"),
    "wbc_mean": (4.0, 11.0, 6.0, "both"),
    "glucose_mean": (70.0, 180.0, 50.0, "both"),
}

# Log-odds added for one severity unit outside the normal band.
# Zero inside the band, so a normal stay keeps the trained probability.
WEIGHTS: dict[str, float] = {
    "hr_last": 0.55,
    "hr_mean": 0.55,
    "spo2_last": 0.50,
    "spo2_mean": 0.50,
    "sbp_last": 0.40,
    "sbp_mean": 0.40,
    "map_last": 0.40,
    "dbp_mean": 0.40,
    "rr_last": 0.45,
    "rr_mean": 0.45,
    "temp_last": 0.45,
    "temp_mean": 0.45,
    "lactate_last": 0.50,
    "lactate_mean": 0.50,
    "creatinine_last": 0.40,
    "creatinine_mean": 0.40,
    "wbc_last": 0.30,
    "wbc_mean": 0.30,
    "glucose_mean": 0.25,
}


def feature_logit_penalty(frame: pd.DataFrame) -> dict[str, float]:
    """Log-odds added by each out-of-range vital or lab on the first row. In-range values add 0."""
    row = frame.iloc[0]
    penalties: dict[str, float] = {}
    for col, (low, high, scale, side) in BANDS.items():
        if col not in frame.columns or pd.isna(row[col]):
            continue
        amount = WEIGHTS[col] * _severity(float(row[col]), low, high, scale, side)
        if amount > 0:
            penalties[col] = amount
    return penalties


def apply_clinical_penalty(probability: float, frame: pd.DataFrame) -> float:
    """Raise a trained probability when vitals or labs leave a normal band. Never lowers it."""
    base = float(np.clip(probability, 1e-6, 1 - 1e-6))
    extra = sum(feature_logit_penalty(frame).values())
    logit = np.log(base / (1.0 - base)) + extra
    return float(1.0 / (1.0 + np.exp(-logit)))


def _severity(value: float, low: float, high: float, scale: float, side: str) -> float:
    if scale <= 0:
        scale = 1.0
    below = max(low - value, 0.0) / scale if side in {"low", "both"} else 0.0
    above = max(value - high, 0.0) / scale if side in {"high", "both"} else 0.0
    return below + above


class ClinicalReadmissionModel(BaseEstimator, ClassifierMixin):
    """Tree probability plus a one-sided clinical penalty for out-of-range vitals."""

    def __init__(self, base_model: Any = None, feature_names: list[str] | None = None):
        self.base_model = base_model
        self.feature_names = feature_names

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        frame = self._frame(X)
        self.feature_names_ = list(self.feature_names or frame.columns)
        self.medians_ = {col: float(frame[col].median()) for col in self.feature_names_}
        self.clip_bounds_ = {
            col: (float(frame[col].min()), float(frame[col].max())) for col in self.feature_names_
        }
        self.classes_ = np.array([0, 1])
        return self

    def _frame(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            cols = self.feature_names or [c for c in X.columns if c in BANDS or c in ("age", "gender_male")]
            missing = [c for c in (self.feature_names or cols) if c not in X.columns]
            if self.feature_names and missing:
                raise KeyError(f"Missing features: {missing}")
            return X.loc[:, list(self.feature_names or cols)].copy()
        if not self.feature_names:
            raise TypeError("Numpy input requires feature_names.")
        return pd.DataFrame(X, columns=self.feature_names)

    def _clip(self, frame: pd.DataFrame) -> pd.DataFrame:
        clipped = frame.copy()
        for col, (lo, hi) in self.clip_bounds_.items():
            clipped[col] = clipped[col].astype(float).clip(lo, hi)
        return clipped

    def _penalty(self, frame: pd.DataFrame) -> np.ndarray:
        total = np.zeros(len(frame), dtype=float)
        for col, (low, high, scale, side) in BANDS.items():
            if col not in frame.columns:
                continue
            weight = WEIGHTS[col]
            values = frame[col].astype(float).to_numpy()
            severities = np.array([_severity(float(v), low, high, scale, side) for v in values])
            total += weight * severities
        return total

    def _logit(self, frame: pd.DataFrame) -> np.ndarray:
        clipped = self._clip(frame)
        probability = self.base_model.predict_proba(clipped)[:, 1]
        probability = np.clip(probability, 1e-6, 1 - 1e-6)
        return np.log(probability / (1.0 - probability)) + self._penalty(frame)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        logit = self._logit(self._frame(X))
        positive = 1.0 / (1.0 + np.exp(-logit))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def explain_row(self, X: pd.DataFrame) -> list[tuple[str, float]]:
        """Log-odds change versus the training median of each feature."""
        frame = self._frame(X).iloc[[0]]
        full = float(self._logit(frame)[0])
        items: list[tuple[str, float]] = []
        for col in self.feature_names_:
            alt = frame.copy()
            alt.iloc[0, alt.columns.get_loc(col)] = self.medians_[col]
            items.append((col, full - float(self._logit(alt)[0])))
        return items
