"""Checks that do not retrain the published model."""

from pathlib import Path

import pandas as pd

from src.study import forbidden_columns

ROOT = Path(__file__).resolve().parents[1]


def test_feature_matrix_has_no_hospital_outcome_columns():
    frame = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
    leaked = forbidden_columns(list(frame.columns))
    assert leaked == []
    assert "discharge_location" in frame.columns
    assert "hospitaldischargestatus" not in frame.columns


def test_probabilities_stay_inside_unit_interval():
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from utils import load_model

    model = load_model(ROOT / "outputs" / "models" / "readmission_model.joblib")
    frame = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
    row = frame[model.feature_names_].head(8)
    scores = model.predict_proba(row)[:, 1]
    assert ((scores > 0) & (scores < 1)).all()


def test_one_at_a_time_bars_match_a_single_swap():
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from utils import load_model

    model = load_model(ROOT / "outputs" / "models" / "readmission_model.joblib")
    frame = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
    row = frame[model.feature_names_].head(1)
    base = float(model.predict_proba(row)[0, 1])
    bars = dict(model.explain_row(row))
    assert bars
    for name, delta in list(bars.items())[:5]:
        swapped = row.copy()
        if name in model.medians:
            swapped.iloc[0, swapped.columns.get_loc(name)] = model.medians[name]
        else:
            swapped.iloc[0, swapped.columns.get_loc(name)] = model._categorical_reference()[name]
        shifted = float(model.predict_proba(swapped)[0, 1])
        assert abs((base - shifted) - delta) < 1e-6
