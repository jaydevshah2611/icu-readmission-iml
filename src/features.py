"""
Feature engineering: vitals (HR, SpO2, BP, RR, temp), labs, and demographics.

Vital signs are aggregated over each patient's first ICU stay window [INTIME, OUTTIME].
Labs are aggregated over the index hospital admission [ADMITTIME, DISCHTIME].
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from data_loading import load_chartevents, load_labevents
from utils import ensure_dirs, load_config, load_dataframe, save_dataframe, setup_logging

logger = setup_logging(__name__)


def _aggregate_series(values: pd.Series, prefix: str) -> dict[str, float]:
    """Compute min, max, mean for a numeric series."""
    if values.empty or values.isna().all():
        return {f"{prefix}_min": np.nan, f"{prefix}_max": np.nan, f"{prefix}_mean": np.nan}
    return {
        f"{prefix}_min": float(values.min()),
        f"{prefix}_max": float(values.max()),
        f"{prefix}_mean": float(values.mean()),
    }


def _build_itemid_map(config: dict) -> dict[str, list[int]]:
    """Map feature group names to MIMIC itemids from config."""
    ids = config["mimic_itemids"]
    return {
        "hr": ids["heart_rate"],
        "spo2": ids["spo2"],
        "sbp": ids["sbp"],
        "dbp": ids["dbp"],
        "rr": ids["respiratory_rate"],
        "temp_f": ids["temperature_f"],
        "temp_c": ids["temperature_c"],
        "lactate": ids["lactate"],
        "creatinine": ids["creatinine"],
        "wbc": ids["wbc"],
        "glucose": ids["glucose"],
    }


def _extract_vitals_for_stay(
    chartevents: pd.DataFrame,
    icustay_id: int,
    intime: pd.Timestamp,
    outtime: pd.Timestamp,
    item_map: dict[str, list[int]],
) -> dict[str, float]:
    """Aggregate vital signs during a single ICU stay."""
    stay_events = chartevents[
        (chartevents["ICUSTAY_ID"] == icustay_id)
        & (chartevents["CHARTTIME"] >= intime)
        & (chartevents["CHARTTIME"] <= outtime)
    ]

    features: dict[str, float] = {}
    for prefix, itemids in [
        ("hr", item_map["hr"]),
        ("spo2", item_map["spo2"]),
        ("sbp", item_map["sbp"]),
        ("dbp", item_map["dbp"]),
        ("rr", item_map["rr"]),
    ]:
        vals = stay_events.loc[stay_events["ITEMID"].isin(itemids), "VALUENUM"]
        features.update(_aggregate_series(vals, prefix))

    # Temperature: prefer Celsius; convert Fahrenheit readings if needed
    temp_c = stay_events.loc[stay_events["ITEMID"].isin(item_map["temp_c"]), "VALUENUM"]
    temp_f = stay_events.loc[stay_events["ITEMID"].isin(item_map["temp_f"]), "VALUENUM"]
    if not temp_c.empty:
        temp_vals = temp_c
    elif not temp_f.empty:
        temp_vals = (temp_f - 32) * 5 / 9
    else:
        temp_vals = pd.Series(dtype=float)
    features.update(_aggregate_series(temp_vals, "temp"))

    return features


def _extract_labs_for_admission(
    labevents: pd.DataFrame,
    hadm_id: int,
    admittime: pd.Timestamp,
    dischtime: pd.Timestamp,
    item_map: dict[str, list[int]],
) -> dict[str, float]:
    """Aggregate lab values during the index hospital admission."""
    adm_labs = labevents[
        (labevents["HADM_ID"] == hadm_id)
        & (labevents["CHARTTIME"] >= admittime)
        & (labevents["CHARTTIME"] <= dischtime)
    ]

    features: dict[str, float] = {}
    for prefix in ("lactate", "creatinine", "wbc", "glucose"):
        vals = adm_labs.loc[adm_labs["ITEMID"].isin(item_map[prefix]), "VALUENUM"]
        features.update(_aggregate_series(vals, prefix))

    return features


def _impute_median(features_df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Median-impute missing feature values (fit on cohort)."""
    out = features_df.copy()
    for col in feature_cols:
        median = out[col].median()
        out[col] = out[col].fillna(median)
    return out


def build_features(config: dict | None = None) -> pd.DataFrame:
    """
    Engineer features for the cohort and save to ``paths.features_file``.

    Returns
    -------
    pd.DataFrame
        Cohort rows augmented with vitals, labs, and demographics.
    """
    config = config or load_config()
    ensure_dirs(config)

    processed_dir = Path(config["paths"]["processed_dir"])
    cohort_path = processed_dir / config["paths"]["cohort_file"]
    cohort = load_dataframe(cohort_path)

    item_map = _build_itemid_map(config)
    icustay_ids = cohort["ICUSTAY_ID"].tolist()
    hadm_ids = cohort["HADM_ID"].tolist()

    logger.info("Loading chart and lab events for %d ICU stays...", len(cohort))
    chartevents = load_chartevents(config, icustay_ids=icustay_ids)
    labevents = load_labevents(config, hadm_ids=hadm_ids)

    rows: list[dict] = []
    for _, row in cohort.iterrows():
        record = {
            "SUBJECT_ID": row["SUBJECT_ID"],
            "HADM_ID": row["HADM_ID"],
            "ICUSTAY_ID": row["ICUSTAY_ID"],
            "age": row["age"],
            "gender_male": row["gender_male"],
            "readmission_30d": row["readmission_30d"],
        }
        record.update(
            _extract_vitals_for_stay(
                chartevents,
                int(row["ICUSTAY_ID"]),
                row["INTIME"],
                row["OUTTIME"],
                item_map,
            )
        )
        record.update(
            _extract_labs_for_admission(
                labevents,
                int(row["HADM_ID"]),
                row["ADMITTIME"],
                row["DISCHTIME"],
                item_map,
            )
        )
        rows.append(record)

    features_df = pd.DataFrame(rows)

    feature_cols = (
        config["features"]["vitals"]
        + config["features"]["labs"]
    )
    features_df = _impute_median(features_df, feature_cols)

    out_path = processed_dir / config["paths"]["features_file"]
    save_dataframe(features_df, out_path)
    logger.info("Saved features to %s (%d rows, %d cols)", out_path, len(features_df), features_df.shape[1])
    return features_df


def main() -> None:
    """CLI entry point for feature engineering."""
    parser = argparse.ArgumentParser(description="Engineer ICU readmission features.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    df = build_features(config)
    print(df.head())
    print(f"\nShape: {df.shape}")


if __name__ == "__main__":
    main()
