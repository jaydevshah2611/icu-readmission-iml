"""
Build the study cohort: adult patients, first ICU stay, 30-day readmission label.

Readmission is defined as a subsequent hospital admission starting within
``readmission_window_days`` after discharge from the index ICU stay's hospitalization.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_loading import load_admissions, load_icustays, load_patients
from utils import ensure_dirs, load_config, save_dataframe, setup_logging

logger = setup_logging(__name__)


def _compute_age_at_admission(patients: pd.DataFrame, admissions: pd.DataFrame) -> pd.DataFrame:
    """Merge patient demographics and compute age at hospital admission."""
    merged = admissions.merge(
        patients[["SUBJECT_ID", "GENDER", "DOB", "DOD"]],
        on="SUBJECT_ID",
        how="left",
    )
    # MIMIC-III shifts DOB ~300 years for patients 89+; datetime64 subtraction overflows.
    # Year-based age avoids that overflow; ages >= 300 are recoded to 91 (MIMIC 89+ bucket).
    age_years = merged["ADMITTIME"].dt.year - merged["DOB"].dt.year
    before_birthday = (
        (merged["ADMITTIME"].dt.month < merged["DOB"].dt.month)
        | (
            (merged["ADMITTIME"].dt.month == merged["DOB"].dt.month)
            & (merged["ADMITTIME"].dt.day < merged["DOB"].dt.day)
        )
    )
    age_years = age_years - before_birthday.astype(int)
    merged["age"] = age_years.clip(lower=0).astype(float)
    merged.loc[merged["age"] >= 300, "age"] = 91.0
    merged["gender_male"] = (merged["GENDER"] == "M").astype(int)
    return merged


def _first_icu_stay_per_patient(icustays: pd.DataFrame) -> pd.DataFrame:
    """Identify each patient's first ICU stay by INTIME."""
    icustays = icustays.sort_values(["SUBJECT_ID", "INTIME"])
    first = icustays.groupby("SUBJECT_ID", as_index=False).first()
    return first


def _label_readmission(
    index_admissions: pd.DataFrame,
    all_admissions: pd.DataFrame,
    window_days: int,
) -> pd.Series:
    """
    For each index admission, check if the patient has a subsequent admission
    within ``window_days`` of discharge (excluding same HADM_ID).
    """
    all_admissions = all_admissions.sort_values(["SUBJECT_ID", "ADMITTIME"])
    labels = []

    adm_by_subject = {
        sid: grp.sort_values("ADMITTIME").reset_index(drop=True)
        for sid, grp in all_admissions.groupby("SUBJECT_ID")
    }

    for _, row in index_admissions.iterrows():
        subject_id = row["SUBJECT_ID"]
        hadm_id = row["HADM_ID"]
        dischtime = row["DISCHTIME"]

        if pd.isna(dischtime):
            labels.append(np.nan)
            continue

        subject_adms = adm_by_subject.get(subject_id)
        if subject_adms is None:
            labels.append(0)
            continue

        window_end = dischtime + pd.Timedelta(days=window_days)
        subsequent = subject_adms[
            (subject_adms["HADM_ID"] != hadm_id)
            & (subject_adms["ADMITTIME"] > dischtime)
            & (subject_adms["ADMITTIME"] <= window_end)
        ]
        labels.append(int(len(subsequent) > 0))

    return pd.Series(labels, index=index_admissions.index, name="readmission_30d")


def build_cohort(config: dict | None = None) -> pd.DataFrame:
    """
    Construct the analysis cohort and persist to ``paths.cohort_file``.

    Returns
    -------
    pd.DataFrame
        One row per patient (first ICU stay) with labels and index times.
    """
    config = config or load_config()
    ensure_dirs(config)

    min_age = config["project"]["min_adult_age"]
    window = config["project"]["readmission_window_days"]

    admissions = load_admissions(config)
    icustays = load_icustays(config)
    patients = load_patients(config)

    first_icu = _first_icu_stay_per_patient(icustays)
    logger.info("First ICU stays: %d", len(first_icu))

    # Join first ICU stay with its hospital admission
    cohort = first_icu.merge(
        admissions,
        on=["SUBJECT_ID", "HADM_ID"],
        how="inner",
        suffixes=("_icu", "_adm"),
    )

    cohort = _compute_age_at_admission(patients, cohort)
    cohort = cohort[cohort["age"] >= min_age].copy()
    logger.info("Adult patients (age >= %d): %d", min_age, len(cohort))

    # Exclude in-hospital deaths (no opportunity for readmission)
    cohort = cohort[cohort["HOSPITAL_EXPIRE_FLAG"] == 0].copy()
    cohort = cohort[cohort["DEATHTIME"].isna()].copy()
    logger.info("After excluding in-hospital deaths: %d", len(cohort))

    cohort["readmission_30d"] = _label_readmission(cohort, admissions, window)
    cohort = cohort.dropna(subset=["readmission_30d"])
    cohort["readmission_30d"] = cohort["readmission_30d"].astype(int)

    readmit_rate = cohort["readmission_30d"].mean()
    logger.info(
        "Cohort size: %d | 30-day readmission rate: %.1f%%",
        len(cohort),
        readmit_rate * 100,
    )

    out_path = Path(config["paths"]["processed_dir"]) / config["paths"]["cohort_file"]
    save_dataframe(cohort, out_path)
    logger.info("Saved cohort to %s", out_path)
    return cohort


def main() -> None:
    """CLI entry point for cohort construction."""
    parser = argparse.ArgumentParser(description="Build ICU readmission cohort.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    cohort = build_cohort(config)
    print(cohort[["SUBJECT_ID", "ICUSTAY_ID", "age", "gender_male", "readmission_30d"]].head())
    print(f"\nTotal: {len(cohort)} | Readmission rate: {cohort['readmission_30d'].mean():.2%}")


if __name__ == "__main__":
    main()
