"""
Build the ICU readmission cohort and features from the eICU Collaborative
Research Database Demo.

The label is 1 when the same hospitalization has another ICU stay marked
``readmit`` within 30 days after this stay's discharge. Stays that end in
death are excluded. Vitals and labs are the mean over the ICU stay.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from utils import ensure_dirs, load_config, save_dataframe, setup_logging

logger = setup_logging(__name__)

VITAL_RANGES = {
    "heartrate": (20, 250),
    "sao2": (50, 100),
    "respiration": (4, 80),
    "temperature": (30, 45),
    "systemicsystolic": (40, 280),
    "systemicdiastolic": (20, 180),
    "noninvasivesystolic": (40, 280),
    "noninvasivediastolic": (20, 180),
}
LAB_RANGES = {
    "lactate": (0, 30),
    "creatinine": (0, 30),
    "wbc": (0, 200),
    "glucose": (20, 1000),
}


def _eicu_dir(config: dict) -> Path:
    return Path(config["paths"]["eicu_dir"])


def _load_patients(config: dict) -> pd.DataFrame:
    path = _eicu_dir(config) / "patient.csv.gz"
    patients = pd.read_csv(path)
    patients["age"] = pd.to_numeric(patients["age"].replace({"> 89": 90}), errors="coerce")
    patients["gender_male"] = (patients["gender"].str.upper() == "MALE").astype(int)
    patients["admit_min"] = -patients["hospitaladmitoffset"]
    patients["discharge_min"] = patients["unitdischargeoffset"] - patients["hospitaladmitoffset"]
    return patients


def build_cohort(config: dict) -> pd.DataFrame:
    """Adult stays discharged alive, labeled for a later eICU readmit within 30 days."""
    patients = _load_patients(config)
    patients = patients.sort_values(
        ["uniquepid", "hospitaldischargeyear", "patienthealthsystemstayid", "unitvisitnumber", "patientunitstayid"]
    )
    grouped = patients.groupby("uniquepid", sort=False)
    patients["next_type"] = grouped["unitstaytype"].shift(-1)
    patients["next_admit_min"] = grouped["admit_min"].shift(-1)
    patients["next_hosp"] = grouped["patienthealthsystemstayid"].shift(-1)
    gap_days = (patients["next_admit_min"] - patients["discharge_min"]) / 60 / 24
    same_hosp = patients["patienthealthsystemstayid"].eq(patients["next_hosp"])
    patients["readmission_30d"] = (
        patients["next_type"].eq("readmit") & same_hosp & gap_days.ge(0) & gap_days.le(30)
    ).astype(int)

    eligible = patients[
        patients["age"].ge(config["project"]["min_adult_age"])
        & patients["unitdischargestatus"].eq("Alive")
        & patients["hospitaldischargestatus"].eq("Alive")
    ].copy()
    cohort = pd.DataFrame(
        {
            "SUBJECT_ID": eligible["uniquepid"].astype(str),
            "HADM_ID": eligible["patienthealthsystemstayid"].astype("int64"),
            "ICUSTAY_ID": eligible["patientunitstayid"].astype("int64"),
            "age": eligible["age"].astype(float),
            "gender_male": eligible["gender_male"].astype(int),
            "unitdischargeoffset": eligible["unitdischargeoffset"].astype(float),
            "readmission_30d": eligible["readmission_30d"].astype(int),
        }
    )
    logger.info(
        "eICU cohort: %d stays, %d patients, %.1f%% readmitted",
        len(cohort),
        cohort["SUBJECT_ID"].nunique(),
        100 * cohort["readmission_30d"].mean(),
    )
    return cohort


def _mask_range(series: pd.Series, low: float, high: float) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.where(values.between(low, high))


def _stay_means(frame: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    named = {col: (col, "mean") for col in value_cols}
    return frame.groupby("ICUSTAY_ID").agg(**named)


def build_features(config: dict, cohort: pd.DataFrame) -> pd.DataFrame:
    """Mean vitals and labs during each cohort stay."""
    root = _eicu_dir(config)
    stay_end = cohort.set_index("ICUSTAY_ID")["unitdischargeoffset"]

    periodic = pd.read_csv(
        root / "vitalPeriodic.csv.gz",
        usecols=[
            "patientunitstayid",
            "observationoffset",
            "temperature",
            "sao2",
            "heartrate",
            "respiration",
            "systemicsystolic",
            "systemicdiastolic",
        ],
    ).rename(columns={"patientunitstayid": "ICUSTAY_ID", "observationoffset": "offset"})
    aperiodic = pd.read_csv(
        root / "vitalAperiodic.csv.gz",
        usecols=[
            "patientunitstayid",
            "observationoffset",
            "noninvasivesystolic",
            "noninvasivediastolic",
        ],
    ).rename(columns={"patientunitstayid": "ICUSTAY_ID", "observationoffset": "offset"})

    def _during_stay(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame[frame["ICUSTAY_ID"].isin(stay_end.index)].copy()
        frame = frame.merge(stay_end.rename("end_min"), left_on="ICUSTAY_ID", right_index=True)
        return frame[frame["offset"].between(0, frame["end_min"])]

    periodic = _during_stay(periodic)
    aperiodic = _during_stay(aperiodic)
    for col, (low, high) in VITAL_RANGES.items():
        if col in periodic:
            periodic[col] = _mask_range(periodic[col], low, high)
        if col in aperiodic:
            aperiodic[col] = _mask_range(aperiodic[col], low, high)
    if periodic["temperature"].median(skipna=True) > 50:
        periodic["temperature"] = (periodic["temperature"] - 32) * 5 / 9
        periodic["temperature"] = _mask_range(periodic["temperature"], 30, 45)

    invasive = _stay_means(periodic, ["heartrate", "sao2", "respiration", "temperature", "systemicsystolic", "systemicdiastolic"])
    cuff = _stay_means(aperiodic, ["noninvasivesystolic", "noninvasivediastolic"])
    vitals = invasive.join(cuff, how="outer")
    vitals["sbp"] = vitals["systemicsystolic"].fillna(vitals["noninvasivesystolic"])
    vitals["dbp"] = vitals["systemicdiastolic"].fillna(vitals["noninvasivediastolic"])

    labs = pd.read_csv(
        root / "lab.csv.gz",
        usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"],
    ).rename(columns={"patientunitstayid": "ICUSTAY_ID", "labresultoffset": "offset"})
    labs = _during_stay(labs)
    name_map = {
        "lactate": "lactate",
        "creatinine": "creatinine",
        "WBC x 1000": "wbc",
        "glucose": "glucose",
        "bedside glucose": "glucose",
    }
    labs = labs[labs["labname"].isin(name_map)]
    labs["signal"] = labs["labname"].map(name_map)
    labs["labresult"] = pd.to_numeric(labs["labresult"], errors="coerce")
    cleaned = []
    for signal, (low, high) in LAB_RANGES.items():
        part = labs[labs["signal"].eq(signal)].copy()
        part["labresult"] = _mask_range(part["labresult"], low, high)
        cleaned.append(part)
    labs = pd.concat(cleaned, ignore_index=True)
    lab_means = labs.groupby(["ICUSTAY_ID", "signal"])["labresult"].mean().unstack()

    features = cohort.drop(columns=["unitdischargeoffset"]).join(vitals, on="ICUSTAY_ID").join(lab_means, on="ICUSTAY_ID")
    features = features.rename(
        columns={
            "heartrate": "hr_mean",
            "sao2": "spo2_mean",
            "respiration": "rr_mean",
            "temperature": "temp_mean",
            "sbp": "sbp_mean",
            "dbp": "dbp_mean",
            "lactate": "lactate_mean",
            "creatinine": "creatinine_mean",
            "wbc": "wbc_mean",
            "glucose": "glucose_mean",
        }
    )
    model_cols = [
        "hr_mean",
        "spo2_mean",
        "sbp_mean",
        "dbp_mean",
        "rr_mean",
        "temp_mean",
        "lactate_mean",
        "creatinine_mean",
        "wbc_mean",
        "glucose_mean",
    ]
    for col in model_cols:
        if col not in features:
            features[col] = np.nan
        features[col] = features[col].fillna(features[col].median())
    logger.info("Feature missingness after median fill: %d", int(features[model_cols].isna().sum().sum()))
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the eICU demo cohort and features.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_dirs(config)
    cohort = build_cohort(config)
    features = build_features(config, cohort)
    processed = Path(config["paths"]["processed_dir"])
    save_dataframe(cohort.drop(columns=["unitdischargeoffset"]), processed / config["paths"]["cohort_file"])
    save_dataframe(features, processed / config["paths"]["features_file"])
    print(
        f"Stays: {len(features)} | Patients: {features['SUBJECT_ID'].nunique()} | "
        f"Readmission rate: {features['readmission_30d'].mean():.2%}"
    )


if __name__ == "__main__":
    main()
