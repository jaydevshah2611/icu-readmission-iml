"""
Load MIMIC-III clinical tables from CSV files.

Works with the open-access MIMIC-III Clinical Database Demo and the full
credentialled release — only ``config.yaml`` paths need to change.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd

from utils import load_config, mimic_table_path, setup_logging

logger = setup_logging(__name__)

# Columns required from each table (subset for memory efficiency on full MIMIC-III)
ADMISSIONS_COLS = [
    "ROW_ID",
    "SUBJECT_ID",
    "HADM_ID",
    "ADMITTIME",
    "DISCHTIME",
    "DEATHTIME",
    "ADMISSION_TYPE",
    "DISCHARGE_LOCATION",
    "HOSPITAL_EXPIRE_FLAG",
]
ICUSTAYS_COLS = [
    "ROW_ID",
    "SUBJECT_ID",
    "HADM_ID",
    "ICUSTAY_ID",
    "FIRST_CAREUNIT",
    "LAST_CAREUNIT",
    "INTIME",
    "OUTTIME",
]
PATIENTS_COLS = ["ROW_ID", "SUBJECT_ID", "GENDER", "DOB", "DOD"]
CHARTEVENTS_COLS = ["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "ITEMID", "CHARTTIME", "VALUENUM"]
LABEVENTS_COLS = ["SUBJECT_ID", "HADM_ID", "ITEMID", "CHARTTIME", "VALUENUM"]


def _uppercase_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize MIMIC column names to uppercase (demo CSVs are often lowercase)."""
    df = df.copy()
    df.columns = [str(c).upper() for c in df.columns]
    return df


def _resolve_usecols(path: Path, usecols: Iterable[str] | None) -> list[str] | None:
    """Map requested uppercase column names onto the file's actual header."""
    if usecols is None:
        return None
    header = pd.read_csv(path, nrows=0).columns
    by_upper = {str(c).upper(): c for c in header}
    missing = [c for c in usecols if c.upper() not in by_upper]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    return [by_upper[c.upper()] for c in usecols]


def _read_csv(
    path: Path,
    usecols: Iterable[str] | None = None,
    parse_dates: list[str] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Read a MIMIC CSV with consistent parsing options."""
    if not path.exists():
        raise FileNotFoundError(
            f"MIMIC-III table not found: {path}\n"
            "Download the MIMIC-III Clinical Database Demo from PhysioNet and "
            "place CSV files in the directory specified by config paths.data_dir."
        )
    actual_usecols = _resolve_usecols(path, usecols)
    actual_dates = _resolve_usecols(path, parse_dates)
    df = pd.read_csv(
        path,
        usecols=actual_usecols,
        parse_dates=actual_dates,
        low_memory=False,
        nrows=nrows,
    )
    df = _uppercase_columns(df)
    logger.info("Loaded %s: %d rows, %d columns", path.name, len(df), df.shape[1])
    return df


def load_admissions(config: dict | None = None) -> pd.DataFrame:
    """Load ADMISSIONS table."""
    config = config or load_config()
    path = mimic_table_path(config, "admissions_file")
    df = _read_csv(path, usecols=ADMISSIONS_COLS, parse_dates=["ADMITTIME", "DISCHTIME", "DEATHTIME"])
    return df


def load_icustays(config: dict | None = None) -> pd.DataFrame:
    """Load ICUSTAYS table."""
    config = config or load_config()
    path = mimic_table_path(config, "icustays_file")
    df = _read_csv(path, usecols=ICUSTAYS_COLS, parse_dates=["INTIME", "OUTTIME"])
    return df


def load_patients(config: dict | None = None) -> pd.DataFrame:
    """Load PATIENTS table."""
    config = config or load_config()
    path = mimic_table_path(config, "patients_file")
    df = _read_csv(path, usecols=PATIENTS_COLS, parse_dates=["DOB", "DOD"])
    return df


def load_chartevents(
    config: dict | None = None,
    itemids: list[int] | None = None,
    icustay_ids: list[int] | None = None,
) -> pd.DataFrame:
    """
    Load CHARTEVENTS, optionally filtered to relevant itemids and ICU stays.

    Filtering at load time keeps memory manageable on the full MIMIC-III dataset.
    """
    config = config or load_config()
    path = mimic_table_path(config, "chartevents_file")

    if itemids is None:
        ids_cfg = config["mimic_itemids"]
        itemids = []
        for key in ("heart_rate", "spo2", "sbp", "dbp", "mean_bp", "respiratory_rate",
                    "temperature_f", "temperature_c"):
            itemids.extend(ids_cfg[key])
        itemids = sorted(set(itemids))

    # Chunked read for large files
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        usecols=_resolve_usecols(path, CHARTEVENTS_COLS),
        parse_dates=_resolve_usecols(path, ["CHARTTIME"]),
        chunksize=500_000,
        low_memory=False,
    ):
        chunk = _uppercase_columns(chunk)
        chunk = chunk[chunk["ITEMID"].isin(itemids)]
        if icustay_ids is not None:
            chunk = chunk[chunk["ICUSTAY_ID"].isin(icustay_ids)]
        chunk = chunk.dropna(subset=["VALUENUM"])
        if not chunk.empty:
            chunks.append(chunk)

    if not chunks:
        logger.warning("No chart events matched filters in %s", path.name)
        return pd.DataFrame(columns=CHARTEVENTS_COLS)

    df = pd.concat(chunks, ignore_index=True)
    logger.info("Loaded CHARTEVENTS (filtered): %d rows", len(df))
    return df


def load_labevents(
    config: dict | None = None,
    itemids: list[int] | None = None,
    hadm_ids: list[int] | None = None,
) -> pd.DataFrame:
    """Load LABEVENTS, optionally filtered to relevant itemids and admissions."""
    config = config or load_config()
    path = mimic_table_path(config, "labevents_file")

    if itemids is None:
        ids_cfg = config["mimic_itemids"]
        itemids = []
        for key in ("lactate", "creatinine", "wbc", "glucose"):
            itemids.extend(ids_cfg[key])
        itemids = sorted(set(itemids))

    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        usecols=_resolve_usecols(path, LABEVENTS_COLS),
        parse_dates=_resolve_usecols(path, ["CHARTTIME"]),
        chunksize=500_000,
        low_memory=False,
    ):
        chunk = _uppercase_columns(chunk)
        chunk = chunk[chunk["HADM_ID"].isin(hadm_ids)] if hadm_ids is not None else chunk
        chunk = chunk[chunk["ITEMID"].isin(itemids)]
        chunk = chunk.dropna(subset=["VALUENUM"])
        if not chunk.empty:
            chunks.append(chunk)

    if not chunks:
        logger.warning("No lab events matched filters in %s", path.name)
        return pd.DataFrame(columns=LABEVENTS_COLS)

    df = pd.concat(chunks, ignore_index=True)
    logger.info("Loaded LABEVENTS (filtered): %d rows", len(df))
    return df


def load_all_tables(config: dict | None = None) -> dict[str, pd.DataFrame]:
    """Convenience loader returning all five core tables as a dict."""
    config = config or load_config()
    return {
        "admissions": load_admissions(config),
        "icustays": load_icustays(config),
        "patients": load_patients(config),
        "chartevents": load_chartevents(config),
        "labevents": load_labevents(config),
    }


def main() -> None:
    """CLI entry point: verify that all configured MIMIC-III tables load successfully."""
    parser = argparse.ArgumentParser(description="Load and validate MIMIC-III CSV tables.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.yaml (default: project config.yaml)",
    )
    args = parser.parse_args()
    config = load_config(args.config)

    tables = load_all_tables(config)
    for name, df in tables.items():
        print(f"{name:15s} shape={df.shape}")


if __name__ == "__main__":
    main()
