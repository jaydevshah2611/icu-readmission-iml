"""Shared utilities: config loading, path resolution, logging, and I/O helpers."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml


def get_project_root() -> Path:
    """Return the repository root (parent of ``src/``)."""
    return Path(__file__).resolve().parent.parent


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """
    Load ``config.yaml`` and resolve relative paths to absolute project paths.

    Parameters
    ----------
    config_path:
        Optional override for the config file location.

    Returns
    -------
    dict
        Parsed configuration with resolved ``paths`` entries.
    """
    root = get_project_root()
    cfg_file = config_path or (root / "config.yaml")
    with open(cfg_file, encoding="utf-8") as fh:
        config: dict[str, Any] = yaml.safe_load(fh)

    paths = config.setdefault("paths", {})
    # Resolve directory paths only. Filenames (e.g. ADMISSIONS.csv) stay relative
    # so they can be joined onto data_dir / models_dir later.
    directory_keys = {
        "data_dir",
        "processed_dir",
        "outputs_dir",
        "models_dir",
        "figures_dir",
    }
    for key in directory_keys:
        value = paths.get(key)
        if isinstance(value, str) and not Path(value).is_absolute():
            paths[key] = str((root / value).resolve())

    return config


def ensure_dirs(config: dict[str, Any]) -> None:
    """Create output, model, figure, and processed data directories if missing."""
    paths = config["paths"]
    for key in ("processed_dir", "outputs_dir", "models_dir", "figures_dir"):
        Path(paths[key]).mkdir(parents=True, exist_ok=True)
    Path(paths["data_dir"]).mkdir(parents=True, exist_ok=True)


def setup_logging(name: str = "icu_readmission", level: int = logging.INFO) -> logging.Logger:
    """Configure a module logger with a consistent format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger


def save_dataframe(df: pd.DataFrame, path: str | Path, **kwargs: Any) -> None:
    """Persist a DataFrame as parquet (default) or CSV based on file extension."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        df.to_csv(path, index=False, **kwargs)
    else:
        df.to_parquet(path, index=False, **kwargs)


def load_dataframe(path: str | Path) -> pd.DataFrame:
    """Load a parquet or CSV file into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Expected data file not found: {path}")
    if path.suffix == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def save_model(obj: Any, path: str | Path) -> None:
    """Serialize a model or artifact with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_model(path: str | Path) -> Any:
    """Deserialize a joblib artifact."""
    return joblib.load(path)


def get_feature_columns(config: dict[str, Any]) -> list[str]:
    """Return the ordered list of model feature column names from config."""
    feats = config["features"]
    return feats["demographic"] + feats["vitals"] + feats["labs"]


def mimic_table_path(config: dict[str, Any], table_key: str) -> Path:
    """
    Build the absolute path to a raw MIMIC-III CSV table.

    Parameters
    ----------
    table_key:
        Key under ``paths`` such as ``admissions_file``.
    """
    return Path(config["paths"]["data_dir"]) / config["paths"][table_key]
