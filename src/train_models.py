"""
Train XGBoost (or LightGBM) and Explainable Boosting Machine (EBM) classifiers.

Class imbalance is handled via ``class_weight='balanced'`` by default because it
avoids synthetic oversampling leakage and integrates cleanly with tree-based APIs.
Set ``training.imbalance_strategy: smote`` in config.yaml to use SMOTE instead.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

from clinical_model import ClinicalReadmissionModel
from utils import (
    ensure_dirs,
    get_feature_columns,
    load_config,
    load_dataframe,
    save_dataframe,
    save_model,
    setup_logging,
)

logger = setup_logging(__name__)


def _load_feature_matrix(config: dict) -> Tuple[pd.DataFrame, pd.Series, list[str], pd.DataFrame]:
    """Load processed features and return X, y, feature names, and identifier columns."""
    features_path = Path(config["paths"]["processed_dir"]) / config["paths"]["features_file"]
    df = load_dataframe(features_path)
    feature_cols = get_feature_columns(config)
    X = df[feature_cols].copy()
    y = df["readmission_30d"].astype(int)
    id_cols = df[["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID"]].copy()
    return X, y, feature_cols, id_cols


def _apply_imbalance_strategy(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    strategy: str,
    random_seed: int,
) -> Tuple[pd.DataFrame, pd.Series, np.ndarray | None]:
    """
    Return resampled training data and optional sample weights.

    - ``class_weight``: no resampling; weights computed for EBM
    - ``smote``: SMOTE oversampling on training fold only
    """
    if strategy == "smote":
        from imblearn.over_sampling import SMOTE

        smote = SMOTE(random_state=random_seed)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        X_res = pd.DataFrame(X_res, columns=X_train.columns)
        y_res = pd.Series(y_res, name="readmission_30d")
        logger.info("SMOTE applied: train size %d -> %d", len(X_train), len(X_res))
        return X_res, y_res, None

    if strategy == "none":
        logger.info("No resampling and no class weights")
        return X_train, y_train, None

    # class_weight — no synthetic samples, preserves original distribution
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
    logger.info("Using class_weight='balanced' (no resampling)")
    return X_train, y_train, sample_weights


def _build_xgboost(config: dict) -> Any:
    """Instantiate an XGBoost classifier with config hyperparameters."""
    from xgboost import XGBClassifier

    params = dict(config["training"]["xgboost"])
    params.update({"random_state": config["project"]["random_seed"]})
    # scale_pos_weight approximates balanced class weight for binary classification
    return XGBClassifier(**params)


def _build_lightgbm(config: dict) -> Any:
    """Instantiate a LightGBM classifier with config hyperparameters."""
    from lightgbm import LGBMClassifier

    params = dict(config["training"]["lightgbm"])
    params.update({"random_state": config["project"]["random_seed"], "class_weight": "balanced"})
    return LGBMClassifier(**params)


def _build_primary_model(config: dict) -> Any:
    """Return XGBoost or LightGBM based on config."""
    model_name = config["training"].get("primary_model", "xgboost").lower()
    if model_name == "lightgbm":
        return _build_lightgbm(config)
    return _build_xgboost(config)


def _fit_primary_model(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    strategy: str,
) -> Any:
    """Fit primary tree model with appropriate imbalance handling."""
    if strategy == "class_weight" and "XGB" in type(model).__name__:
        n_neg = (y_train == 0).sum()
        n_pos = max((y_train == 1).sum(), 1)
        model.set_params(scale_pos_weight=float(n_neg) / float(n_pos))
    model.fit(X_train, y_train)
    return model


def _build_ebm(config: dict) -> ExplainableBoostingClassifier:
    """Instantiate EBM with config hyperparameters."""
    params = dict(config["training"]["ebm"])
    params["random_state"] = config["project"]["random_seed"]
    return ExplainableBoostingClassifier(**params)


def train_models(config: dict | None = None) -> dict[str, Any]:
    """
    Train primary (XGBoost/LightGBM) and EBM models; save artifacts.

    Returns
    -------
    dict
        Keys: ``xgb_model``, ``ebm_model``, ``feature_names``, ``X_test``, ``y_test``
    """
    config = config or load_config()
    ensure_dirs(config)

    seed = config["project"]["random_seed"]
    strategy = config["training"]["imbalance_strategy"]
    test_size = config["training"]["test_size"]

    X, y, feature_cols, ids = _load_feature_matrix(config)

    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X, y, ids, test_size=test_size, random_state=seed, stratify=y
    )

    X_train_fit, y_train_fit, sample_weights = _apply_imbalance_strategy(
        X_train, y_train, strategy, seed
    )

    # --- Primary black-box model ---
    primary = _build_primary_model(config)
    primary = _fit_primary_model(primary, X_train_fit, y_train_fit, strategy)
    primary = ClinicalReadmissionModel(base_model=primary, feature_names=feature_cols)
    primary.fit(X_train)
    logger.info("Primary model (%s) trained with clinical out-of-range penalty", type(primary.base_model).__name__)

    # --- EBM (inherently interpretable) ---
    ebm = _build_ebm(config)
    if sample_weights is not None and strategy == "class_weight":
        ebm.fit(X_train, y_train, sample_weight=sample_weights)
    else:
        ebm.fit(X_train_fit, y_train_fit)
    logger.info("EBM trained")

    models_dir = Path(config["paths"]["models_dir"])
    save_model(primary, models_dir / config["paths"]["xgb_model_file"])
    save_model(ebm, models_dir / config["paths"]["ebm_model_file"])
    save_model(feature_cols, models_dir / config["paths"]["feature_names_file"])

    processed_dir = Path(config["paths"]["processed_dir"])
    train_out = pd.concat([ids_train.reset_index(drop=True), X_train.reset_index(drop=True)], axis=1)
    train_out["readmission_30d"] = y_train.values
    test_out = pd.concat([ids_test.reset_index(drop=True), X_test.reset_index(drop=True)], axis=1)
    test_out["readmission_30d"] = y_test.values
    save_dataframe(train_out, processed_dir / config["paths"]["train_file"])
    save_dataframe(test_out, processed_dir / config["paths"]["test_file"])

    # Save sample patients for Streamlit dropdown (from real processed test set)
    sample_count = config["streamlit"]["sample_patient_count"]
    sample_df = test_out.reset_index(drop=True).head(sample_count).copy()
    sample_df["patient_label"] = sample_df.apply(
        lambda r: (
            f"Subject {r['SUBJECT_ID']} | ICU stay {int(r['ICUSTAY_ID'])} "
            f"| age {r['age']:.0f} | {'M' if r['gender_male'] else 'F'}"
        ),
        axis=1,
    )
    save_dataframe(
        sample_df,
        processed_dir / config["paths"]["sample_patients_file"],
    )

    logger.info("Models and splits saved to %s", models_dir)
    return {
        "primary_model": primary,
        "ebm_model": ebm,
        "feature_names": feature_cols,
        "X_test": X_test,
        "y_test": y_test,
    }


def main() -> None:
    """CLI entry point for model training."""
    parser = argparse.ArgumentParser(description="Train readmission risk models.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    artifacts = train_models(config)
    print(f"Primary model: {type(artifacts['primary_model']).__name__}")
    print(f"Test set size: {len(artifacts['X_test'])}")


if __name__ == "__main__":
    main()
