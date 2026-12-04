"""
Evaluate trained models: AUROC, AUPRC, Brier score, and calibration curves.

Outputs a side-by-side comparison table saved as CSV in ``outputs/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

from utils import ensure_dirs, load_config, load_dataframe, load_model, save_dataframe, setup_logging

logger = setup_logging(__name__)


def _predict_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities from a fitted classifier."""
    proba = model.predict_proba(X)
    return proba[:, 1]


def _compute_metrics(y_true: pd.Series, y_prob: np.ndarray) -> dict[str, float]:
    """Compute AUROC, AUPRC, and Brier score."""
    return {
        "AUROC": roc_auc_score(y_true, y_prob),
        "AUPRC": average_precision_score(y_true, y_prob),
        "Brier": brier_score_loss(y_true, y_prob),
    }


def _plot_calibration(
    y_true: pd.Series,
    prob_dict: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    """Plot calibration curves for all models on one figure."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

    for name, probs in prob_dict.items():
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=name)

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curves — ICU 30-Day Readmission")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved calibration plot to %s", output_path)


def evaluate_models(config: dict | None = None) -> pd.DataFrame:
    """
    Evaluate primary and EBM models on the held-out test set.

    Returns
    -------
    pd.DataFrame
        Comparison table with one row per model.
    """
    config = config or load_config()
    ensure_dirs(config)

    models_dir = Path(config["paths"]["models_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])

    primary = load_model(models_dir / config["paths"]["xgb_model_file"])
    ebm = load_model(models_dir / config["paths"]["ebm_model_file"])
    feature_names: list[str] = load_model(models_dir / config["paths"]["feature_names_file"])

    test_df = load_dataframe(processed_dir / config["paths"]["test_file"])
    X_test = test_df[feature_names]
    y_test = test_df["readmission_30d"]

    primary_name = type(getattr(primary, "base_model", primary)).__name__
    prob_primary = _predict_proba(primary, X_test)
    prob_ebm = _predict_proba(ebm, X_test)

    rows = [
        {"Model": primary_name, **_compute_metrics(y_test, prob_primary)},
        {"Model": "ExplainableBoostingClassifier", **_compute_metrics(y_test, prob_ebm)},
    ]
    comparison = pd.DataFrame(rows)

    outputs_dir = Path(config["paths"]["outputs_dir"])
    metrics_path = outputs_dir / config["paths"]["metrics_file"]
    save_dataframe(comparison, metrics_path)
    logger.info("Saved metrics to %s", metrics_path)

    cal_path = figures_dir / "calibration_curve.png"
    _plot_calibration(
        y_test,
        {primary_name: prob_primary, "EBM": prob_ebm},
        cal_path,
    )

    print("\n=== Model Comparison ===")
    print(comparison.to_string(index=False))
    return comparison


def main() -> None:
    """CLI entry point for model evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate readmission risk models.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    evaluate_models(config)


if __name__ == "__main__":
    main()
