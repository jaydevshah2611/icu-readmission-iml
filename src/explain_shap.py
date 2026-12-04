"""
SHAP TreeExplainer for the primary XGBoost/LightGBM model.

Generates a summary plot and dependence plots for top features; saves PNGs
to ``outputs/figures/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from utils import ensure_dirs, load_config, load_dataframe, load_model, setup_logging

logger = setup_logging(__name__)


def _get_top_features(shap_values: np.ndarray, feature_names: list[str], n: int) -> list[str]:
    """Return feature names with highest mean |SHAP| values."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    return [feature_names[i] for i in order[:n]]


def generate_shap_plots(config: dict | None = None) -> dict[str, Path]:
    """
    Create SHAP summary and dependence plots for the test set.

    Returns
    -------
    dict
        Mapping of plot name to saved file path.
    """
    config = config or load_config()
    ensure_dirs(config)

    models_dir = Path(config["paths"]["models_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])

    model = load_model(models_dir / config["paths"]["xgb_model_file"])
    if hasattr(model, "base_model"):
        model = model.base_model
    feature_names: list[str] = load_model(models_dir / config["paths"]["feature_names_file"])
    test_df = load_dataframe(processed_dir / config["paths"]["test_file"])
    X_test = test_df[feature_names]

    # Limit background size for speed on larger datasets
    background = shap.sample(X_test, min(100, len(X_test)), random_state=config["project"]["random_seed"])
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Handle binary classification output shape variations
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    saved: dict[str, Path] = {}

    # Summary plot
    summary_path = figures_dir / "shap_summary.png"
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False, max_display=config["explainability"]["shap"]["max_display"])
    plt.tight_layout()
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()
    saved["summary"] = summary_path
    logger.info("Saved SHAP summary plot to %s", summary_path)

    # Dependence plots for top features
    top_n = config["explainability"]["shap"]["dependence_top_n"]
    top_features = _get_top_features(np.asarray(shap_values), feature_names, top_n)

    for feat in top_features:
        dep_path = figures_dir / f"shap_dependence_{feat}.png"
        plt.figure(figsize=(8, 5))
        shap.dependence_plot(feat, shap_values, X_test, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(dep_path, dpi=150, bbox_inches="tight")
        plt.close()
        saved[f"dependence_{feat}"] = dep_path
        logger.info("Saved SHAP dependence plot for %s to %s", feat, dep_path)

    return saved


def explain_single_prediction(
    model: Any,
    X_row: pd.DataFrame,
    feature_names: list[str],
) -> tuple[np.ndarray, shap.Explanation]:
    """
    Compute SHAP values for a single patient row (used by Streamlit).

    Returns SHAP values array and Explanation object for force/bar plots.
    """
    tree = model.base_model if hasattr(model, "base_model") else model
    explainer = shap.TreeExplainer(tree)
    shap_values = explainer.shap_values(X_row[feature_names])
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    explanation = shap.Explanation(
        values=shap_values[0],
        base_values=explainer.expected_value if not isinstance(explainer.expected_value, list) else explainer.expected_value[1],
        data=X_row[feature_names].iloc[0].values,
        feature_names=feature_names,
    )
    return np.asarray(shap_values), explanation


def main() -> None:
    """CLI entry point for SHAP explanation generation."""
    parser = argparse.ArgumentParser(description="Generate SHAP explanations.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    paths = generate_shap_plots(config)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
