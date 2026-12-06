"""
DiCE counterfactual explanations for the primary tree model.

CRITICAL: ``features_to_vary`` is restricted to actionable clinical features
(vitals and labs). Immutable demographics (age, gender) are explicitly excluded
because counterfactuals should only suggest clinically modifiable interventions,
not impossible changes to patient identity or age.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils import ensure_dirs, load_config, load_dataframe, load_model, save_dataframe, setup_logging

logger = setup_logging(__name__)

# Human-readable labels for plain-English counterfactual sentences
FEATURE_LABELS: dict[str, str] = {
    "hr_min": "minimum heart rate",
    "hr_max": "maximum heart rate",
    "hr_mean": "average heart rate",
    "spo2_min": "minimum SpO2",
    "spo2_max": "maximum SpO2",
    "spo2_mean": "average SpO2",
    "sbp_min": "minimum systolic BP",
    "sbp_max": "maximum systolic BP",
    "sbp_mean": "average systolic BP",
    "dbp_min": "minimum diastolic BP",
    "dbp_max": "maximum diastolic BP",
    "dbp_mean": "average diastolic BP",
    "rr_min": "minimum respiratory rate",
    "rr_max": "maximum respiratory rate",
    "rr_mean": "average respiratory rate",
    "temp_min": "minimum temperature",
    "temp_max": "maximum temperature",
    "temp_mean": "average temperature",
    "lactate_min": "minimum lactate",
    "lactate_max": "maximum lactate",
    "lactate_mean": "average lactate",
    "creatinine_min": "minimum creatinine",
    "creatinine_max": "maximum creatinine",
    "creatinine_mean": "average creatinine",
    "wbc_min": "minimum WBC",
    "wbc_max": "maximum WBC",
    "wbc_mean": "average WBC",
    "glucose_min": "minimum glucose",
    "glucose_max": "maximum glucose",
    "glucose_mean": "average glucose",
}


def risk_label(probability: float, threshold: float) -> str:
    """Map predicted probability to High/Low risk label."""
    return "High" if probability >= threshold else "Low"


def counterfactual_to_sentence(
    original: pd.Series,
    counterfactual: pd.Series,
    original_prob: float,
    cf_prob: float,
    threshold: float,
    actionable_features: list[str],
    tolerance: float = 1e-4,
) -> str:
    """
    Translate a counterfactual into a plain-English clinical sentence.

    Parameters
    ----------
    original, counterfactual:
        Feature vectors for the query and counterfactual points.
    original_prob, cf_prob:
        Model probabilities before and after the counterfactual change.
    actionable_features:
        Features allowed to vary (vitals/labs only).
    """
    changes: list[str] = []
    for feat in actionable_features:
        orig_val = original[feat]
        cf_val = counterfactual[feat]
        if abs(orig_val - cf_val) > tolerance:
            label = FEATURE_LABELS.get(feat, feat.replace("_", " "))
            direction = "rises to" if cf_val > orig_val else "drops to"
            if "spo2" in feat.lower():
                changes.append(f"{label} {direction} {cf_val:.1f}% (from {orig_val:.1f}%)")
            elif "hr" in feat and feat.startswith("hr"):
                changes.append(f"{label} {direction} {cf_val:.0f} bpm (from {orig_val:.0f} bpm)")
            elif "temp" in feat:
                changes.append(f"{label} {direction} {cf_val:.1f} °C (from {orig_val:.1f} °C)")
            else:
                changes.append(f"{label} {direction} {cf_val:.2f} (from {orig_val:.2f})")

    orig_risk = risk_label(original_prob, threshold)
    cf_risk = risk_label(cf_prob, threshold)

    if not changes:
        return (
            f"No actionable vital or lab changes were found; readmission risk remains "
            f"{orig_risk} ({original_prob:.0%})."
        )

    change_text = ", and ".join(changes)
    return (
        f"If {change_text}, readmission risk moves from {orig_risk} ({original_prob:.0%}) "
        f"to {cf_risk} ({cf_prob:.0%})."
    )


def compute_sparsity(original: pd.Series, counterfactual: pd.Series, features: list[str]) -> int:
    """Number of features changed between original and counterfactual."""
    return int(sum(abs(original[f] - counterfactual[f]) > 1e-4 for f in features))


def compute_proximity(
    original: pd.Series,
    counterfactual: pd.Series,
    features: list[str],
    feature_ranges: pd.Series,
) -> float:
    """
    Normalized L1 distance between original and counterfactual.

    Each dimension is scaled by the feature range from training data.
    """
    dist = 0.0
    for f in features:
        span = feature_ranges.get(f, 1.0)
        if span <= 0:
            span = 1.0
        dist += abs(original[f] - counterfactual[f]) / span
    return dist / max(len(features), 1)


def compute_validity(original_prob: float, cf_prob: float, threshold: float) -> int:
    """1 if counterfactual flipped the predicted class, else 0."""
    orig_class = int(original_prob >= threshold)
    cf_class = int(cf_prob >= threshold)
    return int(orig_class != cf_class)


class _DisplayedScore:
    """DiCE sees the same probability the site shows, including the out-of-range vital penalty."""

    def __init__(self, model: Any, feature_names: list[str]) -> None:
        self.model = model
        self.feature_names = feature_names

    def predict_proba(self, X) -> np.ndarray:
        from clinical_model import apply_clinical_penalty

        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names)
        raw = self.model.predict_proba(frame)[:, 1]
        adjusted = np.array(
            [apply_clinical_penalty(float(prob), frame.iloc[[i]]) for i, prob in enumerate(raw)]
        )
        return np.column_stack([1.0 - adjusted, adjusted])


def _build_dice_model(
    model: Any,
    X_train: pd.DataFrame,
    feature_names: list[str],
) -> Any:
    """Create a DiCE interface around the trained sklearn-compatible model."""
    import dice_ml
    from dice_ml import Dice

    if "readmission_30d" not in X_train.columns:
        raise ValueError("Training data for DiCE must include the readmission_30d label.")
    dice_frame = X_train[feature_names + ["readmission_30d"]].copy()
    continuous = [
        col
        for col in feature_names
        if pd.api.types.is_numeric_dtype(dice_frame[col])
    ]
    for col in feature_names:
        if col not in continuous:
            dice_frame[col] = dice_frame[col].astype("string").fillna("missing").astype(str)
    d = dice_ml.Data(
        dataframe=dice_frame,
        continuous_features=continuous,
        outcome_name="readmission_30d",
    )
    m = dice_ml.Model(model=_DisplayedScore(model, feature_names), backend="sklearn")
    return Dice(d, m, method="random")


def generate_counterfactuals(config: dict | None = None) -> pd.DataFrame:
    """
    Generate DiCE counterfactuals for high-risk test patients.

    Returns
    -------
    pd.DataFrame
        Metrics and plain-English summaries per patient.
    """
    config = config or load_config()
    ensure_dirs(config)

    models_dir = Path(config["paths"]["models_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])

    model = load_model(models_dir / config["paths"]["xgb_model_file"])
    feature_names: list[str] = load_model(models_dir / config["paths"]["feature_names_file"])

    train_df = load_dataframe(processed_dir / config["paths"]["train_file"])
    test_df = load_dataframe(processed_dir / config["paths"]["test_file"])

    threshold = config["project"]["risk_threshold"]
    actionable = config["features"]["actionable"]
    immutable = config["features"]["immutable"]

    # Explicit exclusion documented in code — demographics cannot be "changed"
    features_to_vary = [f for f in actionable if f not in immutable]
    logger.info(
        "DiCE features_to_vary: %d actionable features. Excluded immutable: %s",
        len(features_to_vary),
        immutable,
    )

    dice_exp = _build_dice_model(model, train_df, feature_names)
    feature_ranges = train_df[feature_names].max() - train_df[feature_names].min()

    X_test = test_df[feature_names]
    probs = model.predict_proba(X_test)[:, 1]
    test_df = test_df.copy()
    test_df["predicted_prob"] = probs

    high_risk = test_df[test_df["predicted_prob"] >= threshold].head(
        config["explainability"]["dice"]["num_samples"]
    )

    if len(high_risk) < config["explainability"]["dice"]["num_samples"]:
        logger.warning(
            "Only %d high-risk patients available (requested %d)",
            len(high_risk),
            config["explainability"]["dice"]["num_samples"],
        )

    results: list[dict[str, Any]] = []

    for idx, (_, row) in enumerate(high_risk.iterrows()):
        query = row[feature_names].to_frame().T
        orig_prob = float(row["predicted_prob"])

        try:
            cf_result = dice_exp.generate_counterfactuals(
                query,
                total_CFs=config["explainability"]["dice"]["num_counterfactuals"],
                features_to_vary=features_to_vary,
                desired_class="opposite",
            )
            cf_df = cf_result.cf_examples_list[0].final_cfs_df
            cf_row = cf_df.iloc[0]
            cf_prob = float(model.predict_proba(cf_row[feature_names].to_frame().T)[0, 1])
        except Exception as exc:
            logger.error("DiCE failed for patient index %s: %s", idx, exc)
            continue

        orig_series = row[feature_names]
        cf_series = cf_row[feature_names]

        sparsity = compute_sparsity(orig_series, cf_series, features_to_vary)
        proximity = compute_proximity(orig_series, cf_series, features_to_vary, feature_ranges)
        validity = compute_validity(orig_prob, cf_prob, threshold)
        sentence = counterfactual_to_sentence(
            orig_series, cf_series, orig_prob, cf_prob, threshold, features_to_vary
        )

        record = {
            "patient_index": idx,
            "subject_id": row.get("SUBJECT_ID", np.nan),
            "original_probability": round(orig_prob, 4),
            "counterfactual_probability": round(cf_prob, 4),
            "original_risk": risk_label(orig_prob, threshold),
            "counterfactual_risk": risk_label(cf_prob, threshold),
            "sparsity": sparsity,
            "proximity": round(proximity, 4),
            "validity": validity,
            "plain_english": sentence,
        }
        results.append(record)
        print(f"\n--- Patient {idx + 1} ---")
        print(sentence)
        print(f"Sparsity: {sparsity} | Proximity: {proximity:.4f} | Validity: {validity}")

    results_df = pd.DataFrame(results)
    out_path = Path(config["paths"]["outputs_dir"]) / config["paths"]["counterfactuals_file"]
    save_dataframe(results_df, out_path)
    logger.info("Saved counterfactuals to %s", out_path)
    return results_df


def _lowest_vital_score(
    model: Any,
    train_df: pd.DataFrame,
    query: pd.DataFrame,
    feature_names: list[str],
    vary: list[str],
) -> tuple[pd.DataFrame, float]:
    """Greedy search over typical training values. Only a change that lowers the displayed score is kept."""
    scorer = _DisplayedScore(model, feature_names)
    current = query.copy()
    best = float(scorer.predict_proba(current)[0, 1])
    for feat in vary:
        observed = pd.to_numeric(train_df[feat], errors="coerce").dropna()
        if observed.empty:
            continue
        candidates = [float(observed.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
        chosen = float(current.iloc[0][feat])
        for value in candidates:
            trial = current.copy()
            trial.iloc[0, trial.columns.get_loc(feat)] = value
            prob = float(scorer.predict_proba(trial)[0, 1])
            if prob + 1e-4 < best:
                best = prob
                chosen = value
        current.iloc[0, current.columns.get_loc(feat)] = chosen
    return current, best


def generate_single_counterfactual_details(
    model: Any,
    train_df: pd.DataFrame,
    query: pd.DataFrame,
    feature_names: list[str],
    actionable_features: list[str],
    threshold: float,
    tolerance: float = 1e-4,
) -> dict[str, Any]:
    """
    Generate one counterfactual plus structured from→to changes for the UI.

    Search logic matches ``generate_single_counterfactual``; this only adds
    the change list and feature vector the What-if Lab needs.
    """
    query_filled = query[feature_names].copy()
    original = query.iloc[0]
    vary = [feat for feat in actionable_features if feat in query_filled.columns and pd.notna(original.get(feat))]
    for col in feature_names:
        if pd.api.types.is_numeric_dtype(query_filled[col]):
            if query_filled[col].isna().any():
                fill = pd.to_numeric(train_df[col], errors="coerce").median()
                query_filled[col] = query_filled[col].fillna(0.0 if pd.isna(fill) else float(fill))
        else:
            query_filled[col] = query_filled[col].astype("string").fillna("missing").astype(str)
    orig_prob = float(_DisplayedScore(model, feature_names).predict_proba(query_filled)[0, 1])

    if orig_prob < threshold:
        sentence = (
            f"Patient is already Low risk ({orig_prob:.0%}); no High→Low counterfactual needed."
        )
        return {
            "sentence": sentence,
            "original_prob": orig_prob,
            "cf_prob": orig_prob,
            "needed": False,
            "changes": [],
            "cf_values": {},
        }

    try:
        dice_exp = _build_dice_model(model, train_df, feature_names)
        cf_result = dice_exp.generate_counterfactuals(
            query_filled,
            total_CFs=1,
            features_to_vary=vary or actionable_features,
            desired_class="opposite",
        )
        cf_df = cf_result.cf_examples_list[0].final_cfs_df
    except Exception:
        cf_df = None
    if cf_df is None or cf_df.empty:
        lowered, lowered_prob = _lowest_vital_score(model, train_df, query_filled, feature_names, vary)
        changes = []
        for feat in vary:
            orig_val = float(query_filled.iloc[0][feat])
            new_val = float(lowered.iloc[0][feat])
            if abs(orig_val - new_val) > tolerance:
                changes.append({"feature": feat, "from": orig_val, "to": new_val})
        if not changes:
            sentence = (
                f"No vital or lab change drops this stay below {threshold:.0%}. "
                "ICU discharge destination stays fixed in this search, and it accounts for most of the score."
            )
            return {
                "sentence": sentence,
                "original_prob": orig_prob,
                "cf_prob": orig_prob,
                "needed": True,
                "changes": [],
                "cf_values": {},
            }
        sentence = counterfactual_to_sentence(
            query_filled.iloc[0],
            lowered.iloc[0],
            orig_prob,
            lowered_prob,
            threshold,
            vary,
            tolerance=tolerance,
        )
        return {
            "sentence": sentence,
            "original_prob": orig_prob,
            "cf_prob": lowered_prob,
            "needed": True,
            "changes": changes,
            "cf_values": {feat: float(lowered.iloc[0][feat]) for feat in vary},
        }
    cf_row = cf_df.iloc[0]
    cf_prob = float(_DisplayedScore(model, feature_names).predict_proba(cf_row[feature_names].to_frame().T)[0, 1])

    orig_series = query_filled.iloc[0]
    changes: list[dict[str, Any]] = []
    for feat in actionable_features:
        orig_val = float(orig_series[feat])
        cf_val = float(cf_row[feat])
        if abs(orig_val - cf_val) > tolerance:
            changes.append({"feature": feat, "from": orig_val, "to": cf_val})

    sentence = counterfactual_to_sentence(
        orig_series,
        cf_row[feature_names],
        orig_prob,
        cf_prob,
        threshold,
        actionable_features,
        tolerance=tolerance,
    )
    return {
        "sentence": sentence,
        "original_prob": orig_prob,
        "cf_prob": cf_prob,
        "needed": True,
        "changes": changes,
        "cf_values": {feat: float(cf_row[feat]) for feat in actionable_features},
    }


def generate_single_counterfactual(
    model: Any,
    train_df: pd.DataFrame,
    query: pd.DataFrame,
    feature_names: list[str],
    actionable_features: list[str],
    threshold: float,
) -> tuple[str, float, float]:
    """
    Generate one counterfactual for Streamlit (returns sentence and probabilities).

    Used when a user submits a patient profile in the web app.
    """
    details = generate_single_counterfactual_details(
        model, train_df, query, feature_names, actionable_features, threshold
    )
    return details["sentence"], details["original_prob"], details["cf_prob"]


def main() -> None:
    """CLI entry point for DiCE counterfactual generation."""
    parser = argparse.ArgumentParser(description="Generate DiCE counterfactual explanations.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    df = generate_counterfactuals(config)
    if not df.empty:
        print("\n=== Counterfactual Summary ===")
        print(df[["patient_index", "sparsity", "proximity", "validity", "plain_english"]].to_string(index=False))


if __name__ == "__main__":
    main()
