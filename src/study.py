"""Honest checks that do not retune the deployed model.

Ablations use the deployed L2 specification (saga, C=10) with preprocessing
and Platt scaling fit inside each training fold. C is not re-selected, so a
smaller feature set cannot win by picking a different penalty.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from model_bundle import RareGrouper  # noqa: E402
from train_eval import (  # noqa: E402
    CATEGORICAL,
    RARE_COLUMNS,
    SEED,
    build_cohort,
    build_features,
    label_stays,
    load_patients,
    modeling_columns,
)
from utils import load_config  # noqa: E402

FORBIDDEN_TOKENS = ("hospitaldischarge", "hospital_los", "hospitallos")
APACHE_PREFIXES = ("apache_", "aps_")
VITAL_LAB_STEMS = (
    "hr_",
    "rr_",
    "spo2_",
    "sbp_",
    "map_",
    "temp_",
    "creatinine_",
    "bun_",
    "wbc_",
    "hgb_",
    "platelets_",
    "sodium_",
    "potassium_",
    "lactate_",
    "bicarbonate_",
    "bilirubin_",
)
WARD_HOME = {
    "Floor",
    "Acute Care/Floor",
    "Home",
    "Telemetry",
    "Nursing Home",
    "Rehabilitation",
    "Skilled Nursing Facility",
    "SNF",
}
STEP_OR_ICU = {"Other ICU", "Step-Down Unit (SDU)", "ICU", "Other ICU (CABG)"}


def forbidden_columns(columns: list[str]) -> list[str]:
    bad = []
    for col in columns:
        lowered = col.lower()
        if any(token in lowered for token in FORBIDDEN_TOKENS) or lowered.startswith("actual"):
            bad.append(col)
    return bad


def _preprocessor(numeric: list[str], categorical: list[str]) -> Pipeline:
    transformers = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            )
        )
    rare = [col for col in RARE_COLUMNS if col in categorical]
    return Pipeline(
        [
            ("rare", RareGrouper(columns=rare, min_count=25)),
            ("columns", ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)),
        ]
    )


def _logistic(seed: int) -> LogisticRegression:
    return LogisticRegression(C=10.0, penalty="l2", solver="saga", max_iter=2500, random_state=seed)


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def evaluate_l2(frame: pd.DataFrame, repeats: int = 5) -> dict:
    """25 patient-level evaluations of L2 logistic at the deployed C."""
    numeric, categorical = modeling_columns(frame)
    categorical = [col for col in categorical if col in frame.columns]
    numeric = [col for col in numeric if col in frame.columns]
    leaked = forbidden_columns(numeric + categorical)
    if leaked:
        raise RuntimeError(f"Forbidden columns in ablation matrix: {leaked}")
    X = frame[numeric + categorical].reset_index(drop=True)
    y = frame["readmission_30d"].to_numpy().astype(int)
    groups = frame["SUBJECT_ID"].astype(str).to_numpy()
    rows = []
    for repeat in range(repeats):
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + repeat)
        for fold, (tr, te) in enumerate(outer.split(X, y, groups)):
            inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED + 100 * (repeat + 1) + fold)
            oof = np.full(len(tr), np.nan)
            X_tr, y_tr, g_tr = X.iloc[tr], y[tr], groups[tr]
            for inner_i, (itr, iva) in enumerate(inner.split(X_tr, y_tr, g_tr)):
                pipe = Pipeline([("prep", _preprocessor(numeric, categorical)), ("model", _logistic(SEED + inner_i))])
                pipe.fit(X_tr.iloc[itr], y_tr[itr])
                oof[iva] = pipe.predict_proba(X_tr.iloc[iva])[:, 1]
            platt = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500, random_state=SEED)
            finite = np.isfinite(oof)
            platt.fit(oof[finite].reshape(-1, 1), y_tr[finite])
            if float(platt.coef_.ravel()[0]) < 0:
                platt = None
            final = Pipeline([("prep", _preprocessor(numeric, categorical)), ("model", _logistic(SEED + repeat * 17 + fold))])
            final.fit(X_tr, y_tr)
            raw = final.predict_proba(X.iloc[te])[:, 1]
            scores = raw if platt is None else platt.predict_proba(raw.reshape(-1, 1))[:, 1]
            rows.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "auroc": _safe_auc(y[te], scores),
                    "auprc": float(average_precision_score(y[te], scores)),
                    "brier": float(brier_score_loss(y[te], scores)),
                    "n_test": int(len(te)),
                    "n_train": int(len(tr)),
                }
            )
            print(f"  repeat {repeat + 1} fold {fold + 1} AUROC {rows[-1]['auroc']:.3f}", flush=True)
    table = pd.DataFrame(rows)
    return _pack(table, float(y.mean()))


def _pack(table: pd.DataFrame, positive_rate: float) -> dict:
    auroc = table["auroc"].to_numpy()
    auprc = table["auprc"].to_numpy()
    brier = table["brier"].to_numpy()
    return {
        "n_evaluations": int(len(table)),
        "specification": "L2 logistic, saga, C=10, Platt on inner 3-fold training scores, preprocessing inside the training fold",
        "positive_rate": positive_rate,
        "auroc_mean": float(np.nanmean(auroc)),
        "auroc_ci95": [float(np.nanpercentile(auroc, 2.5)), float(np.nanpercentile(auroc, 97.5))],
        "auprc_mean": float(np.nanmean(auprc)),
        "auprc_ci95": [float(np.nanpercentile(auprc, 2.5)), float(np.nanpercentile(auprc, 97.5))],
        "brier_mean": float(np.nanmean(brier)),
        "brier_ci95": [float(np.nanpercentile(brier, 2.5)), float(np.nanpercentile(brier, 97.5))],
        "auroc_folds": [float(v) for v in auroc],
        "auprc_folds": [float(v) for v in auprc],
        "brier_folds": [float(v) for v in brier],
        "n_train_mean": float(table["n_train"].mean()),
        "n_test_mean": float(table["n_test"].mean()),
    }


def feature_view(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    keep_id = ["SUBJECT_ID", "readmission_30d"]
    columns = modeling_columns(frame)
    all_cols = columns[0] + columns[1]
    if name == "all":
        chosen = all_cols
    elif name == "destination_only":
        chosen = ["discharge_location"]
    elif name == "no_destination":
        chosen = [col for col in all_cols if col != "discharge_location"]
    elif name == "no_destination_no_apache":
        chosen = [col for col in all_cols if col != "discharge_location" and not col.startswith(APACHE_PREFIXES)]
    elif name == "vitals_labs":
        chosen = [col for col in all_cols if col.startswith(VITAL_LAB_STEMS)]
    else:
        raise KeyError(name)
    return frame[keep_id + chosen].copy()


def nadeau_bengio(diff: np.ndarray, n_train: float, n_test: float) -> dict:
    """Corrected resampled t-test. Variance is inflated by n_test/n_train."""
    diff = np.asarray(diff, dtype=float)
    mean = float(diff.mean())
    variance = float(diff.var(ddof=1))
    corrected = (1.0 / len(diff) + n_test / n_train) * variance
    se = float(np.sqrt(corrected))
    t_stat = mean / se if se else float("nan")
    df = len(diff) - 1
    p_value = float(2 * stats.t.sf(abs(t_stat), df)) if np.isfinite(t_stat) else float("nan")
    return {
        "mean_difference": mean,
        "t": t_stat,
        "df": df,
        "p_value": p_value,
        "significant_at_0.05": bool(p_value < 0.05) if np.isfinite(p_value) else False,
    }


def paired_comparisons(metrics: dict) -> dict:
    by_name = {row["model"]: row for row in metrics["models"]}
    reference = by_name["l2_logistic"]
    n_train = 2375 * 0.8
    n_test = 2375 * 0.2
    out = {}
    for name, row in by_name.items():
        if name == "l2_logistic":
            continue
        out[name] = {
            metric: nadeau_bengio(
                np.asarray(row[f"{metric}_folds"]) - np.asarray(reference[f"{metric}_folds"]),
                n_train,
                n_test,
            )
            for metric in ("auroc", "auprc", "brier")
        }
    return {
        "method": "Nadeau-Bengio corrected resampled t-test on the 25 paired fold scores",
        "reference": "l2_logistic",
        "note": (
            "A positive AUROC or AUPRC difference means the other model scored higher than L2 logistic. "
            "A positive Brier difference means the other model is worse calibrated in the square-error sense. "
            "Model choice and the reported intervals use the same 25 evaluations, so the deployed pick is not a nested selection."
        ),
        "comparisons": out,
    }


def label_audit(config: dict) -> dict:
    patients = load_patients(config)
    labeled = label_stays(patients)
    later = patients[["patientunitstayid", "patienthealthsystemstayid", "unitvisitnumber", "admit_min", "discharge_min"]].rename(
        columns={"patientunitstayid": "later_stay", "unitvisitnumber": "later_visit", "admit_min": "later_admit", "discharge_min": "later_discharge"}
    )
    paired = patients.merge(later, on="patienthealthsystemstayid", how="left")
    paired = paired[paired["patientunitstayid"] != paired["later_stay"]]
    higher = paired[paired["later_visit"].gt(paired["unitvisitnumber"])]
    at_or_after = higher[higher["later_admit"].ge(higher["discharge_min"])]
    strict_after = higher[higher["later_admit"].gt(higher["discharge_min"])]
    same_timestamp = higher[higher["later_admit"].eq(higher["discharge_min"])]
    overlap = higher[higher["later_admit"].lt(higher["discharge_min"])]
    adult = build_cohort(labeled, float(config["project"]["min_adult_age"]), drop_hospital_death=False)
    adult_ids = set(adult["patientunitstayid"])
    gap0_ids = set(same_timestamp["patientunitstayid"]).intersection(adult_ids)
    ge_ids = set(at_or_after["patientunitstayid"]).intersection(adult_ids)
    gt_ids = set(strict_after["patientunitstayid"]).intersection(adult_ids)
    locations = adult["discharge_location"].value_counts(dropna=False)
    ward = adult[adult["discharge_location"].isin(WARD_HOME)]
    return {
        "rule": "higher unitvisitnumber and later admission at or after this discharge, same patienthealthsystemstayid",
        "adult_alive_stays": int(len(adult)),
        "positives_at_or_after": int(len(ge_ids)),
        "positives_strict_after": int(len(gt_ids)),
        "stays_with_a_same_timestamp_later_stay": int(len(gap0_ids)),
        "positives_that_depend_on_gap_of_zero": int(len(ge_ids - gt_ids)),
        "higher_visit_but_overlapping_time_not_labeled": int(overlap["patientunitstayid"].nunique()),
        "same_timestamp_pairs": int(len(same_timestamp)),
        "discharge_location_counts": {str(k): int(v) for k, v in locations.items()},
        "ward_or_home_stays": int(len(ward)),
        "ward_or_home_positives": int(ward["readmission_30d"].sum()),
        "ward_or_home_patients": int(ward["uniquepid"].nunique()),
        "ward_or_home_positive_rate": float(ward["readmission_30d"].mean()) if len(ward) else None,
        "ward_home_values": sorted(WARD_HOME),
        "excluded_transfer_values_if_present": sorted(set(locations.index.astype(str)).intersection(STEP_OR_ICU) | {v for v in locations.index.astype(str) if "step" in v.lower() or v.lower() == "icu" or "other icu" in v.lower()}),
    }


def load_feature_frame(config: dict) -> pd.DataFrame:
    path = ROOT / config["paths"]["processed_dir"] / config["paths"]["features_file"]
    frame = pd.read_parquet(path)
    leaked = forbidden_columns(list(frame.columns))
    if leaked:
        raise RuntimeError(f"Forbidden columns in features.parquet: {leaked}")
    return frame


def in_sample_destination_auc(frame: pd.DataFrame) -> float:
    """Optimistic score: fit and score on the same rows. Not a cross-validated number."""
    y = frame["readmission_30d"].to_numpy().astype(int)
    X = frame[["discharge_location"]]
    pipe = Pipeline([("prep", _preprocessor([], ["discharge_location"])), ("model", _logistic(SEED))])
    pipe.fit(X, y)
    scores = pipe.predict_proba(X)[:, 1]
    return float(roc_auc_score(y, scores))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _calibration(y: np.ndarray, scores: np.ndarray, bins: int = 10) -> dict:
    scores = np.clip(scores, 1e-6, 1 - 1e-6)
    logit = np.log(scores / (1 - scores)).reshape(-1, 1)
    fit = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=500)
    fit.fit(logit, y)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    curve = []
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (scores >= left) & (scores < right if right < 1 else scores <= right)
        if not mask.any():
            continue
        conf = float(scores[mask].mean())
        obs = float(y[mask].mean())
        weight = float(mask.mean())
        ece += weight * abs(obs - conf)
        curve.append({"n": int(mask.sum()), "mean_predicted": conf, "observed_rate": obs})
    brier = float(brier_score_loss(y, scores))
    base = float(brier_score_loss(y, np.full(len(y), y.mean())))
    return {
        "source": "repeat-0 out-of-fold scores, one patient-level 5-fold split, not the mean of 25 evaluations",
        "calibration_slope": float(fit.coef_.ravel()[0]),
        "calibration_intercept": float(fit.intercept_.ravel()[0]),
        "ece_10bin": ece,
        "brier": brier,
        "brier_constant": base,
        "brier_skill_score": float(1 - brier / base) if base else None,
        "reliability": curve,
    }


def _operating_points(y: np.ndarray, scores: np.ndarray) -> list[dict]:
    order = np.argsort(-scores)
    y_sorted = y[order]
    rows = []
    for fraction in (0.05, 0.10, 0.20):
        k = max(1, int(round(len(y) * fraction)))
        flagged = np.zeros(len(y), dtype=int)
        flagged[order[:k]] = 1
        tn, fp, fn, tp = confusion_matrix(y, flagged).ravel()
        sens = tp / (tp + fn) if tp + fn else float("nan")
        spec = tn / (tn + fp) if tn + fp else float("nan")
        ppv = tp / (tp + fp) if tp + fp else float("nan")
        npv = tn / (tn + fn) if tn + fn else float("nan")
        rows.append(
            {
                "flag_top_fraction": fraction,
                "n_flagged": int(k),
                "sensitivity": float(sens),
                "specificity": float(spec),
                "ppv": float(ppv),
                "npv": float(npv),
                "number_needed_to_review": float(1 / ppv) if ppv else None,
            }
        )
    return rows


def calibration_report() -> dict:
    oof = pd.read_parquet(ROOT / "results" / "oof_repeat0.parquet")
    y = oof["y"].to_numpy().astype(int)
    report = {}
    for name in ("l2_logistic", "elastic_net", "xgboost", "ebm", "ensemble"):
        scores = oof[name].to_numpy().astype(float)
        mask = np.isfinite(scores)
        block = _calibration(y[mask], scores[mask])
        block["thresholds"] = _operating_points(y[mask], scores[mask])
        report[name] = block
    return report


def run_fast(config: dict) -> None:
    results = ROOT / "results"
    audit = label_audit(config)
    frame = load_feature_frame(config)
    audit["in_sample_destination_only_auroc"] = in_sample_destination_auc(frame)
    audit["in_sample_note"] = "Fit and scored on the same rows. This is optimistic and is not the cross-validated ablation."
    write_json(results / "label_audit.json", audit)
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    write_json(results / "comparisons.json", paired_comparisons(metrics))
    write_json(results / "calibration.json", calibration_report())
    print(json.dumps({k: audit[k] for k in ("positives_at_or_after", "positives_strict_after", "positives_that_depend_on_gap_of_zero", "higher_visit_but_overlapping_time_not_labeled", "in_sample_destination_only_auroc", "ward_or_home_stays", "ward_or_home_positives")}, indent=2))


def run_ablation(config: dict) -> None:
    frame = load_feature_frame(config)
    results = ROOT / "results"
    payload = {
        "protocol": "Same 5x5 patient-level splits, seeds 42-46. Deployed L2 C=10, not re-tuned.",
        "views": {},
    }
    for name in ("all", "destination_only", "no_destination", "no_destination_no_apache", "vitals_labs"):
        print(f"\n=== {name} ===", flush=True)
        view = feature_view(frame, name)
        payload["views"][name] = evaluate_l2(view)
        payload["views"][name]["n_rows"] = int(len(view))
        payload["views"][name]["n_features"] = int(view.shape[1] - 2)
        write_json(results / "ablation.json", payload)
    ward = frame[frame["discharge_location"].isin(WARD_HOME)].copy()
    print("\n=== ward_or_home ===", flush=True)
    payload["ward_or_home"] = evaluate_l2(feature_view(ward, "all"))
    payload["ward_or_home"]["n_rows"] = int(len(ward))
    payload["ward_or_home"]["n_positives"] = int(ward["readmission_30d"].sum())
    payload["ward_or_home"]["n_patients"] = int(ward["SUBJECT_ID"].nunique())
    write_json(results / "ablation.json", payload)
    patients = label_stays(load_patients(config))
    later = patients[["patientunitstayid", "patienthealthsystemstayid", "unitvisitnumber", "admit_min"]].rename(
        columns={"patientunitstayid": "later_stay", "unitvisitnumber": "later_visit", "admit_min": "later_admit"}
    )
    paired = patients.merge(later, on="patienthealthsystemstayid", how="left")
    paired = paired[paired["patientunitstayid"] != paired["later_stay"]]
    strict_ids = set(
        paired.loc[
            paired["later_visit"].gt(paired["unitvisitnumber"]) & paired["later_admit"].gt(paired["discharge_min"]),
            "patientunitstayid",
        ]
    )
    if "ICUSTAY_ID" in frame.columns:
        strict = frame.copy()
        strict["readmission_30d"] = strict["ICUSTAY_ID"].isin(strict_ids).astype(int)
        print("\n=== strict_after ===", flush=True)
        payload["strict_after"] = evaluate_l2(feature_view(strict, "all"))
        payload["strict_after"]["n_positives"] = int(strict["readmission_30d"].sum())
        write_json(results / "ablation.json", payload)
    from train_eval import _fit_fold_model, _inner_select
    from utils import save_model

    view = feature_view(frame, "no_destination")
    numeric, categorical = modeling_columns(view)
    categorical = [col for col in categorical if col in view.columns]
    X = view[numeric + categorical]
    y = view["readmission_30d"].to_numpy().astype(int)
    groups = view["SUBJECT_ID"].astype(str).to_numpy()
    params, _, oof_scores = _inner_select("l2_logistic", X, y, groups, numeric, categorical, SEED + 21)
    bundle = _fit_fold_model("l2_logistic", params, X, y, groups, oof_scores, numeric, categorical, SEED + 23)
    model_path = ROOT / config["paths"]["models_dir"] / "pulse_nodest.joblib"
    save_model(bundle, model_path)
    payload["pulse_nodest"] = {"file": "outputs/models/pulse_nodest.joblib", "hyperparameters": params, "note": "Fit on all stays after inner CV. It does not replace the deployed L2 model."}
    write_json(results / "ablation.json", payload)
    print("Ablation written", flush=True)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "fast"
    config = load_config(None)
    if command == "fast":
        run_fast(config)
    elif command == "ablate":
        run_ablation(config)
    else:
        raise SystemExit("Use fast or ablate")
