"""
Patient-level cross-validation for eICU demo ICU readmission.

Tuning, imputation, scaling, and one-hot categories are fit inside each
training fold. The held-out fold is used only for scoring. No synthetic rows.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from model_bundle import CalibratedBundle, EnsembleBundle, make_preprocessor  # noqa: E402
from utils import ensure_dirs, load_config, save_dataframe, save_model, setup_logging  # noqa: E402

logger = setup_logging("train_eval")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42
N_SPLITS = 5
N_REPEATS = 5
INNER_SPLITS = 3

LAB_MAP = {
    "creatinine": "creatinine",
    "BUN": "bun",
    "WBC x 1000": "wbc",
    "Hgb": "hgb",
    "platelets x 1000": "platelets",
    "sodium": "sodium",
    "potassium": "potassium",
    "lactate": "lactate",
    "bicarbonate": "bicarbonate",
    "HCO3": "bicarbonate",
    "total bilirubin": "bilirubin",
}
VITAL_RANGES = {
    "hr": (20, 250),
    "rr": (4, 80),
    "spo2": (50, 100),
    "sbp": (40, 280),
    "dbp": (20, 180),
    "temp": (30, 45),
    "map": (30, 200),
}
LAB_RANGES = {
    "creatinine": (0.1, 30),
    "bun": (1, 200),
    "wbc": (0.1, 200),
    "hgb": (2, 25),
    "platelets": (1, 2000),
    "sodium": (100, 180),
    "potassium": (1, 10),
    "lactate": (0.1, 30),
    "bicarbonate": (2, 50),
    "bilirubin": (0.1, 50),
}
PRESSOR_TOKENS = (
    "norepinephrine",
    "epinephrine",
    "vasopressin",
    "phenylephrine",
    "dopamine",
    "dobutamine",
)
L2_GRID = (0.01, 0.1, 1.0, 10.0)
ENET_GRID = (0.1, 1.0)
XGB_GRID = (
    dict(max_depth=2, n_estimators=120, learning_rate=0.05, min_child_weight=10, subsample=0.8, colsample_bytree=0.6, reg_lambda=5.0),
    dict(max_depth=2, n_estimators=200, learning_rate=0.03, min_child_weight=15, subsample=0.7, colsample_bytree=0.5, reg_lambda=10.0),
    dict(max_depth=3, n_estimators=150, learning_rate=0.05, min_child_weight=10, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0),
    dict(max_depth=3, n_estimators=250, learning_rate=0.03, min_child_weight=20, subsample=0.7, colsample_bytree=0.6, reg_lambda=10.0),
)
CATEGORICAL = ["unit_type", "admit_source", "discharge_location", "dx_group"]
RARE_COLUMNS = ["dx_group"]
APS_COLUMNS = [
    "intubated",
    "vent",
    "dialysis",
    "eyes",
    "motor",
    "verbal",
    "heartrate",
    "meanbp",
    "temperature",
    "respiratoryrate",
    "wbc",
    "sodium",
    "creatinine",
    "bun",
    "glucose",
    "bilirubin",
    "hematocrit",
    "ph",
    "pao2",
    "fio2",
]


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _eicu(config: dict) -> Path:
    return Path(config["paths"]["eicu_dir"])


def _range_mask(series: pd.Series, low: float, high: float) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.where(values.between(low, high))


def load_patients(config: dict) -> pd.DataFrame:
    patients = pd.read_csv(_eicu(config) / "patient.csv.gz")
    patients["age"] = pd.to_numeric(patients["age"].replace({"> 89": 90}), errors="coerce")
    patients["gender_male"] = (patients["gender"].astype(str).str.upper() == "MALE").astype(int)
    patients["admit_min"] = -pd.to_numeric(patients["hospitaladmitoffset"], errors="coerce")
    patients["discharge_min"] = pd.to_numeric(patients["unitdischargeoffset"], errors="coerce") - pd.to_numeric(
        patients["hospitaladmitoffset"], errors="coerce"
    )
    patients["los_hours"] = pd.to_numeric(patients["unitdischargeoffset"], errors="coerce") / 60.0
    return patients


def label_stays(patients: pd.DataFrame) -> pd.DataFrame:
    """Label a later ICU stay in the same hospitalization. The index stay is never its own positive."""
    later = patients[
        ["patientunitstayid", "patienthealthsystemstayid", "unitvisitnumber", "admit_min"]
    ].rename(
        columns={
            "patientunitstayid": "later_stay",
            "unitvisitnumber": "later_visit",
            "admit_min": "later_admit",
        }
    )
    paired = patients.merge(later, on="patienthealthsystemstayid", how="left")
    paired = paired[paired["patientunitstayid"] != paired["later_stay"]]
    after = paired[
        paired["later_visit"].gt(paired["unitvisitnumber"]) & paired["later_admit"].ge(paired["discharge_min"])
    ]
    positive_ids = set(after["patientunitstayid"].unique())
    patients = patients.copy()
    patients["readmission_30d"] = patients["patientunitstayid"].isin(positive_ids).astype(int)
    overlap = paired[
        paired["later_visit"].gt(paired["unitvisitnumber"]) & paired["later_admit"].lt(paired["discharge_min"])
    ]
    logger.info(
        "Later stays after discharge: %d index stays. Higher visit number but overlapping time (not labeled): %d",
        len(positive_ids),
        overlap["patientunitstayid"].nunique(),
    )
    if not after.empty:
        sample = after.nsmallest(3, "patientunitstayid")[
            ["patientunitstayid", "later_stay", "unitvisitnumber", "later_visit", "discharge_min", "later_admit"]
        ]
        logger.info("Label examples (index stay, later stay, visits, discharge min, later admit min):\n%s", sample.to_string(index=False))
    self_hits = after[after["patientunitstayid"] == after["later_stay"]]
    if len(self_hits):
        raise RuntimeError("Label counted a stay as its own readmission.")
    return patients


def build_cohort(patients: pd.DataFrame, min_age: float, drop_hospital_death: bool) -> pd.DataFrame:
    """Adult ICU stays discharged alive. Hospital death is only a sensitivity filter, never a feature."""
    cohort = patients[patients["age"].ge(min_age) & patients["unitdischargestatus"].eq("Alive")].copy()
    cohort = cohort[cohort["los_hours"].gt(0)]
    if drop_hospital_death:
        location = cohort["hospitaldischargelocation"].astype(str).str.lower()
        unit_location = cohort["unitdischargelocation"].astype(str).str.lower()
        hospice = location.str.contains("hospice") | unit_location.str.contains("hospice")
        hospital_death = cohort["hospitaldischargestatus"].eq("Expired")
        cohort = cohort[~(hospital_death | hospice)].copy()
    dx = cohort["apacheadmissiondx"].astype("string").fillna("missing")
    cohort["dx_group"] = dx.str.split(",").str[0].str.strip().replace({"": "missing"})
    cohort["unit_type"] = cohort["unittype"].astype("string").fillna("missing")
    cohort["admit_source"] = cohort["unitadmitsource"].astype("string").fillna("missing")
    cohort["discharge_location"] = cohort["unitdischargelocation"].astype("string").fillna("missing")
    return cohort


def _window(frame: pd.DataFrame, discharge: pd.Series) -> pd.DataFrame:
    frame = frame[frame["ICUSTAY_ID"].isin(discharge.index)].copy()
    frame = frame.merge(discharge.rename("discharge_offset"), left_on="ICUSTAY_ID", right_index=True)
    start = frame["discharge_offset"] - 24 * 60
    return frame[frame["offset"].between(start, frame["discharge_offset"])]


def _first_last(frame: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    """First and last non-missing value of each signal. Rows for other signals are ignored."""
    ordered = frame.sort_values(["ICUSTAY_ID", "offset"])
    parts = []
    for col in value_cols:
        if col not in ordered:
            continue
        observed = ordered.loc[ordered[col].notna(), ["ICUSTAY_ID", col]]
        if observed.empty:
            continue
        grouped = observed.groupby("ICUSTAY_ID", sort=False)[col]
        last = grouped.last()
        first = grouped.first()
        parts.append(pd.DataFrame({f"{col}_last": last, f"{col}_delta": last - first}))
    if not parts:
        return pd.DataFrame()
    stats = parts[0]
    for part in parts[1:]:
        stats = stats.join(part, how="outer")
    return stats


def build_features(config: dict, cohort: pd.DataFrame) -> pd.DataFrame:
    root = _eicu(config)
    discharge = cohort.set_index("patientunitstayid")["unitdischargeoffset"]
    discharge.index.name = "ICUSTAY_ID"

    periodic = pd.read_csv(
        root / "vitalPeriodic.csv.gz",
        usecols=["patientunitstayid", "observationoffset", "temperature", "sao2", "heartrate", "respiration", "systemicsystolic", "systemicdiastolic"],
    ).rename(columns={"patientunitstayid": "ICUSTAY_ID", "observationoffset": "offset"})
    aperiodic = pd.read_csv(
        root / "vitalAperiodic.csv.gz",
        usecols=["patientunitstayid", "observationoffset", "noninvasivesystolic", "noninvasivediastolic"],
    ).rename(columns={"patientunitstayid": "ICUSTAY_ID", "observationoffset": "offset"})
    periodic = _window(periodic, discharge)
    aperiodic = _window(aperiodic, discharge)
    if periodic["temperature"].median(skipna=True) > 50:
        periodic["temperature"] = (periodic["temperature"] - 32) * 5 / 9

    def _bp_frame(source: pd.DataFrame, systolic: str, diastolic: str) -> pd.DataFrame:
        out = source[["ICUSTAY_ID", "offset"]].copy()
        out["sbp"] = source[systolic]
        out["dbp"] = source[diastolic]
        return out

    bp = pd.concat(
        [
            _bp_frame(periodic, "systemicsystolic", "systemicdiastolic"),
            _bp_frame(aperiodic, "noninvasivesystolic", "noninvasivediastolic"),
        ],
        ignore_index=True,
    )
    bp["map"] = (pd.to_numeric(bp["sbp"], errors="coerce") + 2 * pd.to_numeric(bp["dbp"], errors="coerce")) / 3
    vitals = pd.concat(
        [
            periodic[["ICUSTAY_ID", "offset", "heartrate", "respiration", "sao2", "temperature"]].rename(
                columns={"heartrate": "hr", "respiration": "rr", "sao2": "spo2", "temperature": "temp"}
            ),
            bp[["ICUSTAY_ID", "offset", "sbp", "map"]],
        ],
        ignore_index=True,
    )
    for col, (low, high) in VITAL_RANGES.items():
        if col in vitals:
            vitals[col] = _range_mask(vitals[col], low, high)
    vital_cols = ["hr", "rr", "spo2", "sbp", "map", "temp"]
    vital_stats = _first_last(vitals.dropna(subset=vital_cols, how="all"), vital_cols)

    labs = pd.read_csv(
        root / "lab.csv.gz",
        usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"],
    ).rename(columns={"patientunitstayid": "ICUSTAY_ID", "labresultoffset": "offset"})
    labs = labs[labs["labname"].isin(LAB_MAP)].copy()
    labs["signal"] = labs["labname"].map(LAB_MAP)
    labs["value"] = pd.to_numeric(labs["labresult"], errors="coerce")
    labs = _window(labs, discharge)
    pieces = []
    for signal, (low, high) in LAB_RANGES.items():
        part = labs[labs["signal"].eq(signal)][["ICUSTAY_ID", "offset"]].copy()
        part[signal] = _range_mask(labs.loc[labs["signal"].eq(signal), "value"], low, high)
        pieces.append(part)
    lab_long = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=["ICUSTAY_ID", "offset"])
    lab_stats = _first_last(lab_long, list(LAB_RANGES))

    apache = pd.read_csv(root / "apachePatientResult.csv.gz")
    apache = apache[apache["apacheversion"].eq("IVa")].drop_duplicates("patientunitstayid")
    apache = apache.set_index("patientunitstayid")[
        ["acutephysiologyscore", "apachescore", "predictedicumortality", "predictedhospitalmortality"]
    ].add_prefix("apache_")

    aps = pd.read_csv(root / "apacheApsVar.csv.gz").drop_duplicates("patientunitstayid")
    aps = aps.set_index("patientunitstayid")[APS_COLUMNS].apply(pd.to_numeric, errors="coerce").add_prefix("aps_")

    treatment = pd.read_csv(root / "treatment.csv.gz", usecols=["patientunitstayid", "treatmentoffset", "treatmentstring"])
    treatment = treatment.rename(columns={"patientunitstayid": "ICUSTAY_ID", "treatmentoffset": "offset"})
    treatment = _window(treatment, discharge)
    text = treatment["treatmentstring"].astype(str).str.lower()
    vent_treat = set(treatment.loc[text.str.contains("mechanical ventilation"), "ICUSTAY_ID"])
    pressor_treat = set(treatment.loc[text.str.contains("vasopressor"), "ICUSTAY_ID"])

    respiratory = pd.read_csv(
        root / "respiratoryCare.csv.gz",
        usecols=["patientunitstayid", "ventstartoffset", "ventendoffset"],
    )
    respiratory = respiratory[respiratory["patientunitstayid"].isin(discharge.index)].copy()
    respiratory = respiratory.merge(discharge.rename("discharge_offset"), left_on="patientunitstayid", right_index=True)
    end = respiratory["ventendoffset"].fillna(respiratory["discharge_offset"])
    vent_overlap = respiratory[
        respiratory["ventstartoffset"].le(respiratory["discharge_offset"]) & end.ge(respiratory["discharge_offset"] - 24 * 60)
    ]
    vent_ids = set(vent_overlap["patientunitstayid"]).union(vent_treat)

    infusions = pd.read_csv(root / "infusiondrug.csv.gz", usecols=["patientunitstayid", "infusionoffset", "drugname"])
    infusions = infusions.rename(columns={"patientunitstayid": "ICUSTAY_ID", "infusionoffset": "offset"})
    infusions = _window(infusions, discharge)
    drug = infusions["drugname"].astype(str).str.lower()
    pressor_mask = False
    for token in PRESSOR_TOKENS:
        pressor_mask = pressor_mask | drug.str.contains(token)
    pressor_ids = set(infusions.loc[pressor_mask, "ICUSTAY_ID"]).union(pressor_treat)

    frame = pd.DataFrame(
        {
            "SUBJECT_ID": cohort["uniquepid"].astype(str).to_numpy(),
            "HADM_ID": cohort["patienthealthsystemstayid"].astype("int64").to_numpy(),
            "ICUSTAY_ID": cohort["patientunitstayid"].astype("int64").to_numpy(),
            "age": cohort["age"].to_numpy(),
            "gender_male": cohort["gender_male"].astype(int).to_numpy(),
            "los_hours": cohort["los_hours"].to_numpy(),
            "unit_type": cohort["unit_type"].astype(str).to_numpy(),
            "admit_source": cohort["admit_source"].astype(str).to_numpy(),
            "discharge_location": cohort["discharge_location"].astype(str).to_numpy(),
            "dx_group": cohort["dx_group"].astype(str).to_numpy(),
            "readmission_30d": cohort["readmission_30d"].astype(int).to_numpy(),
        }
    ).set_index(cohort["patientunitstayid"].to_numpy())
    frame = frame.join(vital_stats).join(lab_stats).join(apache).join(aps)
    frame["vent_last24"] = frame.index.isin(vent_ids).astype(int)
    frame["pressor_last24"] = frame.index.isin(pressor_ids).astype(int)
    indicator_sources = [f"{name}_last" for name in list(VITAL_RANGES) if name != "dbp"] + [f"{name}_last" for name in LAB_RANGES]
    indicator_sources.append("apache_apachescore")
    for col in indicator_sources:
        if col not in frame:
            frame[col] = np.nan
        frame[f"{col}_missing"] = frame[col].isna().astype(int)
    forbidden = [col for col in frame.columns if "hospitaldischarge" in col.lower() or col.lower().startswith("actual")]
    if forbidden:
        raise RuntimeError(f"Post-discharge columns leaked into the matrix: {forbidden}")
    logger.info("Feature matrix: %d stays, %d columns", len(frame), frame.shape[1])
    return frame.reset_index(drop=True)


def modeling_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    exclude = {"SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "readmission_30d"}
    columns = [col for col in frame.columns if col not in exclude]
    numeric = [col for col in columns if col not in CATEGORICAL]
    return numeric, CATEGORICAL


def _safe_auc(y_true, scores) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def _fit_platt(scores: np.ndarray, y: np.ndarray) -> LogisticRegression | None:
    if len(np.unique(y)) < 2:
        return None
    platt = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500, random_state=SEED)
    platt.fit(scores.reshape(-1, 1), y)
    if float(platt.coef_.ravel()[0]) < 0:
        return None
    return platt


def _logistic(C: float, penalty: str, seed: int) -> LogisticRegression:
    kwargs = dict(C=C, penalty=penalty, solver="saga", max_iter=2500, random_state=seed)
    if penalty == "elasticnet":
        kwargs["l1_ratio"] = 0.5
    return LogisticRegression(**kwargs)


def _xgboost(params: dict, seed: int, n_estimators: int | None = None) -> XGBClassifier:
    spec = dict(params)
    if n_estimators is not None:
        spec["n_estimators"] = n_estimators
    spec.update(
        {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": 4,
            "scale_pos_weight": 1.0,
        }
    )
    return XGBClassifier(**spec)


def _ebm(seed: int):
    from interpret.glassbox import ExplainableBoostingClassifier

    return ExplainableBoostingClassifier(
        interactions=0,
        outer_bags=2,
        inner_bags=0,
        max_rounds=40,
        early_stopping_rounds=15,
        learning_rate=0.02,
        min_samples_leaf=10,
        max_bins=16,
        random_state=seed,
        n_jobs=1,
    )


def _pipeline(kind: str, params: dict, numeric: list[str], categorical: list[str], seed: int) -> Pipeline:
    prep = make_preprocessor(numeric, categorical, RARE_COLUMNS)
    if kind == "l2_logistic":
        model = _logistic(params["C"], "l2", seed)
    elif kind == "elastic_net":
        model = _logistic(params["C"], "elasticnet", seed)
    elif kind == "xgboost":
        model = _xgboost(params, seed)
    elif kind == "ebm":
        model = _ebm(seed)
    else:
        raise KeyError(kind)
    return Pipeline([("prep", prep), ("model", model)])


def _fit_xgb_early(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, params: dict, numeric, categorical, seed: int) -> Pipeline:
    """Pick the tree count on an inner patient split, then refit on the whole training fold."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    inner_train, inner_valid = next(splitter.split(X, y, groups))
    preprocessor = make_preprocessor(numeric, categorical, RARE_COLUMNS)
    preprocessor.fit(X.iloc[inner_train], y[inner_train])
    probe = _xgboost(params, seed, n_estimators=400)
    probe.set_params(early_stopping_rounds=20)
    probe.fit(
        preprocessor.transform(X.iloc[inner_train]),
        y[inner_train],
        eval_set=[(preprocessor.transform(X.iloc[inner_valid]), y[inner_valid])],
        verbose=False,
    )
    best_trees = int(getattr(probe, "best_iteration", params.get("n_estimators", 100)) or 0) + 1
    final = _pipeline("xgboost", params, numeric, categorical, seed)
    final.named_steps["model"].set_params(n_estimators=max(best_trees, 20))
    final.fit(X, y)
    return final


def _candidate_grid(kind: str) -> list[dict]:
    if kind == "l2_logistic":
        return [{"C": C} for C in L2_GRID]
    if kind == "elastic_net":
        return [{"C": C} for C in ENET_GRID]
    if kind == "xgboost":
        return [dict(item) for item in XGB_GRID]
    return [{}]


def _inner_select(
    kind: str,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    numeric: list[str],
    categorical: list[str],
    seed: int,
) -> tuple[dict, float, np.ndarray]:
    splitter = StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=seed)
    best_params: dict = {}
    best_score = -np.inf
    best_oof = np.full(len(y), np.nan)
    for params in _candidate_grid(kind):
        oof = np.full(len(y), np.nan)
        fold_scores = []
        for inner_seed, (tr, va) in enumerate(splitter.split(X, y, groups)):
            model = _pipeline(kind, params, numeric, categorical, seed + inner_seed)
            model.fit(X.iloc[tr], y[tr])
            scores = model.predict_proba(X.iloc[va])[:, 1]
            oof[va] = scores
            fold_scores.append(_safe_auc(y[va], scores))
        score = float(np.nanmean(fold_scores))
        if score > best_score:
            best_score = score
            best_params = params
            best_oof = oof
    return best_params, best_score, best_oof


def _fit_fold_model(
    kind: str,
    params: dict,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    oof_scores: np.ndarray,
    numeric: list[str],
    categorical: list[str],
    seed: int,
) -> CalibratedBundle:
    platt = _fit_platt(oof_scores[np.isfinite(oof_scores)], y[np.isfinite(oof_scores)])
    if kind == "xgboost":
        pipeline = _fit_xgb_early(X, y, groups, params, numeric, categorical, seed)
    else:
        pipeline = _pipeline(kind, params, numeric, categorical, seed)
        pipeline.fit(X, y)
    medians = {col: float(pd.to_numeric(X[col], errors="coerce").median()) for col in numeric}
    return CalibratedBundle(pipeline=pipeline, platt=platt, medians=medians, model_name=kind)


def cross_validate(frame: pd.DataFrame, include_ebm: bool) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    numeric, categorical = modeling_columns(frame)
    X = frame[numeric + categorical].reset_index(drop=True)
    y = frame["readmission_30d"].to_numpy().astype(int)
    groups = frame["SUBJECT_ID"].to_numpy()
    kinds = ["l2_logistic", "elastic_net", "xgboost"] + (["ebm"] if include_ebm else [])
    records = []
    repeat0 = {kind: np.full(len(y), np.nan) for kind in kinds}
    repeat0["ensemble"] = np.full(len(y), np.nan)
    repeat0["y"] = y.copy()
    chosen_params: dict[str, list[dict]] = {kind: [] for kind in kinds}

    evaluation = 0
    for repeat in range(N_REPEATS):
        outer = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + repeat)
        for fold, (tr, te) in enumerate(outer.split(X, y, groups)):
            evaluation += 1
            logger.info("Evaluation %d/25  repeat %d fold %d  train %d test %d", evaluation, repeat + 1, fold + 1, len(tr), len(te))
            X_tr, y_tr, g_tr = X.iloc[tr], y[tr], groups[tr]
            fold_probs = {}
            inner_scores = {}
            for kind in kinds:
                params, inner_auc, oof_scores = _inner_select(
                    kind, X_tr, y_tr, g_tr, numeric, categorical, SEED + 1000 * (repeat + 1) + fold
                )
                bundle = _fit_fold_model(
                    kind, params, X_tr, y_tr, g_tr, oof_scores, numeric, categorical, SEED + repeat * 17 + fold
                )
                probabilities = bundle.predict_proba(X.iloc[te])[:, 1]
                fold_probs[kind] = probabilities
                inner_scores[kind] = inner_auc
                chosen_params[kind].append(params)
                train_rate = float(y_tr.mean())
                records.append(
                    {
                        "model": kind,
                        "repeat": repeat,
                        "fold": fold,
                        "auroc": _safe_auc(y[te], probabilities),
                        "auprc": float(average_precision_score(y[te], probabilities)),
                        "brier": float(brier_score_loss(y[te], probabilities)),
                        "brier_base_rate": float(brier_score_loss(y[te], np.full(len(te), train_rate))),
                        "positive_rate": float(y[te].mean()),
                        "inner_auroc": inner_auc,
                    }
                )
                if repeat == 0:
                    repeat0[kind][te] = probabilities
            ranking = sorted(inner_scores, key=lambda name: (-inner_scores[name], name))
            members = ranking[:2]
            blended = np.mean([fold_probs[name] for name in members], axis=0)
            records.append(
                {
                    "model": "ensemble",
                    "repeat": repeat,
                    "fold": fold,
                    "auroc": _safe_auc(y[te], blended),
                    "auprc": float(average_precision_score(y[te], blended)),
                    "brier": float(brier_score_loss(y[te], blended)),
                    "brier_base_rate": float(brier_score_loss(y[te], np.full(len(te), float(y_tr.mean())))),
                    "positive_rate": float(y[te].mean()),
                    "inner_auroc": float(np.mean([inner_scores[name] for name in members])),
                    "members": "+".join(members),
                }
            )
            if repeat == 0:
                repeat0["ensemble"][te] = blended
    return pd.DataFrame(records), repeat0, {"numeric": numeric, "categorical": categorical, "params": chosen_params}


def _ci(values: np.ndarray) -> list[float]:
    clean = values[np.isfinite(values)]
    return [float(np.percentile(clean, 2.5)), float(np.percentile(clean, 97.5))]


def summarize(records: pd.DataFrame, positive_rate: float) -> list[dict]:
    rows = []
    for name, part in records.groupby("model"):
        auroc = part["auroc"].to_numpy()
        auprc = part["auprc"].to_numpy()
        brier = part["brier"].to_numpy()
        rows.append(
            {
                "model": name,
                "auroc_mean": float(np.nanmean(auroc)),
                "auroc_ci95": _ci(auroc),
                "auprc_mean": float(np.nanmean(auprc)),
                "auprc_baseline": positive_rate,
                "auprc_lift": float(np.nanmean(auprc) - positive_rate),
                "brier_mean": float(np.nanmean(brier)),
                "brier_base_rate_mean": float(part["brier_base_rate"].mean()),
                "auroc_folds": [None if pd.isna(v) else float(v) for v in auroc],
                "auprc_folds": [float(v) for v in auprc],
                "brier_folds": [float(v) for v in brier],
            }
        )
    rows.sort(key=lambda row: (-row["auroc_mean"], row["brier_mean"], row["model"]))
    return rows


def _mode_params(params: list[dict]) -> dict:
    if not params or not params[0]:
        return {}
    keys = tuple(sorted(params[0]))
    encoded = [tuple((key, round(float(item[key]), 6) if isinstance(item[key], (int, float)) else item[key]) for key in keys) for item in params]
    winner = max(set(encoded), key=encoded.count)
    return dict(winner)


def fit_selected(frame: pd.DataFrame, summary: list[dict], spec: dict) -> CalibratedBundle:
    """Choose hyperparameters with inner CV on all rows, then fit the reported winner."""
    winner = summary[0]["model"]
    numeric, categorical = spec["numeric"], spec["categorical"]
    X = frame[numeric + categorical]
    y = frame["readmission_30d"].to_numpy().astype(int)
    groups = frame["SUBJECT_ID"].to_numpy()
    if winner == "ensemble":
        member_rows = [row for row in summary if row["model"] != "ensemble"]
        members = [row["model"] for row in member_rows[:2]]
        bundles = []
        for kind in members:
            params, _, oof_scores = _inner_select(kind, X, y, groups, numeric, categorical, SEED + 7)
            bundles.append(_fit_fold_model(kind, params, X, y, groups, oof_scores, numeric, categorical, SEED + 9))
        return EnsembleBundle(bundles)
    params, _, oof_scores = _inner_select(winner, X, y, groups, numeric, categorical, SEED + 7)
    logger.info("Final %s hyperparameters from inner CV on the full cohort: %s", winner, params)
    return _fit_fold_model(winner, params, X, y, groups, oof_scores, numeric, categorical, SEED + 9)


def save_plots(records: pd.DataFrame, repeat0: dict[str, np.ndarray], chosen: str, results: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(records["model"].unique())
    ax.boxplot([records.loc[records["model"].eq(name), "auroc"].dropna() for name in names], tick_labels=names)
    ax.set_ylabel("AUROC")
    ax.set_title("Cross-validated AUROC (25 patient-level folds)")
    fig.tight_layout()
    fig.savefig(results / "cv_auroc_boxplot.png", dpi=140)
    plt.close(fig)

    y = repeat0["y"]
    scores = repeat0[chosen]
    mask = np.isfinite(scores)
    if mask.sum() > 10 and len(np.unique(y[mask])) > 1:
        fraction, mean_pred = calibration_curve(y[mask], scores[mask], n_bins=8, strategy="quantile")
        fig, ax = plt.subplots(figsize=(5.5, 5))
        ax.plot([0, 1], [0, 1], linestyle="--", color="#A3A9B2", label="Perfect")
        ax.plot(mean_pred, fraction, marker="o", color="#FB6577", label=chosen)
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed readmission rate")
        ax.set_title("Calibration, one 5-fold patient split")
        ax.legend()
        fig.tight_layout()
        fig.savefig(results / "calibration_curve.png", dpi=140)
        plt.close(fig)


def cohort_counts(frame: pd.DataFrame) -> dict:
    return {
        "n_stays": int(len(frame)),
        "n_positives": int(frame["readmission_30d"].sum()),
        "positive_rate": float(frame["readmission_30d"].mean()),
        "n_patients": int(frame["SUBJECT_ID"].nunique()),
    }


def print_summary(summary: list[dict], chosen: str) -> None:
    table = pd.DataFrame(
        [
            {
                "model": row["model"],
                "AUROC": round(row["auroc_mean"], 3),
                "AUROC 95% CI": f"{row['auroc_ci95'][0]:.3f}–{row['auroc_ci95'][1]:.3f}",
                "AUPRC": round(row["auprc_mean"], 3),
                "baseline": round(row["auprc_baseline"], 3),
                "lift": round(row["auprc_lift"], 3),
                "Brier": round(row["brier_mean"], 3),
                "Brier base rate": round(row["brier_base_rate_mean"], 3),
            }
            for row in summary
        ]
    )
    print("\n=== Cross-validated results (25 patient-level evaluations) ===")
    print(table.to_string(index=False))
    print(f"\nChosen model: {chosen}")
    best = summary[0]
    print(
        f"Chosen because it has the highest mean CV AUROC ({best['auroc_mean']:.3f}). "
        f"Ties would go to the lower Brier score."
    )
    if best["auroc_mean"] < 0.70:
        print(
            f"AUROC does not reach 0.70. The mean cross-validated AUROC is {best['auroc_mean']:.3f} "
            f"(95% CI {best['auroc_ci95'][0]:.3f}–{best['auroc_ci95'][1]:.3f})."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and cross-validate the eICU readmission model.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--sensitivity", action="store_true", help="Also score the pre-chosen model on the hospital-death-excluded cohort.")
    parser.add_argument("--skip-ebm", action="store_true", help="Skip the EBM comparison.")
    args = parser.parse_args()
    set_seeds(SEED)
    config = load_config(args.config)
    ensure_dirs(config)
    results = ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)

    patients = label_stays(load_patients(config))
    cohort = build_cohort(patients, float(config["project"]["min_adult_age"]), drop_hospital_death=False)
    features = build_features(config, cohort)
    numeric_cols, _ = modeling_columns(features)
    empty_cols = [col for col in numeric_cols if features[col].isna().all()]
    if empty_cols:
        logger.info("Dropping all-missing columns: %s", empty_cols)
        features = features.drop(columns=empty_cols)
    counts = cohort_counts(features)
    print(
        f"Stays: {counts['n_stays']} | Positives: {counts['n_positives']} | "
        f"Positive rate: {counts['positive_rate']:.2%} | Unique patients: {counts['n_patients']}"
    )
    sensitivity_cohort = build_cohort(patients, float(config["project"]["min_adult_age"]), drop_hospital_death=True)
    sensitivity_counts = {
        "ran": False,
        "note": "Off by default. Hospital death and hospice are exclusion criteria only, never model features. Run train_eval.py --sensitivity to score this cohort.",
        "n_stays": int(len(sensitivity_cohort)),
        "n_positives": int(sensitivity_cohort["readmission_30d"].sum()),
        "positive_rate": float(sensitivity_cohort["readmission_30d"].mean()),
        "n_patients": int(sensitivity_cohort["uniquepid"].nunique()),
    }
    print(
        f"Sensitivity cohort (not used for model selection): stays {sensitivity_counts['n_stays']}, "
        f"positives {sensitivity_counts['n_positives']}, rate {sensitivity_counts['positive_rate']:.2%}, "
        f"patients {sensitivity_counts['n_patients']}"
    )

    records, repeat0, spec = cross_validate(features, include_ebm=not args.skip_ebm)
    summary = summarize(records, counts["positive_rate"])
    chosen = summary[0]["model"]
    save_plots(records, repeat0, chosen if chosen in repeat0 else "ensemble", results)

    oof = pd.DataFrame({name: values for name, values in repeat0.items() if name != "y"})
    oof.insert(0, "y", repeat0["y"])
    oof.to_parquet(results / "oof_repeat0.parquet", index=False)

    numeric, categorical = spec["numeric"], spec["categorical"]
    X_all = features[numeric + categorical]
    y_all = features["readmission_30d"].to_numpy().astype(int)
    groups = features["SUBJECT_ID"].to_numpy()
    comparison = {}
    for kind in [name for name in records["model"].unique() if name != "ensemble"]:
        params, _, oof_scores = _inner_select(kind, X_all, y_all, groups, numeric, categorical, SEED + 11)
        logger.info("Full-data %s hyperparameters: %s", kind, params)
        comparison[kind] = _fit_fold_model(kind, params, X_all, y_all, groups, oof_scores, numeric, categorical, SEED + 13)
    if chosen == "ensemble":
        members = [row["model"] for row in summary if row["model"] != "ensemble"][:2]
        final = EnsembleBundle([comparison[name] for name in members])
    else:
        final = comparison[chosen]
    models_dir = Path(config["paths"]["models_dir"])
    save_model(final, models_dir / "readmission_model.joblib")
    save_model(list(final.feature_names_), models_dir / config["paths"]["feature_names_file"])
    if "xgboost" in comparison:
        save_model(comparison["xgboost"], models_dir / config["paths"]["xgb_model_file"])
    if "ebm" in comparison:
        save_model(comparison["ebm"], models_dir / config["paths"]["ebm_model_file"])
    elif chosen != "xgboost":
        save_model(final, models_dir / config["paths"]["xgb_model_file"])

    payload = {
        "label": "Cross-validated, eICU demo, patient-level split",
        "limitation": (
            f"eICU demo dataset, {counts['n_positives']} readmission events; "
            "confidence intervals are wide; not for clinical use."
        ),
        "cohort": counts,
        "baseline_auprc": counts["positive_rate"],
        "split": {
            "scheme": "StratifiedGroupKFold",
            "group": "uniquepid",
            "n_splits": N_SPLITS,
            "n_repeats": N_REPEATS,
            "seeds": [SEED + repeat for repeat in range(N_REPEATS)],
            "inner_splits": INNER_SPLITS,
        },
        "chosen_model": chosen,
        "chosen_reason": "Highest mean AUROC across 25 patient-level evaluations; lower Brier breaks ties.",
        "models": summary,
        "sensitivity": sensitivity_counts,
    }
    (results / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    records.to_csv(results / "fold_metrics.csv", index=False)

    processed = Path(config["paths"]["processed_dir"])
    save_dataframe(features.drop(columns=["readmission_30d"]).assign(readmission_30d=features["readmission_30d"]), processed / config["paths"]["cohort_file"])
    save_dataframe(features, processed / config["paths"]["features_file"])
    save_dataframe(features, processed / config["paths"]["train_file"])
    sample = features.sample(n=min(12, len(features)), random_state=SEED).sort_values("readmission_30d", ascending=False)
    sample = sample.copy()
    sample["patient_label"] = sample.apply(
        lambda row: (
            f"Subject {row['SUBJECT_ID']} | ICU stay {int(row['ICUSTAY_ID'])} "
            f"| age {row['age']:.0f} | {'M' if row['gender_male'] else 'F'}"
        ),
        axis=1,
    )
    save_dataframe(sample, processed / config["paths"]["sample_patients_file"])
    print_summary(summary, chosen)
    print(f"Metrics written to {results / 'metrics.json'}")

    if args.sensitivity:
        logger.info("Running the sensitivity cohort with the same model family. It does not change the chosen model.")
        sensitive = build_features(config, sensitivity_cohort)
        sensitive_records, _, _ = cross_validate(sensitive, include_ebm=False)
        sensitive_summary = summarize(sensitive_records, float(sensitive["readmission_30d"].mean()))
        payload["sensitivity"] = {
            "ran": True,
            "note": "Same algorithms and patient-level splits. Hospital death and hospice stays were removed. This run did not choose the deployed model.",
            **cohort_counts(sensitive),
            "models": sensitive_summary,
        }
        (results / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print_summary(sensitive_summary, sensitive_summary[0]["model"])


if __name__ == "__main__":
    main()
