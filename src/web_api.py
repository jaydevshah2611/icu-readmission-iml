"""Prediction service shared by the Vercel FastAPI app. No Streamlit import."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from clinical_model import apply_clinical_penalty, feature_logit_penalty
from utils import load_model

ROOT = Path(__file__).resolve().parents[1]
MODEL_ORDER = ["l2_logistic", "elastic_net", "xgboost", "ebm", "ensemble"]
MODEL_LABELS = {
    "l2_logistic": "L2 logistic",
    "elastic_net": "Elastic net",
    "xgboost": "XGBoost",
    "ebm": "EBM",
    "ensemble": "Ensemble",
}
MUTABLE = {
    "hr_last": {"label": "Heart rate", "unit": "bpm", "lo": 20.0, "hi": 250.0},
    "spo2_last": {"label": "SpO2", "unit": "%", "lo": 50.0, "hi": 100.0},
    "sbp_last": {"label": "Systolic BP", "unit": "mmHg", "lo": 40.0, "hi": 300.0},
    "map_last": {"label": "Mean BP", "unit": "mmHg", "lo": 30.0, "hi": 200.0},
    "rr_last": {"label": "Resp. rate", "unit": "/min", "lo": 4.0, "hi": 60.0},
    "temp_last": {"label": "Temperature", "unit": "°C", "lo": 30.0, "hi": 45.0},
    "lactate_last": {"label": "Lactate", "unit": "mmol/L", "lo": 0.0, "hi": 30.0},
    "creatinine_last": {"label": "Creatinine", "unit": "mg/dL", "lo": 0.0, "hi": 20.0},
    "wbc_last": {"label": "WBC", "unit": "K/µL", "lo": 0.0, "hi": 100.0},
    "age": {"label": "Age", "unit": "years", "lo": 18.0, "hi": 120.0},
}
EXACT = {
    "los_hours": "ICU length of stay",
    "unit_type": "ICU type",
    "admit_source": "Admission source",
    "discharge_location": "ICU discharge destination",
    "dx_group": "Admission diagnosis",
    "vent_last24": "Ventilator in last 24h",
    "pressor_last24": "Vasopressor in last 24h",
    "gender_male": "Sex",
}


def pretty(name: str) -> str:
    if name in EXACT:
        return EXACT[name]
    if name in MUTABLE:
        return MUTABLE[name]["label"]
    text = name.replace("_last24", " in last 24h").replace("_last_missing", " missing")
    text = text.replace("_last", " (last 24h)").replace("_delta", " (change)").replace("_", " ")
    return text[:1].upper() + text[1:] if text else name


def _table(path: Path) -> pd.DataFrame:
    csv_path = path.with_suffix(".csv")
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return pd.read_parquet(path)


def _band(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "High"
    if probability >= threshold * 0.6:
        return "Moderate"
    return "Low"


def _predict(model, frame: pd.DataFrame, names: list[str]) -> float:
    columns = list(getattr(model, "feature_names_", names))
    use = [col for col in columns if col in frame.columns]
    raw = float(model.predict_proba(frame[use])[0, 1])
    return apply_clinical_penalty(raw, frame)


def _explain(model, frame: pd.DataFrame) -> list[dict]:
    items = model.explain_row(frame) if hasattr(model, "explain_row") else []
    penalties = feature_logit_penalty(frame)
    merged = dict(items)
    if penalties:
        raw = float(np.clip(model.predict_proba(frame)[0, 1], 1e-6, 1 - 1e-6))
        total = sum(penalties.values())
        logit = float(np.log(raw / (1.0 - raw)))
        shown = 1.0 / (1.0 + np.exp(-(logit + total)))
        for col, amount in penalties.items():
            without = 1.0 / (1.0 + np.exp(-(logit + total - amount)))
            merged[col] = merged.get(col, 0.0) + (shown - without)
    ranked = sorted(merged.items(), key=lambda item: abs(item[1]), reverse=True)
    return [{"feature": name, "label": pretty(name), "delta": float(value)} for name, value in ranked[:8]]


def _jsonable(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


@lru_cache(maxsize=1)
def load_store() -> dict:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    processed = ROOT / config["paths"]["processed_dir"]
    models_dir = ROOT / config["paths"]["models_dir"]
    files = {
        "l2_logistic": models_dir / "readmission_model.joblib",
        "elastic_net": models_dir / "elastic_net_model.joblib",
        "xgboost": models_dir / config["paths"]["xgb_model_file"],
        "ebm": models_dir / config["paths"]["ebm_model_file"],
        "ensemble": models_dir / "ensemble_model.joblib",
    }
    models = {key: load_model(path) for key, path in files.items() if path.exists()}
    chosen = models["l2_logistic"]
    names = list(getattr(chosen, "feature_names_", load_model(models_dir / config["paths"]["feature_names_file"])))
    features = _table(processed / "features.parquet")
    samples = _table(processed / "sample_patients.parquet")
    cohort = _table(processed / "cohort.parquet")
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    oof_path = ROOT / "results" / "oof_repeat0.csv"
    if not oof_path.exists():
        oof_path = ROOT / "results" / "oof_repeat0.parquet"
    oof = pd.read_csv(oof_path) if oof_path.suffix == ".csv" else pd.read_parquet(oof_path)
    return {
        "config": config,
        "models": models,
        "names": names,
        "features": features,
        "samples": samples,
        "cohort": cohort,
        "metrics": metrics,
        "oof": oof,
        "threshold": float(config["project"]["risk_threshold"]),
    }


def _row(store: dict, patient: str | None, overrides: dict | None) -> tuple[pd.DataFrame, str]:
    samples = store["samples"]
    names = store["names"]
    labels = samples["patient_label"].astype(str).tolist()
    selected = patient if patient in labels else labels[0]
    base = samples[samples["patient_label"].astype(str) == selected].iloc[0]
    data = {name: base[name] if name in base.index else np.nan for name in names}
    for key, value in (overrides or {}).items():
        if key in data and value is not None:
            data[key] = value
    frame = pd.DataFrame([data])
    for column in frame.columns:
        if column in store["features"].columns and pd.api.types.is_numeric_dtype(store["features"][column]):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame, selected


def _score_one(store: dict, key: str, frame: pd.DataFrame) -> dict:
    model = store["models"][key]
    probability = _predict(model, frame, store["names"])
    oof = store["oof"]
    dist = oof[key].dropna().to_numpy() if key in oof.columns else np.array([probability])
    return {
        "model": key,
        "label": MODEL_LABELS.get(key, key),
        "deployed": key == store["metrics"].get("chosen_model"),
        "probability": probability,
        "band": _band(probability, store["threshold"]),
        "percentile": float((dist < probability).mean() * 100),
        "explanations": _explain(model, frame),
    }


def meta() -> dict:
    store = load_store()
    cohort = store["cohort"]
    metrics = store["metrics"]
    chosen = metrics.get("chosen_model", "l2_logistic")
    auroc = next((row["auroc_mean"] for row in metrics["models"] if row["model"] == chosen), None)
    patients = []
    for _, row in store["samples"].iterrows():
        patients.append({
            "label": str(row["patient_label"]),
            "age": _jsonable(row.get("age")),
            "sex": "Male" if float(row.get("gender_male", 0) or 0) == 1 else "Female",
        })
    schema = []
    train = store["features"]
    for name in store["names"]:
        field = {"name": name, "label": pretty(name), "slider": name in MUTABLE and name != "age"}
        if name in MUTABLE:
            field.update({"kind": "number", "lo": MUTABLE[name]["lo"], "hi": MUTABLE[name]["hi"], "unit": MUTABLE[name]["unit"]})
        elif name in train.columns and pd.api.types.is_numeric_dtype(train[name]):
            series = pd.to_numeric(train[name], errors="coerce").dropna()
            field.update({"kind": "number", "lo": float(series.min()) if len(series) else 0, "hi": float(series.max()) if len(series) else 1, "unit": ""})
        else:
            options = sorted({str(v) for v in train[name].dropna().astype(str).unique()})[:40] if name in train.columns else []
            field.update({"kind": "category", "options": options})
        schema.append(field)
    evaluation = [
        {
            "model": row["model"],
            "label": MODEL_LABELS.get(row["model"], row["model"]),
            "auroc": row["auroc_mean"],
            "auprc": row["auprc_mean"],
            "brier": row["brier_mean"],
        }
        for row in metrics["models"]
    ]
    return {
        "patients": patients,
        "models": [{"key": key, "label": MODEL_LABELS[key], "deployed": key == chosen} for key in MODEL_ORDER if key in store["models"]],
        "threshold": store["threshold"],
        "disclaimer": store["config"]["streamlit"]["disclaimer"],
        "hero": {
            "stays": int(len(cohort)),
            "patients": int(cohort["SUBJECT_ID"].nunique()) if "SUBJECT_ID" in cohort.columns else int(metrics["cohort"]["n_patients"]),
            "positives": int(cohort["readmission_30d"].sum()) if "readmission_30d" in cohort.columns else int(metrics["cohort"]["n_positives"]),
            "rate": float(cohort["readmission_30d"].mean()) if "readmission_30d" in cohort.columns else float(metrics["cohort"]["positive_rate"]),
            "auroc": auroc,
        },
        "schema": schema,
        "evaluation": evaluation,
        "mutable": [name for name in MUTABLE if name != "age"],
    }


def patient_row(label: str) -> dict:
    store = load_store()
    frame, selected = _row(store, label, None)
    row = frame.iloc[0]
    return {"label": selected, "features": {name: _jsonable(row[name]) for name in store["names"]}}


def score(model_key: str, patient: str | None, overrides: dict | None) -> dict:
    store = load_store()
    if model_key not in store["models"]:
        model_key = store["metrics"].get("chosen_model", "l2_logistic")
    frame, selected = _row(store, patient, overrides)
    base, _ = _row(store, selected, None)
    result = _score_one(store, model_key, frame)
    result["patient"] = selected
    result["baseline"] = _predict(store["models"][model_key], base, store["names"])
    return result


def compare(patient: str | None, overrides: dict | None, keys: list[str] | None) -> dict:
    store = load_store()
    frame, selected = _row(store, patient, overrides)
    chosen = [key for key in (keys or MODEL_ORDER) if key in store["models"]]
    return {"patient": selected, "results": [_score_one(store, key, frame) for key in chosen]}


def suggest(model_key: str, patient: str | None, overrides: dict | None) -> dict:
    """Greedy search over typical training values. A move is kept only when it lowers the shown score."""
    store = load_store()
    if model_key not in store["models"]:
        model_key = store["metrics"].get("chosen_model", "l2_logistic")
    model = store["models"][model_key]
    frame, selected = _row(store, patient, overrides)
    names = store["names"]
    start = _predict(model, frame, names)
    current = frame.copy()
    best = start
    changes = []
    vary = [feat for feat in MUTABLE if feat != "age" and feat in current.columns]
    for feat in vary:
        observed = pd.to_numeric(store["features"][feat], errors="coerce").dropna() if feat in store["features"].columns else pd.Series(dtype=float)
        if observed.empty or pd.isna(current.iloc[0][feat]):
            continue
        original = float(current.iloc[0][feat])
        chosen_value = original
        for quantile in (0.1, 0.25, 0.5, 0.75, 0.9):
            value = float(observed.quantile(quantile))
            trial = current.copy()
            trial.iloc[0, trial.columns.get_loc(feat)] = value
            probability = _predict(model, trial, names)
            if probability + 1e-4 < best:
                best = probability
                chosen_value = value
        current.iloc[0, current.columns.get_loc(feat)] = chosen_value
        if abs(chosen_value - original) > 1e-6:
            changes.append({"feature": feat, "label": pretty(feat), "from": original, "to": chosen_value})
    text = "No nearby reading lowered this score."
    if changes:
        bits = ", ".join(f"{item['label']} from {item['from']:.1f} to {item['to']:.1f}" for item in changes)
        text = f"If {bits}, the score moves from {start * 100:.1f}% to {best * 100:.1f}%."
    return {
        "patient": selected,
        "from": start,
        "to": best,
        "band": _band(best, store["threshold"]),
        "changes": changes,
        "sentence": text,
        "features": {name: _jsonable(current.iloc[0][name]) for name in names},
    }
