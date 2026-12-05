"""
Pulse — ICU 30-day readmission risk UI (Streamlit Track A).

Launch: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from clinical_model import apply_clinical_penalty, feature_logit_penalty  # noqa: E402
from pulse_components import (  # noqa: E402
    FEATURE_META,
    MUTABLE_FEATURES,
    badge_html,
    build_pdf_bytes,
    counterfactual_cards_html,
    format_value,
    percentile_html,
    pretty_feature,
    range_bars_html,
    risk_band,
    risk_gauge,
    risk_legend_html,
    shap_bars,
)
import pulse_motion  # noqa: E402
import pulse_noir  # noqa: E402
from pulse_theme import inject_theme, step_cards_html  # noqa: E402
from utils import get_feature_columns, load_config, load_dataframe, load_model  # noqa: E402

CONFIG = load_config()
PAGES = ["Home", "What-if Lab", "Compare", "How it works", "About"]

PIPELINE_COPY = {
    "Data": (
        "The eICU Collaborative Research Database Demo supplies de-identified ICU stays. "
        "The cohort keeps adult stays discharged alive from the ICU. A stay is positive when "
        "the same hospitalization has a later ICU stay, with a higher visit number, after this discharge."
    ),
    "Features": (
        "Vitals and labs use the last value in the 24 hours before ICU discharge, and the change "
        "across that window. Length of stay, unit type, admission source, discharge destination, "
        "APACHE IVa, ventilator and vasopressor use, diagnosis group, age and sex are included."
    ),
    "Model": (
        "Five models share the same patient-level cross-validation: L2 logistic regression, "
        "elastic net, XGBoost, an Explainable Boosting Machine, and an ensemble that averages "
        "L2 logistic and the EBM. L2 logistic is deployed because it has the highest mean AUROC. "
        "No synthetic rows are used."
    ),
    "SHAP": (
        "Each bar is how many percentage points that feature moves this patient's score versus "
        "a typical value. Coral raises the chance of a later ICU stay. Mint lowers it."
    ),
    "DiCE": (
        "DiCE searches nearby, clinically mutable vitals and labs that would flip the predicted class. "
        "Age and sex can be typed in Enter details. They are not treatment suggestions."
    ),
}

FEATURE_GUIDE = [
    ("age", "Age in years. Values recorded as > 89 are stored as 90. Editable when you choose Enter details."),
    ("gender_male", "Sex coded 1 for male and 0 for female. Editable when you choose Enter details."),
    ("hr_last / hr_delta", "Heart rate at the end of the last 24 hours, and how much it changed across that window."),
    ("spo2_last / spo2_delta", "Pulse-oximetry saturation at the end of the last 24 hours, and its change."),
    ("sbp_last / map_last", "Systolic and mean blood pressure at the end of the last 24 hours. Invasive readings are used when present."),
    ("rr_last / temp_last", "Respiratory rate and temperature (°C) at the end of the last 24 hours, each with its change."),
    ("lab last / delta", "Creatinine, BUN, WBC, hemoglobin, platelets, sodium, potassium, lactate, bicarbonate and bilirubin."),
    ("los_hours", "ICU length of stay in hours, known at ICU discharge."),
    ("unit_type / admit_source", "ICU type and where the patient was admitted from."),
    ("discharge_location", "Where the patient went at ICU discharge. This is known at discharge and is not a hospital-discharge field."),
    ("apache_* / aps_*", "APACHE IVa predicted scores and first-day physiology. Actual hospital mortality and hospital length of stay are not used."),
    ("vent_last24 / pressor_last24", "Ventilator or vasopressor use during the last 24 hours."),
    ("dx_group", "Admission diagnosis, collapsed so rare groups become other inside each training fold."),
]

FEATURE_EXPLORER = {
    "Heart rate": "hr_last and hr_delta: the last heart rate in the 24 hours before ICU discharge, and how much it changed.",
    "SpO2": "spo2_last and spo2_delta from pulse oximetry in that same final 24 hours.",
    "Blood pressure": "sbp_last and map_last. Invasive pressure is used when it was recorded; otherwise the cuff pressure.",
    "Respiratory rate": "rr_last and rr_delta during the final 24 hours.",
    "Temperature": "temp_last in °C during the final 24 hours.",
    "Labs": "Last value and change for creatinine, BUN, WBC, hemoglobin, platelets, sodium, potassium, lactate, bicarbonate and bilirubin.",
    "Stay context": "ICU length of stay, unit type, admission source, ICU discharge destination, ventilator and vasopressor use in the final 24 hours.",
    "APACHE": "APACHE IVa predicted mortality and score, plus first-day APS physiology. Hospital death and hospital length of stay are not used.",
    "Demographics": "Age and sex. Choose Enter details in the What-if Lab to type them.",
}

MODEL_LABELS = {
    "l2_logistic": "L2 logistic",
    "elastic_net": "Elastic net",
    "xgboost": "XGBoost",
    "ebm": "EBM",
    "ensemble": "Ensemble",
}
MODEL_ORDER = ["l2_logistic", "elastic_net", "xgboost", "ebm", "ensemble"]


def load_cv_metrics() -> dict:
    """Read the evaluation file written by train_eval.py. The app does not invent these numbers."""
    path = PROJECT_ROOT / "results" / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def load_artifacts() -> dict:
    """Load the deployed model, sample stays, and the cross-validation file."""
    models_dir = Path(CONFIG["paths"]["models_dir"])
    processed_dir = Path(CONFIG["paths"]["processed_dir"])
    chosen = load_model(models_dir / "readmission_model.joblib")
    feature_names = list(getattr(chosen, "feature_names_", load_model(models_dir / CONFIG["paths"]["feature_names_file"])))
    model_files = {
        "l2_logistic": models_dir / "readmission_model.joblib",
        "elastic_net": models_dir / "elastic_net_model.joblib",
        "xgboost": models_dir / CONFIG["paths"]["xgb_model_file"],
        "ebm": models_dir / CONFIG["paths"]["ebm_model_file"],
        "ensemble": models_dir / "ensemble_model.joblib",
    }
    models = {}
    for key, path in model_files.items():
        if not path.exists():
            continue
        try:
            models[key] = load_model(path)
        except Exception:
            continue
    train_df = load_dataframe(processed_dir / CONFIG["paths"]["features_file"])
    sample_patients = load_dataframe(processed_dir / CONFIG["paths"]["sample_patients_file"])
    cohort = load_dataframe(processed_dir / CONFIG["paths"]["cohort_file"])
    cv_metrics = load_cv_metrics()
    oof_path = PROJECT_ROOT / "results" / "oof_repeat0.parquet"
    oof = pd.read_parquet(oof_path) if oof_path.exists() else pd.DataFrame()
    chosen_name = cv_metrics.get("chosen_model", "xgboost")
    if chosen_name in oof.columns:
        reference = oof[chosen_name].to_numpy()
    elif "y" in oof.columns:
        reference = np.full(len(oof), float(oof["y"].mean()))
    else:
        reference = np.array([0.0])

    return {
        "models": models,
        "xgb": models.get(chosen_name, chosen),
        "xgb_model": models.get("xgboost", chosen),
        "ebm": models.get("ebm", chosen),
        "explainer": None,
        "feature_names": feature_names,
        "train_df": train_df,
        "sample_patients": sample_patients,
        "cohort": cohort,
        "cv_metrics": cv_metrics,
        "oof": oof,
        "feature_cols": feature_names,
        "actionable": [feat for feat in MUTABLE_FEATURES if feat in feature_names],
        "threshold": float(CONFIG["project"]["risk_threshold"]),
        "xgb_test": reference,
        "chosen_name": chosen_name,
    }


def active_model_key(artifacts: dict) -> str:
    """The model selected in the header. Falls back to the deployed model."""
    available = artifacts["models"]
    key = st.session_state.get("active_model", artifacts["chosen_name"])
    if key not in available:
        key = artifacts["chosen_name"] if artifacts["chosen_name"] in available else next(iter(available))
    return key


def active_model(artifacts: dict):
    return artifacts["models"][active_model_key(artifacts)]


def explain_model(model, query_df: pd.DataFrame) -> list[tuple[str, float]]:
    items = model.explain_row(query_df) if hasattr(model, "explain_row") else []
    penalties = feature_logit_penalty(query_df)
    if not penalties:
        return items
    raw = float(np.clip(model.predict_proba(query_df)[0, 1], 1e-6, 1 - 1e-6))
    total = sum(penalties.values())
    logit = float(np.log(raw / (1.0 - raw)))
    shown = 1.0 / (1.0 + np.exp(-(logit + total)))
    merged = dict(items)
    for col, amount in penalties.items():
        without = 1.0 / (1.0 + np.exp(-(logit + total - amount)))
        merged[col] = merged.get(col, 0.0) + (shown - without)
    return sorted(merged.items(), key=lambda item: abs(item[1]), reverse=True)


def shap_items_from_xgb(artifacts: dict, query_df: pd.DataFrame) -> list[tuple[str, float]]:
    names = artifacts["feature_names"]
    model = active_model(artifacts)
    if hasattr(model, "explain_row"):
        return explain_model(model, query_df)
    frame = query_df[names]
    if artifacts["explainer"] is None:
        import shap
        artifacts["explainer"] = shap.TreeExplainer(model)
    values = artifacts["explainer"].shap_values(frame)
    if isinstance(values, list):
        values = values[1]
    row = np.asarray(values)[0]
    return list(zip(names, row.tolist()))


def shap_items_from_ebm(model, query_df: pd.DataFrame, feature_names: list[str]) -> list[tuple[str, float]]:
    if hasattr(model, "explain_row"):
        return explain_model(model, query_df)
    local = model.explain_local(query_df[feature_names])
    data = local.data(0)
    pairs = list(zip(data["names"], data["scores"]))
    return [(n, float(s)) for n, s in pairs]


def _filled(value, feat: str) -> float:
    if pd.notna(value):
        return float(value)
    meta = FEATURE_META[feat]
    return (float(meta["typ_lo"]) + float(meta["typ_hi"])) / 2


def predict_proba(model, query_df: pd.DataFrame, feature_names: list[str]) -> float:
    columns = list(getattr(model, "feature_names_", feature_names))
    use = [col for col in columns if col in query_df.columns]
    raw = float(model.predict_proba(query_df[use])[0, 1])
    return apply_clinical_penalty(raw, query_df)


def percentile_of(prob: float, dist: np.ndarray) -> float:
    return float((dist < prob).mean() * 100)


def current_query(artifacts: dict) -> tuple[pd.DataFrame, str]:
    """Feature row for the selected sample patient, plus a display label."""
    samples = artifacts["sample_patients"]
    names = artifacts["feature_names"]
    labels = samples["patient_label"].tolist()
    selected = st.session_state.get("patient_label", labels[0])
    if selected not in labels:
        selected = labels[0]
    row = samples[samples["patient_label"] == selected].iloc[0]
    return pd.DataFrame([row[names]]), selected


def apply_overrides(query_df: pd.DataFrame, overrides: dict[str, float]) -> pd.DataFrame:
    out = query_df.copy()
    for feat, value in overrides.items():
        if feat in out.columns:
            out.iloc[0, out.columns.get_loc(feat)] = value
    return out


def init_state(artifacts: dict) -> None:
    samples = artifacts["sample_patients"]
    if st.session_state.get("page") in {None, "Predict"}:
        st.session_state.page = "Home"
    if st.session_state.get("nav_pills") == "Predict":
        st.session_state.nav_pills = "Home"
    if "nav_pills" not in st.session_state and st.session_state.page == "Home":
        st.session_state.nav_pills = "Home"
    if st.session_state.get("lab_source") == "Demo patient":
        st.session_state.lab_source = "Sample patient"
    if "patient_label" not in st.session_state:
        st.session_state.patient_label = samples["patient_label"].iloc[0]
    if "manual" not in st.session_state:
        first = samples.iloc[0]
        st.session_state.manual = {
            "age": float(first["age"]),
            "gender": "Male" if first["gender_male"] == 1 else "Female",
            **{feat: _filled(first[feat], feat) for feat in MUTABLE_FEATURES if feat in first.index},
        }
    if "lab_overrides" not in st.session_state:
        st.session_state.lab_overrides = {}
    if "cf_payload" not in st.session_state:
        st.session_state.cf_payload = None
    if "assessed" not in st.session_state:
        st.session_state.assessed = False
    if "active_model" not in st.session_state:
        st.session_state.active_model = artifacts["chosen_name"]


def go_predict() -> None:
    st.session_state.assessed = True
    st.session_state.cf_payload = None
    st.session_state.page = "Home"
    st.session_state.nav_pills = "Home"


def go_what_if(cf_values: dict | None = None) -> None:
    if cf_values:
        st.session_state.lab_overrides = dict(cf_values)
    st.session_state.page = "What-if Lab"
    st.session_state.nav_pills = "What-if Lab"


def reset_lab(base_values: dict[str, float]) -> None:
    """Reset What-if sliders before they are instantiated on the next run."""
    for feat, value in base_values.items():
        st.session_state[f"lab_{feat}"] = float(value)


def xgb_auroc(artifacts: dict) -> float | None:
    metrics = artifacts.get("cv_metrics") or {}
    chosen = metrics.get("chosen_model")
    for row in metrics.get("models", []):
        if row.get("model") == chosen:
            return float(row["auroc_mean"])
    return None


def _noir():
    """Streamlit keeps imported modules, so reload the landing markup each run."""
    return importlib.reload(pulse_noir)


def _motion():
    return importlib.reload(pulse_motion)


def render_header(heart_rate: float | None, artifacts: dict, patient_label: str) -> None:
    del heart_rate, patient_label
    st.markdown(
        """
        <style>
        [data-testid="stHorizontalBlock"]:has(.noir-identity) { align-items: center !important; }
        [data-testid="stColumn"]:has(.nav-slot) [data-testid="stWidgetLabel"] { display: none !important; height: 0 !important; }
        [data-testid="stColumn"]:has(.nav-slot) [data-testid="stVerticalBlock"] { align-items: flex-end; }
        [data-testid="stColumn"]:has(.nav-slot) [data-testid="stPills"],
        [data-testid="stColumn"]:has(.nav-slot) [data-testid="stButtonGroup"] {
          width: max-content; max-width: 100%; margin-left: auto;
        }
        [data-testid="stHorizontalBlock"]:has(.model-slot) { margin-top: -0.35rem; }
        [data-testid="stColumn"]:has(.model-slot) [data-testid="stSelectbox"] { margin-bottom: 0; }
        .noir-sub, .noir-sub span, h1.noir-h1, .hand-note { text-align: center !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    if st.session_state.get("nav_pills") in PAGES:
        st.session_state.page = st.session_state.nav_pills
    title_col, nav_col = st.columns([2.15, 3.2], vertical_alignment="center", gap="small")
    with title_col:
        st.markdown(_noir().identity_html() + _motion().ecg_html(), unsafe_allow_html=True)
    with nav_col:
        st.markdown('<div class="nav-slot"></div>', unsafe_allow_html=True)
        if st.session_state.get("nav_pills") not in PAGES:
            st.session_state.pop("nav_pills", None)
        page = st.pills("Section", PAGES, key="nav_pills", label_visibility="collapsed")
        if page:
            st.session_state.page = page
    if st.session_state.page == "What-if Lab":
        _, model_col = st.columns([3.35, 1.15], gap="small")
        with model_col:
            st.markdown('<div class="model-slot"></div>', unsafe_allow_html=True)
            available = [key for key in MODEL_ORDER if key in artifacts["models"]]
            st.selectbox(
                "Model",
                available,
                format_func=lambda key: MODEL_LABELS[key] + (" · deployed" if key == artifacts["chosen_name"] else ""),
                key="active_model",
                label_visibility="collapsed",
            )

    _motion().mount_motion()

    if st.session_state.page == "Home":
        cohort = artifacts["cohort"]
        st.markdown(
            _noir().hero_html(len(cohort), float(cohort["readmission_30d"].mean()), xgb_auroc(artifacts)),
            unsafe_allow_html=True,
        )


def render_hero(
    prob: float,
    threshold: float,
    percentile: float,
    light: bool,
    delta: float | None = None,
    model_name: str = "",
) -> None:
    band_css, band = risk_band(prob, threshold)
    st.markdown(_motion().risk_marker_html(prob, threshold), unsafe_allow_html=True)
    gcol, tcol = st.columns([1.1, 1.2])
    with gcol:
        risk_gauge(prob, threshold, light=light)
    with tcol:
        st.markdown("##### Estimated risk of a later ICU stay")
        if model_name:
            st.caption(f"Model: {model_name}.")
        st.markdown(badge_html(prob, threshold), unsafe_allow_html=True)
        st.markdown(risk_legend_html(), unsafe_allow_html=True)
        st.markdown(
            f'<p style="font-size:13px;color:inherit;margin-top:12px">This patient is in the '
            f'<strong>{band}</strong> band '
            f'(<span class="mono">{prob * 100:.1f}%</span>).</p>',
            unsafe_allow_html=True,
        )
        if delta is not None:
            cls = "down" if delta < 0 else "up" if delta > 0 else ""
            arrow = "▼" if delta < 0 else "▲" if delta > 0 else "•"
            st.markdown(
                f'<span class="delta-chip {cls}">{arrow} {delta * 100:+.1f} pts vs original</span>',
                unsafe_allow_html=True,
            )
        st.markdown(percentile_html(percentile), unsafe_allow_html=True)
        _ = band_css


def render_predict(artifacts: dict, query_df: pd.DataFrame, label: str, light: bool) -> None:
    threshold = artifacts["threshold"]
    names = artifacts["feature_names"]

    if not st.session_state.assessed:
        return

    status = st.empty()
    status.markdown(
        '<div class="step-loader"><span class="on">1 · Loading model</span>'
        "<span>2 · Computing SHAP</span><span>3 · Searching counterfactuals</span></div>",
        unsafe_allow_html=True,
    )

    model = active_model(artifacts)
    prob = predict_proba(model, query_df, names)
    items = shap_items_from_xgb(artifacts, query_df)

    status.markdown(
        '<div class="step-loader"><span>1 · Loading model</span>'
        '<span class="on">2 · Computing SHAP</span><span>3 · Searching counterfactuals</span></div>',
        unsafe_allow_html=True,
    )

    if st.session_state.cf_payload is None:
        try:
            st.session_state.cf_payload = generate_single_counterfactual_details(
                model,
                artifacts["train_df"],
                query_df,
                names,
                artifacts["actionable"],
                threshold,
            )
        except Exception as exc:
            st.session_state.cf_payload = {
                "sentence": f"Counterfactual search did not finish: {exc}",
                "original_prob": prob,
                "cf_prob": prob,
                "needed": False,
                "changes": [],
                "cf_values": {},
            }

    status.empty()
    payload = st.session_state.cf_payload
    percentile = percentile_of(prob, _oof_scores(artifacts, active_model_key(artifacts)))

    with st.container(border=True):
        st.markdown(f"**{label}**")
        st.caption(_stay_context(query_df.iloc[0]))
        render_hero(
            prob,
            threshold,
            percentile,
            light,
            model_name=MODEL_LABELS.get(active_model_key(artifacts), active_model_key(artifacts)),
        )

    shap_col, cf_col = st.columns(2)
    with shap_col:
        with st.container(border=True):
            st.markdown("##### Why this score")
            shap_bars(items, light=light)
    with cf_col:
        with st.container(border=True):
            st.markdown("##### What would change it")
            st.write(payload["sentence"])
            st.markdown(counterfactual_cards_html(payload["changes"]), unsafe_allow_html=True)
            if payload["changes"]:
                st.button(
                    "Try it in the What-if Lab",
                    use_container_width=True,
                    on_click=go_what_if,
                    kwargs={"cf_values": dict(payload["cf_values"])},
                )

_CATEGORICAL = {"unit_type", "admit_source", "discharge_location", "dx_group"}


def _feature_specs(artifacts: dict) -> dict:
    """Slider bounds or dropdown choices for every model feature."""
    cached = artifacts.get("feature_specs")
    if cached is not None and all(item[0] != "slider" or len(item) == 4 for item in cached.values()):
        return cached
    train = artifacts["train_df"]
    specs: dict = {}
    for col in artifacts["feature_names"]:
        series = train[col] if col in train.columns else None
        if col in _CATEGORICAL or (series is not None and (series.dtype == object or str(series.dtype) == "string")):
            options = sorted(series.dropna().astype(str).unique()) if series is not None else ["missing"]
            specs[col] = ("cat", options or ["missing"])
            continue
        if col == "gender_male":
            specs[col] = ("sex",)
            continue
        values = pd.to_numeric(series, errors="coerce").dropna() if series is not None else pd.Series(dtype=float)
        unique = set(np.round(values.unique(), 5)) if len(values) else set()
        if unique and unique.issubset({0.0, 1.0}):
            specs[col] = ("yesno",)
            continue
        if col in FEATURE_META:
            lo, hi = float(FEATURE_META[col]["lo"]), float(FEATURE_META[col]["hi"])
        elif len(values):
            lo, hi = float(values.min()), float(values.max())
        else:
            lo, hi = 0.0, 1.0
        if lo == hi:
            hi = lo + 1.0
        median = float(values.median()) if len(values) else (lo + hi) / 2
        specs[col] = ("slider", lo, hi, min(max(median, lo), hi))
    artifacts["feature_specs"] = specs
    return specs


def _enter_details(artifacts: dict, base: pd.Series, names: list[str]) -> dict[str, object]:
    """Controls for every model feature. The score uses only these values."""
    specs = _feature_specs(artifacts)
    missing = [name for name in names if "missing" in name]
    apache = [name for name in names if name.startswith(("apache_", "aps_")) and name not in missing]
    groups = [
        ("Stay", ["age", "gender_male", "los_hours", "unit_type", "admit_source", "discharge_location", "dx_group", "vent_last24", "pressor_last24"]),
        ("Last reading, final 24 hours", [name for name in names if name.endswith("_last")]),
        ("Change across those 24 hours", [name for name in names if name.endswith("_delta")]),
        ("APACHE and first-day physiology", apache),
        ("Marked missing", missing),
    ]
    covered = {name for _, feats in groups for name in feats}
    leftover = [name for name in names if name not in covered]
    if leftover:
        groups.append(("Other", leftover))

    overrides: dict[str, object] = {}
    for title, feats in groups:
        feats = [feat for feat in feats if feat in specs]
        if not feats:
            continue
        st.markdown(f"**{title}**")
        columns = st.columns(2)
        for index, feat in enumerate(feats):
            slot = columns[index % 2]
            key = f"entry_{feat}"
            label = pretty_feature(feat)
            kind = specs[feat]
            if kind[0] == "cat":
                options = list(kind[1])
                current = "missing" if pd.isna(base.get(feat)) else str(base.get(feat))
                if current not in options:
                    options = [current, *options]
                if key not in st.session_state:
                    st.session_state[key] = current
                overrides[feat] = slot.selectbox(label, options, key=key)
            elif kind[0] == "sex":
                if key not in st.session_state:
                    st.session_state[key] = "Male" if float(base.get(feat) or 0) == 1 else "Female"
                overrides[feat] = 1.0 if slot.selectbox(label, ["Female", "Male"], key=key) == "Male" else 0.0
            elif kind[0] == "yesno":
                if key not in st.session_state:
                    st.session_state[key] = "Yes" if float(base.get(feat) or 0) == 1 else "No"
                overrides[feat] = 1.0 if slot.selectbox(label, ["No", "Yes"], key=key) == "Yes" else 0.0
            else:
                lo, hi = float(kind[1]), float(kind[2])
                span = hi - lo
                step = 0.01 if span < 5 else (0.1 if span < 200 else 1.0)
                raw = base.get(feat)
                value = float(raw) if pd.notna(raw) else float(kind[3])
                value = min(max(value, lo), hi)
                steps = round((value - lo) / step)
                value = min(lo + steps * step, hi)
                if key not in st.session_state:
                    st.session_state[key] = float(value)
                overrides[feat] = float(slot.slider(label, min_value=lo, max_value=hi, step=step, key=key))
    return overrides


def _seed_lab_sliders(base: pd.Series) -> None:
    source = st.session_state.lab_overrides or {}
    for feat in MUTABLE_FEATURES:
        key = f"lab_{feat}"
        if source and feat in source:
            st.session_state[key] = _filled(source[feat], feat)
        elif key not in st.session_state:
            st.session_state[key] = _filled(base[feat], feat)
    if st.session_state.lab_overrides:
        st.session_state.lab_overrides = {}


@st.fragment
def what_if_lab(artifacts: dict, base_query: pd.DataFrame, light: bool) -> None:
    names = artifacts["feature_names"]
    threshold = artifacts["threshold"]
    model = active_model(artifacts)
    samples = artifacts["sample_patients"]
    labels = samples["patient_label"].tolist()
    st.radio(
        "Whose details",
        ["Sample patient", "Enter details"],
        horizontal=True,
        key="lab_source",
        help="Sample patient edits one demo stay. Enter details sets every feature the model uses.",
    )
    if st.session_state.lab_source == "Sample patient":
        st.selectbox("Sample patient", labels, key="patient_label")
    selected = st.session_state.get("patient_label", labels[0])
    if selected not in labels:
        selected = labels[0]
    row = samples[samples["patient_label"] == selected].iloc[0]
    base_query = pd.DataFrame([row[names]])
    base = base_query.iloc[0]
    if st.session_state.lab_overrides:
        _seed_lab_sliders(base)
        st.session_state.lab_bound_patient = selected
    elif (
        st.session_state.lab_source == "Sample patient"
        and st.session_state.get("lab_bound_patient") != selected
    ):
        for feat in MUTABLE_FEATURES:
            if feat in base.index:
                st.session_state[f"lab_{feat}"] = _filled(base[feat], feat)
        st.session_state.lab_bound_patient = selected
    else:
        _seed_lab_sliders(base)
    base_p = predict_proba(model, base_query, names)

    overrides: dict[str, object] = {}
    if st.session_state.lab_source == "Enter details":
        if st.session_state.get("manual_bound") != selected:
            for feat in names:
                st.session_state.pop(f"entry_{feat}", None)
            st.session_state.manual_bound = selected
        overrides = _enter_details(artifacts, base, names)
        sex = "Male" if float(overrides.get("gender_male", 0)) == 1 else "Female"
        who = f"Manual entry · age {float(overrides.get('age', base['age'])):.0f} · {sex}"
    else:
        sex = "Male" if float(base.get("gender_male", 0)) == 1 else "Female"
        who = selected
        st.caption(f"Age {float(base['age']):.0f} · {sex}")
        cols = st.columns(2)
        for i, feat in enumerate(MUTABLE_FEATURES):
            meta = FEATURE_META[feat]
            original = _filled(base[feat], feat)
            value = cols[i % 2].slider(
                f"{meta['label']} ({meta['unit']})",
                min_value=float(meta["lo"]),
                max_value=float(meta["hi"]),
                key=f"lab_{feat}",
                help=f"Original: {format_value(feat, original)}",
            )
            overrides[feat] = float(value)
            cols[i % 2].caption(f"Original {format_value(feat, original)}")
        base_values = {feat: _filled(base[feat], feat) for feat in MUTABLE_FEATURES if feat in base.index}
        st.button("Reset to original", on_click=reset_lab, kwargs={"base_values": base_values})

    query = apply_overrides(base_query, overrides)
    prob = predict_proba(model, query, names)
    items = explain_model(model, query)
    percentile = percentile_of(prob, _oof_scores(artifacts, active_model_key(artifacts)))
    delta = prob - base_p

    with st.container(border=True):
        render_hero(prob, threshold, percentile, light, delta=delta)

    with st.container(border=True):
        st.markdown("##### Live explanation")
        shap_bars(items, light=light)

    if st.button("Suggest changes (DiCE)", type="primary"):
        with st.spinner("Searching counterfactuals — this is slower than a slider update."):
            payload = None
            try:
                from explain_dice import generate_single_counterfactual_details
                payload = generate_single_counterfactual_details(
                    model,
                    artifacts["train_df"],
                    query,
                    names,
                    artifacts["actionable"],
                    threshold,
                )
            except Exception:
                payload = None
            if payload is None:
                try:
                    from web_api import suggest
                    found = suggest(active_model_key(artifacts), selected, query.iloc[0].to_dict())
                    payload = {
                        "sentence": found["sentence"],
                        "changes": found["changes"],
                        "cf_values": {item["feature"]: item["to"] for item in found["changes"]},
                    }
                except Exception as exc:
                    st.warning(f"Counterfactual generation failed: {exc}")
                    payload = None
        if payload:
            st.write(payload["sentence"])
            st.markdown(counterfactual_cards_html(payload["changes"]), unsafe_allow_html=True)
            if payload["changes"] and st.button("Apply suggested values"):
                st.session_state.lab_overrides = dict(payload["cf_values"])
                st.rerun()

    with st.container(border=True):
        st.markdown("##### Patient snapshot")
        st.markdown(range_bars_html(query.iloc[0].to_dict()), unsafe_allow_html=True)

    _, band = risk_band(prob, threshold)
    pdf = build_pdf_bytes(
        title="ICU readmission risk",
        patient_label=who,
        probability=prob,
        band=band,
        shap_items=sorted(items, key=lambda x: abs(x[1]), reverse=True),
        cf_sentence="What-if lab. Readings outside a normal range raise the score.",
        disclaimer=CONFIG["streamlit"]["disclaimer"],
    )
    st.download_button(
        "Download one-page PDF summary",
        data=pdf,
        file_name="pulse_risk_summary.pdf",
        mime="application/pdf",
    )


def _oof_scores(artifacts: dict, model_key: str) -> np.ndarray:
    oof = artifacts.get("oof")
    if oof is not None and model_key in getattr(oof, "columns", []):
        return oof[model_key].dropna().to_numpy()
    return artifacts["xgb_test"]


def _stay_context(row: pd.Series) -> str:
    """Discharge-time facts the eICU model uses beyond the vital sliders."""
    parts = []
    if "los_hours" in row and pd.notna(row["los_hours"]):
        parts.append(f"ICU stay {float(row['los_hours']):.0f} h")
    if "unit_type" in row and pd.notna(row["unit_type"]):
        parts.append(str(row["unit_type"]))
    if "discharge_location" in row and pd.notna(row["discharge_location"]):
        parts.append(f"discharged to {row['discharge_location']}")
    if "vent_last24" in row:
        parts.append("ventilated in the last 24h" if int(row["vent_last24"]) else "not ventilated in the last 24h")
    if "pressor_last24" in row:
        parts.append("vasopressor in the last 24h" if int(row["pressor_last24"]) else "no vasopressor in the last 24h")
    return " · ".join(parts)


def render_compare(artifacts: dict, query_df: pd.DataFrame, light: bool) -> None:
    names = artifacts["feature_names"]
    threshold = artifacts["threshold"]
    keys = [key for key in MODEL_ORDER if key in artifacts["models"]]
    labels = [MODEL_LABELS[key] for key in keys]
    picked = st.pills(
        "Models to compare",
        labels,
        selection_mode="multi",
        default=labels,
        key="compare_picks",
    )
    st.caption(_stay_context(query_df.iloc[0]))
    chosen = [key for key in keys if MODEL_LABELS[key] in (picked or [])]
    if not chosen:
        st.info("Select at least one model.")
        render_evaluation(artifacts)
        return

    def one(key: str) -> None:
        model = artifacts["models"][key]
        label = MODEL_LABELS[key]
        if key == artifacts["chosen_name"]:
            label = f"{label} · deployed"
        prob = predict_proba(model, query_df, names)
        items = explain_model(model, query_df)
        with st.container(border=True):
            st.markdown(f"##### {label}")
            render_hero(prob, threshold, percentile_of(prob, _oof_scores(artifacts, key)), light, model_name=MODEL_LABELS[key])
            shap_bars(items, top=6, light=light)

    for start in range(0, len(chosen), 2):
        pair = chosen[start:start + 2]
        columns = st.columns(len(pair))
        for column, key in zip(columns, pair):
            with column:
                one(key)

    render_evaluation(artifacts)


def _model_metric(metrics: pd.DataFrame, needle: str, column: str) -> float | None:
    if metrics.empty or column not in metrics.columns or "Model" not in metrics.columns:
        return None
    match = metrics[metrics["Model"].astype(str).str.contains(needle, case=False)]
    if match.empty:
        return None
    return float(match.iloc[0][column])


def render_evaluation(artifacts: dict) -> None:
    """Show the cross-validation file. Every number on this panel comes from results/metrics.json."""
    metrics = artifacts.get("cv_metrics") or {}
    cohort = metrics.get("cohort") or {}
    rows = metrics.get("models") or []
    baseline = metrics.get("baseline_auprc")
    n_stays = cohort.get("n_stays")
    n_pos = cohort.get("n_positives")
    if not rows or baseline is None:
        st.warning("results/metrics.json is missing. Run train_eval.py to write the evaluation.")
        return

    def cell(value: float) -> str:
        return f"{value:.3f}"

    matrix = pd.DataFrame(
        [
            {
                "Model": MODEL_LABELS.get(row["model"], row["model"])
                + (" · deployed" if row["model"] == metrics.get("chosen_model") else ""),
                "AUROC": cell(row["auroc_mean"]),
                "AUROC 95% CI": f"{row['auroc_ci95'][0]:.3f} – {row['auroc_ci95'][1]:.3f}",
                "AUPRC": cell(row["auprc_mean"]),
                "Baseline": cell(row["auprc_baseline"]),
                "Lift": f"{row['auprc_lift']:+.3f}",
                "Brier": cell(row["brier_mean"]),
                "Brier, base rate": cell(row["brier_base_rate_mean"]),
            }
            for row in rows
        ]
    )
    with st.container(border=True):
        st.markdown("##### Evaluation matrix")
        st.caption("Cross-validated, eICU demo, patient-level split. Higher AUROC and AUPRC are better. Lower Brier is better.")
        st.write(
            f"Stays: **{n_stays}**. Positives: **{n_pos}**. "
            f"Random AUPRC baseline (positive rate): **{baseline:.3f}**."
        )
        st.dataframe(matrix, hide_index=True, use_container_width=True)

    oof = artifacts.get("oof")
    y_values = None if oof is None or oof.empty or "y" not in oof.columns else oof["y"].to_numpy()
    with st.container(border=True):
        st.markdown("##### Precision–recall")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        colors = {
            "l2_logistic": "#F5C16C",
            "elastic_net": "#7DD3C0",
            "xgboost": "#FB6577",
            "ebm": "#6366F1",
            "ensemble": "#D6FF4A",
        }
        peak = baseline
        if y_values is not None:
            for row in rows:
                name = row["model"]
                if name not in oof.columns:
                    continue
                scores = oof[name].to_numpy()
                mask = np.isfinite(scores)
                if mask.sum() < 5 or len(np.unique(y_values[mask])) < 2:
                    continue
                precision, recall, _ = precision_recall_curve(y_values[mask], scores[mask])
                body = precision[1:] if len(precision) > 1 else precision
                peak = max(peak, float(np.nanpercentile(body, 98)))
                ax.plot(recall, precision, color=colors.get(name, "#A3A9B2"), label=MODEL_LABELS.get(name, name), linewidth=2)
        ax.hlines(baseline, 0, 1, colors="#A3A9B2", linestyles="--", label=f"Random baseline ({baseline:.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, min(1.0, max(peak * 1.08, baseline * 3, 0.2)))
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision–recall, one patient-level 5-fold split")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8, frameon=False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with st.container(border=True):
        st.markdown("##### What each feature does")
        st.dataframe(
            pd.DataFrame(FEATURE_GUIDE, columns=["Feature", "What it measures"]),
            hide_index=True,
            use_container_width=True,
        )


def render_how_it_works() -> None:
    st.markdown("##### How it works")
    st.markdown(step_cards_html(), unsafe_allow_html=True)
    stage = st.radio("Pipeline detail", list(PIPELINE_COPY.keys()), horizontal=True)
    with st.container(border=True):
        st.markdown(f"**{stage}**")
        st.write(PIPELINE_COPY[stage])
    with st.container(border=True):
        st.markdown("##### Feature explorer")
        choice = st.selectbox("Which signal is summarised?", list(FEATURE_EXPLORER.keys()))
        st.write(FEATURE_EXPLORER[choice])


def render_about(artifacts: dict) -> None:
    cohort = artifacts["cohort"]
    n = len(cohort)
    rate = float(cohort["readmission_30d"].mean())
    n_pos = int(cohort["readmission_30d"].sum())
    tiles = [
        ("Data", "eICU Collaborative Research Database Demo. Open-access, de-identified ICU stays from multiple hospitals."),
        ("Models", "Five models on the same patient-level splits: L2 logistic (deployed), elastic net, XGBoost, EBM, and an ensemble of L2 logistic and EBM."),
        ("Responsible AI", "Explanations are descriptive of the model, not causal. Counterfactuals never edit age or gender."),
        ("Limitations", f"Demo cohort is small ({n} stays, {n_pos} readmissions). Metrics are unstable and must not guide care."),
        ("Team", "Haskirat Singh Sehgal, Jaydev Shah, and Vivaan Shah. Unitedworld Institute of Technology, Karnavati University. B.Tech AIML course paper."),
        ("Disclaimer", CONFIG["streamlit"]["disclaimer"]),
    ]
    row1 = st.columns(3)
    row2 = st.columns(3)
    for i, (title, body) in enumerate(tiles):
        col = (row1 + row2)[i]
        with col, st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(body)
    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        st.markdown(f'<div class="bento-stat">{cohort["SUBJECT_ID"].nunique()}</div>', unsafe_allow_html=True)
        st.caption("Patients in this eICU demo cohort")
    with c2, st.container(border=True):
        st.markdown(f'<div class="bento-stat">{n}</div>', unsafe_allow_html=True)
        st.caption("Adult stays discharged alive")
    with c3, st.container(border=True):
        st.markdown(f'<div class="bento-stat">{rate * 100:.0f}%</div>', unsafe_allow_html=True)
        st.caption("Later ICU stay in the same hospitalization")
    st.markdown(
        "**References.** "
        "[12] Pollard et al., 2018, Scientific Data (eICU). "
        "[6] Chen and Guestrin, 2016, KDD (XGBoost). "
        "[15] Nori et al., 2019, arXiv (InterpretML / EBM). "
        "[9] Mothilal, Sharma, and Tan, 2020, FAT* (DiCE)."
    )


def main() -> None:
    st.set_page_config(
        page_title="Pulse · ICU Readmission Risk",
        page_icon="🫀",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    try:
        artifacts = load_artifacts()
    except FileNotFoundError as exc:
        inject_theme(False, False)
        st.error("Model artifacts not found. Run the training pipeline first.")
        st.code(str(exc))
        return

    init_state(artifacts)
    inject_theme(False, False)
    _noir().inject_noir(False)

    query_df, label = current_query(artifacts)
    query_sig = label + "|" + ",".join(str(v) for v in query_df.iloc[0].tolist())
    if st.session_state.get("last_query_sig") not in {None, query_sig}:
        st.session_state.assessed = False
        st.session_state.cf_payload = None
    st.session_state.last_query_sig = query_sig
    hr_value = query_df.iloc[0]["hr_last"] if "hr_last" in query_df.columns else 80.0
    hr = float(hr_value) if pd.notna(hr_value) else 80.0
    render_header(hr, artifacts, label)

    page = st.session_state.page
    if page == "Home":
        render_predict(artifacts, query_df, label, False)
    elif page == "What-if Lab":
        what_if_lab(artifacts, query_df, False)
    elif page == "Compare":
        render_compare(artifacts, query_df, False)
    elif page == "How it works":
        render_how_it_works()
    else:
        render_about(artifacts)

    if not (page == "Home" and not st.session_state.assessed):
        st.markdown(
            '<p class="pulse-kicker">Pulse is a research prototype. It is not accurate enough for clinical use '
            "and is not a validated medical device.</p>",
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
