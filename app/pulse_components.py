"""HTML/SVG Pulse components: gauge, ECG, SHAP bars, range bars, PDF."""

from __future__ import annotations

import html
import io
import uuid
from typing import Any

import streamlit.components.v1 as components

FEATURE_META: dict[str, dict[str, Any]] = {
    "hr_last": {"label": "Heart rate", "unit": "bpm", "lo": 20.0, "hi": 250.0, "typ_lo": 60.0, "typ_hi": 100.0},
    "spo2_last": {"label": "SpO2", "unit": "%", "lo": 50.0, "hi": 100.0, "typ_lo": 94.0, "typ_hi": 100.0},
    "sbp_last": {"label": "Systolic BP", "unit": "mmHg", "lo": 40.0, "hi": 300.0, "typ_lo": 90.0, "typ_hi": 140.0},
    "map_last": {"label": "Mean BP", "unit": "mmHg", "lo": 30.0, "hi": 200.0, "typ_lo": 70.0, "typ_hi": 100.0},
    "rr_last": {"label": "Resp. rate", "unit": "/min", "lo": 4.0, "hi": 60.0, "typ_lo": 12.0, "typ_hi": 20.0},
    "temp_last": {"label": "Temperature", "unit": "°C", "lo": 30.0, "hi": 45.0, "typ_lo": 36.1, "typ_hi": 37.8},
    "lactate_last": {"label": "Lactate", "unit": "mmol/L", "lo": 0.0, "hi": 30.0, "typ_lo": 0.5, "typ_hi": 2.0},
    "creatinine_last": {"label": "Creatinine", "unit": "mg/dL", "lo": 0.0, "hi": 20.0, "typ_lo": 0.6, "typ_hi": 1.3},
    "wbc_last": {"label": "WBC", "unit": "K/µL", "lo": 0.0, "hi": 100.0, "typ_lo": 4.0, "typ_hi": 11.0},
    "age": {"label": "Age", "unit": "years", "lo": 18.0, "hi": 120.0, "typ_lo": 18.0, "typ_hi": 90.0},
}

MUTABLE_FEATURES = list(FEATURE_META.keys())
MUTABLE_FEATURES.remove("age")

SNAPSHOT_FEATURES = [
    "hr_last", "spo2_last", "rr_last", "sbp_last", "map_last",
    "temp_last", "lactate_last", "wbc_last", "creatinine_last",
]


_FEATURE_WORDS = {
    "los": "ICU length of stay",
    "hr": "Heart rate",
    "rr": "Respiratory rate",
    "sbp": "Systolic BP",
    "map": "Mean BP",
    "spo2": "SpO2",
    "temp": "Temperature",
    "wbc": "WBC",
    "bun": "BUN",
    "hgb": "Hemoglobin",
    "vent": "Ventilator",
    "pressor": "Vasopressor",
    "dx": "Diagnosis",
    "apache": "APACHE",
    "aps": "APS",
    "missing": "missing",
    "(change)": "(change)",
    "(last": "(last",
    "24h)": "24h)",
}


_EXACT_LABELS = {
    "los_hours": "ICU length of stay",
    "unit_type": "ICU type",
    "admit_source": "Admission source",
    "discharge_location": "ICU discharge destination",
    "dx_group": "Admission diagnosis",
    "vent_last24": "Ventilator in last 24h",
    "pressor_last24": "Vasopressor in last 24h",
    "apache_apachescore": "APACHE score",
    "apache_acutephysiologyscore": "APACHE physiology score",
    "apache_predictedicumortality": "APACHE predicted ICU mortality",
    "apache_predictedhospitalmortality": "APACHE predicted hospital mortality",
    "gender_male": "Sex",
}


def pretty_feature(name: str) -> str:
    """Readable name for an eICU discharge-time feature."""
    if name in _EXACT_LABELS:
        return _EXACT_LABELS[name]
    if name in FEATURE_META:
        return FEATURE_META[name]["label"]
    text = name
    if text.startswith("apache_"):
        text = "APACHE " + text[len("apache_") :]
    elif text.startswith("aps_"):
        text = "APS " + text[len("aps_") :]
    text = text.replace("_last24", " in last 24h")
    text = text.replace("_last_missing", " missing")
    text = text.replace("_missing", " missing")
    text = text.replace("_last", " (last 24h)")
    text = text.replace("_delta", " (change)")
    text = text.replace("_", " ")
    words = []
    for word in text.split():
        words.append(_FEATURE_WORDS.get(word.lower(), word if word.isupper() or word[:1].isupper() else word.capitalize()))
    return " ".join(words)


def format_value(feat: str, value: float) -> str:
    unit = FEATURE_META.get(feat, {}).get("unit", "")
    if "spo2" in feat or "temp" in feat or "lactate" in feat or "creatinine" in feat:
        body = f"{value:.1f}"
    elif "hr" in feat or feat == "age" or "rr" in feat:
        body = f"{value:.0f}"
    else:
        body = f"{value:.1f}"
    return f"{body} {unit}".strip()


def risk_band(probability: float, threshold: float) -> tuple[str, str]:
    """Return (css_class, label) for Low / Moderate / High. Never colour-only."""
    if probability >= threshold:
        return "high", "High"
    if probability >= threshold * 0.6:
        return "mod", "Moderate"
    return "low", "Low"


def risk_legend_html() -> str:
    return (
        '<div class="risk-legend" aria-label="Risk levels">'
        '<span><i class="dot low"></i> Low</span>'
        '<span><i class="dot mod"></i> Moderate</span>'
        '<span><i class="dot high"></i> High</span>'
        "</div>"
    )


def badge_html(probability: float, threshold: float) -> str:
    css, label = risk_band(probability, threshold)
    return f'<span class="risk {css}">{label} risk</span>'


def ecg_svg(heart_rate: float | None = None) -> str:
    duration = 3.0
    if heart_rate and heart_rate > 0:
        duration = max(1.6, min(4.2, 3.0 * (80.0 / heart_rate)))
    return f"""
<svg viewBox="0 0 300 60" width="160" height="32" aria-hidden="true">
  <path class="ecg" pathLength="1" fill="none" stroke="#C8F560" stroke-width="2"
    d="M0 30 H60 L70 30 L78 8 L88 52 L98 30 H150 L160 30 L168 14 L176 44 L184 30 H300"/>
</svg>
<style>
.ecg{{stroke-dasharray:1;stroke-dashoffset:1;animation:sweep {duration:.2f}s linear infinite}}
@keyframes sweep{{to{{stroke-dashoffset:-1}}}}
@media (prefers-reduced-motion:reduce){{.ecg{{animation:none;stroke-dashoffset:0}}}}
</style>
"""


def render_ecg(heart_rate: float | None = None) -> None:
    components.html(ecg_svg(heart_rate), height=40)


GAUGE = """
<div style="display:grid;place-items:center;font-family:Poppins,sans-serif">
<svg viewBox="0 0 140 140" width="220" height="220" role="img" aria-label="Readmission risk __PCT__ percent">
<defs><linearGradient id="g__UID__" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="__C1__"/><stop offset="1" stop-color="__C2__"/>
</linearGradient></defs>
<circle cx="70" cy="70" r="54" fill="none" stroke="rgba(255,255,255,.08)" stroke-width="12"/>
<circle id="arc__UID__" cx="70" cy="70" r="54" fill="none" stroke="url(#g__UID__)" stroke-width="12"
stroke-linecap="round" stroke-dasharray="339.29" stroke-dashoffset="339.29"
transform="rotate(-90 70 70)"/>
<text id="num__UID__" x="70" y="78" text-anchor="middle" font-size="26" font-weight="700"
font-family="JetBrains Mono, monospace" fill="__FG__">0.0%</text>
</svg></div>
<script>
const P=__P__, C=339.29, DUR=900, t0=performance.now(), uid="__UID__";
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
const arc=document.getElementById('arc'+uid), num=document.getElementById('num'+uid);
const exact=(P*100).toFixed(1)+'%';
function spring(k){
  if(k>=1) return 1;
  if(k<0.7) return (k/0.7)*1.05;
  return 1.05-0.05*((k-0.7)/0.3);
}
function tick(t){
  const k=reduce?1:Math.min((t-t0)/DUR,1), e=spring(k);
  arc.style.strokeDashoffset=C*(1-P*e);
  num.textContent=k<1?(P*100*e).toFixed(1)+'%':exact;
  if(k<1) requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
</script>
"""


def risk_gauge(probability: float, threshold: float, light: bool = False) -> None:
    css, _ = risk_band(probability, threshold)
    if css == "low":
        c1, c2 = "#5EEAD4", "#2DD4BF"
    elif css == "mod":
        c1, c2 = "#FBBF24", "#F59E0B"
    else:
        c1, c2 = "#FB6577", "#F43F5E"
    uid = uuid.uuid4().hex[:8]
    fg = "#0B0F14" if light else "#F4F5F7"
    html_blob = (
        GAUGE.replace("__P__", f"{float(probability):.6f}")
        .replace("__C1__", c1)
        .replace("__C2__", c2)
        .replace("__UID__", uid)
        .replace("__FG__", fg)
        .replace("__PCT__", f"{probability * 100:.1f}")
    )
    components.html(html_blob, height=236)


def shap_bars(items: list[tuple[str, float]], top: int = 8, light: bool = False) -> None:
    items = sorted(items, key=lambda x: abs(x[1]), reverse=True)[:top]
    if not items:
        return
    magnitude = max(abs(v) for _, v in items) or 1.0
    text = "#0B0F14" if light else "#F4F5F7"
    rows = ""
    for i, (name, value) in enumerate(items):
        width = abs(value) / magnitude * 50
        side = "pos" if value > 0 else "neg"
        rows += (
            f'<div class="row"><span>{html.escape(pretty_feature(name))}</span>'
            f'<div class="track"><div class="bar {side}" style="--w:{width:.1f}%;--i:{i}"></div></div>'
            f"<b>{value * 100:+.1f} pts</b></div>"
        )
    css = f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600&family=JetBrains+Mono:wght@500&display=swap');
.row{{display:grid;grid-template-columns:168px 1fr 72px;gap:12px;align-items:center;
margin:.55rem 0;color:{text};font:13px Poppins,sans-serif}}
.row b{{font-family:'JetBrains Mono',monospace;text-align:right;font-size:12px}}
.track{{position:relative;height:10px;background:rgba(127,127,127,.18);border-radius:99px}}
.track::after{{content:"";position:absolute;left:50%;top:-4px;bottom:-4px;width:1px;background:rgba(127,127,127,.35)}}
.bar{{position:absolute;top:0;bottom:0;width:0;border-radius:99px;
animation:grow .7s cubic-bezier(.2,.8,.2,1) forwards;animation-delay:calc(var(--i)*60ms)}}
.bar.pos{{left:50%;background:linear-gradient(90deg,#FB6577,#F43F5E)}}
.bar.neg{{right:50%;background:linear-gradient(270deg,#5EEAD4,#2DD4BF)}}
@keyframes grow{{to{{width:var(--w)}}}}
@media (prefers-reduced-motion:reduce){{.bar{{animation:none;width:var(--w)}}}}
</style>"""
    caption = (
        '<p style="font:12px Poppins,sans-serif;color:#A3A9B2;margin:0 0 8px">'
        "Coral raises the chance of a later ICU stay · Mint lowers it. Points are the change in the score.</p>"
    )
    components.html(css + caption + rows, height=48 * len(items) + 48)


def range_bars_html(row: dict[str, float]) -> str:
    blocks = []
    for feat in SNAPSHOT_FEATURES:
        if feat not in row:
            continue
        meta = FEATURE_META[feat]
        value = float(row[feat])
        lo, hi = meta["lo"], meta["hi"]
        span = hi - lo or 1.0
        left = (meta["typ_lo"] - lo) / span * 100
        width = (meta["typ_hi"] - meta["typ_lo"]) / span * 100
        pos = max(0.0, min(100.0, (value - lo) / span * 100))
        amber = value < meta["typ_lo"] or value > meta["typ_hi"]
        dot = "amber" if amber else ""
        blocks.append(
            f'<div class="range-row"><span>{html.escape(meta["label"])}</span>'
            f'<div class="range-track"><div class="range-typical" style="left:{left:.1f}%;width:{width:.1f}%"></div>'
            f'<div class="range-dot {dot}" style="left:{pos:.1f}%"></div></div>'
            f'<span class="range-val">{html.escape(format_value(feat, value))}</span></div>'
        )
    return "".join(blocks)


def percentile_html(percentile: float) -> str:
    """Rank against cross-validated scores. 99.9 must not display as higher than 100%."""
    pct = max(0.0, min(100.0, float(percentile)))
    if pct >= 99.95:
        sentence = "Higher than every cross-validated stay"
        marker = 100.0
    elif pct <= 0.05:
        sentence = "Lower than every cross-validated stay"
        marker = 0.0
    else:
        sentence = f'Higher than <span class="mono">{int(pct)}%</span> of cross-validated stays'
        marker = pct
    return (
        f'<p class="pulse-kicker">{sentence}</p>'
        f'<div class="percentile-strip" aria-hidden="true">'
        f'<div class="percentile-marker" style="left:{marker:.1f}%"></div></div>'
    )


def counterfactual_cards_html(changes: list[dict[str, Any]]) -> str:
    if not changes:
        return "<p class='locked-note'>No actionable vital or lab changes found.</p>"
    cards = []
    for change in changes:
        feat = change["feature"]
        cards.append(
            f'<div class="cf-card"><strong>{html.escape(pretty_feature(feat))}</strong><br>'
            f'<span class="mono">{html.escape(format_value(feat, change["from"]))}</span>'
            f' <span class="cf-arrow">→</span> '
            f'<span class="mono">{html.escape(format_value(feat, change["to"]))}</span></div>'
        )
    return "".join(cards)


def build_pdf_bytes(
    title: str,
    patient_label: str,
    probability: float,
    band: str,
    shap_items: list[tuple[str, float]],
    cf_sentence: str,
    disclaimer: str,
) -> bytes:
    """One-page PDF summary using matplotlib (no extra dependency)."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), facecolor="#0A0B0D")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        fig.patch.set_facecolor("#0A0B0D")
        ax.text(0.08, 0.93, "PULSE  ·  ICU readmission risk", color="#C8F560", fontsize=11, fontname="DejaVu Sans")
        ax.text(0.08, 0.88, title, color="#F4F5F7", fontsize=18, fontweight="bold")
        ax.text(0.08, 0.84, patient_label, color="#A3A9B2", fontsize=9)
        ax.text(0.08, 0.76, f"{probability * 100:.1f}%", color="#F4F5F7", fontsize=36, fontweight="bold")
        ax.text(0.08, 0.71, f"{band} risk  ·  later ICU stay (model estimate)", color="#A3A9B2", fontsize=10)
        ax.text(0.08, 0.64, "Why this score (SHAP)", color="#C8F560", fontsize=12, fontweight="bold")
        y = 0.60
        for name, value in shap_items[:8]:
            ax.text(0.08, y, f"{pretty_feature(name):<22} {value:+.3f}", color="#F4F5F7", fontsize=9, family="monospace")
            y -= 0.028
        ax.text(0.08, 0.32, "What would change it (DiCE)", color="#C8F560", fontsize=12, fontweight="bold")

        def _wrap(text: str, width: int) -> str:
            words = text.split()
            lines, line = [], ""
            for word in words:
                trial = f"{line} {word}".strip()
                if len(trial) > width:
                    lines.append(line)
                    line = word
                else:
                    line = trial
            if line:
                lines.append(line)
            return "\n".join(lines)

        ax.text(0.08, 0.28, _wrap(cf_sentence, 88), color="#F4F5F7", fontsize=9, va="top")
        ax.text(0.08, 0.10, _wrap(disclaimer, 92), color="#FBBF24", fontsize=8, va="top")
        pdf.savefig(fig)
        plt.close(fig)
    return buffer.getvalue()
