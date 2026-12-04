"""Pulse design tokens, CSS injection, and Clinical Light theme switching."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).with_name("pulse.css")

LIGHT_OVERRIDES = """
<style>
.stApp {
  background:
    radial-gradient(900px 480px at 10% -8%, rgba(200,245,96,.16), transparent 55%),
    #F5F7F4 !important;
  color: #0B0F14 !important;
}
h1, h2, h3, h4, p, label, .stMarkdown, .stCaption { color: #0B0F14 !important; }
.pulse-kicker, .locked-note, [data-testid="stCaption"], .step-card p { color: #5B6470 !important; }
section[data-testid="stSidebar"] { background: #FFFFFF !important; border-right: 1px solid #E3E6E1; }
[data-testid="stVerticalBlockBorderWrapper"], .step-card, .cf-card, [data-testid="stPills"] {
  background: #FFFFFF !important;
  border: 1px solid #E3E6E1 !important;
}
.disclaimer { color: #0B0F14; background: rgba(251,191,36,.16); }
.range-track { background: #E3E6E1; }
.delta-chip { background: #EEF1EC; color: #0B0F14; }
.percentile-marker { background: #0B0F14; }
.stButton > button[kind="primary"], .try-patient .stButton > button {
  background: #0B0F14 !important;
  color: #F5F7F4 !important;
}
.tag-pill { background: #FFFFFF; color: #5B6470; border-color: #E3E6E1; }
.hand-note { color: #3A4A12; }
</style>
"""

REDUCED_MOTION = """
<style>
.reduce-motion *, .reduce-motion *::before, .reduce-motion *::after,
html.reduce-motion *, body {
  animation: none !important;
  transition: none !important;
}
.heartbeat-path { animation: none !important; stroke-dasharray: none !important; opacity: .4; }
</style>
"""

HEARTBEAT = """
<div class="heartbeat-wrap" aria-hidden="true">
  <svg viewBox="0 0 1200 42" preserveAspectRatio="none">
    <path class="heartbeat-path"
      d="M0 21 H180 L200 21 L214 6 L230 36 L246 21 H420 L440 21 L454 8 L470 34 L486 21
         H700 L720 21 L734 4 L750 38 L766 21 H980 L1000 21 L1014 10 L1030 32 L1046 21 H1200"/>
  </svg>
</div>
"""


def inject_theme(light: bool = False, reduced_motion: bool = False) -> None:
    """Inject Pulse CSS and optional Clinical Light / reduced-motion overlays."""
    css = CSS_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    if light:
        st.markdown(LIGHT_OVERRIDES, unsafe_allow_html=True)
    if reduced_motion:
        st.markdown(REDUCED_MOTION, unsafe_allow_html=True)


def heartbeat_line() -> None:
    st.markdown(HEARTBEAT, unsafe_allow_html=True)


def disclaimer_banner(text: str) -> None:
    st.markdown(f'<div class="disclaimer"><strong>Disclaimer:</strong> {text}</div>', unsafe_allow_html=True)


def step_cards_html() -> str:
    steps = [
        ("01", "Collect", "Adult eICU stays discharged alive. Vitals and labs are the last 24 hours before ICU discharge."),
        ("02", "Predict", "Five models estimate a later ICU stay. L2 logistic is the deployed score."),
        ("03", "Explain why", "Bars show how many points each discharge-time feature moves this score."),
        ("04", "Explore what-if", "Use a demo patient or type age, sex, and the last readings. Out-of-range values raise the score."),
    ]
    cards = "".join(
        f'<article class="step-card"><div class="step-num">{num}</div>'
        f"<h3>{title}</h3><p>{body}</p></article>"
        for num, title, body in steps
    )
    return f'<div class="step-grid">{cards}</div>'
