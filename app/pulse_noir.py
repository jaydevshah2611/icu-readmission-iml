"""
Pulse Noir: a styling layer that sits ON TOP of pulse_theme.inject_theme().

Place this file next to streamlit_app.py (app/pulse_noir.py). It does not replace
pulse_theme.py or pulse_components.py; it only overrides colours, fonts, cards,
buttons, navigation pills and adds a hero + empty-state helpers.

Note: components rendered inside iframes (st.components.v1.html), such as the gauge,
SHAP bars or ECG, cannot be restyled from outside. Their colours come from
pulse_components.py (see the notes that came with this file).
"""

from __future__ import annotations

from string import Template

DARK = {
    "bg": "#0A0B0D",
    "card": "rgba(23,26,32,0.72)",
    "card2": "#171A20",
    "line": "rgba(255,255,255,0.09)",
    "text": "#F4F5F7",
    "mut": "#A3A9B2",
    "accent": "#C8F560",
    "btn_bg": "#C8F560",
    "btn_fg": "#0A0B0D",
    "glow1": "rgba(120,150,40,0.28)",
    "glow2": "rgba(30,90,110,0.30)",
    "hover_edge": "rgba(200,245,96,0.45)",
}

LIGHT = {
    "bg": "#F4F6F2",
    "card": "rgba(255,255,255,0.92)",
    "card2": "#FFFFFF",
    "line": "rgba(15,23,20,0.12)",
    "text": "#0B0F14",
    "mut": "#4B5563",
    "accent": "#3F6212",
    "btn_bg": "#0B0F14",
    "btn_fg": "#C8F560",
    "glow1": "rgba(200,245,96,0.30)",
    "glow2": "rgba(94,234,212,0.22)",
    "hover_edge": "rgba(63,98,18,0.45)",
}

CSS = Template(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Caveat:wght@500&family=Poppins:wght@300;400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');

html, body, .stApp, [class*="css"] { font-family: 'Poppins', sans-serif; }
.mono, code { font-family: 'JetBrains Mono', monospace !important; }

/* page */
.stApp {
  background:
    radial-gradient(900px 520px at 6% -8%, $glow1, transparent 60%),
    radial-gradient(800px 480px at 96% 0%, $glow2, transparent 60%),
    $bg !important;
  color: $text;
  overflow-x: hidden;
}
header[data-testid="stHeader"] {
  background: transparent !important;
  display: block !important;
  visibility: visible !important;
  height: 2.6rem !important;
  overflow: visible !important;
}
#MainMenu, footer, [data-testid="stToolbarActions"] { visibility: hidden; }
[data-testid="stToolbar"] {
  display: flex !important;
  visibility: visible !important;
  background: transparent !important;
  z-index: 1000001;
}
[data-testid="stExpandSidebarButton"] {
  visibility: visible !important;
  opacity: 1 !important;
  background: $accent !important;
  color: #0A0B0D !important;
  border-radius: 10px;
}
.block-container { max-width: 1240px; padding-top: 1.2rem; }
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarResizeHandle"] {
  display: none !important;
  visibility: hidden !important;
  width: 0 !important;
  min-width: 0 !important;
  height: 0 !important;
}

/* glass cards (st.container(border=True)) */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: $card !important;
  border: 1px solid $line !important;
  border-radius: 22px !important;
  backdrop-filter: blur(14px);
  transition: transform .24s cubic-bezier(.2,.8,.2,1), border-color .24s;
  animation: noirRise .6s cubic-bezier(.2,.8,.2,1) both;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
  transform: translateY(-2px);
  border-color: $hover_edge !important;
}
@keyframes noirRise { from { opacity: 0; transform: translateY(16px); } to { opacity: 1; transform: none; } }

/* buttons */
[data-testid="stBaseButton-primary"], .stButton > button[kind="primary"] {
  background: $btn_bg !important; color: $btn_fg !important;
  border: 1px solid $accent !important; border-radius: 14px !important;
  font-weight: 600 !important; min-height: 3rem;
  transition: transform .12s cubic-bezier(.2,.8,.2,1), filter .24s;
}
[data-testid="stBaseButton-primary"]:hover { filter: brightness(1.12); }
[data-testid="stBaseButton-primary"]:active { transform: scale(.98); }
[data-testid="stBaseButton-secondary"] {
  background: $card2 !important; color: $text !important;
  border: 1px solid $line !important; border-radius: 14px !important;
  font-weight: 500 !important;
}
[data-testid="stBaseButton-secondary"]:hover { border-color: $accent !important; }

/* one header row: title on the left, section pills on the right */
[data-testid="stHorizontalBlock"]:has(.noir-identity) {
  align-items: center !important;
  margin: 4px 0 10px;
}
[data-testid="stColumn"]:has(.noir-identity) [data-testid="stMarkdown"] { margin-bottom: 0 !important; }
.nav-slot, .model-slot { display: none; }
[data-testid="stColumn"]:has(.nav-slot) [data-testid="stWidgetLabel"] { display: none !important; height: 0 !important; }
[data-testid="stColumn"]:has(.nav-slot) [data-testid="stVerticalBlock"] { align-items: flex-end; }
[data-testid="stColumn"]:has(.nav-slot) [data-testid="stPills"],
[data-testid="stColumn"]:has(.nav-slot) [data-testid="stButtonGroup"] {
  width: max-content;
  max-width: 100%;
  margin-left: auto;
}
[data-testid="stColumn"]:has(.model-slot) [data-testid="stSelectbox"] { margin-bottom: 0; }

/* navigation pills + segmented control */
[data-testid="stPills"] { display: flex; align-items: center; gap: 4px; }
button[data-testid^="stBaseButton-pills"],
button[data-testid^="stBaseButton-segmented_control"] {
  border-radius: 12px !important; border: 1px solid $line !important;
  background: transparent !important; color: $text !important;
  padding: .5rem 1.1rem !important; font-weight: 500 !important;
}
button[data-testid="stBaseButton-pillsActive"],
button[data-testid="stBaseButton-segmented_controlActive"] {
  background: $btn_bg !important; color: $btn_fg !important;
  border-color: $accent !important; font-weight: 600 !important;
}

/* inputs */
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="base-input"] {
  border-radius: 12px !important; border-color: $line !important;
}

/* existing Pulse classes */
.pulse-word { color: $accent; }
.pulse-kicker, .locked-note { color: $mut; }

/* hero — every line is centered on the same axis as the headline */
div[data-testid="stMarkdown"]:has(.noir-hero),
div[data-testid="stMarkdownContainer"]:has(.noir-hero) {
  width: 100%;
  text-align: center !important;
}
.noir-hero {
  display: flex; flex-direction: column; align-items: center;
  text-align: center !important; padding: 28px 0 8px; width: 100%; margin: 0 auto;
}
.noir-tag {
  display: inline-block; border: 1px solid $line; background: $card;
  border-radius: 999px; padding: 8px 18px; font-size: 14px; color: $text;
  text-align: center;
}
h1.noir-h1 {
  font-weight: 300 !important; font-size: 58px !important; line-height: 1.08 !important;
  letter-spacing: -0.03em !important; margin: 18px auto 16px !important; color: $text;
  text-align: center !important; width: 100%; max-width: 16em;
}
h1.noir-h1 b { font-weight: 700; color: $accent; }
.noir-sub {
  display: flex !important; flex-direction: column; align-items: center;
  width: 100% !important; max-width: 760px;
  color: $mut; font-size: 18px; line-height: 1.55;
  margin: 0 auto 28px !important; text-align: center !important;
}
.noir-sub span {
  display: block; width: 100%; text-align: center !important;
}
.noir-stats {
  display: flex; gap: 48px; justify-content: center; align-items: flex-start;
  flex-wrap: wrap; margin: 0 auto; width: 100%; max-width: 760px;
}
.noir-stat { text-align: center; width: 180px; }
.noir-stat b { display: block; font-family: 'JetBrains Mono', monospace; font-weight: 500; font-size: 26px; }
.noir-stat span { display: block; font-size: 13px; color: $mut; line-height: 1.35; min-height: 2.6em; }
.noir-brand {
  margin: 0 0 14px; font-size: 13px; letter-spacing: .18em;
  text-transform: uppercase; color: $accent; font-weight: 600; text-align: center;
}
.noir-identity { margin: 0; }
.noir-identity .site-name {
  margin: 0;
  color: $text;
  font-size: 24px;
  font-weight: 600;
  letter-spacing: -0.02em;
  line-height: 44px;
  white-space: nowrap !important;
}
.noir-identity .site-name span { color: $accent; font-weight: 700; }
.hand-note {
  font-family: 'Caveat', cursive; color: $accent; font-size: 22px;
  margin: 22px auto 0 !important; text-align: center !important; width: 100%;
}

/* page sections share one left edge and the same heading rhythm */
.block-container h5 { margin: 0 0 6px !important; }
[data-testid="stRadio"] [role="radiogroup"] { align-items: center; gap: 10px; }
.pulse-kicker { text-align: left; margin: 18px 0 8px; }

/* empty-state steps */
.noir-steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 14px; }
.noir-step { background: $card2; border: 1px solid $line; border-radius: 18px; padding: 18px; }
.noir-step small { color: $accent; font-family: 'JetBrains Mono', monospace; font-size: 13px; }
.noir-step h4 { margin: 4px 0 4px; font-size: 17px; font-weight: 600; }
.noir-step p { margin: 0; color: $mut; font-size: 14px; line-height: 1.5; }

@media (max-width: 900px) {
  h1.noir-h1 { font-size: 40px !important; }
  .noir-steps { grid-template-columns: 1fr; }
  .noir-identity .site-name { white-space: normal; }
  [data-testid="stColumn"]:has(.nav-slot) [data-testid="stPills"],
  [data-testid="stColumn"]:has(.nav-slot) [data-testid="stButtonGroup"] { margin-left: 0; }
}
@media (prefers-reduced-motion: reduce) {
  * { animation: none !important; transition: none !important; }
}
</style>
"""
)


def build_css(light: bool = False) -> str:
    """Return the Pulse Noir CSS block for the dark (default) or light theme."""
    return CSS.safe_substitute(LIGHT if light else DARK)


def inject_noir(light: bool = False) -> None:
    """Call right AFTER pulse_theme.inject_theme(light) so these rules win."""
    import streamlit as st

    st.markdown(build_css(light), unsafe_allow_html=True)


def hero_html(n_patients: int, readmit_rate: float, auroc: float | None) -> str:
    """Hero block. Counts and AUROC come from the loaded cohort and test metrics."""
    auroc_text = f"{auroc:.2f}" if auroc is not None else "—"
    return (
        '<div class="noir-hero">'
        '<p class="noir-brand"><span class="lub" aria-hidden="true"></span>Pulse</p>'
        '<span class="noir-tag">Research prototype · eICU demo data</span>'
        '<h1 class="noir-h1"><span class="line">Predict ICU readmission.</span>'
        '<span class="line">See <b>exactly why.</b></span></h1>'
        '<p class="noir-sub">'
        "<span>Estimate the chance of another ICU stay in the same hospitalization after this discharge,</span>"
        "<span>with the reasons and a what-if for changes that could lower the risk.</span>"
        "</p>"
        '<div class="noir-stats">'
        f'<div class="noir-stat"><b data-count="{n_patients}" data-decimals="0">{n_patients}</b><span>adult ICU stays</span></div>'
        f'<div class="noir-stat"><b data-count="{auroc_text}" data-decimals="2">{auroc_text}</b><span>cross-validated AUROC</span></div>'
        f'<div class="noir-stat"><b data-count="{readmit_rate * 100:.1f}" data-decimals="1" data-suffix="%">{readmit_rate * 100:.1f}%</b><span>later ICU stay</span></div>'
        "</div>"
        '<p class="hand-note">demo cohort, not clinical '
        '<svg class="note-arrow" viewBox="0 0 36 16" width="36" height="16" aria-hidden="true">'
        '<path d="M2 8 H28 M22 3 L30 8 L22 13"/></svg></p>'
        "</div>"
    )


def identity_html(_patient_label: str = "") -> str:
    """Site name shown at the top of the page."""
    return (
        '<div class="noir-identity">'
        '<p class="site-name" style="margin:0;font-size:22px;font-weight:600;line-height:44px;white-space:nowrap;letter-spacing:-0.02em;">'
        '<span style="color:#C8F560;font-weight:700;">Pulse</span> ICU Readmission Predictor</p>'
        "</div>"
    )


def steps_html() -> str:
    """Three-step hint for the empty state of the Predict page."""
    return (
        '<div class="noir-steps">'
        '<div class="noir-step"><small>01</small><h4>Choose</h4>'
        "<p>Pick a sample stay in the rail, or switch to manual entry.</p></div>"
        '<div class="noir-step"><small>02</small><h4>Assess</h4>'
        "<p>Press Assess risk to run the model, SHAP and the counterfactual search.</p></div>"
        '<div class="noir-step"><small>03</small><h4>Read the why</h4>'
        "<p>The score always appears together with its reasons and a what-if.</p></div>"
        "</div>"
    )
