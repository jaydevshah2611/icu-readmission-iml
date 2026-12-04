"""Landing-page motion. All of this CSS lives in motion_css(); the script is mount_motion()."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

# Shared by the SVG trace and the CSS leading dot. Box is 220 by 44.
_ECG_PATH = (
    "M0 22 H44 L51.3 22 L57.2 5.9 L64.5 38.1 L71.9 22 "
    "H110 L117.3 22 L123.2 10.3 L129.1 32.3 L134.9 22 H220"
)


def motion_css() -> str:
    """Every landing animation, in one sheet."""
    return f"""
/* ---- tokens ---- */
@property --risk-hue {{
  syntax: "<number>";
  inherits: true;
  initial-value: 82;
}}
:root {{ --risk-hue: 82; --ease-out: cubic-bezier(0.22, 1, 0.36, 1); }}

/* ---- drifting green and teal blobs ---- */
.stApp::before,
.stApp::after {{
  content: "";
  position: fixed;
  z-index: 0;
  pointer-events: none;
  border-radius: 50%;
  will-change: transform;
  filter: blur(36px);
  transition: background-color 1.5s ease;
}}
.stApp::before {{
  width: 340px; height: 340px; left: -90px; top: -110px;
  background-color: hsl(var(--risk-hue) 78% 60% / .22);
  -webkit-mask-image: radial-gradient(circle, #000 0%, transparent 70%);
  mask-image: radial-gradient(circle, #000 0%, transparent 70%);
  animation: pm-drift-a 26s ease-in-out infinite alternate, pm-beat 1.2s ease-in-out infinite;
}}
.stApp::after {{
  width: 280px; height: 280px; right: -70px; top: 16%;
  background-color: hsl(calc(var(--risk-hue) + 38) 62% 52% / .20);
  -webkit-mask-image: radial-gradient(circle, #000 0%, transparent 70%);
  mask-image: radial-gradient(circle, #000 0%, transparent 70%);
  animation: pm-drift-b 31s ease-in-out -11s infinite alternate;
}}
@keyframes pm-drift-a {{
  from {{ transform: translate3d(0, 0, 0) scale(1); }}
  to {{ transform: translate3d(72px, 46px, 0) scale(1.12); }}
}}
@keyframes pm-drift-b {{
  from {{ transform: translate3d(0, 0, 0) scale(1); }}
  to {{ transform: translate3d(-64px, 38px, 0) scale(1.08); }}
}}
@keyframes pm-beat {{
  0%, 16%, 36%, 100% {{ opacity: .55; }}
  8% {{ opacity: .8; }}
  26% {{ opacity: 1; }}
}}

/* ---- grain ---- */
.motion-grain {{
  position: fixed; inset: 0; z-index: 2;
  pointer-events: none; opacity: .05;
  background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='180' height='180'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='2' stitchTiles='stitch'/></filter><rect width='100%' height='100%' filter='url(%23n)' opacity='.85'/></svg>");
}}

/* ---- hero dot grid ---- */
.noir-hero {{ position: relative; }}
.noir-hero::before {{
  content: "";
  position: absolute; left: 50%; top: 0;
  width: min(760px, 100%); height: 460px;
  transform: translateX(-50%);
  background-image: radial-gradient(rgba(244,245,247,.55) 1px, transparent 1.2px);
  background-size: 18px 18px;
  opacity: .14;
  pointer-events: none; z-index: -1;
  -webkit-mask-image: radial-gradient(ellipse at center, #000 18%, transparent 72%);
  mask-image: radial-gradient(ellipse at center, #000 18%, transparent 72%);
}}

/* ---- ECG draw + leading dot ---- */
.ecg-inline {{ position: relative; width: 220px; height: 44px; margin: 0; overflow: visible; }}
.ecg-inline svg {{ width: 220px; height: 44px; display: block; }}
.ecg-inline .ecg-base {{
  fill: none; stroke: rgba(200,245,96,.28); stroke-width: 2.2; stroke-linecap: round;
}}
.ecg-inline .ecg-draw {{
  fill: none; stroke: #C8F560; stroke-width: 2.4; stroke-linecap: round;
  stroke-dasharray: 1; stroke-dashoffset: 1;
  filter: drop-shadow(0 0 4px rgba(200,245,96,.75));
  animation: pm-ecg 1.2s linear infinite;
}}
@keyframes pm-ecg {{
  0% {{ stroke-dashoffset: 1; }}
  36% {{ stroke-dashoffset: 0; }}
  100% {{ stroke-dashoffset: 0; }}
}}
.ecg-lead {{
  position: absolute; left: 0; top: 0; width: 7px; height: 7px; margin: -3.5px 0 0 -3.5px;
  border-radius: 50%; background: #C8F560;
  box-shadow: 0 0 8px 2px rgba(200,245,96,.9);
  offset-path: path("{_ECG_PATH}");
  offset-rotate: 0deg;
  animation: pm-lead 1.2s linear infinite;
  will-change: offset-distance, opacity;
}}
@keyframes pm-lead {{
  0% {{ offset-distance: 0%; opacity: 1; }}
  36% {{ offset-distance: 100%; opacity: 1; }}
  78% {{ offset-distance: 100%; opacity: 0; }}
  100% {{ offset-distance: 0%; opacity: 0; }}
}}

/* ---- lub-dub next to PULSE ---- */
.lub {{
  position: relative; display: inline-block;
  width: 8px; height: 8px; margin: 0 8px 2px 0;
  border-radius: 50%; background: #C8F560;
  box-shadow: 0 0 8px #C8F560;
  vertical-align: middle;
  animation: pm-lub 1.2s ease-in-out infinite;
  will-change: transform;
}}
.lub::after {{
  content: ""; position: absolute; inset: -3px; border-radius: 50%;
  border: 1px solid rgba(200,245,96,.7);
  animation: pm-ring 1.2s ease-out infinite;
}}
@keyframes pm-lub {{
  0%, 16%, 36%, 100% {{ transform: scale(1); }}
  8% {{ transform: scale(1.35); }}
  26% {{ transform: scale(1.6); }}
}}
@keyframes pm-ring {{
  0%, 16% {{ opacity: 0; transform: scale(.7); }}
  26% {{ opacity: .7; transform: scale(1); }}
  58% {{ opacity: 0; transform: scale(2.4); }}
  100% {{ opacity: 0; transform: scale(2.4); }}
}}

/* ---- load-in stagger ---- */
@keyframes pm-in {{
  from {{ opacity: 0; transform: translateY(20px); filter: blur(10px); }}
  to {{ opacity: 1; transform: none; filter: blur(0); }}
}}
.noir-tag,
.noir-h1 .line,
.noir-sub span,
.noir-stat,
.hand-note {{
  animation: pm-in .7s var(--ease-out) both;
}}
.noir-tag {{ animation-delay: 0s; }}
.noir-h1 .line:nth-child(1) {{ animation-delay: .12s; }}
.noir-h1 .line:nth-child(2) {{ animation-delay: .24s; }}
.noir-sub span:nth-child(1) {{ animation-delay: .36s; }}
.noir-sub span:nth-child(2) {{ animation-delay: .48s; }}
.noir-stat:nth-child(1) {{ animation-delay: .6s; }}
.noir-stat:nth-child(2) {{ animation-delay: .72s; }}
.noir-stat:nth-child(3) {{ animation-delay: .84s; }}
.hand-note {{ animation-delay: 1.05s; }}
.noir-h1 .line {{ display: block; }}

/* ---- shimmer + underline on "exactly why." ---- */
h1.noir-h1 b {{
  position: relative; display: inline-block;
  background-image: linear-gradient(100deg, #C8F560 0%, #C8F560 35%, #F4FFE4 50%, #C8F560 65%, #C8F560 100%);
  background-size: 220% 100%;
  -webkit-background-clip: text; background-clip: text;
  color: transparent; -webkit-text-fill-color: transparent;
  animation: pm-shimmer 3.6s linear infinite;
}}
h1.noir-h1 b::after {{
  content: ""; position: absolute; left: 0; right: 0; bottom: -3px; height: 2px;
  background: #C8F560; transform: scaleX(0); transform-origin: left;
  animation: pm-line .55s var(--ease-out) 1.05s forwards;
}}
@keyframes pm-shimmer {{ to {{ background-position: -220% 0; }} }}
@keyframes pm-line {{ to {{ transform: scaleX(1); }} }}

/* ---- stats ---- */
.noir-stat b {{ font-variant-numeric: tabular-nums; }}

/* ---- handwritten arrow ---- */
.note-arrow {{ display: inline-block; vertical-align: middle; margin-left: 4px; overflow: visible; }}
.note-arrow path {{
  fill: none; stroke: #C8F560; stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round;
  stroke-dasharray: 46; stroke-dashoffset: 46;
  animation: pm-arrow .55s ease .2s forwards;
}}
.hand-note .note-arrow {{ animation: pm-bob 1.8s ease-in-out 1.6s infinite; }}
@keyframes pm-arrow {{ to {{ stroke-dashoffset: 0; }} }}
@keyframes pm-bob {{
  0%, 100% {{ transform: translateX(0); }}
  50% {{ transform: translateX(4px); }}
}}

/* ---- nav pills: selected label stays dark on the lime fill ---- */
button[data-testid^="stBaseButton-pills"] {{
  transition: transform 250ms var(--ease-out), border-color 250ms var(--ease-out), box-shadow 250ms var(--ease-out), color 250ms;
}}
button[data-testid^="stBaseButton-pills"]:hover {{
  transform: translateY(-2px);
  border-color: #C8F560 !important;
  box-shadow: 0 8px 18px rgba(200,245,96,.22);
}}
button[data-testid="stBaseButton-pillsActive"],
[data-testid="stButtonGroup"] button[aria-checked="true"] {{
  background: #C8F560 !important;
  color: #0A0B0D !important;
  -webkit-text-fill-color: #0A0B0D !important;
}}
button[data-testid="stBaseButton-pillsActive"] *,
[data-testid="stButtonGroup"] button[aria-checked="true"] * {{
  background: transparent !important;
  color: #0A0B0D !important;
  -webkit-text-fill-color: #0A0B0D !important;
}}
.pill-slider, #pill-slider, .mouse-glow, #mouse-glow {{ display: none !important; }}

/* ---- home fits the screen; no page scroll ---- */
.stApp:has(.noir-hero),
.stApp:has(.noir-hero) [data-testid="stMain"],
.stApp:has(.noir-hero) section.main {{
  height: 100vh;
  max-height: 100vh;
  overflow: hidden !important;
}}
.stApp:has(.noir-hero) .block-container {{
  padding-top: .35rem;
  padding-bottom: 0;
}}
.stApp:has(.noir-hero) .noir-hero {{ padding-top: 6px; }}
.stApp:has(.noir-hero) h1.noir-h1 {{
  font-size: 46px !important;
  margin: 8px auto 8px !important;
}}
.stApp:has(.noir-hero) .noir-sub {{
  margin-bottom: 12px !important;
  font-size: 16px;
}}

/* ---- living field hooks ---- */
html.pulse-live .stApp {{ background: transparent !important; }}
html.pulse-live .stApp::before,
html.pulse-live .stApp::after {{ display: none !important; }}
html.pulse-live .lub {{
  animation: none !important;
  transform: scale(calc(1 + var(--beat, 0) * .6));
}}
html.pulse-live .ecg-draw,
html.pulse-live .ecg-lead {{ animation-duration: calc(60s / var(--bpm, 72)); }}
#pulse-intro {{
  position: fixed; inset: 0; z-index: 30;
  display: grid; place-items: center;
  background: #07080a; cursor: pointer;
  animation: pm-intro-out .4s ease 1s forwards;
}}
#pulse-intro svg {{ width: min(72vw, 680px); height: 48px; }}
#pulse-intro path {{
  fill: none; stroke: #C8F560; stroke-width: 2; stroke-linecap: round;
  stroke-dasharray: 260; stroke-dashoffset: 260;
  animation: pm-intro-draw .7s ease forwards;
}}
@keyframes pm-intro-draw {{ to {{ stroke-dashoffset: 0; }} }}
@keyframes pm-intro-out {{ to {{ opacity: 0; visibility: hidden; }} }}

/* ---- focus ---- */
button:focus-visible, a:focus-visible, input:focus-visible,
textarea:focus-visible, select:focus-visible,
[role="radio"]:focus-visible, [role="tab"]:focus-visible {{
  outline: 2px solid #C8F560; outline-offset: 3px;
}}

/* ---- small screens ---- */
@media (max-width: 768px) {{
  .stApp::after {{ display: none; }}
  .stApp::before {{ filter: blur(16px); width: 220px; height: 220px; }}
}}

/* ---- reduced motion: final states, no loops ---- */
@media (prefers-reduced-motion: reduce) {{
  .stApp::before, .stApp::after,
  .ecg-inline .ecg-draw, .ecg-lead, .lub, .lub::after,
  .noir-tag, .noir-h1 .line, .noir-sub span, .noir-stat, .hand-note,
  h1.noir-h1 b, h1.noir-h1 b::after, .note-arrow, .note-arrow path, .hand-note .note-arrow,
  button[data-testid^="stBaseButton-pills"] {{
    animation: none !important; transition: none !important;
  }}
  .ecg-inline .ecg-draw {{ stroke-dashoffset: 0; }}
  .ecg-lead {{ offset-distance: 100%; opacity: 1; }}
  .noir-tag, .noir-h1 .line, .noir-sub span, .noir-stat, .hand-note {{
    opacity: 1; transform: none; filter: none;
  }}
  h1.noir-h1 b::after, .note-arrow path {{ transform: none; stroke-dashoffset: 0; }}
  h1.noir-h1 b::after {{ transform: scaleX(1); }}
}}
"""


def motion_layer_html() -> str:
    """Fixed grain. Blobs are the app's own ::before and ::after."""
    return '<div class="motion-grain" aria-hidden="true"></div>'


def ecg_html() -> str:
    """Logo trace: the line draws, then a lime dot rides the leading edge."""
    return (
        '<div class="ecg-inline" aria-hidden="true">'
        '<svg viewBox="0 0 220 44">'
        f'<path class="ecg-base" d="{_ECG_PATH}"/>'
        f'<path class="ecg-draw" pathLength="1" d="{_ECG_PATH}"/>'
        "</svg>"
        '<span class="ecg-lead"></span>'
        "</div>"
    )


def risk_marker_html(probability: float, threshold: float) -> str:
    """Marker the script reads. Set --risk-hue from here.

    Low stays are green (82), moderate amber (42), high red (4).
    Call this from render_hero once you have the probability:

        st.markdown(risk_marker_html(prob, threshold), unsafe_allow_html=True)
    """
    if probability >= threshold:
        hue, bpm = 4, 108
    elif probability >= threshold * 0.6:
        hue, bpm = 42, 84
    else:
        hue, bpm = 82, 62
    return f'<div id="pulse-risk" data-hue="{hue}" data-bpm="{bpm}" hidden></div>'


_JS = """
<script>
(function () {
  let doc, win;
  try { doc = window.parent.document; win = window.parent; }
  catch (err) { return; }
  const reduce = win.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const coarse = win.matchMedia("(pointer: coarse)").matches;
  const app = doc.querySelector(".stApp");

  const frame = window.frameElement;
  if (frame) {
    frame.style.height = "0";
    frame.style.border = "0";
    const box = frame.parentElement;
    if (box) { box.style.height = "0"; box.style.margin = "0"; box.style.overflow = "hidden"; }
  }

  function syncHue() {
    const node = doc.getElementById("pulse-risk");
    const hue = node ? node.dataset.hue : "82";
    const bpm = node ? (node.dataset.bpm || "72") : "72";
    if (app) app.style.setProperty("--risk-hue", hue);
    doc.documentElement.style.setProperty("--risk-hue", hue);
    doc.documentElement.style.setProperty("--bpm", bpm);
    if (win.__pulse) win.__pulse.sync();
  }

  function easeOut(k) { return 1 - Math.pow(1 - k, 3); }

  function count(el) {
    if (el.dataset.done) return;
    el.dataset.done = "1";
    const end = parseFloat(el.dataset.count);
    const decimals = parseInt(el.dataset.decimals || "0", 10);
    const suffix = el.dataset.suffix || "";
    const finalText = end.toFixed(decimals) + suffix;
    if (reduce || Number.isNaN(end)) { el.textContent = finalText; return; }
    const t0 = performance.now();
    const step = (now) => {
      const k = Math.min((now - t0) / 1500, 1);
      el.textContent = (end * easeOut(k)).toFixed(decimals) + suffix;
      if (k < 1) requestAnimationFrame(step);
      else el.textContent = finalText;
    };
    el.textContent = (0).toFixed(decimals) + suffix;
    requestAnimationFrame(step);
  }

  function watchStats() {
    doc.querySelectorAll(".noir-stat b[data-count]").forEach((el) => {
      if (el.dataset.watched) return;
      el.dataset.watched = "1";
      if (reduce) { count(el); return; }
      const io = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) { count(entry.target); io.disconnect(); }
        });
      }, { threshold: 0.5 });
      io.observe(el);
    });
  }

  const stale = doc.getElementById("pill-slider");
  if (stale) stale.remove();
  const glow = doc.getElementById("mouse-glow");
  if (glow) glow.remove();

  if (!doc.documentElement.dataset.pulseMotion) {
    doc.documentElement.dataset.pulseMotion = "1";
    let queued = false;
    const mo = new MutationObserver(() => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => { queued = false; watchStats(); syncHue(); });
    });
    mo.observe(doc.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["data-hue"] });
  }
  watchStats();
  syncHue();
})();
</script>
"""

_ENGINE = (Path(__file__).resolve().parent / "motion" / "engine.js").read_text(encoding="utf-8")


def mount_motion() -> None:
    """Inject the sheet, the grain, and the small script."""
    st.markdown(f"<style>{motion_css()}</style>{motion_layer_html()}", unsafe_allow_html=True)
    components.html(_JS.replace("</script>", "\n" + _ENGINE + "\n</script>"), height=0, width=0)
