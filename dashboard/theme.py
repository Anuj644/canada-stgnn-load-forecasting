"""Shared visual theme for the dashboard: deep violet, magenta and cyan.

Deep-violet background with a faint circuit-grid texture, magenta as the
primary accent, cyan as the secondary accent, amber for peaks and
actuals, off-white text. Display type is Space Grotesk, body Inter,
numbers JetBrains Mono. One colour per method is reused by every chart
on every page; Plotly figures are styled to sit on the same dark panels.
"""
from __future__ import annotations

from pathlib import Path

# Palette -----------------------------------------------------------------
BG = "#160a2e"            # page background, deep violet
PANEL = "#221040"         # card / chart panel
PANEL_2 = "#2c1552"       # raised panel
INK = "#f4efff"           # primary text, off-white
MUTED = "#b3a1d9"         # secondary text
MAGENTA = "#f04fd8"       # primary accent; our model
CYAN = "#22d3ee"          # secondary accent; the published model
CYAN_DARK = "#0891b2"
AMBER = "#fbbf24"         # peaks / actual demand
ORANGE = "#fb923c"
RED = "#f87171"
GREEN = "#4ade80"
GREY = "#a79bc4"
LIGHT_GREY = "#c4b5e8"
VIOLET = "#2a1250"

# One colour per method, reused by every chart on every page.
MODEL_COLORS = {
    "Our model": MAGENTA,
    "Forecast (v7 STGNN)": MAGENTA,
    "The published model": CYAN,
    "Our model without sharing": "#67e8f9",
    "LSTM": "#a78bfa",
    "XGBoost (trees)": ORANGE,
    "Repeat yesterday": GREY,
    "Daily naive anchor": GREY,
    "Forecast (daily naive anchor)": GREY,
    "Actual demand": AMBER,
}

# Sequential scale for 3D demand/error surfaces: deep violet through
# purple and magenta to a cyan shoulder and a bright amber peak, like
# load heating up on a night grid.
SURFACE_SCALE = [
    [0.0, "#2a1250"], [0.30, "#6d28d9"], [0.55, "#c026d3"],
    [0.78, "#f04fd8"], [0.92, "#22d3ee"], [1.0, "#fef08a"],
]

_FONT_CSS = (Path(__file__).with_name("fonts.css").read_text()
             if Path(__file__).with_name("fonts.css").exists() else "")

CSS = "<style>" + _FONT_CSS + """

/* ---- page ground: deep violet, circuit grid, soft glows ----
   The animated 3D network canvas (background_script) sits fixed behind
   everything at z-index 0; the app ground is translucent so the moving
   nodes and lines show through, while panels stay near-opaque so text
   remains easy to read. Without JS the gradient alone is the fallback. */
#grid-bg {position: fixed; inset: 0; z-index: 0; pointer-events: none;}
.stApp {
    background:
        radial-gradient(900px 480px at 12% -6%, rgba(240,79,216,0.16), transparent 60%),
        radial-gradient(820px 520px at 92% 30%, rgba(34,211,238,0.10), transparent 60%),
        radial-gradient(820px 460px at 96% -4%, rgba(251,191,36,0.07), transparent 60%),
        linear-gradient(rgba(217,70,239,0.07) 1px, transparent 1px),
        linear-gradient(90deg, rgba(217,70,239,0.07) 1px, transparent 1px),
        linear-gradient(180deg, rgba(24,11,48,0.55) 0%, rgba(22,10,46,0.68) 340px,
                        rgba(22,10,46,0.74) 100%);
    background-size: auto, auto, auto, 44px 44px, 44px 44px, auto;
    color: #f4efff;
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
}
[data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
    position: relative; z-index: 1;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2.1rem; padding-bottom: 3.2rem; max-width: 1320px;}
::selection {background: rgba(240,79,216,0.35);}
::-webkit-scrollbar {width: 10px; height: 10px;}
::-webkit-scrollbar-track {background: #1a0b33;}
::-webkit-scrollbar-thumb {background: #4c1d95; border-radius: 6px;}
::-webkit-scrollbar-thumb:hover {background: #7c3aed;}

/* ---- type hierarchy ---- */
h1, h2, h3, h4 {font-family: 'Space Grotesk', 'Inter', sans-serif; color: #faf5ff;}
h1 {font-size: 2.3rem; font-weight: 700; letter-spacing: -0.01em;}
h2 {font-size: 1.6rem; font-weight: 650; margin-top: 1.7rem;}
h3 {font-size: 1.24rem; font-weight: 600; margin-top: 1.9rem; padding-left: 0.85rem;
    border-left: 4px solid #f04fd8; line-height: 1.35;}
p, li {font-size: 1rem; line-height: 1.62; color: #e6dcf7;}
a {color: #67e8f9;}
a:hover {color: #67e8f9;}
[data-testid="stCaptionContainer"] p {color: #b3a1d9; font-size: 0.87rem;}
hr {border: none; height: 1px; margin: 1.6rem 0;
    background: linear-gradient(90deg, transparent, rgba(240,79,216,0.55), transparent);}
.page-subtitle {color: #b3a1d9; font-size: 1.04rem; margin: -0.4rem 0 1.4rem 0;}

/* ---- hero banner ---- */
@keyframes heroLine {0% {background-position: 0% 50%;} 100% {background-position: 200% 50%;}}
@keyframes fadeUp {from {opacity: 0; transform: translateY(16px);} to {opacity: 1; transform: none;}}
.hero {position: relative; overflow: hidden; border-radius: 18px;
       border: 1px solid rgba(240,171,252,0.22);
       background: linear-gradient(135deg, rgba(40,18,78,0.88), rgba(24,11,48,0.90) 62%);
       padding: 2.05rem 2.3rem 1.8rem 2.3rem; margin-bottom: 1.6rem;
       box-shadow: 0 22px 48px rgba(0,0,0,0.45);}
.hero::before {content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #f04fd8, #22d3ee, #fbbf24, #f04fd8);
    background-size: 200% 100%; animation: heroLine 7s linear infinite;}
.hero::after {content: ""; position: absolute; right: -130px; top: -170px;
    width: 400px; height: 400px; border-radius: 50%; pointer-events: none;
    background: radial-gradient(circle, rgba(240,79,216,0.20), transparent 65%);}
.hero-kicker {font-family: 'JetBrains Mono', monospace; color: #22d3ee;
    font-size: 0.76rem; font-weight: 700; letter-spacing: 0.22em;
    text-transform: uppercase; margin-bottom: 0.65rem;
    animation: fadeUp 0.7s ease both;}
.hero-title {font-family: 'Space Grotesk', sans-serif; color: #ffffff;
    font-size: 2.35rem; font-weight: 700; line-height: 1.16; letter-spacing: -0.01em;
    margin-bottom: 0.65rem; max-width: 900px; animation: fadeUp 0.7s 0.08s ease both;}
.hero-text {color: #cdbcf0; font-size: 1.03rem; line-height: 1.6; margin: 0;
    max-width: 880px; animation: fadeUp 0.7s 0.16s ease both;}
.hero-stats {display: flex; flex-wrap: wrap; gap: 2.4rem; margin-top: 1.45rem;
    padding-top: 1.15rem; border-top: 1px solid rgba(196,165,253,0.18);
    animation: fadeUp 0.7s 0.24s ease both;}
.hero-stat-value {font-family: 'JetBrains Mono', monospace; font-size: 1.5rem;
    font-weight: 700; color: #f04fd8; line-height: 1.15;}
.hero-stat:nth-child(even) .hero-stat-value {color: #fbbf24;}
.hero-stat-label {font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: #b3a1d9; margin-top: 0.2rem;}

/* ---- KPI / metric cards ---- */
.kpi-row {display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
          gap: 1rem; margin-bottom: 1.35rem;}
.kpi, [data-testid="stMetric"] {position: relative; overflow: hidden;
    background: linear-gradient(160deg, rgba(52,24,96,0.88), rgba(30,14,58,0.94));
    border: 1px solid rgba(240,171,252,0.16); border-radius: 14px;
    padding: 1.05rem 1.2rem 0.95rem 1.2rem;
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;}
.kpi::before, [data-testid="stMetric"]::before {content: ""; position: absolute;
    top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #f04fd8, #22d3ee);}
.kpi:hover, [data-testid="stMetric"]:hover {transform: translateY(-4px);
    border-color: rgba(240,79,216,0.55);
    box-shadow: 0 16px 36px rgba(0,0,0,0.5), 0 0 22px rgba(240,79,216,0.14);}
.kpi-label, [data-testid="stMetricLabel"] p {font-size: 0.73rem; font-weight: 600;
    letter-spacing: 0.11em; text-transform: uppercase; color: #b3a1d9;
    margin-bottom: 0.35rem;}
.kpi-value, [data-testid="stMetricValue"] {font-family: 'JetBrains Mono', monospace;
    font-size: 1.48rem; font-weight: 700; color: #faf5ff; line-height: 1.25;
    overflow-wrap: anywhere;}
[data-testid="stMetricValue"] > div {white-space: normal !important;
    overflow: visible !important; text-overflow: clip !important; line-height: 1.25;}
.kpi-sub {font-size: 0.82rem; color: #22d3ee; margin-top: 0.4rem;}

/* ---- chart / table panels ---- */
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
    background: linear-gradient(165deg, rgba(44,20,84,0.92), rgba(26,12,52,0.96));
    border: 1px solid rgba(240,171,252,0.15); border-radius: 16px; padding: 0.55rem;
    box-shadow: 0 14px 34px rgba(0,0,0,0.38);
    transition: border-color 0.25s ease, box-shadow 0.25s ease;}
[data-testid="stPlotlyChart"]:hover, [data-testid="stDataFrame"]:hover {
    border-color: rgba(240,79,216,0.42);
    box-shadow: 0 18px 40px rgba(0,0,0,0.48), 0 0 26px rgba(240,79,216,0.10);}
[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(160deg, rgba(48,22,90,0.9), rgba(26,12,52,0.94));
    border: 1px solid rgba(240,171,252,0.18) !important; border-radius: 16px;
    padding: 0.4rem 0.6rem; box-shadow: 0 14px 34px rgba(0,0,0,0.38);}

/* ---- tabs as pills ---- */
.stTabs [data-baseweb="tab-list"] {gap: 0.55rem; border-bottom: none; margin-bottom: 0.9rem;}
.stTabs [data-baseweb="tab"] {background: rgba(38,18,74,0.85);
    border: 1px solid rgba(196,165,253,0.22); border-radius: 999px;
    padding: 0.42rem 1.1rem; color: #cdbcf0; font-weight: 550;
    transition: all 0.22s ease;}
.stTabs [data-baseweb="tab"]:hover {color: #ffffff; border-color: rgba(240,79,216,0.6);
    transform: translateY(-1px);}
.stTabs [aria-selected="true"] {color: #2b0a33 !important; font-weight: 700;
    background: linear-gradient(90deg, #f04fd8, #22d3ee); border-color: transparent;
    box-shadow: 0 6px 20px rgba(240,79,216,0.35);}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}

/* ---- controls ---- */
[data-baseweb="select"] > div, [data-baseweb="input"],
.stDateInput input, .stTextInput input, .stNumberInput input {
    background: #241145 !important; border-color: rgba(196,165,253,0.30) !important;
    color: #f4efff !important; border-radius: 10px !important;}
[data-baseweb="select"] > div:hover, .stDateInput input:hover {border-color: rgba(240,79,216,0.6) !important;}
label[data-testid="stWidgetLabel"] p {font-size: 0.8rem; font-weight: 600;
    letter-spacing: 0.07em; text-transform: uppercase; color: #b3a1d9;}
.stButton > button, .stDownloadButton > button {border-radius: 10px; font-weight: 650;
    border: 1px solid rgba(196,165,253,0.35); background: #2c1552; color: #f4efff;
    transition: all 0.22s ease;}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: rgba(240,79,216,0.7); color: #ffffff; transform: translateY(-1px);}
.stButton > button[kind="primary"] {background: linear-gradient(90deg, #f04fd8, #22d3ee);
    color: #2b0a33; border: none; box-shadow: 0 8px 24px rgba(240,79,216,0.32);}
.stButton > button[kind="primary"]:hover {box-shadow: 0 12px 30px rgba(240,79,216,0.48);
    color: #2b0a33;}
[data-testid="stExpander"] {background: rgba(32,15,62,0.85);
    border: 1px solid rgba(196,165,253,0.20); border-radius: 14px;}
[data-testid="stExpander"] summary:hover {color: #67e8f9;}
[data-testid="stAlert"] {border-radius: 14px; border-left: 5px solid #fbbf24;}
.control-bar {background: rgba(32,15,62,0.85); border: 1px solid rgba(240,171,252,0.18);
    border-radius: 16px; padding: 1rem 1.2rem 0.5rem 1.2rem; margin-bottom: 1.2rem;}

/* ---- sidebar ---- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(29,12,58,0.84) 0%, rgba(22,10,46,0.88) 100%);
    border-right: 1px solid rgba(240,171,252,0.16);}
.sidebar-brand {font-family: 'Space Grotesk', sans-serif; font-weight: 700;
    font-size: 1.42rem; line-height: 1.22; color: #ffffff; margin-top: 0.4rem;}
.sidebar-brand .bolt {color: #fbbf24;}
.sidebar-brand .accent {color: #f04fd8;}
.sidebar-tag {font-family: 'JetBrains Mono', monospace; font-size: 0.68rem;
    letter-spacing: 0.2em; text-transform: uppercase; color: #22d3ee; margin: 0.45rem 0 0.8rem 0;}
.sidebar-note {color: #b3a1d9; font-size: 0.86rem; line-height: 1.55;}
[data-testid="stSidebarNav"] {padding-top: 0.4rem;}
[data-testid="stSidebarNav"] a {border-radius: 10px; margin: 0.14rem 0.3rem;
    padding: 0.5rem 0.8rem; transition: all 0.2s ease;}
[data-testid="stSidebarNav"] a:hover {background: rgba(240,79,216,0.10);
    transform: translateX(4px);}
[data-testid="stSidebarNav"] a[aria-current="page"] {
    background: linear-gradient(90deg, rgba(240,79,216,0.28), rgba(34,211,238,0.14));
    box-shadow: inset 3px 0 0 #f04fd8;}
.side-stats {display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; margin-top: 0.6rem;}
.side-stat {background: rgba(38,18,74,0.85); border: 1px solid rgba(240,171,252,0.16);
    border-radius: 12px; padding: 0.65rem 0.8rem; transition: all 0.22s ease;}
.side-stat:hover {border-color: rgba(240,79,216,0.55); transform: translateY(-2px);}
.side-stat-value {font-family: 'JetBrains Mono', monospace; font-weight: 700;
    font-size: 1.08rem; color: #f04fd8;}
.side-stat:nth-child(even) .side-stat-value {color: #fbbf24;}
.side-stat-label {font-size: 0.66rem; letter-spacing: 0.12em; text-transform: uppercase;
    color: #b3a1d9; margin-top: 0.15rem;}
.sidebar-foot {color: #8f7cb8; font-size: 0.74rem; line-height: 1.5; margin-top: 1rem;}

/* ---- footer ---- */
.page-footer {margin-top: 3rem; padding-top: 1.2rem; text-align: center;
    border-top: 1px solid rgba(196,165,253,0.16); color: #8f7cb8; font-size: 0.82rem;}
.page-footer .bolt {color: #fbbf24;}

/* ---- plain-language helpers: concept flow, takeaway cards, notes ---- */
.flow {display: flex; align-items: stretch; gap: 0.7rem; flex-wrap: wrap;
       margin: 0.4rem 0 1.4rem 0;}
.flow-step {flex: 1 1 200px; text-align: center; border-radius: 16px;
    padding: 1.25rem 1.1rem 1.1rem 1.1rem;
    background: linear-gradient(160deg, rgba(52,24,96,0.92), rgba(30,14,58,0.96));
    border: 1px solid rgba(240,171,252,0.20);
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;}
.flow-step:hover {transform: translateY(-4px); border-color: rgba(240,79,216,0.6);
    box-shadow: 0 16px 36px rgba(0,0,0,0.5), 0 0 24px rgba(240,79,216,0.16);}
.flow-icon {width: 54px; height: 54px; margin: 0 auto 0.7rem auto; color: #f04fd8;}
.flow-step:nth-child(3) .flow-icon {color: #22d3ee;}
.flow-step:nth-child(5) .flow-icon {color: #fbbf24;}
.flow-icon svg {width: 100%; height: 100%;}
.flow-title {font-family: 'Space Grotesk', sans-serif; font-size: 1.16rem;
    font-weight: 700; color: #ffffff; margin-bottom: 0.35rem;}
.flow-text {font-size: 0.94rem; line-height: 1.5; color: #cdbcf0; margin: 0;}
.flow-arrow {align-self: center; font-size: 1.7rem; color: #22d3ee; font-weight: 700;}
.plain-note {border-left: 5px solid #fbbf24; border-radius: 0 14px 14px 0;
    background: rgba(251,191,36,0.08); padding: 0.95rem 1.2rem;
    font-size: 1.02rem; line-height: 1.55; color: #f3e9cf; margin: 1.1rem 0 1.4rem 0;}
.plain-note strong {color: #fbbf24;}
.takeaway-row {display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
    gap: 1rem; margin-bottom: 1.35rem;}
.takeaway {border-radius: 16px; padding: 1.2rem 1.3rem;
    background: linear-gradient(160deg, rgba(52,24,96,0.92), rgba(30,14,58,0.96));
    border: 1px solid rgba(240,171,252,0.20);
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;}
.takeaway:hover {transform: translateY(-4px); border-color: rgba(240,79,216,0.6);
    box-shadow: 0 16px 36px rgba(0,0,0,0.5), 0 0 24px rgba(240,79,216,0.16);}
.takeaway-title {font-family: 'Space Grotesk', sans-serif; font-size: 1.14rem;
    font-weight: 700; color: #ffffff; margin-bottom: 0.4rem;}
.takeaway-text {font-size: 0.97rem; line-height: 1.55; color: #cdbcf0; margin: 0;}
[data-testid="stImage"] {border-radius: 16px; overflow: hidden;
    border: 1px solid rgba(240,171,252,0.18);
    box-shadow: 0 14px 34px rgba(0,0,0,0.38);}
/* Architecture diagram: the source figure has a white background, so it
   sits on a dark violet panel and is inverted/hue-rotated into the
   theme (white ground becomes deep violet, dark text becomes light)
   without distorting any content. */
.st-key-arch-panel {background: linear-gradient(160deg, rgba(44,21,82,0.95),
        rgba(26,12,52,0.97));
    border: 1px solid rgba(240,171,252,0.30); border-radius: 18px;
    padding: 1.1rem 1.2rem 0.6rem 1.2rem; margin-bottom: 1.2rem;
    box-shadow: 0 16px 38px rgba(0,0,0,0.45), 0 0 26px rgba(240,79,216,0.10);}
.st-key-arch-panel [data-testid="stImage"] {border: none; box-shadow: none;
    border-radius: 12px; background: #1d0c3a;}
.st-key-arch-panel img {filter: invert(0.93) hue-rotate(192deg)
        saturate(1.25) brightness(1.06); border-radius: 12px;}

/* ---- scroll-down reveal (classes added by JS only; no JS = visible) ---- */
.reveal-init {opacity: 0; transform: translateY(28px);}
.reveal-in {opacity: 1; transform: none;
    transition: opacity 0.75s ease, transform 0.75s cubic-bezier(0.22, 0.61, 0.36, 1);}
@media (prefers-reduced-motion: reduce) {
    .reveal-init {opacity: 1; transform: none;}
    .hero::before, .hero-kicker, .hero-title, .hero-text, .hero-stats {animation: none;}
}
</style>
"""

_REVEAL_JS = """
<script>
(function () {
  var doc = window.parent.document;
  if (doc.__gridReveal) return;
  doc.__gridReveal = true;
  var sel = '.kpi, [data-testid="stMetric"], [data-testid="stPlotlyChart"],'
          + '[data-testid="stDataFrame"], [data-testid="stExpander"]';
  var io = new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      if (e.isIntersecting) {
        e.target.classList.add('reveal-in');
        io.unobserve(e.target);
      }
    });
  }, {threshold: 0.06, rootMargin: '0px 0px -30px 0px'});
  function scan() {
    doc.querySelectorAll(sel).forEach(function (el) {
      if (!el.__rv && el.offsetParent !== null) {
        el.__rv = true;
        el.classList.add('reveal-init');
        io.observe(el);
      }
    });
  }
  scan();
  setInterval(scan, 900);
})();
</script>
"""


def reveal_script(st) -> None:
    """Inject the scroll-down reveal observer (progressive enhancement).

    Elements start visible; the script tags below-fold cards/charts and
    fades them in as they enter the viewport. If the script cannot run,
    nothing is hidden.
    """
    import streamlit.components.v1 as components
    components.html(_REVEAL_JS, height=0)


_BACKGROUND_JS = """
<script>
(function () {
  var doc = window.parent.document;
  var win = window.parent;
  if (doc.__gridBg) return;
  doc.__gridBg = true;
  var canvas = doc.createElement('canvas');
  canvas.id = 'grid-bg';
  doc.body.insertBefore(canvas, doc.body.firstChild);
  var ctx = canvas.getContext('2d');
  var W = 0, H = 0, mx = 0, my = 0, tx = 0, ty = 0;
  function resize() {
    var dpr = Math.min(win.devicePixelRatio || 1, 1.5);
    W = win.innerWidth; H = win.innerHeight;
    canvas.width = W * dpr; canvas.height = H * dpr;
    canvas.style.width = W + 'px'; canvas.style.height = H + 'px';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  resize();
  win.addEventListener('resize', resize);
  win.addEventListener('mousemove', function (e) {
    tx = (e.clientX / Math.max(W, 1) - 0.5) * 2;
    ty = (e.clientY / Math.max(H, 1) - 0.5) * 2;
  }, {passive: true});
  // Nodes in a shallow 3D volume, like provinces on a night grid.
  var N = 120, nodes = [], edges = [], i, j;
  for (i = 0; i < N; i++) {
    nodes.push({x: (Math.random() * 2 - 1) * 1.65,
                y: (Math.random() * 2 - 1) * 1.05,
                z: (Math.random() * 2 - 1) * 0.85,
                kind: Math.random(),
                pulse: Math.random() * Math.PI * 2});
  }
  for (i = 0; i < N; i++) {
    var near = nodes.map(function (n, k) {
      var dx = n.x - nodes[i].x, dy = n.y - nodes[i].y, dz = n.z - nodes[i].z;
      return {k: k, d: dx * dx + dy * dy + dz * dz};
    }).sort(function (a, b) { return a.d - b.d; });
    for (j = 1; j <= 3; j++) {
      if (near[j].d < 0.42) edges.push([i, near[j].k]);
    }
  }
  var reduced = win.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var t0 = performance.now(), last = 0;
  function frame(now) {
    if (!reduced) requestAnimationFrame(frame);
    if (now - last < 33) return;           // ~30 fps is plenty here
    last = now;
    var t = (now - t0) / 1000;
    mx += (tx - mx) * 0.04; my += (ty - my) * 0.04;
    var ay = t * 0.10 + mx * 0.35;        // clear rotation + mouse parallax
    var ax = Math.sin(t * 0.16) * 0.18 + my * 0.22;
    var cy = Math.cos(ay), sy = Math.sin(ay);
    var cx = Math.cos(ax), sx = Math.sin(ax);
    var scale = Math.min(W, H * 1.7) * 0.60;
    var pts = nodes.map(function (n) {
      var x = n.x * cy - n.z * sy;
      var z = n.x * sy + n.z * cy;
      var y = n.y * cx - z * sx;
      z = n.y * sx + z * cx;
      var p = 2.6 / (2.6 + z);             // perspective
      return {sx: W / 2 + x * scale * p, sy: H / 2 + y * scale * p,
              p: p, kind: n.kind, pulse: n.pulse};
    });
    ctx.clearRect(0, 0, W, H);
    ctx.lineWidth = 1.7;
    edges.forEach(function (e) {
      var a = pts[e[0]], b = pts[e[1]];
      var alpha = 0.50 * Math.min(a.p, b.p);
      ctx.strokeStyle = 'rgba(240,171,252,' + alpha.toFixed(3) + ')';
      ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy);
      ctx.stroke();
    });
    pts.forEach(function (pt) {
      var glow = 0.75 + 0.35 * Math.sin(t * 2.2 + pt.pulse);
      var r = 4.4 * pt.p * glow;
      var colour = pt.kind < 0.55 ? '240,79,216'
                 : (pt.kind < 0.88 ? '34,211,238' : '251,191,36');
      ctx.fillStyle = 'rgba(' + colour + ',' + Math.min(1, 0.95 * pt.p).toFixed(3) + ')';
      ctx.beginPath(); ctx.arc(pt.sx, pt.sy, r, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = 'rgba(' + colour + ',' + (0.24 * pt.p).toFixed(3) + ')';
      ctx.beginPath(); ctx.arc(pt.sx, pt.sy, r * 3.6, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = 'rgba(255,255,255,' + (0.85 * pt.p).toFixed(3) + ')';
      ctx.beginPath(); ctx.arc(pt.sx, pt.sy, r * 0.38, 0, Math.PI * 2); ctx.fill();
    });
  }
  requestAnimationFrame(frame);
})();
</script>
"""


def background_script(st) -> None:
    """Animated 3D network background behind every page.

    A fixed, click-through canvas of bright glowing nodes and connecting
    lines (provinces and interties) rotating in 3D with mouse parallax,
    in magenta, cyan and amber. The page ground is translucent so the
    network is clearly visible around the near-opaque content panels. ``prefers-reduced-motion`` draws one static
    frame; without JS the CSS gradient remains.
    """
    import streamlit.components.v1 as components
    components.html(_BACKGROUND_JS, height=0)


# Inline SVG concept icons (stroke style, currentColor, no emoji).
_ICONS = {
    "clock": '<circle cx="24" cy="24" r="19"/><path d="M24 13v11l8 5"/>',
    "share": ('<circle cx="10" cy="24" r="5"/><circle cx="38" cy="10" r="5"/>'
              '<circle cx="38" cy="38" r="5"/><path d="M14 21l19-9M14 27l19 9"/>'),
    "curve": ('<path d="M5 40h38"/><path d="M7 36c6 0 7-16 13-16s7 10 12 8 7-14 11-14"/>'
              '<circle cx="43" cy="14" r="3"/>'),
    "map": ('<path d="M8 10l11-4 11 4 10-4v30l-10 4-11-4-11 4z"/>'
            '<path d="M19 6v30M30 10v30"/>'),
    "weather": ('<circle cx="17" cy="16" r="7"/><path d="M17 3v4M4 16h4M8 7l3 3'
                'M26 7l-3 3"/><path d="M14 40h22a7 7 0 0 0 0-14 10 10 0 0 0-19 2'
                ' 6 6 0 0 0-3 12z"/>'),
    "check": '<circle cx="24" cy="24" r="19"/><path d="M15 24l6 6 12-13"/>',
    "bolt": '<path d="M27 4L11 27h10l-3 17 17-24H24z"/>',
    "calendar": ('<rect x="7" y="10" width="34" height="31" rx="4"/>'
                 '<path d="M7 19h34M16 5v9M32 5v9"/>'),
}


def flow_steps(st, steps) -> None:
    """Concept flow: icon cards joined by arrows.

    ``steps`` is a list of (icon, title, one-sentence text).
    """
    parts = []
    for i, (icon, title, text) in enumerate(steps):
        if i:
            parts.append('<div class="flow-arrow">&#8594;</div>')
        svg = (f'<svg viewBox="0 0 48 48" fill="none" stroke="currentColor" '
               f'stroke-width="2.6" stroke-linecap="round" '
               f'stroke-linejoin="round">{_ICONS.get(icon, _ICONS["bolt"])}</svg>')
        parts.append(
            f'<div class="flow-step"><div class="flow-icon">{svg}</div>'
            f'<div class="flow-title">{title}</div>'
            f'<p class="flow-text">{text}</p></div>')
    st.markdown(f'<div class="flow">{"".join(parts)}</div>',
                unsafe_allow_html=True)


def takeaway_cards(st, cards) -> None:
    """Plain-language takeaway cards: (title, one-or-two-sentence text)."""
    html = "".join(
        f'<div class="takeaway"><div class="takeaway-title">{title}</div>'
        f'<p class="takeaway-text">{text}</p></div>'
        for title, text in cards)
    st.markdown(f'<div class="takeaway-row">{html}</div>',
                unsafe_allow_html=True)


def plain_note(st, html_text: str) -> None:
    """One highlighted plain-language note (honest caveat, key idea)."""
    st.markdown(f'<div class="plain-note">{html_text}</div>',
                unsafe_allow_html=True)


def hero(st, kicker: str, title: str, text: str, stats=None) -> None:
    """Page banner: kicker, big title, one-line purpose, optional stat strip.

    ``stats`` is a list of (value, label) pairs shown under a hairline.
    """
    strip = ""
    if stats:
        cells = "".join(
            f'<div class="hero-stat"><div class="hero-stat-value">{value}</div>'
            f'<div class="hero-stat-label">{label}</div></div>'
            for value, label in stats)
        strip = f'<div class="hero-stats">{cells}</div>'
    st.markdown(
        f'<div class="hero"><div class="hero-kicker">{kicker}</div>'
        f'<div class="hero-title">{title}</div>'
        f'<p class="hero-text">{text}</p>{strip}</div>',
        unsafe_allow_html=True)


def kpi_cards(st, cards) -> None:
    """Row of metric cards; cards are (label, value, sub) triples."""
    html = "".join(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div>'
        for label, value, sub in cards)
    st.markdown(f'<div class="kpi-row">{html}</div>', unsafe_allow_html=True)


def architecture_image(st, path, caption: str) -> None:
    """Architecture diagram on a dark violet panel (see .st-key-arch-panel).

    The published figure has a white background; the panel plus CSS
    invert/hue-rotate puts it in the theme without touching the file.
    """
    with st.container(key="arch-panel"):
        st.image(str(path), use_container_width=True)
        st.caption(caption)


def footer(st) -> None:
    """Shared page footer, rendered once after the active page."""
    st.markdown(
        '<div class="page-footer"><span class="bolt">&#9889;</span> '
        'Day-ahead electricity demand forecasting &middot; v7 intertie STGNN '
        '&middot; eight Canadian provinces &middot; decision support only, '
        'not grid control</div>',
        unsafe_allow_html=True)


def style_fig(fig, height: int = 460, title: str | None = None):
    """Apply the shared dark chart style: transparent ground over the
    panel, faint grid, exact hover, mono-free readable type."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=55, r=25, t=105 if title else 45, b=50),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(34,16,66,0.45)",
        font=dict(family="Inter, Helvetica, Arial, sans-serif", size=13,
                  color="#e6dcf7"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left",
                    x=0, font=dict(size=12.5, color="#e6dcf7")),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#26124a", bordercolor="rgba(240,79,216,0.6)",
                        font=dict(family="Inter, sans-serif", size=12.5,
                                  color="#f4efff")),
        title=dict(text=title, y=0.98, x=0.01,
                   font=dict(family="Space Grotesk, Inter, sans-serif",
                             size=17, color="#faf5ff")) if title else None,
    )
    axis = dict(gridcolor="rgba(196,165,253,0.14)",
                zerolinecolor="rgba(196,165,253,0.30)",
                linecolor="rgba(196,165,253,0.30)",
                tickfont=dict(color="#b3a1d9"),
                title_font=dict(color="#cdbcf0"))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    for trace in fig.data:
        colorbar = getattr(trace, "colorbar", None)
        if colorbar is not None and getattr(trace, "showscale", None) is not False:
            colorbar.update(tickfont=dict(color="#b3a1d9"),
                            title_font=dict(color="#cdbcf0"),
                            outlinecolor="rgba(196,165,253,0.3)")
    return fig


def style_scene(fig, x_title: str, y_title: str, z_title: str):
    """Shared 3D scene styling: dark panes, cyan-tinted grid, fixed camera."""
    axis = dict(backgroundcolor="#1d0c3a",
                gridcolor="rgba(217,70,239,0.22)",
                zerolinecolor="rgba(217,70,239,0.4)",
                showbackground=True,
                tickfont=dict(color="#b3a1d9", size=11),
                title_font=dict(color="#cdbcf0", size=13))
    fig.update_layout(scene=dict(
        xaxis=dict(title=x_title, **axis),
        yaxis=dict(title=y_title, **axis),
        zaxis=dict(title=z_title, **axis),
        bgcolor="rgba(0,0,0,0)",
        camera=dict(eye=dict(x=1.55, y=-1.55, z=0.95)),
        aspectmode="manual", aspectratio=dict(x=1.5, y=1.0, z=0.65),
    ), hovermode="closest")
    return fig
