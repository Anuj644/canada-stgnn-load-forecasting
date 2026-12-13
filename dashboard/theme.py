"""Shared visual theme for the dashboard: "electric grid at night".

Deep-navy background with a faint circuit-grid texture, electric cyan as
the primary accent, amber for peaks and actuals, off-white text. Display
type is Space Grotesk, body Inter, numbers JetBrains Mono. One colour per
method is reused by every chart on every page; Plotly figures are styled
to sit on the same dark panels.
"""
from __future__ import annotations

from pathlib import Path

# Palette -----------------------------------------------------------------
BG = "#050d1a"            # page background, deep navy
PANEL = "#0a1828"         # card / chart panel
PANEL_2 = "#0d2036"       # raised panel
INK = "#e9f2f9"           # primary text, off-white
MUTED = "#9db4c8"         # secondary text
CYAN = "#22d3ee"          # electric cyan, primary accent
TEAL = "#2dd4bf"
TEAL_DARK = "#14b8a6"
AMBER = "#fbbf24"         # peaks / actual demand
ORANGE = "#fb923c"
RED = "#f87171"
GREEN = "#4ade80"
BLUE = "#60a5fa"
GREY = "#94a3b8"
LIGHT_GREY = "#b6c7d6"
NAVY = "#0b1e3a"

# One colour per method, reused by every chart on every page.
MODEL_COLORS = {
    "Our model": CYAN,
    "Forecast (v7 STGNN)": CYAN,
    "The published model": BLUE,
    "Our model without sharing": "#7dd3fc",
    "LSTM": "#a78bfa",
    "XGBoost (trees)": ORANGE,
    "Repeat yesterday": GREY,
    "Daily naive anchor": GREY,
    "Forecast (daily naive anchor)": GREY,
    "Actual demand": AMBER,
}

# Sequential scale for 3D demand/error surfaces: deep navy through teal
# and cyan to an amber peak, like load heating up on a night grid.
SURFACE_SCALE = [
    [0.0, "#0b1e3a"], [0.28, "#0e4d64"], [0.52, "#0d9488"],
    [0.78, "#22d3ee"], [1.0, "#fbbf24"],
]

_FONT_CSS = (Path(__file__).with_name("fonts.css").read_text()
             if Path(__file__).with_name("fonts.css").exists() else "")

CSS = "<style>" + _FONT_CSS + """

/* ---- page ground: deep navy, circuit grid, two soft glows ---- */
.stApp {
    background:
        radial-gradient(900px 480px at 12% -6%, rgba(34,211,238,0.13), transparent 60%),
        radial-gradient(820px 460px at 96% -4%, rgba(251,191,36,0.07), transparent 60%),
        linear-gradient(rgba(56,189,248,0.045) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56,189,248,0.045) 1px, transparent 1px),
        linear-gradient(180deg, #071222 0%, #050d1a 340px, #050d1a 100%);
    background-size: auto, auto, 44px 44px, 44px 44px, auto;
    color: #e9f2f9;
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2.1rem; padding-bottom: 3.2rem; max-width: 1320px;}
::selection {background: rgba(34,211,238,0.35);}
::-webkit-scrollbar {width: 10px; height: 10px;}
::-webkit-scrollbar-track {background: #071222;}
::-webkit-scrollbar-thumb {background: #16405c; border-radius: 6px;}
::-webkit-scrollbar-thumb:hover {background: #1d5a7d;}

/* ---- type hierarchy ---- */
h1, h2, h3, h4 {font-family: 'Space Grotesk', 'Inter', sans-serif; color: #f2f8fc;}
h1 {font-size: 2.3rem; font-weight: 700; letter-spacing: -0.01em;}
h2 {font-size: 1.6rem; font-weight: 650; margin-top: 1.7rem;}
h3 {font-size: 1.24rem; font-weight: 600; margin-top: 1.9rem; padding-left: 0.85rem;
    border-left: 4px solid #22d3ee; line-height: 1.35;}
p, li {font-size: 1rem; line-height: 1.62; color: #d7e5f0;}
a {color: #38e1f8;}
a:hover {color: #7dd3fc;}
[data-testid="stCaptionContainer"] p {color: #9db4c8; font-size: 0.87rem;}
hr {border: none; height: 1px; margin: 1.6rem 0;
    background: linear-gradient(90deg, transparent, rgba(34,211,238,0.55), transparent);}
.page-subtitle {color: #9db4c8; font-size: 1.04rem; margin: -0.4rem 0 1.4rem 0;}

/* ---- hero banner ---- */
@keyframes heroLine {0% {background-position: 0% 50%;} 100% {background-position: 200% 50%;}}
@keyframes fadeUp {from {opacity: 0; transform: translateY(16px);} to {opacity: 1; transform: none;}}
.hero {position: relative; overflow: hidden; border-radius: 18px;
       border: 1px solid rgba(94,234,212,0.22);
       background: linear-gradient(135deg, rgba(13,34,58,0.96), rgba(7,18,34,0.96) 62%);
       padding: 2.05rem 2.3rem 1.8rem 2.3rem; margin-bottom: 1.6rem;
       box-shadow: 0 22px 48px rgba(0,0,0,0.45);}
.hero::before {content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #22d3ee, #2dd4bf, #fbbf24, #22d3ee);
    background-size: 200% 100%; animation: heroLine 7s linear infinite;}
.hero::after {content: ""; position: absolute; right: -130px; top: -170px;
    width: 400px; height: 400px; border-radius: 50%; pointer-events: none;
    background: radial-gradient(circle, rgba(34,211,238,0.20), transparent 65%);}
.hero-kicker {font-family: 'JetBrains Mono', monospace; color: #2dd4bf;
    font-size: 0.76rem; font-weight: 700; letter-spacing: 0.22em;
    text-transform: uppercase; margin-bottom: 0.65rem;
    animation: fadeUp 0.7s ease both;}
.hero-title {font-family: 'Space Grotesk', sans-serif; color: #ffffff;
    font-size: 2.35rem; font-weight: 700; line-height: 1.16; letter-spacing: -0.01em;
    margin-bottom: 0.65rem; max-width: 900px; animation: fadeUp 0.7s 0.08s ease both;}
.hero-text {color: #b9cede; font-size: 1.03rem; line-height: 1.6; margin: 0;
    max-width: 880px; animation: fadeUp 0.7s 0.16s ease both;}
.hero-stats {display: flex; flex-wrap: wrap; gap: 2.4rem; margin-top: 1.45rem;
    padding-top: 1.15rem; border-top: 1px solid rgba(125,180,220,0.18);
    animation: fadeUp 0.7s 0.24s ease both;}
.hero-stat-value {font-family: 'JetBrains Mono', monospace; font-size: 1.5rem;
    font-weight: 700; color: #22d3ee; line-height: 1.15;}
.hero-stat:nth-child(even) .hero-stat-value {color: #fbbf24;}
.hero-stat-label {font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: #9db4c8; margin-top: 0.2rem;}

/* ---- KPI / metric cards ---- */
.kpi-row {display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
          gap: 1rem; margin-bottom: 1.35rem;}
.kpi, [data-testid="stMetric"] {position: relative; overflow: hidden;
    background: linear-gradient(160deg, rgba(21,44,72,0.88), rgba(9,22,39,0.94));
    border: 1px solid rgba(94,234,212,0.16); border-radius: 14px;
    padding: 1.05rem 1.2rem 0.95rem 1.2rem;
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;}
.kpi::before, [data-testid="stMetric"]::before {content: ""; position: absolute;
    top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #22d3ee, #2dd4bf);}
.kpi:hover, [data-testid="stMetric"]:hover {transform: translateY(-4px);
    border-color: rgba(34,211,238,0.55);
    box-shadow: 0 16px 36px rgba(0,0,0,0.5), 0 0 22px rgba(34,211,238,0.14);}
.kpi-label, [data-testid="stMetricLabel"] p {font-size: 0.73rem; font-weight: 600;
    letter-spacing: 0.11em; text-transform: uppercase; color: #9db4c8;
    margin-bottom: 0.35rem;}
.kpi-value, [data-testid="stMetricValue"] {font-family: 'JetBrains Mono', monospace;
    font-size: 1.48rem; font-weight: 700; color: #f2f8fc; line-height: 1.25;
    overflow-wrap: anywhere;}
[data-testid="stMetricValue"] > div {white-space: normal !important;
    overflow: visible !important; text-overflow: clip !important; line-height: 1.25;}
.kpi-sub {font-size: 0.82rem; color: #2dd4bf; margin-top: 0.4rem;}

/* ---- chart / table panels ---- */
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
    background: linear-gradient(165deg, rgba(16,36,60,0.92), rgba(8,20,37,0.96));
    border: 1px solid rgba(94,234,212,0.15); border-radius: 16px; padding: 0.55rem;
    box-shadow: 0 14px 34px rgba(0,0,0,0.38);
    transition: border-color 0.25s ease, box-shadow 0.25s ease;}
[data-testid="stPlotlyChart"]:hover, [data-testid="stDataFrame"]:hover {
    border-color: rgba(34,211,238,0.42);
    box-shadow: 0 18px 40px rgba(0,0,0,0.48), 0 0 26px rgba(34,211,238,0.10);}
[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(160deg, rgba(17,38,63,0.9), rgba(8,20,37,0.94));
    border: 1px solid rgba(94,234,212,0.18) !important; border-radius: 16px;
    padding: 0.4rem 0.6rem; box-shadow: 0 14px 34px rgba(0,0,0,0.38);}

/* ---- tabs as pills ---- */
.stTabs [data-baseweb="tab-list"] {gap: 0.55rem; border-bottom: none; margin-bottom: 0.9rem;}
.stTabs [data-baseweb="tab"] {background: rgba(13,32,54,0.85);
    border: 1px solid rgba(125,180,220,0.22); border-radius: 999px;
    padding: 0.42rem 1.1rem; color: #b9cede; font-weight: 550;
    transition: all 0.22s ease;}
.stTabs [data-baseweb="tab"]:hover {color: #ffffff; border-color: rgba(34,211,238,0.6);
    transform: translateY(-1px);}
.stTabs [aria-selected="true"] {color: #04121f !important; font-weight: 700;
    background: linear-gradient(90deg, #22d3ee, #2dd4bf); border-color: transparent;
    box-shadow: 0 6px 20px rgba(34,211,238,0.35);}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}

/* ---- controls ---- */
[data-baseweb="select"] > div, [data-baseweb="input"],
.stDateInput input, .stTextInput input, .stNumberInput input {
    background: #0a1a2e !important; border-color: rgba(125,180,220,0.30) !important;
    color: #e9f2f9 !important; border-radius: 10px !important;}
[data-baseweb="select"] > div:hover, .stDateInput input:hover {border-color: rgba(34,211,238,0.6) !important;}
label[data-testid="stWidgetLabel"] p {font-size: 0.8rem; font-weight: 600;
    letter-spacing: 0.07em; text-transform: uppercase; color: #9db4c8;}
.stButton > button, .stDownloadButton > button {border-radius: 10px; font-weight: 650;
    border: 1px solid rgba(125,180,220,0.35); background: #0d2036; color: #e9f2f9;
    transition: all 0.22s ease;}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: rgba(34,211,238,0.7); color: #ffffff; transform: translateY(-1px);}
.stButton > button[kind="primary"] {background: linear-gradient(90deg, #22d3ee, #2dd4bf);
    color: #04121f; border: none; box-shadow: 0 8px 24px rgba(34,211,238,0.32);}
.stButton > button[kind="primary"]:hover {box-shadow: 0 12px 30px rgba(34,211,238,0.48);
    color: #04121f;}
[data-testid="stExpander"] {background: rgba(10,24,40,0.85);
    border: 1px solid rgba(125,180,220,0.20); border-radius: 14px;}
[data-testid="stExpander"] summary:hover {color: #38e1f8;}
[data-testid="stAlert"] {border-radius: 14px; border-left: 5px solid #fbbf24;}
.control-bar {background: rgba(10,24,40,0.85); border: 1px solid rgba(94,234,212,0.18);
    border-radius: 16px; padding: 1rem 1.2rem 0.5rem 1.2rem; margin-bottom: 1.2rem;}

/* ---- sidebar ---- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #081426 0%, #050d1a 100%);
    border-right: 1px solid rgba(94,234,212,0.16);}
.sidebar-brand {font-family: 'Space Grotesk', sans-serif; font-weight: 700;
    font-size: 1.42rem; line-height: 1.22; color: #ffffff; margin-top: 0.4rem;}
.sidebar-brand .bolt {color: #fbbf24;}
.sidebar-brand .accent {color: #22d3ee;}
.sidebar-tag {font-family: 'JetBrains Mono', monospace; font-size: 0.68rem;
    letter-spacing: 0.2em; text-transform: uppercase; color: #2dd4bf; margin: 0.45rem 0 0.8rem 0;}
.sidebar-note {color: #9db4c8; font-size: 0.86rem; line-height: 1.55;}
[data-testid="stSidebarNav"] {padding-top: 0.4rem;}
[data-testid="stSidebarNav"] a {border-radius: 10px; margin: 0.14rem 0.3rem;
    padding: 0.5rem 0.8rem; transition: all 0.2s ease;}
[data-testid="stSidebarNav"] a:hover {background: rgba(34,211,238,0.10);
    transform: translateX(4px);}
[data-testid="stSidebarNav"] a[aria-current="page"] {
    background: linear-gradient(90deg, rgba(34,211,238,0.28), rgba(45,212,191,0.14));
    box-shadow: inset 3px 0 0 #22d3ee;}
.side-stats {display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; margin-top: 0.6rem;}
.side-stat {background: rgba(13,32,54,0.85); border: 1px solid rgba(94,234,212,0.16);
    border-radius: 12px; padding: 0.65rem 0.8rem; transition: all 0.22s ease;}
.side-stat:hover {border-color: rgba(34,211,238,0.55); transform: translateY(-2px);}
.side-stat-value {font-family: 'JetBrains Mono', monospace; font-weight: 700;
    font-size: 1.08rem; color: #22d3ee;}
.side-stat:nth-child(even) .side-stat-value {color: #fbbf24;}
.side-stat-label {font-size: 0.66rem; letter-spacing: 0.12em; text-transform: uppercase;
    color: #9db4c8; margin-top: 0.15rem;}
.sidebar-foot {color: #6e87a0; font-size: 0.74rem; line-height: 1.5; margin-top: 1rem;}

/* ---- footer ---- */
.page-footer {margin-top: 3rem; padding-top: 1.2rem; text-align: center;
    border-top: 1px solid rgba(125,180,220,0.16); color: #6e87a0; font-size: 0.82rem;}
.page-footer .bolt {color: #fbbf24;}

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
        plot_bgcolor="rgba(10,26,46,0.45)",
        font=dict(family="Inter, Helvetica, Arial, sans-serif", size=13,
                  color="#d7e5f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left",
                    x=0, font=dict(size=12.5, color="#d7e5f0")),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#0a1c30", bordercolor="rgba(34,211,238,0.6)",
                        font=dict(family="Inter, sans-serif", size=12.5,
                                  color="#e9f2f9")),
        title=dict(text=title, y=0.98, x=0.01,
                   font=dict(family="Space Grotesk, Inter, sans-serif",
                             size=17, color="#f2f8fc")) if title else None,
    )
    axis = dict(gridcolor="rgba(125,180,220,0.14)",
                zerolinecolor="rgba(125,180,220,0.30)",
                linecolor="rgba(125,180,220,0.30)",
                tickfont=dict(color="#9db4c8"),
                title_font=dict(color="#b9cede"))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    for trace in fig.data:
        colorbar = getattr(trace, "colorbar", None)
        if colorbar is not None and getattr(trace, "showscale", None) is not False:
            colorbar.update(tickfont=dict(color="#9db4c8"),
                            title_font=dict(color="#b9cede"),
                            outlinecolor="rgba(125,180,220,0.3)")
    return fig


def style_scene(fig, x_title: str, y_title: str, z_title: str):
    """Shared 3D scene styling: dark panes, cyan-tinted grid, fixed camera."""
    axis = dict(backgroundcolor="#081426",
                gridcolor="rgba(56,189,248,0.22)",
                zerolinecolor="rgba(56,189,248,0.4)",
                showbackground=True,
                tickfont=dict(color="#9db4c8", size=11),
                title_font=dict(color="#b9cede", size=13))
    fig.update_layout(scene=dict(
        xaxis=dict(title=x_title, **axis),
        yaxis=dict(title=y_title, **axis),
        zaxis=dict(title=z_title, **axis),
        bgcolor="rgba(0,0,0,0)",
        camera=dict(eye=dict(x=1.55, y=-1.55, z=0.95)),
        aspectmode="manual", aspectratio=dict(x=1.5, y=1.0, z=0.65),
    ), hovermode="closest")
    return fig
