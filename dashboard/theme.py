"""Shared visual theme for the dashboard.

One flat, classic energy-dashboard palette used on every page: deep navy,
teal accent, warm amber for actuals, muted grey for baselines. No gradients
or glossy effects; white cards, thin borders, readable type.
"""
from __future__ import annotations

NAVY = "#0f2a3d"
TEAL = "#0d9488"
TEAL_DARK = "#0b7268"
AMBER = "#d97706"
GREY = "#64748b"
LIGHT_GREY = "#94a3b8"
RED = "#b91c1c"
GREEN = "#15803d"
BLUE = "#1d6fb8"

# One colour per method, reused by every chart on every page.
MODEL_COLORS = {
    "Our model": TEAL,
    "Forecast (v7 STGNN)": TEAL,
    "The published model": BLUE,
    "Our model without sharing": "#7fb3d5",
    "LSTM": "#7c5cbf",
    "XGBoost (trees)": "#c26d3d",
    "Repeat yesterday": GREY,
    "Daily naive anchor": GREY,
    "Forecast (daily naive anchor)": GREY,
    "Actual demand": AMBER,
}

# Sequential scale for 3D demand/error surfaces (light to deep teal-navy).
SURFACE_SCALE = [
    [0.0, "#e6f2f0"], [0.25, "#9fd3cb"], [0.5, "#3aa79b"],
    [0.75, "#14666e"], [1.0, NAVY],
]

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px;}
h1 {font-weight: 700; letter-spacing: -0.02em; color: #0f2a3d;}
h2, h3 {color: #0f2a3d; letter-spacing: -0.01em;}
.page-subtitle {opacity: 0.72; font-size: 1.02rem; margin: -0.4rem 0 1.4rem 0;}
.hero {background: #0f2a3d; border-left: 6px solid #0d9488; border-radius: 6px;
       padding: 1.25rem 1.6rem 1.15rem 1.6rem; margin-bottom: 1.4rem;}
.hero-kicker {color: #7fd1c4; font-size: 0.78rem; font-weight: 600;
              letter-spacing: 0.09em; text-transform: uppercase; margin-bottom: 0.4rem;}
.hero-title {color: #ffffff; font-size: 1.65rem; font-weight: 700; line-height: 1.25;
             margin-bottom: 0.45rem;}
.hero-text {color: #cfdee8; font-size: 0.97rem; margin: 0; line-height: 1.5;}
[data-testid="stMetric"] {background: #ffffff; border: 1px solid #dbe5ec;
    border-left: 5px solid #0d9488; border-radius: 6px; padding: 0.8rem 1.05rem;}
[data-testid="stMetricLabel"] p {font-size: 0.82rem; color: #4a6276;}
[data-testid="stMetricValue"] {font-size: 1.5rem; color: #0f2a3d;}
[data-testid="stMetricValue"] > div {white-space: normal !important;
    overflow: visible !important; text-overflow: clip !important; line-height: 1.25;}
.kpi-row {display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
          gap: 0.9rem; margin-bottom: 1.2rem;}
.kpi {background: #ffffff; border: 1px solid #dbe5ec; border-left: 5px solid #0d9488;
      border-radius: 6px; padding: 0.8rem 1.05rem;}
.kpi-label {font-size: 0.82rem; color: #4a6276; margin-bottom: 0.25rem;}
.kpi-value {font-size: 1.32rem; font-weight: 650; color: #0f2a3d; line-height: 1.25;
            overflow-wrap: anywhere;}
.kpi-sub {font-size: 0.78rem; color: #0b7268; margin-top: 0.3rem;}
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
    background: #ffffff; border: 1px solid #dbe5ec; border-radius: 6px; padding: 0.35rem;}
.stTabs [data-baseweb="tab-list"] {gap: 0.4rem; border-bottom: 2px solid #dbe5ec;}
.stTabs [aria-selected="true"] {color: #0b7268; font-weight: 600;}
section[data-testid="stSidebar"] {background: #f4f8fa; border-right: 1px solid #dbe5ec;}
[data-testid="stSidebarNav"] {padding-top: 0.6rem;}
.sidebar-brand {font-weight: 700; font-size: 1.08rem; line-height: 1.3; color: #0f2a3d;}
.sidebar-note {opacity: 0.7; font-size: 0.82rem; line-height: 1.45;}
.control-bar {background: #f4f8fa; border: 1px solid #dbe5ec; border-radius: 6px;
              padding: 0.9rem 1.1rem 0.4rem 1.1rem; margin-bottom: 1.1rem;}
</style>
"""


def hero(st, kicker: str, title: str, text: str) -> None:
    """Flat navy page banner used at the top of every page."""
    st.markdown(
        f'<div class="hero"><div class="hero-kicker">{kicker}</div>'
        f'<div class="hero-title">{title}</div>'
        f'<p class="hero-text">{text}</p></div>',
        unsafe_allow_html=True)


def kpi_cards(st, cards) -> None:
    """Row of metric cards; cards are (label, value, sub) triples."""
    html = "".join(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div>'
        for label, value, sub in cards)
    st.markdown(f'<div class="kpi-row">{html}</div>', unsafe_allow_html=True)


def style_fig(fig, height: int = 460, title: str | None = None):
    """Apply the shared chart style: white ground, light grid, exact hover."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=55, r=25, t=105 if title else 45, b=50),
        font=dict(family="Helvetica, Arial, sans-serif", size=13, color=NAVY),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
        title=dict(text=title, font=dict(size=16, color=NAVY), y=0.98, x=0.01) if title else None,
    )
    fig.update_xaxes(gridcolor="#e6edf2", zerolinecolor="#dbe5ec")
    fig.update_yaxes(gridcolor="#e6edf2", zerolinecolor="#dbe5ec")
    return fig


def style_scene(fig, x_title: str, y_title: str, z_title: str):
    """Shared 3D scene styling: light panes, readable axes, fixed camera."""
    axis = dict(backgroundcolor="#f4f8fa", gridcolor="#cfdde7",
                zerolinecolor="#b9cdd9", showbackground=True)
    fig.update_layout(scene=dict(
        xaxis=dict(title=x_title, **axis),
        yaxis=dict(title=y_title, **axis),
        zaxis=dict(title=z_title, **axis),
        camera=dict(eye=dict(x=1.55, y=-1.55, z=0.95)),
        aspectmode="manual", aspectratio=dict(x=1.5, y=1.0, z=0.65),
    ), hovermode="closest")
    return fig
