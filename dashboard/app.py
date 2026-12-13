"""Seven-page daily-curve research dashboard; historical experiment code is separate."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from dashboard.styles import CSS
from dashboard.theme import footer, reveal_script


def main():
    st.set_page_config(page_title="Electricity demand forecasting", page_icon=":material/bolt:", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    reveal_script(st)
    from dashboard.coherent_pages import forecast_page, models_page, results_page, conclusion_page
    from dashboard.study_pages import datasets_page, methods_page, eda_page
    with st.sidebar:
        st.markdown('<div class="sidebar-brand"><span class="bolt">&#9889;</span> '
                    'Day-ahead<br>electricity <span class="accent">demand</span></div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="sidebar-tag">v7 intertie STGNN</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="sidebar-note">Forecasts the next local day '
                    'for eight Canadian provinces, sharing information across '
                    'the transmission interties. Tested against simple '
                    'baselines and the published model on matched days.</div>',
                    unsafe_allow_html=True)
    st.navigation([
        st.Page(forecast_page, title="Forecast", icon=":material/bolt:", default=True),
        st.Page(datasets_page, title="Datasets", icon=":material/database:"),
        st.Page(methods_page, title="Methods and Evaluation", icon=":material/description:"),
        st.Page(eda_page, title="EDA and Variable Study", icon=":material/query_stats:"),
        st.Page(models_page, title="Models", icon=":material/model_training:"),
        st.Page(results_page, title="Results", icon=":material/leaderboard:"),
        st.Page(conclusion_page, title="Conclusion", icon=":material/summarize:"),
    ]).run()
    with st.sidebar:
        st.markdown(
            '<div class="side-stats">'
            '<div class="side-stat"><div class="side-stat-value">8</div>'
            '<div class="side-stat-label">Provinces</div></div>'
            '<div class="side-stat"><div class="side-stat-value">24 h</div>'
            '<div class="side-stat-label">Horizon</div></div>'
            '<div class="side-stat"><div class="side-stat-value">23:00</div>'
            '<div class="side-stat-label">Local issue</div></div>'
            '<div class="side-stat"><div class="side-stat-value">175.45</div>'
            '<div class="side-stat-label">Canada MAE MW</div></div>'
            '</div>'
            '<div class="sidebar-foot">Canada MAE is Jul-Dec 2024; 2025 is '
            '227.70 MW. Decision support only, not grid control.</div>',
            unsafe_allow_html=True)
    footer(st)


if __name__ == "__main__":
    main()
