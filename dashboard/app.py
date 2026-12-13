"""Seven-page daily-curve research dashboard; historical experiment code is separate."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from dashboard.styles import CSS


def main():
    st.set_page_config(page_title="Electricity demand forecasting", page_icon=":material/bolt:", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    from dashboard.coherent_pages import forecast_page, models_page, results_page, conclusion_page
    from dashboard.study_pages import datasets_page, methods_page, eda_page
    with st.sidebar:
        st.markdown('<div class="sidebar-brand">Day-ahead electricity '
                    'demand</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-note">Our v7 intertie STGNN '
                    'forecasts the next local day for eight Canadian '
                    'provinces, tested against simple baselines and the '
                    'published model on matched days.</div>',
                    unsafe_allow_html=True)
        st.divider()
    st.navigation([
        st.Page(forecast_page, title="Forecast", icon=":material/bolt:", default=True),
        st.Page(datasets_page, title="Datasets", icon=":material/database:"),
        st.Page(methods_page, title="Methods and Evaluation", icon=":material/description:"),
        st.Page(eda_page, title="EDA and Variable Study", icon=":material/query_stats:"),
        st.Page(models_page, title="Models", icon=":material/model_training:"),
        st.Page(results_page, title="Results", icon=":material/leaderboard:"),
        st.Page(conclusion_page, title="Conclusion", icon=":material/summarize:"),
    ]).run()


if __name__ == "__main__":
    main()
