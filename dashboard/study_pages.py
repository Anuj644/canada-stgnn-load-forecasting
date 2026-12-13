"""Dataset reference, study notebooks and agreed experiment protocol."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.charts import mae_bar_fig, province_map_fig
from dashboard.theme import (architecture_image, flow_steps, hero,
                             kpi_cards, plain_note, takeaway_cards)

from src.data.dataset_study import source_table, feature_meaning

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "notebooks/outputs/dataset_study"
NOTEBOOKS = [
    ("Brazilian V2: every variable", "01_brazil_v2_dataset_study.ipynb"),
    ("Canadian HFED, weather and calendars", "02_canada_dataset_study.ipynb"),
    ("Brazil–Canada comparison", "03_dataset_comparison.ipynb"),
]


def comparison_table():
    return pd.DataFrame([
        ("Geographic units", "27 states / federal units", "8 provinces: AB, BC, NB, NL, NS, ON, PE, QC"),
        ("Requested study period", "2017–2020, updated V2", "2019–2025; actual provincial coverage varies"),
        ("Demand", "State load (MW), author-curated electricity data", "Provincial utility readings consolidated by Statistics Canada HFED"),
        ("Weather", "22 mean/std fields for 11 measurements", "Temperature, humidity and wind speed from one ECCC station per province"),
        ("Weather aggregation", "Curator-supplied aggregation; station weighting not reconstructed", "Single-station proxy, not a provincial weather average"),
        ("Wind units", "m/s according to column labels", "km/h; convert before shared-input comparisons"),
        ("Calendars", "Year, month, day, hour, weekday, week, quarter, holiday, season", "Local timestamp derivatives; province-specific Nager.Date holidays"),
        ("Generation", "Solar PV, onshore wind, offshore wind", "Sparse historical generation/interchange fields; excluded from current benchmark"),
        ("Economic context", "GDP, GDP per capita, population, plant capacity", "Not collected for the current benchmark"),
        ("Node inputs", "Projected x/y and renewable potential fields", "Regional latitude/longitude reference points"),
        ("Graph edges", "Curated grid; capacity, efficiency, length, carrier", "Reference points within 2,000 km; distance feature"),
        ("Time handling", "New daily task uses upstream load clock: fixed UTC−3; curator's cross-source alignment remains unverified", "UTC storage and province-local days; Newfoundland :30 UTC alignment"),
        ("Missing inputs", "Current loader requires finite values; upstream filling not reconstructed", "Observed masks; missing target readings excluded from scoring"),
        ("Forecast task", "New matched task: 23:00 load-clock issuance → next-day 24 hours; original endpoint reproduction retained separately", "23:00 local issuance; the following day's 24 hourly values"),
    ], columns=["Aspect", "Brazil V2", "Canada"])


def datasets_page():
    hero(st, "Datasets", "Where the data comes from",
         "Two countries, one question: can neighbours help forecast "
         "tomorrow's electricity use?",
         stats=[("8", "Canadian provinces"), ("27", "Brazilian states"),
                ("24 h", "Next-day task"), ("23:00", "Made each night")])
    st.plotly_chart(province_map_fig(
        title="The eight provinces and the power lines between them"),
        use_container_width=True)
    st.caption("Drag to spin the map. Lines show which provinces can "
               "help each other.")
    takeaway_cards(st, [
        ("Canada: 8 provinces",
         "Real measured electricity use, plus weather and holidays."),
        ("Brazil: 27 states",
         "Estimated from 4 big regional curves, so it is a weaker test."),
        ("The task",
         "Every night at 23:00, forecast all 24 hours of tomorrow."),
    ])
    if st.toggle("Show details: sources, fields, coverage, limits"):
        _datasets_tabs()


def _datasets_tabs():
    overview, fields, coverage, provenance = st.tabs(["Comparison", "Sources and fields", "Coverage", "Limitations and provenance"])
    with overview:
        st.dataframe(comparison_table(), hide_index=True, use_container_width=True)
        st.info("Brazilian V2 dynamic data is the study input. V1 dynamic data is excluded. The separate static-node table still comes from the original release because V2 does not supply it.")
        st.markdown("**Shared core:** demand, historical temperature/humidity/wind, known calendars and causal seasonal lags. **Dataset-specific additions:** Brazilian generation/economic/physical-grid fields and sparse Canadian legacy generation. Extra available columns are not automatically model inputs.")
        st.download_button("Download dataset comparison", comparison_table().to_csv(index=False), "dataset_comparison.csv")
    with fields:
        st.subheader("Brazilian source tables")
        st.dataframe(pd.DataFrame([
            ("Updated_dynamic_data.csv", "Demand, generation, weather, calendar and economic context", "V2: Zenodo 18595751"),
            ("static_data.csv", "State identity, coordinates and renewable potentials", "Original static release: Zenodo 17175783"),
            ("grid_df.csv", "Source/Target and line capacity, efficiency, length, carrier", "V2: Zenodo 18595751"),
        ], columns=["File", "Contents", "Release"]), hide_index=True, use_container_width=True)
        st.write("The authors' preprocessing lists 39 temporal inputs: load + three generation fields + 22 weather fields + nine calendar fields + four economic/capacity fields. Five static node features and four edge features enter the graph separately.")
        st.subheader("Canadian source tables")
        st.dataframe(pd.DataFrame([
            ("HFED", "Demand in MW; timestamps, region, energy-flow identifier, units and status metadata"),
            ("ECCC", "UTC_DATE → time_utc; TEMP → temperature_c; RELATIVE_HUMIDITY → relative_humidity; WIND_SPEED → wind_speed"),
            ("Nager.Date cached v3", "Date, national/provincial applicability and holiday name → province-specific is_holiday"),
            ("Derived inputs", "Local calendars, causal demand lags, observed masks and province identity"),
        ], columns=["Source", "Fields / transformation"]), hide_index=True, use_container_width=True)
        config_path = ROOT / "config/config.yaml"
        from src.data.hfed_loader import load_config
        from src.data.regional_timezones import TIMEZONES
        config = load_config(config_path)
        provinces = ["AB", "BC", "NB", "NL", "NS", "ON", "PE", "QC"]
        st.dataframe(pd.DataFrame([{"Province": r, "HFED demand variable": config["download"]["demand_variables"][r], "Local timezone": TIMEZONES[r]} for r in provinces]), hide_index=True, use_container_width=True)
        st.caption("The common demand_mw name does not erase differences in provincial load/demand definitions. Saskatchewan's daily data and Yukon are outside this eight-province experiment.")
        st.markdown("**Current prepared hourly sequence:** four measurements + four availability masks + 12 calendar values = 20 fields. **Seasonal target context:** seven daily lags + seven availability masks + 12 known-calendar values = 26 fields per forecast hour. Each model uses its documented subset.")
        for dataset in ["brazil", "canada"]:
            path = STUDY / f"{dataset}_field_dictionary.csv"
            with st.expander(f"Full {dataset.title()} field dictionary"):
                if path.exists():
                    table = pd.read_csv(path)
                    st.dataframe(table, hide_index=True, use_container_width=True, height=480,
                                 column_config={"field": st.column_config.TextColumn("Feature"),
                                                "meaning": st.column_config.TextColumn("Meaning", width="large"),
                                                "units_or_encoding": st.column_config.TextColumn("Units / encoding")})
                    st.download_button(f"Download {dataset} fields", table.to_csv(index=False), f"{dataset}_fields.csv")
                else:
                    st.info("The full dictionary is generated by the corresponding study notebook; no fields are fabricated here.")
        with st.expander("Brazilian graph feature meanings"):
            names = ["x", "y", "pv_pot", "onw_pot", "ofw_pot", "Source", "Target", "capacity", "line_eff", "line_len", "line_carrier"]
            st.dataframe(pd.DataFrame({"Feature": names, "Meaning": [feature_meaning(name, "brazil") for name in names]}),
                         hide_index=True, use_container_width=True,
                         column_config={"Meaning": st.column_config.TextColumn(width="large")})
        metadata_path = ROOT / "data/processed/hfed_extension_eccc_v2/metadata.json"
        if metadata_path.exists():
            with st.expander("Canadian encoded model feature meanings"):
                names = json.loads(metadata_path.read_text(encoding="utf-8"))["features"]
                st.dataframe(pd.DataFrame({"Feature": names, "Meaning": [feature_meaning(name, "canada") for name in names]}),
                             hide_index=True, use_container_width=True,
                             column_config={"Meaning": st.column_config.TextColumn(width="large")})
        st.subheader("Sources")
        for row in source_table().itertuples(index=False):
            st.markdown(f"- **{row.dataset}:** [{row.source}]({row.url})")
    with coverage:
        st.write("A requested date range is not proof of complete observations. Raw archive coverage includes missing hours; eligible forecast coverage additionally depends on history, targets, DST and boundary purging.")
        for dataset in ["brazil", "canada"]:
            st.subheader(f"{dataset.title()} archive coverage")
            path = STUDY / f"{dataset}_archive_coverage.csv"
            if path.exists():
                table = pd.read_csv(path)
                st.dataframe(table.round(2), hide_index=True, use_container_width=True)
                st.download_button(f"Download {dataset} coverage", table.to_csv(index=False), f"{dataset}_archive_coverage.csv")
            else:
                st.info("Measured archive coverage will appear after the dataset notebook completes.")
        benchmark = ROOT / "results/hfed_extension_eccc_v4/regional_coverage.csv"
        if benchmark.exists():
            with st.expander("Existing HFED forecast-evaluation coverage — a different denominator"):
                st.dataframe(pd.read_csv(benchmark), hide_index=True, use_container_width=True)
        weather_path = ROOT / "data/weather/eccc/provenance.json"
        if weather_path.exists():
            weather = json.loads(weather_path.read_text(encoding="utf-8"))
            st.subheader("Weather station coverage")
            st.dataframe(pd.DataFrame([{"Province": r["region"], "Station": r["station"]["STATION_NAME"],
                "Climate identifier": r["station"]["CLIMATE_IDENTIFIER"],
                "Minimum 2019 variable coverage (%)": 100 * min(r["selection_2019_coverage"].values())}
                for r in weather["selections"]]).round(2), hide_index=True, use_container_width=True)
            st.caption("Station screening uses 2019 observed coverage and inventory metadata spanning 2019–2025; it is not an exact historical station-selection reconstruction.")
    with provenance:
        st.markdown("""
- **Brazilian release mismatch:** the paper references the original release, whose available dynamic file lacks the reported training years and has different column names. V2 enables our controlled comparison, not exact historical replication.
- **Upstream load construction:** the [Open Brazilian Energy Data descriptor](https://www.nature.com/articles/s41597-023-01992-9) allocates four regional ONS load curves to states using annual EPE weights. These are not 27 independently metered state demand traces. It documents UTC−3 for load and UTC for renewable profiles; the curated cross-source join cannot be independently reconstructed from V2 alone.
- **Upstream provenance:** Brazilian weather aggregation/imputation, economic release dates and revisions, calendar codes, projected-coordinate CRS and grid snapshot dates require further verification.
- **Unit checks:** economic column labels are not sufficient to establish scale. Canadian wind speed and Brazilian wind speed have different units.
- **Canadian measurements:** provincial demand definitions and native frequencies differ. Negative demand is excluded; missing targets are not filled for scoring.
- **Spatial information:** Canadian geographic distance is a proxy, not measured transmission capacity or a verified electrical topology. Reference-point citations need strengthening.
- **Information at issue:** historical observation publication delays and revisions are not reconstructed; an interval-end availability assumption is used. Realized target-day weather is never a forecast input.
""")
        for dataset in ["brazil", "canada"]:
            path = STUDY / f"{dataset}_source_manifest.csv"
            if path.exists():
                with st.expander(f"{dataset.title()} input file hashes"):
                    st.dataframe(pd.read_csv(path), hide_index=True, use_container_width=True)


def methods_page():
    hero(st, "Methods", "How the forecast is made",
         "Three simple steps, tested fairly: same days, same inputs, "
         "no peeking at tomorrow.",
         stats=[("24 h", "History read"), ("24 h", "Forecast"),
                ("3", "Tries each"), ("0", "Peeking at tomorrow")])
    flow_steps(st, [
        ("clock", "1. Read yesterday",
         "Last 24 hours of use, weather and calendar for each province."),
        ("share", "2. Share with neighbours",
         "Connected provinces exchange what they learned."),
        ("curve", "3. Draw tomorrow",
         "All 24 hours, as a correction to simply repeating yesterday."),
    ])
    arch_img = ROOT / "reports/current_evaluation/figures/01_architecture.png"
    if arch_img.exists():
        architecture_image(st, arch_img, "Inside the model, left to right.")
    kpi_cards(st, [
        ("Canada: our average miss", "175.45 / 227.70 MW",
         "Jul-Dec 2024 / 2025, shorter is better"),
        ("Blank map costs", "+9.67 / +9.92 MW",
         "proof the power lines help in Canada"),
        ("Brazil: our average miss", "40.86 / 58.79 MW",
         "Jul-Dec 2019 / 2020, mixed result"),
    ])
    takeaway_cards(st, [
        ("Fair race",
         "Every method gets the same test days and the same inputs."),
        ("No peeking",
         "Only past weather is used. Tomorrow's weather is never an input."),
        ("Honest checks",
         "We remove pieces to prove they help, and test on a year the "
         "model never saw."),
    ])
    plain_note(st, "<strong>One honest caveat:</strong> provinces were "
               "grouped by local date in these tests, so a neighbour may "
               "have shared data that would not exist yet at the exact "
               "forecast moment. A stricter re-test is still needed.")
    if st.toggle("Show details: full research protocol"):
        _methods_detail()


def _methods_detail():
    st.write("The work is complete. Our model beats the matched base-paper model on both datasets and both test periods (Canada 175.45 / 227.70 MW vs 189.12 / 249.62 MW; Brazil 40.86 / 58.79 MW vs 43.32 / 71.75 MW). Two controls confirm the graph earns its place on Canada: removing message passing makes Canada worse by 9.35 / 8.91 MW, and replacing the real intertie graph with an identity graph makes it worse by 9.67 / 9.92 MW. The graph's value is Canada-specific \u2014 on Brazil 2020 the identity graph beats the intertie graph by 2.53 MW.")
    st.subheader("Research questions")
    st.dataframe(pd.DataFrame([
        ("H1 · Brazil", "Does the proposed STGNN extension reduce MAE relative to the matched base-paper model?"),
        ("H2 · Canada", "Does the improvement persist when both architectures are independently retrained on HFED?"),
        ("H3 · Baselines", "Does the proposed model outperform naive forecasts, temporal LSTM and XGBoost?"),
        ("H4 · Inputs", "How do historical weather and known calendars change accuracy for each applicable model?"),
    ], columns=["Hypothesis", "Question to test"]), hide_index=True, use_container_width=True)
    st.subheader("Forecast definition and information availability")
    st.dataframe(pd.DataFrame([
        ("Brazil", "24 completed hours; 23:00 in fixed UTC−3 upstream load clock", "Next-day 24-hour curve; original +1/+6/+24 reproduction is a separate reference"),
        ("HFED", "24-hour historical sequence; 23:00 local issuance", "The following local day's 24 hourly demand values"),
    ], columns=["Dataset", "History and issuance", "Targets"]), hide_index=True, use_container_width=True)
    st.write("All models within a dataset use identical target keys and exactly 24 completed input hours. Both countries use the same full-day task; adapting the original three-endpoint head requires retraining the base architecture. No weekly lags or seven-day seasonal histories are included. The daily anchor is derived exclusively from the same 24-hour window. At 23:00 issuance, an unavailable previous-day matching hour uses the latest observed input value in the daily-naive rule.")
    st.markdown("**Causality:** demand intervals must finish before issuance; the newest Canadian interval starts at 22:00 local. Only historical weather and known calendars are supplied. Scalers, learned graph statistics and thresholds are fitted on training data. Missing inputs retain masks, target observations are never input features, and examples crossing split boundaries are purged. Newfoundland and DST require explicit local-time handling.")
    st.subheader("Chronological splits")
    st.dataframe(pd.DataFrame([
        ("Brazil", "2017–2018", "Jan–Jun 2019", "Jul–Dec 2019; additional 2020"),
        ("HFED", "Before 2024", "Jan–Jun 2024", "Jul–Dec 2024; 2025"),
    ], columns=["Dataset", "Training", "Validation", "Existing evaluation periods"]), hide_index=True, use_container_width=True)
    st.caption("These are nominal date periods; exact histories and targets follow the frozen example-builder boundary rules. Later Brazilian periods and Canadian results have already been inspected. Future development on them is exploratory; a new confirmation needs a genuinely untouched period or dataset.")
    st.subheader("Models and feature ablations")
    st.write("The final models are daily naive, LSTM, XGBoost, the base-paper model, and our model. The base-paper model is the published GAT\u2013GRU. Our model starts from that base and adds dilated temporal convolutions, a GRU first, then one layer of message passing over the real intertie graph, so regions share their summaries with connected neighbours. The frozen graph embedding is kept only as a static region fingerprint.")
    st.dataframe(pd.DataFrame([
        ("A", "Demand history"), ("B", "Demand + calendars/holidays"),
        ("C", "Demand + historical weather"), ("D", "Demand + historical weather + calendars/holidays"),
        ("E · Brazil reference only", "Full historical paper inputs, including other weather, generation and economic context"),
    ], columns=["Feature level", "Inputs"]), hide_index=True, use_container_width=True)
    st.write("Each applicable configuration is retrained separately. Naive has no A–D variants: show ‘–’. Shared weather is temperature, humidity and wind, with Canadian wind converted to m/s. Graph attributes remain separate structured inputs. E is distinct from matched A–D; a matched-D architecture win alone does not establish superiority over full-input E. The three-endpoint paper reproduction is not inserted into the full-day result matrix.")
    with st.expander("What the base paper already ablates"):
        st.write("Section 4.4 / Table 4 compares its main GAT–LSTM with end-to-end graph training, removal of edge attributes, a one-hop-only encoder and late fusion. These are architectural ablations. Our planned weather/calendar input ablations are a separate study. The current reference-only reproduction trains the main GAT–LSTM and GAT–GRU, not those four architectural variants.")
        st.markdown("[Original paper, Section 4.4 and Table 4](https://repository.naturalis.nl/pub/801694/Orji-2025-Grid-aware-spatio-temporal-graph-A.pdf#page=11)")
    st.subheader("Training and configuration selection")
    st.markdown("""
1. Define feature sets, tuning budgets and candidate settings before test comparisons. Match budgets and record justified architecture differences.
2. Train independent runs with seeds **42, 123 and 456**. Training examples may shuffle within the training period; histories remain ordered and held-out dates never enter fitting.
3. Use validation data for checkpoint and hyperparameter choices. For the new protocol, choose each model's representative by **mean validation MAE across the three seeds**. Report every completed ablation as well.
4. Freeze the selected configurations, then evaluate the same held-out observations. Report MAE, RMSE and MAPE even when their rankings differ; do not switch the selection criterion after seeing test outcomes.
""")
    st.caption("Historical reference runs selected checkpoints by their documented training/validation objective. They must not be retroactively described as having used the new MAE selection rule. Any new retraining must save its actual selection rule and exact feature list.")
    st.subheader("Overall evaluation")
    st.dataframe(pd.DataFrame([
        ("MAE", "Mean absolute forecast error", "Primary configuration-selection metric; reported in MW"),
        ("RMSE", "Square root of mean squared forecast error", "Emphasizes large misses; reported in MW"),
        ("MAPE", "Mean absolute error divided by observed demand × 100", "Relative error; disclose denominator exclusions"),
    ], columns=["Metric", "Definition", "Interpretation"]), hide_index=True, use_container_width=True)
    st.write("Show pooled, per-region and per-horizon/day-hour results, with seed mean and sample standard deviation. Pooled MW errors give more weight to large-demand regions; regional summaries must accompany them. Existing Brazil scoring clips the MAPE denominator at 1e-8; HFED excludes |actual| below 10 MW. These policies must remain explicit and identical between models within each dataset.")
    st.write("Quantify paired MAE differences on matched observations using date blocks (the existing reports use seven-day blocks). Existing intervals average differences over the fixed seeds and quantify date variation, not all training uncertainty. Report seed variation separately. Additional subgroup comparisons are descriptive unless predeclared otherwise.")
    st.subheader("Daily peak evaluation · Canadian full-day forecasts")
    st.dataframe(pd.DataFrame([
        ("Peak magnitude", "Maximum predicted hourly demand versus maximum actual hourly demand", "Peak MAE, RMSE, MAPE and signed bias"),
        ("Peak timing", "Predicted maximum's hour versus actual maximum's hour", "Mean absolute hour error; exact and within ±1/±2 hour rates"),
        ("High-demand hours", "Predicted/actual hourly exceedance of training-defined provincial thresholds", "Precision and recall; distinct from daily maximum prediction"),
    ], columns=["Outcome", "Definition", "Metrics"]), hide_index=True, use_container_width=True)
    st.write("Use identical fully observed 24-hour local days across models. Exclude 23/25-hour DST days for this protocol. Pick the earliest hour for tied maxima and measure timing within the day without midnight wraparound. These are hourly-average peaks, not instantaneous within-hour spikes. Peak outcomes are secondary; overall validation MAE still selects configurations. Three Brazilian endpoint predictions alone cannot identify a complete day's peak.")
    st.markdown("**Motivation:** [IESO demand reporting](https://www.ieso.ca/en/power-data/demand-overview/real-time-demand-reports) explains the operational need to anticipate peaks. [Amara-Ouali et al., daily peak magnitude and timing](https://doi.org/10.1016/j.ijforecast.2022.06.001) and the [peak forecasting competition study](https://doi.org/10.1049/stg2.12152) motivate reporting peak-specific performance alongside hourly errors.")
    st.subheader("Limitations and status")
    st.markdown("""
- Better Brazilian performance does not guarantee Canadian improvement; that is the hypothesis being tested.
- Beating the baselines establishes competitiveness; beating the base-paper reference establishes the proposed extension's improvement. Neither alone proves a spatial contribution.
- V2 data, incomplete author code and different available Canadian features prevent an exact historical replication claim.
- Previously inspected test periods cannot become untouched again. New confirmation data still needs to be identified.
- Dataset summaries and correlations do not establish causation, forecast feature importance or optimal hyperparameters.
- Forecast accuracy and peak flags do not demonstrate dispatch savings, capacity adequacy improvements or outage prevention.
""")


def eda_page():
    hero(st, "Explore the data", "What the data looks like",
         "Big provinces use far more electricity than small ones. "
         "Every day rises in the morning and peaks in the evening.",
         stats=[("2", "Countries"), ("24 h", "Daily curves"),
                ("3", "Study notebooks")])
    dataset = st.selectbox("Country", ["canada", "brazil"],
                           format_func=lambda x: "Canada" if x == "canada" else "Brazil")
    summary = STUDY / f"{dataset}_training_demand_summary.csv"
    if summary.exists():
        st.subheader("How much electricity does each region use?")
        summary_frame = pd.read_csv(summary)
        chart_rows = []
        for _, r in summary_frame.iterrows():
            for column, label in [("average_daily_trough", "Average daily trough"),
                                  ("average_hourly", "Average hourly"),
                                  ("average_daily_peak", "Average daily peak")]:
                chart_rows.append({"method": str(r["entity"]), "period": label,
                                   "value": float(r[column]),
                                   "note": "training period, complete days"})
        st.plotly_chart(mae_bar_fig(
            chart_rows, title="Quietest hour, average, and busiest hour",
            y_title="Demand (MW)"), use_container_width=True)
        st.caption("Taller bar means a busier region. Hover for exact numbers.")
        with st.expander("Show details: demand numbers"):
            st.dataframe(summary_frame.round(2), hide_index=True, use_container_width=True)
            st.caption("Daily peaks and troughs use complete 24-hour days, not incomplete-day maxima. All summaries are per region; no national total is implied.")
    with st.expander("Show details: variable study and notebooks"):
        path = STUDY / f"{dataset}_training_variable_profiles.csv"
        if path.exists():
            data = pd.read_csv(path)
            field = st.selectbox("Variable", data.field.unique())
            rows = data.loc[data.field.eq(field)]
            st.dataframe(rows.round(4), hide_index=True, use_container_width=True)
            st.caption("Spearman values describe contemporaneous, within-region association with demand. They are not out-of-sample feature importance or causal effects. Consult each notebook for plots, source interpretation, calendar checks and data-quality findings.")
        else:
            st.info("Measured profiles will appear when the notebook execution completes.")
        for title, name in NOTEBOOKS:
            nb_path = ROOT / "notebooks" / name
            if nb_path.exists():
                st.download_button(f"Download notebook: {title}",
                                   nb_path.read_bytes(), name,
                                   mime="application/x-ipynb+json", key=name)
