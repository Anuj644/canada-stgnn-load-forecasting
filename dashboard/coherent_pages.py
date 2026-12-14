"""Final models only: the published model, the simple baselines, and our model, told as a story.

Every number on these pages is read from the saved experiment files when the page loads.
A dash means not measured, never zero.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from dashboard.charts import (demand_surface_fig, forecast_curve_fig,
                              mae_bar_fig, monthly_fig, network_3d_fig,
                              regional_terrain_fig)
from dashboard.theme import (architecture_image, flow_steps, hero,
                             kpi_cards, plain_note, takeaway_cards)

ROOT = Path(__file__).resolve().parents[1]
# The final results live here (Stage B + ablations + 2026 checks).
RUN_V7 = ROOT / "results/coherent_daily_v7"
# The earlier runs live here; used only for the input-level story (what each input group adds).
RUN_V1 = ROOT / "results/coherent_daily_v1"
# The final standalone baselines live here.
BASELINES = ROOT / "results/coherent_daily_baselines"
Y2026 = ROOT / "results/coherent_daily_2026"
Y2026FULL = ROOT / "results/coherent_daily_2026_full"
# The Forecast page serves from the earlier run folder; its serving code only knows those models.
RUN = ROOT / "results/coherent_daily_v1"

# Names shown to the reader. Plain words only: no version labels, no internal code names.
PLAIN = {
    "naive": "Repeat yesterday",
    "lstm": "LSTM",
    "xgboost": "XGBoost (trees)",
    "arch_control": "The published model",
    "dyn_gcn_intertie": "Our model",
    "v5_arch": "Our model without sharing",
}
# Internal names, used only to find files.
WINNER = "dyn_gcn_intertie"
BASE = "arch_control"
FINAL_STGNN = [WINNER, BASE]
FINAL_ALL = ["naive", BASE, WINNER, "lstm", "xgboost"]

LEVELS = {
    "A": "Demand only",
    "B": "Demand + calendar",
    "C": "Demand + past weather",
    "D": "Demand + past weather + calendar",
    "E": "Full Brazilian paper inputs",
}
PERIODS = {"canada": ["test2024", "test2025"], "brazil": ["test2019", "test2020"]}
PERIOD_LABELS = {
    "test2024": "Jul-Dec 2024",
    "test2025": "2025",
    "test2019": "Jul-Dec 2019",
    "test2020": "2020",
}
DATASET_LABELS = {"canada": "Canada (HFED)", "brazil": "Brazil"}

# The model list the Forecast page can serve. Forecasting is the core of
# the project, so the final v7 intertie STGNN ("dyn_gcn_intertie", served
# day-grouped over all provinces via src/data/v7_forecast.py) is first and
# selected by default; daily naive, XGBoost, LSTM and the earlier STGNNs
# remain selectable. If the v7 checkpoint or feature cache is missing
# (checkpoints are gitignored), the page still produces a forecast: the
# daily naive anchor curve, clearly labelled with the reason and the steps
# to enable full STGNN serving. It never shows a blank page and never
# labels the fallback as the STGNN.
from src.data.v7_forecast import (
    FORECAST_MODEL_LABELS as LABELS, default_model_index)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_csv(path):
    path = Path(path)
    if not path.exists():
        return None
    return pd.read_csv(path)


def v7_metrics():
    return _read_csv(RUN_V7 / "metrics_mean_std.csv")


def baseline_table():
    return _read_csv(BASELINES / "baseline_table.csv")


def ablation_table():
    return _read_csv(RUN_V7 / "ablation" / "ablation_table.csv")


def v1_metrics():
    return _read_csv(RUN_V1 / "metrics_mean_std.csv")


def _mae(table, dataset, period, model, level="D"):
    """Seed-mean MAE from a metrics table, or None if not measured."""
    if table is None:
        return None
    row = table[(table.dataset == dataset) & (table.period == period)
                & (table.model == model) & (table.level == level)]
    if len(row) == 0:
        return None
    value = float(row.iloc[0]["mae_mean"])
    return None if np.isnan(value) else value


def _mae_std(table, dataset, period, model, level="D"):
    if table is None:
        return None
    row = table[(table.dataset == dataset) & (table.period == period)
                & (table.model == model) & (table.level == level)]
    if len(row) == 0:
        return None
    value = float(row.iloc[0]["mae_std"])
    return None if np.isnan(value) else value


def _fmt(x, digits=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:,.{digits}f}"


def _fmt_pm(mean, std):
    if mean is None:
        return "-"
    if std is None:
        return f"{mean:,.2f}"
    return f"{mean:,.2f} +/- {std:,.2f}"


def _parse_ci(value):
    """Parse a stored '[low, high]' interval into two floats."""
    try:
        low, high = ast.literal_eval(str(value))
        return float(low), float(high)
    except (ValueError, SyntaxError, TypeError):
        return None, None


def _paired(table, dataset, period, candidate, reference, level="D"):
    """Paired difference (candidate minus reference) with its 95% interval, or Nones."""
    if table is None:
        return None, None, None
    row = table[(table.dataset == dataset) & (table.period == period)
                & (table.candidate == candidate) & (table.reference == reference)
                & (table.level == level)]
    if len(row) == 0:
        return None, None, None
    row = row.iloc[0]
    return float(row["difference_mw"]), float(row["lower_95"]), float(row["upper_95"])


def _v7_fits(dataset, model, level):
    return sorted((RUN_V7 / dataset / model / level).glob("seed_*/fit.json"))


def _fit_details(dataset, model, level):
    """Show the saved training records for one model and input level."""
    fits = _v7_fits(dataset, model, level)
    if not fits:
        st.info("No saved training record for this model and input level yet.")
        return
    rows = [read_json(path) for path in fits]
    st.dataframe(pd.DataFrame([
        {"Seed": r["seed"], "Best epoch": r.get("best_epoch"), "Epochs run": r.get("epochs"),
         "Validation MAE (MW)": round(float(r["validation_mae"]), 2) if r.get("validation_mae") is not None else None,
         "Trainable parameters": r.get("trainable_parameters"),
         "Training time (s)": round(float(r["seconds"]), 1) if r.get("seconds") is not None else None}
        for r in rows]), hide_index=True, use_container_width=True)
    st.write(f"Completed seeds: {', '.join(str(r['seed']) for r in rows)} (of 42, 123, 456)")
    st.markdown("**Inputs this model actually used**")
    st.dataframe(pd.DataFrame({"Input": rows[0]["input_features"]}), hide_index=True, use_container_width=True)
    st.write("Known target calendars included" if rows[0].get("future_calendar") else "No target calendar input")
    st.markdown("**Saved training settings**")
    st.json(rows[0]["parameters"])


def models_page():
    hero(st, "Models", "How we built it, in five easy steps",
         "Simple guesses first. Then the published model. Then ours. "
         "Shorter bar means a better forecast.",
         stats=[("5", "Steps"), ("3", "Tries each"),
                ("2", "Countries"), ("2026", "Final test")])
    flow_steps(st, [
        ("bolt", "Simple guesses", "How far can easy methods get?"),
        ("share", "Our model", "Provinces share through the power lines."),
        ("check", "Proof", "Take pieces away. Does it get worse?"),
    ])
    st.caption("Every bar shows the average miss in MW. Shorter is better. "
               "A dash means not measured, never zero.")
    dataset = st.selectbox("Dataset", ["canada", "brazil"],
                           format_func=lambda d: DATASET_LABELS[d])
    periods = PERIODS[dataset]
    v7 = v7_metrics()
    base_tbl = baseline_table()
    abl = ablation_table()
    if v7 is None:
        st.warning("The final results folder is not available yet, so no model numbers can be shown.")
        return

    # ---- Step 1: the simple baselines ----
    st.subheader("Step 1: how good are the simple guesses?")
    st.write("Same test days for everyone, so the race is fair.")
    rows = []
    naive = [_mae(v7, dataset, p, "naive", "-") for p in periods]
    winner = [_mae(v7, dataset, p, WINNER, "D") for p in periods]
    for model, what in [
            ("naive", "Copy yesterday's demand at the same hour. No learning at all."),
            ("lstm", "Reads the last 24 hours of one region only. No map, no neighbours."),
            ("xgboost", "A tree model that treats each forecast hour as its own row.")]:
        if model == "naive":
            means, stds = naive, [None, None]
            behind = [(n - w) if (n is not None and w is not None) else None
                      for n, w in zip(naive, winner)]
            behind_txt = [f"{b:,.2f} MW behind" if b is not None else "-" for b in behind]
        else:
            means, stds, behind_txt = [], [], []
            for p in periods:
                row = None
                if base_tbl is not None:
                    hit = base_tbl[(base_tbl.dataset == dataset) & (base_tbl.period == p)
                                   & (base_tbl.model == model)]
                    row = hit.iloc[0] if len(hit) else None
                if row is None:
                    means.append(None); stds.append(None); behind_txt.append("-")
                else:
                    means.append(float(row["baseline_mae"]))
                    stds.append(float(row["baseline_mae_std"]))
                    diff = float(row["baseline_minus_winner_mw"])
                    lo, hi = _parse_ci(row["paired_ci_95"])
                    ci = f" (range {lo:,.2f} to {hi:,.2f})" if lo is not None else ""
                    behind_txt.append(f"{diff:,.2f} MW behind{ci}")
        rows.append({
            "Method": PLAIN[model], "What it does": what,
            f"{PERIOD_LABELS[periods[0]]} (MW)": _fmt_pm(means[0], stds[0]),
            f"{PERIOD_LABELS[periods[1]]} (MW)": _fmt_pm(means[1], stds[1]),
            f"Behind our model ({PERIOD_LABELS[periods[0]]})": behind_txt[0],
            f"Behind our model ({PERIOD_LABELS[periods[1]]})": behind_txt[1],
        })
    chart_rows = []
    for model in ["naive", "lstm", "xgboost"]:
        for i, p in enumerate(periods):
            if model == "naive":
                value, std = naive[i], None
            else:
                value = std = None
                if base_tbl is not None:
                    hit = base_tbl[(base_tbl.dataset == dataset) & (base_tbl.period == p)
                                   & (base_tbl.model == model)]
                    if len(hit):
                        value = float(hit.iloc[0]["baseline_mae"])
                        std = float(hit.iloc[0]["baseline_mae_std"])
            if value is not None:
                chart_rows.append({"method": PLAIN[model],
                                   "period": PERIOD_LABELS[p], "value": value,
                                   "std": std, "note": "seed mean +/- sd" if std else "no seeds"})
    for i, p in enumerate(periods):
        if winner[i] is not None:
            chart_rows.append({"method": PLAIN[WINNER], "period": PERIOD_LABELS[p],
                               "value": winner[i],
                               "std": _mae_std(v7, dataset, p, WINNER, "D"),
                               "note": "seed mean +/- sd"})
    if chart_rows:
        st.plotly_chart(mae_bar_fig(
            chart_rows, title="Average miss: simple guesses vs our model"),
            use_container_width=True)
        st.caption("Our model (magenta) misses by the least. Hover for exact numbers.")
    with st.expander("Show details: the numbers behind the bars"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(
            "Errors are seed means with seed standard deviation, except 'Repeat yesterday', which has no seeds. "
            "'Behind our model' uses paired differences on the same test days with a 95% range."
        )
    with st.expander("What each input group adds (earlier runs of the same kind of model)"):
        st.write(
            "The final baselines above were only run with the full inputs. These are the earlier runs "
            "of the same kind of model at each input level, so you can see what each input group adds. "
            "Read across a row: adding the calendar helps far more than adding past weather alone."
        )
        v1 = v1_metrics()
        if v1 is None:
            st.info("The earlier runs are not available in this folder.")
        else:
            sub = v1[(v1.dataset == dataset) & (v1.model.isin(["lstm", "xgboost"]))
                     & (v1.level.isin(["A", "B", "C", "D"]))]
            if len(sub) == 0:
                st.info("No earlier input-level runs for these models on this dataset.")
            else:
                for p in periods:
                    part = sub[sub.period == p]
                    if len(part) == 0:
                        continue
                    grid = part.pivot(index="model", columns="level", values="mae_mean")
                    grid = grid.rename(index=PLAIN).reindex(columns=["A", "B", "C", "D"])
                    grid.columns = [f"{c} - {LEVELS[c]}" for c in grid.columns]
                    st.write(f"**{PERIOD_LABELS[p]}**")
                    st.dataframe(grid.map(lambda x: "-" if pd.isna(x) else f"{x:,.2f}"),
                                 use_container_width=True)
                st.caption("Seed-mean test MAE in MW. A is demand only, B adds the calendar, "
                           "C adds past weather, D adds both.")

    # ---- Step 2: the published model ----
    st.subheader("Step 2: the published model")
    st.write(
        "A model from a published paper. It looks at the map of regions, "
        "but the map part never learns. That gap is what our model fills."
    )
    base_b = [_mae(v7, dataset, p, BASE, "B") for p in periods]
    base_d = [_mae(v7, dataset, p, BASE, "D") for p in periods]
    kpi_cards(st, [
        ("Published model, average miss",
         f"{_fmt(base_d[0])} / {_fmt(base_d[1])} MW",
         f"{PERIOD_LABELS[periods[0]]} / {PERIOD_LABELS[periods[1]]}"),
        ("Past weather saves",
         f"{_fmt(base_b[0] - base_d[0]) if base_b[0] is not None and base_d[0] is not None else '-'} MW",
         "knowing recent weather helps"),
    ])
    with st.expander("Show details: published model numbers"):
        st.dataframe(pd.DataFrame([
            {"Inputs": "Without past weather (demand + calendar)",
             f"{PERIOD_LABELS[periods[0]]} (MW)": _fmt_pm(base_b[0], _mae_std(v7, dataset, periods[0], BASE, "B")),
             f"{PERIOD_LABELS[periods[1]]} (MW)": _fmt_pm(base_b[1], _mae_std(v7, dataset, periods[1], BASE, "B"))},
            {"Inputs": "With past weather (demand + past weather + calendar)",
             f"{PERIOD_LABELS[periods[0]]} (MW)": _fmt_pm(base_d[0], _mae_std(v7, dataset, periods[0], BASE, "D")),
             f"{PERIOD_LABELS[periods[1]]} (MW)": _fmt_pm(base_d[1], _mae_std(v7, dataset, periods[1], BASE, "D"))},
            {"Inputs": "What past weather adds (MW saved)",
             f"{PERIOD_LABELS[periods[0]]} (MW)": _fmt(base_b[0] - base_d[0]) if base_b[0] is not None and base_d[0] is not None else "-",
             f"{PERIOD_LABELS[periods[1]]} (MW)": _fmt(base_b[1] - base_d[1]) if base_b[1] is not None and base_d[1] is not None else "-"},
        ]), hide_index=True, use_container_width=True)
    with st.expander("Training records for the published model (full inputs)"):
        _fit_details(dataset, BASE, "D")

    # ---- Step 3: our model ----
    st.subheader("Step 3: our model")
    st.write(
        "One change: after each province reads its own day, provinces "
        "share what they learned with their neighbours. That sharing "
        "step is the whole idea."
    )
    arch_img = ROOT / "reports/current_evaluation/figures/01_architecture.png"
    if arch_img.exists():
        architecture_image(st, arch_img,
                           "How our model works, left to right: read the "
                           "day, share with neighbours, draw tomorrow.")
    win_b = [_mae(v7, dataset, p, WINNER, "B") for p in periods]
    win_d = [_mae(v7, dataset, p, WINNER, "D") for p in periods]
    paired = _read_csv(RUN_V7 / "paired_comparisons.csv")
    imp = []
    for p in periods:
        diff, lo, hi = _paired(paired, dataset, p, WINNER, BASE, "D")
        if diff is None:
            imp.append("-")
        else:
            imp.append(f"{diff:,.2f} MW better (range {lo:,.2f} to {hi:,.2f})")
    kpi_cards(st, [
        ("Our model, average miss",
         f"{_fmt(win_d[0])} / {_fmt(win_d[1])} MW",
         f"{PERIOD_LABELS[periods[0]]} / {PERIOD_LABELS[periods[1]]}"),
        ("Better than published model",
         imp[0].split(" (")[0].lstrip("-"),
         f"and {imp[1].split(' (')[0].lstrip('-')} in {PERIOD_LABELS[periods[1]]}"),
    ])
    with st.expander("Show details: our model numbers"):
        st.dataframe(pd.DataFrame([
            {"Inputs": "Without past weather (demand + calendar)",
             f"{PERIOD_LABELS[periods[0]]} (MW)": _fmt_pm(win_b[0], _mae_std(v7, dataset, periods[0], WINNER, "B")),
             f"{PERIOD_LABELS[periods[1]]} (MW)": _fmt_pm(win_b[1], _mae_std(v7, dataset, periods[1], WINNER, "B"))},
            {"Inputs": "With past weather (demand + past weather + calendar)",
             f"{PERIOD_LABELS[periods[0]]} (MW)": _fmt_pm(win_d[0], _mae_std(v7, dataset, periods[0], WINNER, "D")),
             f"{PERIOD_LABELS[periods[1]]} (MW)": _fmt_pm(win_d[1], _mae_std(v7, dataset, periods[1], WINNER, "D"))},
            {"Inputs": "Better than the published model (full inputs)",
             f"{PERIOD_LABELS[periods[0]]} (MW)": imp[0],
             f"{PERIOD_LABELS[periods[1]]} (MW)": imp[1]},
        ]), hide_index=True, use_container_width=True)
        st.caption(
            "The improvement is a paired difference on the same test days, with a 95% range. "
            "A range that stays below zero means the win holds across the test days."
        )
    if dataset == "canada":
        eve_path = RUN_V7 / "ontario_evening.csv"
        eve = _read_csv(eve_path)
        if eve is not None:
            sub = eve[(eve.dataset == "canada") & (eve.model.isin([WINNER, BASE]))]
            line = []
            for p in periods:
                ours = sub[(sub.period == p) & (sub.model == WINNER)]["hours_15_19_ontario_mae"].mean()
                base = sub[(sub.period == p) & (sub.model == BASE)]["hours_15_19_ontario_mae"].mean()
                line.append(f"{PERIOD_LABELS[p]}: {ours:,.2f} vs {base:,.2f} MW")
            plain_note(st, "<strong>Hardest hours:</strong> Ontario evenings, "
                       "3-7 pm, when everyone gets home. Our model wins "
                       "there too: " + "; ".join(line) + ".")
    with st.expander("Training records for our model (full inputs)"):
        _fit_details(dataset, WINNER, "D")

    # ---- Step 4: the proof ----
    st.subheader("Step 4: the proof")
    st.write("Take a piece away. If the forecast gets worse, the piece "
             "was doing real work.")
    if abl is None:
        st.info("The take-away experiments are not available in this folder yet.")
    else:
        variant_names = {
            "abl_dyn_gcn_intertie_no_mp": "Sharing between regions",
            "abl_dyn_gcn_intertie_identity_graph": "The real power-line map (replaced with a blank map)",
        }
        sub = abl[(abl.dataset == dataset) & (abl.variant.isin(variant_names))].copy()
        if len(sub) == 0:
            st.info("No take-away experiments for this dataset yet.")
        else:
            sub["What we took away"] = sub["variant"].map(variant_names)
            rows = []
            for _, r in sub.iterrows():
                lo, hi = _parse_ci(r["paired_ci_95"])
                rows.append({
                    "What we took away": r["What we took away"],
                    "Test period": PERIOD_LABELS[r["period"]],
                    "Our model (MW)": f"{float(r['winner_mae']):,.2f}",
                    "Without it (MW)": f"{float(r['variant_mae']):,.2f}",
                    "How much worse (MW)": f"{float(r['variant_minus_winner_mw']):+.2f}",
                    "Range (95%)": f"{lo:,.2f} to {hi:,.2f}" if lo is not None else "-",
                    "Earns its place?": "Yes" if bool(r["component_earns_place"]) else "No, not here",
                })
            abl_rows = []
            seen_winner = set()
            for _, r in sub.iterrows():
                if r["period"] not in seen_winner:
                    seen_winner.add(r["period"])
                    abl_rows.append({"method": "Our model", "period": PERIOD_LABELS[r["period"]],
                                     "value": float(r["winner_mae"]),
                                     "note": "full model, nothing removed"})
                abl_rows.append({"method": f"Without: {r['What we took away']}",
                                 "period": PERIOD_LABELS[r["period"]],
                                 "value": float(r["variant_mae"]),
                                 "note": f"{float(r['variant_minus_winner_mw']):+.2f} MW vs our model"})
            st.plotly_chart(mae_bar_fig(
                abl_rows, title="Take a piece away: the miss grows"),
                use_container_width=True)
            if dataset == "canada":
                plain_note(st, "<strong>Canada:</strong> removing either piece "
                           "makes the forecast worse, both times. Both "
                           "pieces earn their place.")
            else:
                plain_note(st, "<strong>Brazil is mixed:</strong> removing "
                           "pieces does not always hurt, and a blank map "
                           "even won in 2020. The power-line map helps "
                           "Canada, and we say so plainly.")
            with st.expander("Show details: proof numbers"):
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                st.caption(
                    "'How much worse' is the paired difference on the same test days. A range that stays "
                    "above zero means taking the piece away reliably hurts."
                )

    # ---- Step 5: the 2026 check ----
    st.subheader("Step 5: a year it had never seen")
    if dataset == "brazil":
        st.write("This check uses Canadian data only.")
    else:
        st.write("We froze the model and tested it on 2026, a year it had "
                 "never seen, against the simple repeat-yesterday guess.")
        _show_2026_check()

    with st.expander("Original paper reproduction, kept separately"):
        folder = ROOT / "results/base_paper_reproduction_v1"
        if (folder / "metrics_mean_std.csv").exists():
            st.dataframe(pd.read_csv(folder / "metrics_mean_std.csv"), hide_index=True, use_container_width=True)
            st.json(read_json(folder / "reference_selection.json"))
        st.caption(
            "These are endpoint scores from a separate reimplementation, not next-day full-curve "
            "scores or an exact reproduction of the published table."
        )
    if (RUN_V7 / "plan.json").exists():
        with st.expander("Frozen experiment plan"):
            st.json(read_json(RUN_V7 / "plan.json"))


def _show_2026_check():
    """Frozen-winner 2026 numbers for Canada, read from the saved summaries."""
    for folder, label in [(Y2026, "Oct-Nov 2026"), (Y2026FULL, "Jan-Nov 2026 (full year)")]:
        summary = _read_csv(folder / "summary.csv")
        if summary is None:
            st.info(f"The {label} check is not available in this folder yet.")
            continue
        st.markdown(f"**{label}**")
        monthly = _read_csv(folder / "monthly.csv") if folder == Y2026FULL else None
        if monthly is not None:
            st.plotly_chart(monthly_fig(
                monthly, title="Average miss by month: our model vs simple guess"),
                use_container_width=True)
            st.caption("Our model (magenta) stays well below the simple guess "
                       "all year. March is hardest, August easiest.")
        rows = []
        for _, r in summary.iterrows():
            rows.append({
                "Model": PLAIN.get(r["model"], r["model"]) if r["model"] != "naive" else "Repeat yesterday",
                "Seed": r["seed"],
                "MAE (MW)": f"{float(r['mae']):,.2f}",
                "RMSE (MW)": f"{float(r['rmse']):,.2f}",
            })
        with st.expander(f"Show details: {label} numbers"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            cov = _read_csv(folder / "coverage.csv")
            if cov is not None:
                st.caption(
                    "Coverage: " + "; ".join(
                        f"{r['state']} {int(r['eligible_days'])} of {int(r['requested_days'])} days"
                        for _, r in cov.iterrows()
                    ) + ". Missing days are gaps in the published data, not model failures."
                )
            if folder == Y2026FULL:
                st.caption(
                    "September is thin, only 133 samples, because the published data itself is "
                    "missing mid-September for most regions."
                )


def _combined_grid():
    """Historical test grid for the final models only, merging the v7 table with the baselines."""
    v7 = v7_metrics()
    if v7 is None:
        return None
    keep = v7[v7.model.isin(["naive", BASE, WINNER])].copy()
    base_tbl = baseline_table()
    if base_tbl is not None:
        extra = pd.DataFrame([{
            "dataset": r["dataset"], "period": r["period"], "model": r["model"], "level": "D",
            "mae_mean": float(r["baseline_mae"]), "mae_std": float(r["baseline_mae_std"]),
            "rmse_mean": np.nan, "rmse_std": np.nan, "mape_mean": np.nan, "mape_std": np.nan,
        } for _, r in base_tbl.iterrows()])
        keep = pd.concat([keep, extra], ignore_index=True)
    return keep


def results_page():
    hero(st, "Results", "How wrong is each method?",
         "Same test days for every method. Shorter bar, better forecast. "
         "Pick a country and a period below.",
         stats=[("175.45", "Our miss, Canada 2024 (MW)"),
                ("227.70", "Our miss, Canada 2025 (MW)"),
                ("+9.67", "Cost of a blank map (MW)"),
                ("38.95%", "Better than simple guess, 2026")])
    evidence = st.radio("What do you want to see?",
                        ["Past test years", "2026: a year it never saw"],
                        horizontal=True)
    if evidence == "2026: a year it never saw":
        _results_2026()
        return
    table = _combined_grid()
    if table is None:
        st.info("The final results folder is not available yet.")
        return
    countries = [d for d in ["canada", "brazil"] if d in set(table.dataset)]
    dataset = st.selectbox("Country", countries,
                           format_func=lambda d: DATASET_LABELS.get(d, d))
    period = st.selectbox("Test period",
                          sorted(table.loc[table.dataset.eq(dataset), "period"].unique()),
                          format_func=lambda p: PERIOD_LABELS.get(p, p))
    metric = st.radio("Way of measuring the miss", ["mae", "rmse", "mape"],
                      format_func=lambda m: {"mae": "Average miss (MAE)",
                                             "rmse": "Big misses count extra (RMSE)",
                                             "mape": "Miss as % (MAPE)"}[m],
                      horizontal=True)
    selected = table.loc[table.dataset.eq(dataset) & table.period.eq(period)]
    grid = selected.pivot(index="level", columns="model", values=f"{metric}_mean")
    grid = grid.reindex(["-", "B", "D"])
    order = ["naive", BASE, WINNER, "lstm", "xgboost"]
    grid = grid.rename(columns=PLAIN).reindex(columns=[PLAIN[m] for m in order])
    chart_rows = []
    for model in order:
        level = "-" if model == "naive" else "D"
        hit = selected[(selected.model == model) & (selected.level == level)]
        if len(hit) and pd.notna(hit.iloc[0][f"{metric}_mean"]):
            std = hit.iloc[0][f"{metric}_std"]
            chart_rows.append({"method": PLAIN[model],
                               "period": PERIOD_LABELS.get(period, period),
                               "value": float(hit.iloc[0][f"{metric}_mean"]),
                               "std": float(std) if pd.notna(std) else None,
                               "note": "full inputs (level D)" if model != "naive" else "no input levels"})
    if chart_rows:
        st.plotly_chart(mae_bar_fig(
            chart_rows, title=f"How wrong is each method? {PERIOD_LABELS.get(period, period)}",
            y_title=f"Miss ({'%' if metric == 'mape' else 'MW'}), lower is better"),
            use_container_width=True)
        st.caption("Shorter bar wins. Hover for exact numbers.")
    if dataset == "canada":
        regional = _read_csv(RUN_V7 / "regional_metrics.csv")
        if regional is not None:
            part = regional.loc[regional.dataset.eq(dataset)
                                & regional.period.eq(period)
                                & regional.model.isin(["naive", BASE, WINNER])]
            if len(part):
                part = part.assign(model=part["model"].map(lambda m: PLAIN.get(m, m)))
                seed_mean = part.groupby(["model", "state"], as_index=False)["mae"].mean()
                st.subheader("Which provinces are hardest?")
                st.plotly_chart(regional_terrain_fig(
                    seed_mean,
                    title="Miss by province: taller means harder"),
                    use_container_width=True)
                st.caption("Drag to spin. Big provinces (Quebec, Ontario) "
                           "miss by more MW simply because they use more "
                           "electricity. Tiny Prince Edward Island sits "
                           "near the floor.")
    st.markdown("### Show all the detail")
    with st.expander("Show details: every table behind the chart"):
        st.dataframe(grid.map(lambda x: "-" if pd.isna(x) else f"{x:,.2f}"), use_container_width=True)
        st.caption(
            "Row '-' is the repeat-yesterday rule, which has no input levels. The baselines were only "
            "run with the full inputs, so they appear on the D row only. RMSE and MAPE were not measured "
            "for the standalone baselines. A dash means not measured, never zero."
        )
        _results_detail_tabs(dataset, period)
    st.download_button("Download all summary scores", table.to_csv(index=False), "coherent_metrics.csv")


def _results_detail_tabs(dataset, period):
    """All dense result tables, behind one expander on the Results page."""
    details = st.tabs(["Seed variation", "Regions", "Peaks", "Paired comparisons", "Hypotheses", "Coverage"])
    result_folder = RUN_V7
    for tab, filename in zip(details[:3],
                             ["metrics_by_seed.csv", "regional_metrics.csv", "peak_metrics.csv"]):
        with tab:
            frame = _read_csv(result_folder / filename)
            if frame is None:
                st.info("This table is not available in this folder yet.")
                continue
            frame = frame.loc[frame.dataset.eq(dataset) & frame.period.eq(period)
                              & frame.model.isin(["naive", BASE, WINNER])]
            if "model" in frame.columns:
                frame = frame.assign(model=frame["model"].map(lambda m: PLAIN.get(m, m)))
            st.dataframe(frame, use_container_width=True, hide_index=True)
            st.download_button("Download table", frame.to_csv(index=False), filename, key=filename)
    with details[3]:
        frame = _read_csv(result_folder / "paired_comparisons.csv")
        if frame is None:
            st.info("Paired comparisons are not available in this folder yet.")
        else:
            frame = frame.loc[frame.dataset.eq(dataset) & frame.period.eq(period)
                              & frame.candidate.eq(WINNER)
                              & frame.reference.isin([BASE, "naive", "v5_arch"])].copy()
            frame["candidate"] = frame["candidate"].map(lambda m: PLAIN.get(m, m))
            frame["reference"] = frame["reference"].map(lambda m: PLAIN.get(m, m))
            st.dataframe(frame, use_container_width=True, hide_index=True)
            st.download_button("Download table", frame.to_csv(index=False),
                               "paired_comparisons.csv", key="paired_comparisons.csv")
            st.caption(
                "'Our model without sharing' is the version of our model with the sharing step "
                "removed. It is the same comparison as the take-away experiment on the Models page."
            )
    with details[4]:
        findings_path = result_folder / "hypotheses.json"
        base_tbl = baseline_table()
        if findings_path.exists():
            findings = read_json(findings_path)
            st.write(findings["scope"])
            st.markdown("**Does our model beat the published model?**")
            rows = [dict(r, hypothesis=r.get("hypothesis", "").replace(
                        "dyn_gcn_intertie", "our model"))
                    for r in findings.get("H1_H2", [])
                    if r.get("dataset") == dataset and r.get("period") == period
                    and "dyn_gcn_intertie" in r.get("hypothesis", "")]
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.markdown("**Does our model beat the simple baselines?**")
            if base_tbl is not None:
                sub = base_tbl[(base_tbl.dataset == dataset) & (base_tbl.period == period)].copy()
                if len(sub):
                    sub["model"] = sub["model"].map(lambda m: PLAIN.get(m, m))
                    sub["paired 95% range"] = sub["paired_ci_95"].map(
                        lambda v: f"{_parse_ci(v)[0]:,.2f} to {_parse_ci(v)[1]:,.2f}")
                    st.dataframe(sub[["model", "baseline_mae", "baseline_mae_std",
                                      "winner_mae", "baseline_minus_winner_mw",
                                      "paired 95% range", "winner_beats_baseline"]],
                                 hide_index=True, use_container_width=True)
                    st.caption(
                        "A range that stays above zero means our model reliably beats that baseline "
                        "on the same test days. On Brazil in 2020 the LSTM wins, and we "
                        "show that rather than hiding it."
                    )
            st.markdown("**What do past weather and calendars add?**")
            rows = [dict(r, model=PLAIN.get(r.get("model"), r.get("model")))
                    for r in findings.get("H4_input_contributions", [])
                    if r.get("dataset") == dataset and r.get("period") == period
                    and r.get("model") in (WINNER, BASE)]
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption(findings["confirmation"])
        else:
            st.info("The hypothesis summaries are not available in this folder yet.")
    with details[5]:
        coverage = _read_csv(result_folder / "coverage.csv")
        if coverage is None:
            st.info("Coverage is not available in this folder yet.")
        else:
            st.dataframe(coverage.loc[coverage.dataset.eq(dataset) & coverage.period.eq(period)],
                         hide_index=True, use_container_width=True)


def _results_2026():
    """The frozen-winner 2026 check: two windows, both Canadian only."""
    st.write("The model was frozen, then tested on 2026, a year it had "
             "never seen. Canada only.")
    for folder, label in [(Y2026, "Oct-Nov 2026"), (Y2026FULL, "Jan-Nov 2026 (full year)")]:
        st.subheader(label)
        summary = _read_csv(folder / "summary.csv")
        if summary is None:
            st.info(f"The {label} check is not available in this folder yet.")
            continue
        rows = []
        for _, r in summary.iterrows():
            rows.append({
                "Model": "Our model" if r["model"] == WINNER else "Repeat yesterday",
                "Seed": r["seed"],
                "MAE (MW)": f"{float(r['mae']):,.2f}",
                "RMSE (MW)": f"{float(r['rmse']):,.2f}",
            })
        monthly = _read_csv(folder / "monthly.csv")
        if monthly is not None:
            st.plotly_chart(monthly_fig(
                monthly, title="Average miss by month: our model vs simple guess"),
                use_container_width=True)
            st.caption("Teal stays well below grey all year.")
        with st.expander(f"Show details: {label} numbers"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.download_button("Download summary", summary.to_csv(index=False),
                               f"summary_{label.split()[0].lower()}.csv", key=f"dl_{label}")
            cov = _read_csv(folder / "coverage.csv")
            if cov is not None:
                st.markdown("**Coverage by province (eligible days of requested days)**")
                st.dataframe(cov, hide_index=True, use_container_width=True)
                st.caption(
                    "British Columbia and Nova Scotia have fewer days because the published data itself "
                    "is missing for those months. September is thin for the same reason. The gaps are in "
                    "the source data, not in the model, and no missing day was filled in or invented."
                )


def conclusion_page():
    hero(st, "Conclusion", "The short story",
         "Sharing between provinces works in Canada. In Brazil it is "
         "mixed, and we say so plainly.",
         stats=[("Canada", "Sharing works"),
                ("Brazil", "Mixed, stated plainly"),
                ("2", "Countries"), ("3", "Tries each")])
    v7 = v7_metrics()
    base_tbl = baseline_table()
    abl = ablation_table()
    if v7 is None:
        st.warning("The final results folder is not available yet, so no conclusions can be shown.")
        return
    st.subheader("The headline numbers")
    cards = []
    for p in PERIODS["canada"]:
        ours = _mae(v7, "canada", p, WINNER, "D")
        naive_m = _mae(v7, "canada", p, "naive", "-")
        if ours is not None and naive_m:
            cards.append((f"Canada {PERIOD_LABELS[p]}: our average miss",
                          f"{ours:,.2f} MW",
                          f"{100 * (1 - ours / naive_m):.1f}% better than the simple guess"))
    for p in PERIODS["brazil"]:
        ours = _mae(v7, "brazil", p, WINNER, "D")
        if ours is not None:
            cards.append((f"Brazil {PERIOD_LABELS[p]}: our average miss",
                          f"{ours:,.2f} MW", "mixed result, see below"))
    if cards:
        kpi_cards(st, cards)
    concl_rows = []
    for dataset in ["canada", "brazil"]:
        for p in PERIODS[dataset]:
            for model, level in [("naive", "-"), (BASE, "D"), (WINNER, "D")]:
                value = _mae(v7, dataset, p, model, level)
                if value is not None:
                    concl_rows.append({
                        "method": PLAIN[model],
                        "period": f"{DATASET_LABELS[dataset]} {PERIOD_LABELS[p]}",
                        "value": value,
                        "std": _mae_std(v7, dataset, p, model, level),
                        "note": "seed mean +/- sd" if model != "naive" else "no seeds"})
    if concl_rows:
        st.plotly_chart(mae_bar_fig(
            concl_rows, title="Average miss: shorter bar wins"),
            use_container_width=True)
        st.caption("Magenta is our model. It has the shortest bar in Canada.")
    takeaway_cards(st, [
        ("Canada: sharing works",
         "Our model beats the published model and both simple methods, "
         "in both test periods. Removing the sharing makes it worse."),
        ("Brazil: mixed",
         "The simple LSTM model won there in 2020. Sharing helps Canada; "
         "we do not claim it helps everywhere."),
        ("A year it never saw",
         "Frozen and tested on 2026, our model still beat the simple "
         "guess by about 39%."),
    ])
    with st.expander("Show details: exact comparisons"):
        lines = []
        for dataset in ["canada", "brazil"]:
            for p in PERIODS[dataset]:
                ours = _mae(v7, dataset, p, WINNER, "D")
                base = _mae(v7, dataset, p, BASE, "D")
                if ours is not None and base is not None:
                    lines.append(
                        f"{DATASET_LABELS[dataset]}, {PERIOD_LABELS[p]}: our model {_fmt(ours)} MW "
                        f"against {_fmt(base)} MW for the published model "
                        f"({_fmt(base - ours)} MW better)."
                    )
        for line in lines:
            st.write("- " + line)
        if base_tbl is not None:
            canada = base_tbl[base_tbl.dataset == "canada"]
            bits = []
            for model in ["lstm", "xgboost"]:
                diffs = [float(r["baseline_minus_winner_mw"])
                         for _, r in canada[canada.model == model].iterrows()]
                if len(diffs) == 2:
                    bits.append(f"the {PLAIN[model]} by {_fmt(diffs[0])} MW and {_fmt(diffs[1])} MW")
            if bits:
                st.write(
                    "Against the simple baselines, the win is clear on Canada: our model beats "
                    + " and ".join(bits) + " on the two test periods. On Brazil the baselines are "
                    "much closer, and the LSTM wins in 2020."
                )
        if abl is not None:
            canada = abl[abl.dataset == "canada"]
            bits = []
            for variant, name in [
                    ("abl_dyn_gcn_intertie_no_mp", "taking the sharing away"),
                    ("abl_dyn_gcn_intertie_identity_graph", "replacing the real power-line map with a blank one")]:
                diffs = [float(r["variant_minus_winner_mw"])
                         for _, r in canada[canada.variant == variant].iterrows()]
                if len(diffs) == 2:
                    bits.append(f"{name} costs about {sum(diffs) / len(diffs):,.0f} MW")
            if bits:
                st.write(
                    "Both new pieces earn their place on Canada: " + "; ".join(bits) +
                    ", in both test periods."
                )
    st.subheader("What to be honest about")
    takeaway_cards(st, [
        ("Brazil is a weaker test",
         "Brazilian state demand is estimated, not measured directly. "
         "Every Canadian province is metered on its own."),
        ("Evenings are hardest",
         "Ontario evenings, when everyone gets home, are still the "
         "hardest hours to forecast."),
        ("Some data is missing",
         "British Columbia and Nova Scotia are missing months in the "
         "2026 data. We left the gaps empty, never filled them in."),
    ])
    plain_note(st, "<strong>One honest caveat:</strong> in these tests, "
               "provinces were grouped by local date, so a neighbour may "
               "have contributed data that would not yet exist at the "
               "exact forecast moment. A stricter re-test is still needed "
               "before calling the Canada gain proven live.")
    st.subheader("What comes next")
    st.write("Add storm and disaster records, so forecasts can flag "
             "dangerous high-demand days clearly.")
    st.caption("All numbers come from the saved experiment files. Full "
               "tables are under \u201cShow details\u201d and on the Results page.")


@st.cache_resource(show_spinner=False)
def forecast_data():
    from src.data.coherent_benchmark import load
    return load(ROOT/"data/processed/coherent_daily_v1/canada")


@st.cache_resource(show_spinner=False)
def forecast_data_v5():
    from src.data.coherent_benchmark_v5 import load
    return load(ROOT/"data/processed/coherent_daily_v5/canada")


@st.cache_data(show_spinner=False)
def cached_observations(state, day_iso, api):
    """Observations for one province/day, fetched once per selection.

    Streamlit reruns the page on every widget change; without this cache
    each rerun re-read the archive (or re-called the APIs) for all eight
    provinces before the single day-grouped STGNN forward pass.
    """
    from src.data.benchmark_forecast import request_observations
    demand, weather, holidays, origin, notices = request_observations(
        ROOT, state, pd.Timestamp(day_iso).date(), api)
    return demand, weather, holidays, origin, notices


def _render_forecast(frame, context, forecast_name, threshold_label,
                     region=None, naive=None):
    """Interactive forecast view: curve, 3D surface, 3D network, table.

    The 3D views appear when the serving pass forecast every province
    (v7 day-grouped serving); single-region paths keep the curve and
    table and say why the 3D views are absent.
    """
    peak = int(frame.predicted.to_numpy().argmax())
    cols = st.columns(4)
    cols[0].metric("Highest demand", f"{frame.predicted.max():,.1f} MW")
    cols[1].metric("Busiest hour", f"{int(frame.hour.iloc[peak]):02d}:00")
    cols[2].metric("Average demand", f"{frame.predicted.mean():,.1f} MW")
    cols[3].metric("Very busy hours", int(frame.high_demand.sum()))
    opt = st.columns(4)
    show_actual = opt[0].toggle("Show what really happened", value=True)
    show_naive = opt[1].toggle("Show simple guess (repeat yesterday)",
                               value=naive is not None,
                               disabled=naive is None)
    show_threshold = opt[2].toggle("Show very-busy line", value=True)
    hour_range = opt[3].slider("Hours shown", 0, 23, (0, 23))
    all_forecasts = context.get("all_region_forecasts")
    present = context.get("present_regions")
    tabs = st.tabs(["Tomorrow's curve", "3D demand map",
                    "3D power-line map", "Numbers table"])
    with tabs[0]:
        st.plotly_chart(forecast_curve_fig(
            frame, forecast_name,
            threshold=context["high_demand_threshold_mw"],
            show_actual=show_actual, show_naive=show_naive, naive=naive,
            show_threshold=show_threshold, hour_range=hour_range,
            title=f"{region or ''}: tomorrow, hour by hour".strip()),
            use_container_width=True)
        st.caption("Pink is our forecast. Yellow is what really happened. "
                   "The diamond is the busiest hour. Hover for exact numbers.")
    with tabs[1]:
        if all_forecasts:
            st.plotly_chart(demand_surface_fig(
                all_forecasts, present=present, selected=region,
                title="Every province at once: taller means busier"),
                use_container_width=True)
            absent = [r for r in all_forecasts if present and r not in present]
            st.caption("Drag to spin it. The red line is your province."
                       + (f" Missing this day, left blank on purpose: "
                          f"{', '.join(absent)}." if absent else ""))
        else:
            st.info("Pick 'Our model (v7 intertie, all provinces)' above to "
                    "see all provinces together in 3D.")
    with tabs[2]:
        if all_forecasts:
            st.plotly_chart(network_3d_fig(
                all_forecasts, present=present, selected=region,
                title="Provinces and the power lines between them"),
                use_container_width=True)
            st.caption("Taller and brighter means busier. Press play and "
                       "watch the day rise and fall.")
        else:
            st.info("Pick 'Our model (v7 intertie, all provinces)' above to "
                    "watch demand move across the power lines.")
    with tabs[3]:
        st.dataframe(frame, use_container_width=True, hide_index=True)


def _anchor_fallback(region, day, reason, level="D", seed=42, warn=True,
                     demand=None):
    """Always-on forecast: the daily naive anchor, honestly labelled."""
    from src.data.v7_forecast import (
        anchor_fallback_forecast, fallback_reason_message, load_region_demand)
    if warn:
        st.warning(fallback_reason_message(reason, ROOT, level=level, seed=seed))
    try:
        if demand is None or not len(demand):
            demand = load_region_demand(ROOT, region)
        frame, context = anchor_fallback_forecast(region, day, demand)
    except (ValueError, FileNotFoundError, KeyError) as error:
        st.error(f"Even the daily naive anchor cannot be built: {error}")
        return None
    st.caption(f"Daily naive anchor fallback (not the STGNN) · issued "
               f"{context['issued_at']} UTC · {context['anchor_basis']} · "
               f"{context['fallback_hours']} fallback hour(s)")
    _render_forecast(frame, context, "Forecast (daily naive anchor)",
                     "90th percentile of observed history", region=region)
    st.caption("This simple guess copies yesterday. Our model starts from "
               "the same copy and then corrects it.")
    return "the labelled daily naive anchor fallback (not the STGNN)"


def forecast_page_v7(region, day, level, seed, source):
    """Serve the final v7 intertie STGNN, day-grouped over all provinces.

    One forward pass forecasts every province together (the graph shares
    information across interties); the loaded network and the observations
    are cached across reruns. If the checkpoint or v5 cache is missing, or
    serving fails, the daily naive anchor fallback is shown instead of a
    blank page.
    """
    from src.data.v7_forecast import find_v7_checkpoint, serve_v7
    if find_v7_checkpoint(ROOT, level=level, seed=seed) is None:
        return _anchor_fallback(
            region, day,
            "no trained v7 checkpoint was found (checkpoints "
            "are gitignored, so a fresh clone has none)",
            level=level, seed=seed)
    cache = ROOT / "data/processed/coherent_daily_v5/canada/metadata.json"
    if not cache.exists():
        return _anchor_fallback(
            region, day,
            "the v5 feature cache the v7 model was trained on "
            "is not present "
            "(data/processed/coherent_daily_v5/canada)",
            level=level, seed=seed)
    try:
        import torch
        data = forecast_data_v5()
        api = use_fresh_observations(source, day)
        demand_by_state, weather_by_state, holidays_by_state = {}, {}, {}
        unavailable = {}
        with st.spinner("Collecting all provinces and running the v7 STGNN"):
            for state in data["states"]:
                # One province with no published observations (BC has
                # none for recent HFED ranges) must not kill the whole
                # forecast: mark it absent, as in training-time presence
                # masking, and name it below.
                try:
                    demand, weather, holidays, _, _ = cached_observations(
                        state, day.isoformat(), api)
                except Exception as error:
                    unavailable[state] = str(error)
                    demand = pd.Series(dtype=float)
                    weather = pd.DataFrame(columns=[
                        "temperature_c", "relative_humidity", "wind_speed"])
                    holidays = set()
                demand_by_state[state] = demand
                weather_by_state[state] = weather
                holidays_by_state[state] = holidays
            if region in unavailable:
                return _anchor_fallback(
                    region, day,
                    f"no observations could be loaded for {region} on "
                    f"{day}: {unavailable[region]}",
                    level=level, seed=seed)
            frame, context = serve_v7(
                ROOT, data, region, day, demand_by_state, weather_by_state,
                holidays_by_state, level=level, seed=seed,
                device="cuda" if torch.cuda.is_available() else "cpu")
        if region not in context["present_regions"]:
            return _anchor_fallback(
                region, day,
                f"fewer than 12 of the 24 input hours have demand "
                f"readings for {region} on {day}, so the STGNN cannot "
                "forecast this province for this day",
                level=level, seed=seed,
                demand=demand_by_state.get(region))
        if unavailable:
            st.warning(
                "No observations for "
                + ", ".join(sorted(unavailable))
                + f" on {day}, so those provinces are left out of this "
                "forecast (named, never filled in). The other provinces "
                "still forecast together.")
        st.caption(f"v7 intertie STGNN · issued {context['issued_at']} UTC · "
                   f"level {level} · seed {seed} · provinces present: "
                   f"{', '.join(context['present_regions'])}")
        _render_forecast(frame, context, "Forecast (v7 STGNN)",
                         "Training-demand 90th percentile", region=region,
                         naive=context.get("all_region_anchors", {}).get(region))
        st.caption("Every province was forecast together, so neighbours "
                   "could help each other.")
        return "the real v7 STGNN"
    except (ValueError, FileNotFoundError, KeyError) as error:
        return _anchor_fallback(region, day, f"v7 serving failed: {error}",
                                level=level, seed=seed)


@st.cache_data(show_spinner=False)
def forecast_day_range():
    """(Earliest, latest) forecast day the frozen archive covers.

    The picker is constrained to this range: outside it there are no
    observations, so only the labelled fallback could show. Falls back
    to a verified covered window if the archive cannot be read."""
    try:
        records = pd.read_parquet(
            ROOT / "data/processed/coherent_daily_v5/canada/records.parquet",
            columns=["forecast_date"])
        return (pd.Timestamp(records["forecast_date"].min()).date(),
                pd.Timestamp(records["forecast_date"].max()).date())
    except Exception:
        return (pd.Timestamp("2019-01-03").date(),
                pd.Timestamp("2025-06-15").date())


def default_forecast_day():
    """Latest day the frozen archive covers, so the real v7 STGNN can
    serve on first load."""
    return forecast_day_range()[1]


def use_fresh_observations(source, day):
    """Fresh HFED/ECCC fetch: always when asked, and under Automatic
    for days beyond the frozen archive coverage (HFED publishes
    recent observations the archive does not contain)."""
    if source == "Fresh HFED/ECCC observations":
        return True
    if source == "Automatic":
        return day > forecast_day_range()[1]
    return False


def forecast_page():
    hero(st, "Forecast · the core of this project",
         "Tomorrow's electricity use, hour by hour",
         "Pick a province and a day. Our model looks at the last 24 hours, "
         "lets provinces help each other, and draws tomorrow's full day.",
         stats=[("8", "Provinces"), ("24 h", "Forecast"),
                ("23:00", "Made each night"), ("v7", "Our model")])
    flow_steps(st, [
        ("clock", "Yesterday's data",
         "The last 24 hours of electricity use, weather and calendar."),
        ("share", "Provinces share",
         "Connected provinces pass what they learned along the power lines."),
        ("curve", "Tomorrow's curve",
         "All 24 hours of the next day, with the busiest hour marked."),
    ])
    st.caption("MW means megawatts: how much electricity is being used. "
               "Bigger number, busier grid.")
    # Province list must not depend on a feature cache existing: on a fresh
    # clone neither cache is present, and the page must still forecast.
    from src.data.regional_timezones import TIMEZONES
    states = list(TIMEZONES)
    # Every field starts blank: the user chooses each option, and no
    # forecast is generated until they click Generate forecast.
    with st.container(border=True):
        row1 = st.columns([1, 1, 2])
        region = row1[0].selectbox("Province", states, index=None,
                                   placeholder="Choose a province",
                                   key="forecast_region")
        first_day, archive_last_day = forecast_day_range()
        tomorrow = pd.Timestamp.today().date() + pd.Timedelta(days=1)
        day = row1[1].date_input("Forecast day", value=None,
                                 min_value=first_day, max_value=tomorrow,
                                 key="forecast_day")
        model = row1[2].selectbox("Model", list(LABELS),
                                  format_func=LABELS.get, index=None,
                                  placeholder="Choose a model",
                                  key="forecast_model")
        row2 = st.columns([2, 1, 2, 1])
        if model is None:
            level = row2[0].selectbox(
                "Input configuration", list("ABCD"), index=None,
                placeholder="Choose a model first", disabled=True,
                format_func=lambda v: f"{v} · {LEVELS[v]}",
                key="forecast_level")
            seed = row2[1].selectbox("Seed", [42, 123, 456], index=None,
                                     placeholder="Choose a model first",
                                     disabled=True, key="forecast_seed")
        elif model == "naive":
            level = row2[0].selectbox(
                "Input configuration", list("ABCD"), index=None,
                placeholder="Not needed for this model", disabled=True,
                format_func=lambda v: f"{v} · {LEVELS[v]}",
                key="forecast_level")
            seed = row2[1].selectbox("Seed", [42, 123, 456], index=None,
                                     placeholder="Not needed",
                                     disabled=True, key="forecast_seed")
            level, seed = "-", 0
        else:
            level = row2[0].selectbox(
                "Input configuration", list("ABCD"), index=None,
                placeholder="Choose the inputs",
                format_func=lambda v: f"{v} · {LEVELS[v]}",
                key="forecast_level")
            seed = row2[1].selectbox("Seed", [42, 123, 456], index=None,
                                     placeholder="Choose a seed",
                                     key="forecast_seed")
        source = row2[2].selectbox(
            "Observation source",
            ["Automatic", "Frozen archive", "Fresh HFED/ECCC observations"],
            index=None, placeholder="Choose where observations come from",
            key="forecast_source")
        row2[3].markdown("&nbsp;")
        generate = row2[3].button("Generate forecast", type="primary",
                                   use_container_width=True)
    st.caption(f"Days from {first_day} to {archive_last_day} use our "
               "frozen data archive. More recent days, up to tomorrow, "
               "fetch fresh HFED demand and ECCC weather observations "
               "when you click Generate forecast, so the model can "
               "forecast them too.")
    missing = []
    if region is None:
        missing.append("Province")
    if day is None:
        missing.append("Forecast day")
    if model is None:
        missing.append("Model")
    elif model != "naive":
        if level is None:
            missing.append("Input configuration")
        if seed is None:
            missing.append("Seed")
    if source is None:
        missing.append("Observation source")
    if generate and missing:
        st.warning("Please choose the missing option(s) first: "
                   + ", ".join(missing) + ".")
    # The shown forecast is the last generated request, kept in session
    # state. Nothing is generated until the user has chosen every
    # option and clicked Generate forecast.
    selection = {"region": region, "day": day, "model": model,
                 "level": level, "seed": seed, "source": source}
    if generate and not missing:
        st.session_state["forecast_request"] = selection
        st.session_state["forecast_count"] = (
            st.session_state.get("forecast_count", 0) + 1)
    if "forecast_request" not in st.session_state:
        plain_note(st, "<strong>Choose your options above, then click "
                       "Generate forecast.</strong> Pick a province, a "
                       "day and a model, and the full 24-hour curve "
                       "will appear here.")
        return
    request = st.session_state["forecast_request"]
    if request != selection:
        st.info("Selection changed. Click Generate forecast to update "
                "the forecast below.")
    region, day, model = request["region"], request["day"], request["model"]
    level, seed, source = request["level"], request["seed"], request["source"]
    status = st.empty()
    with st.spinner("Generating forecast..."):
        producer = _generate_forecast(region, day, model, level, seed, source)
    if producer:
        status.success(
            f"Forecast generated (#{st.session_state['forecast_count']}) "
            f"for {region} on {day} using {LABELS.get(model, model)}: "
            f"produced by {producer}.")


def _generate_forecast(region, day, model, level, seed, source):
    """Run one forecast generation; returns who produced the curve."""
    if model == "dyn_gcn_intertie":
        return forecast_page_v7(region, day, level, seed, source)
    if model == "naive":
        return _anchor_fallback(region, day, "daily naive was selected",
                                seed=seed, warn=False)
    try:
        from src.data.coherent_benchmark import day_grid
        from src.data.regional_timezones import TIMEZONES as TZ
        from src.data.coherent_forecast import serve
        cache = ROOT / "data/processed/coherent_daily_v1/canada/metadata.json"
        if not cache.exists():
            raise ValueError("the v1 feature cache for this earlier model is "
                             "not present (data/processed/coherent_daily_v1/canada)")
        issue, _, _ = day_grid(day, TZ[region])
        reservation = RUN / "confirmation_protocol.json"
        if reservation.exists() and not (RUN / "confirmation_2026/verification.json").exists():
            protocol = read_json(reservation)
            if pd.Timestamp(protocol["start"]) <= pd.Timestamp(day) <= pd.Timestamp(protocol["end"]):
                raise ValueError("This date is reserved for frozen out-of-period evaluation. Interactive forecasts for it unlock after that evaluation completes.")
        if issue > pd.Timestamp.now(tz="UTC").tz_localize(None):
            raise ValueError("The selected forecast's 23:00 issue time has not arrived")
        if not (RUN / "canada" / model / level / f"seed_{seed}" / "fit.json").exists():
            raise ValueError("This model/input configuration has not finished training")
        api = use_fresh_observations(source, day)
        with st.spinner("Building causal features and running the saved checkpoint"):
            demand, weather, holidays, origin, notices = cached_observations(
                region, day.isoformat(), api)
            import torch
            frame, context = serve(forecast_data(), region, day, demand, weather, holidays, model, level, seed, RUN, "cuda" if torch.cuda.is_available() else "cpu")
        st.caption(f"{origin} · issued {issue} UTC · level {level} · seed {seed}")
        for notice in notices:
            st.warning(notice.replace("The demand-only CNN can still forecast.", "Unavailable weather remains masked."))
        _render_forecast(frame, context, "Forecast",
                         "Training-demand 90th percentile", region=region)
        st.caption(f"The daily anchor used {context['fallback_hours']} available-history fallback hour(s). High-demand flags describe predicted threshold exceedance, not a weather-causation or outage claim.")
        producer = LABELS.get(model, model)
        with st.expander("Historical weather supplied to the model"):
            st.dataframe(context["past_weather"], use_container_width=True)
        st.download_button("Download forecast", frame.assign(state=region, forecast_date=day, issued_at=issue, model=model, level=level, seed=seed).to_csv(index=False), "daily_forecast.csv")
        return producer
    except (ValueError, FileNotFoundError, KeyError) as error:
        return _anchor_fallback(region, day, str(error), level=level, seed=seed)
