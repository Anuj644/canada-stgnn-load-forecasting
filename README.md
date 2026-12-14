# Spatio-Temporal Graph Neural Network for Day-Ahead Electricity Demand Forecasting in Canada

**Anuj Abhyankar · Raghav Gohil · Mohammed Imthiyas** — ITEC 5205

Day-ahead electricity demand forecasting for eight Canadian provinces using a
spatio-temporal graph neural network (STGNN) that passes information across
provincial transmission interties. The model is evaluated against LSTM,
XGBoost and a daily naive baseline on a 24-hour-ahead, all-province task,
with an identical comparison on a Brazilian benchmark dataset.

---

## Research question

Does a regional graph — connecting Canadian provinces through their
transmission interties — improve day-ahead demand forecasting once weather
and calendar inputs are already controlled for?

The ablation ladder tests this directly:

| Stage | Inputs | Canada MAE Jul–Dec 2024 |
|---|---|---:|
| Demand only | Load history | — |
| + Weather | + Temperature, humidity, wind | — |
| + Calendar | + Hour, weekday, holidays | — |
| + Graph (our model) | + Intertie graph | **175.45 MW** |
| Identity control | Same model, no graph sharing | 184.79 MW |

The graph adds value: our intertie STGNN beats the matched no-graph control
by ~9 MW on the held-out 2024 test period.

---

## Results

All numbers are seed means over three fixed seeds (42, 123, 456) on
strictly chronological held-out test periods. Lower is better.

### Canada (8 provinces: AB, BC, NB, NL, NS, ON, PE, QC)

| Model | Jul–Dec 2024 MAE (MW) | 2025 MAE (MW) |
|---|---:|---:|
| **Our model — v7 intertie STGNN** | **175.45 ± 2.28** | **227.70 ± 2.53** |
| Geographic graph STGNN | 177.37 ± 2.32 | 231.83 ± 2.56 |
| Learned embedding STGNN | 182.54 ± 2.29 | 238.63 ± 0.79 |
| No-graph control (v5 arch) | 184.79 ± 4.23 | 236.60 ± 3.95 |
| Published base model | 189.12 ± 6.01 | 249.62 ± 6.18 |
| LSTM | 193.77 ± 2.76 | 251.39 ± 4.01 |
| XGBoost | 219.76 ± 0.59 | 278.67 ± 0.76 |
| Daily naive | 314.41 | 386.55 |

### Brazil (27 states, public benchmark)

| Model | Jul–Dec 2019 MAE (MW) | 2020 MAE (MW) |
|---|---:|---:|
| **Our model — v7 intertie STGNN** | **40.86 ± 0.14** | **58.79 ± 1.17** |
| Geographic graph STGNN | 40.64 ± 0.11 | 59.37 ± 0.46 |
| Published base model | 43.32 ± 1.10 | 71.75 ± 1.51 |

---

## How it works

The model issues a forecast at **23:00 local time** each night using the
previous 24 completed hourly observations of demand, weather and calendar
features. It predicts all 24 hours of the following day simultaneously
across all provinces in one forward pass.

**Graph construction.** Each province is a node. Edges connect provinces
that have documented transmission interties (AB–BC, ON–QC, NB–QC, NB–NS,
NB–PE, NL–NS — 6 undirected edges). Three graph types were compared:
geographic proximity (15 edges), transmission interties (6 edges), and
residual demand correlation (3 edges). The intertie graph performs best.

**Architecture.** A frozen graph-attention encoder reads each province's
static coordinates alongside its neighbours, producing a spatial context
vector. A GRU then reads the 24-hour input sequence augmented with that
context. A shared correction head predicts an additive correction to the
daily naive anchor. This design keeps the graph physically interpretable
and separates spatial from temporal learning.

**Inputs at forecast time.** Observed demand, temperature, relative humidity
and wind speed for the previous 24 hours. Known target-day calendar features
(hour of day, day of week, holidays). No future weather. No target-day
demand.

---

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/Anuj644/canada-stgnn-load-forecasting.git
cd canada-stgnn-load-forecasting
```

Use **Python 3.12**. Python 3.14 is incompatible with the pinned PyTorch stack.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Verify frozen results (no GPU needed)

```bash
python scripts/reproduce.py results
```

This recomputes every published mean and standard deviation from the
committed per-seed CSVs without loading any model weights.

### 3. Run the dashboard

```bash
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open **http://127.0.0.1:8501**. The committed v7 checkpoint and feature
cache load automatically — no extra download needed to see forecasts.

---

## Dashboard pages

| Page | Contents |
|---|---|
| **Forecast** | Select a province and date; runs the v7 STGNN live and plots the 24-hour predicted vs actual demand curve with peak flags |
| **Datasets** | Side-by-side comparison of HFED (Canada) and the Brazilian benchmark |
| **Methods and Evaluation** | Experimental protocol, chronological splits, leakage controls, metric definitions |
| **EDA and Variable Study** | Demand distributions, weather correlations, seasonal patterns per province |
| **Models** | Architecture walk-through for every model in the comparison |
| **Results** | Full comparison tables, seed variation, paired confidence intervals, regional and peak breakdowns |
| **Conclusion** | Ablation ladder, graph value assessment, limitations |

On the Forecast page, leave all fields blank until you have selected a
province, date and model, then click **Generate forecast**.

---

## Data

### Canadian demand — Statistics Canada HFED

The [High-Frequency Electricity Data](https://www.statcan.gc.ca/en/subjects-start/energy/hfed)
(HFED) provides hourly provincial demand from utility sources. Eight
provinces are included; Saskatchewan is excluded (daily resolution only).

The processed 2019–2024 parquet, 2025 holdout CSVs and ECCC weather archive
are committed to the repository. No download is needed to run the dashboard
on historical dates.

**To extend to 2026 data (live forecasting up to today):**

```bash
python hfed_dataset_downloader.py \
    --provinces AB BC NB NL NS ON PE QC \
    --start 2026-01-01 --end 2026-12-31 \
    --output data/external/hfed_2026
```

Takes about 3 minutes. Re-run at any time to pick up the latest readings.
The date picker on the Forecast page extends automatically once the files
are present. Current coverage after this download:

| Province | Demand archive |
|---|---|
| AB | Feb 2023 – Dec 2026 |
| BC | Jan 2019 – Sep 2026 |
| NB | Jan 2019 – Dec 2026 |
| NL | Sep 2022 – Dec 2026 |
| NS | Feb 2022 – Dec 2026 |
| ON | Jan 2019 – Dec 2026 |
| PE | Jan 2019 – Dec 2026 |
| QC | Jan 2019 – Dec 2026 |

### Weather — Environment and Climate Change Canada (ECCC)

One representative hourly weather station per province. Temperature (°C),
relative humidity (%) and wind speed (m/s). The archive covers 2019–2026
and is committed to the repository.

### Brazilian benchmark

27-state hourly demand from the public
[Grid-Aware STGNN dataset](https://zenodo.org/records/18595751) (V2).
Used to validate that the method works on a second independent dataset
before drawing conclusions from the Canadian results.

---

## Reproducing the full training

```bash
python scripts/reproduce.py check    # verify environment and frozen inputs
python scripts/reproduce.py prepare  # download and verify Brazilian data
python scripts/reproduce.py train    # train all models (GPU recommended)
python scripts/reproduce.py ablations
python scripts/reproduce.py baselines
```

Writes to `results/reproduced_v7/`. Use `--device cuda` for GPU training.
The full matrix is a substantial job; inspecting the committed results does
not require retraining.

See [docs/reproducibility.md](docs/reproducibility.md) for platform notes,
frozen-input provenance and troubleshooting.

---

## Project structure

```
canada-stgnn-load-forecasting/
├── dashboard/              # Streamlit dashboard (7 pages)
├── src/
│   ├── data/               # HFED loading, feature engineering, benchmark builders
│   ├── models/             # STGNN, LSTM, GRU, XGBoost, naive
│   └── evaluation/         # Metrics, peak timing, experiment plans
├── scripts/                # Training, evaluation, reproduce workflow
├── results/
│   ├── coherent_daily_v7/  # Final v7 results (all seeds, all metrics)
│   └── coherent_daily_baselines/
├── reproducibility/        # Frozen asset manifest and embeddings
├── docs/                   # Runbooks, data audit, legacy workflow
├── config/config.yaml      # All paths and hyperparameters
├── hfed_dataset_downloader.py
└── requirements.txt
```

---

## Key design decisions

**No data leakage.** Scalers, graph edges (correlation-based) and peak
thresholds are all fitted on the training period only and applied unchanged
to validation and test. Splits are strictly chronological.

**Honest evaluation.** Results are reported with seed standard deviations
and paired confidence intervals. The graph is tested last in the ablation
ladder, after weather and calendar — so it cannot receive credit for those
signals. A matched identity-graph control uses the same architecture and
features with no cross-province message passing.

**Decision support only.** The dashboard flags hours whose forecast demand
exceeds the training-period 90th percentile as potential peak hours. These
are planning indicators, not grid control signals.
