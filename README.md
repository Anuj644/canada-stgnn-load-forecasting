# Day-ahead electricity demand forecasting: Canada and Brazil

A research comparison of graph and temporal models for next-day, 24-hour
electricity demand curves. The active study is **v7**: dynamic graph convolution
over transmission interties, compared with a matched architecture control,
identity-graph ablations, LSTM, XGBoost and daily naive.

## Start small: verify results without downloading models

From the cloned repository root, with Python 3.12:

```bash
python scripts/reproduce.py results
```

This uses only the Python standard library: no package installation, GPU,
checkpoint downloads or training. It recomputes all v7 mean/standard-deviation
scores from the committed per-seed CSV metrics and checks the published table.
This verifies score aggregation; it does not regenerate predictions.

| Dataset / evaluation period | v7 intertie model MAE (MW) |
|---|---:|
| Canada, Jul–Dec 2024 | 175.45 |
| Canada, 2025 | 227.70 |
| Brazil, Jul–Dec 2019 | 40.86 |
| Brazil, 2020 | 58.79 |

The historical comparisons are exploratory: those periods influenced model
development. Graph sharing helps in Canada, but Brazil is mixed. Saved 2026
summaries evaluate the frozen winner against daily naive; they do not establish
its advantage over the other controls on 2026 data.

## Optional: install and retrain

Use **Python 3.12**; Python 3.14 is incompatible with the pinned PyTorch stack.
Create a virtual environment and install `requirements.txt`. The full matrix is
a substantial training job; it is optional for inspecting the research.

```bash
python -m venv .venv
# Windows: use .venv/Scripts/python.exe for the commands below.
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/reproduce.py check
python scripts/reproduce.py prepare
python scripts/reproduce.py train
python scripts/reproduce.py ablations
python scripts/reproduce.py baselines
```

The commands default to CPU and write new experiments to
`results/reproduced_v7/`. Use `--device cuda` consistently for GPU training.
Preparation downloads the versioned Brazilian inputs and verifies checksums;
Canadian inputs are frozen in Git. Heavy training checkpoints stay out of Git.
Two required frozen screening embeddings total approximately **7 KB**.

See [the reproducibility guide](docs/reproducibility.md) for platform-specific
setup, frozen-input provenance, output locations, limitations and troubleshooting.
The direct dependencies are pinned; this is not a complete transitive lock or a
guarantee of identical CPU/GPU scores.

## Browse the research

- [Dataset studies](notebooks/): Brazil, Canada and cross-dataset comparison.
- [Final historical results](results/coherent_daily_v7/): seed metrics,
  matched comparisons, feature effects and graph ablations.
- [Standalone baseline results](results/coherent_daily_baselines/).
- [2026 evaluation and coverage](results/coherent_daily_2026_full/).
- [Paper reading draft](paper-mock-v1-v7/): work in progress; some narrative and
  tables predate completed v7 results.
- [Historical workflow](docs/legacy_workflow.md): earlier methods and setup,
  retained for provenance.

After installing dependencies, launch the dashboard with
`python -m streamlit run dashboard/app.py`. Its Results pages read saved tables.
The Forecast page serves the v7 intertie model day-grouped over all provinces
when a trained checkpoint is present (checkpoints are gitignored, so a fresh
clone shows an honest fallback message instead of substituting an earlier model).
The dashboard displays published runs, not new `reproduced_*` experiments.

## Running the dashboard

```bash
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open **http://127.0.0.1:8501** in your browser. The dashboard has seven pages:

| Page | What it shows |
|---|---|
| **Forecast** | Pick a province and date; the v7 STGNN forecasts all 24 hours of the next day |
| **Datasets** | Side-by-side comparison of the Canadian HFED and Brazilian datasets |
| **Methods and Evaluation** | Experimental protocol, split rules, leakage controls, metric definitions |
| **EDA and Variable Study** | Demand distributions, weather correlations, seasonal patterns |
| **Models** | Architecture descriptions and training details for each model |
| **Results** | Full comparison table with seed variation, paired CIs, regional and peak breakdowns |
| **Conclusion** | Ablation ladder result and key findings |

The Forecast page requires all input fields to be selected before clicking
**Generate forecast**. All selections start blank on load.

## Canadian demand data

The dashboard uses demand data from Statistics Canada's
[High-Frequency Electricity Data (HFED)](https://www.statcan.gc.ca/en/subjects-start/energy/hfed)
for eight provinces: AB, BC, NB, NL, NS, ON, PE, QC. Saskatchewan is excluded
(daily resolution only).

### What is already in the repository

The processed 2019–2024 demand parquet, the 2025 holdout CSVs, and the ECCC
weather archive are committed and require no download to run the dashboard on
historical dates.

### Downloading 2026 data (live forecasting up to today)

The dashboard can serve forecasts for any date with available data. To extend
coverage to the current date, download the 2026 HFED data:

```bash
python hfed_dataset_downloader.py \
    --provinces AB BC NB NL NS ON PE QC \
    --start 2026-01-01 --end 2026-12-31 \
    --output data/external/hfed_2026
```

This takes approximately 3 minutes on a typical connection. The downloader
skips already-completed provinces; re-run it at any time to pick up the
latest published readings. Once downloaded, the Forecast page date picker
extends to the latest available date automatically.

Current coverage after downloading 2026 data (as of December 2026):

| Province | Archive covers |
|---|---|
| AB | Feb 2023 – Dec 13 2026 |
| BC | Jan 2019 – Sep 2026 |
| NB | Jan 2019 – Dec 25 2026 |
| NL | Sep 2022 – Dec 13 2026 |
| NS | Feb 2022 – Dec 13 2026 |
| ON | Jan 2019 – Dec 13 2026 |
| PE | Jan 2019 – Dec 9 2026 |
| QC | Jan 2019 – Dec 13 2026 |

**Important:** the 2026 HFED download writes all energy-flow variables into
one `all.csv` per province. The dashboard automatically filters to the correct
demand variable for each province before computing hourly averages. No manual
preprocessing is needed.

### Downloading the full raw HFED history (optional)

To reproduce the full 2019–2024 training data from scratch:

```bash
python hfed_dataset_downloader.py \
    --provinces AB BC NB NL NS ON PE QC \
    --start 2019-01-01 --end 2024-12-31
```

This is a large download (~28 GB). The committed processed parquet is
sufficient for running the dashboard and reproducing results.

## Improvement round (dev branch only)

The `dev` branch carries an improvement round on top of the published v7
study: availability-safe issue-time protocol, graded data-quality channel,
candidate-specific calibration, DST-day handling, 168-hour/geographic/
correlation ablations, dashboard v7 serving with parity checks, and an
inference benchmark. Archived weather-forecast inputs are plumbed but
blocked on data acquisition. Nothing in this round targets `main`, and
published v7 results/paths are unchanged. See
[docs/improvements_runbook.md](docs/improvements_runbook.md) for the exact
training/evaluation commands.

The shared forecasting rule issues at 23:00 local time, uses 24 completed input
intervals, and predicts the next local day's 24-hour curve. Target-day weather
is excluded. Frozen v7 inputs include known calendars and an evening interaction;
weekly lag features are disabled. Brazil's state loads are allocated from
regional curves; Canadian province coverage varies. See the frozen plans for
the full experimental definition.
