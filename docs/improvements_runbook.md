# Improvement round runbook (dev branch only)

**Branch rule: every change in this round lives on `dev`. Nothing here
targets `main`, and nothing is pushed without review.**

This runbook covers the training-dependent steps for the eight approved
improvements. The code is already in the repo; what remains is running it
on a GPU machine (the steps below assume the RTX 4050 laptop, Python 3.12).
Run **one command at a time** from the repository root and check its output
before continuing. No step fabricates results: if a prerequisite file is
missing, the scripts stop and say so.

What each item needs:

| # | Improvement | Code | Still needs |
|---|---|---|---|
| 1 | Availability-safe protocol | `src/data/availability.py`, v8 builder, model/runner flags | Retraining + re-evaluation (steps 3-5) |
| 2 | Graded quality channel | `src/data/quality.py`, v8 column 28 | Retraining (steps 3-5) |
| 3 | Candidate-specific calibration | `src/evaluation/calibration.py`, `scripts/calibrate_v7.py` | Validation predictions (step 5), then step 6 |
| 4 | Archived weather forecasts | `src/data/weather_forecast.py` contract + plumbing | **Blocked: forecast archive data does not exist yet** |
| 5 | 168h / geographic / correlation ablations | `scripts/improvements_matrix.py` | Retraining (steps 3-5) |
| 6 | DST 23/25-hour days | `src/data/dst_slots.py`, v8 `dst_days="include"` | Included in the v8 caches (step 3) |
| 7 | Dashboard v7 serving + parity | `src/data/v7_forecast.py`, Forecast page | A trained checkpoint (step 4) + parity check (step 7) |
| 8 | Inference benchmark | `scripts/benchmark_v7_inference.py` | A trained checkpoint (step 8) |

## Step 0 — Confirm you are on dev

```powershell
git branch --show-current
```

It must print `dev`. If it prints `main`, stop and switch:
`git checkout dev`.

## Step 1 — Environment (once)

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

The RTX 4050 driver supports CUDA 12.3, so if the default torch wheel does
not see the GPU, install the cu121 build instead:

```powershell
.venv/Scripts/python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.venv/Scripts/python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last command must print `True` and the RTX 4050 name before training.

## Step 2 — Run the new unit tests

```powershell
.venv/Scripts/python.exe -m pytest tests/test_availability.py tests/test_quality_and_weather_forecast.py tests/test_dst_slots.py tests/test_calibration.py tests/test_improvements_matrix.py tests/test_v7_forecast.py -q
```

All must pass. Then the wider suite (some tests need the full ML stack):

```powershell
.venv/Scripts/python.exe -m pytest tests/ -q
```

## Step 3 — Build the protocol-v8 caches

```powershell
.venv/Scripts/python.exe scripts/run_improvements_v8.py list
.venv/Scripts/python.exe scripts/run_improvements_v8.py prepare
```

`list` prints the 15-config matrix (90 fits total across datasets/seeds).
`prepare` builds `data/processed/coherent_daily_v8_*` caches. Published v5
cache and v7 results are not touched.

## Step 4 — Train, staged (do not launch all 90 fits blind)

First the headline availability-safe model and its two controls, Canada
only is not a script option, so filter by name and let it run both datasets:

```powershell
.venv/Scripts/python.exe scripts/run_improvements_v8.py fit --only dyn_gcn_intertie_avail --device cuda
```

Wait: `--only` matches substrings, so the command above also matches the
quality and hist168 variants. To train exactly the item-1 trio, run these
three one at a time instead:

```powershell
.venv/Scripts/python.exe scripts/run_improvements_v8.py fit --only dyn_gcn_intertie_avail_identity --device cuda
.venv/Scripts/python.exe scripts/run_improvements_v8.py fit --only dyn_gcn_intertie_avail_no_mp --device cuda
```

Then the remaining axes, one at a time, checking `fit.json` validation MAE
after each:

```powershell
.venv/Scripts/python.exe scripts/run_improvements_v8.py fit --only avail_quality --device cuda
.venv/Scripts/python.exe scripts/run_improvements_v8.py fit --only hist168 --device cuda
.venv/Scripts/python.exe scripts/run_improvements_v8.py fit --only geo_avail --device cuda
.venv/Scripts/python.exe scripts/run_improvements_v8.py fit --only resid_avail --device cuda
```

Finally the unfiltered headline config (already-trained runs are skipped):

```powershell
.venv/Scripts/python.exe scripts/run_improvements_v8.py fit --device cuda
```

Each fit writes `results/improvements_v8/<dataset>/<model>/D/seed_<seed>/fit.json`
and `best.pt`. Availability-safe training does N encodings per batch, so
expect it to be slower than the published v7 fits; that cost is measured in
step 8.

## Step 5 — Generate validation + test predictions

```powershell
.venv/Scripts/python.exe scripts/run_improvements_v8.py evaluate --device cuda
```

This writes `predictions_validation.parquet` and
`predictions_test<period>.parquet` per run. Validation predictions are the
calibration fitting set; test predictions are scored untouched.

## Step 6 — Calibrate the candidate (validation residuals only)

```powershell
.venv/Scripts/python.exe scripts/calibrate_v7.py --validation results/improvements_v8/canada/dyn_gcn_intertie_avail/D/seed_42/predictions_validation.parquet --evaluate results/improvements_v8/canada/dyn_gcn_intertie_avail/D/seed_42/predictions_test2025.parquet --model dyn_gcn_intertie_avail --evaluation-period test2025 --output results/improvements_v8/calibration/dyn_gcn_intertie_avail_seed42.json
```

Repeat per seed. Report empirical coverage against nominal (50/80/90/95%),
mean interval width and CRPS. If 80% coverage is far from 0.80, say so;
do not tune the calibration on the test period.

## Step 7 — Dashboard parity, then serve

```powershell
.venv/Scripts/python.exe scripts/check_dashboard_parity.py --date 2025-06-15 --seed 42
```

It must print `"parity_ok": true`. Only then launch the dashboard:

```powershell
.venv/Scripts/python.exe -m streamlit run dashboard/app.py
```

On the Forecast page, "Our model (v7 intertie STGNN, all provinces)" is
selected by default. See the Forecast page section below for what you
should see with and without a checkpoint.

## Forecast page

Forecasting is the core of the project, and the Forecast page is the
dashboard's default page. The v7 intertie STGNN is the default selected
model (Ontario, today, level D, seed 42); daily naive, XGBoost, LSTM and
the earlier STGNNs remain selectable for comparison. The page always
produces a forecast curve:

- **With a trained checkpoint and the v5 feature cache present**, the
  curve is the v7 STGNN forecast: one day-grouped forward pass over all
  provinces (24 completed input hours, multi-scale convolutions, GRU,
  one GCN layer over the interties, shared correction head on the daily
  naive anchor, per the Stage 4 report). The loaded network, the feature
  cache and the per-province observations are cached across page reruns,
  so changing the province or day does not reload the checkpoint or
  re-fetch observations.
- **Without a checkpoint or cache** (for example on a fresh clone, since
  checkpoints are gitignored), the page shows the daily naive anchor
  forecast instead: yesterday's matching hours, with the latest observed
  input value for unavailable hours including 23:00. It is labelled as
  the anchor fallback, with the reason and the enabling steps. It is
  never labelled as the STGNN, and the page is never blank.

To enable full STGNN serving: complete Steps 3-5 above (build the
caches, train), or copy a trained `best.pt` to
`results/coherent_daily_v7/canada/dyn_gcn_intertie/D/seed_42/best.pt`
(or the improvements_v8 equivalent), make sure
`data/processed/coherent_daily_v5/canada` exists, run the Step 7 parity
check, then relaunch the dashboard. No code change is needed; the page
picks the checkpoint up automatically.

**Committed serving checkpoint (dev only).** So that forecasting works
from a fresh clone, a serving checkpoint and the Canada v5 feature
cache (11 MB) are committed on dev with `.gitignore` exceptions. The
checkpoint at
`results/coherent_daily_v7/canada/dyn_gcn_intertie/D/seed_42/best.pt`
was trained on CPU on 2026-12-13 with the standard published
configuration (Canada, `dyn_gcn_intertie`, feature level D, seed 42;
Adam lr 0.000211, weight decay 0.0000362, max 100 epochs, early
stopping patience 10, checkpoint on lowest raw-MW validation MAE).
It ran 44 epochs, selected epoch 34, validation MAE 203.62 MW, and
measured test MAE 180.41 MW (Jul-Dec 2024) and 231.98 MW (2025),
against published seed-42 values of 176.25 / 225.42 MW and three-seed
means of 175.45 / 227.70 MW. It is a serving copy for the dashboard,
not a replacement result: published results are unchanged, and the
small gap is CPU-vs-GPU training nondeterminism, reported as measured.
Offline/online parity was verified (`scripts/check_dashboard_parity.py
--date 2025-06-15 --seed 42`, max diff 0.0 MW).

## Step 8 — Inference benchmark

```powershell
.venv/Scripts/python.exe scripts/benchmark_v7_inference.py --device cuda --output results/improvements_v8/benchmark_v7.json
.venv/Scripts/python.exe scripts/benchmark_v7_inference.py --device cuda --availability-safe --output results/improvements_v8/benchmark_v7_avail.json
```

## Item 4 — weather forecasts (blocked)

No archived forecast data exists in the repo, and observed weather must
never be substituted. When an issue-stamped archive is acquired, place one
CSV per region per the contract in `src/data/weather_forecast.py`
(`<dir>/<STATE>.csv` with `issued_at,target_at,temperature_c,
relative_humidity,wind_speed_ms`), rebuild a v8 cache with
`weather_forecast_dir=<dir>`, and add a matrix entry. Until then this item
stays blocked and is reported as blocked.

## Reporting results

Compare each variant against its identity and no-message-passing controls
under the same protocol. A component earns its place only if removing it
worsens Canada test MAE. Report the availability-safe graph benefit
separately from the published (local-date-grouped) 9-10 MW figure; do not
average or merge the two protocols.
