# Reproducing the active v7 study

The supported environment is **Python 3.12**, with the direct dependency versions
in `requirements.txt`. Run commands from the repository root. The original
research environment used Python 3.12.16; `.python-version` selects the 3.12 series.
Python 3.14 is not supported by the pinned PyTorch 2.6 stack.

## Lightweight results verification (no ML installation)

```bash
python scripts/reproduce.py results
```

This uses the standard library to recompute v7 aggregate mean and standard
deviation metrics from the committed seed scores, checking every published row.
It validates seed completeness, duplicate seeds and matching table groups.
It does not load models, install dependencies, download data or train anything.
It verifies score aggregation, not the predictions underlying those seed scores.
Use this first if model sizes or compute cost are a concern.

## Optional training environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe scripts/reproduce.py check
```

Linux/macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/reproduce.py check
```

The remaining examples use `python` for the virtual-environment interpreter.
On PowerShell use `.venv/Scripts/python.exe` in its place; activation is optional.
CPU is the default. For an NVIDIA CUDA 12.4 installation, install the matching
wheel with `python -m pip install --force-reinstall torch==2.6.0 --index-url
https://download.pytorch.org/whl/cu124`, then use `--device cuda` consistently.
The preflight accepts PyTorch's `+cpu`/`+cu124` version suffixes.

## What a clone contains

- Saved CSV/JSON metrics, experiment plans, histories, notebook outputs and figures.
- The frozen Canadian historical demand/weather inputs, 2025 demand inputs,
  holiday cache and Newfoundland native observations used by the dataset builder.
- Two small trained embeddings used by v7's trained-encoder screening candidates,
  bundled under `reproducibility/assets/`. Their original v3 hashes are still
  enforced by the training runner.
- The published graph matrices, including the training-residual correlation graph.
  Reruns reuse these frozen inputs; they do not reconstruct the earlier v3/v5/v6
  experiments that generated them.

`reproducibility/manifest.json` records SHA256 for required frozen inputs and
graphs. `python scripts/reproduce.py check --assets-only` verifies the small
frozen assets using
only the Python standard library. Normal `check` additionally checks Python and
every directly pinned package. Training stages additionally hash the Canadian
inputs before starting. Neither check imports the ML stack or downloads data.

The Brazilian dynamic/static/grid data are downloaded during preparation from
the versioned Zenodo V2/V1 records using their published checksums. The pinned
upstream preprocessing snapshot is copied into the dataset source directory for
provenance; it is not executed. Network access is needed for this preparation.

## Rerun training, evaluation, ablations and baselines

```bash
python scripts/reproduce.py prepare
python scripts/reproduce.py train
python scripts/reproduce.py ablations
python scripts/reproduce.py baselines
```

All four stages default to `results/reproduced_v7/`. For another run, pass
`--output results/reproduced_my_run` to **each** command. Only direct children of
`results/` starting with `reproduced_` are accepted, protecting published runs.
Preparation creates/reuses `data/processed/coherent_daily_v5/{brazil,canada}`;
it does not refetch or replace the frozen Canadian source files.

The training command runs the full declared screening and three-seed fit matrix,
then evaluates and reports. The main outputs include `metrics_mean_std.csv`,
`paired_comparisons.csv`, `success_criterion.json`, and `verification.json`.
Ablations write `ablation/ablation_table.csv`; baselines write
`baselines/baseline_table.csv`. Training resumes completed fits/checkpoints.
This is a substantial research run, not a quick smoke test; GPU execution is
recommended for the full matrix. No fixed runtime or memory minimum is claimed.

Rerunning measures repeatability of this **frozen-input experiment**. Matching
the original scores bit for bit across CPU/GPU, OS and numerical libraries is
not guaranteed. Direct packages are pinned; transitive dependencies are not a
complete environment lock. Different validation rankings may select different
finalists. Keep the new plan, source snapshots and output tables with each run.
Historical results remain exploratory because the test periods were inspected.

## View results and run checks

```bash
python -m streamlit run dashboard/app.py
python -m unittest discover -s tests -p test_reproduce.py
python -m pytest tests/test_coherent_benchmark.py tests/test_coherent_reporting.py -q
```

The dashboard reads the published result directories, not `reproduced_*`.
The Forecast page serves the earlier v1 models; it does not serve the v7 winner.
Most v1/v7 checkpoints and prediction Parquets are intentionally excluded from
Git, so a clone can inspect saved aggregate results but cannot immediately run
all interactive forecasts or recompute historical scores from original
predictions. The lightweight reproduction entry point does not provision the
earlier v1 serving models. Their workflow is retained in `docs/legacy_workflow.md`;
its original plans can contain machine-specific paths, so a fresh checkout is
not guaranteed to resume those historical runs directly.

The saved 2026 summary is evidence from the original frozen checkpoints and
download snapshots. This entry point does **not** reproduce the 2026 run: its
original v7 checkpoints and 2026 raw snapshots are absent from Git. A new model
run is not the original frozen model. Do not present a newly downloaded or
retrained 2026 evaluation as a byte-identical replay of that experiment.

## Troubleshooting

- **Missing asset / hash mismatch:** use a complete checkout (including LFS
  downloads if your Git host uses LFS). Do not bypass a failed integrity check.
- **Builder changed; use a new cache:** preserve the old cache and move it out
  of `data/processed/coherent_daily_v5/` before preparing a new one. Never edit
  the frozen metadata to silence the check. Git attributes preserve builder
  line endings across platforms.
- **Zenodo timeout/rate limit:** rerun `prepare`; verified existing downloads
  are reused. Canadian live API availability is not needed for this replay.
- **Missing checkpoint in Forecast:** rebuild the v1 serving assets as described
  above. Saved tables and live inference have different asset requirements.
