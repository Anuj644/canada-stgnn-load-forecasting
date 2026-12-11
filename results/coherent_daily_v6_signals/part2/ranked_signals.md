# ITEC 5205 — Signal audit, Part 2: ranked candidate signals

**Date:** Dec 3, 2026. **Model under test:** `mae_eve_interact` (v5 best, level D),
seed-mean over seeds 42/123/456. **Measured on:** validation only (Canada H1 2024,
Jan 1–Jun 29, 2024; n = 1,380 province-days, 33,120 hours). No test data touched.
**Base validation MAE (uncorrected): Canada 207.99 MW** (evening 15–19: 271.01 MW);
Brazil 41.40 MW. Train residuals were used ONLY to fit the corrector; all gains below
are validation measurements.

## Headline: no candidate signal delivers a large gain

Every candidate feature is essentially uncorrelated with the model's residuals
(max |r| = 0.038 pooled, 0.023 on train), and the XGBoost residual-corrector
improves validation MAE by **~2 MW at best (~1%)** — and most of that is a trivial
region×horizon bias correction that needs no new signal at all. Most candidate
groups make validation *worse*, even after regularization. The honest read:
**the STGNN's remaining validation error is not explained by any signal in this
data.** The ranked list below is therefore short on wins and long on rejections —
both are measured, and the rejections are the useful result for v6.

## Protocol (same for every candidate)

- Rows are (province-day, horizon): 24 rows per sample. Target = residual in MW
  (actual − seed-mean prediction). Corrector: `XGBRegressor(n_estimators=300,
  max_depth=4, lr=0.05, subsample=0.8, colsample_bytree=0.8, random_state=0,
  n_jobs=4, tree_method='hist')`, trained on TRAIN residuals, evaluated on
  VALIDATION. Every run includes context features (region one-hot + horizon);
  `context_only` is the no-new-signal baseline. A regularized retest
  (150 trees, depth 3, min_child_weight 20, λ=10) was run for every group that
  hurt. Paired bootstrap CIs resample validation sample-days (1,000 reps).
- All features use only data available at the 23:00 issue time: history windows
  ending 22:00 local, same-hour-yesterday values, and target-day calendar
  (known in advance). Per-horizon "same-hour" = most recent available
  same-local-hour value (history slot h+1; slot 0 for h=23, whose yesterday
  value is the 23:00 issue hour and is NOT available).
- Note on the corrector's training data: train MAE (228.34 MW) is HIGHER than
  validation MAE (207.99 MW), so train residuals are not optimistically small;
  the corrector is not fitting an overfit model. A cleaner v6 would still use
  cross-fitted residuals for the corrector.

## Base error structure (validation, seed-mean)

| Region | MAE (MW) | Bias, actual−pred (MW) |
|---|---|---|
| QC | 746.43 | +11.00 |
| ON | 444.20 | +18.49 |
| BC | 128.52 | +40.11 |
| AB | 124.09 | +32.21 |
| NS | 65.71 | +6.72 |
| NB | 63.30 | +14.78 |
| NL | 49.91 | +9.78 |
| PE | 11.23 | +0.32 |

The model under-predicts everywhere on validation (all biases positive).
Cross-region residual correlation (daily-mean residuals, validation):
mean |r| = 0.152, max 0.709 (PE–NS), PE–NB 0.52, QC–NB 0.47, QC–ON 0.31 —
Atlantic residuals move together, but (see rank 5) other regions' *demand*
does not convert that into corrector gain.

## Ranked list (Canada, by measured validation Δ; negative = better)

| Rank | Group | Val MAE | Δ vs base | Δ vs context-only | Evening Δ | 95% CI | Expected gain |
|---|---|---|---|---|---|---|---|
| 1 | **combo_cal** (dow×hour + weekend) | 205.98 | **−2.01** | −0.46 | −1.66 | [−2.83, −1.17] | ~2 MW |
| 2 | cal_dow_x_hour | 206.08 | −1.91 | −0.36 | −1.50 | [−2.70, −1.07] | ~1.9 MW |
| 3 | cal_weekend | 206.17 | −1.82 | −0.27 | −1.74 | [−2.46, −1.26] | ~1.8 MW |
| 4 | **context_only** (region×horizon bias, no new signal) | 206.44 | −1.55 | — | −1.42 | [−2.08, −1.04] | ~1.5 MW |
| 5 | xregion, regularized | 206.99 | −1.00 | +0.55 | n/m | — | ~0–1 MW, fragile |
| 6 | xregion_ON | 207.11 | −0.88 | +0.67 | −2.13 | — | ~0 MW |
| 7 | ext_market_ON (caveated) | 207.26 | −0.73 | +0.82 | +0.12 | — | ~0 MW, caveated |
| 8 | cal_season | 207.84 | −0.15 | +1.40 | +1.42 | — | 0 |
| 9 | generation_hydro_QC | 207.93 | −0.06 | +1.49 | +1.22 | — | 0 |
| 10 | xregion (standard params) | 208.32 | +0.33 | +1.88 | −0.20 | — | hurts |
| 11 | cal_holiday_dist | 212.29 | +4.30 | +5.85 | +6.87 | — | hurts (reg: +0.86) |
| 12 | generation_windsolar | 213.11 | +5.12 | +6.67 | +7.99 | — | hurts |
| 13 | generation_all | 213.63 | +5.64 | +7.19 | +6.77 | — | hurts (reg: +2.46) |
| 14 | weather_long | 215.92 | +7.93 | +9.47 | +9.16 | — | hurts (reg: +1.91) |
| 15 | demand_long | 221.40 | +13.41 | +14.96 | +11.34 | — | hurts badly (reg: +6.87) |

Brazil (base 41.40 MW): **every** group hurts, including context_only (+0.83).
Wind/solar subset +1.30, dewpoint +1.78, weather subset +1.15, static
(GDP/pop/plant_cap) +0.98, season +2.46, all subsets +1.60. Level-E subsets do
not rescue the level-E result.

### 1. combo_cal — dow×hour + weekend (Δ −2.01 MW, CI [−2.83, −1.17])
- **What:** 7 day-of-week indicators + is_weekend for the target day, given to the
  corrector alongside region + horizon (so the corrector can form dow×hour).
- **Source:** target-day calendar (Nager.Date holidays feed + local calendar).
  The model already sees weekday one-hot in its future calendar — this is the
  STGNN *under-using* calendar, not missing data.
- **Issue-time:** yes, known in advance.
- **Correlations:** max |r| with residual 0.038 pooled (cal_dow_4 −0.033);
  per-region mean |r| ≤ 0.048.
- **Impact:** best measured combination, but only 0.46 MW better than the
  no-signal bias correction, and the CIs overlap heavily. Treat the incremental
  calendar gain (~0.5 MW) as uncertain; the ~1.5 MW bias part is solid.
- **To build into v6:** add the 8 explicit calendar features to the corrector's
  inputs (or to the STGNN input — same information, already available).

### 2. cal_dow_x_hour (Δ −1.91 MW, CI [−2.70, −1.07])
- Same as above, dow indicators only. Per-region: QC −11.29, ON −2.59 MW —
  the gain concentrates in QC/ON, i.e. it mostly re-expresses the QC bias.
- **To build:** same 7 features; free.

### 3. cal_weekend (Δ −1.82 MW, CI [−2.46, −1.26])
- **What:** is_weekend for the target day. Exists in the raw frame but NOT in
  the model's 15 calendar values — the one genuinely absent calendar field.
- Per-region: QC −11.53, AB −2.31 MW. Again mostly the QC bias in disguise.
- **To build:** 1 binary feature; free.

### 4. context_only — region×horizon bias correction (Δ −1.55 MW, CI [−2.08, −1.04])
- **What:** no new signal at all. The corrector learns each region's mean
  residual per horizon. Gain is almost entirely QC (−10.38 MW on QC;
  validation bias there is +11.00 MW).
- **To build:** nothing new — this is the corrector's context features.
  This is the floor every other group must beat, and only the calendar groups
  (barely) do.

### 5. xregion, regularized (Δ −1.00 MW; standard params +0.33)
- **What:** other regions' demand — 24h history mean + same-hour value at the
  same UTC instants. **Fragile:** helps only under the regularized corrector;
  with standard params it hurts (+0.33). Not robust enough to rank higher.
- **Issue-time:** yes (history hours).
- **Correlations:** xreg_mean24 per-region mean |r| 0.095 (max single-region
  0.152) — the strongest per-region residual correlations in the audit, yet
  they do not convert into stable gain. The Atlantic residual co-movement
  (PE–NS 0.71) is real, but other regions' demand is not the lever that
  captures it.
- **To build:** leave-one-out mean demand features per sample; only with a
  regularized corrector, and re-verify on a second validation window first.

### 6. xregion_ON (Δ −0.88 MW; evening −2.13)
- **What:** Ontario demand history as a feature for other regions (QC for ON
  itself). Evening gain (−2.13) is the largest evening Δ of any group, but the
  overall Δ is worse than context-only (+0.67), and ON itself gets *worse*
  (+2.90) — the feature helps everyone except the region it comes from.
- **To build:** not recommended as a headline; at most an evening-specific
  experiment.

### 7. ext_market_ON — ON MARKET_DEMAND history (Δ −0.73 MW; CAVEATED)
- **What:** IESO Ontario market-demand history (mean + same-hour) for ON samples.
- **Source:** `data/hfed/all_history/ON/MARKET_DEMAND.csv` (2002–2026). It is NOT
  a duplicate of the target: corr with ON demand_mw 0.948, mean abs diff
  2,098 MW (systematically +2,097 MW).
- **Issue-time: UNCERTAIN.** The file has 154,879 duplicate timestamps
  (multiple vintages/revisions per hour); this audit used the last (final)
  value per hour, which may not have existed at 23:00. HFED publication lag
  is unverified. Treat the measured Δ as an upper bound. It also *hurts* ON
  itself (+5.24 MW) — the small overall gain comes from QC (−9.83), i.e. from
  the context features, not the signal.
- **To build:** do not build until the vintage/revision question and the
  23:00 availability are resolved with IESO/HFED documentation.

### 8. cal_season (Δ −0.15 MW)
- **What:** weekofyear sin/cos + quarter for the target day. Annual sin/cos is
  already in the model; weekofyear adds nothing measurable.
- **To build:** nothing.

### 9. generation_hydro_QC (Δ −0.06 MW)
- **What:** QC hydro generation history (mean + same-hour). Hydro is ~22.6 GW
  mean, nearly constant — no usable variation. Single-region |r| with the
  residual reaches 0.23 for gen_HYDRO_samehour (the largest single-region
  correlation in the audit), but the group Δ is zero.
- **Issue-time:** yes*, with the staleness caveat below.
- **To build:** nothing.

### 10. xregion, standard params (Δ +0.33 MW) — see rank 5.

### 11. cal_holiday_dist (Δ +4.30 MW; regularized +0.86)
- **What:** days since / to next public holiday. Hurts, driven by QC (+20.32)
  and NL (+9.76). The binary holiday flags already in the model suffice.
- **School holidays:** NOT in the data at all — Nager.Date public holidays
  only (28 names, none school-related). Cannot be measured; would need a new
  provincial school-calendar source.

### 12. generation_windsolar (Δ +5.12 MW)
- **What:** wind + solar generation history. Hurts: AB +9.52, NS +12.14,
  QC +20.10 MW. Confirms the old-protocol finding in the corrector setting:
  generation hurts the single model AND the residual corrector.
- **Issue-time:** yes*, but see staleness caveat (rank 13).

### 13. generation_all (Δ +5.64 MW; regularized +2.46)
- **What:** all 8 LEGACY_GENERATION types (mean + same-hour + availability).
  Hurts everywhere it exists: QC +31.57, AB +10.03 MW.
- **Issue-time / coverage:** history hours are 23:00-safe *in principle*, but
  the processed parquet has **zero generation in 2025 for every region/type**
  (AB 2023–24 only; QC 2019–24; NS wind 2022–24; PE imports 2019–24; BC/NB/NL/ON
  never). It is measurable on validation (H1 2024, coverage 0.12–0.37) but
  **cannot be evaluated on test2025 with current data** and would need a fresh
  HFED pull to deploy. Moot in any case, since it hurts.
- **To build:** nothing.

### 14. weather_long (Δ +7.93 MW; regularized +1.91)
- **What:** temperature 24h/48h/7d means, min/max, 6h trend, heating/cooling
  degree-days (base 18 °C), extreme flags (<−20 °C, >30 °C), humidity/wind
  48h means, max wind. Hurts: AB +38.23, PE +17.72 MW. Regularization halves
  the damage but does not flip it.
- **Issue-time:** yes — history windows only. (Target-day weather is a
  *forecast*, not in this data; see "Not measured" below.)
- **Note:** ECCC weather parquet has ONLY temperature, humidity, wind speed —
  no extra weather fields exist to add.
- **To build:** nothing.

### 15. demand_long (Δ +13.41 MW; regularized +6.87)
- **What:** own-demand 48h/7d means and std, trend vs prior 24h, week-over-week
  growth, 48h min/max, 6h slope. The worst group: NL +48.79 (validation NL
  MAE nearly doubles), PE +27.67, NS +18.20 MW. The model already has 24h
  rolling mean/std + weekly lag; longer windows add no transferable signal —
  train |r| ≤ 0.014, so this is not even a transfer failure, it is overfitting
  to train residual noise (thin train coverage for NL/NS/AB: 341/560/278
  samples).
- **To build:** nothing. Do not extend the history window.

## Top-3 recommendation for the next round (v6 hybrid, residual way)

1. **Ship the bias corrector (no new signal).** Corrector inputs = region +
   horizon only: −1.55 MW [−2.08, −1.04] on validation, essentially all from
   QC's systematic under-prediction. This is the only solid, verified gain.
   Train the corrector on cross-fitted residuals in v6 (cleaner than the
   train-residual protocol used here).
2. **Add explicit dow×hour + weekend to the corrector (free).** Combined
   −2.01 MW [−2.83, −1.17]. The incremental ~0.5 MW over the bias correction
   is within noise (CIs overlap), so include it as a cheap add-on, not as the
   headline. No new data needed — the features are derivable from the existing
   calendar.
3. **Do not build the rest — and hunt the missing signal elsewhere.** Long-window
   demand/weather, generation-as-corrector, holiday distance, and all Brazil
   level-E subsets hurt on validation even regularized. Before assuming a
   signal exists, note the residuals are orthogonal to everything tested
   (max |r| 0.038 pooled, 0.023 on train). The one untested direction with a
   real prior is **target-day weather forecasts** (the model only ever sees
   *history* weather): no forecast data exists in the repo, so it needs a new
   archive (ECCC forecast archive or equivalent). Reanalysis (ERA5) is NOT a
   substitute — it is not a forecast and would overstate availability. If no
   forecast archive is obtainable, the remaining error may be largely
   irreducible at this horizon, and v6 effort is better spent on the bias
   correction + calibration than on more history-window features.

## Field inventory (verified, not assumed)

- **Canada raw frame** (`load_canada`): demand_mw, temperature_c,
  relative_humidity, wind_speed, 8 LEGACY_GENERATION columns, time/local_time,
  year/month/day/hour/dayofweek/dayofyear/weekofyear/quarter, is_holiday,
  is_weekend, sin/cos hour/doy. 490,944 hourly rows, 2019–2025.
- **ECCC weather parquet:** only 3 fields (temperature_c 99.88% non-null,
  relative_humidity 99.40%, wind_speed 99.86%). No extras exist.
- **Generation coverage (2019–2025 non-null):** AB WIND/SOLAR/HYDRO/GAS/COAL/
  DUAL_FUEL 0.24 (2023–24 only, 0 in 2025); QC WIND/SOLAR 0.86, HYDRO 0.86
  (2019–24, 0 in 2025); NS WIND 0.24 (2022–24, 0 in 2025); PE IMPORT_CABLES /
  ON_ISL_WIND 0.82 (2019–24, 0 in 2025); BC/NB/NL/ON 0.00 always.
  GAS/COAL/DUAL_FUEL exist only for AB (0.24). Full per-region × year table:
  `coverage_by_year.csv`.
- **Demand coverage:** BC/NB/ON/QC ~1.00 all years; PE 0.96; AB 0.34 (starts
  2023), NL 0.40 (starts 2022), NS 0.38 (starts 2022).
- **Holidays:** 28 public names, Nager.Date, all type Public. No school holidays.
- **Brazil extras (level E, 39 cols):** pv/on_wind/off_wind, rain, pressure,
  radiation, dew point, max/min temp, wind direction, gusts, GDP, GDP per
  capita, population, plant_cap, season + calendar. All 100% finite in the
  extra array. GDP/population/plant_cap are NOT constant per state
  (within-state std in standardized units: GDP 0.44, GDPpc 0.20, pop 0.08,
  plant_cap 0.12) — annual variation, no daily variation. Pooled GDP–demand
  r = 0.965 is state scale, not signal (residual r = 0.016).
- **External / price / intertie (raw HFED archive, not in the benchmark):**
  AB POOL_PRICE May 2024+ only (no train coverage — unmeasurable); ON
  FLOW/EXPORT/IMPORT Nov 2024+ only, 14 interties (no validation coverage —
  unmeasurable); QC EXPORT/IMPORT_TOTAL 2 days only (useless); NS EXPORT/IMPORT
  2021–2026 but 25% null timestamps, 5 sub-series (messy, not built); ON
  MARKET_DEMAND 2002–2026, measured with caveats (rank 7).
- **Splits:** train 2019-01-03–2023-12-30 (10,098); validation 2024-01-01–
  2024-06-29 (1,380); test2024 H2 2024 (1,267); test2025 2025 (2,337).
  Validation covers winter–spring only — no summer-peak evidence.

## What was not measured (no evidence — not ranked)

- **Target-day weather forecasts** (see recommendation 3).
- **School holidays** (no source in the data).
- **AB pool price / ON intertie flows** (no train/validation overlap in the
  archive files — unmeasurable under the validation-only protocol).
- **QC/NB/NL intertie or price series** (no such files in the repo).

## Methods & caveats

- Residuals: `mae_eve_interact` level D, seed-mean (42/123/456), generated by
  GPU inference reusing `predict()` from `scripts/run_coherent_benchmark_v5.py`.
  Saved to `residuals_canada.npz` / `residuals_brazil.npz`.
- Corrector protocol: fixed XGB params for all groups; context in every run;
  median-fill of NaNs from train medians; no test data anywhere.
- Regularization sensitivity: xregion flips sign between standard (+0.33) and
  regularized (−1.00) params — treat as fragile, not a finding.
- Validation is a single 6-month window (H1 2024); the corrector's gains are
  small and the calendar-vs-bias split is within noise. An untouched
  confirmation window is still required before any v6 claim.
- Prior runs untouched: `results/coherent_daily_v1`–`v5` were not modified.
  Nothing pushed to GitHub. No report prose drafted.

## Files (laptop: `results/coherent_daily_v6_signals/part2/`; VM copy: `~/workspace/v6_signals/part2/`)

- `ranked_signals.md` — this file.
- `signal_measurements.csv` — one row per candidate group, all numbers.
- `field_inventory.csv` — field, source, per-region coverage 2019–2025 and 2025.
- `coverage_by_year.csv`, `field_inventory_raw.csv` — inventory detail.
- `feature_correlations.csv`, `feature_correlations_train_vs_val.csv`,
  `feature_correlations_brazil.csv` — per-feature correlations.
- `resid_crosscorr_validation.csv` — cross-region residual correlations.
- `xgb_results_pass1.csv`, `xgb_results_brazil.csv` — corrector results.
- `residuals_canada.npz`, `residuals_brazil.npz` — seed-mean predictions +
  residuals (train + validation). `candidate_features_canada.npz`,
  `xgb_targets.npz`, `pass2_combo_preds.npz` — features, targets, pass-2
  combo predictions for reproduction.
- Scripts: `inventory.py`, `inventory2.py`, `market_check.py`, `residuals.py`,
  `signals.py`, `brazil.py`, `pass2.py`, `build_deliverables.py`.
