"""Shared helpers for the ITEC 5205 v6 residual-way hybrid.

The hybrid: the v5-best STGNN (mae_eve_interact) forecasts first; an XGBoost
corrector then predicts the STGNN's error (actual - predicted, MW) from
issue-time-safe features and the corrected forecast is prediction + correction.

Corrector features (all available at the 23:00 issue hour):
- region one-hot (state), horizon 1-24, day-of-week of the target date,
  is_weekend.
- Variant 3 (Canada only): lagged daily-mean residuals of correlated partner
  regions. The daily mean uses horizons 1-23 of a previous day only: the
  23:00-24:00 interval (horizon 24) has not completed by the 23:00 issue
  time, so it is excluded. Same-day partner residuals would be leakage and
  are never used. Partners are the measured residual-correlation pocket
  (part 1 diagnostic): NB/NS/PE mutually, ON-QC.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# Measured residual-correlation pocket (part 1): Atlantic NB/NS/PE mutually,
# ON-QC. AB/BC/NL have no partner (|r| ~ 0-0.13 against most others).
PARTNERS_CANADA = {
    "NB": ["NS", "PE"],
    "NS": ["NB", "PE"],
    "PE": ["NB", "NS"],
    "ON": ["QC"],
    "QC": ["ON"],
}

# Hyperparameter grid for the XGBoost corrector. Tuned on validation only.
# A = signal-round standard params; B = signal-round regularized params.
XGB_GRID = [
    {"label": "A_std", "n_estimators": 300, "max_depth": 4, "learning_rate": 0.05,
     "min_child_weight": 1, "reg_lambda": 1.0, "subsample": 0.8, "colsample_bytree": 0.8},
    {"label": "B_reg", "n_estimators": 150, "max_depth": 3, "learning_rate": 0.05,
     "min_child_weight": 20, "reg_lambda": 10.0, "subsample": 0.8, "colsample_bytree": 0.8},
    {"label": "C_d3", "n_estimators": 300, "max_depth": 3, "learning_rate": 0.05,
     "min_child_weight": 1, "reg_lambda": 1.0, "subsample": 0.8, "colsample_bytree": 0.8},
    {"label": "D_lr03", "n_estimators": 150, "max_depth": 4, "learning_rate": 0.03,
     "min_child_weight": 1, "reg_lambda": 1.0, "subsample": 0.8, "colsample_bytree": 0.8},
    {"label": "E_500", "n_estimators": 500, "max_depth": 3, "learning_rate": 0.03,
     "min_child_weight": 1, "reg_lambda": 1.0, "subsample": 0.8, "colsample_bytree": 0.8},
    {"label": "F_mcw20", "n_estimators": 300, "max_depth": 4, "learning_rate": 0.05,
     "min_child_weight": 20, "reg_lambda": 1.0, "subsample": 0.8, "colsample_bytree": 0.8},
    {"label": "G_d2", "n_estimators": 150, "max_depth": 2, "learning_rate": 0.05,
     "min_child_weight": 20, "reg_lambda": 10.0, "subsample": 0.8, "colsample_bytree": 0.8},
    {"label": "H_reg3", "n_estimators": 300, "max_depth": 3, "learning_rate": 0.03,
     "min_child_weight": 20, "reg_lambda": 10.0, "subsample": 0.8, "colsample_bytree": 0.8},
]

VARIANT_ORDER = {"bias_only": 0, "bias_calendar": 1, "bias_calendar_atlantic": 2}


def metrics(y, p):
    """Same metric definition as the v1-v5 reports."""
    error = np.asarray(p, dtype=float) - np.asarray(y, dtype=float)
    valid = np.abs(y) >= 10
    return {"mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt(np.square(error).mean())),
            "mape": float(np.mean(np.abs(error[valid] / y[valid])) * 100) if valid.any() else None,
            "n_obs": len(y), "mape_n_excluded": int((~valid).sum())}


def averaged_errors(frames):
    """Seed-mean absolute-error frame (same as the v1-v5 reports)."""
    result = frames[0].drop(columns="predicted").copy()
    result["absolute_error"] = np.mean([np.abs(g.predicted - g.actual) for g in frames], axis=0)
    return result


def paired_comparison(candidate, reference):
    """Paired 95% CI for the mean absolute-error difference, 7-day block
    bootstrap over forecast dates, 4000 resamples, seed 2026.
    Identical to the v1-v5 report definition."""
    keys = ["forecast_date", "state", "horizon"]
    reference = reference.set_index(keys).sort_index()
    candidate = candidate.set_index(keys).sort_index()
    if not candidate.index.equals(reference.index):
        raise ValueError("Unmatched comparison keys")
    np.testing.assert_array_equal(candidate.actual, reference.actual)
    a = candidate.absolute_error if "absolute_error" in candidate else np.abs(candidate.predicted - candidate.actual)
    b = reference.absolute_error if "absolute_error" in reference else np.abs(reference.predicted - reference.actual)
    difference = a - b
    daily = difference.groupby(level="forecast_date").agg(["sum", "count"])
    rng = np.random.default_rng(2026)
    starts = rng.integers(0, len(daily), size=(4000, int(np.ceil(len(daily) / 7))))
    indexes = ((starts[:, :, None] + np.arange(7)) % len(daily)).reshape(4000, -1)[:, :len(daily)]
    estimates = daily["sum"].to_numpy()[indexes].sum(1) / daily["count"].to_numpy()[indexes].sum(1)
    return {"difference_mw": float(difference.mean()),
            "lower_95": float(np.quantile(estimates, .025)),
            "upper_95": float(np.quantile(estimates, .975)), "n_obs": len(difference)}


def add_calendar_features(frame):
    """Day-of-week and weekend flag of the target (forecast) date, known in
    advance. Returns a copy."""
    frame = frame.copy()
    dates = pd.to_datetime(frame["forecast_date"])
    frame["dow"] = dates.dt.dayofweek.astype(int)
    frame["is_weekend"] = (frame["dow"] >= 5).astype(int)
    return frame


def daily_residual_lookup(seedmean_frame):
    """(state, forecast_date) -> daily-mean residual (actual - predicted),
    averaged over horizons 1-23 only (horizon 24 = 23:00-24:00 has not
    completed by the 23:00 issue time). Input frame must carry actual and a
    seed-mean 'predicted' column."""
    f = seedmean_frame[seedmean_frame["horizon"] <= 23].copy()
    f["resid"] = f["actual"] - f["predicted"]
    daily = f.groupby(["state", "forecast_date"])["resid"].mean()
    return daily


def add_lag_features(frame, daily_resid, dataset):
    """Lagged partner-residual features (Canada only). For each row
    (region r, target date d): lag1_partner = mean over partners p of the
    daily-mean residual of p on day d-1; lag3_partner = mean over partners of
    the mean daily-mean residual of p on days d-1..d-3. Regions without
    partners get NaN (median-filled later). `daily_resid` is the lookup from
    daily_residual_lookup, built from the concatenated history (train+val, or
    train+val+test) so lags span split boundaries using only past days."""
    frame = frame.copy()
    frame["lag1_partner"] = np.nan
    frame["lag3_partner"] = np.nan
    if dataset != "canada":
        return frame
    dates = pd.to_datetime(frame["forecast_date"])
    # Build per-(state, date) lookups for d-1, d-2, d-3 via date arithmetic.
    for lag_days, col in ((1, "lag1_partner"), (3, "lag3_partner")):
        vals = np.full(len(frame), np.nan)
        for partner_state, partners in PARTNERS_CANADA.items():
            mask = frame["state"].eq(partner_state).to_numpy()
            if not mask.any():
                continue
            idx = np.where(mask)[0]
            d = dates.iloc[idx]
            per_partner = []
            for p in partners:
                if lag_days == 1:
                    keys = list(zip([p] * len(idx), (d - pd.Timedelta(days=1)).tolist()))
                    per_partner.append(daily_resid.reindex(
                        pd.MultiIndex.from_tuples(keys, names=["state", "forecast_date"])).to_numpy())
                else:
                    acc = np.zeros(len(idx))
                    cnt = np.zeros(len(idx))
                    for back in (1, 2, 3):
                        keys = list(zip([p] * len(idx), (d - pd.Timedelta(days=back)).tolist()))
                        v = daily_resid.reindex(
                            pd.MultiIndex.from_tuples(keys, names=["state", "forecast_date"])).to_numpy()
                        ok = ~np.isnan(v)
                        acc[ok] += v[ok]
                        cnt[ok] += 1
                    per_partner.append(np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan))
            stacked = np.vstack(per_partner)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                vals[idx] = np.nanmean(stacked, axis=0)
        frame[col] = vals
    return frame


def feature_matrix(frame, variant, dataset, states, medians=None):
    """Build the corrector design matrix. Returns (X, feature_names, medians).
    NaNs are median-filled from `medians` (train medians when given, else
    computed from this frame). Region is one-hot with fixed categories."""
    frame = frame.copy()
    onehot = pd.get_dummies(frame["state"], prefix="region")
    for s in states:
        if f"region_{s}" not in onehot:
            onehot[f"region_{s}"] = 0
    onehot = onehot[[f"region_{s}" for s in states]].astype(float)
    cols = {"horizon": frame["horizon"].astype(float),
            "dow": frame["dow"].astype(float),
            "is_weekend": frame["is_weekend"].astype(float)}
    if variant == "bias_only":
        keep = ["horizon"]
    elif variant == "bias_calendar":
        keep = ["horizon", "dow", "is_weekend"]
    elif variant == "bias_calendar_atlantic":
        keep = ["horizon", "dow", "is_weekend", "lag1_partner", "lag3_partner"]
        cols["lag1_partner"] = frame["lag1_partner"].astype(float)
        cols["lag3_partner"] = frame["lag3_partner"].astype(float)
    else:
        raise ValueError(f"unknown variant {variant}")
    X = pd.concat([onehot] + [cols[k] for k in keep], axis=1)
    if medians is None:
        medians = X.median(numeric_only=True)
    X = X.fillna(medians)
    return X, list(X.columns), medians
