"""Candidate-specific uncertainty calibration (improvement 3).

Consistent PBC-style rule, stated once and enforced in code: calibration
parameters are fitted on VALIDATION residuals only, are specific to the
candidate model whose residuals produced them, and are evaluated for
coverage/CRPS on a period untouched by the calibration. Fitting on the
evaluation period, or transferring another model's calibration, is refused
by the CLI (scripts/calibrate_v7.py) rather than merely discouraged.

Method: additive quantile correction per horizon (optionally per region).
For nominal central interval level L (e.g. 0.80), the correction offsets are
the (1-L)/2 and 1-(1-L)/2 quantiles of validation residuals
(actual - predicted) at each horizon; the calibrated interval for a new
prediction p is [p + q_lo, p + q_hi]. A small quantile grid is stored so
CRPS can be approximated by integrating pinball loss over quantile levels.

Torch-free (numpy/pandas) so calibration and scoring are unit-testable and
runnable on saved prediction files without a GPU.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_LEVELS = (0.5, 0.8, 0.9, 0.95)
# Quantile grid for CRPS approximation (pinball integral over tau in (0,1)).
CRPS_TAUS = np.round(np.arange(0.05, 1.0, 0.05), 2)


def _residuals(frame):
    """Finite (actual - predicted) residuals with state/horizon keys."""
    frame = frame.loc[np.isfinite(frame.actual) & np.isfinite(frame.predicted)]
    if not len(frame):
        raise ValueError("No finite actual/predicted pairs to calibrate on")
    return frame.assign(residual=frame.actual - frame.predicted)


def fit_calibration(validation_frame, levels=DEFAULT_LEVELS, per_region=False,
                    model_name=None, calibration_period="validation"):
    """Fit additive quantile corrections on validation residuals ONLY.

    ``validation_frame``: predictions frame with columns
    state, horizon, actual, predicted (the repo predictions contract).
    Returns a JSON-serialisable dict. ``calibration_period`` is recorded so
    evaluation can refuse to score the calibration period itself.
    """
    frame = _residuals(validation_frame)
    groups = {}
    keys = frame.groupby(["state", "horizon"]) if per_region else frame.groupby("horizon")
    for key, group in keys:
        name = f"{key[0]}|{key[1]}" if per_region else str(key)
        residuals = group.residual.to_numpy(dtype=float)
        groups[name] = {
            "n": int(len(residuals)),
            "bias": float(np.median(residuals)),
            "quantiles": {f"{tau:.2f}": float(np.quantile(residuals, tau))
                          for tau in CRPS_TAUS},
        }
    return {"method": "additive_quantile_pbc", "model": model_name,
            "calibration_period": calibration_period,
            "per_region": bool(per_region),
            "levels": [float(level) for level in levels],
            "groups": groups}


def _group(calibration, state, horizon):
    name = f"{state}|{horizon}" if calibration["per_region"] else str(horizon)
    if name not in calibration["groups"]:
        raise ValueError(f"No calibration group for {name!r}; calibration was "
                         "fitted for a different candidate/period layout")
    return calibration["groups"][name]


def _quantile(group, tau):
    taus = np.array(sorted(float(k) for k in group["quantiles"]))
    values = np.array([group["quantiles"][f"{t:.2f}"] for t in taus])
    return float(np.interp(tau, taus, values))


def apply_calibration(calibration, frame):
    """Add interval columns lo_<level>/hi_<level> and median correction."""
    out = frame.copy()
    out["predicted_median"] = [
        p + _group(calibration, s, h)["bias"]
        for s, h, p in zip(out.state, out.horizon, out.predicted)]
    for level in calibration["levels"]:
        lo_tau, hi_tau = (1 - level) / 2, 1 - (1 - level) / 2
        out[f"lo_{int(level * 100)}"] = [
            p + _quantile(_group(calibration, s, h), lo_tau)
            for s, h, p in zip(out.state, out.horizon, out.predicted)]
        out[f"hi_{int(level * 100)}"] = [
            p + _quantile(_group(calibration, s, h), hi_tau)
            for s, h, p in zip(out.state, out.horizon, out.predicted)]
    return out


def pinball_loss(actual, quantile_forecast, tau):
    diff = np.asarray(actual, dtype=float) - np.asarray(quantile_forecast, dtype=float)
    return np.maximum(tau * diff, (tau - 1) * diff)


def crps_from_quantiles(calibration, frame):
    """Mean CRPS (MW) approximated as 2 * integral of pinball loss over tau."""
    frame = _residuals(frame)
    losses = []
    for tau in CRPS_TAUS:
        q = np.array([p + _quantile(_group(calibration, s, h), float(tau))
                      for s, h, p in zip(frame.state, frame.horizon, frame.predicted)])
        losses.append(pinball_loss(frame.actual.to_numpy(), q, float(tau)).mean())
    trapz = getattr(np, 'trapezoid', None) or np.trapz  # numpy<2 compat
    return float(2 * trapz(losses, CRPS_TAUS))


def evaluate_calibration(calibration, frame, evaluation_period):
    """Coverage/width/CRPS on an untouched period.

    Refuses to evaluate on the calibration period itself: coverage measured
    where the quantiles were fitted is not evidence of calibration.
    """
    if evaluation_period == calibration["calibration_period"]:
        raise ValueError(
            f"Refusing to evaluate calibration on its own fitting period "
            f"({evaluation_period!r}); use an untouched period")
    scored = _residuals(frame)
    applied = apply_calibration(calibration, scored)
    report = {"model": calibration.get("model"),
              "calibration_period": calibration["calibration_period"],
              "evaluation_period": evaluation_period,
              "n": int(len(scored)),
              "crps_mw": crps_from_quantiles(calibration, scored),
              "mae_mw": float(np.abs(scored.residual).mean()),
              "median_corrected_mae_mw": float(
                  np.abs(applied.actual - applied.predicted_median).mean()),
              "intervals": {}}
    for level in calibration["levels"]:
        lo, hi = applied[f"lo_{int(level * 100)}"], applied[f"hi_{int(level * 100)}"]
        report["intervals"][f"{int(level * 100)}"] = {
            "nominal_coverage": float(level),
            "empirical_coverage": float(((applied.actual >= lo) & (applied.actual <= hi)).mean()),
            "mean_width_mw": float((hi - lo).mean()),
        }
    return report


def save_calibration(calibration, path):
    Path(path).write_text(json.dumps(calibration, indent=2), encoding="utf-8")


def load_calibration(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
