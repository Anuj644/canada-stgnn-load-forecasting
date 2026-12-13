"""Graded per-observation data-quality channel (improvement 2).

The published protocol retains zero/extreme demand readings and audits them,
but the model only ever saw observation masks: a retained cold-snap peak and
an ordinary hour looked identical in kind. This module adds a graded quality
signal per history observation:

    0.0  ordinary observed value
    0.5  retained zero reading (possible, audited, unusual)
    1.0  extreme value beyond the region's training-fitted thresholds

Missing values get 0.0 here; the existing observation-mask channels already
distinguish missing from observed, so the quality channel grades only what
was actually observed.

Thresholds are fitted on TRAINING demand only (per region, quantile based)
and then frozen: applying them to validation/test history never looks at
validation/test distributions. Torch-free so it is unit-testable anywhere.
"""
from __future__ import annotations

import numpy as np

QUALITY_ORDINARY = 0.0
QUALITY_ZERO = 0.5
QUALITY_EXTREME = 1.0


def fit_quality_thresholds(train_demand_by_region, lower_q=0.001, upper_q=0.999):
    """Per-region extreme thresholds from training demand only.

    ``train_demand_by_region``: sequence of 1-D arrays of observed training
    demand (MW) per region, or a (n_regions, n) array with NaNs for missing.
    Returns dict with float64 ``lower``/``upper`` arrays (n_regions,).
    Regions with no finite training values raise: thresholds must never be
    silently invented.
    """
    lowers, uppers = [], []
    for region, values in enumerate(train_demand_by_region):
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if not v.size:
            raise ValueError(f"No finite training demand for region {region}")
        lo, hi = np.quantile(v, [lower_q, upper_q])
        # A degenerate (constant) training series would flag everything;
        # widen to the observed range so only true outliers grade extreme.
        if hi <= lo:
            lo, hi = float(v.min()), float(v.max())
        lowers.append(float(lo)); uppers.append(float(hi))
    return {"lower": np.asarray(lowers), "upper": np.asarray(uppers),
            "lower_q": float(lower_q), "upper_q": float(upper_q)}


def quality_channel(demand, nodes, thresholds):
    """Graded quality for history demand values.

    ``demand``: (n_samples, H) raw demand in MW (NaN = missing).
    ``nodes``: (n_samples,) region index per sample.
    Returns float32 (n_samples, H) with values in {0.0, 0.5, 1.0}.
    """
    demand = np.asarray(demand, dtype=float)
    nodes = np.asarray(nodes)
    if demand.ndim != 2 or demand.shape[0] != len(nodes):
        raise ValueError("demand must be (n_samples, H) matching nodes")
    lower = np.asarray(thresholds["lower"])[nodes, None]
    upper = np.asarray(thresholds["upper"])[nodes, None]
    observed = np.isfinite(demand)
    # Zero is its own audited category and takes precedence over the
    # below-threshold extreme grade; extremes grade the non-zero tails.
    zero = observed & (demand == 0)
    extreme = observed & ~zero & ((demand < lower) | (demand > upper))
    out = np.zeros(demand.shape, dtype=np.float32)
    out[zero] = QUALITY_ZERO
    out[extreme] = QUALITY_EXTREME
    return out
