"""Issue-time information availability for day-grouped (dynamic) forecasting.

Audit finding this module corrects: the v7 dynamic runner groups regions by
local forecast date, but forecasts are issued at 23:00 LOCAL time, so issue
times span 01:30-06:00 UTC across Canada. A recipient region issuing early
(e.g. Newfoundland) could therefore receive, through message passing, a
neighbour's observations from intervals that had not completed at the
recipient's issuance. Node presence also depended on retrospective sample
eligibility (all 24 future targets existing), which is not knowable at
issuance.

The corrected (availability-safe) protocol defined here:

- A source region's history interval [t, t+1h) may enter a recipient's
  forecast only if the interval completes at or before the recipient's
  issue time. ``source_cutoffs`` computes, per (recipient, source) pair,
  how many of the source's history steps satisfy that rule.
- Node presence for message passing is decided from issue-time information
  only: the source must have at least ``min_observed`` observed demand
  values inside the recipient-available part of its history. Future target
  availability plays no part.
- Missing outcomes are masked separately for scoring/training loss
  (``outcome_mask`` / ``masked_mae``); sample inclusion never requires
  future targets to exist.

This module is deliberately torch-free (numpy/pandas only) so the protocol
logic is unit-testable without a GPU stack. The torch model consumes the
cutoff/presence arrays produced here. The published v7 path does not import
this module unless the ``availability_safe`` config flag is on, so published
results remain reproducible byte-for-byte.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def issue_time_utc(forecast_date, timezone, issue_hour=23):
    """UTC issue timestamp (naive, matching repo convention) for one region.

    Forecasts for local day ``forecast_date`` are issued at ``issue_hour``:00
    local time on the previous local day.
    """
    date = pd.Timestamp(forecast_date).normalize()
    issue_local = (date - pd.Timedelta(days=1)).tz_localize(timezone) \
        + pd.Timedelta(hours=issue_hour)
    return issue_local.tz_convert("UTC").tz_localize(None)


def issue_times_utc(forecast_date, states, timezones, issue_hour=23):
    """(N,) datetime64[ns] UTC issue times, one per state, for a forecast date."""
    return np.array([issue_time_utc(forecast_date, timezones[s], issue_hour)
                     for s in states], dtype="datetime64[ns]")


def source_cutoffs(issue_utc, history_hours=24):
    """Available history steps per (recipient, source) pair.

    ``issue_utc``: (N,) datetime64 UTC issue times for one grouped forecast
    date. Each source's history is ``history_hours`` hourly intervals ending
    at its own issue time: step k (0-based) is the interval
    [issue - (H-k)h, issue - (H-k-1)h), completing at issue - (H-k-1)h.

    Returns int64 (N, N): entry [i, j] = number of source j's history steps
    whose interval completes at or before recipient i's issue time, clipped
    to [0, history_hours]. Diagonal entries equal ``history_hours`` (a region
    always sees its own completed history).
    """
    issue = np.asarray(issue_utc, dtype="datetime64[ns]")
    if issue.ndim != 1:
        raise ValueError("issue_utc must be a 1-D array of issue times")
    # delta[i, j] = recipient issue - source issue, in hours.
    delta_h = (issue[:, None] - issue[None, :]) / np.timedelta64(1, "h")
    # Step k completes at source_issue - (H-k-1)h <= recipient_issue
    #   <=> k <= H - 1 + delta_h   =>   count = floor(H + delta_h), clipped.
    counts = np.floor(history_hours + delta_h).astype(np.int64)
    return np.clip(counts, 0, history_hours)


def availability_mask(cutoffs, history_hours=24):
    """Bool (N_recipient, N_source, H): step k of source j usable by recipient i."""
    cutoffs = np.asarray(cutoffs)
    steps = np.arange(history_hours)[None, None, :]
    return steps < cutoffs[:, :, None]


def mask_inputs_for_recipient(x, recipient, cutoffs, observed_cols=()):
    """Copy of day-grouped inputs with unavailable source steps removed.

    ``x``: (N_source, H, F) inputs for one grouped date (single sample) or
    (B, N_source, H, F). Steps of source j at or beyond
    ``cutoffs[recipient, j]`` are zeroed, and any ``observed_cols`` channels
    are zeroed there too (they already are, since the whole step is zeroed;
    the parameter documents which channels carry observation masks).
    The recipient's own row is unchanged (its cutoff is the full history).
    """
    x = np.asarray(x)
    single = x.ndim == 3
    xb = x[None] if single else x
    if xb.ndim != 4:
        raise ValueError("x must be (N, H, F) or (B, N, H, F)")
    mask = availability_mask(cutoffs, history_hours=xb.shape[2])[recipient]
    out = xb * mask[None, :, :, None].astype(xb.dtype)
    return out[0] if single else out


def presence_from_history(observed_demand, cutoffs, min_observed=12):
    """Issue-time node presence per (recipient, source) pair.

    ``observed_demand``: (N_source, H) or (B, N_source, H) bool/float demand
    observation mask. Presence [.., i, j] is True iff source j has at least
    ``min_observed`` observed demand values among the steps available to
    recipient i. Depends only on history observable at issuance -- never on
    future targets.
    """
    obs = np.asarray(observed_demand) > 0
    single = obs.ndim == 2
    ob = obs[None] if single else obs
    if ob.ndim != 3:
        raise ValueError("observed_demand must be (N, H) or (B, N, H)")
    mask = availability_mask(cutoffs, history_hours=ob.shape[2])  # (N, N, H)
    # counts[b, i, j] = observed steps of source j available to recipient i
    counts = np.einsum("bjh,ijh->bij", ob.astype(np.int64), mask.astype(np.int64))
    present = counts >= int(min_observed)
    return present[0] if single else present


def outcome_mask(actual):
    """Bool mask of scoreable target hours: finite actuals only.

    Missing outcomes are excluded from loss/scoring through this mask
    instead of excluding the whole sample retrospectively.
    """
    return np.isfinite(np.asarray(actual, dtype=float))


def masked_mae(actual, predicted, mask=None):
    """MAE over finite actuals (or an explicit mask); NaN if nothing scoreable."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    keep = outcome_mask(actual) if mask is None else np.asarray(mask, dtype=bool)
    if not keep.any():
        return float("nan")
    return float(np.abs(actual[keep] - predicted[keep]).mean())
