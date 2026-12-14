"""Daylight-saving target-slot mapping (improvement 6).

Explicit behaviour for 23/25-hour local days instead of exclusion:
actual target intervals map onto 24 hourly slots by local hour.
Spring-forward: the missing hour slot is NaN and masked out of
loss/scoring via outcome_mask. Fall-back: the repeated hour slot is
the mean of its two intervals. Dependency-free for unit testing.
"""
from __future__ import annotations

import numpy as np


def target_slots(local_hours):
    """Map a local day's actual target positions onto 24 hourly slots.

    ``local_hours``: local hour (0-23) of each actual target interval, in
    order; length 24 normally, 23 on spring-forward, 25 on fall-back.
    Returns (slot_of_position, positions_of_slot): slot_of_position[k] is the
    slot for actual position k; positions_of_slot[s] lists actual positions
    mapping to slot s (empty for the spring-forward missing hour, two entries
    for the fall-back repeated hour, which callers average).
    """
    positions = [[] for _ in range(24)]
    for k, hour in enumerate(local_hours):
        positions[int(hour)].append(k)
    return np.asarray(local_hours, dtype=np.int64), positions


def slot_actual(values, local_hours):
    """24-slot actuals from actual target values; NaN where a slot is absent,
    mean of the two intervals for a repeated fall-back hour."""
    _, positions = target_slots(local_hours)
    out = np.full(24, np.nan, dtype=np.float32)
    for slot, pos in enumerate(positions):
        if pos:
            vals = np.asarray(values, dtype=np.float32)[pos]
            out[slot] = np.nanmean(vals) if np.isfinite(vals).any() else np.nan
    return out


