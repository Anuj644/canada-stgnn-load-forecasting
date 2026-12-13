"""Availability-safe protocol: a neighbour observation after the recipient's
issue time must never enter the recipient's inputs."""
import numpy as np
import pandas as pd

from src.data.availability import (
    availability_mask, issue_time_utc, issue_times_utc, mask_inputs_for_recipient,
    masked_mae, outcome_mask, presence_from_history, source_cutoffs)
from src.data.regional_timezones import TIMEZONES

STATES = list(TIMEZONES)  # AB BC NB NL NS ON PE QC


def test_issue_times_span_utc_on_july_10_2024():
    issues = issue_times_utc("2024-07-10", STATES, TIMEZONES)
    by_state = dict(zip(STATES, pd.DatetimeIndex(issues)))
    # Documented audit example: NL 01:30 UTC ... BC 06:00 UTC (issue on Jul 9 local).
    assert by_state["NL"] == pd.Timestamp("2024-07-10 01:30")
    assert by_state["BC"] == pd.Timestamp("2024-07-10 06:00")
    assert by_state["NS"] - by_state["NL"] == pd.Timedelta(minutes=30)
    assert by_state["QC"] - by_state["NB"] == pd.Timedelta(hours=1)


def test_cutoffs_diagonal_full_and_late_neighbour_truncated():
    issues = issue_times_utc("2024-07-10", STATES, TIMEZONES)
    cut = source_cutoffs(issues, history_hours=24)
    assert (np.diag(cut) == 24).all()
    nl, bc = STATES.index("NL"), STATES.index("BC")
    # BC issues 4.5h after NL: BC intervals completing by NL's issuance are
    # those ending <= 01:30 UTC; BC history ends 06:00 UTC, so the last
    # 5 steps (completing 02:00..06:00) are unavailable -> 19 usable steps.
    assert cut[nl, bc] == 19
    # The reverse direction loses nothing: NL's whole history is complete
    # before BC issues.
    assert cut[bc, nl] == 24


def test_neighbour_observation_after_recipient_issue_cannot_enter_inputs():
    issues = issue_times_utc("2024-07-10", STATES, TIMEZONES)
    cut = source_cutoffs(issues, history_hours=24)
    nl, bc = STATES.index("NL"), STATES.index("BC")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(len(STATES), 24, 4)).astype("float32")
    sentinel = 1.0e6
    x[bc, 19:, :] = sentinel  # BC steps completing after NL's issuance
    masked = mask_inputs_for_recipient(x, recipient=nl, cutoffs=cut)
    assert not (masked == sentinel).any()
    assert (masked[bc, 19:, :] == 0).all()
    # Available BC steps and NL's own row are untouched.
    np.testing.assert_array_equal(masked[bc, :19], x[bc, :19])
    np.testing.assert_array_equal(masked[nl], x[nl])


def test_availability_mask_matches_cutoffs():
    cut = np.array([[24, 19], [24, 24]])
    mask = availability_mask(cut, history_hours=24)
    assert mask.shape == (2, 2, 24)
    assert mask[0, 1].sum() == 19 and not mask[0, 1, 19:].any()
    assert mask[1].all()


def test_presence_uses_only_issue_time_history():
    # Source 1 has 12 observed values, but 5 of them sit in steps unavailable
    # to recipient 0 (cutoff 19): presence for recipient 0 must be False even
    # though the full history would pass the >=12 rule retrospectively.
    obs = np.zeros((2, 24), dtype=bool)
    obs[0, :] = True
    obs[1, 12:24] = True  # 12 observed, steps 19..23 unavailable to recipient 0
    cut = np.array([[24, 19], [24, 24]])
    present = presence_from_history(obs, cut, min_observed=12)
    assert present[0, 0] and not present[0, 1]
    assert present[1, 1]


def test_outcome_mask_and_masked_mae_ignore_missing_targets():
    actual = np.array([100.0, np.nan, 120.0])
    predicted = np.array([110.0, 999.0, 100.0])
    np.testing.assert_array_equal(outcome_mask(actual), [True, False, True])
    assert masked_mae(actual, predicted) == 15.0
    assert np.isnan(masked_mae([np.nan], [1.0]))


def test_issue_time_winter_offsets():
    # Standard time: NL UTC-3:30, issue 23:00 local Jan 9 -> 02:30 UTC Jan 10.
    assert issue_time_utc("2024-01-10", "America/St_Johns") == pd.Timestamp("2024-01-10 02:30")
    assert issue_time_utc("2024-01-10", "America/Vancouver") == pd.Timestamp("2024-01-10 07:00")
