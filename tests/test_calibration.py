"""Candidate-specific calibration (item 3): validation-fit, untouched scoring."""
import numpy as np
import pandas as pd

from src.evaluation.calibration import (
    apply_calibration, crps_from_quantiles, evaluate_calibration, fit_calibration)


def _frame(n_days=400, bias=30.0, spread=100.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(n_days):
        for horizon in range(1, 25):
            predicted = 1000.0 + 10 * horizon
            actual = predicted + bias + rng.normal(0, spread)
            rows.append({"state": "ON", "horizon": horizon,
                         "actual": actual, "predicted": predicted})
    return pd.DataFrame(rows)


def test_coverage_on_untouched_period_is_near_nominal():
    calibration = fit_calibration(_frame(seed=0), model_name="candidate")
    report = evaluate_calibration(calibration, _frame(seed=1),
                                  evaluation_period="test2025")
    cov80 = report["intervals"]["80"]["empirical_coverage"]
    assert 0.74 < cov80 < 0.86
    assert report["intervals"]["80"]["mean_width_mw"] > 0
    assert np.isfinite(report["crps_mw"]) and report["crps_mw"] > 0
    # Median bias correction removes most of the +30 MW systematic bias.
    assert report["median_corrected_mae_mw"] < report["mae_mw"]


def test_refuses_to_evaluate_on_calibration_period():
    calibration = fit_calibration(_frame(seed=0))
    try:
        evaluate_calibration(calibration, _frame(seed=0),
                             evaluation_period="validation")
    except ValueError:
        pass
    else:
        raise AssertionError("scoring calibration on its fitting period must refuse")


def test_intervals_bracket_median_and_widen_with_level():
    calibration = fit_calibration(_frame(seed=0))
    applied = apply_calibration(calibration, _frame(n_days=2, seed=2))
    assert (applied.lo_95 <= applied.lo_80).all()
    assert (applied.hi_80 <= applied.hi_95).all()
    assert (applied.lo_80 <= applied.predicted_median).all()
    assert (applied.predicted_median <= applied.hi_80).all()


def test_crps_rewards_sharper_correct_forecasts():
    sharp = fit_calibration(_frame(spread=20.0, seed=0))
    wide = fit_calibration(_frame(spread=200.0, seed=0))
    frame = _frame(spread=20.0, seed=3)
    assert crps_from_quantiles(sharp, frame) < crps_from_quantiles(wide, frame)
