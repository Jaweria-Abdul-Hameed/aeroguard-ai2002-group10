import math

import numpy as np
import pytest

from aeroguard.config import QUANTILES
from aeroguard.metrics import (
    coverage,
    interval_metrics,
    late_rate,
    mae,
    mean_width,
    nasa_score_mean,
    nasa_score_sum,
    pinball,
    point_metrics,
    rmse,
)


def test_rmse_and_mae_hand_computed() -> None:
    y = [0, 0]
    yhat = [3, 4]
    assert rmse(y, yhat) == pytest.approx(math.sqrt(12.5), rel=1e-12, abs=1e-12)
    assert mae(y, yhat) == pytest.approx(3.5, rel=1e-12, abs=1e-12)
    assert isinstance(rmse(y, yhat), float)
    assert isinstance(mae(y, yhat), float)


def test_nasa_score_hand_computed_and_sum_vs_mean() -> None:
    expected_e_minus_1 = math.e - 1.0

    # d = yhat - y = -13 -> exp(13 / 13) - 1 = e - 1
    assert nasa_score_sum([13.0], [0.0]) == pytest.approx(expected_e_minus_1, rel=1e-12)
    assert nasa_score_mean([13.0], [0.0]) == pytest.approx(expected_e_minus_1, rel=1e-12)

    # d = yhat - y = +10 -> exp(10 / 10) - 1 = e - 1
    assert nasa_score_sum([0.0], [10.0]) == pytest.approx(expected_e_minus_1, rel=1e-12)
    assert nasa_score_mean([0.0], [10.0]) == pytest.approx(expected_e_minus_1, rel=1e-12)

    # d = 0 -> 0
    assert nasa_score_sum([25.0], [25.0]) == pytest.approx(0.0, abs=1e-15)
    assert nasa_score_mean([25.0], [25.0]) == pytest.approx(0.0, abs=1e-15)

    # Combined d = [-13, 0, +10]: sum = 2 * (e - 1), mean = 2 * (e - 1) / 3
    y = np.array([13, 25, 0], dtype=np.int64)
    yhat = np.array([0, 25, 10], dtype=np.int64)
    assert nasa_score_sum(y, yhat) == pytest.approx(2.0 * expected_e_minus_1, rel=1e-12)
    assert nasa_score_mean(y, yhat) == pytest.approx(2.0 * expected_e_minus_1 / 3.0, rel=1e-12)


def test_late_rate_fraction_and_zero_boundary() -> None:
    # d = yhat - y = [-1, 0, 2] -> only d = 2 > 0 is late -> 1/3 (d = 0 is NOT late)
    y = np.array([10.0, 20.0, 30.0])
    yhat = np.array([9.0, 20.0, 32.0])
    rate = late_rate(y, yhat)
    assert rate == pytest.approx(1.0 / 3.0, rel=1e-12, abs=1e-12)
    assert 0.0 <= rate <= 1.0

    assert late_rate([10.0, 10.0], [5.0, 10.0]) == 0.0
    assert late_rate([10.0, 10.0], [10.1, 15.0]) == 1.0


def test_coverage_inclusive_boundaries_and_mean_width() -> None:
    lo = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    hi = np.array([20.0, 22.0, 20.0, 20.0, 20.0])
    # Covered: 10.0 (== lo), 15.0 (interior), 20.0 (== hi); Excluded: 9.99, 20.01
    y = np.array([10.0, 15.0, 20.0, 9.99, 20.01])

    assert coverage(y, lo, hi) == pytest.approx(3.0 / 5.0, rel=1e-12, abs=1e-12)
    # Widths: [10, 12, 10, 10, 10] -> mean = 52 / 5 = 10.4
    assert mean_width(lo, hi) == pytest.approx(10.4, rel=1e-12, abs=1e-12)


def test_pinball_hand_computed_and_multi_quantile() -> None:
    # tau = 0.1: y=1, yhat=0 -> 0.1; y=0, yhat=1 -> 0.9
    assert pinball([1.0], [[0.0]], [0.1]) == pytest.approx(0.1, rel=1e-12, abs=1e-12)
    assert pinball([0.0], [[1.0]], [0.1]) == pytest.approx(0.9, rel=1e-12, abs=1e-12)

    # Combined 2 samples x 2 quantiles [0.1, 0.5]:
    # Sample 0 (y=1, q=[0, 2]):
    #   tau=0.1: diff=1 -> 0.1
    #   tau=0.5: diff=-1 -> 0.5
    # Sample 1 (y=0, q=[1, 0]):
    #   tau=0.1: diff=-1 -> 0.9
    #   tau=0.5: diff=0 -> 0.0
    # Mean over 4 entries = (0.1 + 0.5 + 0.9 + 0.0) / 4 = 0.375
    y = np.array([1.0, 0.0])
    q_mat = np.array([[0.0, 2.0], [1.0, 0.0]])
    assert pinball(y, q_mat, [0.1, 0.5]) == pytest.approx(0.375, rel=1e-12, abs=1e-12)

    # Default quantiles argument uses config.QUANTILES (K = 7)
    y_default = np.array([10.0, 20.0])
    q_default = np.zeros((2, len(QUANTILES)))
    expected = float(np.mean(y_default[:, None] * np.asarray(QUANTILES)[None, :]))
    assert pinball(y_default, q_default) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_point_metrics_and_interval_metrics_dicts() -> None:
    y = np.array([10.0, 20.0, 30.0])
    yhat = np.array([9.0, 20.0, 32.0])
    y_uncapped = np.array([10.0, 20.0, 50.0])

    pm = point_metrics(y, yhat)
    assert set(pm.keys()) == {
        "n",
        "rmse",
        "mae",
        "nasa_score_sum",
        "nasa_score_mean",
        "late_rate",
    }
    assert type(pm["n"]) is int
    assert pm["n"] == 3
    assert pm["rmse"] == pytest.approx(rmse(y, yhat))
    assert pm["mae"] == pytest.approx(mae(y, yhat))
    assert pm["nasa_score_sum"] == pytest.approx(nasa_score_sum(y, yhat))
    assert pm["nasa_score_mean"] == pytest.approx(nasa_score_mean(y, yhat))
    assert pm["late_rate"] == pytest.approx(1.0 / 3.0)

    pm_uncapped = point_metrics(y, yhat, y_uncapped=y_uncapped)
    assert "rmse_uncapped" in pm_uncapped
    assert pm_uncapped["rmse_uncapped"] == pytest.approx(rmse(y_uncapped, yhat))

    lo = np.array([8.0, 18.0, 23.0])
    hi = np.array([12.0, 20.0, 29.0])
    im = interval_metrics(y, lo, hi)
    assert set(im.keys()) == {"coverage", "mean_width"}
    assert im["coverage"] == pytest.approx(2.0 / 3.0)
    assert im["mean_width"] == pytest.approx(4.0)


def test_metrics_validation_errors_on_shape_mismatch_and_empty_inputs() -> None:
    # Mismatched lengths
    for fn in (rmse, mae, nasa_score_sum, nasa_score_mean, late_rate, mean_width, point_metrics):
        with pytest.raises(ValueError):
            fn([1.0, 2.0], [1.0])

    with pytest.raises(ValueError):
        coverage([1.0, 2.0], [0.0, 0.0], [2.0])
    with pytest.raises(ValueError):
        coverage([1.0, 2.0], [0.0], [2.0, 2.0])
    with pytest.raises(ValueError):
        interval_metrics([1.0, 2.0], [0.0], [2.0, 2.0])
    with pytest.raises(ValueError):
        point_metrics([1.0, 2.0], [1.0, 2.0], y_uncapped=[1.0])

    # Empty inputs
    for fn in (rmse, mae, nasa_score_sum, nasa_score_mean, late_rate, mean_width, point_metrics):
        with pytest.raises(ValueError):
            fn([], [])
    with pytest.raises(ValueError):
        coverage([], [], [])
    with pytest.raises(ValueError):
        interval_metrics([], [], [])

    # Non-1D inputs for 1D functions
    with pytest.raises(ValueError):
        rmse(np.zeros((2, 1)), np.zeros((2, 1)))
    with pytest.raises(ValueError):
        rmse(1.0, 2.0)

    # Pinball shape and quantile validation errors
    with pytest.raises(ValueError):
        pinball([], np.empty((0, 1)), [0.1])
    with pytest.raises(ValueError):
        pinball([1.0, 2.0], [0.0, 0.0], [0.1])
    with pytest.raises(ValueError):
        pinball([1.0, 2.0], np.zeros((3, 1)), [0.1])
    with pytest.raises(ValueError):
        pinball([1.0, 2.0], np.zeros((2, 2)), [0.1])
    with pytest.raises(ValueError):
        pinball([1.0, 2.0], np.zeros((2, 0)), [])
    with pytest.raises(ValueError):
        pinball([1.0, 2.0], np.zeros((2, 1)), [-0.1])
    with pytest.raises(ValueError):
        pinball([1.0, 2.0], np.zeros((2, 1)), [1.1])
