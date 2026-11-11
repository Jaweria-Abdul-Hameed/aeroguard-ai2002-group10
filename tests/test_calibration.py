import math

import numpy as np
import pytest

from aeroguard.calibration import (
    apply_cqr_interval,
    apply_lower_quantile_shifts,
    fit_cqr_interval,
    fit_lower_quantile_shifts,
)
from aeroguard.config import CQR_ALPHA, MEDIAN_INDEX, QUANTILES, SEED, TARGET_COVERAGE
from aeroguard.metrics import coverage

_LOWER_TAUS = tuple(float(q) for q in QUANTILES[:MEDIAN_INDEX])
_MEDIAN_TAU = float(QUANTILES[MEDIAN_INDEX])


def test_cqr_narrow_and_wide_intervals_on_standard_normal() -> None:
    rng = np.random.default_rng(SEED)
    n_calib = 5000
    n_eval = 20000
    y_calib = rng.standard_normal(n_calib)
    y_eval = rng.standard_normal(n_eval)
    med_eval = np.zeros(n_eval, dtype=float)

    # Deliberately narrow [-0.5, 0.5] must expand (s > 0) to reach ~0.80 coverage.
    s_narrow = fit_cqr_interval(
        y_calib,
        np.full(n_calib, -0.5),
        np.full(n_calib, 0.5),
        alpha=CQR_ALPHA,
    )
    assert s_narrow > 0.0
    lo_narrow, hi_narrow = apply_cqr_interval(
        np.full(n_eval, -0.5),
        med_eval,
        np.full(n_eval, 0.5),
        s_narrow,
        clip_zero=False,
    )
    cov_narrow = coverage(y_eval, lo_narrow, hi_narrow)
    assert abs(cov_narrow - TARGET_COVERAGE) <= 0.02
    assert np.all(lo_narrow <= med_eval)
    assert np.all(med_eval <= hi_narrow)

    # Deliberately too-wide [-3.0, 3.0] must shrink (s < 0) and still hit ~0.80 coverage.
    s_wide = fit_cqr_interval(
        y_calib,
        np.full(n_calib, -3.0),
        np.full(n_calib, 3.0),
        alpha=CQR_ALPHA,
    )
    assert s_wide < 0.0
    lo_wide, hi_wide = apply_cqr_interval(
        np.full(n_eval, -3.0),
        med_eval,
        np.full(n_eval, 3.0),
        s_wide,
        clip_zero=False,
    )
    cov_wide = coverage(y_eval, lo_wide, hi_wide)
    assert abs(cov_wide - TARGET_COVERAGE) <= 0.02
    assert np.all(lo_wide <= med_eval)
    assert np.all(med_eval <= hi_wide)


def test_cqr_default_clip_zero_and_median_envelope() -> None:
    rng = np.random.default_rng(SEED + 1)
    n_calib = 5000
    n_eval = 20000
    offset = 20.0
    y_calib = offset + rng.standard_normal(n_calib)
    y_eval = offset + rng.standard_normal(n_eval)
    med_eval = np.full(n_eval, offset)

    # Default clip_zero=True preserves ~0.80 coverage on positive RUL-scale targets.
    s_narrow = fit_cqr_interval(
        y_calib,
        np.full(n_calib, offset - 0.5),
        np.full(n_calib, offset + 0.5),
    )
    lo_n, hi_n = apply_cqr_interval(
        np.full(n_eval, offset - 0.5),
        med_eval,
        np.full(n_eval, offset + 0.5),
        s_narrow,
    )
    assert abs(coverage(y_eval, lo_n, hi_n) - TARGET_COVERAGE) <= 0.02
    assert np.all(lo_n >= 0.0)
    assert np.all(lo_n <= med_eval)
    assert np.all(med_eval <= hi_n)

    # Near-zero RUL stress test: clipping at 0 + median envelope when s is large or inverted.
    q_low = np.array([2.0, 10.0, 5.0])
    q_med = np.array([4.0, 12.0, 5.0])
    q_high = np.array([6.0, 14.0, 5.0])

    # Large positive s pushes q_low - s negative -> clipped at 0.0.
    lo_pos, hi_pos = apply_cqr_interval(q_low, q_med, q_high, s=8.0)
    np.testing.assert_allclose(lo_pos, [0.0, 2.0, 0.0])
    np.testing.assert_allclose(hi_pos, [14.0, 22.0, 13.0])
    assert np.all(lo_pos <= q_med)
    assert np.all(q_med <= hi_pos)

    # Large negative s would cross q_low - s > q_high + s without median clamping.
    lo_neg, hi_neg = apply_cqr_interval(q_low, q_med, q_high, s=-10.0)
    np.testing.assert_allclose(lo_neg, q_med)
    np.testing.assert_allclose(hi_neg, q_med)
    assert np.all(lo_neg <= q_med)
    assert np.all(q_med <= hi_neg)

    # Even if raw q_med < 0, default clip_zero=True preserves 0 <= lo <= hi.
    lo_subzero, hi_subzero = apply_cqr_interval([-5.0], [-2.0], [-1.0], s=-1.0)
    assert lo_subzero[0] == 0.0
    assert hi_subzero[0] == 0.0
    assert lo_subzero[0] <= hi_subzero[0]


def test_lower_quantile_shifts_normal_empirical_rates_and_monotonicity() -> None:
    rng = np.random.default_rng(SEED + 2)
    n_calib = 5000
    n_eval = 20000

    # Heterogeneous model predictions with slight bias and noise so quantiles vary per sample.
    x_calib = rng.normal(0.0, 0.5, size=n_calib)
    x_eval = rng.normal(0.0, 0.5, size=n_eval)
    y_calib = x_calib + rng.standard_normal(n_calib)
    y_eval = x_eval + rng.standard_normal(n_eval)

    raw_offsets = np.array([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3], dtype=float)
    q_calib = x_calib[:, None] + raw_offsets[None, :]
    q_eval = x_eval[:, None] + raw_offsets[None, :]

    shifts = fit_lower_quantile_shifts(y_calib, q_calib, quantiles=QUANTILES)
    assert list(shifts.keys()) == list(_LOWER_TAUS)

    lower_curve = apply_lower_quantile_shifts(
        q_eval,
        shifts,
        quantiles=QUANTILES,
        clip_zero=False,
    )
    expected_keys = [*_LOWER_TAUS, _MEDIAN_TAU]
    assert list(lower_curve.keys()) == expected_keys
    np.testing.assert_array_equal(lower_curve[_MEDIAN_TAU], q_eval[:, MEDIAN_INDEX])

    for tau in _LOWER_TAUS:
        emp_below = float(np.mean(y_eval < lower_curve[tau]))
        assert abs(emp_below - tau) <= 0.02

    for q_lo, q_hi in zip(expected_keys, expected_keys[1:], strict=False):
        assert np.all(lower_curve[q_lo] <= lower_curve[q_hi])


def test_lower_quantile_shifts_default_clip_zero_monotonicity_and_json_keys() -> None:
    # Construct raw predictions and shifts that would cross and drop below 0.
    q_mat = np.array(
        [
            [2.0, 4.0, 8.0, 10.0, 12.0, 15.0, 18.0],
            [-3.0, -1.0, 1.0, 3.0, 6.0, 9.0, 12.0],
            [-5.0, -4.0, -2.0, -1.0, 1.0, 3.0, 5.0],
        ],
        dtype=float,
    )
    # Intentional shifts causing q~_0.10 > q~_0.25 and q~_0.25 > q50 before enforcement.
    shifts = {0.05: -3.0, 0.10: -10.0, 0.25: -5.0}
    curve = apply_lower_quantile_shifts(q_mat, shifts, quantiles=QUANTILES)

    expected_keys = [*_LOWER_TAUS, _MEDIAN_TAU]
    assert list(curve.keys()) == expected_keys
    for key in expected_keys:
        assert curve[key].shape == (3,)
        assert np.all(curve[key] >= 0.0)

    # Row 0: med=10; q~_0.25=min(13,10)=10; q~_0.10=min(14,10)=10; q~_0.05=min(5,10)=5.
    # Row 1: med=3;  q~_0.25=min(6,3)=3;   q~_0.10=min(9,3)=3;   q~_0.05=min(0,3)=0.
    # Row 2: med=-1; downward min yields (-2, -1, -1, -1) -> all clipped to 0.
    np.testing.assert_allclose(curve[0.50], [10.0, 3.0, 0.0])
    np.testing.assert_allclose(curve[0.25], [10.0, 3.0, 0.0])
    np.testing.assert_allclose(curve[0.10], [10.0, 3.0, 0.0])
    np.testing.assert_allclose(curve[0.05], [5.0, 0.0, 0.0])

    for q_lo, q_hi in zip(expected_keys, expected_keys[1:], strict=False):
        assert np.all(curve[q_lo] <= curve[q_hi])

    # String-keyed JSON shifts dict must behave identically.
    str_shifts = {f"{k:.2f}": v for k, v in shifts.items()}
    curve_from_str = apply_lower_quantile_shifts(q_mat, str_shifts, quantiles=QUANTILES)
    for key in expected_keys:
        np.testing.assert_array_equal(curve[key], curve_from_str[key])


def test_hand_computed_finite_sample_higher_quantile() -> None:
    # n = 9 calibration samples; alpha = 0.20 -> ceil(10 * 0.80) / 9 = 8 / 9.
    # Sorted scores [0..8]: level 8/9 * (9-1) = 7.111 -> method="higher" picks index 8 (value 8.0),
    # whereas method="linear" would interpolate ~7.111.
    y = np.zeros(9, dtype=float)
    q_low = np.zeros(9, dtype=float)
    q_high = -np.arange(9, dtype=float)  # y - q_high = [0, 1, 2, ..., 8]
    s = fit_cqr_interval(y, q_low, q_high, alpha=CQR_ALPHA)
    expected_level = min(1.0, math.ceil(10 * (1.0 - CQR_ALPHA)) / 9)
    assert s == pytest.approx(float(np.quantile(np.arange(9.0), expected_level, method="higher")))
    assert s == pytest.approx(8.0)

    # Lower shifts on n = 9: D_i = q_tau - y = [0, 1, ..., 8].
    # tau = 0.05 -> ceil(10 * 0.95) / 9 = 10/9 -> capped at 1.0 -> 8.0.
    # tau = 0.10 -> ceil(10 * 0.90) / 9 = 9/9 = 1.0 -> 8.0.
    # tau = 0.25 -> ceil(10 * 0.75) / 9 = 8/9 -> 8.0 (higher) vs 7.111 (linear).
    q_mat = np.tile(np.arange(9, dtype=float)[:, None], (1, len(QUANTILES)))
    shifts = fit_lower_quantile_shifts(y, q_mat, quantiles=QUANTILES)
    assert shifts[0.05] == pytest.approx(8.0)
    assert shifts[0.10] == pytest.approx(8.0)
    assert shifts[0.25] == pytest.approx(8.0)


def test_calibration_validation_errors() -> None:
    with pytest.raises(ValueError):
        fit_cqr_interval([], [], [])
    with pytest.raises(ValueError):
        fit_cqr_interval([1.0, 2.0], [0.5], [1.5, 2.5])
    with pytest.raises(ValueError):
        fit_cqr_interval([1.0, np.nan], [0.5, 1.5], [1.5, 2.5])
    with pytest.raises(ValueError):
        fit_cqr_interval([1.0, 2.0], [0.5, 1.5], [1.5, 2.5], alpha=0.0)
    with pytest.raises(ValueError):
        fit_cqr_interval([1.0, 2.0], [0.5, 1.5], [1.5, 2.5], alpha=1.0)

    with pytest.raises(ValueError):
        apply_cqr_interval([1.0], [2.0, 3.0], [4.0], 0.5)
    with pytest.raises(ValueError):
        apply_cqr_interval([1.0], [2.0], [4.0], float("inf"))
    with pytest.raises(TypeError):
        apply_cqr_interval([1.0], [2.0], [4.0], True)  # type: ignore[arg-type]

    q_valid = np.zeros((3, len(QUANTILES)), dtype=float)
    with pytest.raises(ValueError):
        fit_lower_quantile_shifts([1.0, 2.0], q_valid)
    with pytest.raises(ValueError):
        fit_lower_quantile_shifts([1.0, 2.0, 3.0], np.zeros((3, 2)), quantiles=(0.50, 0.90))
    with pytest.raises(ValueError):
        fit_lower_quantile_shifts([1.0, 2.0, 3.0], np.zeros((3, 2)), quantiles=(0.10, 0.10))

    with pytest.raises(TypeError):
        apply_lower_quantile_shifts(q_valid, [("0.05", 0.0)])  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        apply_lower_quantile_shifts(q_valid, {0.05: 0.0, 0.10: 0.0})
    with pytest.raises(ValueError):
        apply_lower_quantile_shifts(
            np.zeros((3, 3)),
            {0.10: 0.0, 0.25: 0.0},
            quantiles=(0.10, 0.25, 0.90),
        )
    with pytest.raises(ValueError):
        apply_lower_quantile_shifts(q_valid, {0.05: float("nan"), 0.10: 0.0, 0.25: 0.0})
