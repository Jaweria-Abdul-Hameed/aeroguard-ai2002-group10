import math

import numpy as np
import pytest

from aeroguard.calibration import apply_lower_quantile_shifts
from aeroguard.config import (
    ACTIONS,
    MEDIAN_INDEX,
    PLAN_THRESHOLD,
    PULL_THRESHOLD,
    QUANTILES,
    R_MAX,
    R_MIN,
    SEED,
)
from aeroguard.decision import (
    action_from_rul,
    decision_quantile,
    decision_rul,
    explain_tau,
    true_action,
)

_PULL, _PLAN, _SAFE = ACTIONS
_ACTION_ORDER = {_PULL: 0, _PLAN: 1, _SAFE: 2}
_LOWER_TAUS = tuple(float(q) for q in QUANTILES[: MEDIAN_INDEX + 1])


def test_decision_quantile_values_and_clamping() -> None:
    assert decision_quantile(1.0) == pytest.approx(0.5)
    assert decision_quantile(3.0) == pytest.approx(0.25)
    assert decision_quantile(9.0) == pytest.approx(0.1)
    assert decision_quantile(19.0) == pytest.approx(0.05)
    assert decision_quantile(20.0) == pytest.approx(0.05)
    assert decision_quantile(50.0) == pytest.approx(0.05)
    assert decision_quantile(5.0) == pytest.approx(1.0 / 6.0)


@pytest.mark.parametrize(
    "bad_r",
    [0.9999, 0.0, -1.0, -25.0, float("nan"), float("inf"), float("-inf")],
)
def test_decision_quantile_invalid_r_raises_value_error(bad_r: float) -> None:
    with pytest.raises(ValueError):
        decision_quantile(bad_r)
    with pytest.raises(ValueError):
        explain_tau(bad_r)


def test_decision_quantile_bool_raises_type_error() -> None:
    with pytest.raises(TypeError):
        decision_quantile(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        explain_tau(False)  # type: ignore[arg-type]


def test_action_boundaries_scalar_and_vectorised() -> None:
    # Scalar boundary checks required by SPEC §10 and T025.
    assert action_from_rul(0.0) == _PULL
    assert action_from_rul(-3.5) == _PULL
    assert action_from_rul(float(PULL_THRESHOLD)) == _PULL
    assert action_from_rul(15.0) == _PULL
    assert action_from_rul(15.01) == _PLAN
    assert action_from_rul(float(PLAN_THRESHOLD)) == _PLAN
    assert action_from_rul(40.0) == _PLAN
    assert action_from_rul(40.01) == _SAFE
    assert action_from_rul(125.0) == _SAFE

    assert isinstance(action_from_rul(15.0), str)
    assert true_action(0.0) == _PULL
    assert true_action(15.0) == _PULL
    assert true_action(15.01) == _PLAN
    assert true_action(40.0) == _PLAN
    assert true_action(40.01) == _SAFE

    # Vectorised 1D and 2D inputs preserve shape and return Unicode string arrays.
    values = np.array([0.0, 15.0, 15.01, 40.0, 40.01], dtype=float)
    expected = np.array([_PULL, _PULL, _PLAN, _PLAN, _SAFE])
    out_pred = action_from_rul(values)
    out_true = true_action(values)
    assert isinstance(out_pred, np.ndarray)
    assert isinstance(out_true, np.ndarray)
    assert out_pred.shape == (5,)
    assert out_true.shape == (5,)
    np.testing.assert_array_equal(out_pred, expected)
    np.testing.assert_array_equal(out_true, expected)

    grid_2d = np.array([[0.0, 15.01], [40.0, 40.01]], dtype=float)
    out_2d = action_from_rul(grid_2d)
    assert out_2d.shape == (2, 2)
    np.testing.assert_array_equal(out_2d, np.array([[_PULL, _PLAN], [_PLAN, _SAFE]]))

    empty_out = action_from_rul([])
    assert isinstance(empty_out, np.ndarray)
    assert empty_out.shape == (0,)


def test_decision_rul_exact_knots_and_hand_computed_interpolation() -> None:
    lower_curve = {
        0.05: np.array([10.0, 0.0, 30.0]),
        0.10: np.array([20.0, 5.0, 35.0]),
        0.25: np.array([35.0, 20.0, 50.0]),
        0.50: np.array([60.0, 45.0, 80.0]),
    }

    np.testing.assert_allclose(decision_rul(lower_curve, R=1.0), lower_curve[0.50])
    np.testing.assert_allclose(decision_rul(lower_curve, R=3.0), lower_curve[0.25])
    np.testing.assert_allclose(decision_rul(lower_curve, R=9.0), lower_curve[0.10])
    np.testing.assert_allclose(decision_rul(lower_curve, R=19.0), lower_curve[0.05])
    np.testing.assert_allclose(decision_rul(lower_curve, R=20.0), lower_curve[0.05])

    # R = 5 -> tau* = 1/6 between 0.10 and 0.25: fraction = (1/6 - 0.10) / (0.25 - 0.10) = 4/9.
    frac = (1.0 / 6.0 - 0.10) / (0.25 - 0.10)
    expected_r5 = lower_curve[0.10] + frac * (lower_curve[0.25] - lower_curve[0.10])
    actual_r5 = decision_rul(lower_curve, R=5.0)
    np.testing.assert_allclose(actual_r5, expected_r5, rtol=0.0, atol=1e-12)

    # Unsorted insertion order and string-keyed JSON-like curves must give identical outputs.
    unsorted_curve = {
        0.50: lower_curve[0.50],
        0.05: lower_curve[0.05],
        0.25: lower_curve[0.25],
        0.10: lower_curve[0.10],
    }
    str_curve = {f"{k:.2f}": v for k, v in lower_curve.items()}
    np.testing.assert_array_equal(decision_rul(unsorted_curve, R=5.0), actual_r5)
    np.testing.assert_array_equal(decision_rul(str_curve, R=5.0), actual_r5)  # type: ignore[arg-type]


def test_decision_rul_matches_rowwise_np_interp_and_is_monotone_in_r() -> None:
    rng = np.random.default_rng(SEED)
    n_rows = 250
    raw = rng.uniform(0.0, 125.0, size=(n_rows, len(_LOWER_TAUS)))
    # Include rows with zero-clipped flats and tied quantiles near boundaries before sorting.
    raw[:20, :2] = 0.0
    raw[20:40, :] = 15.0
    raw[40:60, 1:3] = 40.0
    raw = np.sort(raw, axis=1)

    lower_curve = {tau: raw[:, idx] for idx, tau in enumerate(_LOWER_TAUS)}
    r_grid = np.unique(
        np.concatenate(
            [
                np.linspace(R_MIN, R_MAX, 77),
                np.array([1.0, 2.0, 3.0, 5.0, 8.0, 9.0, 10.0, 15.0, 19.0, 20.0]),
            ]
        )
    )

    taus_asc = np.asarray(_LOWER_TAUS, dtype=np.float64)
    prev_rul: np.ndarray | None = None
    prev_ranks: np.ndarray | None = None

    for r_val in r_grid:
        tau_star = decision_quantile(float(r_val))
        dec = decision_rul(lower_curve, float(r_val))
        assert dec.shape == (n_rows,)
        assert dec.dtype == np.float64

        ref = np.array([np.interp(tau_star, taus_asc, row) for row in raw], dtype=np.float64)
        np.testing.assert_allclose(dec, ref, rtol=0.0, atol=1e-12)

        acts = action_from_rul(dec)
        ranks = np.array([_ACTION_ORDER[str(a)] for a in acts], dtype=int)

        if prev_rul is not None and prev_ranks is not None:
            assert np.all(dec <= prev_rul)
            assert np.all(ranks <= prev_ranks)

        prev_rul = dec
        prev_ranks = ranks


def test_calibration_curve_integration_and_explain_tau() -> None:
    q_mat = np.array(
        [
            [8.0, 12.0, 18.0, 25.0, 32.0, 40.0, 48.0],
            [35.0, 42.0, 50.0, 62.0, 74.0, 85.0, 95.0],
        ],
        dtype=float,
    )
    shifts = {0.05: 2.0, 0.10: 1.5, 0.25: 1.0}
    curve = apply_lower_quantile_shifts(q_mat, shifts, quantiles=QUANTILES)

    rul_r1 = decision_rul(curve, R=1.0)
    rul_r9 = decision_rul(curve, R=9.0)
    np.testing.assert_allclose(rul_r1, [25.0, 62.0])
    np.testing.assert_allclose(rul_r9, [10.5, 40.5])
    assert list(action_from_rul(rul_r9)) == [_PULL, _SAFE]

    text_default = explain_tau(5.0)
    assert isinstance(text_default, str)
    assert "5" in text_default
    assert f"{decision_quantile(5.0):.2f}" in text_default
    assert f"{1.0 - decision_quantile(5.0):.1%}" in text_default
    assert text_default.endswith(".")
    assert "\n" not in text_default

    text_clamped = explain_tau(20.0)
    assert "20" in text_clamped
    assert "0.05" in text_clamped
    assert "95.0%" in text_clamped


def test_decision_validation_errors() -> None:
    valid_curve = {tau: np.array([10.0, 20.0]) for tau in _LOWER_TAUS}

    with pytest.raises(ValueError):
        decision_rul(valid_curve, R=0.5)
    with pytest.raises(TypeError):
        decision_rul([valid_curve[t] for t in _LOWER_TAUS], R=5.0)  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        decision_rul({0.05: np.array([1.0]), 0.10: np.array([2.0])}, R=5.0)
    with pytest.raises(ValueError):
        decision_rul({**valid_curve, 0.50: np.array([10.0, 20.0, 30.0])}, R=5.0)
    with pytest.raises(ValueError):
        decision_rul({tau: np.array([]) for tau in _LOWER_TAUS}, R=5.0)
    with pytest.raises(ValueError):
        decision_rul({tau: np.array([[1.0, 2.0]]) for tau in _LOWER_TAUS}, R=5.0)
    with pytest.raises(ValueError):
        decision_rul({**valid_curve, 0.10: np.array([10.0, float("nan")])}, R=5.0)
    with pytest.raises(ValueError):
        decision_rul(
            {**valid_curve, "0.100000": np.array([5.0, 6.0])},  # type: ignore[dict-item]
            R=5.0,
        )

    for bad_rul in (float("nan"), float("inf"), [10.0, float("nan")]):
        with pytest.raises(ValueError):
            action_from_rul(bad_rul)
        with pytest.raises(ValueError):
            true_action(bad_rul)

    for bool_rul in (True, [True, False]):
        with pytest.raises(TypeError):
            action_from_rul(bool_rul)
        with pytest.raises(TypeError):
            true_action(bool_rul)

    assert math.isclose(decision_quantile(R_MIN), 0.5)
