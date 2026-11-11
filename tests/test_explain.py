"""Tests for explainability and attribution methods (SPEC §11, §13).

Verifies:
- SHAP TreeExplainer attributions correctly rank informative features on LightGBM.
- Feature attributions aggregate by sensor according to summary statistics.
- Top-k feature attribution extraction formats direction text and metadata.
- CNN permutation importance on an untrained model returns finite scores for each sensor.
- CNN occlusion on an ignored channel with zeroed weights yields approximately 0 change.
- Input validation and dimension checks raise appropriate ValueErrors.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import torch

from aeroguard.config import FEATURES_14, SEED
from aeroguard.explain import (
    aggregate_by_sensor,
    cnn_occlusion,
    cnn_permutation_importance,
    lgbm_shap_values,
    top_k_contributions,
)
from aeroguard.models.cnn import QuantileCNN


def test_lgbm_shap_ranks_informative_feature_first() -> None:
    """SHAP values on synthetic data rank the sole ground-truth driver first."""
    rng = np.random.default_rng(SEED)
    n_samples = 120
    x_mat = rng.standard_normal((n_samples, 4))
    cols = ["feat_0", "feat_1", "feat_2", "feat_3"]
    df = pd.DataFrame(x_mat, columns=cols)

    # Ground truth: only feat_0 has strong linear effect
    y = 20.0 * df["feat_0"].to_numpy() + 0.05 * rng.standard_normal(n_samples)

    reg = lgb.LGBMRegressor(n_estimators=25, random_state=SEED, verbose=-1)
    reg.fit(df, y)

    # Test with LGBMRegressor wrapper
    shap_vals = lgbm_shap_values(reg, df)
    assert isinstance(shap_vals, np.ndarray)
    assert shap_vals.shape == (n_samples, 4)

    mean_abs = np.abs(shap_vals).mean(axis=0)
    assert int(np.argmax(mean_abs)) == 0
    # feat_0 should clearly dominate the other random noise features
    assert mean_abs[0] > 5.0 * np.max(mean_abs[1:])

    # Test with raw Booster instance
    shap_booster = lgbm_shap_values(reg.booster_, df)
    assert np.allclose(shap_vals, shap_booster, atol=1e-5)


def test_aggregate_by_sensor_sums_columns() -> None:
    """Sensor aggregation correctly sums all 4 summary statistics per sensor."""
    cols = [
        "sensor_2_mean",
        "sensor_2_std",
        "sensor_2_slope",
        "sensor_2_last",
        "sensor_3_mean",
        "sensor_3_std",
        "sensor_3_slope",
        "sensor_3_last",
    ]
    vals = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]

    agg = aggregate_by_sensor(vals, cols)
    assert isinstance(agg, pd.Series)
    assert list(agg.index) == ["sensor_2", "sensor_3"]
    assert pytest.approx(float(agg["sensor_2"])) == 10.0
    assert pytest.approx(float(agg["sensor_3"])) == 100.0

    # Also test 2D array input (N samples x F columns)
    mat_2d = np.tile(vals, (20, 1))
    agg_2d = aggregate_by_sensor(mat_2d, cols)
    assert pytest.approx(float(agg_2d["sensor_2"])) == 10.0
    assert pytest.approx(float(agg_2d["sensor_3"])) == 100.0


def test_top_k_contributions_ordering_and_metadata() -> None:
    """Top-k extraction sorts by |value| descending and attaches sensor metadata."""
    cols = [
        "sensor_2_mean",
        "sensor_11_mean",
        "sensor_4_last",
        "sensor_12_std",
    ]
    shap_row = [0.15, -6.50, 3.20, -0.05]

    top = top_k_contributions(shap_row, cols, k=3)
    assert len(top) == 3

    # Rank 1: sensor_11_mean (|value| = 6.50, negative -> decreases RUL)
    assert top[0]["feature"] == "sensor_11_mean"
    assert top[0]["sensor"] == "sensor_11"
    assert top[0]["symbol"] == "Ps30"
    assert pytest.approx(top[0]["value"]) == -6.50
    assert top[0]["direction"] == "decreases RUL"
    assert "HPC outlet" in top[0]["description"]

    # Rank 2: sensor_4_last (|value| = 3.20, positive -> increases RUL)
    assert top[1]["feature"] == "sensor_4_last"
    assert top[1]["sensor"] == "sensor_4"
    assert top[1]["symbol"] == "T50"
    assert pytest.approx(top[1]["value"]) == 3.20
    assert top[1]["direction"] == "increases RUL"

    # Rank 3: sensor_2_mean (|value| = 0.15, positive)
    assert top[2]["feature"] == "sensor_2_mean"
    assert top[2]["symbol"] == "T24"
    assert pytest.approx(top[2]["value"]) == 0.15
    assert top[2]["direction"] == "increases RUL"


def test_cnn_permutation_importance_untrained_finite() -> None:
    """CNN permutation importance on an untrained model returns finite values for each sensor."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    model = QuantileCNN(n_features=14)
    model.eval()

    n_samples = 30
    x_seq = rng.standard_normal((n_samples, 30, 14)).astype(np.float32)
    y_true = rng.uniform(10.0, 110.0, size=n_samples)

    scores = cnn_permutation_importance(
        model,
        x_seq,
        y_true,
        FEATURES_14,
        repeats=2,
        seed=SEED,
    )

    assert isinstance(scores, pd.Series)
    assert len(scores) == 14
    assert list(scores.index) == FEATURES_14
    assert np.all(np.isfinite(scores.to_numpy()))


def test_cnn_occlusion_ignored_channel_gives_zero_change() -> None:
    """Occlusion of a channel the model ignores (zero weights) gives ~ 0 change."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    model = QuantileCNN(n_features=14)
    model.eval()

    # Zero out all weights for channel 2 (sensor_4 in FEATURES_14) in the first conv layer
    with torch.no_grad():
        model.backbone.net[0].weight.data[:, 2, :].zero_()

    # A random standardized sequence window
    x_win = rng.standard_normal((30, 14)).astype(np.float32)
    # Ensure channel 2 has distinct non-zero values
    x_win[:, 2] = 2.5

    occ = cnn_occlusion(model, x_win, FEATURES_14)
    assert isinstance(occ, pd.Series)
    assert len(occ) == 14
    assert list(occ.index) == FEATURES_14

    # sensor_4 (channel 2) has zero weight, so occluding it must produce exactly/near zero change
    assert abs(float(occ["sensor_4"])) < 1e-5

    # At least some active channels should produce non-zero change
    active_changes = [abs(float(occ[ch])) for ch in FEATURES_14 if ch != "sensor_4"]
    assert any(c > 1e-4 for c in active_changes)


def test_explain_validation_errors() -> None:
    """Test validation errors on invalid inputs across explain functions."""
    # lgbm_shap_values: non-2D
    with pytest.raises(ValueError, match="2D matrix"):
        lgbm_shap_values(None, np.ones((5, 5, 5)))

    # lgbm_shap_values: empty
    with pytest.raises(ValueError, match="non-empty"):
        lgbm_shap_values(None, np.empty((0, 4)))

    # aggregate_by_sensor: empty columns
    with pytest.raises(ValueError, match="must not be empty"):
        aggregate_by_sensor([1.0], [])

    # aggregate_by_sensor: length mismatch
    with pytest.raises(ValueError, match="does not match"):
        aggregate_by_sensor([1.0, 2.0], ["s1"])

    # top_k_contributions: k < 1
    with pytest.raises(ValueError, match="k must be >= 1"):
        top_k_contributions([1.0], ["s1"], k=0)

    # top_k_contributions: length mismatch
    with pytest.raises(ValueError, match="does not match"):
        top_k_contributions([1.0, 2.0], ["s1"], k=1)

    # cnn_permutation_importance: repeats < 1
    model = QuantileCNN(n_features=14)
    with pytest.raises(ValueError, match="repeats must be >= 1"):
        cnn_permutation_importance(model, np.ones((5, 30, 14)), np.ones(5), FEATURES_14, repeats=0)

    # cnn_permutation_importance: feature mismatch
    with pytest.raises(ValueError, match="does not match"):
        cnn_permutation_importance(model, np.ones((5, 30, 14)), np.ones(5), ["f1"])

    # cnn_occlusion: invalid shape
    with pytest.raises(ValueError, match="must have shape"):
        cnn_occlusion(model, np.ones((5, 10, 30, 14)), FEATURES_14)
