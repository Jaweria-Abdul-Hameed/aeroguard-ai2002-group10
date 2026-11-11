"""Tests for operating-regime clustering and per-regime normalisation (aeroguard.regime).

Verifies SPEC §7.4, §13, and task T030 acceptance criteria:
- 6 synthetic well-separated blobs map to 6 clusters, each blob mapped to one ID.
- Regime centroids sorted deterministically by setting_1 then setting_3.
- Per-regime scaling gives mean ≈ 0 and std ≈ 1 within each regime on train data.
- Unseen regime-consistent rows get assigned to the correct cluster.
- Stable labels across multiple fits and seeds.
- Input validation and edge cases.
- Save and load roundtrip of fitted regime artifacts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import check_is_fitted
from sklearn.cluster import KMeans
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import StandardScaler

from aeroguard.config import SEED
from aeroguard.regime import (
    apply_regime_scalers,
    assign_regimes,
    compute_clustering_metrics,
    fit_regime_model,
    fit_regime_scalers,
    generate_regime_report,
    load_regime_models,
    main,
    save_regime_models,
)

# Canonical 6 cluster centers in C-MAPSS settings space
SYNTHETIC_CENTERS = np.array(
    [
        [0.0, 0.0005, 100.0],
        [10.0, 0.2505, 100.0],
        [20.0, 0.7005, 100.0],
        [25.0, 0.6205, 60.0],
        [35.0, 0.8405, 100.0],
        [42.0, 0.8405, 100.0],
    ],
    dtype=np.float64,
)


def _make_synthetic_blobs(
    n_per_blob: int = 50,
    noise_std: float = 0.01,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate 6 well-separated clusters in 3D settings space with sensor features."""
    rng = np.random.RandomState(seed)
    dfs: list[pd.DataFrame] = []
    true_labels: list[int] = []

    for blob_idx, center in enumerate(SYNTHETIC_CENTERS):
        noise = rng.normal(scale=noise_std, size=(n_per_blob, 3))
        settings_data = center + noise

        # Different means and stds for sensors in each regime
        feat_1 = rng.normal(loc=100.0 * (blob_idx + 1), scale=5.0, size=n_per_blob)
        feat_2 = rng.normal(loc=-50.0 * (blob_idx + 1), scale=2.5, size=n_per_blob)

        blob_df = pd.DataFrame(
            {
                "engine_id": [blob_idx + 1] * n_per_blob,
                "cycle": list(range(1, n_per_blob + 1)),
                "setting_1": settings_data[:, 0],
                "setting_2": settings_data[:, 1],
                "setting_3": settings_data[:, 2],
                "sensor_2": feat_1,
                "sensor_3": feat_2,
            }
        )
        dfs.append(blob_df)
        true_labels.extend([blob_idx] * n_per_blob)

    full_df = pd.concat(dfs, ignore_index=True)
    return full_df, np.array(true_labels)


def test_synthetic_blobs_six_clusters_mapped_to_stable_ids() -> None:
    """Verify 6 well-separated blobs produce 6 clusters with canonical setting_1 sorting."""
    train_df, true_labels = _make_synthetic_blobs(n_per_blob=60, noise_std=0.01, seed=42)

    settings_scaler, kmeans = fit_regime_model(train_df, n_clusters=6, random_state=SEED)
    assert isinstance(settings_scaler, StandardScaler)
    assert isinstance(kmeans, KMeans)
    check_is_fitted(settings_scaler)
    check_is_fitted(kmeans)

    assigned_df = assign_regimes(train_df, settings_scaler, kmeans)
    assert "regime" in assigned_df.columns
    assert len(assigned_df) == len(train_df)

    # Each synthetic blob must be assigned to exactly one unique regime ID
    assigned_regimes = assigned_df["regime"].to_numpy()
    unique_regimes = np.unique(assigned_regimes)
    assert len(unique_regimes) == 6
    assert list(unique_regimes) == [0, 1, 2, 3, 4, 5]

    for blob_idx in range(6):
        blob_mask = true_labels == blob_idx
        blob_regimes = np.unique(assigned_regimes[blob_mask])
        assert len(blob_regimes) == 1, f"Blob {blob_idx} split across regimes: {blob_regimes}"
        # Because centroids are sorted by setting_1 ascending:
        # blob 0 (setting_1=0) must be regime 0, ..., blob 5 (setting_1=42) must be regime 5
        assert blob_regimes[0] == blob_idx

    # Check that centroids in raw space match canonical centers within noise tolerance
    raw_centers = settings_scaler.inverse_transform(kmeans.cluster_centers_)
    np.testing.assert_allclose(raw_centers, SYNTHETIC_CENTERS, atol=0.1)


def test_per_regime_scaling_gives_zero_mean_unit_variance() -> None:
    """Verify fit_regime_scalers and apply_regime_scalers standardise features per regime."""
    train_df, _ = _make_synthetic_blobs(n_per_blob=100, noise_std=0.01, seed=42)
    features = ["sensor_2", "sensor_3"]

    settings_scaler, kmeans = fit_regime_model(train_df, n_clusters=6, random_state=SEED)
    assigned_df = assign_regimes(train_df, settings_scaler, kmeans)

    scalers = fit_regime_scalers(assigned_df, features)
    assert isinstance(scalers, dict)
    assert len(scalers) == 6
    for r in range(6):
        assert r in scalers
        assert isinstance(scalers[r], StandardScaler)
        check_is_fitted(scalers[r])

    scaled_df = apply_regime_scalers(assigned_df, scalers, features)

    # Features must be float32
    for col in features:
        assert scaled_df[col].dtype == np.float32

    # Non-feature columns must be preserved untouched
    pd.testing.assert_series_equal(scaled_df["engine_id"], assigned_df["engine_id"])
    pd.testing.assert_series_equal(scaled_df["cycle"], assigned_df["cycle"])
    pd.testing.assert_series_equal(scaled_df["regime"], assigned_df["regime"])
    pd.testing.assert_series_equal(scaled_df["setting_1"], assigned_df["setting_1"])

    # Within each regime, normalised feature mean must be ≈ 0 and std ≈ 1
    for r in range(6):
        regime_sub = scaled_df[scaled_df["regime"] == r]
        for col in features:
            col_mean = regime_sub[col].mean()
            col_std = regime_sub[col].std(ddof=0)
            assert abs(col_mean) < 1e-4, f"Regime {r} {col} mean = {col_mean} (expected ~0)"
            assert abs(col_std - 1.0) < 1e-4, f"Regime {r} {col} std = {col_std} (expected ~1)"


def test_unseen_regime_consistent_rows_assigned_correctly() -> None:
    """Verify unseen rows consistent with known regimes get assigned to the right cluster."""
    train_df, _ = _make_synthetic_blobs(n_per_blob=50, noise_std=0.01, seed=42)
    test_df, true_test_labels = _make_synthetic_blobs(n_per_blob=30, noise_std=0.02, seed=999)
    features = ["sensor_2", "sensor_3"]

    settings_scaler, kmeans = fit_regime_model(train_df, n_clusters=6, random_state=SEED)
    scalers = fit_regime_scalers(
        assign_regimes(train_df, settings_scaler, kmeans),
        features,
    )

    test_assigned = assign_regimes(test_df, settings_scaler, kmeans)
    predicted_regimes = test_assigned["regime"].to_numpy()

    # On clean well-separated blobs, assignment accuracy must be 100%
    np.testing.assert_array_equal(predicted_regimes, true_test_labels)

    # Scaling applied to unseen test rows
    test_scaled = apply_regime_scalers(test_assigned, scalers, features)
    for col in features:
        assert test_scaled[col].dtype == np.float32
        assert not test_scaled[col].isna().any()


def test_stable_labels_across_two_fits_with_same_seed() -> None:
    """Verify deterministic cluster ID assignment across two independent fits."""
    train_df, _ = _make_synthetic_blobs(n_per_blob=50, noise_std=0.01, seed=123)

    scaler1, km1 = fit_regime_model(train_df, n_clusters=6, random_state=42)
    scaler2, km2 = fit_regime_model(train_df, n_clusters=6, random_state=42)

    # Centroids and labels must be bitwise identical
    np.testing.assert_array_equal(km1.cluster_centers_, km2.cluster_centers_)
    np.testing.assert_array_equal(scaler1.mean_, scaler2.mean_)
    np.testing.assert_array_equal(scaler1.scale_, scaler2.scale_)

    # Across different initialization seeds on well-separated blobs,
    # canonical sorting by setting_1 then setting_3 produces identical cluster centers
    scaler3, km3 = fit_regime_model(train_df, n_clusters=6, random_state=7)
    np.testing.assert_allclose(km1.cluster_centers_, km3.cluster_centers_, atol=1e-5)

    df_pred1 = assign_regimes(train_df, scaler1, km1)
    df_pred3 = assign_regimes(train_df, scaler3, km3)
    np.testing.assert_array_equal(df_pred1["regime"].to_numpy(), df_pred3["regime"].to_numpy())


def test_regime_model_and_scalers_validation() -> None:
    """Verify input validation and error conditions."""
    df, _ = _make_synthetic_blobs(n_per_blob=10, seed=1)

    # Missing setting column in fit_regime_model
    bad_df = df.drop(columns=["setting_2"])
    with pytest.raises(KeyError, match="setting"):
        fit_regime_model(bad_df)

    # Too few rows
    with pytest.raises(ValueError, match="fewer than n_clusters"):
        fit_regime_model(df.iloc[:3], n_clusters=6)

    # Missing settings in assign_regimes
    scaler, km = fit_regime_model(df, n_clusters=6)
    with pytest.raises(KeyError, match="setting"):
        assign_regimes(bad_df, scaler, km)

    # Unfitted scaler
    unfitted_scaler = StandardScaler()
    with pytest.raises(NotFittedError):
        assign_regimes(df, unfitted_scaler, km)

    # fit_regime_scalers requires 'regime' column
    with pytest.raises(KeyError, match="regime"):
        fit_regime_scalers(df, ["sensor_2"])

    # fit_regime_scalers with empty features
    assigned = assign_regimes(df, scaler, km)
    with pytest.raises(ValueError, match="empty"):
        fit_regime_scalers(assigned, [])

    # fit_regime_scalers with missing feature
    with pytest.raises(KeyError, match="missing"):
        fit_regime_scalers(assigned, ["non_existent_sensor"])

    # apply_regime_scalers with unknown regime id
    scalers = fit_regime_scalers(assigned, ["sensor_2"])
    unseen_regime_df = assigned.copy()
    unseen_regime_df.loc[0, "regime"] = 99
    with pytest.raises(ValueError, match="No scaler found for regime 99"):
        apply_regime_scalers(unseen_regime_df, scalers, ["sensor_2"])

    # Empty DataFrame handled cleanly
    empty_df = assigned.iloc[:0].copy()
    empty_scaled = apply_regime_scalers(empty_df, scalers, ["sensor_2"])
    assert empty_scaled.empty
    assert empty_scaled["sensor_2"].dtype == np.float32


def test_save_and_load_regime_models(tmp_path: pytest.TempPathFactory) -> None:
    """Verify saving and reloading regime artifacts with joblib roundtrip."""
    train_df, _ = _make_synthetic_blobs(n_per_blob=20, seed=42)
    features = ["sensor_2", "sensor_3"]

    settings_scaler, kmeans = fit_regime_model(train_df, n_clusters=6, random_state=SEED)
    assigned_df = assign_regimes(train_df, settings_scaler, kmeans)
    scalers = fit_regime_scalers(assigned_df, features)

    save_dir = tmp_path / "models_test"
    saved_paths = save_regime_models(save_dir, settings_scaler, kmeans, scalers)
    assert len(saved_paths) == 3
    for p in saved_paths.values():
        assert p.exists()

    loaded_scaler, loaded_km, loaded_scalers = load_regime_models(save_dir)
    assert isinstance(loaded_scaler, StandardScaler)
    assert isinstance(loaded_km, KMeans)
    assert len(loaded_scalers) == 6

    # Verify loaded models yield identical predictions
    test_df, _ = _make_synthetic_blobs(n_per_blob=10, seed=99)
    pred_orig = assign_regimes(test_df, settings_scaler, kmeans)
    pred_loaded = assign_regimes(test_df, loaded_scaler, loaded_km)
    np.testing.assert_array_equal(pred_orig["regime"].to_numpy(), pred_loaded["regime"].to_numpy())

    scaled_orig = apply_regime_scalers(pred_orig, scalers, features)
    scaled_loaded = apply_regime_scalers(pred_loaded, loaded_scalers, features)
    pd.testing.assert_frame_equal(scaled_orig, scaled_loaded)


def test_compute_clustering_metrics_on_synthetic_data() -> None:
    """Verify compute_clustering_metrics returns expected schema and high silhouette score."""
    train_df, _ = _make_synthetic_blobs(n_per_blob=100, noise_std=0.01, seed=42)
    settings_scaler, kmeans = fit_regime_model(train_df, n_clusters=6, random_state=SEED)

    metrics = compute_clustering_metrics(
        df_train=train_df,
        settings_scaler=settings_scaler,
        kmeans=kmeans,
        sample_size=300,
        random_state=SEED,
        df_fd004=train_df,  # Use same data as proxy for transfer distance check
    )

    assert metrics["n_clusters"] == 6
    # On well-separated synthetic blobs, silhouette score should be extremely high (> 0.9)
    assert metrics["silhouette_score"] > 0.85
    assert len(metrics["cluster_sizes"]) == 6
    assert len(metrics["cluster_centroids_raw"]) == 6
    assert len(metrics["cluster_centroids_scaled"]) == 6
    assert "mean" in metrics["fd004_distance_stats"]
    assert metrics["fd004_distance_stats"]["mean"] >= 0.0


def test_generate_regime_report_end_to_end(tmp_path: pytest.TempPathFactory) -> None:
    """Verify generate_regime_report generates valid metrics, figures, and models."""
    metrics_file = tmp_path / "regime_fd002.json"
    figure_file = tmp_path / "regime_clusters_fd002.png"
    model_dir = tmp_path / "models_regime"

    res = generate_regime_report(
        subset="FD002",
        sample_size=500,  # fast sample for unit test
        metrics_path=metrics_file,
        figure_path=figure_file,
        save_models=True,
        model_dir=model_dir,
    )

    assert metrics_file.exists()
    assert figure_file.exists()
    assert figure_file.stat().st_size > 1000

    clustering = res["clustering"]
    assert clustering["n_clusters"] == 6
    assert clustering["silhouette_score"] > 0.8
    assert len(clustering["cluster_sizes"]) == 6
    assert len(clustering["cluster_centroids_raw"]) == 6

    # Verify saved model files
    assert (model_dir / "settings_scaler.joblib").exists()
    assert (model_dir / "kmeans.joblib").exists()
    assert (model_dir / "regime_scalers.joblib").exists()


def test_cli_main_report_flag(tmp_path: pytest.TempPathFactory) -> None:
    """Verify CLI entry point runs with --report and custom output paths."""
    metrics_file = tmp_path / "cli_regime.json"
    figure_file = tmp_path / "cli_fig.png"

    exit_code = main(
        [
            "--report",
            "--sample-size",
            "300",
            "--metrics-path",
            str(metrics_file),
            "--figure-path",
            str(figure_file),
        ]
    )

    assert exit_code == 0
    assert metrics_file.exists()
    assert figure_file.exists()


def test_apply_regime_scalers_handles_integer_columns() -> None:
    """Verify apply_regime_scalers does not raise LossySetitemError on integer columns."""
    df, _ = _make_synthetic_blobs(n_per_blob=30, noise_std=0.01, seed=42)
    settings_scaler, kmeans = fit_regime_model(df, n_clusters=6, random_state=SEED)
    assigned = assign_regimes(df, settings_scaler, kmeans)

    # Cast one sensor feature to int64 (like sensor_17 in raw NASA C-MAPSS)
    assigned["sensor_2"] = assigned["sensor_2"].astype(int)
    scalers = fit_regime_scalers(assigned, ["sensor_2", "sensor_3"])

    scaled = apply_regime_scalers(assigned, scalers, ["sensor_2", "sensor_3"])
    assert scaled["sensor_2"].dtype == np.float32
    assert scaled["sensor_3"].dtype == np.float32
    assert np.all(np.isfinite(scaled["sensor_2"]))


