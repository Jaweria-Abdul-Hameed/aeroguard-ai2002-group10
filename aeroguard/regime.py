"""Operating-regime detection and per-regime normalisation pipeline.

NASA C-MAPSS subsets FD002 and FD004 operate across six distinct flight conditions
characterised by three operational settings (altitude, Mach number, and throttle
resolver angle). This module implements K-Means regime clustering on standardised
settings and fits per-regime StandardScalers for sensor features (``docs/SPEC.md``
§7.4 and §13).

Pipeline stages:
1. Standardise 3 operating settings on the training split using ``StandardScaler``.
2. Fit ``KMeans(n_clusters=6, n_init=10, random_state=SEED)``.
3. Re-label regime clusters deterministically by sorting cluster centroids
   primarily by ``setting_1`` (altitude) and secondarily by ``setting_3`` (TRA).
4. Assign regime labels (0..5) to engine cycles.
5. Fit per-regime ``StandardScaler`` instances on the 14 informative sensors.
6. Normalise sensor features per-regime, removing operating condition variance.

CLI entry point:
    ``python -m aeroguard.regime --report``
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import matplotlib

if matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import check_is_fitted  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from aeroguard.config import (  # noqa: E402
    FEATURES_14,
    FIG_DPI,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    N_REGIMES,
    SEED,
    SETTINGS,
)
from aeroguard.data import filter_engines, get_splits, load_raw  # noqa: E402
from aeroguard.utils import ensure_dir, round_floats, update_json  # noqa: E402

logger = logging.getLogger(__name__)


def _validate_settings_columns(df: pd.DataFrame, settings: Sequence[str] = SETTINGS) -> list[str]:
    """Verify that required settings columns exist in the DataFrame.

    Args:
        df: Input DataFrame.
        settings: Sequence of setting column names.

    Returns:
        List of setting column names.

    Raises:
        KeyError: If any setting column is missing.
        ValueError: If ``settings`` is empty.
    """
    settings_list = list(settings)
    if not settings_list:
        raise ValueError("Settings column list cannot be empty.")
    missing = [c for c in settings_list if c not in df.columns]
    if missing:
        raise KeyError(f"DataFrame is missing required setting columns: {missing}")
    return settings_list


def _validate_feature_columns(df: pd.DataFrame, features: Sequence[str]) -> list[str]:
    """Verify that feature columns exist in the DataFrame.

    Args:
        df: Input DataFrame.
        features: Sequence of feature column names.

    Returns:
        List of feature column names.

    Raises:
        KeyError: If any feature column is missing.
        ValueError: If ``features`` is empty.
    """
    feature_list = list(features)
    if not feature_list:
        raise ValueError("Features sequence cannot be empty.")
    missing = [c for c in feature_list if c not in df.columns]
    if missing:
        raise KeyError(f"DataFrame is missing required feature columns: {missing}")
    return feature_list


def fit_regime_model(
    df_train: pd.DataFrame,
    n_clusters: int = N_REGIMES,
    random_state: int = SEED,
) -> tuple[StandardScaler, KMeans]:
    """Fit a settings scaler and deterministic K-Means regime detector on train data.

    The 3 operational settings are standardised on ``df_train``. A K-Means model
    is fitted with ``n_clusters``. To ensure regime IDs remain strictly stable
    and reproducible across operating environments, cluster centroids are sorted
    deterministically: primarily by ``setting_1`` (altitude) ascending, and
    secondarily by ``setting_3`` (TRA) ascending. The model's ``cluster_centers_``
    and ``labels_`` are reordered to match this canonical ordering.

    Args:
        df_train: Training DataFrame containing settings columns (``setting_1``,
            ``setting_2``, ``setting_3``).
        n_clusters: Number of operating regimes to detect (default: 6).
        random_state: Seed for K-Means random initialization.

    Returns:
        A tuple ``(settings_scaler, kmeans)`` where ``settings_scaler`` is the
        fitted ``StandardScaler`` on settings and ``kmeans`` is the fitted,
        canonically re-labelled ``KMeans`` estimator.

    Raises:
        ValueError: If ``df_train`` has fewer rows than ``n_clusters``.
        KeyError: If any setting column is missing from ``df_train``.
    """
    settings_cols = _validate_settings_columns(df_train)
    if len(df_train) < n_clusters:
        raise ValueError(
            f"df_train has {len(df_train)} rows, which is fewer than n_clusters ({n_clusters})."
        )

    settings_scaler = StandardScaler()
    scaled_settings = settings_scaler.fit_transform(df_train[settings_cols])

    kmeans = KMeans(
        n_clusters=n_clusters,
        n_init=10,
        random_state=random_state,
    )
    kmeans.fit(scaled_settings)

    # Sort cluster centroids deterministically by setting_1 (col 0) then setting_3 (col 2).
    # We invert transform centroids to raw coordinates and round to 4 decimals to prevent
    # 1e-16 floating point jitter in tie-breaking.
    raw_centers = np.round(settings_scaler.inverse_transform(kmeans.cluster_centers_), 4)
    # lexsort sorts primarily by raw_centers[:, 0], broken by raw_centers[:, 2]
    canonical_order = np.lexsort((raw_centers[:, 2], raw_centers[:, 0]))

    # Reorder cluster centers in the KMeans instance
    kmeans.cluster_centers_ = kmeans.cluster_centers_[canonical_order]

    # Re-label the training labels attribute to keep it consistent with predict
    if hasattr(kmeans, "labels_") and kmeans.labels_ is not None:
        inv_order = np.empty_like(canonical_order)
        inv_order[canonical_order] = np.arange(len(canonical_order))
        kmeans.labels_ = inv_order[kmeans.labels_]

    logger.info(
        "Fitted regime model: %d clusters sorted by setting_1 then setting_3.",
        n_clusters,
    )
    return settings_scaler, kmeans


def assign_regimes(
    df: pd.DataFrame,
    settings_scaler: StandardScaler,
    kmeans: KMeans,
) -> pd.DataFrame:
    """Assign operating regime IDs (0..k-1) to rows based on settings.

    Args:
        df: Input DataFrame containing the 3 operational settings.
        settings_scaler: Fitted ``StandardScaler`` for settings.
        kmeans: Fitted canonical ``KMeans`` estimator.

    Returns:
        A copy of ``df`` with an added integer column ``regime``.

    Raises:
        KeyError: If settings columns are missing.
        ValueError: If estimators are not fitted.
    """
    settings_cols = _validate_settings_columns(df)
    check_is_fitted(settings_scaler)
    check_is_fitted(kmeans)

    out = df.copy()
    if out.empty:
        out["regime"] = pd.Series(dtype=int)
        return out

    scaled_settings = settings_scaler.transform(out[settings_cols])
    regime_labels = kmeans.predict(scaled_settings)
    out["regime"] = regime_labels.astype(int)
    return out


def fit_regime_scalers(
    df_train: pd.DataFrame,
    features: Sequence[str] = FEATURES_14,
) -> dict[int, StandardScaler]:
    """Fit independent StandardScaler instances per operating regime on training data.

    Args:
        df_train: Training DataFrame with assigned ``regime`` column and ``features``.
        features: Sequence of sensor feature column names to normalise.

    Returns:
        Dictionary mapping each integer regime ID to its fitted ``StandardScaler``.

    Raises:
        KeyError: If ``regime`` or any feature column is missing.
        ValueError: If ``df_train`` is empty or ``features`` is empty.
    """
    if "regime" not in df_train.columns:
        raise KeyError("df_train must contain a 'regime' column (call assign_regimes first).")
    feature_cols = _validate_feature_columns(df_train, features)

    if df_train.empty:
        raise ValueError("Cannot fit regime scalers on an empty DataFrame.")

    regime_ids = sorted(df_train["regime"].unique())
    scalers: dict[int, StandardScaler] = {}

    for r in regime_ids:
        r_int = int(r)
        sub_df = df_train[df_train["regime"] == r]
        if sub_df.empty:
            continue
        scaler = StandardScaler()
        scaler.fit(sub_df[feature_cols])
        scalers[r_int] = scaler

    logger.info("Fitted per-regime scalers for regimes: %s", list(scalers.keys()))
    return scalers


def apply_regime_scalers(
    df: pd.DataFrame,
    scalers: Mapping[int, StandardScaler],
    features: Sequence[str] = FEATURES_14,
) -> pd.DataFrame:
    """Normalise sensor feature columns per operating regime using fitted scalers.

    Args:
        df: Input DataFrame with assigned ``regime`` column and ``features``.
        scalers: Mapping from integer regime ID to fitted ``StandardScaler``.
        features: Sequence of feature column names to normalise.

    Returns:
        Copy of ``df`` with ``features`` normalised to float32 according to each
        row's operating regime.

    Raises:
        KeyError: If ``regime`` or any feature column is missing.
        ValueError: If ``scalers`` is empty or any row has an unseen regime ID.
    """
    if "regime" not in df.columns:
        raise KeyError("DataFrame must contain a 'regime' column.")
    feature_cols = _validate_feature_columns(df, features)
    if not scalers:
        raise ValueError("scalers dictionary cannot be empty.")

    out = df.copy()
    if out.empty:
        for col in feature_cols:
            out[col] = out[col].astype(np.float32)
        return out

    unique_regimes = out["regime"].unique()
    for r in unique_regimes:
        r_int = int(r)
        if r_int not in scalers:
            raise ValueError(
                f"No scaler found for regime {r_int}. Available regimes: {sorted(scalers.keys())}"
            )
        mask = out["regime"] == r
        scaler = scalers[r_int]
        check_is_fitted(scaler)
        scaled_block = scaler.transform(out.loc[mask, feature_cols]).astype(
            np.float32, copy=False
        )
        out.loc[mask, feature_cols] = scaled_block

    for col in feature_cols:
        out[col] = out[col].astype(np.float32)

    return out


def save_regime_models(
    output_dir: str | Path,
    settings_scaler: StandardScaler,
    kmeans: KMeans,
    regime_scalers: Mapping[int, StandardScaler],
) -> dict[str, Path]:
    """Save fitted regime artifacts to disk with joblib.

    Artifacts saved:
    - ``settings_scaler.joblib``
    - ``kmeans.joblib``
    - ``regime_scalers.joblib``

    Args:
        output_dir: Destination directory.
        settings_scaler: Fitted settings StandardScaler.
        kmeans: Fitted KMeans estimator.
        regime_scalers: Mapping of regime ID to fitted StandardScaler.

    Returns:
        Dictionary mapping artifact name to saved file Path.
    """
    out_dir = ensure_dir(output_dir)
    p_settings = out_dir / "settings_scaler.joblib"
    p_kmeans = out_dir / "kmeans.joblib"
    p_scalers = out_dir / "regime_scalers.joblib"

    joblib.dump(settings_scaler, p_settings)
    joblib.dump(kmeans, p_kmeans)
    joblib.dump(dict(regime_scalers), p_scalers)

    return {
        "settings_scaler": p_settings,
        "kmeans": p_kmeans,
        "regime_scalers": p_scalers,
    }


def load_regime_models(
    model_dir: str | Path,
) -> tuple[StandardScaler, KMeans, dict[int, StandardScaler]]:
    """Load fitted regime artifacts from disk.

    Args:
        model_dir: Directory containing the joblib artifacts.

    Returns:
        Tuple ``(settings_scaler, kmeans, regime_scalers)``.

    Raises:
        FileNotFoundError: If any required artifact is missing.
    """
    m_dir = Path(model_dir)
    p_settings = m_dir / "settings_scaler.joblib"
    p_kmeans = m_dir / "kmeans.joblib"
    p_scalers = m_dir / "regime_scalers.joblib"

    for p in (p_settings, p_kmeans, p_scalers):
        if not p.exists():
            raise FileNotFoundError(f"Required regime artifact missing: {p}")

    settings_scaler: StandardScaler = joblib.load(p_settings)
    kmeans: KMeans = joblib.load(p_kmeans)
    regime_scalers: dict[int, StandardScaler] = joblib.load(p_scalers)

    return settings_scaler, kmeans, regime_scalers


def compute_clustering_metrics(
    df_train: pd.DataFrame,
    settings_scaler: StandardScaler,
    kmeans: KMeans,
    sample_size: int = 20000,
    random_state: int = SEED,
    df_fd004: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute silhouette score, cluster sizes, and assignment distances.

    Args:
        df_train: Training DataFrame with settings.
        settings_scaler: Fitted settings StandardScaler.
        kmeans: Fitted KMeans estimator.
        sample_size: Sample size for silhouette score evaluation (default: 20000).
        random_state: Seed for random subsampling.
        df_fd004: Optional FD004 DataFrame to evaluate transfer distances. If None,
            loads FD004 train data.

    Returns:
        Dictionary structured as the ``clustering`` block for ``regime_fd002.json``.
    """
    settings_cols = _validate_settings_columns(df_train)
    scaled_train = settings_scaler.transform(df_train[settings_cols])
    assigned_labels = kmeans.predict(scaled_train)

    # Compute silhouette score on a sample
    n_train = len(scaled_train)
    actual_sample_size = min(sample_size, n_train)
    rng = np.random.RandomState(random_state)
    sample_indices = rng.choice(n_train, size=actual_sample_size, replace=False)
    sil_score = float(
        silhouette_score(
            scaled_train[sample_indices],
            assigned_labels[sample_indices],
        )
    )

    # Cluster sizes
    counts = pd.Series(assigned_labels).value_counts().sort_index()
    cluster_sizes = {str(k): int(v) for k, v in counts.items()}

    # Centroids in raw and scaled units
    raw_centers = settings_scaler.inverse_transform(kmeans.cluster_centers_)
    scaled_centers = kmeans.cluster_centers_

    cluster_centroids_raw = [
        {
            "regime": int(i),
            "setting_1": float(raw_centers[i, 0]),
            "setting_2": float(raw_centers[i, 1]),
            "setting_3": float(raw_centers[i, 2]),
        }
        for i in range(len(raw_centers))
    ]

    cluster_centroids_scaled = [
        {
            "regime": int(i),
            "setting_1": float(scaled_centers[i, 0]),
            "setting_2": float(scaled_centers[i, 1]),
            "setting_3": float(scaled_centers[i, 2]),
        }
        for i in range(len(scaled_centers))
    ]

    # Evaluate distance stats on FD004
    if df_fd004 is None:
        try:
            df_fd004 = load_raw("FD004", "train")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load FD004 for distance stats: %s", exc)
            df_fd004 = None

    if df_fd004 is not None and not df_fd004.empty:
        scaled_fd004 = settings_scaler.transform(df_fd004[settings_cols])
        # transform on kmeans gives Euclidean distance to all cluster centers;
        # min across axis 1 gives distance to the nearest (assigned) centroid.
        dists = np.min(kmeans.transform(scaled_fd004), axis=1)
        fd004_stats = {
            "mean": float(np.mean(dists)),
            "std": float(np.std(dists)),
            "min": float(np.min(dists)),
            "max": float(np.max(dists)),
            "median": float(np.median(dists)),
            "p95": float(np.percentile(dists, 95)),
            "n_samples": int(len(dists)),
        }
    else:
        fd004_stats = {}

    return {
        "n_clusters": int(kmeans.n_clusters),
        "silhouette_score": sil_score,
        "sample_size_silhouette": actual_sample_size,
        "cluster_sizes": cluster_sizes,
        "cluster_centroids_raw": cluster_centroids_raw,
        "cluster_centroids_scaled": cluster_centroids_scaled,
        "fd004_distance_stats": fd004_stats,
        "n_train_rows": int(n_train),
        "n_train_engines": int(df_train["engine_id"].nunique())
        if "engine_id" in df_train.columns
        else None,
    }


def plot_regime_clusters(
    df: pd.DataFrame,
    settings_scaler: StandardScaler,
    kmeans: KMeans,
    output_path: str | Path | None = None,
) -> Path:
    """Plot setting_1 vs setting_2 coloured by regime with centroids and save at 150 dpi.

    Args:
        df: DataFrame containing settings and assigned ``regime`` column.
        settings_scaler: Fitted settings StandardScaler.
        kmeans: Fitted KMeans estimator.
        output_path: Destination path for the PNG figure.

    Returns:
        Path to the saved figure.
    """
    target = Path(output_path) if output_path else FIGURES_DIR / "regime_clusters_fd002.png"
    ensure_dir(target.parent)

    raw_centers = settings_scaler.inverse_transform(kmeans.cluster_centers_)
    n_clusters = kmeans.n_clusters

    fig, ax = plt.subplots(figsize=(8.5, 6.0), dpi=FIG_DPI)
    colors = plt.cm.tab10(np.linspace(0, 1, max(n_clusters, 10)))

    for r in range(n_clusters):
        sub = df[df["regime"] == r]
        count = len(sub)
        ax.scatter(
            sub["setting_1"],
            sub["setting_2"],
            s=16,
            alpha=0.35,
            color=colors[r],
            label=f"Regime {r} (n = {count:,})",
            edgecolors="none",
        )

    # Plot centroids prominently
    ax.scatter(
        raw_centers[:, 0],
        raw_centers[:, 1],
        s=140,
        color="black",
        marker="X",
        edgecolors="white",
        linewidths=1.5,
        zorder=6,
        label="Cluster Centroids",
    )

    for r in range(n_clusters):
        cx, cy = raw_centers[r, 0], raw_centers[r, 1]
        ax.annotate(
            f" R{r}",
            (cx, cy),
            fontsize=10,
            fontweight="bold",
            va="bottom",
            ha="left",
            zorder=7,
        )

    ax.set_title("C-MAPSS FD002 Operating Regimes (K-Means, k = 6)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Operational Setting 1 (Altitude, 1000s ft)", fontsize=11)
    ax.set_ylabel("Operational Setting 2 (Mach Number)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", framealpha=0.92, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(target, dpi=FIG_DPI)
    plt.close(fig)

    logger.info("Saved regime cluster figure to %s", target)
    return target


def generate_regime_report(
    subset: str = "FD002",
    sample_size: int = 20000,
    random_state: int = SEED,
    metrics_path: str | Path | None = None,
    figure_path: str | Path | None = None,
    save_models: bool = False,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the regime clustering pipeline on FD002 and produce metrics and figure.

    Args:
        subset: Dataset subset to fit on (default: "FD002").
        sample_size: Number of samples for silhouette calculation (default: 20000).
        random_state: Seed for reproducibility.
        metrics_path: Optional destination path for metrics JSON.
        figure_path: Optional destination path for cluster figure.
        save_models: Whether to save fitted regime models to disk.
        model_dir: Destination directory when saving models.

    Returns:
        Dictionary containing report results and saved artifact paths.
    """
    logger.info("Loading %s train split...", subset)
    splits = get_splits(subset)
    raw = load_raw(subset, "train")
    train_df = filter_engines(raw, splits["train"])

    logger.info("Fitting regime model on %d train-split rows...", len(train_df))
    settings_scaler, kmeans = fit_regime_model(
        train_df,
        n_clusters=N_REGIMES,
        random_state=random_state,
    )
    assigned_train = assign_regimes(train_df, settings_scaler, kmeans)

    logger.info("Fitting per-regime sensor scalers...")
    regime_scalers = fit_regime_scalers(assigned_train, FEATURES_14)

    logger.info("Computing silhouette score and cluster statistics...")
    clustering_block = compute_clustering_metrics(
        df_train=assigned_train,
        settings_scaler=settings_scaler,
        kmeans=kmeans,
        sample_size=sample_size,
        random_state=random_state,
    )

    # Plot cluster figure
    fig_path = plot_regime_clusters(
        assigned_train,
        settings_scaler,
        kmeans,
        output_path=figure_path,
    )

    # Save / update metrics JSON under top-level 'clustering' key
    json_path = Path(metrics_path) if metrics_path else METRICS_DIR / "regime_fd002.json"
    ensure_dir(json_path.parent)
    rounded_clustering = round_floats(clustering_block)
    update_json(json_path, {"clustering": rounded_clustering})
    logger.info("Updated %s with clustering block.", json_path)

    saved_models_dict: dict[str, Path] = {}
    if save_models:
        target_model_dir = Path(model_dir) if model_dir else MODELS_DIR / "fd002_regime"
        saved_models_dict = save_regime_models(
            target_model_dir,
            settings_scaler,
            kmeans,
            regime_scalers,
        )

    return {
        "clustering": rounded_clustering,
        "metrics_path": json_path,
        "figure_path": fig_path,
        "saved_models": saved_models_dict,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``aeroguard.regime``."""
    parser = argparse.ArgumentParser(
        description="Operating-regime detection and per-regime normalisation (SPEC §7.4 / T030).",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Run full regime clustering pipeline, evaluate silhouette score, and save outputs.",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="FD002",
        help="Dataset subset to fit on (default: FD002).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=20000,
        help="Sample size for silhouette score calculation (default: 20000).",
    )
    parser.add_argument(
        "--save-models",
        action="store_true",
        help="Also save fitted scalers and kmeans estimator to models/fd002_regime/.",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=None,
        help="Custom path for output regime_fd002.json.",
    )
    parser.add_argument(
        "--figure-path",
        type=Path,
        default=None,
        help="Custom path for output regime_clusters_fd002.png.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m aeroguard.regime``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    print("=================================================================")
    print("AeroGuard: Operating-Regime Clustering (SPEC §7.4 / T030)")
    print("=================================================================")

    res = generate_regime_report(
        subset=args.subset,
        sample_size=args.sample_size,
        metrics_path=args.metrics_path,
        figure_path=args.figure_path,
        save_models=args.save_models,
    )

    clustering = res["clustering"]
    sil = clustering["silhouette_score"]
    print(f"\nSubset:                   {args.subset}")
    print(f"Number of clusters:       {clustering['n_clusters']}")
    print(f"Silhouette score (20k):   {sil:.4f} (expect > 0.8)")
    print(f"Cluster sizes:            {json.dumps(clustering['cluster_sizes'], indent=2)}")

    print("\nCanonical Centroids (setting_1 sorted):")
    for c in clustering["cluster_centroids_raw"]:
        r = c["regime"]
        s1, s2, s3 = c["setting_1"], c["setting_2"], c["setting_3"]
        print(f"  Regime {r}: setting_1={s1:5.2f}, setting_2={s2:6.4f}, setting_3={s3:6.2f}")

    if "fd004_distance_stats" in clustering and clustering["fd004_distance_stats"]:
        fd4 = clustering["fd004_distance_stats"]
        print("\nFD004 Transfer Distance Stats:")
        print(
            f"  Mean: {fd4['mean']:.4f}, Std: {fd4['std']:.4f}, "
            f"Min: {fd4['min']:.4f}, Max: {fd4['max']:.4f}"
        )

    print(f"\nSaved metrics:            {res['metrics_path']}")
    print(f"Saved figure:             {res['figure_path']}")
    print("=================================================================")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
