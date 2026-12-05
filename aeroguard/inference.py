"""Inference layer and high-level prediction API for AeroGuard.

This module provides the single unified API used by the Streamlit application and
downstream clients as specified in ``docs/SPEC.md`` §13 and §14:
- :class:`AeroGuardPredictor`: Loads trained models, scalers, calibration parameters,
  and explainers, providing CPU-based single-engine, fleet-wide, and attribution inference.
- :func:`load_demo_fleet`: Loads test or holdout trajectories and per-cycle ground truth.
- :func:`validate_upload`: Validates uploaded CSV datasets against the C-MAPSS schema.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from aeroguard.calibration import apply_cqr_interval, apply_lower_quantile_shifts
from aeroguard.config import (
    FEATURES_14,
    INTERVAL_HIGH_Q,
    INTERVAL_LOW_Q,
    MAX_INPUT_ABS_Z,
    MEDIAN_INDEX,
    MODELS_DIR,
    QUANTILES,
    RAW_COLUMNS,
    RUL_CAP,
    SENSOR_INFO,
    SETTINGS,
    WINDOW,
)
from aeroguard.data import (
    add_test_targets,
    add_train_targets,
    filter_engines,
    get_splits,
    load_raw,
    load_test_rul,
)
from aeroguard.decision import action_from_rul, decision_quantile, decision_rul
from aeroguard.explain import cnn_occlusion, top_k_contributions
from aeroguard.features import feature_columns, window_features
from aeroguard.models.cnn import QuantileCNN, load_cnn, predict_quantiles
from aeroguard.models.lgbm import load_booster
from aeroguard.preprocessing import apply_scaler, make_windows
from aeroguard.regime import apply_regime_scalers, assign_regimes, load_regime_models
from aeroguard.utils import load_json

logger = logging.getLogger(__name__)

__all__ = [
    "AeroGuardPredictor",
    "ValidationMessages",
    "apply_latest_readings",
    "available_tags",
    "load_demo_fleet",
    "validate_upload",
]

_PRED_COLUMNS: tuple[str, ...] = (
    "cycle",
    "q05",
    "q10",
    "q25",
    "q50",
    "q75",
    "q90",
    "q95",
    "lo",
    "hi",
    "cq05",
    "cq10",
    "cq25",
)
_LOW_Q_IDX: int = QUANTILES.index(INTERVAL_LOW_Q)
_HIGH_Q_IDX: int = QUANTILES.index(INTERVAL_HIGH_Q)
_LOWER_TAUS: tuple[float, ...] = tuple(float(q) for q in QUANTILES[: MEDIAN_INDEX + 1])
_TAU_Q05, _TAU_Q10, _TAU_Q25, _TAU_Q50 = _LOWER_TAUS


class ValidationMessages(list[str]):
    """List of validation messages providing filtered error and warning views."""

    @property
    def errors(self) -> list[str]:
        """Return all error messages (non-warning strings)."""
        return [msg for msg in self if not msg.startswith("WARNING: ")]

    @property
    def warnings(self) -> list[str]:
        """Return all warning messages (strings prefixed with 'WARNING: ')."""
        return [msg for msg in self if msg.startswith("WARNING: ")]

    @property
    def is_valid(self) -> bool:
        """True if there are zero error messages."""
        return len(self.errors) == 0


def available_tags(models_dir: Path | str = MODELS_DIR) -> list[str]:
    """Scan models directory and return tag names whose required artifacts exist.

    Args:
        models_dir: Base directory containing per-tag artifact subdirectories.
            Defaults to ``MODELS_DIR`` from ``aeroguard.config``.

    Returns:
        Sorted list of valid tag strings (e.g. ``["fd001", "fd002_regime"]``).
    """
    base_dir = Path(models_dir)
    if not base_dir.is_dir():
        return []

    valid_tags: list[str] = []
    for child in base_dir.iterdir():
        if not child.is_dir():
            continue

        tag = child.name.lower()
        common_files = ("cnn.pt", "calibration.json", "lgbm_point.txt", "metadata.json")
        if not all((child / fname).is_file() for fname in common_files):
            continue

        if "regime" in tag:
            regime_files = ("settings_scaler.joblib", "kmeans.joblib", "regime_scalers.joblib")
            if all((child / fname).is_file() for fname in regime_files):
                valid_tags.append(tag)
        else:
            if (child / "scaler.joblib").is_file():
                valid_tags.append(tag)

    return sorted(valid_tags)


def _tag_to_subset(tag: str, tag_dir: Path | None = None) -> str:
    """Resolve C-MAPSS subset identifier (e.g. 'FD001') from a model tag."""
    if tag_dir is not None and (tag_dir / "metadata.json").is_file():
        try:
            meta = load_json(tag_dir / "metadata.json")
            if "subset" in meta and isinstance(meta["subset"], str):
                return meta["subset"].upper()
        except Exception:
            logger.debug("Failed reading subset from metadata.json in %s", tag_dir)

    tag_clean = tag.strip().lower()
    for sub in ("fd001", "fd002", "fd003", "fd004"):
        if tag_clean.startswith(sub):
            return sub.upper()

    raise ValueError(f"Cannot resolve C-MAPSS subset identifier from tag {tag!r}.")


class AeroGuardPredictor:
    """Unified inference engine for AeroGuard single-engine and fleet predictions.

    Loads and encapsulates all trained pipeline artifacts:
    - Quantile 1D-CNN (runs on CPU for deterministic, cloud-compatible inference)
    - Tabular LightGBM point model and cached :class:`shap.TreeExplainer`
    - Feature scalers (standard single-condition or per-regime estimators)
    - CQR interval and lower-quantile conformal calibration parameters
    - Pipeline metadata and feature column definitions

    Args:
        tag: Model tag name (e.g. ``"fd001"`` or ``"fd002_regime"``).
        cnn: Quantile 1D-CNN model loaded onto CPU in evaluation mode.
        lgbm: Fitted LightGBM Booster model.
        calibration: Calibration dictionary with ``s_interval`` and ``s_lower``.
        metadata: Metadata dictionary containing feature names and split sizes.
        scaler: Single-condition ``StandardScaler`` (or ``None`` if regime-aware).
        regime_artifacts: Tuple ``(settings_scaler, kmeans, regime_scalers)``
            for regime-aware models (or ``None`` if single-condition).
        explainer: Optional pre-initialised :class:`shap.TreeExplainer`.
    """

    def __init__(
        self,
        tag: str,
        cnn: QuantileCNN,
        lgbm: Any,
        calibration: dict[str, Any],
        metadata: dict[str, Any],
        scaler: StandardScaler | None = None,
        regime_artifacts: tuple[StandardScaler, KMeans, dict[int, StandardScaler]] | None = None,
        explainer: shap.TreeExplainer | None = None,
    ) -> None:
        """Initialise the unified AeroGuard predictor on CPU."""
        self.tag = str(tag).strip().lower()
        self.cnn = cnn
        self.cnn.eval()
        self.cnn.to("cpu")
        self.lgbm = lgbm
        self.calibration = calibration
        self.metadata = metadata
        self.scaler = scaler
        self.regime_artifacts = regime_artifacts
        self.is_regime_aware = self.regime_artifacts is not None

        if self.scaler is None and self.regime_artifacts is None:
            raise ValueError(
                "AeroGuardPredictor requires either a standard scaler or regime_artifacts."
            )

        if "s_interval" not in calibration or "s_lower" not in calibration:
            raise ValueError(
                "calibration dictionary must include 's_interval' and 's_lower' entries."
            )
        self.s_interval = float(calibration["s_interval"])
        self.s_lower: dict[float, float] = {
            float(k): float(v) for k, v in calibration["s_lower"].items()
        }

        self.features: list[str] = list(metadata.get("features", FEATURES_14))
        self.tabular_features: list[str] = list(
            metadata.get("tabular_features", feature_columns(self.features))
        )

        if explainer is not None:
            self.explainer = explainer
        else:
            self.explainer = shap.TreeExplainer(self.lgbm)

    @classmethod
    def available_tags(cls, models_dir: Path | str = MODELS_DIR) -> list[str]:
        """Return available model tags present in the models directory."""
        return available_tags(models_dir)

    @classmethod
    def from_artifacts(
        cls,
        tag: str = "fd001",
        models_dir: Path | str = MODELS_DIR,
    ) -> AeroGuardPredictor:
        """Instantiate an AeroGuardPredictor from saved disk artifacts.

        Args:
            tag: Model tag identifier (e.g. ``"fd001"`` or ``"fd002_regime"``).
            models_dir: Root directory of models. Defaults to ``MODELS_DIR``.

        Returns:
            Configured :class:`AeroGuardPredictor` ready for CPU inference.

        Raises:
            FileNotFoundError: If the tag directory or any required artifact is missing.
            ValueError: If artifact contents are invalid.
        """
        norm_tag = str(tag).strip().lower()
        tag_dir = Path(models_dir) / norm_tag
        if not tag_dir.is_dir():
            raise FileNotFoundError(
                f"Model directory for tag '{tag}' does not exist: {tag_dir}. "
                f"Available tags: {available_tags(models_dir)}"
            )

        cnn_path = tag_dir / "cnn.pt"
        calib_path = tag_dir / "calibration.json"
        lgbm_path = tag_dir / "lgbm_point.txt"
        meta_path = tag_dir / "metadata.json"

        for p in (cnn_path, calib_path, lgbm_path, meta_path):
            if not p.is_file():
                raise FileNotFoundError(f"Required model artifact missing for tag '{tag}': {p}")

        raw_cnn, _ = load_cnn(cnn_path)
        if not isinstance(raw_cnn, QuantileCNN):
            raise ValueError(f"Expected QuantileCNN checkpoint at {cnn_path}, got {type(raw_cnn)}.")
        raw_cnn.eval()
        raw_cnn.to("cpu")

        calibration = load_json(calib_path)
        lgbm = load_booster(lgbm_path)
        metadata = load_json(meta_path)
        explainer = shap.TreeExplainer(lgbm)

        if "regime" in norm_tag:
            regime_models = load_regime_models(tag_dir)
            return cls(
                tag=norm_tag,
                cnn=raw_cnn,
                lgbm=lgbm,
                calibration=calibration,
                metadata=metadata,
                regime_artifacts=regime_models,
                explainer=explainer,
            )

        scaler_path = tag_dir / "scaler.joblib"
        if not scaler_path.is_file():
            raise FileNotFoundError(
                f"Required scaler artifact missing for tag '{tag}': {scaler_path}"
            )
        scaler: StandardScaler = joblib.load(scaler_path)

        return cls(
            tag=norm_tag,
            cnn=raw_cnn,
            lgbm=lgbm,
            calibration=calibration,
            metadata=metadata,
            scaler=scaler,
            explainer=explainer,
        )

    def _preprocess_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply feature scaling (standard or regime-aware) to a copy of ``df``."""
        if not self.is_regime_aware:
            assert self.scaler is not None
            return apply_scaler(df, self.scaler, self.features)

        assert self.regime_artifacts is not None
        settings_scaler, kmeans, regime_scalers = self.regime_artifacts
        reg_df = assign_regimes(df, settings_scaler, kmeans)
        return apply_regime_scalers(reg_df, regime_scalers, self.features)

    def predict_engine(self, df_engine_raw: pd.DataFrame) -> pd.DataFrame:
        """Compute per-cycle calibrated RUL quantile predictions for a single engine.

        Produces one row per cycle with raw quantiles (``q05..q95``), calibrated
        two-sided 80 % prediction intervals (``lo, hi``), and calibrated lower
        quantiles (``cq05, cq10, cq25``) as specified in ``docs/SPEC.md`` §13.

        Args:
            df_engine_raw: Raw sensor trajectory DataFrame for a single engine.
                Must contain ``cycle`` and all required sensor feature columns.

        Returns:
            DataFrame with one row per cycle containing ``cycle``, ``q05..q95``,
            ``lo, hi``, and ``cq05, cq10, cq25`` (and ``engine_id`` if present).

        Raises:
            ValueError: If ``df_engine_raw`` is empty or missing required features.
        """
        if df_engine_raw.empty:
            raise ValueError("Input DataFrame is empty.")

        has_engine_id = "engine_id" in df_engine_raw.columns
        work_df = df_engine_raw.copy()
        if not has_engine_id:
            work_df["engine_id"] = 1

        missing_features = [f for f in self.features if f not in work_df.columns]
        if missing_features:
            raise ValueError(f"Missing required sensor features: {missing_features}")
        if self.is_regime_aware:
            missing_settings = [s for s in SETTINGS if s not in work_df.columns]
            if missing_settings:
                raise ValueError(f"Missing required operational settings: {missing_settings}")

        out = self._predict_scaled(self._preprocess_df(work_df))
        return out if has_engine_id else out.drop(columns="engine_id")

    def predict_lgbm(self, df_engine_raw: pd.DataFrame) -> pd.DataFrame:
        """Predict per-cycle RUL for one engine with the LightGBM point model.

        Uses the same scaling and windows as the CNN, summarised into the tabular
        features the booster was trained on. This is a comparison estimate only;
        maintenance actions come from the CNN.

        Args:
            df_engine_raw: Raw sensor trajectory DataFrame for a single engine.

        Returns:
            DataFrame with columns ``cycle`` and ``lgbm_rul`` (never negative).

        Raises:
            ValueError: If ``df_engine_raw`` is empty or missing required columns.
        """
        if df_engine_raw.empty:
            raise ValueError("Input DataFrame is empty.")
        work_df = df_engine_raw.copy()
        if "engine_id" not in work_df.columns:
            work_df["engine_id"] = 1
        required = list(self.features) + (list(SETTINGS) if self.is_regime_aware else [])
        missing = [c for c in required if c not in work_df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        x_windows, _, meta = make_windows(
            self._preprocess_df(work_df),
            features=self.features,
            window=WINDOW,
            last_only=False,
        )
        preds = self.lgbm.predict(window_features(x_windows, self.features))
        return pd.DataFrame(
            {
                "cycle": meta["cycle"].to_numpy(dtype=int),
                "lgbm_rul": np.clip(np.asarray(preds, dtype=np.float64), 0.0, None),
            }
        )

    def _predict_scaled(self, scaled_df: pd.DataFrame) -> pd.DataFrame:
        """Predict calibrated per-cycle quantiles for already standardised rows."""
        x_windows, _, meta = make_windows(
            scaled_df,
            features=self.features,
            window=WINDOW,
            last_only=False,
        )

        q_preds = predict_quantiles(self.cnn, x_windows, device="cpu")

        # Two-sided interval calibration (SPEC §9: [q10 - s, q90 + s])
        q10 = q_preds[:, _LOW_Q_IDX]
        q50 = q_preds[:, MEDIAN_INDEX]
        q90 = q_preds[:, _HIGH_Q_IDX]
        lo, hi = apply_cqr_interval(q10, q50, q90, self.s_interval, clip_zero=True)

        # One-sided lower quantile shifts (SPEC §9: q~_tau = q_tau - s_tau)
        lower_curve = apply_lower_quantile_shifts(
            q_preds,
            self.s_lower,
            quantiles=QUANTILES,
            clip_zero=True,
        )

        payload: dict[str, Any] = {"engine_id": meta["engine_id"].to_numpy(dtype=int)}
        payload["cycle"] = meta["cycle"].to_numpy(dtype=int)
        for idx, q_name in enumerate(("q05", "q10", "q25", "q50", "q75", "q90", "q95")):
            payload[q_name] = q_preds[:, idx].astype(np.float64)

        payload["lo"] = lo.astype(np.float64)
        payload["hi"] = hi.astype(np.float64)
        payload["cq05"] = lower_curve[_TAU_Q05].astype(np.float64)
        payload["cq10"] = lower_curve[_TAU_Q10].astype(np.float64)
        payload["cq25"] = lower_curve[_TAU_Q25].astype(np.float64)
        payload["cq50"] = lower_curve[_TAU_Q50].astype(np.float64)

        return pd.DataFrame(payload)

    def what_if(
        self,
        df_engine_raw: pd.DataFrame,
        cycle: int,
        offsets: dict[str, float],
    ) -> pd.DataFrame:
        """Re-run the CNN after shifting chosen sensors inside the analysis window.

        Args:
            df_engine_raw: Raw trajectory of a single engine.
            cycle: Last cycle of the window to modify.
            offsets: Mapping of sensor name to a shift in training standard deviations,
                added to the last ``WINDOW`` rows ending at ``cycle``.

        Returns:
            One-row DataFrame with the same quantile columns as :meth:`predict_engine`.

        Raises:
            ValueError: If no rows exist at or before ``cycle`` or a sensor is not a
                model feature.
        """
        unknown = [name for name in offsets if name not in self.features]
        if unknown:
            raise ValueError(f"Not model input sensors: {unknown}")
        sub_df = df_engine_raw[df_engine_raw["cycle"] <= int(cycle)].copy()
        if sub_df.empty:
            raise ValueError(f"No cycles <= {cycle} found in input data.")
        if "engine_id" not in sub_df.columns:
            sub_df["engine_id"] = 1

        scaled_df = self._preprocess_df(sub_df.sort_values("cycle"))
        window_rows = scaled_df.index[-WINDOW:]
        for name, shift in offsets.items():
            scaled_df.loc[window_rows, name] += np.float32(shift)
        return self._predict_scaled(scaled_df).tail(1).reset_index(drop=True)

    def check_input_range(self, df_raw: pd.DataFrame) -> ValidationMessages:
        """Reject sensor values far outside anything the model was trained on.

        Schema validation cannot catch wrong units, shifted columns or a different
        operating condition, and the networks extrapolate without bound on such inputs.

        Args:
            df_raw: Schema-valid raw telemetry (output of :func:`validate_upload`).

        Returns:
            :class:`ValidationMessages`; empty when every model input is within
            ``MAX_INPUT_ABS_Z`` standard deviations of the training data.
        """
        scaled = self._preprocess_df(df_raw)
        z = np.abs(scaled[self.features].to_numpy(dtype=np.float64))
        z = np.where(np.isfinite(z), z, np.inf)
        bad = z > MAX_INPUT_ABS_Z
        if not bad.any():
            return ValidationMessages()

        worst = sorted(np.flatnonzero(bad.any(axis=0)), key=lambda j: -z[:, j].max())
        details = []
        for j in worst[:3]:
            row = int(np.argmax(z[:, j]))
            name = self.features[j]
            symbol = SENSOR_INFO.get(name, (name, "", ""))[0]
            details.append(
                f"{name} ({symbol}) is {z[row, j]:,.0f} standard deviations from training "
                f"(engine {int(df_raw['engine_id'].iloc[row])}, "
                f"cycle {int(df_raw['cycle'].iloc[row])})"
            )
        return ValidationMessages(
            [
                f"Sensor values are out of range in {int(bad.any(axis=1).sum())} row(s); "
                f"{len(worst)} sensor(s) exceed {MAX_INPUT_ABS_Z:g} standard deviations, so "
                "no prediction is made: " + "; ".join(details) + ". Check units, column "
                "order and operating condition (multi-condition data needs the FD002 model)."
            ]
        )

    def decide(self, pred_df: pd.DataFrame, R: float) -> pd.DataFrame:  # noqa: N803
        """Convert quantile predictions into cost-aware maintenance actions.

        Interpolates the calibrated lower quantile curve at the Bayes-optimal
        decision quantile ``tau*(R) = 1 / (1 + R)`` (clamped to ``[0.05, 0.50]``)
        and classifies operational actions according to ``aeroguard.config``
        thresholds (``<= 15`` -> ``PULL NOW``, ``15 < rul <= 40`` -> ``PLAN SOON``,
        ``> 40`` -> ``SAFE TO FLY``) per ``docs/SPEC.md`` §10 and §13.

        Args:
            pred_df: DataFrame containing calibrated lower quantiles (from
                :meth:`predict_engine` or :meth:`predict_fleet`).
            R: Asymmetric cost ratio (over-estimate penalty / under-estimate penalty).

        Returns:
            Copy of ``pred_df`` with ``tau``, ``decision_rul``, and ``action`` columns.

        Raises:
            KeyError: If required calibrated lower quantile columns are missing.
            ValueError: If ``R < 1.0`` or non-finite.
        """
        required_cols = {"cq05", "cq10", "cq25", "q50"}
        missing = required_cols - set(pred_df.columns)
        if missing:
            raise KeyError(f"pred_df is missing required columns for decision rule: {missing}")

        r_val = float(R)
        tau_star = decision_quantile(r_val)

        # Reconstruct lower curve mapping {0.05, 0.10, 0.25, 0.50}
        q50_arr = (
            pred_df["cq50"].to_numpy(dtype=np.float64)
            if "cq50" in pred_df.columns
            else pred_df["q50"].to_numpy(dtype=np.float64)
        )
        lower_curve: dict[float, np.ndarray] = {
            _TAU_Q05: pred_df["cq05"].to_numpy(dtype=np.float64),
            _TAU_Q10: pred_df["cq10"].to_numpy(dtype=np.float64),
            _TAU_Q25: pred_df["cq25"].to_numpy(dtype=np.float64),
            _TAU_Q50: q50_arr,
        }

        dec_rul = decision_rul(lower_curve, r_val)
        actions = action_from_rul(dec_rul)

        out = pred_df.copy()
        out["tau"] = float(tau_star)
        out["decision_rul"] = dec_rul
        out["action"] = actions
        return out

    def predict_fleet_quantiles(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """Compute calibrated quantiles for all engines at their last available cycle.

        Extracts the final window per engine using ``last_only=True``, computes
        calibrated quantiles on CPU, and returns a DataFrame containing calibrated
        quantiles without applying the cost-aware decision rule.

        Args:
            df_raw: Fleet trajectory DataFrame containing ``engine_id``, ``cycle``,
                and required feature columns.

        Returns:
            DataFrame containing one row per engine with ``engine_id``, ``cycle``,
            ``q05``..``q95``, ``lo``, ``hi``, and ``cq05``..``cq50``.

        Raises:
            ValueError: If ``df_raw`` is empty or missing required columns.
        """
        if df_raw.empty:
            raise ValueError("Fleet DataFrame is empty.")
        if "engine_id" not in df_raw.columns or "cycle" not in df_raw.columns:
            raise ValueError("Fleet DataFrame must contain 'engine_id' and 'cycle' columns.")

        missing_features = [f for f in self.features if f not in df_raw.columns]
        if missing_features:
            raise ValueError(f"Missing required sensor features: {missing_features}")
        if self.is_regime_aware:
            missing_settings = [s for s in SETTINGS if s not in df_raw.columns]
            if missing_settings:
                raise ValueError(f"Missing required operational settings: {missing_settings}")

        scaled_df = self._preprocess_df(df_raw)
        x_windows, _, meta = make_windows(
            scaled_df,
            features=self.features,
            window=WINDOW,
            last_only=True,
        )

        q_preds = predict_quantiles(self.cnn, x_windows, device="cpu")

        # Conformal interval calibration
        q10 = q_preds[:, _LOW_Q_IDX]
        q50 = q_preds[:, MEDIAN_INDEX]
        q90 = q_preds[:, _HIGH_Q_IDX]
        lo, hi = apply_cqr_interval(q10, q50, q90, self.s_interval, clip_zero=True)

        # Conformal lower quantile shifts
        lower_curve = apply_lower_quantile_shifts(
            q_preds,
            self.s_lower,
            quantiles=QUANTILES,
            clip_zero=True,
        )

        fleet_df = pd.DataFrame(
            {
                "engine_id": meta["engine_id"].to_numpy(dtype=int),
                "cycle": meta["cycle"].to_numpy(dtype=int),
                "q05": q_preds[:, 0].astype(np.float64),
                "q10": q_preds[:, 1].astype(np.float64),
                "q25": q_preds[:, 2].astype(np.float64),
                "q50": q_preds[:, 3].astype(np.float64),
                "q75": q_preds[:, 4].astype(np.float64),
                "q90": q_preds[:, 5].astype(np.float64),
                "q95": q_preds[:, 6].astype(np.float64),
                "lo": lo.astype(np.float64),
                "hi": hi.astype(np.float64),
                "cq05": lower_curve[_TAU_Q05].astype(np.float64),
                "cq10": lower_curve[_TAU_Q10].astype(np.float64),
                "cq25": lower_curve[_TAU_Q25].astype(np.float64),
                "cq50": lower_curve[_TAU_Q50].astype(np.float64),
            }
        )
        return fleet_df

    def predict_fleet(self, df_raw: pd.DataFrame, R: float) -> pd.DataFrame:  # noqa: N803
        """Predict decision RUL and actions for all engines at their last available cycle.

        Extracts the final window per engine using ``last_only=True``, computes
        calibrated quantiles on CPU, applies the cost-aware decision rule at cost
        ratio ``R``, and returns rows sorted ascending by ``decision_rul``.

        Args:
            df_raw: Fleet trajectory DataFrame containing ``engine_id``, ``cycle``,
                and required feature columns.
            R: Asymmetric cost ratio for the decision rule.

        Returns:
            DataFrame containing one row per engine sorted ascending by ``decision_rul``.

        Raises:
            ValueError: If ``df_raw`` is empty or missing required columns.
        """
        fleet_df = self.predict_fleet_quantiles(df_raw)
        decided = self.decide(fleet_df, R)
        return decided.sort_values("decision_rul", ascending=True).reset_index(drop=True)

    def explain_window(
        self,
        df_engine_raw: pd.DataFrame,
        cycle: int | None = None,
    ) -> dict[str, Any]:
        """Compute local feature attributions for a single window ending at ``cycle``.

        Extracts the sequence window ending at ``cycle`` (replicate-left-padded if
        fewer than 30 cycles), computes top-5 tabular SHAP attributions using the
        cached LightGBM TreeExplainer, and computes local channel occlusion
        sensitivities for the Quantile 1D-CNN (SPEC §11, §13, §14).

        Args:
            df_engine_raw: Trajectory DataFrame for a single engine.
            cycle: Ending cycle for the window. If ``None``, defaults to the last
                available cycle in ``df_engine_raw``.

        Returns:
            Dictionary containing:
            - ``"shap_top5"``: List of 5 dicts with keys ``feature, sensor, symbol,
              value, direction, description``.
            - ``"occlusion"``: List of 14 dicts with keys ``sensor, symbol, value,
              direction, description``.
            - ``"summary"``: Plain-language interpretation string.

        Raises:
            ValueError: If ``df_engine_raw`` is empty or no data exists at or before ``cycle``.
        """
        if df_engine_raw.empty:
            raise ValueError("Input DataFrame is empty.")

        if "engine_id" in df_engine_raw.columns and df_engine_raw["engine_id"].nunique() > 1:
            raise ValueError("explain_window requires data for a single engine.")

        target_cycle = int(df_engine_raw["cycle"].max()) if cycle is None else int(cycle)
        sub_df = df_engine_raw[df_engine_raw["cycle"] <= target_cycle].copy()
        if sub_df.empty:
            raise ValueError(f"No cycles <= {target_cycle} found in input data.")

        scaled_df = self._preprocess_df(sub_df)
        x_windows, _, _ = make_windows(
            scaled_df,
            features=self.features,
            window=WINDOW,
            last_only=True,
        )

        # 1. Tabular LightGBM SHAP attribution
        x_tab = window_features(x_windows, self.features)
        shap_vals = self.explainer.shap_values(x_tab)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        shap_row = np.asarray(shap_vals)[0]

        top5 = top_k_contributions(shap_row, x_tab.columns, k=5)

        # 2. 1D-CNN channel occlusion sensitivity
        occ_series = cnn_occlusion(self.cnn, x_windows, self.features, device="cpu")
        occlusion_list: list[dict[str, Any]] = []
        for sensor, val in occ_series.items():
            s_str = str(sensor)
            v_float = float(val)
            info = SENSOR_INFO.get(s_str, (s_str, "", ""))
            if v_float < 0:
                direction = "decreases RUL"
            elif v_float > 0:
                direction = "increases RUL"
            else:
                direction = "neutral"

            occlusion_list.append(
                {
                    "sensor": s_str,
                    "symbol": info[0],
                    "value": v_float,
                    "direction": direction,
                    "description": info[1],
                }
            )

        # 3. Plain-language synthesis
        down_drivers = [item["symbol"] for item in top5 if item["value"] < 0]
        if down_drivers:
            summary = (
                f"Main drivers: {', '.join(down_drivers[:2])} over the last {WINDOW} cycles "
                "pushed predicted RUL down."
            )
        else:
            up_drivers = [item["symbol"] for item in top5 if item["value"] > 0]
            summary = (
                f"Main drivers: {', '.join(up_drivers[:2])} over the last {WINDOW} cycles "
                "indicate healthy engine condition."
            )

        return {
            "shap_top5": top5,
            "occlusion": occlusion_list,
            "summary": summary,
        }


def apply_latest_readings(
    history: pd.DataFrame,
    readings: Mapping[str, float],
) -> pd.DataFrame:
    """Shift an engine's recent history so its last flight matches typed readings.

    Keeps the last ``WINDOW`` rows of ``history`` and adds a constant to each named
    sensor so that its final value equals the reading. The trend and noise of the
    history are kept, so the models still receive a realistic window.

    Args:
        history: Trajectory of a single engine with ``cycle`` and sensor columns.
        readings: Mapping of sensor column name to its latest value (raw units).

    Returns:
        New DataFrame with at most ``WINDOW`` rows; ``history`` is not modified.

    Raises:
        ValueError: If ``history`` is empty or a reading is unknown or not finite.
    """
    if history.empty:
        raise ValueError("The engine history is empty.")
    unknown = [name for name in readings if not name.startswith("sensor_")]
    unknown += [name for name in readings if name not in history.columns]
    if unknown:
        raise ValueError(f"Unknown sensor column(s): {sorted(set(unknown))}")
    out = history.sort_values("cycle").tail(WINDOW).reset_index(drop=True).copy()
    for name, value in readings.items():
        number = float(value)
        if not np.isfinite(number):
            raise ValueError(f"{name} must be a finite number.")
        column = out[name].astype(np.float64)
        out[name] = column + (number - float(column.iloc[-1]))
    return out


def load_demo_fleet(
    tag: str,
    source: str,
    models_dir: Path | str = MODELS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load demonstration fleet data and corresponding ground-truth targets.

    Args:
        tag: Model tag name (e.g. ``"fd001"`` or ``"fd002_regime"``).
        source: Fleet data source identifier:
            - ``"test"``: Official test fleet rows + per-cycle ground truth.
            - ``"holdout"``: Run-to-failure train rows for holdout engines (val + calib)
              + per-cycle ground truth.
        models_dir: Root directory of models. Defaults to ``MODELS_DIR``.

    Returns:
        Tuple ``(df_raw, truth_df)`` where ``df_raw`` contains ``RAW_COLUMNS``
        and ``truth_df`` contains ``["engine_id", "cycle", "rul", "rul_raw"]``.

    Raises:
        ValueError: If ``source`` is unrecognized or ``tag`` cannot be resolved.
    """
    tag_clean = str(tag).strip().lower()
    tag_dir = Path(models_dir) / tag_clean
    subset = _tag_to_subset(tag_clean, tag_dir=tag_dir if tag_dir.is_dir() else None)

    source_clean = str(source).strip().lower()
    if source_clean == "test":
        df_test = load_raw(subset, "test")
        rul_last = load_test_rul(subset)
        with_targets = add_test_targets(df_test, rul_last, cap=RUL_CAP)
        truth_df = with_targets[["engine_id", "cycle", "rul", "rul_raw"]].copy()
        df_raw = df_test[RAW_COLUMNS].copy()
        return df_raw, truth_df

    if source_clean == "holdout":
        df_train = load_raw(subset, "train")
        splits = get_splits(subset)
        holdout_ids = sorted(set(splits["val"] + splits["calib"]))
        df_holdout = filter_engines(df_train, holdout_ids)
        with_targets = add_train_targets(df_holdout, cap=RUL_CAP)
        truth_df = with_targets[["engine_id", "cycle", "rul", "rul_raw"]].copy()
        df_raw = df_holdout[RAW_COLUMNS].copy()
        return df_raw, truth_df

    raise ValueError(f"Invalid source {source!r}; expected 'test' or 'holdout'.")


def validate_upload(df: pd.DataFrame | Any) -> tuple[pd.DataFrame | None, list[str]]:
    """Validate and clean an uploaded CSV DataFrame against the C-MAPSS schema.

    Schema rules matching ``docs/SPEC.md`` §14:
    - Normalise header whitespace and lowercase.
    - Check that all 26 required columns (``RAW_COLUMNS``) exist (order free).
    - Extra columns are ignored.
    - All columns must be numeric (NaNs or non-numeric strings are rejected).
    - ``engine_id`` and ``cycle`` must be positive integers (>= 1).
    - Cycles must be strictly increasing per engine.
    - Maximum 500 engines supported.
    - Engines with fewer than 30 cycles are padded downstream and produce warnings
      prefixed with ``"WARNING: "``.

    Args:
        df: Uploaded object (expected to be a :class:`pandas.DataFrame`).

    Returns:
        Tuple ``(cleaned_df, messages)`` where ``cleaned_df`` is a cleaned,
        sorted DataFrame (or ``None`` if validation failed) and ``messages`` is
        a :class:`ValidationMessages` list of errors/warnings.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        return None, ValidationMessages(["Uploaded content is not a valid pandas DataFrame."])

    if df.empty:
        if len(df.columns) > 0:
            return None, ValidationMessages(
                ["Uploaded dataset contains only header columns and no data rows."]
            )
        return None, ValidationMessages(["Uploaded dataset is empty (0 rows)."])

    if hasattr(df, "memory_usage"):
        try:
            mem_bytes = int(df.memory_usage(deep=True).sum())
            if mem_bytes > 5 * 1024 * 1024:
                return None, ValidationMessages(
                    [
                        f"Uploaded dataset memory usage ({mem_bytes / (1024 * 1024):.2f} MB) "
                        "exceeds the maximum allowed limit of 5 MB."
                    ]
                )
        except Exception:
            pass

    work = df.copy()
    cleaned_header = [str(col).strip().lower() for col in work.columns]
    if len(cleaned_header) != len(set(cleaned_header)):
        return None, ValidationMessages(
            ["Duplicate column names detected after whitespace and case normalisation."]
        )
    work.columns = cleaned_header

    # Check for wrong delimiter resulting in a single composite column
    if len(work.columns) == 1 and any(delim in work.columns[0] for delim in (";", "\t", "|")):
        return None, ValidationMessages(
            [
                f"Wrong delimiter detected: CSV parsed into a single column {work.columns[0]!r}. "
                "AeroGuard expects standard comma-delimited CSV."
            ]
        )

    # Check required columns
    missing = [c for c in RAW_COLUMNS if c not in work.columns]
    if missing:
        return None, ValidationMessages([f"Missing required column(s): {', '.join(missing)}."])

    # Extra columns ignored, order canonicalized
    work = work[RAW_COLUMNS].copy()

    # Numeric coercion
    nan_cols: list[str] = []
    for col in RAW_COLUMNS:
        coerced = pd.to_numeric(work[col], errors="coerce")
        if not np.isfinite(coerced.to_numpy(dtype=np.float64, na_value=np.nan)).all():
            nan_cols.append(col)
        else:
            work[col] = coerced

    if nan_cols:
        return None, ValidationMessages(
            [f"Column(s) contain missing, infinite or non-numeric values: {', '.join(nan_cols)}."]
        )

    # Positive integer checks for engine_id and cycle
    if not np.all(work["engine_id"] == work["engine_id"].round()):
        return None, ValidationMessages(["engine_id values must be integer values."])
    if np.any(work["engine_id"] < 1):
        return None, ValidationMessages(["engine_id values must be positive integers (>= 1)."])
    work["engine_id"] = work["engine_id"].astype(int)

    if not np.all(work["cycle"] == work["cycle"].round()):
        return None, ValidationMessages(["cycle values must be integer values."])
    if np.any(work["cycle"] < 1):
        return None, ValidationMessages(["cycle values must be positive integers (>= 1)."])
    work["cycle"] = work["cycle"].astype(int)

    # Max 500 engines
    unique_engines = work["engine_id"].unique()
    n_engines = len(unique_engines)
    if n_engines > 500:
        return None, ValidationMessages(
            [
                f"Uploaded dataset contains {n_engines} engines, "
                "exceeding the maximum allowed limit of 500."
            ]
        )
    if n_engines == 0:
        return None, ValidationMessages(["Uploaded dataset contains zero valid engines."])

    # Check strictly increasing cycles per engine
    cycle_errors: list[str] = []
    short_warnings: list[str] = []
    for eid in unique_engines:
        eng_df = work[work["engine_id"] == eid]
        cycs = eng_df["cycle"].to_numpy()
        diffs = np.diff(cycs)
        if np.any(diffs <= 0):
            cycle_errors.append(
                f"Cycles for engine {eid} are not strictly increasing "
                "(found duplicate or out-of-order cycles)."
            )
        if np.any(diffs > 1):
            short_warnings.append(
                f"WARNING: Engine {eid} has gaps in its cycle numbers; the model treats "
                "consecutive rows as consecutive flights."
            )
        if len(eng_df) < WINDOW:
            short_warnings.append(
                f"WARNING: Engine {eid} has {len(eng_df)} cycles (< {WINDOW} cycles); "
                "sequence will be replicate-left-padded."
            )

    if cycle_errors:
        return None, ValidationMessages(cycle_errors)

    cleaned = work.sort_values(["engine_id", "cycle"], kind="mergesort").reset_index(drop=True)
    messages = ValidationMessages(short_warnings)
    cleaned.attrs["warnings"] = messages.warnings
    return cleaned, messages
