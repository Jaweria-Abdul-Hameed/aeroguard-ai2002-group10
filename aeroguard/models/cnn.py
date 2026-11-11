"""Quantile and point 1D-CNN architectures, pinball loss, and checkpoint I/O.

Implements the core quantile 1D-CNN (``M3``) with a monotonic quantile head and
the MSE point-prediction ablation (``M3m``) specified in ``docs/SPEC.md`` §8
and §13, along with vectorised pinball loss and CPU-safe checkpoint helpers.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.nn import functional

from aeroguard.config import QUANTILES
from aeroguard.utils import ensure_dir

logger = logging.getLogger(__name__)

__all__ = [
    "PointCNN",
    "QuantileCNN",
    "count_parameters",
    "load_cnn",
    "pinball_loss",
    "save_cnn",
]


class _Backbone(nn.Module):
    """Shared 1D-CNN feature extractor operating on ``(B, W, F)`` windows."""

    def __init__(self, n_features: int) -> None:
        super().__init__()
        if n_features < 1:
            raise ValueError(f"n_features must be >= 1, got {n_features}.")
        self.n_features = int(n_features)
        self.net = nn.Sequential(
            nn.Conv1d(self.n_features, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=3, padding=0),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, W, F)`` sensor windows into ``(B, 64)`` embeddings."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, W, F), got shape {tuple(x.shape)}.")
        if x.shape[2] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features in last dimension, got {x.shape[2]}."
            )
        if x.shape[1] < 6:
            raise ValueError(f"Expected window length W >= 6, got {x.shape[1]}.")
        # Conv1d expects channel-first (B, F, W) tensors.
        return self.net(x.transpose(1, 2))


class QuantileCNN(nn.Module):
    """Quantile 1D-CNN (M3) outputting non-crossing quantiles in scaled RUL units.

    The backbone extracts a 64-dimensional representation from ``(B, W, F)``
    windows and maps it to raw outputs ``[m, d_1..d_{K-1}]``. Quantiles around
    the median ``m`` are constructed via cumulative ``softplus`` offsets so the
    predicted quantile vector is guaranteed to be non-decreasing.
    """

    def __init__(
        self,
        n_features: int,
        n_quantiles: int = len(QUANTILES),
    ) -> None:
        """Initialise the quantile 1D-CNN.

        Args:
            n_features: Number of input sensor channels ``F``.
            n_quantiles: Number of quantile levels ``K`` to predict. Defaults to
                ``len(QUANTILES)``.

        Raises:
            ValueError: If ``n_features < 1`` or ``n_quantiles < 1``.
        """
        super().__init__()
        if n_quantiles < 1:
            raise ValueError(f"n_quantiles must be >= 1, got {n_quantiles}.")
        self.n_features = int(n_features)
        self.n_quantiles = int(n_quantiles)
        self.backbone = _Backbone(self.n_features)
        self.head = nn.Linear(64, self.n_quantiles)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict non-decreasing scaled quantiles of shape ``(B, K)``.

        Args:
            x: Input window tensor of shape ``(B, W, F)``.

        Returns:
            Tensor of shape ``(B, K)`` in scaled target units (``y / RUL_CAP``),
            ordered monotonically from lowest to highest quantile.

        Raises:
            ValueError: If ``x`` is not 3D or its feature dimension mismatches
                ``self.n_features``.
        """
        raw = self.head(self.backbone(x))
        if self.n_quantiles == 1:
            return raw

        # Anchor at the median index and expand outward with positive softplus steps
        # so quantile crossing (e.g. q10 > q50) is structurally impossible.
        mid = self.n_quantiles // 2
        n_lower = mid
        n_upper = self.n_quantiles - 1 - mid
        deltas = functional.softplus(raw[:, 1:])

        median = raw[:, 0]
        lower_rev: list[torch.Tensor] = []
        curr = median
        for idx in range(n_lower):
            curr = curr - deltas[:, idx]
            lower_rev.append(curr)

        upper: list[torch.Tensor] = []
        curr = median
        for idx in range(n_upper):
            curr = curr + deltas[:, n_lower + idx]
            upper.append(curr)

        ordered = [*reversed(lower_rev), median, *upper]
        return torch.stack(ordered, dim=1)


class PointCNN(nn.Module):
    """MSE ablation 1D-CNN (M3m) sharing the ``_Backbone`` feature extractor."""

    def __init__(self, n_features: int) -> None:
        """Initialise the point-prediction 1D-CNN.

        Args:
            n_features: Number of input sensor channels ``F``.

        Raises:
            ValueError: If ``n_features < 1``.
        """
        super().__init__()
        self.n_features = int(n_features)
        self.backbone = _Backbone(self.n_features)
        self.head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict point RUL estimates of shape ``(B,)`` in scaled target units.

        Args:
            x: Input window tensor of shape ``(B, W, F)``.

        Returns:
            1D tensor of shape ``(B,)``.

        Raises:
            ValueError: If ``x`` is not 3D or its feature dimension mismatches
                ``self.n_features``.
        """
        return self.head(self.backbone(x)).squeeze(-1)


def pinball_loss(
    pred: torch.Tensor,
    y: torch.Tensor,
    quantiles: Sequence[float] | torch.Tensor = QUANTILES,
) -> torch.Tensor:
    """Compute vectorised mean pinball loss across samples and quantile levels.

    Implements ``L_tau(y, yhat) = max(tau * (y - yhat), (tau - 1) * (y - yhat))``
    matching ``docs/SPEC.md`` §8 and ``aeroguard.metrics.pinball``.

    Args:
        pred: Predicted quantile tensor of shape ``(B, K)``.
        y: Target tensor of shape ``(B,)``.
        quantiles: Sequence or 1D tensor of ``K`` quantile levels in ``[0, 1]``.
            Defaults to ``QUANTILES``.

    Returns:
        Zero-dimensional tensor containing the mean pinball loss over ``B * K`` entries.

    Raises:
        ValueError: If shapes mismatch, inputs are empty, or ``quantiles`` has
            values outside ``[0, 1]``.
    """
    if pred.ndim != 2 or pred.numel() == 0:
        raise ValueError(
            f"pred must be a non-empty 2D tensor (B, K), got shape {tuple(pred.shape)}."
        )

    y_tensor = y if isinstance(y, torch.Tensor) else torch.as_tensor(y)
    if y_tensor.ndim != 1:
        raise ValueError(f"y must be a 1D tensor (B,), got shape {tuple(y_tensor.shape)}.")
    if y_tensor.shape[0] != pred.shape[0]:
        raise ValueError(
            f"Batch size mismatch: pred has {pred.shape[0]} rows, y has {y_tensor.shape[0]}."
        )

    if isinstance(quantiles, torch.Tensor):
        taus = quantiles.to(device=pred.device, dtype=pred.dtype)
    else:
        taus = torch.as_tensor(list(quantiles), device=pred.device, dtype=pred.dtype)

    if taus.ndim != 1 or taus.numel() != pred.shape[1]:
        raise ValueError(
            f"quantiles length ({taus.numel() if taus.ndim == 1 else tuple(taus.shape)}) "
            f"must match pred quantile dimension ({pred.shape[1]})."
        )
    if not torch.all(torch.isfinite(taus)) or torch.any((taus < 0.0) | (taus > 1.0)):
        raise ValueError("quantiles must contain finite values in [0, 1].")

    target = y_tensor.to(device=pred.device, dtype=pred.dtype).unsqueeze(1)
    diff = target - pred
    taus_row = taus.unsqueeze(0)
    losses = torch.maximum(taus_row * diff, (taus_row - 1.0) * diff)
    return losses.mean()


def count_parameters(model: nn.Module) -> int:
    """Count trainable scalar parameters in a PyTorch module.

    Args:
        model: PyTorch module to inspect.

    Returns:
        Total number of trainable parameters.
    """
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def save_cnn(
    model: QuantileCNN | PointCNN,
    path: str | Path,
    config: dict[str, Any],
) -> Path:
    """Save a CNN checkpoint to disk with CPU tensors and model configuration.

    Args:
        model: Trained ``QuantileCNN`` or ``PointCNN`` instance.
        path: Output checkpoint path (e.g. ``models/fd001/cnn.pt``).
        config: Checkpoint metadata dictionary (should include ``kind`` and
            ``n_features``; inferred from ``model`` when omitted).

    Returns:
        Resolved ``Path`` written to disk.

    Raises:
        TypeError: If ``model`` is neither ``QuantileCNN`` nor ``PointCNN`` when
            ``kind`` is omitted.
    """
    target = Path(path)
    ensure_dir(target.parent)

    saved_config = dict(config)
    if "kind" not in saved_config:
        if isinstance(model, QuantileCNN):
            saved_config["kind"] = "quantile"
        elif isinstance(model, PointCNN):
            saved_config["kind"] = "mse"
        else:
            raise TypeError(f"Unsupported CNN model type: {type(model).__name__}.")
    if "n_features" not in saved_config:
        saved_config["n_features"] = int(model.n_features)
    if (
        isinstance(model, QuantileCNN)
        and model.n_quantiles != len(QUANTILES)
        and "quantiles" not in saved_config
        and "n_quantiles" not in saved_config
    ):
        saved_config["n_quantiles"] = int(model.n_quantiles)

    # Always serialize CPU tensors so checkpoints load cleanly in CPU-only environments.
    cpu_state_dict = {
        key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()
    }
    torch.save({"state_dict": cpu_state_dict, "config": saved_config}, target)
    logger.info(
        "Saved %s checkpoint (%d params) to %s",
        saved_config["kind"],
        count_parameters(model),
        target,
    )
    return target


def load_cnn(path: str | Path) -> tuple[QuantileCNN | PointCNN, dict[str, Any]]:
    """Load a CNN checkpoint from disk onto CPU in evaluation mode.

    Args:
        path: Path to a checkpoint saved by :func:`save_cnn`.

    Returns:
        Tuple ``(model, config)`` where ``model`` is on CPU in ``eval()`` mode
        and ``config`` is the saved metadata dictionary.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the checkpoint structure or ``config['kind']`` is invalid.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"CNN checkpoint not found: {source}")

    # weights_only=False is safe here because checkpoints are written exclusively by save_cnn.
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if (
        not isinstance(checkpoint, dict)
        or "state_dict" not in checkpoint
        or "config" not in checkpoint
    ):
        raise ValueError(f"Invalid CNN checkpoint format in {source}.")

    config = dict(checkpoint["config"])
    if "kind" not in config or "n_features" not in config:
        raise ValueError(f"Checkpoint config must include 'kind' and 'n_features': {config}")

    kind = str(config["kind"]).strip().lower()
    n_features = int(config["n_features"])

    model: QuantileCNN | PointCNN
    if kind == "quantile":
        if "quantiles" in config:
            n_quantiles = len(config["quantiles"])
        elif "n_quantiles" in config:
            n_quantiles = int(config["n_quantiles"])
        else:
            n_quantiles = len(QUANTILES)
        model = QuantileCNN(n_features=n_features, n_quantiles=n_quantiles)
    elif kind in ("mse", "point"):
        model = PointCNN(n_features=n_features)
    else:
        raise ValueError(f"Unknown CNN checkpoint kind: {kind!r}")

    model.load_state_dict(checkpoint["state_dict"])
    model.to("cpu")
    model.eval()
    return model, config
