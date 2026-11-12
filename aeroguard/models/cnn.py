"""Quantile and point 1D-CNN architectures, pinball loss, and checkpoint I/O.

Implements the core quantile 1D-CNN (``M3``) with a monotonic quantile head and
the MSE point-prediction ablation (``M3m``) specified in ``docs/SPEC.md`` §8
and §13, along with vectorised pinball loss and CPU-safe checkpoint helpers.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional
from torch.utils.data import DataLoader, TensorDataset

from aeroguard.config import QUANTILES, RUL_CAP, SEED
from aeroguard.utils import ensure_dir, get_device, set_seed

logger = logging.getLogger(__name__)

__all__ = [
    "PointCNN",
    "QuantileCNN",
    "count_parameters",
    "load_cnn",
    "pinball_loss",
    "predict_point",
    "predict_quantiles",
    "save_cnn",
    "train_cnn",
]


class _Backbone(nn.Module):
    """Shared 1D-CNN feature extractor operating on ``(B, W, F)`` windows."""

    def __init__(self, n_features: int) -> None:
        """Initialise the convolutional feature extractor for ``n_features`` channels."""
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


def _validate_sequence_array(values: np.ndarray, name: str) -> np.ndarray:
    """Validate and convert a 3D sequence window array to contiguous float32."""
    arr = np.ascontiguousarray(values, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"{name} must be a 3D array (N, W, F), got shape {arr.shape}.")
    if arr.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one window, got shape {arr.shape}.")
    if arr.shape[1] < 6:
        raise ValueError(f"{name} window length W must be >= 6, got {arr.shape[1]}.")
    if arr.shape[2] < 1:
        raise ValueError(f"{name} feature count F must be >= 1, got {arr.shape[2]}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _validate_targets_array(values: np.ndarray, expected_rows: int, name: str) -> np.ndarray:
    """Validate and convert a 1D RUL target array to contiguous float32."""
    arr = np.ascontiguousarray(values, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if arr.shape[0] != expected_rows:
        raise ValueError(
            f"Sample count mismatch for {name}: got {arr.shape[0]}, expected {expected_rows}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def train_cnn(
    X_train: np.ndarray,  # noqa: N803
    y_train: np.ndarray,
    X_val: np.ndarray,  # noqa: N803
    y_val: np.ndarray,
    seed: int = SEED,
    kind: str = "quantile",
    max_epochs: int = 80,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    lr_factor: float = 0.5,
    lr_patience: int = 5,
    early_stopping_patience: int = 12,
    device: str | torch.device | None = None,
) -> tuple[QuantileCNN | PointCNN, dict[str, Any]]:
    """Train a quantile or MSE 1D-CNN with LR scheduling and early stopping.

    Targets ``y_train`` and ``y_val`` are expected in cycles and scaled by
    ``1 / RUL_CAP`` for training and loss evaluation. The best validation
    checkpoint weights are restored and returned on CPU in evaluation mode.

    Args:
        X_train: Training windows of shape ``(N_train, W, F)``.
        y_train: Training RUL targets in cycles of shape ``(N_train,)``.
        X_val: Validation windows of shape ``(N_val, W, F)``.
        y_val: Validation RUL targets in cycles of shape ``(N_val,)``.
        seed: Random seed applied before model creation and shuffling.
        kind: Model objective, either ``"quantile"`` (M3) or ``"mse"`` (M3m).
        max_epochs: Maximum number of training epochs (default ``80``).
        batch_size: Mini-batch size for training (default ``256``).
        lr: Initial Adam learning rate (default ``1e-3``).
        weight_decay: Adam L2 weight decay (default ``1e-4``).
        lr_factor: Multiplicative factor for ``ReduceLROnPlateau`` (default ``0.5``).
        lr_patience: Epochs without validation improvement before reducing LR
            (default ``5``).
        early_stopping_patience: Consecutive epochs without validation improvement
            before stopping early (default ``12``).
        device: Optional compute device override (``"cpu"``, ``"cuda"``, or
            ``torch.device``). Defaults to :func:`aeroguard.utils.get_device`.

    Returns:
        Tuple ``(model, history)`` where ``model`` is on CPU in ``eval()`` mode
        with the best validation weights restored, and ``history`` contains
        per-epoch ``train_loss``, ``val_loss``, ``lr``, ``seconds`` lists plus
        ``best_epoch``, ``best_val_loss``, ``epochs_ran``, ``device``, ``kind``,
        and ``seed``.

    Raises:
        ValueError: If ``kind``, hyperparameters, or input shapes/values are invalid.
        RuntimeError: If training fails to produce a finite validation loss.
    """
    kind_norm = str(kind).strip().lower()
    if kind_norm not in ("quantile", "mse"):
        raise ValueError(f"Unsupported CNN kind {kind!r}; expected 'quantile' or 'mse'.")
    if max_epochs < 1:
        raise ValueError(f"max_epochs must be >= 1, got {max_epochs}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if lr <= 0.0:
        raise ValueError(f"lr must be > 0, got {lr}.")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}.")
    if lr_patience < 0:
        raise ValueError(f"lr_patience must be >= 0, got {lr_patience}.")
    if early_stopping_patience < 1:
        raise ValueError(f"early_stopping_patience must be >= 1, got {early_stopping_patience}.")

    x_tr = _validate_sequence_array(X_train, "X_train")
    x_va = _validate_sequence_array(X_val, "X_val")
    if x_va.shape[2] != x_tr.shape[2]:
        raise ValueError(
            f"Feature count mismatch: X_train has {x_tr.shape[2]}, X_val has {x_va.shape[2]}."
        )
    y_tr = _validate_targets_array(y_train, x_tr.shape[0], "y_train")
    y_va = _validate_targets_array(y_val, x_va.shape[0], "y_val")

    rul_scale = np.float32(RUL_CAP)
    y_tr_scaled = y_tr / rul_scale
    y_va_scaled = y_va / rul_scale

    seed_int = int(seed)
    set_seed(seed_int)
    target_device = torch.device(device) if device else get_device()
    logger.info(
        "Training %s CNN on device=%s (seed=%d, n_train=%d, n_val=%d, max_epochs=%d)",
        kind_norm,
        target_device,
        seed_int,
        x_tr.shape[0],
        x_va.shape[0],
        max_epochs,
    )

    n_features = int(x_tr.shape[2])
    model: QuantileCNN | PointCNN
    if kind_norm == "quantile":
        model = QuantileCNN(n_features=n_features, n_quantiles=len(QUANTILES))
        taus_tensor: torch.Tensor | None = torch.tensor(
            QUANTILES, device=target_device, dtype=torch.float32
        )
    else:
        model = PointCNN(n_features=n_features)
        taus_tensor = None
    model.to(target_device)

    use_pin_memory = target_device.type == "cuda"
    cpu_generator = torch.Generator(device="cpu")
    cpu_generator.manual_seed(seed_int)

    train_dataset = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr_scaled))
    val_dataset = TensorDataset(torch.from_numpy(x_va), torch.from_numpy(y_va_scaled))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=cpu_generator,
        pin_memory=use_pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(batch_size, 1024),
        shuffle=False,
        pin_memory=use_pin_memory,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=lr_factor,
        patience=lr_patience,
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    lrs: list[float] = []
    seconds_list: list[float] = []

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        epoch_start = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])

        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for xb, yb in train_loader:
            xb_dev = xb.to(target_device, non_blocking=use_pin_memory)
            yb_dev = yb.to(target_device, non_blocking=use_pin_memory)
            optimizer.zero_grad()
            pred = model(xb_dev)
            loss = (
                pinball_loss(pred, yb_dev, taus_tensor)
                if taus_tensor is not None
                else functional.mse_loss(pred, yb_dev)
            )
            loss.backward()
            optimizer.step()
            batch_n = int(xb_dev.shape[0])
            train_loss_sum += float(loss.detach().item()) * batch_n
            train_count += batch_n

        train_loss = train_loss_sum / float(train_count)

        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb_dev = xb.to(target_device, non_blocking=use_pin_memory)
                yb_dev = yb.to(target_device, non_blocking=use_pin_memory)
                pred = model(xb_dev)
                loss = (
                    pinball_loss(pred, yb_dev, taus_tensor)
                    if taus_tensor is not None
                    else functional.mse_loss(pred, yb_dev)
                )
                batch_n = int(xb_dev.shape[0])
                val_loss_sum += float(loss.detach().item()) * batch_n
                val_count += batch_n

        val_loss = val_loss_sum / float(val_count)
        elapsed = time.perf_counter() - epoch_start

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        lrs.append(current_lr)
        seconds_list.append(elapsed)

        logger.info(
            "Seed %d | Epoch %02d/%02d | train_loss=%.6f | val_loss=%.6f | lr=%.2e | %.2fs",
            seed_int,
            epoch,
            max_epochs,
            train_loss,
            val_loss,
            current_lr,
            elapsed,
        )

        if math.isfinite(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = {
                key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()
            }
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        scheduler.step(val_loss)
        if epochs_no_improve >= early_stopping_patience:
            logger.info(
                "Early stopping for seed %d at epoch %d (best_epoch=%d, best_val_loss=%.6f)",
                seed_int,
                epoch,
                best_epoch,
                best_val_loss,
            )
            break

    if best_state_dict is None:
        raise RuntimeError("Training failed to produce a finite validation loss.")

    model.to("cpu")
    model.load_state_dict(best_state_dict)
    model.eval()

    history: dict[str, Any] = {
        "train_loss": train_losses,
        "val_loss": val_losses,
        "lr": lrs,
        "seconds": seconds_list,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_ran": len(train_losses),
        "device": str(target_device),
        "kind": kind_norm,
        "seed": seed_int,
    }
    return model, history


def _predict_cycles(
    model: nn.Module,
    X: np.ndarray,  # noqa: N803
    batch_size: int = 1024,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Run batched forward inference and convert scaled predictions back to cycles."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    x_arr = np.ascontiguousarray(X, dtype=np.float32)
    if x_arr.ndim != 3:
        raise ValueError(f"X must be a 3D array (N, W, F), got shape {x_arr.shape}.")
    if x_arr.shape[1] < 6:
        raise ValueError(f"X window length W must be >= 6, got {x_arr.shape[1]}.")
    if hasattr(model, "n_features") and x_arr.shape[2] != int(model.n_features):
        raise ValueError(
            f"Expected {model.n_features} features in last dimension, got {x_arr.shape[2]}."
        )
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("X must contain only finite values.")

    orig_device = next((param.device for param in model.parameters()), torch.device("cpu"))
    target_device = torch.device(device) if device else orig_device
    was_training = model.training

    try:
        if target_device != orig_device:
            model.to(target_device)
        model.eval()
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, x_arr.shape[0], batch_size):
                xb = torch.from_numpy(x_arr[start : start + batch_size]).to(target_device)
                pred_cycles = model(xb) * float(RUL_CAP)
                outputs.append(pred_cycles.detach().cpu().numpy())
    finally:
        if target_device != orig_device:
            model.to(orig_device)
        model.train(was_training)

    return np.concatenate(outputs, axis=0)


def predict_quantiles(
    model: QuantileCNN,
    X: np.ndarray,  # noqa: N803
    batch_size: int = 1024,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Predict RUL quantiles in flight cycles for sequence windows ``X``.

    Args:
        model: Trained :class:`QuantileCNN` model.
        X: Input windows of shape ``(N, W, F)``.
        batch_size: Inference batch size (default ``1024``).
        device: Optional inference device override. Defaults to ``model``'s
            current device (typically CPU).

    Returns:
        NumPy array of shape ``(N, K)`` in cycles.

    Raises:
        ValueError: If ``X`` is invalid or ``model`` does not emit 2D quantile
            outputs.
    """
    x_arr = np.asarray(X)
    if x_arr.ndim == 3 and x_arr.shape[0] == 0:
        if x_arr.shape[1] < 6:
            raise ValueError(f"X window length W must be >= 6, got {x_arr.shape[1]}.")
        if hasattr(model, "n_features") and x_arr.shape[2] != int(model.n_features):
            raise ValueError(
                f"Expected {model.n_features} features in last dimension, got {x_arr.shape[2]}."
            )
        n_quantiles = int(getattr(model, "n_quantiles", len(QUANTILES)))
        return np.empty((0, n_quantiles), dtype=np.float32)

    preds = _predict_cycles(model, X, batch_size=batch_size, device=device)
    if preds.ndim != 2:
        raise ValueError(
            f"predict_quantiles expected 2D model output (N, K), got shape {preds.shape}."
        )
    return preds


def predict_point(
    model: PointCNN,
    X: np.ndarray,  # noqa: N803
    batch_size: int = 1024,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Predict point RUL estimates in flight cycles for sequence windows ``X``.

    Args:
        model: Trained :class:`PointCNN` model.
        X: Input windows of shape ``(N, W, F)``.
        batch_size: Inference batch size (default ``1024``).
        device: Optional inference device override. Defaults to ``model``'s
            current device (typically CPU).

    Returns:
        1D NumPy array of shape ``(N,)`` in cycles.

    Raises:
        ValueError: If ``X`` is invalid or ``model`` does not emit 1D point
            outputs.
    """
    x_arr = np.asarray(X)
    if x_arr.ndim == 3 and x_arr.shape[0] == 0:
        if x_arr.shape[1] < 6:
            raise ValueError(f"X window length W must be >= 6, got {x_arr.shape[1]}.")
        if hasattr(model, "n_features") and x_arr.shape[2] != int(model.n_features):
            raise ValueError(
                f"Expected {model.n_features} features in last dimension, got {x_arr.shape[2]}."
            )
        return np.empty((0,), dtype=np.float32)

    preds = _predict_cycles(model, X, batch_size=batch_size, device=device)
    if preds.ndim != 1:
        raise ValueError(f"predict_point expected 1D model output (N,), got shape {preds.shape}.")
    return preds
