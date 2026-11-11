"""CLI pipeline to train quantile (M3) and MSE ablation (M3m) 1D-CNN models.

Builds the standardized sequence splits via
:func:`aeroguard.datasets.build_standard_dataset`, trains one CNN per requested
seed using :func:`aeroguard.models.cnn.train_cnn` with per-epoch logging, and
reports final and best validation losses per seed. Full checkpoint and metric
persistence is added in T020; ``--no-save`` skips disk writes.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from typing import Any

import torch

from aeroguard.config import CNN_SEEDS, SUBSETS
from aeroguard.datasets import build_standard_dataset
from aeroguard.models.cnn import train_cnn

logger = logging.getLogger(__name__)

__all__ = [
    "main",
    "parse_args",
    "run_train_cnn",
]


def run_train_cnn(
    subset: str = SUBSETS[0],
    kind: str = "quantile",
    seeds: Sequence[int] = CNN_SEEDS,
    max_epochs: int = 80,
    no_save: bool = False,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Train CNN models across ``seeds`` on ``subset`` train/val splits.

    Args:
        subset: C-MAPSS subset name (defaults to ``SUBSETS[0]`` / ``"FD001"``).
        kind: CNN objective, ``"quantile"`` (M3) or ``"mse"`` (M3m).
        seeds: Sequence of integer random seeds to train.
        max_epochs: Maximum training epochs per seed (defaults to ``80``).
        no_save: When ``True``, skip writing checkpoints or metric artifacts.
        device: Optional device override passed to :func:`train_cnn`.

    Returns:
        Dictionary containing training configuration, per-seed models and
        histories (``seed_runs``), ``best_seed``, and ``elapsed_seconds``.

    Raises:
        ValueError: If ``seeds`` is empty or ``max_epochs < 1``.
    """
    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("seeds must contain at least one integer seed.")
    if max_epochs < 1:
        raise ValueError(f"max_epochs must be >= 1, got {max_epochs}.")

    t0 = time.perf_counter()
    prepared = build_standard_dataset(subset=subset, fit_on=subset)
    x_train = prepared.splits["train"]["X"]
    y_train = prepared.splits["train"]["y"]
    x_val = prepared.splits["val"]["X"]
    y_val = prepared.splits["val"]["y"]

    seed_runs: dict[int, dict[str, Any]] = {}
    for seed in seed_list:
        model, history = train_cnn(
            x_train,
            y_train,
            x_val,
            y_val,
            seed=seed,
            kind=kind,
            max_epochs=max_epochs,
            device=device,
        )
        seed_runs[seed] = {
            "model": model,
            "history": history,
            "final_val_loss": float(history["val_loss"][-1]),
            "best_val_loss": float(history["best_val_loss"]),
            "best_epoch": int(history["best_epoch"]),
            "epochs_ran": int(history["epochs_ran"]),
            "device": str(history["device"]),
        }

    best_seed = min(seed_list, key=lambda seed: seed_runs[seed]["best_val_loss"])
    if no_save:
        logger.info("--no-save enabled: skipping model and metric artifact writes.")
    else:
        logger.info("Artifact persistence is implemented in T020; no files written in T019.")

    elapsed = round(time.perf_counter() - t0, 4)
    return {
        "subset": subset,
        "kind": kind,
        "seeds": seed_list,
        "max_epochs": int(max_epochs),
        "no_save": bool(no_save),
        "best_seed": best_seed,
        "seed_runs": seed_runs,
        "elapsed_seconds": elapsed,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for CNN training."""
    parser = argparse.ArgumentParser(
        description="Train quantile (M3) or MSE (M3m) 1D-CNN RUL models."
    )
    parser.add_argument(
        "--subset",
        default=SUBSETS[0],
        choices=SUBSETS,
        help=f"C-MAPSS subset to train on (default: {SUBSETS[0]}).",
    )
    parser.add_argument(
        "--kind",
        default="quantile",
        choices=("quantile", "mse"),
        help="CNN objective: 'quantile' (M3) or 'mse' (M3m) (default: quantile).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(CNN_SEEDS),
        help=f"Random seeds to train (default: {' '.join(map(str, CNN_SEEDS))}).",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=80,
        help="Maximum training epochs per seed (default: 80).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Train without writing checkpoints or metrics to disk.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for CNN training."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    result = run_train_cnn(
        subset=args.subset,
        kind=args.kind,
        seeds=args.seeds,
        max_epochs=args.max_epochs,
        no_save=args.no_save,
    )

    print(
        f"CNN training complete (subset={result['subset']}, kind={result['kind']}, "
        f"max_epochs={result['max_epochs']}, no_save={result['no_save']}, "
        f"runtime={result['elapsed_seconds']:.2f}s):"
    )
    for seed in result["seeds"]:
        run = result["seed_runs"][seed]
        print(
            f"  seed={seed}: final_val_loss={run['final_val_loss']:.6f}, "
            f"best_val_loss={run['best_val_loss']:.6f} "
            f"(best_epoch={run['best_epoch']}/{run['epochs_ran']}, device={run['device']})"
        )
    best_seed = result["best_seed"]
    print(
        f"Selected seed by best_val_loss: {best_seed} "
        f"({result['seed_runs'][best_seed]['best_val_loss']:.6f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
