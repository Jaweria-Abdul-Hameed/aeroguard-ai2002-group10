"""End-to-end pipeline runner for AeroGuard.

Executes every dataset, training, calibration, evaluation, policy simulation,
cross-condition, explainability, reporting, diagram, and sample-generation step
in deterministic dependency order via ``subprocess.run([sys.executable, "-m", ...], check=True)``
with per-step wall-clock timing and stop-on-error semantics.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aeroguard.config import ROOT, SEED  # noqa: E402


@dataclass(frozen=True)
class PipelineStep:
    """Definition of a single CLI step in the AeroGuard end-to-end pipeline."""

    name: str
    module: str
    args: tuple[str, ...]
    description: str

    def command(self, python_executable: str | None = None) -> list[str]:
        """Build the ``python -m <module> ...`` command list for this step.

        Args:
            python_executable: Python interpreter path. Defaults to ``sys.executable``.

        Returns:
            Argument vector suitable for :func:`subprocess.run`.
        """
        exe = python_executable if python_executable is not None else sys.executable
        return [exe, "-m", self.module, *self.args]


PIPELINE_STEPS: tuple[PipelineStep, ...] = (
    PipelineStep(
        name="download_data",
        module="scripts.download_data",
        args=(),
        description="Download and verify the 12 NASA C-MAPSS raw dataset files",
    ),
    PipelineStep(
        name="eda",
        module="scripts.eda",
        args=(),
        description="Run exploratory data analysis and generate EDA figures/JSON",
    ),
    PipelineStep(
        name="train_baselines",
        module="aeroguard.train_baselines",
        args=(),
        description="Fit Mean and Ridge regression baselines (M0, M1) on FD001",
    ),
    PipelineStep(
        name="train_lgbm",
        module="aeroguard.train_lgbm",
        args=(),
        description="Train LightGBM point and quantile benchmarks (M2, M2q) on FD001",
    ),
    PipelineStep(
        name="train_cnn_quantile",
        module="aeroguard.train_cnn",
        args=("--kind", "quantile"),
        description="Train multi-seed Quantile 1D-CNN models (M3) on FD001",
    ),
    PipelineStep(
        name="evaluate_cnn",
        module="aeroguard.evaluate_cnn",
        args=(),
        description="Evaluate selected Quantile 1D-CNN checkpoint and plot figures",
    ),
    PipelineStep(
        name="train_cnn_mse",
        module="aeroguard.train_cnn",
        args=("--kind", "mse", "--seeds", str(SEED)),
        description="Train single-seed MSE 1D-CNN ablation (M3m) on FD001",
    ),
    PipelineStep(
        name="calibrate",
        module="aeroguard.calibrate",
        args=(),
        description="Fit CQR interval and lower-quantile calibration on FD001",
    ),
    PipelineStep(
        name="evaluate_decisions",
        module="aeroguard.evaluate_decisions",
        args=(),
        description="Evaluate cost-aware maintenance decisions across cost ratio R",
    ),
    PipelineStep(
        name="run_policy",
        module="aeroguard.run_policy",
        args=(),
        description="Run run-to-failure maintenance policy simulation on holdout engines",
    ),
    PipelineStep(
        name="cross_condition",
        module="aeroguard.cross_condition",
        args=(),
        description="Evaluate zero-shot cross-condition transfer (X1) across FD001-FD004",
    ),
    PipelineStep(
        name="regime",
        module="aeroguard.regime",
        args=("--report",),
        description="Fit and report K-Means operating-regime clustering on FD002",
    ),
    PipelineStep(
        name="train_regime",
        module="aeroguard.train_regime",
        args=(),
        description="Train and evaluate regime-aware FD002/FD004 models (X2)",
    ),
    PipelineStep(
        name="explain_report",
        module="aeroguard.explain_report",
        args=(),
        description="Generate LightGBM SHAP and CNN permutation explainability report",
    ),
    PipelineStep(
        name="summarize",
        module="aeroguard.summarize",
        args=(),
        description="Compile summary.json, Markdown tables, and results notes",
    ),
    PipelineStep(
        name="make_diagrams",
        module="scripts.make_diagrams",
        args=(),
        description="Render pipeline, CNN architecture, and decision-flow PNG diagrams",
    ),
    PipelineStep(
        name="make_samples",
        module="scripts.make_samples",
        args=(),
        description="Generate and validate representative sample CSV inputs",
    ),
)


def get_step_names() -> list[str]:
    """Return the ordered list of pipeline step names.

    Returns:
        List of step identifiers matching :data:`PIPELINE_STEPS`.
    """
    return [step.name for step in PIPELINE_STEPS]


def select_steps(from_step: str | None = None) -> list[PipelineStep]:
    """Return the ordered slice of steps starting at ``from_step``.

    Args:
        from_step: Optional step name to start from. If ``None``, all steps are
            returned.

    Returns:
        Ordered list of :class:`PipelineStep` items to execute.

    Raises:
        ValueError: If ``from_step`` does not match any step in :data:`PIPELINE_STEPS`.
    """
    if from_step is None:
        return list(PIPELINE_STEPS)

    names = get_step_names()
    if from_step not in names:
        valid = ", ".join(names)
        raise ValueError(f"Unknown step {from_step!r}. Valid steps: {valid}")
    start_idx = names.index(from_step)
    return list(PIPELINE_STEPS[start_idx:])


def format_step_list(steps: Sequence[PipelineStep] = PIPELINE_STEPS) -> str:
    """Format the pipeline steps into a human-readable numbered listing.

    Args:
        steps: Sequence of :class:`PipelineStep` entries to format.

    Returns:
        Multi-line string showing each step's index, name, module invocation,
        and description.
    """
    name_width = max(len(step.name) for step in steps)
    lines: list[str] = ["AeroGuard End-to-End Pipeline Steps:"]
    for idx, step in enumerate(steps, start=1):
        mod_cmd = " ".join(["-m", step.module, *step.args])
        lines.append(
            f"  {idx:>2}. {step.name:<{name_width}}  python {mod_cmd}  # {step.description}"
        )
    return "\n".join(lines)


def run_pipeline(
    from_step: str | None = None,
    cwd: Path = ROOT,
) -> list[dict[str, Any]]:
    """Execute the AeroGuard pipeline steps sequentially, stopping on first error.

    Args:
        from_step: Optional step name to resume from (skipping earlier steps).
        cwd: Working directory passed to :func:`subprocess.run` (defaults to
            ``aeroguard.config.ROOT``).

    Returns:
        List of per-step execution records containing ``name``, ``command``,
        ``elapsed_seconds``, and ``returncode``.

    Raises:
        ValueError: If ``from_step`` is invalid.
        subprocess.CalledProcessError: If any step exits with a non-zero status.
    """
    steps = select_steps(from_step=from_step)
    total = len(steps)
    results: list[dict[str, Any]] = []
    pipeline_start = time.perf_counter()

    print("=" * 72, flush=True)
    print(f"AeroGuard Pipeline Runner ({total} step(s), cwd={cwd})", flush=True)
    print("=" * 72, flush=True)

    for idx, step in enumerate(steps, start=1):
        cmd = step.command(sys.executable)
        cmd_display = " ".join(["-m", step.module, *step.args])
        print(f"\n[{idx}/{total}] >>> {step.name}: python {cmd_display}", flush=True)
        step_start = time.perf_counter()
        try:
            proc = subprocess.run(cmd, cwd=cwd, check=True)
        except subprocess.CalledProcessError as exc:
            elapsed = time.perf_counter() - step_start
            print(
                f"[{idx}/{total}] !!! FAILED {step.name} (exit={exc.returncode}) "
                f"after {elapsed:.2f} s",
                file=sys.stderr,
                flush=True,
            )
            raise
        elapsed = time.perf_counter() - step_start
        print(f"[{idx}/{total}] <<< DONE {step.name} in {elapsed:.2f} s", flush=True)
        results.append(
            {
                "name": step.name,
                "command": cmd,
                "elapsed_seconds": round(elapsed, 4),
                "returncode": int(proc.returncode),
            }
        )

    total_elapsed = time.perf_counter() - pipeline_start
    print("\n" + "=" * 72, flush=True)
    print(f"Pipeline Timing Summary (total: {total_elapsed:.2f} s):", flush=True)
    name_width = max(len(rec["name"]) for rec in results)
    for rec in results:
        print(f"  - {rec['name']:<{name_width}}  {rec['elapsed_seconds']:>8.2f} s", flush=True)
    print("=" * 72, flush=True)
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the end-to-end pipeline runner.

    Args:
        argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Parsed :class:`argparse.Namespace`.
    """
    parser = argparse.ArgumentParser(
        description="Run the complete AeroGuard pipeline end-to-end in dependency order."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print all pipeline steps in execution order and exit without running.",
    )
    parser.add_argument(
        "--from-step",
        type=str,
        default=None,
        choices=get_step_names(),
        help="Resume execution starting at the specified step name.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``scripts/run_all.py``.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Exit code (``0`` on success, non-zero on step failure).
    """
    args = parse_args(argv)
    if args.list:
        print(format_step_list(PIPELINE_STEPS))
        return 0

    try:
        run_pipeline(from_step=args.from_step)
    except subprocess.CalledProcessError as exc:
        return int(exc.returncode) if exc.returncode else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
