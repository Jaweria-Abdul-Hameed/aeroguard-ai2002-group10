"""Run-to-failure maintenance policy evaluation and cost sensitivity CLI.

Evaluates operational maintenance policies along full run-to-failure engine trajectories
on the holdout set (``val`` U ``calib``) as specified in ``docs/SPEC.md`` §11 and §13:
- Policies evaluated:
  - Quantile 1D-CNN across all cost ratios ``R`` in ``POLICY_R_GRID`` (calibrated lower curves).
  - LightGBM point benchmark (pull when yhat <= PULL_THRESHOLD).
  - Oracle policy (pull when true RUL <= PULL_THRESHOLD).
- Asserts that in-service failures are non-increasing in ``R``.
- Evaluates cost sensitivity across failure penalty costs in {50, 150, 500}.
- Chooses and reports the optimal ``R*`` minimising total cost for each failure cost.
- Saves ``reports/metrics/policy_<subset>.json`` and two 150-dpi figures:
  - ``policy_tradeoff_<subset>.png``
  - ``policy_cost_<subset>.png``
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

if matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from aeroguard.calibration import apply_lower_quantile_shifts  # noqa: E402
from aeroguard.config import (  # noqa: E402
    FIG_DPI,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    POLICY_COST_FAILURE,
    POLICY_COST_WASTED_CYCLE,
    POLICY_R_GRID,
    QUANTILES,
    SUBSETS,
)
from aeroguard.datasets import build_standard_dataset  # noqa: E402
from aeroguard.decision import decision_quantile, decision_rul  # noqa: E402
from aeroguard.evaluation import records_to_markdown  # noqa: E402
from aeroguard.models.cnn import load_cnn, predict_quantiles  # noqa: E402
from aeroguard.models.lgbm import load_booster  # noqa: E402
from aeroguard.plotting import savefig  # noqa: E402
from aeroguard.policy import evaluate_policy_cost, simulate_policy  # noqa: E402
from aeroguard.utils import ensure_dir, load_json, round_floats, save_json, timestamp  # noqa: E402

logger = logging.getLogger(__name__)

POLICY_SENSITIVITY_COSTS: tuple[float, float, float] = (50.0, 150.0, 500.0)

__all__ = [
    "POLICY_SENSITIVITY_COSTS",
    "main",
    "plot_policy_cost",
    "plot_policy_tradeoff",
    "run_policy_simulation",
]


def plot_policy_tradeoff(
    cnn_records: Sequence[Mapping[str, Any]],
    lgbm_record: Mapping[str, Any],
    oracle_record: Mapping[str, Any],
    path: str | Path,
    subset: str = SUBSETS[0],
) -> Path:
    """Plot trade-off curves of failures and mean wasted cycles vs. cost ratio R.

    Renders a 1x2 panel comparing the Quantile CNN across ``POLICY_R_GRID`` with
    horizontal benchmark markers for the LightGBM point baseline and the Oracle.

    Args:
        cnn_records: Sequence of policy result dicts for CNN across ``POLICY_R_GRID``.
        lgbm_record: Policy result dict for LightGBM point baseline.
        oracle_record: Policy result dict for Oracle policy.
        path: Destination PNG file path.
        subset: C-MAPSS subset name displayed in the figure title.

    Returns:
        Resolved ``Path`` to the saved 150-dpi PNG figure.
    """
    out_path = Path(path).resolve()
    ensure_dir(out_path.parent)

    r_vals = [float(rec["R"]) for rec in cnn_records]
    failures = [int(rec["failures"]) for rec in cnn_records]
    mean_wasted = [float(rec["mean_wasted_cycles"]) for rec in cnn_records]

    lgbm_fail = int(lgbm_record["failures"])
    lgbm_wasted = float(lgbm_record["mean_wasted_cycles"])
    oracle_fail = int(oracle_record["failures"])
    oracle_wasted = float(oracle_record["mean_wasted_cycles"])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=FIG_DPI)

    # Left panel: In-service failures vs R
    ax_fail = axes[0]
    ax_fail.plot(
        r_vals,
        failures,
        marker="o",
        color="#1976D2",
        linewidth=2.2,
        markersize=6,
        label="CNN Quantile (CQR)",
    )
    ax_fail.axhline(
        lgbm_fail,
        color="#F57C00",
        linestyle="--",
        linewidth=1.8,
        label=f"LightGBM point ({lgbm_fail})",
    )
    ax_fail.axhline(
        oracle_fail,
        color="#388E3C",
        linestyle=":",
        linewidth=2.0,
        label=f"Oracle ({oracle_fail})",
    )

    ax_fail.set_title(f"In-Service Failures vs. Cost Ratio R ({subset} Holdout)", fontsize=11)
    ax_fail.set_xlabel("Cost Ratio R (late removal penalty multiplier)", fontsize=10)
    ax_fail.set_ylabel("In-Service Failures (count)", fontsize=10)
    ax_fail.set_xticks(list(POLICY_R_GRID))
    max_fail = max(max(failures), lgbm_fail, oracle_fail, 1)
    ax_fail.set_ylim(-0.2, max_fail + 0.8)
    ax_fail.grid(True, linestyle="--", alpha=0.5)
    ax_fail.legend(loc="upper right", frameon=True, fontsize=9)

    # Right panel: Mean wasted cycles vs R
    ax_wasted = axes[1]
    ax_wasted.plot(
        r_vals,
        mean_wasted,
        marker="s",
        color="#1976D2",
        linewidth=2.2,
        markersize=6,
        label="CNN Quantile (CQR)",
    )
    ax_wasted.axhline(
        lgbm_wasted,
        color="#F57C00",
        linestyle="--",
        linewidth=1.8,
        label=f"LightGBM point ({lgbm_wasted:.1f})",
    )
    ax_wasted.axhline(
        oracle_wasted,
        color="#388E3C",
        linestyle=":",
        linewidth=2.0,
        label=f"Oracle ({oracle_wasted:.1f})",
    )

    ax_wasted.set_title(f"Mean Wasted Cycles vs. Cost Ratio R ({subset} Holdout)", fontsize=11)
    ax_wasted.set_xlabel("Cost Ratio R (late removal penalty multiplier)", fontsize=10)
    ax_wasted.set_ylabel("Mean Wasted Cycles per Engine", fontsize=10)
    ax_wasted.set_xticks(list(POLICY_R_GRID))
    ax_wasted.grid(True, linestyle="--", alpha=0.5)
    ax_wasted.legend(loc="upper left", frameon=True, fontsize=9)

    savefig(fig, out_path)
    return out_path


def plot_policy_cost(
    cnn_records: Sequence[Mapping[str, Any]],
    lgbm_record: Mapping[str, Any],
    oracle_record: Mapping[str, Any],
    optimal_r_by_cost: Mapping[float, int],
    path: str | Path,
    subset: str = SUBSETS[0],
) -> Path:
    """Plot total policy maintenance cost vs. cost ratio R across failure costs.

    Displays cost curves for failure costs {50, 150, 500} and highlights the
    optimal cost-minimising ratio ``R*`` for each setting.

    Args:
        cnn_records: Sequence of policy result dicts for CNN across ``POLICY_R_GRID``.
        lgbm_record: Policy result dict for LightGBM point baseline.
        oracle_record: Policy result dict for Oracle policy.
        optimal_r_by_cost: Mapping from failure penalty cost to optimal ``R*``.
        path: Destination PNG file path.
        subset: C-MAPSS subset name displayed in the figure title.

    Returns:
        Resolved ``Path`` to the saved 150-dpi PNG figure.
    """
    out_path = Path(path).resolve()
    ensure_dir(out_path.parent)

    r_vals = [float(rec["R"]) for rec in cnn_records]
    cost_styles = {
        50.0: ("#1976D2", "solid", 4.0),  # Blue wide base
        150.0: ("#2E7D32", "dashed", 2.6),  # Green dashed
        500.0: ("#C62828", "dotted", 1.8),  # Red dotted
    }

    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=FIG_DPI)

    for c_fail, (color, linestyle, lw) in cost_styles.items():
        key_str = f"{c_fail:.1f}"
        cnn_costs = [
            float(rec["costs_by_failure_cost"][key_str]["total_cost"]) for rec in cnn_records
        ]
        label = f"CNN Quantile (C_fail = {int(c_fail)})"
        if c_fail == POLICY_COST_FAILURE:
            label += " [Default]"

        ax.plot(
            r_vals,
            cnn_costs,
            marker="o",
            color=color,
            linestyle=linestyle,
            linewidth=lw,
            markersize=5,
            label=label,
        )

        # Highlight optimal R*
        opt_r = optimal_r_by_cost.get(c_fail)
        if opt_r is not None and opt_r in r_vals:
            idx = r_vals.index(float(opt_r))
            opt_cost = cnn_costs[idx]
            ax.scatter(
                [float(opt_r)],
                [opt_cost],
                marker="*",
                s=160,
                color="#FFD700",
                edgecolor="black",
                zorder=6,
            )

        # Plot comparator reference lines (LightGBM & Oracle) for each failure cost
        lgbm_cost = float(lgbm_record["costs_by_failure_cost"][key_str]["total_cost"])
        oracle_cost = float(oracle_record["costs_by_failure_cost"][key_str]["total_cost"])
        ax.axhline(
            lgbm_cost,
            color=color,
            linestyle="--",
            alpha=0.4,
            linewidth=1.0,
        )
        ax.axhline(
            oracle_cost,
            color=color,
            linestyle=":",
            alpha=0.4,
            linewidth=1.0,
        )

    # Extra dummy legend entries for line styles
    ax.plot([], [], color="grey", linestyle="--", linewidth=1.2, label="LightGBM point baseline")
    ax.plot([], [], color="grey", linestyle=":", linewidth=1.2, label="Oracle comparator")
    ax.scatter(
        [],
        [],
        marker="*",
        s=120,
        color="#FFD700",
        edgecolor="black",
        label="Optimal R* (min total cost)",
    )

    all_zero_failures = all(int(rec["failures"]) == 0 for rec in cnn_records)
    title = f"Total Policy Cost vs. Cost Ratio R across Failure Penalties ({subset} Holdout)"
    if all_zero_failures:
        title += "\n(0 in-service failures across all R; cost equals wasted cycles)"

    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel("Cost Ratio R (late removal penalty multiplier)", fontsize=10)
    ax.set_ylabel("Total Policy Cost (cost units, cost_wasted = 1.0)", fontsize=10)
    ax.set_xticks(list(POLICY_R_GRID))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    savefig(fig, out_path)
    return out_path


def run_policy_simulation(
    subset: str = SUBSETS[0],
    model_dir: str | Path | None = None,
    metrics_dir: str | Path | None = None,
    figures_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute complete maintenance policy simulation pipeline on the holdout split.

    Args:
        subset: C-MAPSS subset identifier (defaults to ``"FD001"``).
        model_dir: Directory containing trained artifacts (defaults to
            ``models/<subset_lower>``).
        metrics_dir: Destination directory for JSON metrics (defaults to
            ``reports/metrics``).
        figures_dir: Destination directory for PNG plots (defaults to
            ``reports/figures``).

    Returns:
        Dictionary containing simulation payload, paths, and execution stats.
    """
    t0 = time.perf_counter()
    if subset not in SUBSETS:
        raise ValueError(f"Invalid subset {subset!r}; expected one of {SUBSETS}.")

    sub_lower = subset.lower()
    target_model_dir = (
        Path(model_dir).resolve() if model_dir is not None else (MODELS_DIR / sub_lower).resolve()
    )
    target_metrics_dir = (
        Path(metrics_dir).resolve() if metrics_dir is not None else METRICS_DIR.resolve()
    )
    target_figures_dir = (
        Path(figures_dir).resolve() if figures_dir is not None else FIGURES_DIR.resolve()
    )

    ensure_dir(target_metrics_dir)
    ensure_dir(target_figures_dir)

    # 1. Load prepared dataset and holdout set (val U calib, full trajectories)
    logger.info("Loading dataset and holdout split for %s...", subset)
    prepared = build_standard_dataset(subset=subset, fit_on=subset)
    holdout = prepared.holdout()

    trajectories_df = holdout["meta"].copy()
    last_cycles = trajectories_df.groupby("engine_id")["cycle"].max().to_dict()
    trajectories_df["last_cycle"] = trajectories_df["engine_id"].map(last_cycles)
    trajectories_df["y_true"] = holdout["y"]
    trajectories_df["y_uncapped"] = holdout["y_uncapped"]

    # 2. Load trained models: CNN + calibration shifts, and LightGBM point model
    cnn_ckpt_path = target_model_dir / "cnn.pt"
    cnn_model, _ = load_cnn(cnn_ckpt_path)

    cal_path = target_model_dir / "calibration.json"
    if not cal_path.is_file():
        raise FileNotFoundError(f"Calibration shifts not found at {cal_path}.")
    cal_data = load_json(cal_path)
    s_lower = cal_data["s_lower"]

    lgbm_path = target_model_dir / "lgbm_point.txt"
    lgbm_booster = load_booster(lgbm_path)

    # 3. Generate per-cycle predictions
    logger.info("Generating holdout model predictions across %d cycles...", len(trajectories_df))
    q_preds = predict_quantiles(cnn_model, holdout["X"])
    lower_curve = apply_lower_quantile_shifts(q_preds, s_lower, quantiles=QUANTILES)

    x_tab = prepared.tabular("holdout")
    trajectories_df["lgbm_yhat"] = lgbm_booster.predict(x_tab)
    trajectories_df["oracle_rul"] = trajectories_df["y_uncapped"]

    # Helper to evaluate cost sensitivity dictionary across {50, 150, 500}
    def _calc_sensitivity(wasted: float, fails: int, n_eng: int) -> dict[str, dict[str, float]]:
        """Evaluate total and per-engine policy cost across sensitivity failure penalties."""
        sens: dict[str, dict[str, float]] = {}
        for c_fail in POLICY_SENSITIVITY_COSTS:
            tot = evaluate_policy_cost(
                total_wasted_cycles=wasted,
                failures=fails,
                cost_wasted=POLICY_COST_WASTED_CYCLE,
                cost_failure=c_fail,
            )
            cpe = tot / n_eng if n_eng > 0 else 0.0
            sens[f"{c_fail:.1f}"] = {
                "total_cost": float(tot),
                "cost_per_engine": float(cpe),
            }
        return sens

    # 4. Simulate Comparators: Oracle & LightGBM point
    logger.info("Simulating comparator policies (Oracle and LightGBM point)...")
    res_oracle = simulate_policy(
        trajectories_df,
        rul_col="oracle_rul",
        cost_wasted=POLICY_COST_WASTED_CYCLE,
        cost_failure=POLICY_COST_FAILURE,
    )
    res_oracle["model"] = "oracle"
    res_oracle["costs_by_failure_cost"] = _calc_sensitivity(
        res_oracle["total_wasted_cycles"],
        res_oracle["failures"],
        res_oracle["n_engines"],
    )

    res_lgbm = simulate_policy(
        trajectories_df,
        rul_col="lgbm_yhat",
        cost_wasted=POLICY_COST_WASTED_CYCLE,
        cost_failure=POLICY_COST_FAILURE,
    )
    res_lgbm["model"] = "lgbm_point"
    res_lgbm["costs_by_failure_cost"] = _calc_sensitivity(
        res_lgbm["total_wasted_cycles"],
        res_lgbm["failures"],
        res_lgbm["n_engines"],
    )

    # 5. Simulate Quantile CNN across POLICY_R_GRID
    logger.info("Simulating Quantile CNN policies across POLICY_R_GRID: %s...", POLICY_R_GRID)
    cnn_records: list[dict[str, Any]] = []
    cnn_by_r: dict[str, dict[str, Any]] = {}
    failures_list: list[int] = []

    for r_val in POLICY_R_GRID:
        col_name = f"cnn_dec_R{r_val}"
        trajectories_df[col_name] = decision_rul(lower_curve, float(r_val))

        sim_res = simulate_policy(
            trajectories_df,
            rul_col=col_name,
            cost_wasted=POLICY_COST_WASTED_CYCLE,
            cost_failure=POLICY_COST_FAILURE,
        )
        sim_res["model"] = "cnn_quantile"
        sim_res["R"] = int(r_val)
        sim_res["tau"] = decision_quantile(float(r_val))
        sim_res["costs_by_failure_cost"] = _calc_sensitivity(
            sim_res["total_wasted_cycles"],
            sim_res["failures"],
            sim_res["n_engines"],
        )

        failures_list.append(int(sim_res["failures"]))
        cnn_records.append(sim_res)
        cnn_by_r[str(r_val)] = sim_res

    # 6. Acceptance assertion: failures non-increasing in R
    logger.info("Asserting failures non-increasing in R: %s...", failures_list)
    assert all(
        curr <= prev for prev, curr in zip(failures_list, failures_list[1:], strict=False)
    ), f"Failures are not non-increasing in R: {failures_list}"

    # Also assert SPEC §1 criterion: at R >= 5 failures are <= R = 1 policy
    r1_failures = cnn_by_r["1"]["failures"]
    for r_cand in POLICY_R_GRID:
        if r_cand >= 5 and str(r_cand) in cnn_by_r:
            assert cnn_by_r[str(r_cand)]["failures"] <= r1_failures, (
                f"Failures at R={r_cand} ({cnn_by_r[str(r_cand)]['failures']}) > "
                f"R=1 ({r1_failures})"
            )

    # 7. Optimal R* selection for each failure cost penalty
    optimal_r_by_failure_cost: dict[float, int] = {}
    for c_fail in POLICY_SENSITIVITY_COSTS:
        key_str = f"{c_fail:.1f}"
        best_r = min(
            POLICY_R_GRID,
            key=lambda r: cnn_by_r[str(r)]["costs_by_failure_cost"][key_str]["total_cost"],
        )
        optimal_r_by_failure_cost[c_fail] = int(best_r)
        logger.info("Optimal R* for failure cost %s: R=%d", c_fail, best_r)

    # Convert pull_cycles dict keys to strings for clean JSON serialization
    def _serializable_pull_cycles(pull_dict: Mapping[Any, Any]) -> dict[str, int | None]:
        """Convert engine ID keys and optional pull cycles to JSON-safe primitives."""
        return {str(k): (int(v) if v is not None else None) for k, v in pull_dict.items()}

    # Clean serializable records
    clean_cnn_records: list[dict[str, Any]] = []
    for rec in cnn_records:
        rec_copy = dict(rec)
        rec_copy["pull_cycles"] = _serializable_pull_cycles(rec["pull_cycles"])
        clean_cnn_records.append(round_floats(rec_copy))

    clean_oracle = dict(res_oracle)
    clean_oracle["pull_cycles"] = _serializable_pull_cycles(res_oracle["pull_cycles"])
    clean_oracle = round_floats(clean_oracle)

    clean_lgbm = dict(res_lgbm)
    clean_lgbm["pull_cycles"] = _serializable_pull_cycles(res_lgbm["pull_cycles"])
    clean_lgbm = round_floats(clean_lgbm)

    # 8. Render figures
    tradeoff_fig_path = target_figures_dir / f"policy_tradeoff_{sub_lower}.png"
    plot_policy_tradeoff(
        cnn_records=clean_cnn_records,
        lgbm_record=clean_lgbm,
        oracle_record=clean_oracle,
        path=tradeoff_fig_path,
        subset=subset,
    )

    cost_fig_path = target_figures_dir / f"policy_cost_{sub_lower}.png"
    plot_policy_cost(
        cnn_records=clean_cnn_records,
        lgbm_record=clean_lgbm,
        oracle_record=clean_oracle,
        optimal_r_by_cost=optimal_r_by_failure_cost,
        path=cost_fig_path,
        subset=subset,
    )

    # 9. Save metrics JSON
    metrics_path = target_metrics_dir / f"policy_{sub_lower}.json"
    payload: dict[str, Any] = {
        "subset": subset,
        "n_holdout_engines": int(clean_oracle["n_engines"]),
        "cost_wasted": float(POLICY_COST_WASTED_CYCLE),
        "default_cost_failure": float(POLICY_COST_FAILURE),
        "sensitivity_failure_costs": [float(c) for c in POLICY_SENSITIVITY_COSTS],
        "r_grid": list(POLICY_R_GRID),
        "optimal_r_by_failure_cost": {f"{c:.1f}": r for c, r in optimal_r_by_failure_cost.items()},
        "cnn_policies": clean_cnn_records,
        "by_r": {str(rec["R"]): rec for rec in clean_cnn_records},
        "comparators": {
            "lgbm_point": clean_lgbm,
            "oracle": clean_oracle,
        },
        "created": timestamp(),
    }
    save_json(payload, metrics_path)

    elapsed = time.perf_counter() - t0
    logger.info("Saved policy metrics to %s in %.2f s", metrics_path, elapsed)

    return {
        "subset": subset,
        "metrics_path": metrics_path,
        "figure_paths": [tradeoff_fig_path, cost_fig_path],
        "payload": payload,
        "elapsed_seconds": elapsed,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for policy simulation."""
    parser = argparse.ArgumentParser(
        description="Simulate run-to-failure maintenance policies on holdout engines."
    )
    parser.add_argument(
        "--subset",
        default=SUBSETS[0],
        choices=SUBSETS,
        help="C-MAPSS subset identifier (defaults to FD001).",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        type=Path,
        help="Path to trained model directory (defaults to models/<subset>).",
    )
    parser.add_argument(
        "--metrics-dir",
        default=None,
        type=Path,
        help="Destination directory for metrics JSON.",
    )
    parser.add_argument(
        "--figures-dir",
        default=None,
        type=Path,
        help="Destination directory for PNG figures.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for maintenance policy simulation and plotting."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    result = run_policy_simulation(
        subset=args.subset,
        model_dir=args.model_dir,
        metrics_dir=args.metrics_dir,
        figures_dir=args.figures_dir,
    )

    payload = result["payload"]
    summary_rows: list[dict[str, Any]] = []

    # Format table rows for CNN across R
    for rec in payload["cnn_policies"]:
        r_val = rec["R"]
        summary_rows.append(
            {
                "policy": f"CNN (R={r_val})",
                "failures": rec["failures"],
                "failure_rate": rec["failure_rate"],
                "mean_wasted": rec["mean_wasted_cycles"],
                "total_wasted": rec["total_wasted_cycles"],
                "total_cost": rec["total_cost"],
                "cost_per_engine": rec["cost_per_engine"],
            }
        )

    # Format comparators
    for name, key in (("LightGBM point", "lgbm_point"), ("Oracle", "oracle")):
        comp = payload["comparators"][key]
        summary_rows.append(
            {
                "policy": name,
                "failures": comp["failures"],
                "failure_rate": comp["failure_rate"],
                "mean_wasted": comp["mean_wasted_cycles"],
                "total_wasted": comp["total_wasted_cycles"],
                "total_cost": comp["total_cost"],
                "cost_per_engine": comp["cost_per_engine"],
            }
        )

    table_md = records_to_markdown(
        summary_rows,
        columns=[
            "policy",
            "failures",
            "failure_rate",
            "mean_wasted",
            "total_wasted",
            "total_cost",
            "cost_per_engine",
        ],
        headers=[
            "Policy",
            "Failures",
            "Fail Rate",
            "Mean Wasted",
            "Tot Wasted",
            "Total Cost",
            "Cost/Engine",
        ],
        pct_columns=("failure_rate",),
    )

    print(
        f"\nMaintenance Policy Simulation Complete ({result['subset']}, "
        f"engines={payload['n_holdout_engines']}, runtime={result['elapsed_seconds']:.2f} s):"
    )
    print(table_md)
    print("\nOptimal R* by In-Service Failure Penalty:")
    for c_fail, best_r in payload["optimal_r_by_failure_cost"].items():
        print(f"  - Failure Cost {c_fail}: optimal R = {best_r}")

    print(f"\nSaved metrics JSON: {result['metrics_path']}")
    for fig_path in result["figure_paths"]:
        print(f"Saved figure: {fig_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
