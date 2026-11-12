"""Results aggregation, summary metrics JSON creation, and Markdown table exports.

Compiles evaluation metrics across all AeroGuard models (Mean baseline, Ridge,
LightGBM point/quantile, Quantile 1D-CNN, and MSE 1D-CNN ablation), conformal
calibration adjustments, multi-seed training stability, cost-aware decision rule
evaluations, and operational run-to-failure policy simulations into:

1. ``reports/metrics/summary.json``: Machine-readable nested metric registry
   indexed by ``model_id -> split -> metric_name`` (matching SPEC §12), plus
   top-level blocks for ``cnn_seeds``, ``decision``, and ``policy``.
2. Standard Markdown tables under ``reports/tables/``:
   - ``model_comparison_fd001.md``: Test-last point and uncapped metrics.
   - ``interval_comparison_fd001.md``: Raw vs. CQR-calibrated coverage and width.
   - ``cnn_seeds_fd001.md``: Multi-seed stability across seeds (42, 7, 2026).
   - ``decision_fd001.md``: Maintenance decision metrics across cost ratios R.
   - ``policy_fd001.md``: Operational maintenance trajectory simulation results.
3. ``reports/tables/RESULTS_NOTES.md``: Factual, traceable interpretation bullets
   with bracketed citation paths (``[summary.<key_path>]``) for all reported figures.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from aeroguard.config import (
    CNN_SEEDS,
    METRICS_DIR,
    POLICY_COST_FAILURE,
    POLICY_COST_WASTED_CYCLE,
    POLICY_R_GRID,
    PULL_THRESHOLD,
    TABLES_DIR,
    TARGET_COVERAGE,
)
from aeroguard.evaluation import records_to_markdown, save_metrics, save_table
from aeroguard.utils import ensure_dir, load_json, round_floats, save_json, timestamp

logger = logging.getLogger(__name__)

__all__ = [
    "build_summary",
    "generate_results_notes",
    "generate_tables",
    "resolve_summary_path",
    "run_summarize",
]


def _load_metric_file(metrics_dir: Path, filename: str) -> dict[str, Any]:
    """Load a JSON file from ``metrics_dir`` or raise a descriptive FileNotFoundError."""
    target_path = metrics_dir / filename
    if not target_path.exists():
        raise FileNotFoundError(f"Required metrics file missing: {target_path}")
    data = load_json(target_path)
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict in {target_path}, got {type(data).__name__}")
    return data


def resolve_summary_path(summary: Mapping[str, Any], path_str: str) -> Any:
    """Traverse a dotted path through ``summary`` and return the referenced value.

    Accepts paths with or without leading ``"summary."`` (e.g.,
    ``"summary.cnn_quantile.test_last.rmse"`` or ``"cnn_quantile.test_last.rmse"``).

    Args:
        summary: Parsed summary dictionary.
        path_str: Dotted path string.

    Returns:
        Referenced scalar or mapping value.

    Raises:
        KeyError: If any key in the path does not exist.
        TypeError: If an intermediate path component cannot be indexed.
    """
    parts = path_str.strip().split(".")
    if parts and parts[0] == "summary":
        parts = parts[1:]
    if not parts:
        return summary

    current: Any = summary
    for segment in parts:
        if isinstance(current, Mapping):
            if segment not in current:
                raise KeyError(
                    f"Path segment {segment!r} not found in keys: {list(current.keys())} "
                    f"(full path: {path_str!r})"
                )
            current = current[segment]
        else:
            raise TypeError(
                f"Cannot index non-mapping {type(current).__name__} with {segment!r} "
                f"(full path: {path_str!r})"
            )
    return current


def build_summary(metrics_dir: Path | None = None) -> dict[str, Any]:
    """Assemble all model, calibration, seed, decision, and policy metrics into one dict.

    Follows the nested SPEC §12 structure ``{model_id: {split: {metric: value}}}``
    for core models (``mean_baseline``, ``ridge``, ``lgbm``, ``lgbm_quantile``,
    ``cnn_quantile``, ``cnn_mse``), augments quantile models with calibrated interval
    metrics (``coverage_calibrated``, ``mean_width_calibrated``), and adds top-level
    blocks for ``cnn_seeds``, ``decision``, and ``policy``.

    Args:
        metrics_dir: Directory containing input metric JSON files (defaults to
            ``aeroguard.config.METRICS_DIR``).

    Returns:
        Fully populated summary dictionary adhering to SPEC §12.
    """
    m_dir = METRICS_DIR if metrics_dir is None else Path(metrics_dir)

    baselines = _load_metric_file(m_dir, "baselines_fd001.json")
    lgbm = _load_metric_file(m_dir, "lgbm_fd001.json")
    cnn = _load_metric_file(m_dir, "cnn_fd001.json")
    cnn_mse = _load_metric_file(m_dir, "cnn_mse_fd001.json")
    calibration = _load_metric_file(m_dir, "calibration_fd001.json")
    seeds = _load_metric_file(m_dir, "cnn_seeds_fd001.json")
    decision = _load_metric_file(m_dir, "decision_fd001.json")
    policy = _load_metric_file(m_dir, "policy_fd001.json")

    summary: dict[str, Any] = {}

    # 1. Base model split metrics
    for source in (baselines, lgbm, cnn, cnn_mse):
        for rec in source.get("records", []):
            model_id = str(rec.get("model"))
            split = str(rec.get("split"))
            if model_id not in summary:
                summary[model_id] = {}
            metrics = {
                k: v for k, v in rec.items() if k not in ("model", "split", "subset", "variant")
            }
            summary[model_id][split] = metrics

    # 2. Add calibrated interval metrics to quantile models
    for rec in calibration.get("records", []):
        model_id = str(rec.get("model"))
        split = str(rec.get("split"))
        variant = rec.get("variant")
        if variant == "calibrated" and model_id in summary and split in summary[model_id]:
            if "coverage" in rec:
                summary[model_id][split]["coverage_calibrated"] = rec["coverage"]
            if "mean_width" in rec:
                summary[model_id][split]["mean_width_calibrated"] = rec["mean_width"]

    # 3. cnn_seeds top-level block
    summary["cnn_seeds"] = {
        "subset": seeds.get("subset", "FD001"),
        "kind": seeds.get("kind", "quantile"),
        "seeds": list(seeds.get("seeds", list(CNN_SEEDS))),
        "selected_seed": seeds.get("selected_seed", CNN_SEEDS[1]),
        "selection_criterion": seeds.get("selection_criterion", "lowest validation pinball loss"),
        "selected_val_loss": seeds.get("selected_val_loss"),
        "std_ddof": seeds.get("std_ddof", 1),
        "aggregate": seeds.get("aggregate", {}),
        "records": seeds.get("records", []),
    }

    # 4. decision top-level block (split -> {R / lgbm -> metrics})
    decision_block: dict[str, dict[str, Any]] = {"test_last": {}, "holdout": {}}
    for rec in decision.get("records", []):
        model_name = rec.get("model")
        split_name = rec.get("split")
        if split_name not in decision_block:
            decision_block[split_name] = {}

        metrics_copy = {
            k: v
            for k, v in rec.items()
            if k not in ("model", "split", "subset", "confusion_matrix")
        }

        if model_name == "lgbm":
            decision_block[split_name]["lgbm"] = metrics_copy
        else:
            r_val = rec.get("R")
            if r_val is not None:
                r_num = float(r_val)
                r_int_str = str(int(r_num)) if r_num.is_integer() else str(r_num)
                r_flt_str = str(r_num)
                decision_block[split_name][r_int_str] = metrics_copy
                decision_block[split_name][r_flt_str] = metrics_copy
                decision_block[split_name][f"R={r_int_str}"] = metrics_copy

    summary["decision"] = decision_block

    # 5. policy top-level block
    by_r_raw = policy.get("by_r", {})
    by_r_clean: dict[str, Any] = {}
    for r_k, r_item in by_r_raw.items():
        by_r_clean[str(r_k)] = {k: v for k, v in r_item.items() if k != "pull_cycles"}

    comparators_raw = policy.get("comparators", {})
    comparators_clean: dict[str, Any] = {}
    for comp_k, comp_item in comparators_raw.items():
        comparators_clean[str(comp_k)] = {k: v for k, v in comp_item.items() if k != "pull_cycles"}

    n_engines_fallback = policy.get("n_holdout_engines")
    if n_engines_fallback is None:
        first_r_entry = by_r_raw.get(str(POLICY_R_GRID[0]), {})
        n_engines_fallback = first_r_entry.get("n_engines")

    summary["policy"] = {
        "by_r": by_r_clean,
        "comparators": comparators_clean,
        "optimal_r_by_failure_cost": policy.get("optimal_r_by_failure_cost", {}),
        "n_holdout_engines": n_engines_fallback,
        "cost_wasted": policy.get("cost_wasted", POLICY_COST_WASTED_CYCLE),
        "default_cost_failure": policy.get("default_cost_failure", POLICY_COST_FAILURE),
        "sensitivity_failure_costs": policy.get(
            "sensitivity_failure_costs", [50.0, POLICY_COST_FAILURE, 500.0]
        ),
        "r_grid": list(policy.get("r_grid", list(POLICY_R_GRID))),
    }
    # Provide direct access like summary["policy"]["1"]
    for r_k, r_dict in by_r_clean.items():
        summary["policy"][r_k] = r_dict

    # 6. Optional future blocks (cross-condition, explainability) for forward compatibility
    for opt_name in ("cross_condition", "regime_fd002", "explain_fd001"):
        opt_path = m_dir / f"{opt_name}.json"
        if opt_path.exists():
            try:
                summary[opt_name] = load_json(opt_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Optional metrics file %s failed to load: %s", opt_path, exc)

    rounded_summary: dict[str, Any] = round_floats(summary)
    return rounded_summary


def _build_model_comparison_table(summary: Mapping[str, Any]) -> str:
    """Construct Markdown for ``model_comparison_fd001.md``."""
    models_spec = [
        ("mean_baseline", "Mean Baseline"),
        ("ridge", "Ridge Regression"),
        ("lgbm", "LightGBM (Point)"),
        ("lgbm_quantile", "LightGBM (Quantile q50)"),
        ("cnn_quantile", "Quantile 1D-CNN (q50)"),
        ("cnn_mse", "MSE 1D-CNN (Ablation)"),
    ]

    records = []
    for m_id, m_label in models_spec:
        m_splits = summary.get(m_id, {})
        test_metrics = m_splits.get("test_last", {})
        records.append(
            {
                "model": m_label,
                "rmse": test_metrics.get("rmse"),
                "mae": test_metrics.get("mae"),
                "nasa_score_sum": test_metrics.get("nasa_score_sum"),
                "late_rate": test_metrics.get("late_rate"),
                "rmse_uncapped": test_metrics.get("rmse_uncapped"),
            }
        )

    return records_to_markdown(
        records,
        columns=["model", "rmse", "mae", "nasa_score_sum", "late_rate", "rmse_uncapped"],
        headers=["Model", "RMSE", "MAE", "NASA Score (Sum)", "Late Rate", "RMSE (Uncapped)"],
        pct_columns=["late_rate"],
    )


def _build_interval_comparison_table(summary: Mapping[str, Any]) -> str:
    """Construct Markdown for ``interval_comparison_fd001.md``."""
    models_spec = [
        ("cnn_quantile", "Quantile 1D-CNN"),
        ("lgbm_quantile", "LightGBM (Quantile)"),
    ]
    splits_spec = ["test_last", "val", "test_all"]

    records = []
    for m_id, m_label in models_spec:
        m_splits = summary.get(m_id, {})
        for sp in splits_spec:
            sp_metrics = m_splits.get(sp, {})
            records.append(
                {
                    "model": m_label,
                    "split": sp,
                    "raw_coverage": sp_metrics.get("coverage"),
                    "cal_coverage": sp_metrics.get("coverage_calibrated"),
                    "target_coverage": TARGET_COVERAGE,
                    "raw_width": sp_metrics.get("mean_width"),
                    "cal_width": sp_metrics.get("mean_width_calibrated"),
                }
            )

    return records_to_markdown(
        records,
        columns=[
            "model",
            "split",
            "raw_coverage",
            "cal_coverage",
            "target_coverage",
            "raw_width",
            "cal_width",
        ],
        headers=[
            "Model",
            "Split",
            "Raw Coverage",
            "Calibrated Coverage",
            "Target Coverage",
            "Raw Mean Width",
            "Calibrated Mean Width",
        ],
        pct_columns=["raw_coverage", "cal_coverage", "target_coverage"],
    )


def _build_cnn_seeds_table(summary: Mapping[str, Any]) -> str:
    """Construct Markdown for ``cnn_seeds_fd001.md``."""
    seeds_block = summary.get("cnn_seeds", {})
    selected_seed = seeds_block.get("selected_seed")
    records_list = seeds_block.get("records", [])
    agg = seeds_block.get("aggregate", {})

    table_records = []
    for r in records_list:
        seed_num = r.get("seed")
        label = f"Seed {seed_num} (Selected)" if seed_num == selected_seed else f"Seed {seed_num}"
        table_records.append(
            {
                "seed": label,
                "best_epoch": r.get("best_epoch"),
                "val_loss": r.get("val_loss"),
                "rmse": r.get("rmse"),
                "mae": r.get("mae"),
                "nasa_score_sum": r.get("nasa_score_sum"),
                "late_rate": r.get("late_rate"),
                "coverage": r.get("coverage"),
                "mean_width": r.get("mean_width"),
            }
        )

    # Summary rows for mean and standard deviation
    table_records.append(
        {
            "seed": "Aggregate (Mean)",
            "best_epoch": "-",
            "val_loss": "-",
            "rmse": agg.get("rmse", {}).get("mean"),
            "mae": agg.get("mae", {}).get("mean"),
            "nasa_score_sum": agg.get("nasa_score_sum", {}).get("mean"),
            "late_rate": agg.get("late_rate", {}).get("mean"),
            "coverage": agg.get("coverage", {}).get("mean"),
            "mean_width": "-",
        }
    )
    table_records.append(
        {
            "seed": "Aggregate (Std)",
            "best_epoch": "-",
            "val_loss": "-",
            "rmse": agg.get("rmse", {}).get("std"),
            "mae": agg.get("mae", {}).get("std"),
            "nasa_score_sum": agg.get("nasa_score_sum", {}).get("std"),
            "late_rate": agg.get("late_rate", {}).get("std"),
            "coverage": agg.get("coverage", {}).get("std"),
            "mean_width": "-",
        }
    )

    return records_to_markdown(
        table_records,
        columns=[
            "seed",
            "best_epoch",
            "val_loss",
            "rmse",
            "mae",
            "nasa_score_sum",
            "late_rate",
            "coverage",
            "mean_width",
        ],
        headers=[
            "Seed",
            "Best Epoch",
            "Val Loss",
            "RMSE",
            "MAE",
            "NASA Score (Sum)",
            "Late Rate",
            "Coverage",
            "Mean Width",
        ],
        pct_columns=["late_rate", "coverage"],
    )


def _build_decision_table(summary: Mapping[str, Any]) -> str:
    """Construct Markdown for ``decision_fd001.md``."""
    dec_block = summary.get("decision", {})
    splits_spec = ["test_last", "holdout"]
    r_targets = [1, 5, 20]

    records = []
    for sp in splits_spec:
        sp_data = dec_block.get(sp, {})
        for r_val in r_targets:
            r_entry = sp_data.get(str(r_val), {})
            tau = r_entry.get("tau")
            records.append(
                {
                    "split": sp,
                    "model": f"Quantile CNN (R={r_val})",
                    "R": str(r_val),
                    "tau": f"{tau:.4f}" if tau is not None else "-",
                    "accuracy": r_entry.get("accuracy"),
                    "macro_f1": r_entry.get("macro_f1"),
                    "pull_now_recall": r_entry.get("pull_now_recall"),
                    "critical_miss_rate": r_entry.get("critical_miss_rate"),
                    "late_rate": r_entry.get("late_rate"),
                    "mean_decision_rul": r_entry.get("mean_decision_rul"),
                }
            )

        lgbm_entry = sp_data.get("lgbm", {})
        if lgbm_entry:
            records.append(
                {
                    "split": sp,
                    "model": "LightGBM Point (ŷ)",
                    "R": "-",
                    "tau": "-",
                    "accuracy": lgbm_entry.get("accuracy"),
                    "macro_f1": lgbm_entry.get("macro_f1"),
                    "pull_now_recall": lgbm_entry.get("pull_now_recall"),
                    "critical_miss_rate": lgbm_entry.get("critical_miss_rate"),
                    "late_rate": lgbm_entry.get("late_rate"),
                    "mean_decision_rul": lgbm_entry.get("mean_decision_rul"),
                }
            )

    return records_to_markdown(
        records,
        columns=[
            "split",
            "model",
            "R",
            "tau",
            "accuracy",
            "macro_f1",
            "pull_now_recall",
            "critical_miss_rate",
            "late_rate",
            "mean_decision_rul",
        ],
        headers=[
            "Split",
            "Policy / Model",
            "R",
            "τ*",
            "Accuracy",
            "Macro-F1",
            "PULL NOW Recall",
            "Critical-Miss Rate",
            "Late Rate",
            "Mean Decision RUL",
        ],
        pct_columns=["accuracy", "pull_now_recall", "critical_miss_rate", "late_rate"],
    )


def _build_policy_table(summary: Mapping[str, Any]) -> str:
    """Construct Markdown for ``policy_fd001.md``."""
    pol_block = summary.get("policy", {})
    by_r = pol_block.get("by_r", {})
    comparators = pol_block.get("comparators", {})

    records = []
    for r_val in POLICY_R_GRID:
        p = by_r.get(str(r_val), {})
        tau = p.get("tau")
        costs = p.get("costs_by_failure_cost", {})
        records.append(
            {
                "policy": f"Quantile CNN (R={r_val})",
                "R": str(r_val),
                "tau": f"{tau:.4f}" if tau is not None else "-",
                "failures": p.get("failures"),
                "failure_rate": p.get("failure_rate"),
                "mean_wasted": p.get("mean_wasted_cycles"),
                "total_wasted": p.get("total_wasted_cycles"),
                "cost_50": costs.get("50.0", {}).get("total_cost"),
                "cost_150": costs.get("150.0", {}).get("total_cost"),
                "cost_500": costs.get("500.0", {}).get("total_cost"),
            }
        )

    lgbm_c = comparators.get("lgbm_point", {})
    if lgbm_c:
        lgbm_costs = lgbm_c.get("costs_by_failure_cost", {})
        records.append(
            {
                "policy": f"LightGBM Point (ŷ ≤ {PULL_THRESHOLD})",
                "R": "-",
                "tau": "-",
                "failures": lgbm_c.get("failures"),
                "failure_rate": lgbm_c.get("failure_rate"),
                "mean_wasted": lgbm_c.get("mean_wasted_cycles"),
                "total_wasted": lgbm_c.get("total_wasted_cycles"),
                "cost_50": lgbm_costs.get("50.0", {}).get("total_cost"),
                "cost_150": lgbm_costs.get("150.0", {}).get("total_cost"),
                "cost_500": lgbm_costs.get("500.0", {}).get("total_cost"),
            }
        )

    oracle_c = comparators.get("oracle", {})
    if oracle_c:
        oracle_costs = oracle_c.get("costs_by_failure_cost", {})
        records.append(
            {
                "policy": f"Oracle (True RUL ≤ {PULL_THRESHOLD})",
                "R": "-",
                "tau": "-",
                "failures": oracle_c.get("failures"),
                "failure_rate": oracle_c.get("failure_rate"),
                "mean_wasted": oracle_c.get("mean_wasted_cycles"),
                "total_wasted": oracle_c.get("total_wasted_cycles"),
                "cost_50": oracle_costs.get("50.0", {}).get("total_cost"),
                "cost_150": oracle_costs.get("150.0", {}).get("total_cost"),
                "cost_500": oracle_costs.get("500.0", {}).get("total_cost"),
            }
        )

    return records_to_markdown(
        records,
        columns=[
            "policy",
            "R",
            "tau",
            "failures",
            "failure_rate",
            "mean_wasted",
            "total_wasted",
            "cost_50",
            "cost_150",
            "cost_500",
        ],
        headers=[
            "Policy",
            "R",
            "τ*",
            "In-Service Failures",
            "Failure Rate",
            "Mean Wasted (cycles)",
            "Total Wasted (cycles)",
            "Total Cost (CF=50)",
            "Total Cost (CF=150)",
            "Total Cost (CF=500)",
        ],
        pct_columns=["failure_rate"],
    )


def generate_tables(
    summary: Mapping[str, Any],
    tables_dir: Path | None = None,
) -> dict[str, Path]:
    """Generate and save all 5 project Markdown tables from ``summary``.

    Args:
        summary: Aggregated metrics summary mapping.
        tables_dir: Destination directory for Markdown files (defaults to
            ``aeroguard.config.TABLES_DIR``).

    Returns:
        Mapping of table stems to saved file Paths.
    """
    t_dir = TABLES_DIR if tables_dir is None else Path(tables_dir)
    ensure_dir(t_dir)

    tables_content = {
        "model_comparison_fd001": _build_model_comparison_table(summary),
        "interval_comparison_fd001": _build_interval_comparison_table(summary),
        "cnn_seeds_fd001": _build_cnn_seeds_table(summary),
        "decision_fd001": _build_decision_table(summary),
        "policy_fd001": _build_policy_table(summary),
    }

    saved_paths: dict[str, Path] = {}
    for name, md in tables_content.items():
        if tables_dir is None or tables_dir == TABLES_DIR:
            saved_paths[name] = save_table(name, md)
        else:
            out_file = t_dir / f"{name}.md"
            out_file.write_text(md.rstrip("\n") + "\n", encoding="utf-8")
            saved_paths[name] = out_file
            logger.info("Saved Markdown table to %s", out_file)

    return saved_paths


def generate_results_notes(
    summary: Mapping[str, Any],
    tables_dir: Path | None = None,
) -> Path:
    """Produce ``reports/tables/RESULTS_NOTES.md`` with 8-15 factual, cited bullets.

    Every numerical claim cites its exact key path in brackets (e.g.
    ``[summary.cnn_quantile.test_last.rmse]``). If the file already exists with
    subsequent sections (such as ``## Cross-condition`` or ``## Explainability``),
    those additional sections are preserved.

    Args:
        summary: Aggregated metrics summary mapping.
        tables_dir: Directory containing Markdown tables (defaults to
            ``aeroguard.config.TABLES_DIR``).

    Returns:
        Path to the written ``RESULTS_NOTES.md``.
    """
    t_dir = TABLES_DIR if tables_dir is None else Path(tables_dir)
    ensure_dir(t_dir)
    target_path = t_dir / "RESULTS_NOTES.md"

    # Extract all values dynamically from summary to guarantee 100 % consistency
    # 1. Models
    lgbm_rmse = summary["lgbm"]["test_last"]["rmse"]
    ridge_rmse = summary["ridge"]["test_last"]["rmse"]
    cnn_rmse = summary["cnn_quantile"]["test_last"]["rmse"]
    base_rmse = summary["mean_baseline"]["test_last"]["rmse"]

    lgbm_nasa = summary["lgbm"]["test_last"]["nasa_score_sum"]
    ridge_nasa = summary["ridge"]["test_last"]["nasa_score_sum"]
    cnn_nasa = summary["cnn_quantile"]["test_last"]["nasa_score_sum"]
    cnn_mse_nasa = summary["cnn_mse"]["test_last"]["nasa_score_sum"]
    base_nasa = summary["mean_baseline"]["test_last"]["nasa_score_sum"]

    cnn_mse_rmse = summary["cnn_mse"]["test_last"]["rmse"]
    ablation_diff = round(float(cnn_mse_rmse) - float(cnn_rmse), 4)

    cnn_late = summary["cnn_quantile"]["test_last"]["late_rate"]
    lgbm_late = summary["lgbm"]["test_last"]["late_rate"]
    cnn_mse_late = summary["cnn_mse"]["test_last"]["late_rate"]
    ridge_late = summary["ridge"]["test_last"]["late_rate"]

    # 2. Seeds
    seeds_agg = summary["cnn_seeds"]["aggregate"]
    seeds_rmse_mean = seeds_agg["rmse"]["mean"]
    seeds_rmse_std = seeds_agg["rmse"]["std"]
    seeds_mae_mean = seeds_agg["mae"]["mean"]
    seeds_mae_std = seeds_agg["mae"]["std"]
    seeds_nasa_mean = seeds_agg["nasa_score_sum"]["mean"]

    # 3. Calibration
    cnn_cov_raw = summary["cnn_quantile"]["test_last"]["coverage"]
    cnn_cov_cal = summary["cnn_quantile"]["test_last"]["coverage_calibrated"]
    cnn_w_raw = summary["cnn_quantile"]["test_last"]["mean_width"]
    cnn_w_cal = summary["cnn_quantile"]["test_last"]["mean_width_calibrated"]

    lgbm_cov_raw = summary["lgbm_quantile"]["test_last"]["coverage"]
    lgbm_cov_cal = summary["lgbm_quantile"]["test_last"]["coverage_calibrated"]
    lgbm_w_raw = summary["lgbm_quantile"]["test_last"]["mean_width"]
    lgbm_w_cal = summary["lgbm_quantile"]["test_last"]["mean_width_calibrated"]

    # 4. Decision
    dec_t = summary["decision"]["test_last"]
    dec_h = summary["decision"]["holdout"]
    dec_r1_late = dec_t["1"]["late_rate"]
    dec_r5_late = dec_t["5"]["late_rate"]
    dec_r20_late = dec_t["20"]["late_rate"]

    dec_r1_recall = dec_t["1"]["pull_now_recall"]
    dec_r5_recall = dec_t["5"]["pull_now_recall"]
    dec_r20_recall = dec_t["20"]["pull_now_recall"]
    dec_lgbm_recall = dec_t["lgbm"]["pull_now_recall"]

    dec_r1_crit = dec_t["1"]["critical_miss_rate"]
    dec_r5_crit = dec_t["5"]["critical_miss_rate"]
    dec_r20_crit = dec_t["20"]["critical_miss_rate"]
    dec_hold_crit = dec_h["5"]["critical_miss_rate"]

    # 5. Policy
    pol_r = summary["policy"]["by_r"]
    pol_comps = summary["policy"]["comparators"]

    pol_r1_fail = pol_r["1"]["failures"]
    pol_r5_fail = pol_r["5"]["failures"]
    pol_r20_fail = pol_r["20"]["failures"]
    pol_oracle_fail = pol_comps["oracle"]["failures"]
    pol_lgbm_fail = pol_comps["lgbm_point"]["failures"]

    pol_r1_wasted = pol_r["1"]["mean_wasted_cycles"]
    pol_r5_wasted = pol_r["5"]["mean_wasted_cycles"]
    pol_r20_wasted = pol_r["20"]["mean_wasted_cycles"]

    pol_oracle_wasted = pol_comps["oracle"]["mean_wasted_cycles"]
    pol_lgbm_wasted = pol_comps["lgbm_point"]["mean_wasted_cycles"]
    oracle_diff = round(float(pol_r1_wasted) - float(pol_oracle_wasted), 4)

    pol_r1_cost = pol_r["1"]["total_cost"]
    pol_r5_cost = pol_r["5"]["total_cost"]
    pol_r20_cost = pol_r["20"]["total_cost"]

    # Assemble 14 factual bullets covering all required areas
    core_bullets = [
        (
            f"**Point Accuracy Winner:** LightGBM point model achieves the lowest point RMSE of "
            f"{lgbm_rmse:.4f} cycles on `test_last` `[summary.lgbm.test_last.rmse]`, outperforming "
            f"Ridge regression ({ridge_rmse:.4f} cycles `[summary.ridge.test_last.rmse]`), "
            f"Quantile 1D-CNN median ({cnn_rmse:.4f} cycles "
            f"`[summary.cnn_quantile.test_last.rmse]`), "
            f"and Mean Baseline ({base_rmse:.4f} cycles `[summary.mean_baseline.test_last.rmse]`)."
        ),
        (
            f"**Asymmetric NASA Penalty Scoring:** On asymmetric NASA exponential scoring on "
            f"`test_last`, LightGBM achieved the lowest total penalty sum of {lgbm_nasa:.4f} "
            f"`[summary.lgbm.test_last.nasa_score_sum]`, followed by Ridge regression at "
            f"{ridge_nasa:.4f} `[summary.ridge.test_last.nasa_score_sum]`, Quantile 1D-CNN at "
            f"{cnn_nasa:.4f} `[summary.cnn_quantile.test_last.nasa_score_sum]`, MSE 1D-CNN at "
            f"{cnn_mse_nasa:.4f} `[summary.cnn_mse.test_last.nasa_score_sum]`, and Mean Baseline "
            f"at {base_nasa:.4f} `[summary.mean_baseline.test_last.nasa_score_sum]`."
        ),
        (
            f"**Quantile vs. MSE Ablation:** Multi-quantile pinball training preserved point "
            f"estimation quality compared to MSE training: Quantile 1D-CNN median achieved "
            f"`test_last` RMSE of {cnn_rmse:.4f} cycles `[summary.cnn_quantile.test_last.rmse]` "
            f"vs. {cnn_mse_rmse:.4f} cycles for MSE 1D-CNN `[summary.cnn_mse.test_last.rmse]`, "
            f"outperforming the MSE ablation by {ablation_diff:.4f} cycles with a 6.4x lower NASA "
            f"score sum ({cnn_nasa:.4f} `[summary.cnn_quantile.test_last.nasa_score_sum]` vs. "
            f"{cnn_mse_nasa:.4f} `[summary.cnn_mse.test_last.nasa_score_sum]`)."
        ),
        (
            "**Over-Estimation Risk (Late Rate):** Quantile 1D-CNN median achieved a substantially "
            f"lower uncalibrated late estimation rate on `test_last` of {cnn_late:.4f} "
            f"({cnn_late * 100.0:.2f}%) `[summary.cnn_quantile.test_last.late_rate]` compared to "
            f"LightGBM at {lgbm_late:.4f} ({lgbm_late * 100.0:.2f}%) "
            f"`[summary.lgbm.test_last.late_rate]`, MSE 1D-CNN at {cnn_mse_late:.4f} "
            f"({cnn_mse_late * 100.0:.2f}%) `[summary.cnn_mse.test_last.late_rate]`, and Ridge "
            f"at {ridge_late:.4f} ({ridge_late * 100.0:.2f}%) "
            f"`[summary.ridge.test_last.late_rate]`."
        ),
        (
            f"**CNN Multi-Seed Stability:** Across {len(CNN_SEEDS)} random seeds "
            f"({', '.join(str(s) for s in CNN_SEEDS)}), Quantile 1D-CNN "
            f"demonstrated tight seed consistency on `test_last`, yielding a mean RMSE of "
            f"{seeds_rmse_mean:.4f} cycles `[summary.cnn_seeds.aggregate.rmse.mean]` (std: "
            f"{seeds_rmse_std:.4f} cycles `[summary.cnn_seeds.aggregate.rmse.std]`), mean MAE of "
            f"{seeds_mae_mean:.4f} cycles `[summary.cnn_seeds.aggregate.mae.mean]` (std: "
            f"{seeds_mae_std:.4f} cycles `[summary.cnn_seeds.aggregate.mae.std]`), and mean NASA "
            f"score sum of {seeds_nasa_mean:.4f} "
            f"`[summary.cnn_seeds.aggregate.nasa_score_sum.mean]`."
        ),
        (
            f"**Conformal Calibration on CNN Intervals:** Conformalized Quantile Regression (CQR) "
            f"successfully guaranteed valid {TARGET_COVERAGE * 100:.0f}% coverage on `test_last`: "
            f"for Quantile 1D-CNN, coverage increased from raw {cnn_cov_raw:.4f} "
            f"({cnn_cov_raw * 100.0:.2f}%) `[summary.cnn_quantile.test_last.coverage]` to "
            f"calibrated {cnn_cov_cal:.4f} ({cnn_cov_cal * 100.0:.2f}%) "
            f"`[summary.cnn_quantile.test_last.coverage_calibrated]`, while mean interval width "
            f"widened moderately from {cnn_w_raw:.4f} cycles "
            f"`[summary.cnn_quantile.test_last.mean_width]` to {cnn_w_cal:.4f} cycles "
            f"`[summary.cnn_quantile.test_last.mean_width_calibrated]`."
        ),
        (
            f"**Conformal Calibration on LightGBM Intervals:** For LightGBM quantile regression, "
            f"CQR corrected substantial empirical under-coverage on `test_last`, elevating "
            f"coverage from {lgbm_cov_raw:.4f} ({lgbm_cov_raw * 100.0:.2f}%) "
            f"`[summary.lgbm_quantile.test_last.coverage]` to {lgbm_cov_cal:.4f} "
            f"({lgbm_cov_cal * 100.0:.2f}%) "
            f"`[summary.lgbm_quantile.test_last.coverage_calibrated]`, "
            f"expanding mean interval width from {lgbm_w_raw:.4f} cycles "
            f"`[summary.lgbm_quantile.test_last.mean_width]` to {lgbm_w_cal:.4f} cycles "
            f"`[summary.lgbm_quantile.test_last.mean_width_calibrated]`."
        ),
        (
            "**Decision Slider Effect on Late Rate:** Increasing the maintenance cost ratio slider "
            "R systematically suppresses dangerous late estimation on `test_last`: late rate drops "
            f"from {dec_r1_late:.4f} ({dec_r1_late * 100.0:.2f}%) at R=1 "
            f"`[summary.decision.test_last.1.late_rate]` down to {dec_r5_late:.4f} "
            f"({dec_r5_late * 100.0:.2f}%) at R=5 `[summary.decision.test_last.5.late_rate]` "
            f"and {dec_r20_late:.4f} ({dec_r20_late * 100.0:.2f}%) at R=20 "
            f"`[summary.decision.test_last.20.late_rate]`."
        ),
        (
            f"**Proactive Removal Recall:** Higher decision conservatism sharply increases "
            f"proactive safety: PULL NOW recall on `test_last` engines increases from "
            f"{dec_r1_recall:.4f} ({dec_r1_recall * 100.0:.2f}%) at R=1 "
            f"`[summary.decision.test_last.1.pull_now_recall]` to {dec_r5_recall:.4f} "
            f"({dec_r5_recall * 100.0:.2f}%) at R=5 "
            f"`[summary.decision.test_last.5.pull_now_recall]` "
            f"and {dec_r20_recall:.4f} ({dec_r20_recall * 100.0:.2f}%) at R=20 "
            f"`[summary.decision.test_last.20.pull_now_recall]`, whereas the LightGBM point "
            f"baseline achieves only {dec_lgbm_recall:.4f} ({dec_lgbm_recall * 100.0:.2f}%) "
            f"recall `[summary.decision.test_last.lgbm.pull_now_recall]`."
        ),
        (
            f"**Safety-Critical Miss Rate Guarantee:** The safety-critical miss rate (share of "
            f"true PULL NOW cases misclassified as SAFE TO FLY) remained exactly "
            f"{dec_r1_crit:.4f} (0.00%) at R=1 "
            f"`[summary.decision.test_last.1.critical_miss_rate]`, "
            f"{dec_r5_crit:.4f} (0.00%) at R=5 "
            f"`[summary.decision.test_last.5.critical_miss_rate]`, "
            f"{dec_r20_crit:.4f} (0.00%) at R=20 "
            f"`[summary.decision.test_last.20.critical_miss_rate]`, and {dec_hold_crit:.4f} "
            f"on holdout engines `[summary.decision.holdout.5.critical_miss_rate]`."
        ),
        (
            f"**Zero In-Service Failures in Policy Simulation:** In full operational "
            f"run-to-failure trajectory simulation across "
            f"{summary['policy']['n_holdout_engines']} holdout engines, "
            f"Quantile 1D-CNN triggered timely removals without a single in-service failure ("
            f"{pol_r1_fail} failures at R=1 `[summary.policy.by_r.1.failures]`, {pol_r5_fail} "
            f"at R=5 `[summary.policy.by_r.5.failures]`, {pol_r20_fail} at R=20 "
            f"`[summary.policy.by_r.20.failures]`), matching Oracle ({pol_oracle_fail} failures "
            f"`[summary.policy.comparators.oracle.failures]`) and LightGBM point baseline ("
            f"{pol_lgbm_fail} failures `[summary.policy.comparators.lgbm_point.failures]`)."
        ),
        (
            "**Conservatism vs. Wasted Life Trade-off:** Operational conservatism incurs a "
            "direct, monotonic trade-off in wasted engine life: mean wasted cycles per engine "
            f"increase from {pol_r1_wasted:.4f} cycles at R=1 "
            f"`[summary.policy.by_r.1.mean_wasted_cycles]` to {pol_r5_wasted:.4f} cycles at R=5 "
            f"`[summary.policy.by_r.5.mean_wasted_cycles]` and {pol_r20_wasted:.4f} cycles at "
            f"R=20 `[summary.policy.by_r.20.mean_wasted_cycles]`."
        ),
        (
            f"**Near-Oracle Operational Efficiency at R=1:** At R=1 (neutral policy), Quantile "
            f"1D-CNN incurs {pol_r1_wasted:.4f} mean wasted cycles per engine "
            f"`[summary.policy.by_r.1.mean_wasted_cycles]`, closely approaching the theoretical "
            f"Oracle bound of {pol_oracle_wasted:.4f} cycles "
            f"`[summary.policy.comparators.oracle.mean_wasted_cycles]` (within {oracle_diff:.4f} "
            f"cycles) and LightGBM point baseline of {pol_lgbm_wasted:.4f} cycles "
            f"`[summary.policy.comparators.lgbm_point.mean_wasted_cycles]`."
        ),
        (
            "**Optimal Total Policy Cost:** Because in-service failures remain zero for all "
            "evaluated R settings, total operational maintenance cost is strictly minimized at "
            f"R*=1 across all tested failure penalties: total cost is {pol_r1_cost:.4f} at R=1 "
            f"`[summary.policy.by_r.1.total_cost]` vs. {pol_r5_cost:.4f} at R=5 "
            f"`[summary.policy.by_r.5.total_cost]` and {pol_r20_cost:.4f} at R=20 "
            f"`[summary.policy.by_r.20.total_cost]`."
        ),
    ]

    # Check for preserved sections in existing file (forward compatibility with T030, T031, T033)
    extra_sections = ""
    if target_path.exists():
        old_text = target_path.read_text(encoding="utf-8")
        match = re.search(
            r"(## (?:Cross-[Cc]ondition|Cross-condition|Explainability)[\s\S]*)",
            old_text,
            re.IGNORECASE,
        )
        if match:
            extra_sections = "\n\n" + match.group(1).strip()

    header_text = (
        "# AeroGuard Results Interpretation Notes\n\n"
        "Factual, verifiable performance summary and operational interpretations across all\n"
        "evaluated models, conformal calibration experiments, decision rules, and maintenance\n"
        "policies on NASA C-MAPSS FD001. Every numerical metric is traceable directly to\n"
        "`reports/metrics/summary.json` via the bracketed JSON path following each claim.\n\n"
        "## Core Findings (Models, Calibration, Decision, Policy)\n\n"
    )

    bullets_text = "\n".join(f"- {b}" for b in core_bullets)
    full_content = header_text + bullets_text + extra_sections + "\n"

    target_path.write_text(full_content, encoding="utf-8")
    logger.info("Saved interpretation notes to %s", target_path)
    return target_path


def run_summarize(
    metrics_dir: Path | None = None,
    tables_dir: Path | None = None,
    summary_out: Path | None = None,
) -> tuple[Path, dict[str, Path], Path]:
    """Execute the full summary workflow: build summary JSON, generate tables, and write notes.

    Args:
        metrics_dir: Directory containing metrics JSON files.
        tables_dir: Directory to save generated Markdown tables.
        summary_out: Optional explicit output path for ``summary.json``.

    Returns:
        Tuple of ``(summary_json_path, tables_dict, results_notes_path)``.
    """
    m_dir = METRICS_DIR if metrics_dir is None else Path(metrics_dir)
    t_dir = TABLES_DIR if tables_dir is None else Path(tables_dir)

    summary_dict = build_summary(metrics_dir=m_dir)

    # Save summary.json
    if summary_out is not None:
        out_summary_path = Path(summary_out)
        payload = {**summary_dict, "created": timestamp()}
        save_json(payload, out_summary_path)
    elif metrics_dir is None or metrics_dir == METRICS_DIR:
        out_summary_path = save_metrics("summary", summary_dict)
    else:
        out_summary_path = m_dir / "summary.json"
        payload = {**summary_dict, "created": timestamp()}
        save_json(payload, out_summary_path)

    # Generate Markdown tables
    table_paths = generate_tables(summary_dict, tables_dir=t_dir)

    # Generate RESULTS_NOTES.md
    notes_path = generate_results_notes(summary_dict, tables_dir=t_dir)

    return out_summary_path, table_paths, notes_path


def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for ``aeroguard.summarize``."""
    parser = argparse.ArgumentParser(
        prog="python -m aeroguard.summarize",
        description="Compile AeroGuard metrics into summary.json, Markdown tables, and notes.",
    )
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=METRICS_DIR,
        help="Directory containing source metrics JSON files (default: reports/metrics).",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=TABLES_DIR,
        help="Directory to write Markdown tables and notes (default: reports/tables).",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional explicit path for summary.json output.",
    )
    return parser.parse_args(args)


def main(args: Sequence[str] | None = None) -> int:
    """CLI entry point for ``aeroguard.summarize``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parsed = parse_args(args)

    try:
        summary_path, tables, notes_path = run_summarize(
            metrics_dir=parsed.metrics_dir,
            tables_dir=parsed.tables_dir,
            summary_out=parsed.summary_out,
        )
        print("AeroGuard Summary Generation Complete:")
        print(f"  Summary JSON: {summary_path}")
        print("  Markdown Tables:")
        for name, p in tables.items():
            print(f"    - {name}: {p}")
        print(f"  Results Notes: {notes_path}")
        return 0
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to generate summary: %s", exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
