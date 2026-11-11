"""Unit tests for the run-to-failure maintenance policy simulation.

Validates ``aeroguard.policy.simulate_policy`` and ``evaluate_policy_cost``
according to ``docs/SPEC.md`` §11, §13, and task T027:
- Toy engine with known decision RUL sequence -> exact pull cycle and wasted cycles.
- Engine never reaching <= 15 -> failure (pull_cycle is None, wasted = 0).
- Cost arithmetic under varying failure penalties and wasted cycle costs.
- Oracle policy (true RUL <= 15) -> 0 failures and wasted <= 15 per engine.
- Pull cycle monotonicity under increasing cost ratio R.
- Input validation and edge cases (empty DataFrame, unordered cycles, action strings).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from aeroguard.config import (
    ACTIONS,
    POLICY_COST_FAILURE,
    POLICY_COST_WASTED_CYCLE,
    POLICY_R_GRID,
    PULL_THRESHOLD,
)
from aeroguard.policy import evaluate_policy_cost, simulate_policy
from aeroguard.run_policy import (
    POLICY_SENSITIVITY_COSTS,
    main,
    plot_policy_cost,
    plot_policy_tradeoff,
    run_policy_simulation,
)


def test_toy_engine_pull_and_wasted() -> None:
    """Validate exact pull cycle and wasted life on a toy engine with known RUL."""
    # Engine 1: T=50, crosses threshold (15) at cycle 35 (val=14.0) -> wasted = 50 - 35 = 15
    # Engine 2: T=40, crosses threshold at cycle 30 (val=15.0 boundary) -> wasted = 40 - 30 = 10
    e1_cycles = list(range(1, 51))
    # Custom trajectory: c=1..34: rul=20.0; c=35: rul=14.0; c=36..50: rul=10.0
    e1_rul_custom = [20.0] * 34 + [14.0] + [10.0] * 15

    e2_cycles = list(range(1, 41))
    e2_rul_custom = [25.0] * 29 + [float(PULL_THRESHOLD)] + [5.0] * 10

    df = pd.DataFrame(
        {
            "engine_id": [1] * len(e1_cycles) + [2] * len(e2_cycles),
            "cycle": e1_cycles + e2_cycles,
            "decision_rul": e1_rul_custom + e2_rul_custom,
            "last_cycle": [50] * len(e1_cycles) + [40] * len(e2_cycles),
        }
    )

    res = simulate_policy(
        df,
        rul_col="decision_rul",
        cost_wasted=POLICY_COST_WASTED_CYCLE,
        cost_failure=POLICY_COST_FAILURE,
    )

    assert res["n_engines"] == 2
    assert res["failures"] == 0
    assert res["failure_rate"] == 0.0
    assert res["pull_cycles"][1] == 35
    assert res["pull_cycles"][2] == 30
    assert res["total_wasted_cycles"] == 15.0 + 10.0  # (50-35) + (40-30) = 25.0
    assert res["mean_wasted_cycles"] == 12.5
    expected_cost = POLICY_COST_WASTED_CYCLE * 25.0 + POLICY_COST_FAILURE * 0
    assert res["total_cost"] == expected_cost
    assert res["cost_per_engine"] == expected_cost / 2


def test_engine_never_reaching_threshold_fails() -> None:
    """Validate that an engine whose decision RUL never drops <= 15 suffers a failure."""
    cycles = list(range(1, 41))
    # Decision RUL stays comfortably above PULL_THRESHOLD throughout
    rul = [float(PULL_THRESHOLD + 5)] * len(cycles)

    df = pd.DataFrame(
        {
            "engine_id": [101] * len(cycles),
            "cycle": cycles,
            "pred_rul": rul,
            "last_cycle": [40] * len(cycles),
        }
    )

    res = simulate_policy(
        df,
        rul_col="pred_rul",
        cost_wasted=1.0,
        cost_failure=150.0,
    )

    assert res["n_engines"] == 1
    assert res["failures"] == 1
    assert res["failure_rate"] == 1.0
    assert res["pull_cycles"][101] is None
    assert res["total_wasted_cycles"] == 0.0
    assert res["mean_wasted_cycles"] == 0.0
    assert res["total_cost"] == 150.0
    assert res["cost_per_engine"] == 150.0


def test_cost_arithmetic() -> None:
    """Verify cost arithmetic matches hand-computed values across custom cost settings."""
    # Engine 1: pulled at cycle 45 (last_cycle=50) -> wasted = 5
    # Engine 2: never pulled (last_cycle=30) -> failure = 1, wasted = 0
    # Engine 3: pulled at cycle 20 (last_cycle=25) -> wasted = 5
    df = pd.DataFrame(
        {
            "engine_id": [1, 1, 2, 2, 3, 3],
            "cycle": [1, 45, 1, 30, 1, 20],
            "last_cycle": [50, 50, 30, 30, 25, 25],
            "decision_rul": [30.0, 10.0, 25.0, 18.0, 35.0, 12.0],
        }
    )

    c_wasted = 2.5
    c_failure = 300.0

    res = simulate_policy(
        df,
        rul_col="decision_rul",
        cost_wasted=c_wasted,
        cost_failure=c_failure,
    )

    assert res["n_engines"] == 3
    assert res["failures"] == 1
    assert res["failure_rate"] == pytest.approx(1.0 / 3.0)
    assert res["pull_cycles"] == {1: 45, 2: None, 3: 20}
    assert res["total_wasted_cycles"] == 10.0  # 5 + 0 + 5
    assert res["mean_wasted_cycles"] == pytest.approx(10.0 / 3.0)

    expected_total_cost = 2.5 * 10.0 + 300.0 * 1  # 25.0 + 300.0 = 325.0
    assert res["total_cost"] == pytest.approx(expected_total_cost)
    assert res["cost_per_engine"] == pytest.approx(expected_total_cost / 3.0)

    # Test standalone evaluate_policy_cost helper
    assert evaluate_policy_cost(10.0, 1, cost_wasted=c_wasted, cost_failure=c_failure) == 325.0


def test_oracle_policy_zero_failures_and_bounded_wasted() -> None:
    """Validate that oracle policy has 0 failures and wasted <= 15 cycles per engine."""
    # Synthetic fleet of 5 engines with lifespans T in {10, 25, 50, 100, 200}
    lifespans = [10, 25, 50, 100, 200]
    records: list[dict[str, Any]] = []

    for eid, t_max in enumerate(lifespans, start=1):
        for c in range(1, t_max + 1):
            true_rul = t_max - c
            records.append(
                {
                    "engine_id": eid,
                    "cycle": c,
                    "last_cycle": t_max,
                    "true_rul": float(true_rul),
                }
            )

    df_fleet = pd.DataFrame(records)

    res = simulate_policy(
        df_fleet,
        rul_col="true_rul",
        pull_threshold=float(PULL_THRESHOLD),
    )

    assert res["n_engines"] == len(lifespans)
    assert res["failures"] == 0
    assert res["failure_rate"] == 0.0

    for eid, t_max in enumerate(lifespans, start=1):
        pull_c = res["pull_cycles"][eid]
        assert pull_c is not None, f"Engine {eid} unexpectedly failed under oracle"
        wasted = t_max - pull_c
        # When T > 15: oracle pulls at t = T - 15 -> wasted = 15
        # When T <= 15: oracle pulls at t = 1 -> wasted = T - 1 <= 15
        assert 0 <= wasted <= PULL_THRESHOLD, (
            f"Engine {eid} (T={t_max}) wasted {wasted} > {PULL_THRESHOLD}"
        )


def test_action_string_column_support() -> None:
    """Validate that simulate_policy works when rul_col contains action string names."""
    pull_str = ACTIONS[0]  # "PULL NOW"
    safe_str = ACTIONS[2]  # "SAFE TO FLY"

    df = pd.DataFrame(
        {
            "engine_id": [1, 1, 1, 2, 2],
            "cycle": [10, 20, 30, 5, 10],
            "action": [safe_str, safe_str, pull_str, safe_str, safe_str],
            "last_cycle": [35, 35, 35, 15, 15],
        }
    )

    res = simulate_policy(df, rul_col="action")
    assert res["n_engines"] == 2
    assert res["failures"] == 1
    assert res["pull_cycles"][1] == 30
    assert res["pull_cycles"][2] is None
    assert res["total_wasted_cycles"] == 5.0  # 35 - 30


def test_sorting_and_last_cycle_inference() -> None:
    """Validate that unordered cycles are sorted and last_cycle is inferred when missing."""
    # Out-of-order cycles without explicit last_cycle column
    df = pd.DataFrame(
        {
            "engine_id": [1, 1, 1],
            "cycle": [30, 10, 20],
            "decision_rul": [12.0, 25.0, 18.0],
        }
    )

    res = simulate_policy(df, rul_col="decision_rul")
    assert res["n_engines"] == 1
    assert res["failures"] == 0
    assert res["pull_cycles"][1] == 30
    # max cycle was 30, pulled at 30 -> wasted = 0
    assert res["total_wasted_cycles"] == 0.0


def test_empty_dataframe_and_validation() -> None:
    """Validate handling of empty DataFrame, missing columns, and invalid cost arguments."""
    empty_df = pd.DataFrame(columns=["engine_id", "cycle", "rul"])
    res = simulate_policy(empty_df, rul_col="rul")
    assert res["n_engines"] == 0
    assert res["failures"] == 0
    assert res["total_wasted_cycles"] == 0.0
    assert res["pull_cycles"] == {}

    # Missing column raises KeyError
    with pytest.raises(KeyError, match="missing required column"):
        simulate_policy(pd.DataFrame({"engine_id": [1]}), rul_col="rul")

    # Not a DataFrame raises TypeError
    with pytest.raises(TypeError, match="must be a pd.DataFrame"):
        simulate_policy({"engine_id": [1]}, rul_col="rul")  # type: ignore[arg-type]

    # Negative costs raise ValueError
    with pytest.raises(ValueError, match="cost_wasted must be finite and >= 0.0"):
        simulate_policy(empty_df, rul_col="rul", cost_wasted=-1.0)

    with pytest.raises(ValueError, match="cost_failure must be finite and >= 0.0"):
        simulate_policy(empty_df, rul_col="rul", cost_failure=-5.0)

    with pytest.raises(TypeError, match="must be a real numeric scalar"):
        simulate_policy(empty_df, rul_col="rul", cost_wasted=True)  # type: ignore[arg-type]


def test_end_to_end_run_policy_simulation(tmp_path: Path) -> None:
    """Verify complete policy pipeline on FD001 into isolated temporary directories."""
    metrics_dir = tmp_path / "metrics"
    figures_dir = tmp_path / "figures"

    res = run_policy_simulation(
        subset="FD001",
        metrics_dir=metrics_dir,
        figures_dir=figures_dir,
    )

    assert res["subset"] == "FD001"
    assert res["metrics_path"].is_file()
    assert len(res["figure_paths"]) == 2
    for p in res["figure_paths"]:
        assert p.is_file()
        assert p.stat().st_size > 10_000

    payload = res["payload"]
    assert payload["n_holdout_engines"] == 30
    assert payload["r_grid"] == list(POLICY_R_GRID)

    # Failures non-increasing in R
    failures = [rec["failures"] for rec in payload["cnn_policies"]]
    assert all(curr <= prev for prev, curr in zip(failures, failures[1:], strict=False))

    # Wasted cycles non-decreasing in R
    wasted = [rec["total_wasted_cycles"] for rec in payload["cnn_policies"]]
    assert all(curr >= prev for prev, curr in zip(wasted, wasted[1:], strict=False))

    # Verify JSON file on disk
    with open(res["metrics_path"], encoding="utf-8") as f:
        disk_json = json.load(f)
    assert disk_json["subset"] == "FD001"
    assert "optimal_r_by_failure_cost" in disk_json
    assert "50.0" in disk_json["optimal_r_by_failure_cost"]


def test_plot_helpers_leak_no_figures(tmp_path: Path) -> None:
    """Ensure plotting functions create valid files and close all figure handles."""
    plt.close("all")
    dummy_records = [
        {
            "R": r,
            "failures": 0,
            "mean_wasted_cycles": 15.0 + float(r),
            "costs_by_failure_cost": {
                f"{c:.1f}": {"total_cost": 15.0 + float(r)}
                for c in POLICY_SENSITIVITY_COSTS
            },
        }
        for r in POLICY_R_GRID
    ]
    dummy_comp = {
        "failures": 0,
        "mean_wasted_cycles": 15.0,
        "costs_by_failure_cost": {
            f"{c:.1f}": {"total_cost": 15.0} for c in POLICY_SENSITIVITY_COSTS
        },
    }
    opt_r = {c: 1 for c in POLICY_SENSITIVITY_COSTS}

    tradeoff_path = plot_policy_tradeoff(
        cnn_records=dummy_records,
        lgbm_record=dummy_comp,
        oracle_record=dummy_comp,
        path=tmp_path / "tradeoff.png",
        subset="FD001",
    )
    cost_path = plot_policy_cost(
        cnn_records=dummy_records,
        lgbm_record=dummy_comp,
        oracle_record=dummy_comp,
        optimal_r_by_cost=opt_r,
        path=tmp_path / "cost.png",
        subset="FD001",
    )

    assert tradeoff_path.is_file()
    assert cost_path.is_file()
    assert len(plt.get_fignums()) == 0


def test_cli_main_entry_point(tmp_path: Path) -> None:
    """Validate that CLI main executes cleanly and returns exit code 0."""
    argv = [
        "--subset",
        "FD001",
        "--metrics-dir",
        str(tmp_path / "m"),
        "--figures-dir",
        str(tmp_path / "f"),
    ]
    exit_code = main(argv)
    assert exit_code == 0

