"""Unit and CLI tests for scripts/run_all.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from aeroguard.config import ROOT, SEED
from scripts import run_all


def test_pipeline_step_order_matches_spec() -> None:
    expected_order = [
        "download_data",
        "eda",
        "train_baselines",
        "train_lgbm",
        "train_cnn_quantile",
        "evaluate_cnn",
        "train_cnn_mse",
        "calibrate",
        "evaluate_decisions",
        "run_policy",
        "cross_condition",
        "regime",
        "train_regime",
        "explain_report",
        "summarize",
        "make_diagrams",
        "make_samples",
    ]
    assert run_all.get_step_names() == expected_order

    step_map = {step.name: step for step in run_all.PIPELINE_STEPS}
    assert step_map["train_cnn_quantile"].args == ("--kind", "quantile")
    assert step_map["train_cnn_mse"].args == ("--kind", "mse", "--seeds", str(SEED))
    assert step_map["regime"].args == ("--report",)


def test_select_steps_from_step_and_invalid() -> None:
    all_steps = run_all.select_steps()
    assert len(all_steps) == len(run_all.PIPELINE_STEPS)

    tail_steps = run_all.select_steps("summarize")
    assert [s.name for s in tail_steps] == ["summarize", "make_diagrams", "make_samples"]

    with pytest.raises(ValueError, match="Unknown step"):
        run_all.select_steps("nonexistent_step")


def test_list_flag_via_cli_prints_all_steps() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_all.py"), "--list"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for name in run_all.get_step_names():
        assert name in proc.stdout


def test_invalid_from_step_cli_exits_nonzero() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_all.py"), "--from-step", "bad_step"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0


def test_run_pipeline_executes_in_order_and_stops_on_error(tmp_path: Path) -> None:
    seen_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], cwd: Path, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is True
        assert cwd == tmp_path
        assert cmd[0] == sys.executable
        assert cmd[1] == "-m"
        seen_cmds.append(cmd)
        if cmd[2] == "aeroguard.evaluate_cnn":
            raise subprocess.CalledProcessError(returncode=2, cmd=cmd)
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    with patch.object(run_all.subprocess, "run", side_effect=fake_run):
        with pytest.raises(subprocess.CalledProcessError) as exc_info:
            run_all.run_pipeline(from_step="train_cnn_quantile", cwd=tmp_path)

    assert exc_info.value.returncode == 2
    assert [cmd[2] for cmd in seen_cmds] == [
        "aeroguard.train_cnn",
        "aeroguard.evaluate_cnn",
    ]


def test_run_pipeline_from_step_runs_remaining_steps(tmp_path: Path) -> None:
    seen_modules: list[str] = []

    def fake_run(cmd: list[str], cwd: Path, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is True
        seen_modules.append(cmd[2])
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    with patch.object(run_all.subprocess, "run", side_effect=fake_run):
        results = run_all.run_pipeline(from_step="summarize", cwd=tmp_path)

    assert seen_modules == [
        "aeroguard.summarize",
        "scripts.make_diagrams",
        "scripts.make_samples",
    ]
    assert [r["name"] for r in results] == ["summarize", "make_diagrams", "make_samples"]
    assert all(r["returncode"] == 0 and r["elapsed_seconds"] >= 0.0 for r in results)


def test_main_returns_zero_on_list_and_nonzero_on_failure() -> None:
    assert run_all.main(["--list"]) == 0

    def failing_run(cmd: list[str], cwd: Path, check: bool) -> subprocess.CompletedProcess[str]:
        raise subprocess.CalledProcessError(returncode=3, cmd=cmd)

    with patch.object(run_all.subprocess, "run", side_effect=failing_run):
        exit_code = run_all.main(["--from-step", "make_samples"])
    assert exit_code == 3
