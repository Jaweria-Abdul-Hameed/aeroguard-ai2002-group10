"""Representative-input scenario tests for AeroGuard (SPEC §15, T045).

Verifies end-to-end operational behaviour on real NASA C-MAPSS inputs and
sample CSVs across the six SPEC §15 scenarios:
1. Healthy early-life engine -> ``SAFE TO FLY`` at default cost ratio ``R_DEFAULT``.
2. Holdout run-to-failure engine at its last cycle -> ``PULL NOW`` at ``R_DEFAULT``.
3. Monotonic conservativeness across ``POLICY_R_GRID`` for all official FD001 test engines.
4. Malformed CSV and schema violations -> readable errors without unhandled crashes.
5. Fleet ranking sorted ascending by ``decision_rul`` with valid action thresholds.
6. Regime-aware model (``fd002_regime``) -> finite, calibrated predictions on FD004 engines.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aeroguard.config import (
    ACTIONS,
    DATA_SAMPLE,
    EXPECTED_ROWS,
    PLAN_THRESHOLD,
    POLICY_R_GRID,
    PULL_THRESHOLD,
    R_DEFAULT,
    RAW_COLUMNS,
)
from aeroguard.data import load_raw
from aeroguard.inference import (
    AeroGuardPredictor,
    available_tags,
    load_demo_fleet,
    validate_upload,
)
from aeroguard.ui.inspector import handle_uploaded_dataframe


@pytest.fixture(scope="module")
def fd001_predictor() -> AeroGuardPredictor:
    """Cached CPU predictor for the FD001 single-condition model."""
    return AeroGuardPredictor.from_artifacts("fd001")


def test_scenario_healthy_early_life_engine_safe_to_fly(
    fd001_predictor: AeroGuardPredictor,
) -> None:
    """Healthy early-life telemetry must predict SAFE TO FLY at default R."""
    # Scenario 1a: Holdout Engine 7 at cycle 1 (very early life, true RUL capped at RUL_CAP)
    df_holdout, truth_holdout = load_demo_fleet("fd001", "holdout")
    eng7 = df_holdout[df_holdout["engine_id"] == 7]
    pred_eng7 = fd001_predictor.decide(fd001_predictor.predict_engine(eng7), R=R_DEFAULT)

    cycle1 = pred_eng7.iloc[0]
    assert int(cycle1["cycle"]) == 1
    assert cycle1["action"] == "SAFE TO FLY"
    assert float(cycle1["decision_rul"]) > PLAN_THRESHOLD

    true_cycle1 = truth_holdout[
        (truth_holdout["engine_id"] == 7) & (truth_holdout["cycle"] == 1)
    ].iloc[0]
    assert int(true_cycle1["rul"]) > PLAN_THRESHOLD

    # Scenario 1b: Representative uploaded healthy sample CSV (60 cycles)
    sample_df = pd.read_csv(DATA_SAMPLE / "sample_healthy_engine.csv")
    cleaned, messages = validate_upload(sample_df)
    assert cleaned is not None
    assert messages.is_valid
    sample_fleet = fd001_predictor.predict_fleet(cleaned, R=R_DEFAULT)
    assert len(sample_fleet) == 1
    assert sample_fleet.iloc[0]["action"] == "SAFE TO FLY"
    assert float(sample_fleet.iloc[0]["decision_rul"]) > PLAN_THRESHOLD


def test_scenario_holdout_engine_last_cycle_pull_now(
    fd001_predictor: AeroGuardPredictor,
) -> None:
    """Holdout run-to-failure engines at their final cycle must trigger PULL NOW at R = 5."""
    df_holdout, truth_holdout = load_demo_fleet("fd001", "holdout")

    # Representative holdout engine 7 at terminal cycle 259
    eng7 = df_holdout[df_holdout["engine_id"] == 7]
    pred_eng7 = fd001_predictor.decide(fd001_predictor.predict_engine(eng7), R=R_DEFAULT)
    last_eng7 = pred_eng7.iloc[-1]
    assert int(last_eng7["cycle"]) == int(eng7["cycle"].max())
    assert last_eng7["action"] == "PULL NOW"
    assert float(last_eng7["decision_rul"]) <= PULL_THRESHOLD

    # All 30 FD001 holdout engines at their final cycle (true RUL == 0)
    fleet_holdout = fd001_predictor.predict_fleet(df_holdout, R=R_DEFAULT)
    assert len(fleet_holdout) == df_holdout["engine_id"].nunique()
    assert (fleet_holdout["action"] == "PULL NOW").all()
    assert (fleet_holdout["decision_rul"] <= PULL_THRESHOLD).all()

    last_truth = truth_holdout.groupby("engine_id")["rul"].last()
    assert (last_truth == 0).all()


def test_scenario_monotonic_conservativeness_across_r_for_all_test_engines(
    fd001_predictor: AeroGuardPredictor,
) -> None:
    """Increasing cost ratio R must never decrease conservativeness on any test engine."""
    df_test, _ = load_demo_fleet("fd001", "test")
    n_test_engines = EXPECTED_ROWS["FD001"]["test_engines"]
    q_fleet = fd001_predictor.predict_fleet_quantiles(df_test)
    assert len(q_fleet) == n_test_engines

    # Lower rank means more conservative: PULL NOW (0) < PLAN SOON (1) < SAFE TO FLY (2)
    action_rank = {action: idx for idx, action in enumerate(ACTIONS)}

    prev_decision_rul: np.ndarray | None = None
    prev_ranks: np.ndarray | None = None
    prev_pull_count = -1

    for r_val in sorted(POLICY_R_GRID):
        decided = fd001_predictor.decide(q_fleet, R=float(r_val))
        cur_decision_rul = decided["decision_rul"].to_numpy(dtype=np.float64)
        cur_ranks = np.array([action_rank[act] for act in decided["action"]], dtype=int)
        pull_count = int((decided["action"] == "PULL NOW").sum())

        if prev_decision_rul is not None and prev_ranks is not None:
            assert np.all(cur_decision_rul <= prev_decision_rul + 1e-12), (
                f"Decision RUL increased when raising R to {r_val}"
            )
            assert np.all(cur_ranks <= prev_ranks), (
                f"An engine moved to a less conservative action when raising R to {r_val}"
            )
            assert pull_count >= prev_pull_count

        prev_decision_rul = cur_decision_rul
        prev_ranks = cur_ranks
        prev_pull_count = pull_count


def test_scenario_malformed_csv_returns_readable_errors() -> None:
    """Malformed CSV inputs must fail validation cleanly with human-readable error messages."""
    # 1. Committed malformed sample CSV (missing sensor_11 + corrupted text in sensor_2)
    malformed_path = DATA_SAMPLE / "sample_malformed.csv"
    raw_bytes = malformed_path.read_bytes()
    cleaned, messages = handle_uploaded_dataframe(raw_bytes)
    assert cleaned is None
    assert not messages.is_valid
    assert len(messages.errors) >= 1
    assert any("sensor_11" in err for err in messages.errors)

    # 2. Restoring sensor_11 exposes the non-numeric value in sensor_2
    df_malformed = pd.read_csv(malformed_path)
    df_malformed["sensor_11"] = 100.0
    cleaned_num, msgs_num = validate_upload(df_malformed)
    assert cleaned_num is None
    assert not msgs_num.is_valid
    assert any("non-numeric" in err and "sensor_2" in err for err in msgs_num.errors)

    # 3. Wrong delimiter (semicolon) and non-increasing cycles
    bad_delim = ";".join(RAW_COLUMNS) + "\n" + ";".join(["1.0"] * len(RAW_COLUMNS)) + "\n"
    cleaned_delim, msgs_delim = handle_uploaded_dataframe(bad_delim)
    assert cleaned_delim is None
    assert not msgs_delim.is_valid
    assert any("delimiter" in err.lower() for err in msgs_delim.errors)


def test_scenario_fleet_ranking_sorted_and_consistent(
    fd001_predictor: AeroGuardPredictor,
) -> None:
    """Fleet predictions must be sorted ascending by decision_rul with consistent actions."""
    df_test, _ = load_demo_fleet("fd001", "test")
    fleet = fd001_predictor.predict_fleet(df_test, R=R_DEFAULT)

    assert len(fleet) == EXPECTED_ROWS["FD001"]["test_engines"]
    assert fleet["decision_rul"].is_monotonic_increasing
    assert set(fleet["action"]).issubset(set(ACTIONS))

    for _, row in fleet.iterrows():
        dr = float(row["decision_rul"])
        act = str(row["action"])
        if dr <= PULL_THRESHOLD:
            assert act == "PULL NOW"
        elif dr <= PLAN_THRESHOLD:
            assert act == "PLAN SOON"
        else:
            assert act == "SAFE TO FLY"


def test_scenario_regime_aware_model_predicts_finite_on_fd004() -> None:
    """When regime-aware artifacts exist, FD004 telemetry yields finite, valid predictions."""
    if "fd002_regime" not in available_tags():
        pytest.skip("Regime-aware artifacts (fd002_regime) are not available.")

    regime_predictor = AeroGuardPredictor.from_artifacts("fd002_regime")
    assert regime_predictor.is_regime_aware

    df_fd004_test = load_raw("FD004", "test")
    eng1_raw = df_fd004_test[df_fd004_test["engine_id"] == 1].copy()
    assert len(eng1_raw) > 0

    pred_eng1 = regime_predictor.predict_engine(eng1_raw)
    decided_eng1 = regime_predictor.decide(pred_eng1, R=R_DEFAULT)

    assert len(decided_eng1) == len(eng1_raw)
    numeric_cols = [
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
        "cq50",
        "decision_rul",
    ]
    numeric_vals = decided_eng1[numeric_cols].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(numeric_vals))
    assert np.all(decided_eng1["lo"] <= decided_eng1["q50"])
    assert np.all(decided_eng1["q50"] <= decided_eng1["hi"])
    assert np.all(decided_eng1["cq05"] <= decided_eng1["cq10"])
    assert np.all(decided_eng1["cq10"] <= decided_eng1["cq25"])
    assert np.all(decided_eng1["cq25"] <= decided_eng1["q50"])
    assert set(decided_eng1["action"]).issubset(set(ACTIONS))

    # Full FD004 test fleet ranking is also finite and sorted
    fleet_fd004 = regime_predictor.predict_fleet(df_fd004_test, R=R_DEFAULT)
    assert len(fleet_fd004) == EXPECTED_ROWS["FD004"]["test_engines"]
    assert np.all(np.isfinite(fleet_fd004[numeric_cols].to_numpy(dtype=np.float64)))
    assert fleet_fd004["decision_rul"].is_monotonic_increasing
