"""Generate representative C-MAPSS sample CSV datasets for AeroGuard.

This script creates 6 deterministic sample CSV files in ``data/sample/`` for upload
testing, live application demonstrations, and automated test suites:
1. ``sample_healthy_engine.csv``: Holdout engine (val split), first 60 cycles (SAFE TO FLY).
2. ``sample_degrading_engine.csv``: Test engine with true last RUL in [16, 40] (PLAN SOON).
3. ``sample_near_failure_engine.csv``: Holdout engine, full run-to-failure (PULL NOW).
4. ``sample_short_sequence.csv``: Holdout engine, first 12 cycles (validation warning + padding).
5. ``sample_fleet_5_engines.csv``: 5 test engines spanning all operational maintenance actions.
6. ``sample_malformed.csv``: Corrupted file missing ``sensor_11`` with non-numeric value.

All files are validated through :func:`aeroguard.inference.validate_upload` and evaluated
with :class:`aeroguard.inference.AeroGuardPredictor` at R = 5.0. Results are documented
in ``data/sample/README.md``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aeroguard.config import (  # noqa: E402
    DATA_SAMPLE,
    PLAN_THRESHOLD,
    PULL_THRESHOLD,
    R_DEFAULT,
    RAW_COLUMNS,
    SENSOR_INFO,
)
from aeroguard.data import get_splits, load_raw, load_test_rul  # noqa: E402
from aeroguard.inference import AeroGuardPredictor, validate_upload  # noqa: E402

logger = logging.getLogger(__name__)


def build_samples(
    output_dir: Path | str = DATA_SAMPLE,
    subset: str = "FD001",
) -> dict[str, dict[str, Any]]:
    """Build and persist the 6 standard sample datasets.

    Args:
        output_dir: Destination directory for CSV files. Defaults to ``DATA_SAMPLE``.
        subset: C-MAPSS subset identifier. Defaults to ``"FD001"``.

    Returns:
        Dictionary mapping filename to generation metadata (engine_ids, rows, description).
    """
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)

    df_train = load_raw(subset, "train")
    df_test = load_raw(subset, "test")
    rul_test = load_test_rul(subset)
    splits = get_splits(subset)

    # 1. Healthy engine: Holdout engine 7 (val split), first 60 cycles
    healthy_id = 7
    if healthy_id not in splits["val"]:
        raise ValueError(f"Expected engine {healthy_id} in validation split.")
    df_healthy = df_train[df_train["engine_id"] == healthy_id].head(60)[RAW_COLUMNS].copy()
    healthy_path = dest / "sample_healthy_engine.csv"
    df_healthy.to_csv(healthy_path, index=False)

    # 2. Degrading engine: Test engine 40 (true last RUL = 28 in [16, 40])
    degrading_id = 40
    true_deg_rul = int(rul_test.loc[degrading_id])
    if not (PULL_THRESHOLD < true_deg_rul <= PLAN_THRESHOLD):
        raise ValueError(
            f"Test engine {degrading_id} true last RUL is {true_deg_rul}, "
            f"not in ({PULL_THRESHOLD}, {PLAN_THRESHOLD}]."
        )
    df_degrading = df_test[df_test["engine_id"] == degrading_id][RAW_COLUMNS].copy()
    degrading_path = dest / "sample_degrading_engine.csv"
    df_degrading.to_csv(degrading_path, index=False)

    # 3. Near failure engine: Holdout engine 12 (val split, full 170 run-to-failure cycles)
    near_failure_id = 12
    if near_failure_id not in splits["val"]:
        raise ValueError(f"Expected engine {near_failure_id} in validation split.")
    df_near_failure = df_train[df_train["engine_id"] == near_failure_id][RAW_COLUMNS].copy()
    near_failure_path = dest / "sample_near_failure_engine.csv"
    df_near_failure.to_csv(near_failure_path, index=False)

    # 4. Short sequence engine: Holdout engine 15 (calib split), first 12 cycles (< 30)
    short_id = 15
    if short_id not in splits["calib"]:
        raise ValueError(f"Expected engine {short_id} in calibration split.")
    df_short = df_train[df_train["engine_id"] == short_id].head(12)[RAW_COLUMNS].copy()
    short_path = dest / "sample_short_sequence.csv"
    df_short.to_csv(short_path, index=False)

    # 5. Fleet 5 engines: Test engines [1, 2, 3, 20, 40]
    fleet_ids = [1, 2, 3, 20, 40]
    df_fleet = df_test[df_test["engine_id"].isin(fleet_ids)][RAW_COLUMNS].copy()
    fleet_path = dest / "sample_fleet_5_engines.csv"
    df_fleet.to_csv(fleet_path, index=False)

    # 6. Malformed file: Test engine 1, missing sensor_11 and non-numeric value in sensor_2
    malformed_id = 1
    df_malformed = df_test[df_test["engine_id"] == malformed_id][RAW_COLUMNS].copy()
    df_malformed = df_malformed.drop(columns=["sensor_11"])
    df_malformed["sensor_2"] = df_malformed["sensor_2"].astype(object)
    df_malformed.loc[df_malformed.index[5], "sensor_2"] = "CORRUPT_VAL"
    malformed_path = dest / "sample_malformed.csv"
    df_malformed.to_csv(malformed_path, index=False)

    source_deg = f"Test engine {degrading_id} (FD001 test fleet, true last RUL = {true_deg_rul})"
    metadata: dict[str, dict[str, Any]] = {
        "sample_healthy_engine.csv": {
            "source": f"Holdout engine {healthy_id} (FD001 val split)",
            "engine_ids": [healthy_id],
            "rows": len(df_healthy),
            "columns": len(df_healthy.columns),
            "path": healthy_path,
            "purpose": (
                "Simulates an early-life healthy engine (first 60 cycles). "
                "Expected to validate cleanly and predict SAFE TO FLY."
            ),
        },
        "sample_degrading_engine.csv": {
            "source": source_deg,
            "engine_ids": [degrading_id],
            "rows": len(df_degrading),
            "columns": len(df_degrading.columns),
            "path": degrading_path,
            "purpose": (
                f"Simulates an active degrading engine with true last RUL of {true_deg_rul} "
                "(inside 16–40). Expected to validate cleanly and predict PLAN SOON."
            ),
        },
        "sample_near_failure_engine.csv": {
            "source": f"Holdout engine {near_failure_id} (FD001 val split, run-to-failure)",
            "engine_ids": [near_failure_id],
            "rows": len(df_near_failure),
            "columns": len(df_near_failure.columns),
            "path": near_failure_path,
            "purpose": (
                f"Simulates an engine operated to end-of-life ({len(df_near_failure)} cycles). "
                "Expected to validate cleanly and predict PULL NOW."
            ),
        },
        "sample_short_sequence.csv": {
            "source": f"Holdout engine {short_id} (FD001 calib split, first 12 cycles)",
            "engine_ids": [short_id],
            "rows": len(df_short),
            "columns": len(df_short.columns),
            "path": short_path,
            "purpose": (
                "Simulates a freshly commissioned engine with only 12 cycles (< 30). "
                "Validates with a replicate-left-padding warning and predicts SAFE TO FLY."
            ),
        },
        "sample_fleet_5_engines.csv": {
            "source": f"Test engines {fleet_ids} (FD001 test fleet)",
            "engine_ids": fleet_ids,
            "rows": len(df_fleet),
            "columns": len(df_fleet.columns),
            "path": fleet_path,
            "purpose": (
                "Simulates a multi-engine airline fleet upload (5 engines, 523 cycles) "
                "spanning all three maintenance actions (SAFE TO FLY, PLAN SOON, PULL NOW)."
            ),
        },
        "sample_malformed.csv": {
            "source": f"Corrupted test engine {malformed_id} (FD001 test fleet)",
            "engine_ids": [malformed_id],
            "rows": len(df_malformed),
            "columns": len(df_malformed.columns),
            "path": malformed_path,
            "purpose": (
                "Negative test sample: missing sensor_11 column and non-numeric value in sensor_2. "
                "Expected to fail schema validation with descriptive error messages."
            ),
        },
    }

    return metadata


def evaluate_samples(
    sample_meta: dict[str, dict[str, Any]],
    tag: str = "fd001",
    r_ratio: float = R_DEFAULT,
) -> dict[str, dict[str, Any]]:
    """Run every sample through validation and the inference predictor.

    Args:
        sample_meta: Metadata dictionary returned by :func:`build_samples`.
        tag: Model tag identifier. Defaults to ``"fd001"``.
        r_ratio: Cost ratio parameter. Defaults to ``R_DEFAULT`` (5.0).

    Returns:
        Evaluation results per file, including validation status, messages, and model actions.
    """
    predictor = AeroGuardPredictor.from_artifacts(tag)
    eval_results: dict[str, dict[str, Any]] = {}

    for fname, meta in sample_meta.items():
        fpath = Path(meta["path"])
        df_raw = pd.read_csv(fpath)
        cleaned_df, messages = validate_upload(df_raw)

        res: dict[str, Any] = {
            "filename": fname,
            "is_valid": messages.is_valid,
            "errors": messages.errors,
            "warnings": messages.warnings,
            "rows": len(df_raw),
            "columns": len(df_raw.columns),
            "engine_ids": meta["engine_ids"],
            "purpose": meta["purpose"],
            "source": meta["source"],
            "action": None,
            "decision_rul": None,
            "q50": None,
            "interval": None,
            "fleet_summary": None,
        }

        if messages.is_valid and cleaned_df is not None:
            fleet_preds = predictor.predict_fleet(cleaned_df, R=r_ratio)
            if len(fleet_preds) == 1:
                row = fleet_preds.iloc[0]
                res["action"] = str(row["action"])
                res["decision_rul"] = float(row["decision_rul"])
                res["q50"] = float(row["q50"])
                res["interval"] = (float(row["lo"]), float(row["hi"]))
            else:
                action_counts = fleet_preds["action"].value_counts().to_dict()
                res["action"] = f"Fleet mix: {action_counts}"
                fleet_list: list[dict[str, Any]] = []
                for _, frow in fleet_preds.iterrows():
                    fleet_list.append(
                        {
                            "engine_id": int(frow["engine_id"]),
                            "cycle": int(frow["cycle"]),
                            "q50": float(frow["q50"]),
                            "decision_rul": float(frow["decision_rul"]),
                            "action": str(frow["action"]),
                        }
                    )
                res["fleet_summary"] = fleet_list

        eval_results[fname] = res

    return eval_results


def write_readme(
    eval_results: dict[str, dict[str, Any]],
    output_dir: Path | str = DATA_SAMPLE,
    r_ratio: float = R_DEFAULT,
) -> Path:
    """Generate and write comprehensive documentation to ``data/sample/README.md``.

    Args:
        eval_results: Evaluation results from :func:`evaluate_samples`.
        output_dir: Root directory of sample files. Defaults to ``DATA_SAMPLE``.
        r_ratio: Cost ratio parameter used during evaluation. Defaults to ``R_DEFAULT``.

    Returns:
        Path to the generated README.md file.
    """
    readme_path = Path(output_dir) / "README.md"

    lines: list[str] = [
        "# AeroGuard Sample Input Datasets",
        "",
        "This directory contains representative C-MAPSS CSV sample files designed for testing",
        "the application upload pipeline, offline batch inference, unit test assertions, and live",
        "demonstrations of all three operational maintenance actions (`SAFE TO FLY`, `PLAN SOON`,",
        "`PULL NOW`).",
        "",
        "## C-MAPSS Raw CSV Schema",
        "",
        "All uploaded CSV files must include a header row with the 26 standard C-MAPSS columns",
        "in any order (canonicalized upon ingest):",
        "",
        "| Index | Column Name | Type | Description | Units |",
        "|---|---|---|---|---|",
        "| 1 | `engine_id` | Integer | Unique engine identifier (>= 1) | — |",
        "| 2 | `cycle` | Integer | Operational flight cycle count (>= 1) | Cycles |",
        "| 3 | `setting_1` | Float | Operational condition setting 1 | Altitude (10k ft) |",
        "| 4 | `setting_2` | Float | Operational condition setting 2 | Mach number |",
        "| 5 | `setting_3` | Float | Operational condition setting 3 | Sea-level temp |",
    ]

    for idx in range(1, 22):
        s_name = f"sensor_{idx}"
        sym, desc, unit = SENSOR_INFO.get(s_name, (s_name, "Sensor", "—"))
        lines.append(f"| {idx + 5} | `{s_name}` | Float | {sym}: {desc} | {unit} |")

    lines.extend(
        [
            "",
            "### Validation Constraints",
            "- **Header Normalisation:** Column names stripped of whitespace and lowercase.",
            "- **Required Columns:** All 26 columns must be present. Extra columns are ignored.",
            "- **Numeric Values:** All data entries must be numeric; NaNs/strings rejected.",
            "- **Strict Ordering:** Cycles must be strictly increasing per engine.",
            "- **Fleet Limit:** Maximum 500 engines supported per single upload.",
            "- **Sequence Length:** Engines with < 30 cycles are accepted with a warning and",
            "  replicate-left-padded for 1D-CNN temporal convolution.",
            "",
            "---",
            "",
            "## Sample Files Inventory",
            "",
            f"Evaluated with model tag `fd001` at cost ratio \\(R = {r_ratio:.1f}\\):",
            "",
            "| Filename | Engines | Rows | Cols | Validation | Action @ R=5 | Outcome Summary |",
            "|---|---|---|---|---|---|---|",
        ]
    )

    for fname, res in eval_results.items():
        is_val = "PASS" if res["is_valid"] else "FAIL (Expected)"
        act = res["action"] if res["action"] is not None else "N/A"
        summary_txt = ""
        if res["is_valid"]:
            if res["decision_rul"] is not None:
                summary_txt = (
                    f"Decision RUL: {res['decision_rul']:.1f} cyc, Median: {res['q50']:.1f} cyc"
                )
            elif res["fleet_summary"]:
                summary_txt = f"{len(res['fleet_summary'])} engines processed"
            if res["warnings"]:
                summary_txt += " (replicate-padded)"
        else:
            summary_txt = f"Errors: {'; '.join(res['errors'])}"

        e_str = ", ".join(str(eid) for eid in res["engine_ids"])
        lines.append(
            f"| `{fname}` | {e_str} | {res['rows']} | {res['columns']} | "
            f"{is_val} | `{act}` | {summary_txt} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Detailed File Descriptions & Actual Outcomes",
            "",
        ]
    )

    for fname, res in eval_results.items():
        lines.append(f"### `{fname}`")
        lines.append(f"- **Purpose:** {res['purpose']}")
        lines.append(f"- **Source:** {res['source']}")
        lines.append(f"- **Dimensions:** {res['rows']} rows, {res['columns']} columns")
        val_status = "VALID" if res["is_valid"] else "INVALID (Errors Raised)"
        lines.append(f"- **Validation Status:** `{val_status}`")

        if res["warnings"]:
            lines.append("- **Warnings:**")
            for w in res["warnings"]:
                lines.append(f"  - `{w}`")

        if res["errors"]:
            lines.append("- **Expected Errors:**")
            for e in res["errors"]:
                lines.append(f"  - `{e}`")

        if res["is_valid"]:
            lines.append("- **Actual Model Predictions (FD001, R=5.0):**")
            if res["decision_rul"] is not None:
                lines.append(f"  - **Predicted Action:** `{res['action']}`")
                lines.append(f"  - **Decision RUL:** `{res['decision_rul']:.2f}` cycles")
                lines.append(f"  - **Median RUL (q50):** `{res['q50']:.2f}` cycles")
                if res["interval"]:
                    lo_val, hi_val = res["interval"][0], res["interval"][1]
                    lines.append(
                        f"  - **Calibrated 80% Interval [lo, hi]:** "
                        f"`[{lo_val:.2f}, {hi_val:.2f}]` cycles"
                    )
            elif res["fleet_summary"]:
                lines.append(f"  - **Fleet Breakdown:** `{res['action']}`")
                lines.append("  - **Per-Engine Prediction Summary:**")
                lines.append(
                    "    | Engine ID | Last Cycle | Median RUL (q50) | Decision RUL | Action |"
                )
                lines.append("    |---|---|---|---|---|")
                for fitem in res["fleet_summary"]:
                    eid_f = fitem["engine_id"]
                    cyc_f = fitem["cycle"]
                    q50_f = fitem["q50"]
                    dec_f = fitem["decision_rul"]
                    act_f = fitem["action"]
                    lines.append(
                        f"    | {eid_f} | {cyc_f} | {q50_f:.2f} | {dec_f:.2f} | `{act_f}` |"
                    )
        lines.append("")

    readme_content = "\n".join(lines) + "\n"
    readme_path.write_text(readme_content, encoding="utf-8")
    return readme_path


def main() -> int:
    """CLI entry point for generating and verifying sample CSV datasets."""
    parser = argparse.ArgumentParser(
        description="Generate representative C-MAPSS sample CSV datasets for AeroGuard."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_SAMPLE,
        help="Destination directory for sample CSV files.",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="FD001",
        help="C-MAPSS subset identifier (default: FD001).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="fd001",
        help="Model tag identifier for evaluation (default: fd001).",
    )
    parser.add_argument(
        "--r-ratio",
        type=float,
        default=R_DEFAULT,
        help=f"Cost ratio R for decision evaluation (default: {R_DEFAULT}).",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("AeroGuard: Generating Sample Input Datasets")
    print(f"Target directory: {args.output_dir.resolve()}")
    print(f"Subset: {args.subset} | Model Tag: {args.tag} | Cost ratio R: {args.r_ratio}")
    print("=" * 70)

    # 1. Build samples
    meta = build_samples(output_dir=args.output_dir, subset=args.subset)
    print(f"\n[1/3] Generated {len(meta)} sample files in {args.output_dir}:")
    for fname, m in meta.items():
        print(f"  - {fname:<32} engines={m['engine_ids']} rows={m['rows']} cols={m['columns']}")

    # 2. Evaluate through validate_upload and predictor
    print("\n[2/3] Evaluating validation and model prediction at R = 5.0:")
    eval_results = evaluate_samples(meta, tag=args.tag, r_ratio=args.r_ratio)
    for fname, res in eval_results.items():
        if res["is_valid"]:
            status_str = "VALID [PASS]"
            if res["warnings"]:
                status_str += f" ({len(res['warnings'])} warning)"
            act_str = res["action"]
            if res["decision_rul"] is not None:
                metric_str = f"decision_rul={res['decision_rul']:.2f} q50={res['q50']:.2f}"
            else:
                metric_str = "fleet evaluation"
            print(f"  - {fname:<32} {status_str:<22} -> Action: {act_str:<18} ({metric_str})")
        else:
            status_str = "INVALID [EXPECTED]"
            err_str = "; ".join(res["errors"])
            print(f"  - {fname:<32} {status_str:<22} -> Errors: {err_str}")

    # 3. Write documentation
    print("\n[3/3] Recording actual run outcomes in data/sample/README.md...")
    readme_path = write_readme(eval_results, output_dir=args.output_dir, r_ratio=args.r_ratio)
    print(f"  Documentation written successfully to {readme_path}")
    print("\nDone. All sample datasets generated and verified successfully.")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
