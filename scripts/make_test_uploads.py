"""Generate CSV files for trying the app's upload feature, plus a README of their outcomes.

Writes ``data/test_uploads/``:

* Valid engines from the official FD001 test set, one per maintenance action, a
  run-to-failure holdout engine, a 20-engine fleet and the full 100-engine test fleet.
* Edge cases the app accepts with a warning or tolerates (gaps, reordered headers).
* Broken files the app must reject, each with one realistic mistake.

Every file is pushed through the same path as an upload in the app
(``pd.read_csv`` -> ``validate_upload`` -> ``check_input_range`` -> ``predict_fleet``)
and the result is written to ``data/test_uploads/README.md``.

Usage:
    python scripts/make_test_uploads.py
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aeroguard.config import RAW_COLUMNS  # noqa: E402
from aeroguard.inference import (  # noqa: E402
    AeroGuardPredictor,
    load_demo_fleet,
    validate_upload,
)

OUT_DIR = _REPO_ROOT / "data" / "test_uploads"
R = 5.0
TEMPERATURE_SENSORS = ("sensor_1", "sensor_2", "sensor_3", "sensor_4")


def _band(rul: float) -> str:
    if rul <= 15:
        return "PULL NOW"
    if rul <= 40:
        return "PLAN SOON"
    return "SAFE TO FLY"


def _pick(
    preds: pd.DataFrame,
    action: str,
    exclude: set[int],
    key: Callable[[pd.DataFrame], pd.Series] | None = None,
) -> int:
    """First engine whose true action and CNN action both equal ``action``."""
    hits = preds[(preds["true_action"] == action) & (preds["action"] == action)]
    hits = hits[~hits["engine_id"].isin(exclude)]
    if key is not None:
        hits = hits.assign(_k=key(hits)).sort_values(["_k", "engine_id"])
    return int(hits["engine_id"].iloc[0])


def build_files(predictor: AeroGuardPredictor) -> dict[str, tuple[pd.DataFrame | str, str]]:
    """Return ``{filename: (frame or raw text, description)}``."""
    test, truth = load_demo_fleet("fd001", "test")
    holdout, holdout_truth = load_demo_fleet("fd001", "holdout")
    last_rul = truth.sort_values("cycle").groupby("engine_id")["rul"].last()
    preds = predictor.predict_fleet(test, R)[["engine_id", "action", "q50"]]
    preds["true_rul"] = preds["engine_id"].map(last_rul)
    preds["true_action"] = preds["true_rul"].map(_band)

    used_in_samples = {1, 2, 3, 20, 40}
    safe = _pick(preds, "SAFE TO FLY", used_in_samples, key=lambda d: -d["true_rul"])
    plan = _pick(preds, "PLAN SOON", used_in_samples)
    pull = _pick(preds, "PULL NOW", used_in_samples, key=lambda d: d["true_rul"])

    def engine(eid: int, frame: pd.DataFrame = test) -> pd.DataFrame:
        return frame[frame["engine_id"] == eid][RAW_COLUMNS].reset_index(drop=True)

    def true_rul(eid: int) -> int:
        return int(last_rul[eid])

    ordered = preds.sort_values("true_rul")["engine_id"].to_numpy()
    fleet20 = sorted(int(e) for e in ordered[:: max(1, len(ordered) // 20)][:20])

    known_samples = {7, 12, 15}
    rtf_id = next(
        int(e)
        for e in sorted(holdout["engine_id"].unique())
        if int(e) not in known_samples and 180 <= (holdout["engine_id"] == e).sum() <= 230
    )
    rtf = engine(rtf_id, holdout)

    base = engine(plan)
    files: dict[str, tuple[pd.DataFrame | str, str]] = {
        "01_engine_safe_to_fly.csv": (
            engine(safe),
            f"Official test engine {safe}, true remaining life {true_rul(safe)} cycles.",
        ),
        "02_engine_plan_soon.csv": (
            base,
            f"Official test engine {plan}, true remaining life {true_rul(plan)} cycles.",
        ),
        "03_engine_pull_now.csv": (
            engine(pull),
            f"Official test engine {pull}, true remaining life {true_rul(pull)} cycles.",
        ),
        "04_engine_run_to_failure.csv": (
            rtf,
            f"Holdout engine {rtf_id} from its first flight to failure ({len(rtf)} flights). "
            "Move the cycle slider to watch it pass from SAFE TO FLY to PULL NOW.",
        ),
        "05_fleet_20_engines.csv": (
            test[test["engine_id"].isin(fleet20)][RAW_COLUMNS].reset_index(drop=True),
            "20 official test engines spread across the whole range of remaining life. "
            "Best for the Fleet Overview upload.",
        ),
        "06_fleet_all_100_test_engines.csv": (
            test[RAW_COLUMNS].reset_index(drop=True),
            "The complete official FD001 test fleet (100 engines).",
        ),
    }

    reordered = base[list(reversed(RAW_COLUMNS))].copy()
    reordered.columns = [f"  {c.upper()} " for c in reordered.columns]
    reordered["notes"] = "routine inspection"
    files["07_edge_reordered_headers_extra_column.csv"] = (
        reordered,
        "Same engine as file 02 with columns reversed, headers in upper case with spaces, "
        "and an extra text column. The app tidies the headers and ignores the extra column.",
    )
    files["08_edge_cycle_gaps.csv"] = (
        base.iloc[::2].reset_index(drop=True),
        "Same engine as file 02 with every second flight missing. Accepted with a warning. "
        "The models read each row as one flight, so the engine seems to wear twice as fast "
        "and looks closer to failure than in file 02: this is why the warning matters.",
    )
    files["09_edge_new_engine_10_cycles.csv"] = (
        engine(safe).head(10),
        "A brand-new engine with only 10 flights (fewer than the 30 the models read). "
        "Accepted with a padding warning.",
    )

    text = base.copy().astype(object)
    text.loc[5, "sensor_7"] = "n/a"
    files["10_bad_text_in_sensor.csv"] = (text, "The word 'n/a' typed into a sensor column.")

    blanks = base.copy()
    blanks.loc[[3, 4], "sensor_12"] = np.nan
    files["11_bad_missing_values.csv"] = (blanks, "Two empty cells in sensor_12.")

    dup = pd.concat([base.iloc[:20], base.iloc[[19]], base.iloc[20:]], ignore_index=True)
    files["12_bad_duplicate_cycle.csv"] = (dup, "Flight 20 appears twice.")

    files["13_bad_missing_column.csv"] = (
        base.drop(columns=["sensor_9"]),
        "The sensor_9 column was deleted.",
    )

    kelvin = base.copy()
    for col in TEMPERATURE_SENSORS:
        kelvin[col] = (kelvin[col] / 1.8).round(2)
    files["14_bad_wrong_units_kelvin.csv"] = (
        kelvin,
        "Temperatures converted to Kelvin instead of the Rankine the data uses. Every "
        "value is a valid number, so only the range check can catch it.",
    )

    zero_id = base.copy()
    zero_id["engine_id"] = 0
    files["15_bad_engine_id_zero.csv"] = (zero_id, "engine_id set to 0 (must be 1 or more).")

    files["16_bad_semicolon_separated.csv"] = (
        base.to_csv(index=False, sep=";"),
        "Saved with semicolons instead of commas (what some European Excel settings do).",
    )
    files["17_bad_headers_only.csv"] = (
        ",".join(RAW_COLUMNS) + "\n",
        "A header row with no data.",
    )
    return files


def evaluate(path: Path, predictor: AeroGuardPredictor) -> tuple[str, str]:
    """Run a file through the app's upload path; return (status, outcome)."""
    try:
        raw = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - mirrors the app's guard
        return "Rejected", f"Could not read the CSV: {exc}"
    cleaned, messages = validate_upload(raw)
    if cleaned is None:
        return "Rejected", " ".join(messages.errors)
    range_errors = predictor.check_input_range(cleaned)
    if range_errors:
        return "Rejected", range_errors.errors[0].split(":")[0] + "."
    fleet = predictor.predict_fleet(cleaned, R)
    if len(fleet) == 1:
        row = fleet.iloc[0]
        outcome = (
            f"**{row['action']}**, decision RUL {row['decision_rul']:.1f} cycles "
            f"(median {max(0.0, row['q50']):.1f})"
        )
    else:
        counts = fleet["action"].value_counts()
        outcome = ", ".join(
            f"{counts.get(a, 0)} {a}" for a in ("PULL NOW", "PLAN SOON", "SAFE TO FLY")
        )
    status = "Accepted with warning" if messages.warnings else "Accepted"
    if messages.warnings:
        outcome += f". Warning: {messages.warnings[0].removeprefix('WARNING: ')}"
    return status, outcome


def main() -> None:
    """Write every test CSV and a README listing what the app does with each."""
    predictor = AeroGuardPredictor.from_artifacts("fd001")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (content, description) in build_files(predictor).items():
        path = OUT_DIR / name
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8", newline="\n")
        else:
            content.to_csv(path, index=False, lineterminator="\n")
        status, outcome = evaluate(path, predictor)
        rows.append((name, description, status, outcome))
        print(f"{name:45s} {status:22s} {outcome[:90]}")

    lines = [
        "# Test CSVs for the upload feature",
        "",
        "Upload these in the app to try it: **Engine Inspector → Upload CSV** (one engine at a "
        "time) or **Fleet Overview → upload** (whole fleets). Files 01–09 are accepted; files "
        "10–17 each contain one deliberate mistake and must be rejected with a clear message.",
        "",
        "Generated by `scripts/make_test_uploads.py` from the NASA C-MAPSS FD001 data. The "
        f"outcomes below were produced by the real models at cost ratio R = {R:g} (the "
        "sidebar default), through the same steps the app uses.",
        "",
        "| File | What it is | Result | Outcome in the app |",
        "|---|---|---|---|",
    ]
    for name, description, status, outcome in rows:
        lines.append(f"| `{name}` | {description} | {status} | {outcome.replace('|', '/')} |")
    lines += [
        "",
        "All valid files use the 26 standard C-MAPSS columns: `engine_id`, `cycle`, "
        "`setting_1`–`setting_3` and `sensor_1`–`sensor_21`. See `data/sample/README.md` for "
        "the column meanings and units.",
        "",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {len(rows)} files and README.md to {OUT_DIR}")


if __name__ == "__main__":
    main()
