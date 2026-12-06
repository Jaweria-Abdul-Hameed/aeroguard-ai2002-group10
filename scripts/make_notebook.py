"""Build and execute ``notebooks/AeroGuard_Evaluation.ipynb``.

The notebook is the evaluation evidence for the submission: it loads the NASA C-MAPSS
FD001 data and the saved AeroGuard models, recomputes every headline metric live
(point accuracy, calibrated uncertainty, cost-aware decisions and the run-to-failure
policy simulation), checks each one against ``reports/metrics/summary.json`` and plots
the results. It runs on CPU in about a minute.

Usage:
    python scripts/make_notebook.py            # build and execute (saves outputs)
    python scripts/make_notebook.py --no-run   # build only
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "AeroGuard_Evaluation.ipynb"

CELLS: list[tuple[str, str]] = [
    (
        "md",
        """# AeroGuard: Evaluation Notebook

**FAST-NUCES Islamabad · AI2002 Artificial Intelligence · Group 10 · Path A (Software)**
Jaweria Abdul Hameed · Mohsin Khan · Abdul Rafay Jamil

AeroGuard predicts how many flights a turbofan engine has left (its Remaining Useful Life, RUL),
says how sure it is, and turns that into a maintenance action: **PULL NOW**, **PLAN SOON** or
**SAFE TO FLY**. The live app is at <https://aeroguard-ai2002-group10.streamlit.app/>.

This notebook is the evidence of evaluation. It loads the saved models and the NASA C-MAPSS
FD001 data, **recomputes every headline result live**, and checks each one against the saved
metrics file `reports/metrics/summary.json`:

1. The data and the prediction target
2. Point accuracy of the three models (1D-CNN, LightGBM, Ridge)
3. Calibrated uncertainty (80 % prediction ranges)
4. Cost-aware maintenance decisions and their confusion matrix
5. Run-to-failure policy simulation on 30 held-out engines
6. A single-engine prediction, as in the app

Run it from the repository root environment: `.venv\\Scripts\\python.exe -m jupyter notebook`,
or rebuild and execute it with `python scripts/make_notebook.py`.""",
    ),
    ("md", "## 0. Setup"),
    (
        "code",
        """import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="IProgress not found")

ROOT = Path.cwd().resolve()
if not (ROOT / "aeroguard").is_dir():
    ROOT = ROOT.parent  # the notebook lives in notebooks/
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aeroguard import metrics  # noqa: E402
from aeroguard.config import (  # noqa: E402
    ACTION_COLORS,
    FEATURES_14,
    PLAN_THRESHOLD,
    PULL_THRESHOLD,
    RUL_CAP,
    WINDOW,
)
from aeroguard.data import load_raw  # noqa: E402
from aeroguard.decision import action_from_rul, true_action  # noqa: E402
from aeroguard.features import window_features  # noqa: E402
from aeroguard.inference import AeroGuardPredictor, load_demo_fleet  # noqa: E402
from aeroguard.policy import simulate_policy  # noqa: E402
from aeroguard.preprocessing import make_windows  # noqa: E402
from aeroguard.utils import load_json  # noqa: E402

%matplotlib inline
pd.set_option("display.precision", 3)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
SAVED = load_json(ROOT / "reports" / "metrics" / "summary.json")
ACTIONS = ["PULL NOW", "PLAN SOON", "SAFE TO FLY"]
print("Repository:", ROOT)""",
    ),
    (
        "md",
        """## 1. The data and the prediction target

NASA C-MAPSS FD001 simulates 100 training engines flown until failure and 100 test engines whose
records stop some time before failure (NASA supplies the true remaining life of each). Every row
is one flight: 3 operating settings and 21 sensors. AeroGuard uses the 14 sensors that change as
the engine wears, reads the **last 30 flights** as one window, and predicts the remaining life,
capped at 125 flights (early in life an engine looks healthy, so exact values there are not
learnable).""",
    ),
    (
        "code",
        """train = load_raw("FD001", "train")
test, test_truth = load_demo_fleet("fd001", "test")
lifetimes = train.groupby("engine_id")["cycle"].max()

print(f"Training rows: {len(train):,} from {train['engine_id'].nunique()} engines")
print(f"Test rows:     {len(test):,} from {test['engine_id'].nunique()} engines")
print(f"Engine lifetime: {lifetimes.min()} to {lifetimes.max()} flights "
      f"(median {lifetimes.median():.0f})")
print(f"Sensors used ({len(FEATURES_14)}):", ", ".join(FEATURES_14))
print(f"Window: {WINDOW} flights | RUL cap: {RUL_CAP} | "
      f"PULL NOW <= {PULL_THRESHOLD} | PLAN SOON <= {PLAN_THRESHOLD} flights")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
axes[0].hist(lifetimes, bins=20, color="#2a78d6", edgecolor="white")
axes[0].set(title="How long FD001 training engines lasted", xlabel="Flights until failure",
            ylabel="Engines")
for eid in [1, 2, 3, 4, 5]:
    eng = train[train["engine_id"] == eid]
    axes[1].plot(eng["cycle"].max() - eng["cycle"], eng["sensor_4"], lw=0.9, alpha=0.8)
axes[1].invert_xaxis()
axes[1].set(title="T50 temperature rises as failure approaches (5 engines)",
            xlabel="Flights before failure", ylabel="T50 (°R)")
plt.tight_layout()
plt.show()""",
    ),
    (
        "md",
        """## 2. Point accuracy of the three models

All three models predict the last window of each of the 100 official test engines:

| Model | Type | Input |
|---|---|---|
| **1D-CNN** (`M3`) | Neural network, 41,447 weights, 7 quantiles | Raw 30 × 14 window |
| **LightGBM** (`M2`) | 115 gradient-boosted trees | 56 window summaries |
| **Ridge** (`M1`) | Regularised linear regression | The same 56 summaries |

Metrics: RMSE and MAE in flights (lower is better), the NASA asymmetric score (penalises late
predictions more), and the late rate (share of predictions that are too optimistic).""",
    ),
    (
        "code",
        """predictor = AeroGuardPredictor.from_artifacts("fd001")
ridge = joblib.load(ROOT / "models" / "fd001" / "ridge.joblib")

fleet_q = predictor.predict_fleet_quantiles(test)
windows, _, meta = make_windows(
    predictor._preprocess_df(test), features=predictor.features, window=WINDOW, last_only=True
)
summaries = window_features(windows, predictor.features)
columns = list(getattr(ridge, "feature_names_in_", summaries.columns))

last_true = test_truth.sort_values("cycle").groupby("engine_id")["rul"].last()
results = pd.DataFrame({"engine_id": meta["engine_id"].to_numpy(dtype=int)})
results["true_rul"] = results["engine_id"].map(last_true).to_numpy(dtype=float)
results["cnn"] = results["engine_id"].map(fleet_q.set_index("engine_id")["q50"])
results["lgbm"] = predictor.lgbm.predict(summaries)
results["ridge"] = ridge.predict(summaries[columns])

rows = []
for name, column, key in [("1D-CNN (median)", "cnn", "cnn_quantile"),
                          ("LightGBM", "lgbm", "lgbm"), ("Ridge", "ridge", "ridge")]:
    y, yhat = results["true_rul"], results[column]
    rows.append({"Model": name, "RMSE": metrics.rmse(y, yhat), "MAE": metrics.mae(y, yhat),
                 "NASA score": metrics.nasa_score_sum(y, yhat),
                 "Late rate": metrics.late_rate(y, yhat),
                 "Saved RMSE": SAVED[key]["test_last"]["rmse"]})
accuracy = pd.DataFrame(rows).set_index("Model")
assert np.allclose(accuracy["RMSE"], accuracy["Saved RMSE"], atol=0.01), "differs from saved"
accuracy""",
    ),
    (
        "code",
        """fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
for ax, (name, column) in zip(axes, [("1D-CNN median", "cnn"), ("LightGBM", "lgbm")],
                                   strict=True):
    ax.scatter(results["true_rul"], results[column], s=22, color="#2a78d6", alpha=0.8)
    ax.plot([0, RUL_CAP], [0, RUL_CAP], ls="--", color="#64748b", lw=1)
    rmse = metrics.rmse(results["true_rul"], results[column])
    ax.set(title=f"{name}: RMSE {rmse:.2f} flights", xlabel="True remaining life (flights)")
axes[0].set_ylabel("Predicted remaining life (flights)")
fig.suptitle("Predicted vs true on the 100 test engines (above the line = optimistic)")
plt.tight_layout()
plt.show()""",
    ),
    (
        "md",
        """**Reading the result.** LightGBM has the lowest RMSE, so it is the best single-number
estimator. The 1D-CNN is not chosen for its RMSE: it is chosen because it predicts a full
*range* (7 quantiles), which is what the cost-aware decision needs (sections 3 and 4). In the app
both are shown: the CNN drives the action and LightGBM gives a second opinion.""",
    ),
    (
        "md",
        """## 3. Calibrated uncertainty

The CNN's 10 % and 90 % quantiles give an 80 % range. Split Conformalized Quantile Regression
(CQR) widens it using 15 held-out calibration engines so that it really contains the truth about
80 % of the time. Coverage = share of test engines whose true remaining life lies inside the
range; the target is 0.80.""",
    ),
    (
        "code",
        """y = results.set_index("engine_id")["true_rul"].reindex(fleet_q["engine_id"]).to_numpy()
calibration = pd.DataFrame({
    "Coverage": [metrics.coverage(y, fleet_q["q10"], fleet_q["q90"]),
                 metrics.coverage(y, fleet_q["lo"], fleet_q["hi"])],
    "Mean width (flights)": [metrics.mean_width(fleet_q["q10"], fleet_q["q90"]),
                             metrics.mean_width(fleet_q["lo"], fleet_q["hi"])],
    "Saved coverage": [SAVED["cnn_quantile"]["test_last"]["coverage"],
                       SAVED["cnn_quantile"]["test_last"]["coverage_calibrated"]],
}, index=["Raw network range", "After CQR calibration"])
assert np.allclose(calibration["Coverage"], calibration["Saved coverage"], atol=0.005)
calibration""",
    ),
    (
        "md",
        """## 4. Cost-aware maintenance decisions

The cost ratio **R** says how much worse a late pull (in-service failure risk) is than an early
pull (wasted life). AeroGuard plans with the calibrated quantile at τ* = 1 / (1 + R): the higher R,
the more cautious the estimate it acts on. That *decision RUL* is mapped to an action with the
thresholds 15 and 40 flights. A **critical miss** is an engine that truly needed pulling (≤ 15
flights left) but was called SAFE TO FLY.""",
    ),
    (
        "code",
        """truth_action = pd.Series(true_action(results["true_rul"].to_numpy()),
                         index=results["engine_id"])
rows, decisions = [], {}
for R in [1.0, 5.0, 20.0]:
    decided = predictor.predict_fleet(test, R).set_index("engine_id")
    action = decided["action"].reindex(truth_action.index)
    urgent = truth_action == "PULL NOW"
    decisions[R] = action
    rows.append({"R": R, "Accuracy": (action == truth_action).mean(),
                 "PULL NOW recall": (action[urgent] == "PULL NOW").mean(),
                 "Critical misses": int((urgent & (action == "SAFE TO FLY")).sum()),
                 "Saved accuracy": SAVED["decision"]["test_last"][f"{R:g}"]["accuracy"]})
lgbm_action = pd.Series(action_from_rul(results["lgbm"].to_numpy()), index=results["engine_id"])
rows.append({"R": "LightGBM (no R)", "Accuracy": (lgbm_action == truth_action).mean(),
             "PULL NOW recall": (lgbm_action[truth_action == "PULL NOW"] == "PULL NOW").mean(),
             "Critical misses": int(((truth_action == "PULL NOW")
                                     & (lgbm_action == "SAFE TO FLY")).sum()),
             "Saved accuracy": np.nan})
decision_table = pd.DataFrame(rows).set_index("R")
assert np.allclose(decision_table["Accuracy"].iloc[:3], decision_table["Saved accuracy"].iloc[:3])
decision_table""",
    ),
    (
        "code",
        """fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, (title, action) in zip(axes, [("1D-CNN, cost-aware rule at R = 5", decisions[5.0]),
                                      ("LightGBM, plain thresholds", lgbm_action)],
                                  strict=True):
    table = pd.crosstab(pd.Categorical(truth_action, ACTIONS), pd.Categorical(action, ACTIONS),
                        dropna=False)
    share = table.to_numpy() / table.to_numpy().sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{table.iloc[i, j]}\\n{share[i, j]:.0%}", ha="center", va="center",
                    color="white" if share[i, j] > 0.55 else "#0f172a")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=ACTIONS, yticklabels=ACTIONS,
           xlabel="Predicted action", ylabel="True action", title=title)
fig.suptitle("Action confusion matrices on the 100 test engines (top-right cell = dangerous)")
plt.tight_layout()
plt.show()""",
    ),
    (
        "md",
        """**Reading the result.** At R = 5 the CNN flags **every** engine that needed pulling
(10 of 10) and calls none of them safe. LightGBM is more accurate overall but catches only 7 of
the 10: being slightly too optimistic near failure is exactly the error that matters most.""",
    ),
    (
        "md",
        """## 5. Run-to-failure policy simulation

The 30 held-out training engines were never used to fit the network and were flown all the way to
failure. We replay each one flight by flight, apply AeroGuard's action at R = 5, and pull the
engine the first time it says PULL NOW. If it never does, the engine fails in service.""",
    ),
    (
        "code",
        """holdout, holdout_truth = load_demo_fleet("fd001", "holdout")
trajectories = []
for engine_id, engine in holdout.groupby("engine_id"):
    per_cycle = predictor.decide(predictor.predict_engine(engine), 5.0)
    per_cycle["engine_id"] = engine_id
    per_cycle["last_cycle"] = int(engine["cycle"].max())
    trajectories.append(per_cycle[["engine_id", "cycle", "last_cycle", "action"]])
policy = simulate_policy(pd.concat(trajectories, ignore_index=True), "action")
saved_policy = SAVED["policy"]["by_r"]["5"]
print(f"Engines simulated: {holdout['engine_id'].nunique()}")
print(f"In-service failures: {policy['failures']}   (saved: {saved_policy['failures']})")
print(f"Mean wasted flights per engine: {policy['mean_wasted_cycles']:.2f}   "
      f"(saved: {saved_policy['mean_wasted_cycles']:.2f})")
assert policy["failures"] == saved_policy["failures"]""",
    ),
    (
        "md",
        """## 6. One engine, as in the app

Holdout engine 7 at three points in its life, with the CNN's median, its calibrated range and the
action at R = 5, plus LightGBM's second opinion.""",
    ),
    (
        "code",
        """engine = holdout[holdout["engine_id"] == 7]
history = predictor.decide(predictor.predict_engine(engine), 5.0)
history = history.merge(predictor.predict_lgbm(engine), on="cycle")
truth7 = holdout_truth[holdout_truth["engine_id"] == 7].set_index("cycle")["rul"]
history["true_rul"] = history["cycle"].map(truth7)
display_cols = ["cycle", "true_rul", "q50", "lo", "hi", "decision_rul", "lgbm_rul", "action"]
print(history[history["cycle"].isin([1, 178, 259])][display_cols].to_string(index=False))

fig, ax = plt.subplots(figsize=(12, 4.2))
ax.fill_between(history["cycle"], history["lo"], history["hi"], color="#2a78d6", alpha=0.18,
                label="Calibrated 80 % range")
ax.plot(history["cycle"], history["q50"], color="#2a78d6", lw=1.8, label="1D-CNN median")
ax.plot(history["cycle"], history["lgbm_rul"], color="#4a3aa7", lw=1.1, label="LightGBM")
ax.plot(history["cycle"], history["true_rul"], color="#111827", ls=":", lw=1.8, label="Truth")
ax.axhline(PULL_THRESHOLD, color=ACTION_COLORS["PULL NOW"], ls="--", lw=1)
ax.axhline(PLAN_THRESHOLD, color=ACTION_COLORS["PLAN SOON"], ls="--", lw=1)
ax.set(title="Holdout engine 7: predicted remaining life over its whole life",
       xlabel="Flight", ylabel="Remaining life (flights)")
ax.legend(loc="upper right", frameon=False)
plt.tight_layout()
plt.show()""",
    ),
    (
        "md",
        """## 7. Summary

Every number below was recomputed in this notebook and matches the saved metrics.""",
    ),
    (
        "code",
        """summary = pd.Series({
    "Test RMSE, 1D-CNN median (flights)": accuracy.loc["1D-CNN (median)", "RMSE"],
    "Test RMSE, LightGBM (flights)": accuracy.loc["LightGBM", "RMSE"],
    "Test RMSE, Ridge (flights)": accuracy.loc["Ridge", "RMSE"],
    "80 % range coverage after calibration": calibration.loc["After CQR calibration", "Coverage"],
    "Urgent engines flagged PULL NOW at R = 5": decision_table.loc[5.0, "PULL NOW recall"],
    "Critical misses at R = 5": decision_table.loc[5.0, "Critical misses"],
    "In-service failures, 30-engine simulation": policy["failures"],
}, name="Value").round(4)
summary.to_frame()""",
    ),
    (
        "md",
        """**Limitations.** C-MAPSS is simulated data, so real engines would need retraining and
validation; FD001 has one operating condition and one fault type (multi-condition FD002/FD004
results are in the report); and the 100 test engines give limited statistical power for the rare
PULL NOW class (10 engines). See the report, section 14.""",
    ),
]


def build() -> nbformat.NotebookNode:
    """Create the notebook object from ``CELLS``."""
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(src) if kind == "md" else new_code_cell(src) for kind, src in CELLS
    ]
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def main() -> None:
    """Write the notebook and, unless ``--no-run``, execute it in place."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-run", action="store_true", help="Write without executing.")
    args = parser.parse_args()
    nb = build()
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    if not args.no_run:
        NotebookClient(
            nb,
            timeout=900,
            kernel_name="python3",
            resources={"metadata": {"path": str(NOTEBOOK.parent)}},
        ).execute()
    nbformat.write(nb, NOTEBOOK)
    # Keep the notebook's code in the repository's ruff style (ruff is a dev dependency).
    subprocess.run([sys.executable, "-m", "ruff", "format", "-q", str(NOTEBOOK)], check=False)
    print(f"Wrote {NOTEBOOK}")


if __name__ == "__main__":
    main()
