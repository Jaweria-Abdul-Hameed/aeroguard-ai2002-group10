"""Model Performance tab for the AeroGuard Streamlit application.

Renders empirical benchmark evidence, conformal uncertainty calibration tables,
maintenance decision quality confusion matrices, interactive policy simulation cost curves,
cross-condition regime generalization metrics, and global explainability consensus
per ``docs/SPEC.md`` §14. All numbers are read dynamically from metrics JSON artifacts.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aeroguard.config import (
    DATA_SAMPLE,
    FIGURES_DIR,
    METRICS_DIR,
    PLAN_THRESHOLD,
    POLICY_COST_FAILURE,
    PULL_THRESHOLD,
    R_DEFAULT,
    RUL_CAP,
    SENSOR_INFO,
    TARGET_COVERAGE,
)
from aeroguard.inference import validate_upload
from aeroguard.ui import model_gallery, theme

logger = logging.getLogger(__name__)

__all__ = ["render"]

_MODEL_DISPLAY_NAMES: dict[str, str] = {
    "mean_baseline": "Mean Baseline (M0)",
    "ridge": "Ridge Regression (M1)",
    "lgbm": "LightGBM Regressor (M2)",
    "lgbm_quantile": "LightGBM Quantile (M2b)",
    "cnn_quantile": "1D-CNN Quantile (M3)",
    "cnn_mse": "1D-CNN MSE Ablation (M3-Ablation)",
}


@st.cache_data
def _load_metrics_json(filename: str) -> Any | None:
    """Load and parse a JSON metrics file from METRICS_DIR.

    Args:
        filename: Name of the JSON file within reports/metrics/.

    Returns:
        Parsed JSON object or None if the file is missing or invalid.
    """
    path = METRICS_DIR / filename
    if not path.is_file():
        logger.warning("Metrics file not found: %s", path)
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.error("Error reading metrics file %s: %s", path, exc)
        return None


def _render_figure(filename: str, caption: str) -> None:
    """Render a figure from FIGURES_DIR if it exists, or display a placeholder.

    Args:
        filename: Name of the image file within reports/figures/.
        caption: Descriptive caption displayed beneath the figure.
    """
    fig_path = FIGURES_DIR / filename
    if fig_path.is_file():
        st.image(str(fig_path), caption=caption, width="stretch")
    else:
        st.info(
            f"Figure '{filename}' not found. "
            "Run python -m aeroguard.summarize or the relevant script to generate."
        )


def _render_model_comparison(summary: dict[str, Any] | None) -> None:
    """Render Section 1: Benchmark Model Comparison table and figure."""
    st.subheader("1. Benchmark Model Comparison")
    st.markdown(
        "> **How to read this:** Compares predictive accuracy and interval coverage across all "
        "baseline and neural architectures on the official C-MAPSS test set "
        "(last cycle per engine, $N=100$). Lower RMSE, MAE, and NASA asymmetric score denote "
        "superior prognostic accuracy; lower late rate ($ŷ > y$) reflects safer predictions. "
        "RMSE is the typical size of an error in flights, with big errors counting extra; the "
        "NASA score punishes optimistic (late) errors more than cautious ones."
    )

    if summary is None:
        st.warning(
            "Metrics file 'summary.json' not found. Run python -m aeroguard.summarize "
            "to generate all evaluation artifacts."
        )
        return

    model_order = [
        "mean_baseline",
        "ridge",
        "lgbm",
        "lgbm_quantile",
        "cnn_quantile",
        "cnn_mse",
    ]

    rows: list[dict[str, Any]] = []
    for model_id in model_order:
        model_data = summary.get(model_id, {})
        if not isinstance(model_data, dict):
            continue
        test_data = model_data.get("test_last", {})
        if not test_data:
            continue

        rmse_val = test_data.get("rmse")
        mae_val = test_data.get("mae")
        nasa_val = test_data.get("nasa_score_sum")
        late_val = test_data.get("late_rate")
        cov_val = test_data.get("coverage_calibrated", test_data.get("coverage"))
        width_val = test_data.get("mean_width_calibrated", test_data.get("mean_width"))

        rows.append(
            {
                "Model": _MODEL_DISPLAY_NAMES.get(model_id, model_id),
                "RMSE (cycles)": f"{rmse_val:.2f}" if rmse_val is not None else "—",
                "MAE (cycles)": f"{mae_val:.2f}" if mae_val is not None else "—",
                "NASA Score (sum)": f"{nasa_val:.1f}" if nasa_val is not None else "—",
                "Late Rate": f"{late_val * 100:.1f} %" if late_val is not None else "—",
                "80 % Coverage": f"{cov_val * 100:.1f} %" if cov_val is not None else "—",
                "Mean Width (cycles)": f"{width_val:.2f}" if width_val is not None else "—",
            }
        )

    if rows:
        df_comp = pd.DataFrame(rows)
        st.dataframe(df_comp, width="stretch", hide_index=True)

        bars = [
            (_MODEL_DISPLAY_NAMES.get(m, m), summary[m]["test_last"]["rmse"], m)
            for m in model_order
            if summary.get(m, {}).get("test_last", {}).get("rmse") is not None
        ]
        bars.sort(key=lambda item: item[1], reverse=True)
        fig = go.Figure(
            go.Bar(
                x=[value for _, value, _ in bars],
                y=[name for name, _, _ in bars],
                orientation="h",
                marker_color=[
                    theme.SERIES_MEDIAN if m == "cnn_quantile" else "#94a3b8" for _, _, m in bars
                ],
                text=[f"{value:.2f}" for _, value, _ in bars],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.update_layout(
            title="Test RMSE by model (shorter is better; blue = the app's CNN)",
            xaxis_title="RMSE (cycles)",
            margin={"l": 10, "r": 50, "t": 50, "b": 40},
        )
        st.plotly_chart(theme.style_figure(fig, height=320), width="stretch")

    _render_figure(
        "cnn_pred_vs_true_fd001.png",
        "Predicted vs Ground-Truth RUL for 1D-CNN Quantile on FD001 Test Set (last cycle).",
    )
    model_gallery.figure_note(
        "One point per official test engine (100) at its last flight: true remaining life across, "
        "CNN median up, with a bar for the raw 10 to 90 % range.",
        "Points on the dashed line are perfect; above it is optimistic, below is cautious. A bar "
        "crossing the line contains the truth.",
        "Errors are small close to failure and larger mid-life. Section 9 explains this and the "
        "matching LightGBM chart in more detail.",
    )


def _render_uncertainty_calibration(calib: dict[str, Any] | None) -> None:
    """Render Section 2: Uncertainty Calibration table and reliability figure."""
    st.subheader("2. Uncertainty Calibration (CQR Coverage)")
    st.markdown(
        "> **How to read this:** Evaluates empirical coverage of nominal 80 % prediction "
        "intervals $[q_{0.10}, q_{0.90}]$ before and after Conformalized Quantile Regression "
        "(CQR). Coverage is the share of cases where the truth falls inside the interval. "
        "Calibration adjusts the interval width on held-out engines without retraining; it "
        "holds when new data resembles the calibration data, not under a change of conditions."
    )

    if calib is None:
        st.warning(
            "Metrics file 'calibration_fd001.json' not found. Run python -m aeroguard.summarize"
        )
        return

    cnn_cal = calib.get("cnn_calibration", {})
    s_interval = cnn_cal.get("s_interval")
    target_cov = cnn_cal.get("target_coverage", TARGET_COVERAGE)
    n_calib = cnn_cal.get("n_calib")
    if s_interval is not None:
        st.caption(
            f"CQR interval correction parameter: $s = {s_interval:.4f}$ cycles "
            f"(fitted on {n_calib if n_calib is not None else 'held-out'} calibration windows "
            f"for nominal {target_cov * 100:.0f} % coverage)."
        )

    records = calib.get("records", [])
    rows: list[dict[str, Any]] = []
    for rec in records:
        cov = rec.get("coverage")
        width = rec.get("mean_width")
        rmse = rec.get("rmse")
        rows.append(
            {
                "Model": _MODEL_DISPLAY_NAMES.get(rec.get("model", ""), rec.get("model", "")),
                "Split": rec.get("split", ""),
                "Variant": str(rec.get("variant", "")).capitalize(),
                "Coverage": f"{cov * 100:.1f} %" if cov is not None else "—",
                "Mean Width (cycles)": f"{width:.2f}" if width is not None else "—",
                "RMSE (cycles)": f"{rmse:.2f}" if rmse is not None else "—",
            }
        )

    if rows:
        df_cal = pd.DataFrame(rows)
        st.dataframe(df_cal, width="stretch", hide_index=True)

    _render_figure(
        "calibration_coverage_fd001.png",
        "Empirical Coverage vs Nominal Confidence Level for Raw vs Calibrated Models.",
    )
    model_gallery.figure_note(
        "The share of cases whose true remaining life fell inside the 80 % range, before (grey) "
        "and after (blue) calibration, for the CNN and the LightGBM quantile models. Left: last "
        "window of each test engine (100). Right: all 13,096 test windows.",
        "The red dashed line is the 80 % target. Bars above it mean the range is wide enough; "
        "below it means the range is too narrow.",
        "Calibration lifts every bar above the target: the CNN from 0.82 to 0.86 and LightGBM from"
        " 0.73 to 0.86 on last windows. LightGBM's raw range was clearly too narrow (0.62 over all"
        " windows).",
    )


def _render_decision_quality(decision: dict[str, Any] | None) -> None:
    """Render Section 3: Decision Quality metrics, critical-miss rate, and confusion matrix."""
    st.subheader("3. Maintenance Decision Quality")
    st.markdown(
        "> **How to read this:** Evaluates maintenance classification accuracy across PULL NOW, "
        "PLAN SOON, and SAFE TO FLY. A critical miss occurs when an engine requiring immediate "
        "pull ($RUL \\le 15$) is mistakenly classified as SAFE TO FLY; as risk ratio $R$ "
        "increases, the policy queries lower quantiles to drive critical misses to zero."
    )

    if decision is None:
        st.warning(
            "Metrics file 'decision_fd001.json' not found. Run python -m aeroguard.summarize"
        )
        return

    records = decision.get("records", [])
    test_records = [r for r in records if r.get("split") == "test_last"]

    rows: list[dict[str, Any]] = []
    for rec in test_records:
        r_val = rec.get("R")
        tau_val = rec.get("tau")
        acc_val = rec.get("accuracy")
        f1_val = rec.get("macro_f1")
        recall_val = rec.get("pull_now_recall")
        crit_val = rec.get("critical_miss_rate")
        late_val = rec.get("late_rate")

        model_name = _MODEL_DISPLAY_NAMES.get(rec.get("model", ""), rec.get("model", ""))
        policy_label = f"{model_name} (R={r_val:.1f})" if r_val is not None else model_name

        rows.append(
            {
                "Policy / Model": policy_label,
                "Cost Ratio R": f"{r_val:.1f}" if r_val is not None else "—",
                "Decision Quantile τ": f"{tau_val:.4f}" if tau_val is not None else "—",
                "Accuracy": f"{acc_val * 100:.1f} %" if acc_val is not None else "—",
                "Macro F1": f"{f1_val:.4f}" if f1_val is not None else "—",
                "PULL NOW Recall": f"{recall_val * 100:.1f} %" if recall_val is not None else "—",
                "Critical Miss Rate": f"{crit_val * 100:.2f} %" if crit_val is not None else "—",
                "Late Rate": f"{late_val * 100:.1f} %" if late_val is not None else "—",
            }
        )

    if rows:
        df_dec = pd.DataFrame(rows)
        st.dataframe(df_dec, width="stretch", hide_index=True)

    # Highlight critical miss rate at evaluated cost ratios
    evaluated = [
        r
        for r in test_records
        if r.get("model") == "cnn_quantile"
        and r.get("R") in (1.0, 5.0, 20.0)
        and r.get("critical_miss_rate") is not None
    ]
    if evaluated:
        notes = ", ".join(
            f"R={r['R']:.0f}: {r['critical_miss_rate'] * 100:.1f} %" for r in evaluated
        )
        message = f"Critical Miss Rate of the CNN at evaluated cost ratios ({notes})."
        if all(r["critical_miss_rate"] == 0 for r in evaluated):
            st.success(f"{message} No urgent test engine was called safe.")
        else:
            st.warning(f"{message} Some urgent engines were called safe.")

    _render_figure(
        "decision_confusion_fd001.png",
        "Action confusion matrices at cost ratios R=1, 5 and 20 on the FD001 holdout engines.",
    )
    model_gallery.figure_note(
        "For every window of the 30 holdout engines (6,224), the action AeroGuard chose (columns) "
        "against the action perfect knowledge would choose (rows), at R = 1, 5 and 20.",
        "The diagonal is correct. The top-right cell is the dangerous one: an engine that needed "
        "pulling but was called safe. Darker means a larger share of that row.",
        "There are no dangerous misses at any R. Raising R pulls engines earlier: urgent engines "
        "caught rise from 86.5 % to 99.8 % and 100 %, while overall accuracy falls from 92.6 % to "
        "89.0 % and 77.9 % because more engines are pulled early.",
    )


def _render_policy_simulation(policy: dict[str, Any] | None) -> None:
    """Render Section 4: Policy simulation interactive Plotly charts and cost curve."""
    st.subheader("4. Policy Simulation & Cost Optimization")
    st.markdown(
        "> **How to read this:** Lifecycle operational simulation across run-to-failure "
        "holdout engines. Higher risk ratio $R$ schedules maintenance earlier, sacrificing "
        "usable remaining cycles to eliminate in-service failures. Total cost is minimized "
        "where the joint cost curve reaches its minimum."
    )

    if policy is None:
        st.warning("Metrics file 'policy_fd001.json' not found. Run python -m aeroguard.summarize")
        return

    sensitivity_costs = policy.get("sensitivity_failure_costs", [50.0, POLICY_COST_FAILURE, 500.0])
    default_cfail = float(policy.get("default_cost_failure", POLICY_COST_FAILURE))
    default_idx = (
        sensitivity_costs.index(default_cfail) if default_cfail in sensitivity_costs else 0
    )

    selected_cfail = st.selectbox(
        "Select In-Service Failure Cost Penalty (C_fail):",
        options=sensitivity_costs,
        index=default_idx,
        help="Simulated cost multiplier charged per catastrophic in-service engine failure.",
    )

    by_r = policy.get("by_r", {})
    if not by_r:
        st.info("No policy records found in policy_fd001.json.")
        return

    r_keys = sorted(by_r.keys(), key=lambda x: float(x))
    r_vals = [float(k) for k in r_keys]
    failures = [by_r[k].get("failures", 0) for k in r_keys]
    mean_wasted = [by_r[k].get("mean_wasted_cycles", 0.0) for k in r_keys]
    n_engines = policy.get("n_holdout_engines") or len(by_r[r_keys[0]].get("pull_cycles", {})) or 1

    costs_per_engine = [
        (
            by_r[k].get("total_wasted_cycles", mean_wasted[idx] * n_engines)
            + selected_cfail * failures[idx]
        )
        / n_engines
        for idx, k in enumerate(r_keys)
    ]

    col_tradeoff, col_cost = st.columns(2)

    with col_tradeoff:
        fig_tradeoff = go.Figure(
            go.Scatter(
                x=r_vals,
                y=mean_wasted,
                name="Mean Wasted Cycles",
                mode="lines+markers",
                line={"color": theme.SERIES_MEDIAN, "width": 2},
                marker={"size": 8},
            )
        )
        fig_tradeoff.update_layout(
            title="Engine life thrown away vs cost ratio R",
            xaxis_title="Cost Ratio R (Safety Penalty Multiplier)",
            yaxis_title="Wasted Cycles (cycles/engine)",
            margin={"l": 65, "r": 20, "t": 60, "b": 40},
        )
        st.plotly_chart(theme.style_figure(fig_tradeoff), width="stretch")
        st.caption(
            "In-service failures across the tested R values: "
            f"minimum {min(failures)}, maximum {max(failures)}."
        )

    with col_cost:
        fig_cost = go.Figure()
        fig_cost.add_trace(
            go.Scatter(
                x=r_vals,
                y=costs_per_engine,
                name=f"1D-CNN Policy (C_fail={selected_cfail:.0f})",
                mode="lines+markers",
                line={"color": "#0D47A1", "width": 3},
                marker={"size": 8},
            )
        )

        # Benchmark comparisons from JSON
        comparators = policy.get("comparators", {})
        if "oracle" in comparators:
            oracle_cost = comparators["oracle"].get("cost_per_engine")
            if oracle_cost is not None:
                fig_cost.add_hline(
                    y=oracle_cost,
                    line_dash="dot",
                    line_color="#2E7D32",
                    annotation_text=f"Oracle ({oracle_cost:.1f})",
                    annotation_position="bottom right",
                )
        if "lgbm_point" in comparators:
            lgbm_cost = comparators["lgbm_point"].get("cost_per_engine")
            if lgbm_cost is not None:
                fig_cost.add_hline(
                    y=lgbm_cost,
                    line_dash="dash",
                    line_color="#E65100",
                    annotation_text=f"LightGBM ({lgbm_cost:.1f})",
                    annotation_position="top right",
                )

        fig_cost.update_layout(
            title=f"Total Cost Curve per Engine (C_fail = {selected_cfail:.0f})",
            xaxis_title="Cost Ratio R",
            yaxis_title="Total Cost (units / engine)",
            margin={"l": 65, "r": 40, "t": 75, "b": 40},
            height=380,
        )
        st.plotly_chart(fig_cost, width="stretch")

    # Summary table
    summary_rows: list[dict[str, Any]] = []
    if "oracle" in comparators:
        orc = comparators["oracle"]
        summary_rows.append(
            {
                "Policy Strategy": "Oracle (Perfect Knowledge)",
                "Cost Ratio R": "—",
                "Failures": orc.get("failures", 0),
                "Mean Wasted Cycles": f"{orc.get('mean_wasted_cycles', 0.0):.2f}",
                f"Cost per Engine (C_fail={selected_cfail:.0f})": (
                    f"{orc.get('cost_per_engine', 0.0):.2f}"
                ),
            }
        )
    if "lgbm_point" in comparators:
        lgb = comparators["lgbm_point"]
        summary_rows.append(
            {
                "Policy Strategy": "LightGBM Point Baseline",
                "Cost Ratio R": "—",
                "Failures": lgb.get("failures", 0),
                "Mean Wasted Cycles": f"{lgb.get('mean_wasted_cycles', 0.0):.2f}",
                f"Cost per Engine (C_fail={selected_cfail:.0f})": (
                    f"{lgb.get('cost_per_engine', 0.0):.2f}"
                ),
            }
        )
    for r_k in ["1", "5", "20"]:
        if r_k in by_r:
            item = by_r[r_k]
            f_k = item.get("failures", 0)
            w_k = item.get("mean_wasted_cycles", 0.0)
            c_k = (
                item.get("total_wasted_cycles", w_k * n_engines) + selected_cfail * f_k
            ) / n_engines
            summary_rows.append(
                {
                    "Policy Strategy": f"1D-CNN Quantile (R={r_k})",
                    "Cost Ratio R": r_k,
                    "Failures": f_k,
                    "Mean Wasted Cycles": f"{w_k:.2f}",
                    f"Cost per Engine (C_fail={selected_cfail:.0f})": f"{c_k:.2f}",
                }
            )

    if summary_rows:
        df_pol = pd.DataFrame(summary_rows)
        st.dataframe(df_pol, width="stretch", hide_index=True)

    if max(failures) == 0:
        theme.note(
            "How to interpret this honestly",
            "No policy in this simulation has an in-service failure at any R, so raising R "
            "only adds wasted life and the lowest simulated cost is at the smallest R. The "
            "protection a higher R buys shows up in the test-set late rate (section 3), not "
            "in this holdout simulation.",
        )


def _render_cross_condition(cross_cond: dict[str, Any] | None) -> None:
    """Render Section 5: Cross-Condition regime transfer table and figure."""
    st.subheader("5. Cross-Condition Generalization")
    st.markdown(
        "> **How to read this:** Evaluates cross-dataset transfer from single-condition FD001 "
        "to 6-condition flight profiles (FD002/FD004). Unnormalized zero-shot transfer suffers "
        "severe distribution shift, whereas regime-aware normalisation (clustering 6 operating "
        "modes via K-Means) recovers most of that loss on FD002. FD004 stays harder because "
        "it also contains a fault type never seen in training."
    )

    if cross_cond is None:
        st.warning(
            "Metrics file 'cross_condition.json' not found. Run python -m aeroguard.summarize"
        )
        return

    records = cross_cond.get("records", [])
    rows: list[dict[str, Any]] = []
    for rec in records:
        rmse_val = rec.get("rmse")
        mae_val = rec.get("mae")
        cov_val = rec.get("coverage")
        late_val = rec.get("late_rate")
        track_label = (
            "Regime-Aware Normalisation"
            if rec.get("track") == "regime_aware"
            else "Zero-Shot Direct Transfer"
        )

        rows.append(
            {
                "Dataset": rec.get("subset", ""),
                "Model": _MODEL_DISPLAY_NAMES.get(rec.get("model", ""), rec.get("model", "")),
                "Transfer Strategy": track_label,
                "RMSE (cycles)": f"{rmse_val:.2f}" if rmse_val is not None else "—",
                "MAE (cycles)": f"{mae_val:.2f}" if mae_val is not None else "—",
                "80 % Coverage": f"{cov_val * 100:.1f} %" if cov_val is not None else "—",
                "Late Rate": f"{late_val * 100:.1f} %" if late_val is not None else "—",
            }
        )

    if rows:
        df_cc = pd.DataFrame(rows)
        st.dataframe(df_cc, width="stretch", hide_index=True)

    _render_figure(
        "cross_condition_comparison.png",
        "Cross-Condition Transfer Performance: Zero-Shot vs Regime-Aware Normalisation.",
    )
    model_gallery.figure_note(
        "Error (RMSE) on FD002 and FD004, which fly in six different conditions. Hatched bars use "
        "the FD001 models unchanged; solid bars use models with normalisation per flight "
        "condition. The left chart has a log scale, the right a normal one.",
        "Shorter bars are better. Compare hatched and solid bars of the same colour.",
        "Used unchanged, the CNN fails completely (RMSE about 7,563). Normalising per condition "
        "brings FD002 down to 16.96 (LightGBM 14.23). FD004 adds a fault type never seen in "
        "training and the CNN drops to 38.66 (LightGBM 22.32).",
    )


def _render_explainability(explain: dict[str, Any] | None) -> None:
    """Render Section 6: Model Explainability, Spearman rho, and sensor ranking table."""
    st.subheader("6. Model Explainability & Sensor Consensus")
    st.markdown(
        "> **How to read this:** Compares global feature attributions between 1D-CNN permutation "
        "importance (performance drop when shuffling sensor channels) and LightGBM Tree SHAP "
        "values. Spearman rank correlation assesses agreement between deep and gradient-boosted "
        "feature rankings."
    )

    if explain is None:
        st.warning("Metrics file 'explain_fd001.json' not found. Run python -m aeroguard.summarize")
        return

    spearman_rho = explain.get("spearman_rho")
    spearman_p = explain.get("spearman_p")

    col_rho, col_p = st.columns(2)
    with col_rho:
        st.metric(
            "Spearman Rank Correlation (ρ)",
            f"{spearman_rho:.4f}" if spearman_rho is not None else "—",
            help="Spearman correlation between CNN permutation importance and LightGBM SHAP.",
        )
    with col_p:
        st.metric(
            "Statistical Significance (p-value)",
            f"{spearman_p:.4f}" if spearman_p is not None else "—",
            help="Two-sided p-value for the Spearman rank correlation hypothesis test.",
        )

    top5_cnn = explain.get("top5_cnn", [])
    top5_lgbm = explain.get("top5_lgbm", [])

    if top5_cnn and top5_lgbm and top5_cnn[0] == top5_lgbm[0]:
        consensus_sensor = top5_cnn[0]
        code, desc, unit = SENSOR_INFO.get(consensus_sensor, (consensus_sensor, "", ""))
        st.info(
            f"Consensus Rank 1 degradation indicator across both models: "
            f"**{consensus_sensor}** ({code} — {desc})."
        )

    rank_rows: list[dict[str, Any]] = []
    max_k = max(len(top5_cnn), len(top5_lgbm))
    for rank in range(max_k):
        cnn_sensor = top5_cnn[rank] if rank < len(top5_cnn) else "—"
        lgbm_sensor = top5_lgbm[rank] if rank < len(top5_lgbm) else "—"

        cnn_code, cnn_desc, _ = SENSOR_INFO.get(cnn_sensor, (cnn_sensor, "", ""))
        lgbm_code, lgbm_desc, _ = SENSOR_INFO.get(lgbm_sensor, (lgbm_sensor, "", ""))

        rank_rows.append(
            {
                "Rank": f"#{rank + 1}",
                "1D-CNN Permutation Sensor": (
                    f"{cnn_sensor} ({cnn_code})" if cnn_sensor != "—" else "—"
                ),
                "1D-CNN Description": cnn_desc,
                "LightGBM SHAP Sensor": (
                    f"{lgbm_sensor} ({lgbm_code})" if lgbm_sensor != "—" else "—"
                ),
                "LightGBM Description": lgbm_desc,
            }
        )

    if rank_rows:
        df_rank = pd.DataFrame(rank_rows)
        st.dataframe(df_rank, width="stretch", hide_index=True)

    _render_figure(
        "importance_comparison_fd001.png",
        "Consensus Feature Importance: 1D-CNN Permutation Importance vs LightGBM SHAP.",
    )
    model_gallery.figure_note(
        "The 14 sensors ranked by importance: LightGBM on the left (SHAP), the CNN on the right "
        "(permutation).",
        "Longer bars matter more to that model. Compare the order of the two lists.",
        "Both put T50 first, but after that the orders differ (Spearman rho = 0.09, p = 0.76): the"
        " two models use the sensors differently.",
    )


def _render_headlines(summary: dict[str, Any] | None, decision: dict[str, Any] | None) -> None:
    """Show the main findings, strengths and weaknesses, before the detail."""
    if not summary or not decision:
        return
    cnn = summary.get("cnn_quantile", {}).get("test_last", {})
    lgbm = summary.get("lgbm", {}).get("test_last", {})
    ridge = summary.get("ridge", {}).get("test_last", {})
    mean = summary.get("mean_baseline", {}).get("test_last", {})
    r5 = next(
        (
            r
            for r in decision.get("records", [])
            if r.get("split") == "test_last"
            and r.get("model") == "cnn_quantile"
            and r.get("R") == R_DEFAULT
        ),
        None,
    )
    if not (cnn and lgbm and ridge and mean and r5):
        return
    theme.cards(
        [
            (
                "CNN test error (RMSE)",
                f"{cnn['rmse']:.2f} cycles",
                f"Guessing the average would give {mean['rmse']:.2f}.",
            ),
            (
                "Calibrated 80 % coverage",
                f"{cnn['coverage_calibrated'] * 100:.0f} %",
                f"Mean interval width {cnn['mean_width_calibrated']:.1f} cycles.",
            ),
            (
                f"Urgent engines caught (R={R_DEFAULT:g})",
                f"{r5['pull_now_recall'] * 100:.0f} %",
                f"{r5['n_true_pull_now']} test engines truly needed pulling.",
            ),
            (
                "Overall action accuracy",
                f"{r5['accuracy'] * 100:.0f} %",
                f"At R={R_DEFAULT:g}, three possible actions.",
            ),
        ]
    )
    theme.note(
        "The honest headline",
        f"On single-number accuracy the CNN is not the best model here: LightGBM reaches "
        f"{lgbm['rmse']:.2f} and Ridge regression {ridge['rmse']:.2f} cycles, against "
        f"{cnn['rmse']:.2f} for the CNN. The CNN is used because it predicts a whole range "
        "of quantiles with one network, errs on the optimistic side less often "
        f"({cnn['late_rate'] * 100:.0f} % vs {lgbm['late_rate'] * 100:.0f} % of test engines "
        "for LightGBM) and drives the cost-aware decision rule.",
    )


def _render_error_analysis() -> None:
    """Section 7: where the CNN is wrong, from the saved test-set predictions."""
    st.subheader("7. Error Analysis (where the CNN goes wrong)")
    st.markdown(
        "> **How to read this:** Each dot is one official test engine at its last cycle. "
        "On the dashed line the prediction is exact; above it the model is optimistic "
        "(more dangerous), below it the model is cautious."
    )
    path = METRICS_DIR / "cnn_test_predictions_fd001.csv"
    if not path.is_file():
        st.warning("File 'cnn_test_predictions_fd001.csv' not found.")
        return
    preds = pd.read_csv(path)
    preds["error"] = preds["q50"] - preds["y"]
    limit = float(max(preds["y"].max(), preds["q50"].max())) + 8.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, limit],
            y=[0, limit],
            mode="lines",
            line={"color": "#94a3b8", "dash": "dash", "width": 1.5},
            name="Exact",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=preds["y"],
            y=preds["q50"],
            mode="markers",
            marker={"size": 8, "color": theme.SERIES_MEDIAN, "line": {"width": 1, "color": "#fff"}},
            customdata=preds[["engine_id", "error"]],
            hovertemplate=(
                "Engine %{customdata[0]}<br>true %{x:.0f}, predicted %{y:.1f}"
                "<br>error %{customdata[1]:+.1f}<extra></extra>"
            ),
            name="Test engines",
        )
    )
    fig.update_layout(
        title="Predicted vs true Remaining Useful Life",
        xaxis_title="True RUL (cycles, capped)",
        yaxis_title="Predicted median RUL (cycles)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "right", "x": 1},
    )
    st.plotly_chart(theme.style_figure(fig, height=440), width="stretch")

    edges = [-1, PULL_THRESHOLD, PLAN_THRESHOLD, 80, RUL_CAP - 1, RUL_CAP]
    labels = [
        f"0 to {PULL_THRESHOLD}",
        f"{PULL_THRESHOLD + 1} to {PLAN_THRESHOLD}",
        f"{PLAN_THRESHOLD + 1} to 80",
        f"81 to {RUL_CAP - 1}",
        f"{RUL_CAP} (capped)",
    ]
    preds["band"] = pd.cut(preds["y"], bins=edges, labels=labels)
    by_band = preds.groupby("band", observed=True)["error"].agg(
        engines="size",
        mae=lambda e: e.abs().mean(),
        bias="mean",
    )
    st.markdown("**Error by how close the engine really is to failure**")
    st.dataframe(
        pd.DataFrame(
            {
                "True RUL band": by_band.index.astype(str),
                "Engines": by_band["engines"].to_numpy(),
                "Mean absolute error": by_band["mae"].round(1).to_numpy(),
                "Average bias (+ = optimistic)": by_band["bias"].round(1).to_numpy(),
            }
        ),
        width="stretch",
        hide_index=True,
    )

    worst = preds.reindex(preds["error"].abs().sort_values(ascending=False).index).head(5)
    st.markdown("**Five largest misses**")
    st.dataframe(
        pd.DataFrame(
            {
                "Test engine": worst["engine_id"].astype(int).to_numpy(),
                "True RUL": worst["y"].round(0).to_numpy(),
                "Predicted median": worst["q50"].round(1).to_numpy(),
                "Error": worst["error"].round(1).to_numpy(),
            }
        ),
        width="stretch",
        hide_index=True,
    )
    theme.note(
        "What the pattern says",
        "The model is most accurate where it matters most.",
        bullets=[
            "Close to failure the sensor signature is strong and errors are smallest.",
            "In mid life wear is faint, errors grow and the estimate leans optimistic.",
            "Very healthy engines are under-estimated, which is the safe direction.",
        ],
    )


def _reliability_cases() -> list[tuple[str, pd.DataFrame, bool]]:
    """Build (description, input table, should be accepted) cases from a sample file."""
    base = pd.read_csv(DATA_SAMPLE / "sample_degrading_engine.csv")
    sensors = [c for c in base.columns if c.startswith("sensor_")]
    zeros = base.copy()
    zeros[sensors] = 0.0
    infinite = base.astype({"sensor_4": float})
    infinite.loc[infinite.index[-1], "sensor_4"] = float("inf")
    blank = base.astype({"sensor_4": float})
    blank.loc[blank.index[-1], "sensor_4"] = float("nan")
    text = base.astype({"sensor_4": object})
    text.loc[text.index[-1], "sensor_4"] = "hot"
    repeated = pd.concat([base, base.tail(1)], ignore_index=True)
    return [
        ("A normal engine", base, True),
        ("Only 5 cycles of history", base.head(5), True),
        ("A required sensor column removed", base.drop(columns="sensor_11"), False),
        ("One blank reading", blank, False),
        ("Text in a numeric column", text, False),
        ("An infinite reading", infinite, False),
        ("A repeated cycle number", repeated, False),
        ("Header row only", base.head(0), False),
        ("All sensors reading zero", zeros, False),
        ("One sensor in the wrong units", base.assign(sensor_4=base["sensor_4"] * 10), False),
    ]


def _render_reliability_checks(predictor: Any) -> None:
    """Section 8: run valid and invalid inputs through the real pipeline on demand."""
    st.subheader("8. Live Reliability Checks")
    st.markdown(
        "Press the button to push valid, boundary and deliberately broken inputs through "
        "the same validation and model code the upload page uses. Results are computed "
        "now, not stored."
    )
    if predictor is None:
        st.info("Load a model to run the checks.")
        return
    if not st.button("Run reliability checks", type="primary", key="run_reliability"):
        return

    results = []
    for description, frame, should_accept in _reliability_cases():
        cleaned, messages = validate_upload(frame)
        reasons = list(messages.errors)
        if cleaned is not None:
            reasons = list(predictor.check_input_range(cleaned))
        accepted = cleaned is not None and not reasons
        outcome = "Accepted" if accepted else "Rejected"
        detail = reasons[0] if reasons else ""
        if accepted:
            first = predictor.predict_fleet_quantiles(cleaned)
            second = predictor.predict_fleet_quantiles(cleaned)
            same = first.equals(second)
            detail = (
                f"Median {first['q50'].iloc[0]:.1f} cycles; repeat run "
                f"{'identical' if same else 'DIFFERENT'}."
            )
        results.append(
            {
                "Test case": description,
                "Expected": "Accepted" if should_accept else "Rejected",
                "Got": outcome,
                "Pass": "✅" if accepted == should_accept else "❌",
                "Detail": detail,
            }
        )

    table = pd.DataFrame(results)
    passed = int((table["Pass"] == "✅").sum())
    (st.success if passed == len(table) else st.error)(
        f"{passed} of {len(table)} checks behaved as expected."
    )
    st.dataframe(table, width="stretch", hide_index=True)


def render(
    predictor: Any = None,
    tag: str = "fd001",
    R: float = R_DEFAULT,  # noqa: N803
    *args: Any,
    **kwargs: Any,
) -> None:
    """Render Tab 3: Model Performance with complete empirical evaluation evidence.

    Args:
        predictor: Optional AeroGuardPredictor, used by the live reliability checks.
        tag: Active model tag identifier (e.g. ``"fd001"``).
        R: Active maintenance cost ratio parameter from sidebar slider.
        *args: Extra positional arguments for interface compatibility.
        **kwargs: Extra keyword arguments for interface compatibility.
    """
    st.markdown("### 📊 Model Performance & Empirical Evaluation Evidence")
    st.markdown(
        "Complete offline verification evidence across benchmark baselines, conformal "
        "uncertainty calibration, maintenance decision classification, lifecycle policy "
        "simulation, multi-condition regime transfer, and sensor explainability."
    )

    # Load metrics artifacts
    summary = _load_metrics_json("summary.json")
    calib = _load_metrics_json(f"calibration_{tag}.json") or _load_metrics_json(
        "calibration_fd001.json"
    )
    decision = _load_metrics_json(f"decision_{tag}.json") or _load_metrics_json(
        "decision_fd001.json"
    )
    policy = _load_metrics_json(f"policy_{tag}.json") or _load_metrics_json("policy_fd001.json")
    cross_cond = _load_metrics_json("cross_condition.json")
    explain = _load_metrics_json(f"explain_{tag}.json") or _load_metrics_json("explain_fd001.json")

    _render_headlines(summary, decision)

    # Render each of the core evaluation sections
    _render_model_comparison(summary)
    st.divider()

    _render_uncertainty_calibration(calib)
    st.divider()

    _render_decision_quality(decision)
    st.divider()

    _render_policy_simulation(policy)
    st.divider()

    _render_cross_condition(cross_cond)
    st.divider()

    _render_explainability(explain)
    st.divider()

    _render_error_analysis()
    st.divider()

    _render_reliability_checks(predictor)
    st.divider()

    model_gallery.render(predictor, R)
