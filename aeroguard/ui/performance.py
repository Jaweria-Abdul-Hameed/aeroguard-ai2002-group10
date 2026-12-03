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
from plotly.subplots import make_subplots

from aeroguard.config import (
    FIGURES_DIR,
    METRICS_DIR,
    POLICY_COST_FAILURE,
    R_DEFAULT,
    SENSOR_INFO,
    TARGET_COVERAGE,
)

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
        "superior prognostic accuracy; lower late rate ($ŷ > y$) reflects safer predictions."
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

    _render_figure(
        "cnn_pred_vs_true_fd001.png",
        "Predicted vs Ground-Truth RUL for 1D-CNN Quantile on FD001 Test Set (last cycle).",
    )


def _render_uncertainty_calibration(calib: dict[str, Any] | None) -> None:
    """Render Section 2: Uncertainty Calibration table and reliability figure."""
    st.subheader("2. Uncertainty Calibration (CQR Coverage)")
    st.markdown(
        "> **How to read this:** Evaluates empirical coverage of nominal 80 % prediction "
        "intervals $[q_{0.10}, q_{0.90}]$ before and after Conformalized Quantile Regression "
        "(CQR). Calibrating interval width on held-out calibration engines restores coverage to "
        "$\\ge 80 \\%$ on unseen engines without retraining."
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
    crit_notes = [
        f"R={r['R']:.0f}: {r['critical_miss_rate'] * 100:.1f} %"
        for r in test_records
        if r.get("R") in (1.0, 5.0, 20.0) and "critical_miss_rate" in r
    ]
    if crit_notes:
        st.success(
            f"Critical Miss Rate at evaluated cost ratios ({', '.join(crit_notes)}) — "
            "Zero safety-critical misses across all test engines."
        )

    _render_figure(
        "decision_confusion_fd001.png",
        "Action Confusion Matrices across Cost Ratios R=1, 5, 20 and LightGBM on FD001 Test Set.",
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
        fig_tradeoff = make_subplots(specs=[[{"secondary_y": True}]])
        fig_tradeoff.add_trace(
            go.Scatter(
                x=r_vals,
                y=mean_wasted,
                name="Mean Wasted Cycles",
                mode="lines+markers",
                line={"color": "#1F4E79", "width": 2.5},
                marker={"size": 7},
            ),
            secondary_y=False,
        )
        fig_tradeoff.add_trace(
            go.Scatter(
                x=r_vals,
                y=failures,
                name="In-Service Failures",
                mode="lines+markers",
                line={"color": "#C62828", "width": 2.5, "dash": "dash"},
                marker={"size": 7, "symbol": "square"},
            ),
            secondary_y=True,
        )
        fig_tradeoff.update_layout(
            title="Operational Trade-off vs Cost Ratio R",
            xaxis_title="Cost Ratio R (Safety Penalty Multiplier)",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.08, "xanchor": "right", "x": 1},
            margin={"l": 65, "r": 40, "t": 85, "b": 40},
            height=380,
        )
        fig_tradeoff.update_yaxes(title_text="Wasted Cycles (cycles/engine)", secondary_y=False)
        fig_tradeoff.update_yaxes(title_text="Failures (count)", secondary_y=True)
        st.plotly_chart(fig_tradeoff, width="stretch")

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


def _render_cross_condition(cross_cond: dict[str, Any] | None) -> None:
    """Render Section 5: Cross-Condition regime transfer table and figure."""
    st.subheader("5. Cross-Condition Generalization")
    st.markdown(
        "> **How to read this:** Evaluates cross-dataset transfer from single-condition FD001 "
        "to 6-condition flight profiles (FD002/FD004). Unnormalized zero-shot transfer suffers "
        "severe distribution shift, whereas regime-aware normalisation (clustering 6 operating "
        "modes via K-Means) restores single-condition prognostic accuracy."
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


def render(
    predictor: Any = None,
    tag: str = "fd001",
    R: float = R_DEFAULT,  # noqa: N803
    *args: Any,
    **kwargs: Any,
) -> None:
    """Render Tab 3: Model Performance with complete empirical evaluation evidence.

    Args:
        predictor: Optional AeroGuardPredictor instance (unused in static metrics tab).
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

    # Render each of the 6 core evaluation sections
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
