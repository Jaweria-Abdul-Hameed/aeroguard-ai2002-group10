"""About and methodology tab for the AeroGuard Streamlit application.

Renders problem context, end-to-end system architecture and pipeline diagrams,
mathematical derivations for the monotonic 1D-CNN quantile regression and
asymmetric cost-aware decision rule (tau* = 1 / (1 + R)), dataset notes and
known limitations per ``docs/SPEC.md`` §4, project team attribution parsed from
``docs/TEAM.md``, and academic course citation footer per ``docs/SPEC.md`` §14.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from aeroguard.config import (
    FEATURES_14,
    FIGURES_DIR,
    MEDIAN_INDEX,
    PLAN_THRESHOLD,
    POLICY_COST_FAILURE,
    POLICY_COST_WASTED_CYCLE,
    PULL_THRESHOLD,
    QUANTILES,
    R_DEFAULT,
    R_MAX,
    R_MIN,
    ROOT,
    RUL_CAP,
    WINDOW,
)
from aeroguard.ui import theme

logger = logging.getLogger(__name__)

__all__ = ["load_team_info", "render"]

FALLBACK_METADATA: dict[str, str] = {
    "Project": "AeroGuard: Cost-Aware Engine Maintenance Planner",
    "Selected Path": "Path A: Software-Based",
    "Course": "AI2002 Artificial Intelligence, Fall 2026",
    "University": (
        "National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad Campus"
    ),
    "Group ID": "10",
    "Section": "SE-A",
    "Instructor": "Dr. Bilal; Ms. Noor ul Ain",
}

FALLBACK_MEMBERS: list[dict[str, str]] = [
    {
        "#": "1",
        "Name": "Jaweria Abdul Hameed",
        "Roll number": "24i-3025",
        "Primary role": "Data engineering & tabular benchmarks (LightGBM, SHAP)",
    },
    {
        "#": "2",
        "Name": "Mohsin Khan",
        "Roll number": "24i-3135",
        "Primary role": "Deep learning & uncertainty (1D-CNN, calibration, stress tests)",
    },
    {
        "#": "3",
        "Name": "Abdul Rafay Jamil",
        "Roll number": "24i-3177",
        "Primary role": "Streamlit app, report & slides",
    },
]


def load_team_info(team_path: Path | None = None) -> tuple[dict[str, str], pd.DataFrame]:
    """Parse team metadata and member roster from markdown documentation.

    Reads ``docs/TEAM.md`` by default and extracts key-value project metadata
    pairs and the markdown members table into a structured dictionary and
    :class:`pandas.DataFrame`. If the file is missing or unparseable, falls back
    gracefully to static default team information.

    Args:
        team_path: Optional explicit path to ``TEAM.md``. Defaults to
            ``ROOT / "docs" / "TEAM.md"``.

    Returns:
        Tuple ``(metadata_dict, members_df)`` containing project info and roster.
    """
    path = team_path or (ROOT / "docs" / "TEAM.md")
    if not path.is_file():
        logger.warning("Team file not found at %s; returning fallback team info", path)
        return FALLBACK_METADATA.copy(), pd.DataFrame(FALLBACK_MEMBERS)

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        meta: dict[str, str] = {}
        members: list[dict[str, str]] = []
        in_members = False

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("## Members"):
                in_members = True
                continue
            if stripped.startswith("## "):
                in_members = False
                continue
            if not (stripped.startswith("|") and stripped.endswith("|")):
                continue

            cells = [c.strip() for c in stripped.split("|")[1:-1]]
            if not cells or all(c == "-" or set(c) <= {"-", ":"} for c in cells):
                continue

            if in_members:
                if cells[0] == "#" or cells[0].lower() == "name":
                    continue
                if len(cells) >= 4:
                    members.append(
                        {
                            "#": cells[0],
                            "Name": cells[1],
                            "Roll number": cells[2],
                            "Primary role": cells[3],
                        }
                    )
            else:
                if len(cells) >= 2 and cells[0] != "Field":
                    meta[cells[0]] = cells[1]

        if not members:
            logger.warning("No member rows parsed from %s; using fallback", path)
            df_members = pd.DataFrame(FALLBACK_MEMBERS)
        else:
            df_members = pd.DataFrame(members)

        metadata = FALLBACK_METADATA.copy()
        metadata.update(meta)
        return metadata, df_members

    except Exception as exc:
        logger.error("Error parsing team file at %s: %s; using fallback", path, exc)
        return FALLBACK_METADATA.copy(), pd.DataFrame(FALLBACK_MEMBERS)


def _render_problem_and_user() -> None:
    """Render operational context, problem definition, and target user persona."""
    st.subheader("1. Problem Statement & Target Persona")

    col1, col2 = st.columns([1, 1], gap="medium")
    with col1:
        st.markdown(
            "#### The Maintenance Dilemma\n"
            "In commercial aviation turbofan operations, engine maintenance scheduling faces an "
            "inherent **asymmetric economic trade-off**:\n\n"
            f"- **Catastrophic In-Service Failure / Unscheduled Grounding:** Over-estimating "
            "Remaining Useful Life (RUL) risks in-flight shutdown, emergency diversions, "
            f"and critical safety hazards (modelled at a **{int(POLICY_COST_FAILURE)}×** "
            "penalty).\n"
            "- **Premature Engine Removal:** Under-estimating RUL causes healthy engines to be "
            "overhauled prematurely, wasting usable flight cycles "
            f"(modelled at **{int(POLICY_COST_WASTED_CYCLE)}×** per wasted cycle).\n\n"
            "Point-prediction regression models (e.g. standard MSE) minimize symmetric error, "
            "frequently leading to late removals that jeopardize flight safety."
        )

    with col2:
        st.markdown(
            "#### Target Persona & System Objective\n"
            "**Primary Users:**\n"
            "- Airline Fleet Maintenance Planners & Reliability Engineers\n"
            "- Technical Operations Dispatchers & Airworthiness Inspectors\n\n"
            "**AeroGuard Solution:**\n"
            f"AeroGuard processes sliding **{WINDOW}-cycle** multivariate sensor streams, produces "
            "calibrated quantile uncertainty bounds with a Monotonic 1D-CNN and Conformalized "
            "Quantile Regression (CQR), and directly derives cost-optimal maintenance decisions:\n"
            "- 🚨 **PULL NOW:** Immediate overhaul required (RUL ≤ operational threshold)\n"
            "- ⚠️ **PLAN SOON:** Intermediate wear; schedule overhaul at upcoming turn\n"
            "- ✅ **SAFE TO FLY:** Engine healthy; dispatch without restriction"
        )


def _render_system_pipeline() -> None:
    """Render end-to-end system processing architecture and pipeline diagram."""
    st.subheader("2. End-to-End System Pipeline")

    st.markdown(
        "AeroGuard implements a leak-free 10-stage architecture spanning raw telemetry ingestion, "
        "piecewise-linear target capping, standard or regime-aware normalization, sequence "
        "windowing, dual-branch modeling, distribution-free conformal calibration, asymmetric "
        "decision rules, and interactive fleet deployment."
    )

    pipeline_img = FIGURES_DIR / "pipeline_diagram.png"
    if pipeline_img.is_file():
        st.image(
            str(pipeline_img),
            caption=(
                "AeroGuard End-to-End Processing Pipeline & Architecture: Telemetry Ingestion → "
                "Normalization → 1D-CNN & LightGBM → CQR Conformal Calibration → "
                "Cost-Aware Maintenance Decision Engine"
            ),
            width="stretch",
        )
    else:
        st.warning("Pipeline diagram image not found in reports/figures/pipeline_diagram.png.")


def _render_model_explanation() -> None:
    """Render deep learning architecture and monotonic quantile formulation."""
    st.subheader("3. How the Model Works (Quantile 1D-CNN)")

    n_feat = len(FEATURES_14)
    st.markdown(
        f"AeroGuard's core deep learning engine is a **Multi-Head 1D Convolutional Neural Network "
        f"(Quantile 1D-CNN)** operating directly on sliding sequences of length $W = {WINDOW}$ "
        f"across the {n_feat} active sensor channels "
        f"(shape $B \\times {WINDOW} \\times {n_feat}$)."
    )

    col1, col2 = st.columns([1, 1], gap="medium")
    with col1:
        st.markdown(
            "#### Feature Extraction & Temporal Receptive Field\n"
            "- **Three convolution layers** (32, 64 and 128 filters, kernel size 3) capture "
            "short-term trends and couplings between sensors, with one max-pooling step.\n"
            "- **Regularisation:** Batch Normalisation, ReLU activations, Dropout 0.2, weight "
            "decay and early stopping limit over-fitting.\n"
            "- **Global average pooling** collapses the time axis into 128 values, which a dense "
            "layer reduces to a 64-value degradation representation."
        )

    with col2:
        st.markdown(
            "#### Guaranteed Monotonic Quantile Head\n"
            f"The network simultaneously predicts **{len(QUANTILES)} quantiles** "
            f"($\\tau \\in \\{{{', '.join(f'{q:.2f}' for q in QUANTILES)}\\}})$.\n\n"
            "Standard multi-quantile networks suffer from **quantile crossing** (e.g. predicting "
            "a 90th percentile smaller than the median). AeroGuard mathematically guarantees "
            "monotonicity by anchoring predictions at the median $q_{50}$ and using strictly "
            "positive $\\text{softplus}(\\cdot)$ offsets."
        )

    st.markdown("##### Monotonic Offset Formulation")
    st.latex(
        r"q_{50} = m, \quad "
        r"q_{25} = q_{50} - \text{softplus}(\delta_1), \quad "
        r"q_{10} = q_{25} - \text{softplus}(\delta_2), \quad "
        r"q_{05} = q_{10} - \text{softplus}(\delta_3)"
    )
    st.latex(
        r"q_{75} = q_{50} + \text{softplus}(\delta_4), \quad "
        r"q_{90} = q_{75} + \text{softplus}(\delta_5), \quad "
        r"q_{95} = q_{90} + \text{softplus}(\delta_6)"
    )
    st.markdown(
        f"Because $\\text{{softplus}}(x) = \\ln(1 + e^x) > 0$ for all real $x$, "
        f"strict ordering $q_{{{QUANTILES[0]:.2f}}} \\le q_{{{QUANTILES[1]:.2f}}} \\le "
        f"\\dots \\le q_{{{QUANTILES[-1]:.2f}}}$ holds identically for every engine window. "
        f"Predictions are scaled by target cap $RUL_{{cap}} = {RUL_CAP}$."
    )

    st.markdown("##### Multi-Quantile Pinball Loss & Conformal Calibration")
    st.markdown(
        "During training, the 1D-CNN optimizes the composite Pinball (tilted absolute) loss:"
    )
    st.latex(
        r"\mathcal{L}_\tau(y, \hat{y}) = \max\left(\tau(y - \hat{y}), "
        r"(1 - \tau)(\hat{y} - y)\right)"
    )
    st.markdown(
        "To correct interval coverage on unseen engines, **Conformalized Quantile "
        "Regression (CQR)** computes empirical calibration non-conformity scores on held-out "
        "calibration engines. The coverage guarantee assumes new data resembles the "
        "calibration data:"
    )
    st.latex(
        r"E_i = \max(q_{10,i} - y_i, y_i - q_{90,i}), \quad "
        r"s = \text{Quantile}\left(\{E_i\}, \frac{\lceil(n+1)(1 - \alpha)\rceil}{n}\right)"
    )

    cnn_img = FIGURES_DIR / "cnn_architecture.png"
    if cnn_img.is_file():
        with st.expander("🔍 View Detailed 1D-CNN Architecture Diagram", expanded=False):
            st.image(
                str(cnn_img),
                caption="Quantile 1D-CNN Architecture, ConvBlocks & Monotonic Head",
                width="stretch",
            )


def _render_decision_rule() -> None:
    """Render cost-aware decision rule, mathematical derivation, and operational thresholds."""
    st.subheader("4. Cost-Aware Maintenance Decision Rule")

    st.markdown(
        "AeroGuard bridges predictive machine learning and operational aviation decisions "
        "through an asymmetric cost minimization principle."
    )

    col1, col2 = st.columns([1, 1], gap="medium")
    with col1:
        st.markdown(
            "#### Asymmetric Risk Ratio ($R$)\n"
            f"The planner sets the risk parameter **$R \\in [{int(R_MIN)}, {int(R_MAX)}]$** "
            f"(default $R = {R_DEFAULT:.1f}$):"
        )
        st.latex(
            r"R = \frac{C_{\text{over}}}{C_{\text{under}}} = "
            r"\frac{\text{cost of a late removal}}{\text{cost of an early removal}}"
        )
        st.markdown(
            "Minimizing expected linear asymmetric cost "
            r"$\mathbb{E}\left[R \cdot (\hat{y} - y)^+ + (y - \hat{y})^+\right]$ "
            "leads to the first-order optimality condition "
            r"$F(\hat{y}) = P(y \le \hat{y}) = \frac{1}{1 + R} = \tau^*$."
        )

    with col2:
        st.markdown(
            "#### Optimal Decision Quantile ($\\tau^*$)\n"
            "The planner schedules maintenance against the optimal conservative quantile level:"
        )
        st.latex(
            r"\tau^*(R) = \frac{1}{1 + R}, \quad "
            rf"\tau^* \in [{QUANTILES[0]:.2f}, {QUANTILES[MEDIAN_INDEX]:.2f}]"
        )
        st.markdown(
            "- $R = 1 \\implies \\tau^* = 0.50$ (risk-neutral median prediction)\n"
            "- $R = 3 \\implies \\tau^* = 0.25$ (cautious lower quartile)\n"
            "- $R = 9 \\implies \\tau^* = 0.10$ (conservative 10th percentile)\n"
            f"- $R = {int(R_MAX)} \\implies \\tau^* = {QUANTILES[0]:.2f}$ "
            "(ultra-conservative 5th percentile)"
        )

    st.markdown("##### Continuous Decision RUL Interpolation")
    st.markdown(
        "To obtain smooth, continuous decision values across arbitrary $R$, AeroGuard interpolates "
        "along the calibrated lower quantile curve using monotonic piecewise linear interpolation:"
    )
    st.latex(
        r"\text{Decision RUL} = \text{interp}\left(\tau^*, "
        rf"[{QUANTILES[0]:.2f}, {QUANTILES[1]:.2f}, {QUANTILES[2]:.2f}, "
        rf"{QUANTILES[MEDIAN_INDEX]:.2f}], "
        rf"[\tilde{{q}}_{{{QUANTILES[0]:.2f}}}, \tilde{{q}}_{{{QUANTILES[1]:.2f}}}, "
        rf"\tilde{{q}}_{{{QUANTILES[2]:.2f}}}, q_{{50}}]\right)"
    )

    st.markdown("##### Operational Action Thresholds")
    st.markdown(
        "The continuous Decision RUL is mapped into clear operational fleet dispatch actions:"
    )
    st.latex(
        r"\text{Action} = \begin{cases} "
        rf"\textbf{{PULL NOW}} & \text{{if }} \text{{Decision RUL}} \le {PULL_THRESHOLD} "
        r"\text{ cycles} \\ "
        rf"\textbf{{PLAN SOON}} & \text{{if }} {PULL_THRESHOLD} < \text{{Decision RUL}} \le "
        rf"{PLAN_THRESHOLD} \text{{ cycles}} \\ "
        rf"\textbf{{SAFE TO FLY}} & \text{{if }} \text{{Decision RUL}} > {PLAN_THRESHOLD} "
        r"\text{ cycles} "
        r"\end{cases}"
    )

    st.info(
        "💡 **Operational Interpretation:** *Late engine removal is R× as costly as early removal. "
        "AeroGuard plans maintenance with a pessimistic estimate that the true RUL exceeds with "
        "probability ≈ 1 − τ*, where $\\tau^* = 1/(1+R)$.*"
    )

    flow_img = FIGURES_DIR / "decision_flow.png"
    if flow_img.is_file():
        with st.expander("🔍 View Decision Flow Diagram", expanded=False):
            st.image(
                str(flow_img),
                caption=(
                    "AeroGuard Progressive Decision Flow: Quantiles → Conformal Calibration → "
                    "tau*(R) → Decision RUL → Action Badge"
                ),
                width="stretch",
            )


def _render_dataset_and_limitations() -> None:
    """Render C-MAPSS dataset background, features, and technical limitations per SPEC §4."""
    st.subheader("5. NASA C-MAPSS Dataset & Limitations (SPEC §4)")

    col1, col2 = st.columns([1, 1], gap="medium")
    with col1:
        st.markdown(
            "#### Dataset Overview\n"
            "- **Benchmark:** NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) "
            "Turbofan Engine Degradation Dataset (Saxena & Goebel, 2008).\n"
            "- **Subsets:**\n"
            "  - **FD001:** Single sea-level condition, High-Pressure Compressor (HPC) degradation "
            "(100 train / 100 test engines).\n"
            "  - **FD002:** 6 complex flight operating conditions, HPC degradation "
            "(260 train / 259 test engines).\n"
            "  - **FD003:** Single condition, HPC + Fan dual fault modes "
            "(100 train / 100 test engines).\n"
            "  - **FD004:** 6 operating conditions, HPC + Fan dual fault modes "
            "(249 train / 248 test engines).\n"
            "- **Telemetry Channels:** 3 operational settings + 21 sensor channels. In FD001, "
            f"7 invariant channels are dropped, leaving **{len(FEATURES_14)} active degradation "
            "sensors**."
        )

    with col2:
        st.markdown(
            "#### Documented Technical Limitations (SPEC §4)\n"
            "To uphold scientific integrity and academic transparency, examiners should note:\n"
            "1. **Simulated Physics:** Generated by the C-MAPSS simulator; lacks real-world "
            "sensor dropout faults, electrical glitches, and unrecorded maintenance log entries.\n"
            "2. **Sample Size:** Limited fleet sample size (100 training engines in FD001).\n"
            "3. **Unknown Initial Wear:** Engines start with unknown, random initial manufacturing "
            "and wear variations.\n"
            "4. **Truncated Test Trajectories:** Test trajectories are cut off at arbitrary points "
            "prior to failure.\n"
            "5. **Fixed Simulator Failure:** Failure is defined by an arbitrary simulator health "
            "index threshold.\n"
            "6. **Final-Cycle Ground Truth:** True RUL is provided only at the final test cycle; "
            "earlier ground truth is derived.\n"
            "7. **Sequential Window Correlation:** Sliding windows from the same engine exhibit "
            "serial correlation, impacting strict exchangeability in conformal prediction."
        )

    st.warning(
        "⚠️ **Airworthiness Disclaimer:** Decision support prototype evaluated on simulated NASA "
        "C-MAPSS data. Not certified or intended for real-world aircraft airworthiness or flight "
        "dispatch decisions."
    )


def _render_team_and_footer() -> None:
    """Render team members table, course info, references, and version footer."""
    st.subheader("6. Project Team & Academic Credits")

    meta, members_df = load_team_info()

    col1, col2 = st.columns([1, 1], gap="medium")
    with col1:
        st.markdown(
            f"**Course:** {meta.get('Course', FALLBACK_METADATA['Course'])}\n\n"
            f"**Institution:** {meta.get('University', FALLBACK_METADATA['University'])}\n\n"
            f"**Group ID:** {meta.get('Group ID', FALLBACK_METADATA['Group ID'])} · "
            f"**Section:** {meta.get('Section', FALLBACK_METADATA['Section'])}\n\n"
            f"**Instructors:** {meta.get('Instructor', FALLBACK_METADATA['Instructor'])}"
        )

    with col2:
        github_url = meta.get("GitHub repository URL", "TODO")
        app_url = meta.get("Streamlit app URL", "TODO")
        selected_path = meta.get("Selected Path", FALLBACK_METADATA["Selected Path"])
        st.markdown(
            f"**Project:** {meta.get('Project', FALLBACK_METADATA['Project'])}\n\n"
            f"**Selected Path:** {selected_path}\n\n"
            f"**Repository:** `{github_url}`\n\n"
            f"**Live App:** `{app_url}`\n\n"
            "**Academic Term:** Fall 2026 Semester Project"
        )

    st.markdown("#### Team Members & Responsibilities")
    st.dataframe(members_df, width="stretch", hide_index=True)

    st.markdown(
        "#### Academic References (SPEC §17)\n"
        "1. A. Saxena, K. Goebel, D. Simon, N. Eklund, *'Damage propagation modeling for aircraft "
        "engine run-to-failure simulation'*, Int. Conf. on Prognostics and Health Management "
        "(PHM), 2008.\n"
        "2. A. Saxena, K. Goebel, *'Turbofan Engine Degradation Simulation Data Set'*, NASA Ames "
        "Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA, 2008.\n"
        "3. F. O. Heimes, *'Recurrent neural networks for remaining useful life estimation'*, "
        "Int. Conf. on Prognostics and Health Management (PHM), 2008."
    )

    st.divider()
    st.caption(
        "✈️ **AeroGuard v1.0.0** · FAST-NUCES Islamabad AI2002 Artificial Intelligence · "
        "Final Submission December 2026"
    )


def _render_overview() -> None:
    """Plain-language orientation: inputs, processing, outputs and common questions."""
    theme.cards(
        [
            (
                "Input",
                f"{WINDOW} cycles × {len(FEATURES_14)} sensors",
                "Temperatures, pressures, speeds and bleed flows, one row per flight.",
            ),
            (
                "Model",
                "Quantile 1D-CNN",
                "Learns how degradation looks as a pattern over time, not from fixed rules.",
            ),
            (
                "Output",
                f"{len(QUANTILES)} quantiles of RUL",
                "A median estimate and a calibrated 80 % range, in flight cycles.",
            ),
            (
                "Decision",
                "Pull, plan or fly",
                "Chosen from the range using how costly a late removal is.",
            ),
        ]
    )
    theme.steps(
        [
            ("Standardise", "Each sensor is rescaled using training-engine mean and spread."),
            ("Window", f"The latest {WINDOW} cycles are stacked; short histories are padded."),
            ("Predict", "Three convolution layers feed a head that keeps quantiles in order."),
            ("Calibrate", "Held-out engines tell us how much to widen or shift the ranges."),
            ("Decide", "The cost ratio picks a cautious percentile; thresholds give the action."),
        ]
    )


def _render_faq() -> None:
    """Short answers to the questions a reviewer is likely to ask."""
    st.markdown("#### ❓ Frequently asked questions")
    questions = (
        (
            "Why predict a range instead of one number?",
            "Two engines can share a median yet differ a lot in how uncertain it is. The "
            "range lets the planner be cautious when the data is ambiguous.",
        ),
        (
            f"Why is the target capped at {RUL_CAP} cycles?",
            "A healthy engine shows no measurable wear, so its exact remaining life cannot "
            "be read from sensors. The cap tells the model to learn 'healthy' there and "
            "to concentrate on the degrading phase.",
        ),
        (
            "How is data leakage prevented?",
            "Engines, not rows, are split into train, validation and calibration groups. "
            "The scaler is fitted on training engines only, and the official test set is "
            "used only for final evaluation.",
        ),
        (
            "Is the CNN the most accurate model?",
            "No. LightGBM and Ridge have lower test RMSE. The Model Performance tab shows "
            "the figures and why the CNN is still used for the interval-based decision.",
        ),
        (
            "Can this be used on a real aircraft?",
            "No. It is trained on simulated data with one or two fault types and has no "
            "certification. It demonstrates a method for decision support.",
        ),
    )
    for question, answer in questions:
        with st.expander(question):
            st.markdown(answer)


def render(
    predictor: Any = None,
    tag: str = "fd001",
    R: float = R_DEFAULT,  # noqa: N803
    *args: Any,
    **kwargs: Any,
) -> None:
    """Render the How It Works / About tab for examiners and reviewers.

    Presents problem statement, target users, interactive pipeline and architecture
    diagrams, mathematical formulas for the monotonic 1D-CNN and cost-aware decision
    rule, C-MAPSS dataset specifications and limitations, project team attribution,
    and academic course references per ``docs/SPEC.md`` §14.

    Args:
        predictor: Optional loaded :class:`AeroGuardPredictor` instance.
        tag: Active model tag identifier (e.g. ``"fd001"``).
        R: Planner risk parameter ratio in range ``[1.0, 20.0]``.
        *args: Additional positional arguments for API compatibility.
        **kwargs: Additional keyword arguments for API compatibility.
    """
    st.header("ℹ️ How It Works: Methodology & Architecture")
    st.markdown(
        "Comprehensive technical documentation, mathematical foundations, and system "
        "architecture for the AeroGuard cost-aware jet engine maintenance planner."
    )

    _render_overview()
    _render_problem_and_user()
    st.divider()
    _render_system_pipeline()
    st.divider()
    _render_model_explanation()
    st.divider()
    _render_decision_rule()
    st.divider()
    _render_dataset_and_limitations()
    _render_faq()
    st.divider()
    _render_team_and_footer()
