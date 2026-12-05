"""Engine Inspector tab for AeroGuard Streamlit application.

Renders single-engine diagnostic telemetry, predicted RUL progression curves,
calibrated uncertainty bounds, and local feature attribution (SHAP and occlusion)
as specified in ``docs/SPEC.md`` §14.
"""

from __future__ import annotations

import hashlib
import io
import logging
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from aeroguard.config import (
    ACTION_COLORS,
    DATA_SAMPLE,
    PLAN_THRESHOLD,
    PULL_THRESHOLD,
    RUL_CAP,
    SENSOR_INFO,
    WINDOW,
)
from aeroguard.decision import action_from_rul, decision_quantile
from aeroguard.inference import (
    AeroGuardPredictor,
    ValidationMessages,
    load_demo_fleet,
    validate_upload,
)
from aeroguard.ui import single, theme
from aeroguard.ui.components import action_badge, fmt_interval

logger = logging.getLogger(__name__)

__all__ = ["handle_uploaded_dataframe", "render", "render_sample_downloads"]

_SAMPLE_FILES: tuple[tuple[str, str], ...] = (
    ("sample_healthy_engine.csv", "Healthy engine"),
    ("sample_degrading_engine.csv", "Degrading engine"),
    ("sample_near_failure_engine.csv", "Near failure"),
    ("sample_short_sequence.csv", "Short history"),
    ("sample_fleet_5_engines.csv", "5-engine fleet"),
    ("sample_malformed.csv", "Broken file (rejected)"),
)
_WHAT_IF_SENSORS: tuple[str, ...] = ("sensor_4", "sensor_11", "sensor_12", "sensor_14")
_SENSITIVITY_RATIOS: tuple[int, ...] = (1, 3, 5, 10, 20)


def handle_uploaded_dataframe(
    uploaded: pd.DataFrame | io.BytesIO | io.StringIO | bytes | str | Any,
    max_size_bytes: int = 5 * 1024 * 1024,
) -> tuple[pd.DataFrame | None, ValidationMessages]:
    """Ingest, parse, and validate an uploaded CSV dataset for the application.

    Pure function separating upload processing and error handling from Streamlit
    widget interaction to enable comprehensive headless testing.

    Args:
        uploaded: Uploaded payload. May be a :class:`pandas.DataFrame`, a
            Streamlit ``UploadedFile``, a file-like buffer (:class:`io.BytesIO`,
            :class:`io.StringIO`), raw ``bytes``, or a string.
        max_size_bytes: Maximum allowed payload or memory size in bytes.
            Defaults to 5 MB (5 * 1024 * 1024 bytes).

    Returns:
        Tuple ``(cleaned_df, messages)`` where ``cleaned_df`` is the cleaned
        and validated DataFrame (or ``None`` if validation fails) and ``messages``
        is a :class:`ValidationMessages` instance containing error and warning
        strings.
    """
    if uploaded is None:
        return None, ValidationMessages(["No file or dataset provided for upload."])

    limit_mb = max_size_bytes / (1024 * 1024)

    # 1. Payload size check for files/buffers with a size attribute (e.g. UploadedFile)
    if hasattr(uploaded, "size") and isinstance(uploaded.size, int):
        if uploaded.size > max_size_bytes:
            return None, ValidationMessages(
                [
                    f"Uploaded file exceeds {limit_mb:.1f} MB size limit "
                    f"({uploaded.size / (1024 * 1024):.2f} MB). Please upload a smaller dataset."
                ]
            )
        if uploaded.size == 0:
            return None, ValidationMessages(["Uploaded file is empty (0 bytes)."])

    # 2. Raw bytes or bytearray
    if isinstance(uploaded, (bytes, bytearray)):
        if len(uploaded) > max_size_bytes:
            return None, ValidationMessages(
                [
                    f"Uploaded file exceeds {limit_mb:.1f} MB size limit "
                    f"({len(uploaded) / (1024 * 1024):.2f} MB). Please upload a smaller dataset."
                ]
            )
        if len(uploaded) == 0:
            return None, ValidationMessages(["Uploaded file is empty (0 bytes)."])

    # 3. String payload
    if isinstance(uploaded, str):
        encoded = uploaded.encode("utf-8")
        if len(encoded) > max_size_bytes:
            return None, ValidationMessages(
                [
                    f"Uploaded data exceeds {limit_mb:.1f} MB size limit "
                    f"({len(encoded) / (1024 * 1024):.2f} MB). Please upload a smaller dataset."
                ]
            )
        if not uploaded.strip():
            return None, ValidationMessages(["Uploaded file is empty (0 bytes)."])

    # 4. Stream buffers (BytesIO, StringIO)
    if isinstance(uploaded, (io.BytesIO, io.StringIO)):
        pos = uploaded.tell()
        uploaded.seek(0, io.SEEK_END)
        buf_size = uploaded.tell()
        uploaded.seek(pos)
        if buf_size > max_size_bytes:
            return None, ValidationMessages(
                [
                    f"Uploaded data exceeds {limit_mb:.1f} MB size limit "
                    f"({buf_size / (1024 * 1024):.2f} MB). Please upload a smaller dataset."
                ]
            )
        if buf_size == 0:
            return None, ValidationMessages(["Uploaded file is empty (0 bytes)."])

    # 5. DataFrame memory check
    if isinstance(uploaded, pd.DataFrame):
        raw_df = uploaded
    else:
        if isinstance(uploaded, (bytes, bytearray)):
            f_obj: Any = io.BytesIO(uploaded)
        elif isinstance(uploaded, str):
            f_obj = io.StringIO(uploaded)
        else:
            f_obj = uploaded
            if hasattr(f_obj, "seek"):
                try:
                    f_obj.seek(0)
                except Exception:
                    pass

        try:
            raw_df = pd.read_csv(f_obj)
        except pd.errors.EmptyDataError:
            return None, ValidationMessages(
                ["Uploaded CSV file is empty (0 rows or unparseable content)."]
            )
        except Exception as exc:
            return None, ValidationMessages([f"Failed to parse uploaded CSV: {exc}"])

    # 6. Delimiter heuristic check on raw parsed DataFrame
    if len(raw_df.columns) == 1:
        col0 = str(raw_df.columns[0])
        if any(delim in col0 for delim in (";", "\t", "|")):
            return None, ValidationMessages(
                [
                    f"Wrong delimiter detected: CSV parsed into a single column {col0!r}. "
                    "AeroGuard expects standard comma-delimited CSV."
                ]
            )

    # 7. Check if empty or header-only
    if raw_df.empty:
        if len(raw_df.columns) > 0:
            return None, ValidationMessages(
                ["Uploaded dataset contains only header columns and no data rows."]
            )
        return None, ValidationMessages(["Uploaded dataset is empty (0 rows)."])

    # 8. Delegate to validate_upload
    return validate_upload(raw_df)


def _hash_dataframe(df: pd.DataFrame) -> str:
    """Return a deterministic sha256 hex digest representing DataFrame contents."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values).hexdigest()


@st.cache_data(show_spinner="Loading fleet telemetry...")
def _get_demo_fleet(tag: str, source: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load and cache demonstration fleet raw telemetry and targets."""
    return load_demo_fleet(tag=tag, source=source)


@st.cache_data(show_spinner="Computing engine trajectory predictions...")
def _get_cached_engine_predictions(
    tag: str,
    data_hash: str,
    _predictor: AeroGuardPredictor,
    _df_engine_raw: pd.DataFrame,
) -> pd.DataFrame:
    """Compute and cache full-trajectory quantile predictions for a single engine."""
    return _predictor.predict_engine(_df_engine_raw)


@st.cache_data(show_spinner="Generating attribution explanations...")
def _get_cached_engine_explanation(
    tag: str,
    data_hash: str,
    cycle: int,
    _predictor: AeroGuardPredictor,
    _df_engine_raw: pd.DataFrame,
) -> dict[str, Any]:
    """Compute and cache local SHAP and CNN occlusion explanations for a cycle window."""
    return _predictor.explain_window(_df_engine_raw, cycle=cycle)


def render_sample_downloads(key_prefix: str) -> None:
    """Offer the bundled sample CSV files as downloads (useful on a hosted app).

    Args:
        key_prefix: Prefix keeping widget keys unique between tabs.
    """
    with st.expander("📎 No file handy? Download a sample CSV, then upload it above"):
        columns = st.columns(3)
        for index, (filename, label) in enumerate(_SAMPLE_FILES):
            path = DATA_SAMPLE / filename
            if path.is_file():
                columns[index % 3].download_button(
                    label=label,
                    data=path.read_bytes(),
                    file_name=filename,
                    mime="text/csv",
                    key=f"{key_prefix}_{filename}",
                )
        st.caption(
            "Required columns: engine_id, cycle, setting_1 to setting_3, sensor_1 to "
            "sensor_21. One row per engine per flight, comma separated, with a header."
        )


def _explain_decision(row: pd.Series, R: float) -> None:  # noqa: N803
    """Write out, in plain language, why the current row received its action."""
    action = str(row["action"])
    decision = float(row["decision_rul"])
    tau = decision_quantile(R)
    if action == "PULL NOW":
        band = f"at or below the {PULL_THRESHOLD}-cycle limit for immediate removal"
    elif action == "PLAN SOON":
        band = f"between {PULL_THRESHOLD} and {PLAN_THRESHOLD} cycles, the planning band"
    else:
        band = f"above the {PLAN_THRESHOLD}-cycle planning limit"
    bullets = [
        f"Best single estimate (median): {float(row['q50']):.1f} more flight cycles.",
        f"Likely range (80 % interval): {float(row['lo']):.1f} to {float(row['hi']):.1f} "
        "cycles. It is meant to contain the true value about 8 times in 10.",
        f"Your cost ratio R = {R:g} means a late removal is {R:g} times as costly as an "
        f"early one, so planning uses percentile {tau * 100:.1f} of the prediction.",
        f"That planning value is {decision:.1f} cycles, which is {band}.",
    ]
    if float(row["q50"]) >= RUL_CAP * 0.9:
        bullets.append(
            f"The model was trained with RUL capped at {RUL_CAP}, so values near or above "
            f"{RUL_CAP} simply mean 'healthy', not an exact flight count."
        )
    theme.note(
        "Why this recommendation",
        "",
        bullets=bullets,
        accent=ACTION_COLORS.get(action, "#1F4E79"),
    )


def _render_second_opinion(row: pd.Series, lgbm_rul: float) -> None:
    """Show the LightGBM estimate beside the CNN median for the selected cycle."""
    cnn_rul = float(row["q50"])
    lgbm_action = str(action_from_rul(lgbm_rul))
    st.markdown("#### Second opinion: LightGBM")
    theme.cards(
        [
            (
                "CNN median (neural network)",
                f"{cnn_rul:.1f} cycles",
                "The CNN's range drives the action shown above.",
            ),
            (
                "LightGBM (boosted trees)",
                f"{lgbm_rul:.1f} cycles",
                "A single estimate from 56 summary features. For comparison only.",
            ),
            (
                "Gap between the models",
                f"{abs(lgbm_rul - cnn_rul):.1f} cycles",
                f"LightGBM is {'higher' if lgbm_rul > cnn_rul else 'lower'} than the CNN median.",
            ),
            (
                "Action from LightGBM alone",
                lgbm_action.title(),
                "Same thresholds, with no extra caution from the cost ratio.",
                ACTION_COLORS.get(lgbm_action, "#1F4E79"),
            ),
        ]
    )
    single.agreement_note(row, lgbm_rul)


def _explain_truth(row: pd.Series, truth: pd.DataFrame) -> None:
    """Compare the current prediction with the known ground truth for this cycle."""
    match = truth[truth["cycle"] == row["cycle"]]
    if match.empty:
        return
    true_rul = float(match["rul"].iloc[0])
    true_action = str(action_from_rul(true_rul))
    error = float(row["q50"]) - true_rul
    inside = float(row["lo"]) <= true_rul <= float(row["hi"])
    side = "higher than the truth (optimistic)" if error > 0 else "lower than the truth (cautious)"
    same = str(row["action"]) == true_action
    theme.cards(
        [
            ("True RUL at this cycle", f"{true_rul:.0f} cycles", f"Capped at {RUL_CAP}."),
            ("Median error", f"{error:+.1f} cycles", f"The estimate is {side}."),
            (
                "Inside 80 % interval?",
                "Yes" if inside else "No",
                "About 1 case in 5 is expected to fall outside.",
            ),
            (
                "Action check",
                "Matches truth" if same else "Differs",
                f"With perfect knowledge: {true_action.title()}. Model: "
                f"{str(row['action']).title()}.",
            ),
        ]
    )


def _render_sensitivity(predictor: AeroGuardPredictor, row: pd.DataFrame) -> None:
    """Table of how the action would change under other cost ratios."""
    records = []
    for ratio in _SENSITIVITY_RATIOS:
        decided = predictor.decide(row, ratio).iloc[0]
        records.append(
            {
                "Cost ratio R": ratio,
                "Percentile used": f"{decision_quantile(ratio) * 100:.1f}",
                "Planning value (cycles)": f"{float(decided['decision_rul']):.1f}",
                "Resulting action": str(decided["action"]),
            }
        )
    st.dataframe(pd.DataFrame(records), width="stretch", hide_index=True)


def _render_what_if(
    predictor: AeroGuardPredictor,
    df_engine: pd.DataFrame,
    row: pd.Series,
    R: float,  # noqa: N803
) -> None:
    """Interactive sensor nudging that re-runs the CNN live."""
    st.markdown(
        "Shift sensors across the whole analysis window and the neural network predicts "
        "again, live. Units are training standard deviations (σ); zero leaves the data as is."
    )
    sensors = [s for s in _WHAT_IF_SENSORS if s in predictor.features]
    offsets: dict[str, float] = {}
    for column, name in zip(st.columns(len(sensors)), sensors, strict=True):
        symbol, description, _ = SENSOR_INFO.get(name, (name, "", ""))
        offsets[name] = column.slider(
            f"{symbol} shift (σ)",
            min_value=-3.0,
            max_value=3.0,
            value=0.0,
            step=0.25,
            help=f"{name}: {description}",
            key=f"what_if_{name}",
        )

    try:
        shifted = predictor.what_if(df_engine, int(row["cycle"]), offsets)
        decided = predictor.decide(shifted, R).iloc[0]
    except Exception as exc:
        st.error(f"What-if prediction failed: {exc}")
        return

    theme.cards(
        [
            (
                "Median RUL",
                f"{float(decided['q50']):.1f} cycles",
                f"Change: {float(decided['q50']) - float(row['q50']):+.1f}",
            ),
            (
                "80 % interval",
                fmt_interval(float(decided["lo"]), float(decided["hi"]), unit=""),
                "Cycles remaining.",
            ),
            (
                "Planning value",
                f"{float(decided['decision_rul']):.1f} cycles",
                f"Change: {float(decided['decision_rul']) - float(row['decision_rul']):+.1f}",
            ),
            (
                "Action",
                str(decided["action"]).title(),
                f"Before the change: {str(row['action']).title()}.",
                ACTION_COLORS.get(str(decided["action"]), "#1F4E79"),
            ),
        ]
    )
    st.caption(
        "A sensitivity probe, not a physical simulation: real sensors move together, so "
        "shifting one alone can create combinations the model never saw."
    )


def render(
    predictor: AeroGuardPredictor | None,
    tag: str,
    R: float,  # noqa: N803
) -> None:
    """Render Tab 1: Engine Inspector diagnostic workflow.

    Args:
        predictor: Active :class:`AeroGuardPredictor` instance, or None if load failed.
        tag: Model tag identifier string (e.g. ``"fd001"``).
        R: Asymmetric cost ratio for maintenance policy classification.
    """
    if predictor is None:
        st.warning("No trained predictor available. Select a valid model tag in the sidebar.")
        return

    st.subheader("🔧 Engine Inspector")
    theme.steps(
        [
            ("Choose the data", "NASA test or holdout engines, a CSV, or your own readings."),
            ("Pick engine and cycle", "Move the cycle slider to replay how the engine aged."),
            ("Read the action", "Colour, planning value and the reasons behind the call."),
            ("Dig deeper", "Trend chart, sensor history, drivers and a live what-if test."),
        ]
    )

    source_choice = st.radio(
        "Telemetry Data Source",
        options=[
            "Official test fleet",
            "Holdout run-to-failure engines",
            "Upload CSV",
            "Enter readings (single prediction)",
        ],
        horizontal=True,
        help=(
            "Browse NASA demonstration engines, upload an engine CSV, or type one engine's "
            "latest sensor readings and compare both models."
        ),
    )

    if source_choice == "Enter readings (single prediction)":
        single.render(predictor, R)
        return

    df_raw: pd.DataFrame | None = None
    truth_df: pd.DataFrame | None = None

    if source_choice == "Official test fleet":
        try:
            df_raw, truth_df = _get_demo_fleet(tag, "test")
        except Exception as exc:
            st.error(f"Failed to load official test fleet: {exc}")
            return
    elif source_choice == "Holdout run-to-failure engines":
        try:
            df_raw, truth_df = _get_demo_fleet(tag, "holdout")
        except Exception as exc:
            st.error(f"Failed to load holdout engines: {exc}")
            return
    elif source_choice == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload engine trajectory CSV",
            type=["csv"],
            help=(
                "Upload a CSV with the 26 C-MAPSS columns. "
                "Sample files are located in data/sample/."
            ),
        )
        render_sample_downloads("inspector_sample")
        if uploaded_file is None:
            st.info(
                "Please upload a CSV file to inspect engine telemetry. "
                "Representative sample files are available in `data/sample/`."
            )
            return

        cleaned_df, messages = handle_uploaded_dataframe(uploaded_file)
        for err in messages.errors:
            st.error(err)
        for warn in messages.warnings:
            st.warning(warn)

        if cleaned_df is None:
            return

        range_errors = predictor.check_input_range(cleaned_df)
        if range_errors:
            for err in range_errors:
                st.error(err)
            return

        df_raw = cleaned_df
        st.session_state["last_uploaded_df"] = cleaned_df
        truth_df = None

    if df_raw is None or df_raw.empty:
        st.warning("No engine telemetry available to display.")
        return

    engine_ids = sorted(df_raw["engine_id"].unique())
    if not engine_ids:
        st.warning("No engines found in telemetry dataset.")
        return

    col_eng, col_cyc = st.columns([1, 2])
    with col_eng:
        selected_engine = st.selectbox(
            "Select Engine ID",
            options=engine_ids,
            index=0,
            help="Select an engine to inspect its health trajectory and predictions.",
        )

    df_engine = (
        df_raw[df_raw["engine_id"] == selected_engine].sort_values("cycle").reset_index(drop=True)
    )
    if df_engine.empty:
        st.warning(f"No trajectory data found for engine {selected_engine}.")
        return

    truth_engine: pd.DataFrame | None = None
    if truth_df is not None and not truth_df.empty and "engine_id" in truth_df.columns:
        truth_engine = (
            truth_df[truth_df["engine_id"] == selected_engine]
            .sort_values("cycle")
            .reset_index(drop=True)
        )

    min_cycle = int(df_engine["cycle"].min())
    max_cycle = int(df_engine["cycle"].max())

    with col_cyc:
        if min_cycle == max_cycle:
            selected_cycle = min_cycle
            st.markdown(f"**Inspection Cycle:** {selected_cycle} (only 1 cycle available)")
        else:
            selected_cycle = st.slider(
                "Inspection Cycle (window ends here)",
                min_value=min_cycle,
                max_value=max_cycle,
                value=max_cycle,
                step=1,
                help="Move slider to inspect health and predictions at earlier operating cycles.",
            )

    df_hash = _hash_dataframe(df_engine)
    try:
        preds_df = _get_cached_engine_predictions(tag, df_hash, predictor, df_engine)
    except Exception as exc:
        st.error(f"Prediction failed for engine {selected_engine}: {exc}")
        return

    try:
        decided_df = predictor.decide(preds_df, R)
    except Exception as exc:
        st.error(f"Decision rule failed for engine {selected_engine}: {exc}")
        return

    current_row_series = decided_df[decided_df["cycle"] == selected_cycle]
    if current_row_series.empty:
        current_row = decided_df.iloc[-1]
    else:
        current_row = current_row_series.iloc[0]

    # 1. Action Badge
    badge_html = action_badge(
        action=str(current_row["action"]),
        decision_rul=float(current_row["decision_rul"]),
    )
    st.markdown(badge_html, unsafe_allow_html=True)

    rows_seen = int((df_engine["cycle"] <= selected_cycle).sum())
    if rows_seen < WINDOW:
        st.caption(
            f"⚠️ Only {rows_seen} of {WINDOW} cycles are available here, so the first row "
            "is repeated to fill the window. Treat this estimate with caution."
        )

    # 2. Metric Cards (4 cards per SPEC §14)
    m1, m2, m3, m4 = st.columns([1.0, 1.5, 1.0, 0.85])
    with m1:
        st.metric(
            border=True,
            label="Median RUL (q50)",
            value=f"{float(current_row['q50']):.1f} cycles",
            help="Point prediction from Quantile 1D-CNN (50th percentile).",
        )
    with m2:
        st.metric(
            border=True,
            label="Calibrated 80% Interval",
            value=fmt_interval(float(current_row["lo"]), float(current_row["hi"])),
            help="Conformalised Quantile Regression (CQR) interval aiming at 80 % coverage.",
        )
    with m3:
        st.metric(
            border=True,
            label=f"Decision RUL (R={R:g})",
            value=f"{float(current_row['decision_rul']):.1f} cycles",
            help=f"Asymmetric risk-adjusted RUL evaluated at tau* = 1 / (1 + {R:g}).",
        )
    with m4:
        st.metric(
            border=True,
            label="Current Cycle",
            value=f"Cycle {int(current_row['cycle'])}",
            help="Operating cycle currently selected for inspection.",
        )

    theme.position_bar(
        lo=float(current_row["lo"]),
        median=float(current_row["q50"]),
        hi=float(current_row["hi"]),
        decision=float(current_row["decision_rul"]),
    )
    _explain_decision(current_row, R)

    lgbm_df = predictor.predict_lgbm(df_engine)
    lgbm_now = float(lgbm_df.loc[lgbm_df["cycle"] == current_row["cycle"], "lgbm_rul"].iloc[0])
    _render_second_opinion(current_row, lgbm_now)

    # 3. Plotly RUL Progression Chart
    st.markdown("#### Remaining life over this engine's history")
    fig_rul = go.Figure()

    # Shaded calibrated interval [lo, hi]
    fig_rul.add_trace(
        go.Scatter(
            x=decided_df["cycle"],
            y=decided_df["hi"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig_rul.add_trace(
        go.Scatter(
            x=decided_df["cycle"],
            y=decided_df["lo"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=theme.INTERVAL_FILL,
            name="80% Calibrated Interval",
            hovertemplate="Cycle %{x}: Interval [%{y:.1f}, upper] cycles<extra></extra>",
        )
    )

    # Median RUL line
    fig_rul.add_trace(
        go.Scatter(
            x=decided_df["cycle"],
            y=decided_df["q50"],
            mode="lines",
            line=dict(color=theme.SERIES_MEDIAN, width=2.5),
            name="Median RUL (q50)",
            hovertemplate="Cycle %{x}: Median RUL %{y:.1f} cycles<extra></extra>",
        )
    )

    # Decision RUL line
    fig_rul.add_trace(
        go.Scatter(
            x=decided_df["cycle"],
            y=decided_df["decision_rul"],
            mode="lines",
            line=dict(color=theme.SERIES_DECISION, width=2.0, dash="dash"),
            name=f"Decision RUL (R={R:g})",
            hovertemplate=f"Cycle %{{x}}: Decision RUL %{{y:.1f}} cycles (R={R:g})<extra></extra>",
        )
    )

    fig_rul.add_trace(
        go.Scatter(
            x=lgbm_df["cycle"],
            y=lgbm_df["lgbm_rul"],
            mode="lines",
            line=dict(color=theme.SERIES_LGBM, width=1.6),
            name="LightGBM estimate",
            hovertemplate="Cycle %{x}: LightGBM %{y:.1f} cycles<extra></extra>",
        )
    )

    # Ground truth toggle if truth exists
    has_truth = (
        truth_engine is not None and not truth_engine.empty and "rul" in truth_engine.columns
    )
    show_truth = False
    if has_truth:
        assert truth_engine is not None
        show_truth = st.checkbox("Show ground truth RUL", value=False)
        if show_truth:
            fig_rul.add_trace(
                go.Scatter(
                    x=truth_engine["cycle"],
                    y=truth_engine["rul"],
                    mode="lines",
                    line=dict(color="#111827", width=2.0, dash="dot"),
                    name="Ground Truth RUL",
                    hovertemplate="Cycle %{x}: True RUL %{y:.1f} cycles<extra></extra>",
                )
            )

    # Threshold horizontal lines (PULL_THRESHOLD, PLAN_THRESHOLD)
    fig_rul.add_hline(
        y=PULL_THRESHOLD,
        line_dash="dot",
        line_color=ACTION_COLORS["PULL NOW"],
        line_width=1.5,
        annotation_text=f"PULL NOW threshold ({PULL_THRESHOLD} cycles)",
        annotation_position="bottom right",
    )
    fig_rul.add_hline(
        y=PLAN_THRESHOLD,
        line_dash="dot",
        line_color=ACTION_COLORS["PLAN SOON"],
        line_width=1.5,
        annotation_text=f"PLAN SOON threshold ({PLAN_THRESHOLD} cycles)",
        annotation_position="top right",
    )

    # Vertical line at selected cycle
    fig_rul.add_vline(
        x=selected_cycle,
        line_dash="dash",
        line_color="#374151",
        line_width=1.5,
        annotation_text=f"Selected Cycle {selected_cycle}",
        annotation_position="top left",
    )

    fig_rul.update_layout(
        title=f"Engine {selected_engine} — Predicted RUL Progression & Uncertainty",
        xaxis_title="Flight Cycle",
        yaxis_title="Remaining Useful Life (cycles)",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="x",
        margin=dict(l=55, r=40, t=80, b=40),
    )
    theme.style_figure(fig_rul, height=440)
    st.plotly_chart(fig_rul, width="stretch")
    st.caption(
        "Hover for exact values. A healthy engine sits flat near the top; as wear builds up "
        "the median and its range slide towards the red threshold."
    )
    if show_truth and truth_engine is not None:
        _explain_truth(current_row, truth_engine)

    st.download_button(
        "Download this engine's predictions (CSV)",
        data=decided_df.merge(lgbm_df, on="cycle", how="left").round(3).to_csv(index=False),
        file_name=f"aeroguard_engine_{selected_engine}_R{R:g}.csv",
        mime="text/csv",
        key="engine_predictions_csv",
    )

    with st.expander("⚖️ What would the planner do at a different cost ratio?"):
        _render_sensitivity(predictor, decided_df[decided_df["cycle"] == current_row["cycle"]])
    with st.expander("🧪 What-if simulator: change sensor readings and predict again"):
        _render_what_if(predictor, df_engine, current_row, R)

    # 4. Sensor Telemetry Trends
    st.subheader("Sensor Telemetry Trends")
    default_sensor_names = ["sensor_11", "sensor_4", "sensor_12"]
    available_sensor_names = [s for s in predictor.features if s.startswith("sensor_")]
    initial_defaults = [s for s in default_sensor_names if s in available_sensor_names]

    def _format_sensor_choice(sensor_key: str) -> str:
        """Format a sensor identifier with its physical symbol, description, and unit."""
        sym, desc, unit = SENSOR_INFO.get(sensor_key, (sensor_key, "", ""))
        suffix = f" [{unit}]" if unit else ""
        return f"{sensor_key} ({sym} — {desc}){suffix}" if desc else sensor_key

    selected_sensors = st.multiselect(
        "Select sensor telemetry channels to display (standardised values):",
        options=available_sensor_names,
        default=initial_defaults,
        format_func=_format_sensor_choice,
        help="Display normalised sensor signals alongside the 30-cycle analysis window.",
    )

    if selected_sensors:
        try:
            scaled_df = predictor._preprocess_df(df_engine)
        except Exception as exc:
            logger.warning("Failed to scale sensor dataframe for display: %s", exc)
            scaled_df = df_engine

        titles = []
        for s_col in selected_sensors:
            sym, desc, _ = SENSOR_INFO.get(s_col, (s_col, "", ""))
            titles.append(f"{sym}: {desc}")
        n_rows = len(selected_sensors)
        fig_sensors = make_subplots(
            rows=n_rows,
            cols=1,
            shared_xaxes=True,
            subplot_titles=titles,
            vertical_spacing=min(0.08, 0.4 / n_rows),
        )
        win_start = max(min_cycle, selected_cycle - WINDOW + 1)
        for position, s_col in enumerate(selected_sensors, start=1):
            fig_sensors.add_trace(
                go.Scatter(
                    x=scaled_df["cycle"],
                    y=scaled_df[s_col],
                    mode="lines",
                    name=s_col,
                    line=dict(color=theme.SERIES_MEDIAN, width=1.6),
                    hovertemplate="Cycle %{x}: %{y:.2f} σ<extra></extra>",
                ),
                row=position,
                col=1,
            )
            fig_sensors.add_vrect(
                x0=win_start,
                x1=selected_cycle,
                fillcolor="rgba(100, 116, 139, 0.18)",
                layer="below",
                line_width=0,
                row=position,
                col=1,
            )
        fig_sensors.update_xaxes(title_text="Flight Cycle", row=n_rows, col=1)
        fig_sensors.update_layout(
            title=f"Engine {selected_engine} — Normalised Telemetry History",
            showlegend=False,
            margin=dict(l=55, r=40, t=80, b=40),
        )
        theme.style_figure(fig_sensors, height=max(260, 170 * n_rows))
        st.plotly_chart(fig_sensors, width="stretch")
        st.caption(
            f"Shaded: the analysis window (cycles {win_start} to {selected_cycle}) the "
            "model actually reads. Values are standard deviations from the training mean."
        )
    else:
        st.info("No sensors selected. Use the multiselect above to display sensor telemetry.")

    # 5. Telemetry Attribution & Explanations Panel
    st.subheader("Window Feature Attribution & Explanations")

    try:
        explanation = _get_cached_engine_explanation(
            tag,
            df_hash,
            selected_cycle,
            predictor,
            df_engine,
        )
    except Exception as exc:
        st.error(f"Failed to generate explanations for cycle {selected_cycle}: {exc}")
        return

    # Plain language interpretation sentence
    summary_sentence = explanation.get(
        "summary",
        "Feature attribution computed over the 30-cycle observation window.",
    )
    st.info(f"💡 **Plain-Language Interpretation:** {summary_sentence}")
    theme.note(
        "Two different lenses on the same window",
        "Neither is the physics of failure; both describe how a model reacts to its inputs.",
        bullets=[
            "Left (SHAP) explains the LightGBM companion model, not the CNN.",
            "Right (occlusion) explains the CNN: each sensor is replaced by its training "
            "average and the change in the median is measured.",
            "Negative values mean that sensor's readings are pulling predicted life down.",
        ],
    )

    col_shap, col_occ = st.columns(2)

    with col_shap:
        st.markdown("#### LightGBM Top-5 Feature Attributions (SHAP)")
        shap_top5 = explanation.get("shap_top5", [])
        if shap_top5:
            shap_rows = []
            for item in shap_top5:
                shap_rows.append(
                    {
                        "Symbol": item.get("symbol", ""),
                        "Impact (cycles)": f"{float(item.get('value', 0.0)):+.2f}",
                        "Feature": item.get("feature", ""),
                        "Engine Component": item.get("description", ""),
                    }
                )
            df_shap_table = pd.DataFrame(shap_rows)
            st.dataframe(df_shap_table, width="stretch", hide_index=True)
        else:
            st.caption("No SHAP attributions available.")

    with col_occ:
        st.markdown("#### 1D-CNN Channel Occlusion Sensitivities")
        occlusion_items = explanation.get("occlusion", [])
        if occlusion_items:
            # Sort by absolute shift for clear visualization
            sorted_occ = sorted(
                occlusion_items,
                key=lambda x: abs(float(x.get("value", 0.0))),
                reverse=False,
            )
            y_labels = [
                f"{x.get('symbol', x.get('sensor'))} ({x.get('sensor')})" for x in sorted_occ
            ]
            x_vals = [float(x.get("value", 0.0)) for x in sorted_occ]
            bar_colors = [theme.SERIES_POSITIVE if v > 0 else theme.SERIES_NEGATIVE for v in x_vals]

            fig_occ = go.Figure(
                go.Bar(
                    x=x_vals,
                    y=y_labels,
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{v:+.2f}" for v in x_vals],
                    textposition="auto",
                )
            )
            fig_occ.update_layout(
                title=f"Occlusion Sensitivity @ Cycle {selected_cycle}",
                xaxis_title="Effect on median RUL (cycles)",
                yaxis_title="Sensor Channel",
                template="plotly_white",
                margin=dict(l=40, r=40, t=40, b=40),
            )
            theme.style_figure(fig_occ, height=420)
            st.plotly_chart(fig_occ, width="stretch")
        else:
            st.caption("No occlusion sensitivities available.")
