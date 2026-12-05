"""Single prediction form for the Engine Inspector.

The user types one engine's latest sensor readings and both trained models, the
quantile 1D-CNN and LightGBM, predict its remaining useful life side by side.
Both models need the last ``WINDOW`` flights rather than one reading, so the
recent history of a real example engine is shifted to end at the typed values.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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
from aeroguard.inference import AeroGuardPredictor, apply_latest_readings
from aeroguard.ui import theme
from aeroguard.ui.components import action_badge, fmt_interval

__all__ = ["EXAMPLES", "INPUT_GROUPS", "agreement_note", "render"]

EXAMPLES: dict[str, tuple[str, str]] = {
    "healthy": ("Example: healthy engine", "sample_healthy_engine.csv"),
    "wearing": ("Example: wearing engine", "sample_degrading_engine.csv"),
    "near_failure": ("Example: near failure", "sample_near_failure_engine.csv"),
}
INPUT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Temperatures", ("sensor_2", "sensor_3", "sensor_4")),
    ("Pressures and fuel", ("sensor_7", "sensor_11", "sensor_12")),
    ("Shaft speeds", ("sensor_8", "sensor_9", "sensor_13", "sensor_14")),
    ("Bypass and bleed", ("sensor_15", "sensor_17", "sensor_20", "sensor_21")),
)
_STEPS: dict[str, float] = {
    "sensor_15": 0.001,
    "sensor_17": 1.0,
    "sensor_20": 0.01,
    "sensor_21": 0.01,
}
_FORMATS: dict[str, str] = {"sensor_15": "%.4f", "sensor_17": "%.0f", "sensor_21": "%.4f"}
_DEFAULT_EXAMPLE: str = "wearing"


def _key(sensor: str) -> str:
    return f"single_{sensor}"


def _sensors() -> list[str]:
    return [s for _, group in INPUT_GROUPS for s in group]


@st.cache_data(show_spinner=False)
def _load_example(file_name: str) -> pd.DataFrame:
    """Load an example engine's full history from ``data/sample``."""
    return pd.read_csv(DATA_SAMPLE / file_name)


def _set_example(name: str) -> None:
    """Fill the form with the latest readings of an example engine."""
    history = _load_example(EXAMPLES[name][1])
    last = history.sort_values("cycle").iloc[-1]
    for sensor in _sensors():
        st.session_state[_key(sensor)] = float(last[sensor])
    st.session_state["single_example"] = name
    st.session_state.pop("single_result", None)


def _label(sensor: str) -> str:
    symbol, description, unit = SENSOR_INFO[sensor]
    suffix = "" if unit in ("", "–") else f" ({unit})"
    return f"{symbol}: {description}{suffix}"


def agreement_note(row: pd.Series, lgbm_rul: float) -> None:
    """Explain whether the CNN and LightGBM point to the same action band."""
    cnn_action = str(action_from_rul(float(row["q50"])))
    lgbm_action = str(action_from_rul(lgbm_rul))
    if lgbm_action != cnn_action:
        theme.note(
            "The two models disagree",
            f"Their best estimates fall in different bands (CNN: {cnn_action.title()}, "
            f"LightGBM: {lgbm_action.title()}). Ask an engineer to review this engine. "
            "The recommended action is still based on the CNN.",
            accent=ACTION_COLORS["PLAN SOON"],
        )
    elif str(row["action"]) != lgbm_action:
        theme.note(
            "Why the recommended action differs",
            "Both best estimates fall in the same band. The recommended action is different "
            "because the cost ratio makes the planner use a cautious part of the CNN's range.",
        )
    else:
        theme.note(
            "The two models agree",
            f"Both best estimates point to {cnn_action.title()}, and so does the "
            "recommended action.",
            accent=ACTION_COLORS.get(cnn_action, "#1F4E79"),
        )


def _comparison_chart(row: pd.Series, lgbm_rul: float, R: float) -> go.Figure:  # noqa: N803
    """Place both estimates on one remaining-life axis with the action zones behind."""
    lo, hi, median = float(row["lo"]), float(row["hi"]), float(row["q50"])
    decision = float(row["decision_rul"])
    x_max = max(float(RUL_CAP) + 20.0, hi + 10.0, lgbm_rul + 10.0)
    fig = go.Figure()
    for x0, x1, action in (
        (0.0, float(PULL_THRESHOLD), "PULL NOW"),
        (float(PULL_THRESHOLD), float(PLAN_THRESHOLD), "PLAN SOON"),
        (float(PLAN_THRESHOLD), x_max, "SAFE TO FLY"),
    ):
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor=ACTION_COLORS[action],
            opacity=0.13,
            line_width=0,
            annotation_text=action.title(),
            annotation_position="top left",
            annotation_font_size=11,
        )
    cnn, lgbm = "1D-CNN (neural network)", "LightGBM (machine learning)"
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[cnn, cnn],
            mode="lines",
            line=dict(color=theme.SERIES_MEDIAN, width=9),
            opacity=0.35,
            name="CNN 80 % interval",
            hovertemplate=f"80 % interval: {lo:.1f} to {hi:.1f} cycles<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[median],
            y=[cnn],
            mode="markers",
            marker=dict(color=theme.SERIES_MEDIAN, size=14, line=dict(color="#fff", width=2)),
            cliponaxis=False,
            name="CNN median",
            hovertemplate="CNN median: %{x:.1f} cycles<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[decision],
            y=[cnn],
            mode="markers",
            marker=dict(
                color=theme.SERIES_DECISION,
                size=13,
                symbol="diamond",
                line=dict(color="#fff", width=2),
            ),
            cliponaxis=False,
            name=f"Planning value (R={R:g})",
            hovertemplate="Planning value: %{x:.1f} cycles<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lgbm_rul],
            y=[lgbm],
            mode="markers",
            marker=dict(color=theme.SERIES_LGBM, size=14, line=dict(color="#fff", width=2)),
            cliponaxis=False,
            name="LightGBM estimate",
            hovertemplate="LightGBM: %{x:.1f} cycles<extra></extra>",
        )
    )
    fig.update_layout(
        title="Both models on one scale (cycles of remaining life)",
        xaxis=dict(title="Remaining useful life (flight cycles)", range=[-3, x_max]),
        yaxis=dict(categoryorder="array", categoryarray=[lgbm, cnn], title=None, range=[-0.6, 1.9]),
        legend=dict(orientation="h", yanchor="top", y=-0.38, x=0.0),
        margin=dict(l=10, r=20, t=60, b=40),
    )
    return theme.style_figure(fig, height=280)


def _driver_chart(items: list[dict], title: str) -> go.Figure:
    """Horizontal bars of signed contributions, largest at the top."""
    ordered = sorted(items, key=lambda item: abs(float(item["value"])))
    values = [float(item["value"]) for item in ordered]
    labels = [
        f"{item['symbol']} {str(item['feature']).rsplit('_', 1)[-1]}"
        if item.get("feature")
        else str(item["symbol"])
        for item in ordered
    ]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=[
                theme.SERIES_POSITIVE if v > 0 else theme.SERIES_NEGATIVE for v in values
            ],
            text=[f"{v:+.1f}" for v in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:+.2f} cycles<extra></extra>",
        )
    )
    span = max([abs(v) for v in values] + [1.0]) * 1.35
    fig.update_layout(
        title=title,
        xaxis=dict(title="Effect on predicted remaining life (cycles)", range=[-span, span]),
        margin=dict(l=10, r=20, t=50, b=40),
        showlegend=False,
    )
    return theme.style_figure(fig, height=300)


def _render_drivers(predictor: AeroGuardPredictor, window: pd.DataFrame) -> None:
    st.markdown("#### What drives these estimates?")
    try:
        explanation = predictor.explain_window(window)
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.warning(f"Explanations are unavailable for this input: {exc}")
        return
    occlusion = sorted(explanation["occlusion"], key=lambda i: abs(float(i["value"])))[-5:]
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            _driver_chart(list(explanation["shap_top5"]), "LightGBM: top 5 features (SHAP)"),
            width="stretch",
            key="single_shap_chart",
        )
    with right:
        st.plotly_chart(
            _driver_chart(occlusion, "1D-CNN: top 5 sensors (occlusion)"),
            width="stretch",
            key="single_occlusion_chart",
        )
    st.caption(
        "Blue bars push the estimate up (more life left), red bars push it down. LightGBM "
        "scores window summaries (mean, spread, slope, last value); the CNN score is how "
        "much its median moves when one sensor is replaced by its training average. The two "
        "methods measure different things, so their rankings need not match."
    )


def _render_result(
    predictor: AeroGuardPredictor,
    example: str,
    readings: dict[str, float],
    R: float,  # noqa: N803
) -> None:
    history = _load_example(EXAMPLES[example][1])
    try:
        window = apply_latest_readings(history, readings)
    except ValueError as exc:
        st.error(str(exc))
        return
    range_errors = predictor.check_input_range(window)
    if range_errors:
        for err in range_errors:
            st.error(err)
        return

    try:
        row = predictor.decide(predictor.predict_engine(window), R).iloc[-1]
        lgbm_rul = float(predictor.predict_lgbm(window)["lgbm_rul"].iloc[-1])
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return

    st.markdown("### Result")
    st.markdown(
        action_badge(action=str(row["action"]), decision_rul=float(row["decision_rul"])),
        unsafe_allow_html=True,
    )
    tau = decision_quantile(R)
    lgbm_action = str(action_from_rul(lgbm_rul))
    left, right = st.columns(2)
    with left:
        st.markdown("#### Neural network: 1D-CNN")
        theme.cards(
            [
                ("Median estimate", f"{float(row['q50']):.1f} cycles", "Best single guess."),
                (
                    "80 % range",
                    fmt_interval(float(row["lo"]), float(row["hi"])),
                    "Calibrated to hold the truth about 8 times in 10.",
                ),
                (
                    f"Planning value (R={R:g})",
                    f"{float(row['decision_rul']):.1f} cycles",
                    f"Percentile {tau * 100:.1f} of the range; this sets the action.",
                    ACTION_COLORS.get(str(row["action"]), "#1F4E79"),
                ),
            ]
        )
    with right:
        st.markdown("#### Machine learning: LightGBM")
        theme.cards(
            [
                ("Estimate", f"{lgbm_rul:.1f} cycles", "One number from 56 summary features."),
                (
                    "Gap to CNN median",
                    f"{abs(lgbm_rul - float(row['q50'])):.1f} cycles",
                    f"LightGBM is {'higher' if lgbm_rul > float(row['q50']) else 'lower'}.",
                ),
                (
                    "Action from LightGBM alone",
                    lgbm_action.title(),
                    "Same thresholds, no extra caution from the cost ratio.",
                    ACTION_COLORS.get(lgbm_action, "#1F4E79"),
                ),
            ]
        )
    agreement_note(row, lgbm_rul)
    st.plotly_chart(_comparison_chart(row, lgbm_rul, R), width="stretch", key="single_compare")
    if float(row["q50"]) >= RUL_CAP * 0.9 or lgbm_rul >= RUL_CAP * 0.9:
        st.caption(
            f"Both models were trained with remaining life capped at {RUL_CAP}; values near "
            f"{RUL_CAP} mean 'healthy', not an exact count."
        )
    _render_drivers(predictor, window)
    with st.expander(f"See the {WINDOW} flights the models received"):
        st.caption(
            "The example engine's recent history, shifted so its last flight equals your "
            "readings. Only the 14 sensors shown in the form are used by the models."
        )
        st.dataframe(window[["cycle", *_sensors()]].round(4), hide_index=True, width="stretch")


def render(predictor: AeroGuardPredictor, R: float) -> None:  # noqa: N803
    """Render the single prediction form and, once submitted, both models' results.

    Args:
        predictor: Loaded predictor for the active model tag.
        R: Cost ratio from the sidebar.
    """
    if set(_sensors()) != set(predictor.features):
        st.info("Single prediction is not available for this model's sensor set.")
        return
    if "single_example" not in st.session_state:
        _set_example(_DEFAULT_EXAMPLE)

    st.markdown("#### Single prediction: type an engine's latest sensor readings")
    theme.note(
        "How this works",
        f"Both models read the last {WINDOW} flights, not a single reading. Pick an example "
        "engine to supply that recent history, then change any of its latest readings below. "
        "The whole history is shifted so its last flight equals your numbers, keeping the "
        "example's trend and noise. Press Predict to run the neural network and LightGBM.",
    )
    for col, (name, (label, _)) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items(), strict=True):
        col.button(
            label,
            key=f"single_example_{name}",
            on_click=_set_example,
            args=(name,),
            width="stretch",
            type="secondary",
        )
    example = str(st.session_state["single_example"])
    st.caption(f"Recent history from: {EXAMPLES[example][0].removeprefix('Example: ')}.")

    with st.container(border=True):
        for col, (title, sensors) in zip(st.columns(len(INPUT_GROUPS)), INPUT_GROUPS, strict=True):
            with col:
                st.markdown(f"**{title}**")
                for sensor in sensors:
                    st.number_input(
                        _label(sensor),
                        key=_key(sensor),
                        min_value=0.0,
                        step=_STEPS.get(sensor, 0.1),
                        format=_FORMATS.get(sensor, "%.2f"),
                        help=f"Column {sensor} in the C-MAPSS data.",
                    )
        pressed = st.button(
            "Predict remaining life",
            key="single_predict",
            type="primary",
            width="stretch",
        )

    readings = {sensor: float(st.session_state[_key(sensor)]) for sensor in _sensors()}
    if pressed:
        st.session_state["single_result"] = {"example": example, "readings": readings}
    stored = st.session_state.get("single_result")
    if stored is None:
        st.info("Press **Predict remaining life** to see both models' estimates.")
        return
    if stored["readings"] != readings or stored["example"] != example:
        st.warning("The inputs changed since the last prediction. Press Predict to update.")
    _render_result(predictor, stored["example"], stored["readings"], R)
