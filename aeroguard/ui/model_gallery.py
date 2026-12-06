"""Model Performance section 9: how each model is built, with every diagram explained.

Covers the quantile 1D-CNN, LightGBM and Ridge models trained on FD001. Static
figures come from ``reports/figures``; the CNN layer table, the LightGBM tree and
the Ridge weights are computed live from the saved model files.
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from plotly.subplots import make_subplots
from torch import nn

from aeroguard.config import (
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PLAN_THRESHOLD,
    PULL_THRESHOLD,
    RUL_CAP,
    SENSOR_INFO,
    WINDOW,
)
from aeroguard.decision import action_from_rul, true_action
from aeroguard.features import window_features
from aeroguard.inference import AeroGuardPredictor, load_demo_fleet
from aeroguard.preprocessing import make_windows
from aeroguard.ui import theme
from aeroguard.utils import load_json

__all__ = [
    "MODEL_CHOICES",
    "cnn_layer_table",
    "confusion_figure",
    "error_heatmaps",
    "figure_note",
    "lgbm_tree_figure",
    "render",
    "test_set_predictions",
]

MODEL_CHOICES: tuple[str, ...] = (
    "1D-CNN (neural network)",
    "LightGBM (machine learning)",
    "Ridge regression (linear baseline)",
)
_STAT_NAMES: dict[str, str] = {"mean": "mean", "std": "spread", "slope": "slope", "last": "last"}
_TREE_DEPTH: int = 3
_ACTIONS: tuple[str, ...] = ("PULL NOW", "PLAN SOON", "SAFE TO FLY")
_MODEL_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("1D-CNN", "cnn_q50", "cnn_action"),
    ("LightGBM", "lgbm", "lgbm_action"),
    ("Ridge", "ridge", "ridge_action"),
)


def figure_note(shows: str, read: str, takeaway: str) -> None:
    """Explain a diagram: what it shows, how to read it and what it tells us."""
    theme.note(
        "What this diagram shows",
        shows,
        bullets=[f"How to read it: {read}", f"What it tells us: {takeaway}"],
    )


def _figure(filename: str, title: str, shows: str, read: str, takeaway: str) -> None:
    st.markdown(f"##### {title}")
    path = FIGURES_DIR / filename
    if path.is_file():
        st.image(str(path), width="stretch")
    else:
        st.info(f"Figure '{filename}' was not found in reports/figures.")
    figure_note(shows, read, takeaway)


def _feature_label(name: str) -> str:
    """Turn ``sensor_11_slope`` into ``Ps30 slope``."""
    sensor, _, stat = name.rpartition("_")
    symbol = SENSOR_INFO.get(sensor, (sensor, "", ""))[0]
    return f"{symbol} {_STAT_NAMES.get(stat, stat)}"


@st.cache_resource(show_spinner=False)
def _load_fd001() -> AeroGuardPredictor:
    return AeroGuardPredictor.from_artifacts("fd001")


@st.cache_resource(show_spinner=False)
def _load_ridge() -> Any:
    return joblib.load(MODELS_DIR / "fd001" / "ridge.joblib")


def _metrics(name: str) -> dict[str, Any]:
    path = METRICS_DIR / name
    return load_json(path) if path.is_file() else {}


def _record(payload: dict[str, Any], model: str, split: str) -> dict[str, Any]:
    return next(
        (r for r in payload.get("records", []) if r["model"] == model and r["split"] == split),
        {},
    )


# ---------------------------------------------------------------------------
# 1D-CNN
# ---------------------------------------------------------------------------


def _describe_layer(layer: nn.Module, is_head: bool) -> tuple[str, str]:
    if is_head:
        return (
            "Output head",
            "Median plus six positive gaps, turned into 7 quantiles that cannot cross.",
        )
    if isinstance(layer, nn.Conv1d):
        k, pad = layer.kernel_size[0], layer.padding[0]
        edge = "same length" if pad else "no padding: 2 steps shorter"
        return (
            "Convolution",
            f"{layer.out_channels} filters, each {k} flights wide ({edge}).",
        )
    if isinstance(layer, nn.BatchNorm1d):
        return "Batch normalisation", "Rescales each channel so training stays stable."
    if isinstance(layer, nn.ReLU):
        return "ReLU", "Keeps positive signals and sets negative ones to zero."
    if isinstance(layer, nn.Dropout):
        return "Dropout", f"Switches off {layer.p:.0%} of values during training only."
    if isinstance(layer, nn.MaxPool1d):
        return "Max pooling", "Keeps the larger of each pair of time steps: halves the length."
    if isinstance(layer, nn.AdaptiveAvgPool1d):
        return "Global average", "Averages each channel over the remaining time steps."
    if isinstance(layer, nn.Flatten):
        return "Flatten", "Turns the result into a plain list of numbers."
    if isinstance(layer, nn.Linear):
        return "Dense layer", f"Combines {layer.in_features} values into {layer.out_features}."
    return type(layer).__name__, ""


def _shape_text(shape: tuple[int, ...]) -> str:
    if len(shape) == 2:
        steps = "step" if shape[1] == 1 else "steps"
        return f"{shape[0]} channels × {shape[1]} {steps}"
    return f"{shape[0]} values"


def cnn_layer_table(model: nn.Module, n_features: int) -> pd.DataFrame:
    """Trace one dummy window through the CNN and list every layer.

    Args:
        model: Loaded :class:`QuantileCNN`.
        n_features: Number of input sensor channels.

    Returns:
        DataFrame with one row per layer: step, layer, what it does, output shape
        and trainable parameters, followed by a total row.
    """
    layers = [*model.backbone.net, model.head]
    shapes: dict[int, tuple[int, ...]] = {}
    hooks = [
        layer.register_forward_hook(
            lambda module, _inp, out: shapes.__setitem__(id(module), tuple(out.shape[1:]))
        )
        for layer in layers
    ]
    try:
        with torch.no_grad():
            model(torch.zeros(1, WINDOW, n_features))
    finally:
        for hook in hooks:
            hook.remove()

    rows = [
        {
            "Step": 0,
            "Layer": "Input window",
            "What it does": f"Last {WINDOW} flights of {n_features} standardised sensors.",
            "Output shape": f"{n_features} channels × {WINDOW} steps",
            "Parameters": 0,
        }
    ]
    for step, layer in enumerate(layers, start=1):
        name, purpose = _describe_layer(layer, layer is model.head)
        rows.append(
            {
                "Step": step,
                "Layer": name,
                "What it does": purpose,
                "Output shape": _shape_text(shapes[id(layer)]),
                "Parameters": int(sum(p.numel() for p in layer.parameters())),
            }
        )
    total = int(sum(p.numel() for p in model.parameters()))
    rows.append(
        {
            "Step": len(layers) + 1,
            "Layer": "Total",
            "What it does": "All weights learned during training.",
            "Output shape": "7 quantiles of RUL",
            "Parameters": total,
        }
    )
    return pd.DataFrame(rows)


def _render_cnn(predictor: AeroGuardPredictor) -> None:
    cnn = _metrics("cnn_fd001.json")
    summary = _metrics("summary.json")
    test = summary.get("cnn_quantile", {}).get("test_last", {})
    theme.steps(
        [
            ("Input", f"{WINDOW} flights × {len(predictor.features)} sensors, standardised."),
            ("3 convolutions", "Find short patterns across neighbouring flights."),
            ("Pool and combine", "Summarise over time into 64 numbers."),
            ("7 quantiles", "Median and ordered gaps give the RUL range."),
        ]
    )
    st.markdown("##### Every layer, traced through the saved model")
    table = cnn_layer_table(predictor.cnn, len(predictor.features))
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=35 * (len(table) + 1) + 3,
        column_config={"What it does": st.column_config.TextColumn(width="large")},
    )
    figure_note(
        "Each row is one layer of the saved network. A dummy window was passed through the "
        "real model and the shape of the data was recorded after every layer.",
        "Read from top to bottom. 'Channels' are learned pattern detectors; 'steps' are "
        "positions along the 30-flight window. Parameters are the weights each layer learned.",
        f"The network has {int(table['Parameters'].iloc[-1]):,} weights, which is small. "
        "Max pooling and the global average shrink 30 time steps to one, so the model "
        "knows which patterns appeared but not exactly when.",
    )
    _figure(
        "cnn_architecture.png",
        "Architecture diagram",
        "The same network as a diagram, with the formula of the output head on the right "
        "and the training settings at the bottom.",
        "Follow the boxes downwards. The right panel shows how the 7 outputs become "
        "quantiles: the median comes straight from the network, and each further quantile "
        "adds or subtracts a softplus value, which is always positive.",
        "Because every gap is positive, q05 < q10 < … < q95 always holds, so the range "
        "never turns inside out. Training minimises the pinball loss over all 7 quantiles.",
    )
    _figure(
        "cnn_training_curves_fd001.png",
        "Training curves (three random seeds)",
        "Pinball loss (the quantile training error, in units of RUL/125) after every "
        "training pass (epoch), for the three random starting points we tried.",
        "Dashed blue is the loss on the 70 training engines; orange is the loss on 15 "
        "validation engines the model never trains on. The green dot marks the epoch that "
        "was kept; training stops 12 epochs later if nothing improves.",
        f"Training loss keeps falling, but validation loss is noisy and stops improving "
        f"after 4 to 11 epochs, so the model starts to overfit early. Seed "
        f"{cnn.get('seed', 7)} reached the lowest validation loss "
        f"({cnn.get('val_loss', 0.0305)} at epoch {cnn.get('best_epoch', 6)}) and was selected.",
    )
    _figure(
        "cnn_mse_training_curves_fd001.png",
        "Training curve of the ablation (same network, ordinary squared error)",
        "The same network trained to output one number with mean squared error instead "
        "of 7 quantiles. It is used only as a comparison.",
        "Same layout as above: dashed is training loss, orange is validation loss.",
        "Validation loss was lowest after the first epoch, so the kept ablation model is "
        "barely trained. Treat its test RMSE (22.19) as a rough reference only.",
    )
    _figure(
        "cnn_pred_vs_true_fd001.png",
        "Predicted vs true remaining life (official test set)",
        "One point per official test engine (100), at its last recorded flight: true "
        "remaining life across, CNN median up, with a bar for the raw 10–90 % range.",
        "Points on the dashed line are perfect. Points above it are optimistic (more life "
        "predicted than is left); below are cautious. A bar that crosses the line "
        "contains the truth.",
        f"RMSE is {test.get('rmse', 17.32):.2f} cycles. The raw range held the truth for 82 "
        "of 100 engines (86 after calibration). Errors are small close to failure and "
        "larger mid-life. The column at 125 is healthy engines, whose true value is capped.",
    )
    _figure(
        "cnn_error_hist_fd001.png",
        "Error distribution (official test set)",
        "How the 100 test errors (prediction minus truth, in cycles) are spread.",
        "Bars right of zero are late, optimistic predictions, the risky kind for "
        "maintenance. Bars left of zero are early, cautious ones.",
        "Errors centre slightly below zero (mean bias about −1.8 cycles) and 44 % are "
        "late. Most lie within about ±25 cycles, with a few near ±40.",
    )
    _figure(
        "cnn_engine_trajectories_fd001.png",
        "Whole-life predictions for four holdout engines",
        "The CNN's prediction at every flight of four engines that were never used for "
        "training, with the raw 10–90 % band.",
        "Black dashed is the true remaining life: flat at 125 while healthy, then "
        "falling to zero. Blue is the median. The dotted lines are the 15-cycle "
        "(pull) and 40-cycle (plan) thresholds.",
        "Near the end of life the median follows the truth closely and crosses the "
        "thresholds at about the right time. Early in life it is noisy and often too low, "
        "for example engine 67 is predicted 60 to 100 while it is still healthy.",
    )
    _figure(
        "quantile_reliability_fd001.png",
        "Reliability of the lower quantiles",
        "For the quantiles the decision rule uses (5, 10, 25 and 50 %), how often the "
        "true remaining life actually fell below them.",
        "A perfect model sits on the dashed diagonal. Below it is cautious; above it is "
        "risky. Blue uses the last window of each test engine, orange every window. "
        "Hollow markers are before calibration, solid after.",
        "On last windows the calibrated quantiles are close to the diagonal (9 % below "
        "the 10 % quantile). Across all windows they are well below it (24 % below the "
        "median instead of 50 %): the CNN is cautious on early, healthy flights.",
    )
    _figure(
        "cnn_permutation_importance_fd001.png",
        "Which sensors the CNN relies on (permutation importance)",
        "How much worse the CNN median gets (RMSE increase in cycles) when one sensor's "
        "values are shuffled, averaged over 3 repeats.",
        "A longer bar means the CNN depends more on that sensor.",
        "T50, the low-pressure turbine outlet temperature, matters most (+6.95 cycles). "
        "Nc, the physical core speed, is hardly used (+0.04).",
    )


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------


def lgbm_tree_figure(booster: Any, tree_index: int, depth: int = _TREE_DEPTH) -> go.Figure:
    """Draw the top levels of one LightGBM tree.

    Args:
        booster: Loaded ``lightgbm.Booster``.
        tree_index: Zero-based index of the tree to draw.
        depth: Number of split levels to show; deeper branches are summarised.

    Returns:
        Plotly figure with boxes for splits and leaves.
    """
    dump = booster.dump_model()
    names = dump["feature_names"]
    root = dump["tree_info"][tree_index]["tree_structure"]
    first = tree_index == 0

    def value_text(value: float) -> str:
        return f"avg {value:.1f}" if first else f"{value:+.2f}"

    nodes: list[tuple[float, int, str, str]] = []
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    labels: list[tuple[float, float, str]] = []

    def visit(node: dict[str, Any], level: int, slot: int) -> float:
        x = (slot + 0.5) / 2**level
        if "leaf_index" in node:
            text = f"Leaf<br>{value_text(node['leaf_value'])}<br>{node['leaf_count']:,} win."
            nodes.append((x, level, text, "leaf"))
        elif level >= depth:
            text = (
                f"… more splits<br>{value_text(node['internal_value'])}<br>"
                f"{node['internal_count']:,} win."
            )
            nodes.append((x, level, text, "more"))
        else:
            feature = _feature_label(names[node["split_feature"]])
            text = (
                f"<b>{feature} ≤ {node['threshold']:.2f}</b><br>"
                f"{value_text(node['internal_value'])} · {node['internal_count']:,} win."
            )
            nodes.append((x, level, text, "split"))
            for side, child, answer in (
                (0, node["left_child"], "yes"),
                (1, node["right_child"], "no"),
            ):
                cx = visit(child, level + 1, 2 * slot + side)
                edge_x.extend([x, cx, None])
                edge_y.extend([-level, -(level + 1), None])
                labels.append(((x + cx) / 2, -(level + 0.5), answer))
        return x

    visit(root, 0, 0)
    fig = go.Figure(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(color="#94a3b8", width=1.5),
            hoverinfo="skip",
        )
    )
    style = {
        "split": ("#eef4fb", theme.SERIES_MEDIAN),
        "leaf": ("#f2effa", theme.SERIES_LGBM),
        "more": ("#f8fafc", "#94a3b8"),
    }
    for x, level, text, kind in nodes:
        fill, border = style[kind]
        fig.add_annotation(
            x=x,
            y=-level,
            text=text,
            showarrow=False,
            font=dict(size=11, color="#0f172a"),
            bgcolor=fill,
            bordercolor=border,
            borderwidth=1.5,
            borderpad=4,
        )
    for x, y, answer in labels:
        fig.add_annotation(
            x=x, y=y, text=answer, showarrow=False, font=dict(size=9, color="#64748b")
        )
    fig.update_layout(
        title=f"LightGBM tree {tree_index + 1} of {len(dump['tree_info'])} (top {depth} levels)",
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(visible=False, range=[-depth - 0.5, 0.5]),
        showlegend=False,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return theme.style_figure(fig, height=540)


def _render_lgbm(predictor: AeroGuardPredictor) -> None:
    lgbm = _metrics("lgbm_fd001.json")
    params = lgbm.get("best_params", {})
    n_trees = predictor.lgbm.num_trees()
    test = _record(lgbm, "lgbm", "test_last")
    theme.steps(
        [
            ("Input", f"The same {WINDOW} flights × {len(predictor.features)} sensors."),
            ("56 summaries", "Mean, spread, slope and last value of each sensor."),
            (f"{n_trees} trees", "Each tree asks a few yes/no questions about them."),
            ("Add up", "Start value plus every tree's small correction = RUL."),
        ]
    )
    figure_note(
        "Gradient boosting builds decision trees one after another. Each new tree is "
        "trained to fix the errors that the trees before it still make.",
        f"The first tree starts from the average remaining life of the training windows. "
        f"Each later tree adds a small correction, scaled by the learning rate "
        f"({params.get('learning_rate', 0.05)}). The prediction is the sum along the path "
        "a window takes through every tree.",
        "Unlike the CNN, LightGBM never sees the raw sequence, only the 56 summaries. "
        "That suits a small dataset like ours, but it cannot learn patterns those "
        "summaries miss.",
    )

    st.markdown("##### A real tree from the saved model")
    tree = st.number_input(
        "Tree to draw",
        min_value=1,
        max_value=n_trees,
        value=1,
        step=1,
        key="gallery_tree",
        help="Tree 1 holds the starting value; later trees hold small corrections.",
    )
    st.plotly_chart(
        lgbm_tree_figure(predictor.lgbm, int(tree) - 1),
        width="stretch",
        key="gallery_tree_chart",
    )
    figure_note(
        "The top three levels of one of the trees inside the saved LightGBM model, read "
        "straight from the model file.",
        "Start at the top box. If the window's value is at or below the threshold, follow "
        "'yes' (left), otherwise 'no' (right). Thresholds are in training standard "
        "deviations; slopes are per flight. 'win.' counts the training windows that "
        "reached the box; '… more splits' boxes continue deeper.",
        "Tree 1 splits first on the average T30 (compressor outlet temperature): a hotter "
        "engine is sent towards lower remaining life. Later trees only nudge the "
        "prediction by fractions of a cycle each.",
    )

    st.markdown("##### Settings chosen on the validation engines")
    grid = pd.DataFrame(lgbm.get("grid", []))
    if not grid.empty:
        best = grid["num_leaves"].eq(params.get("num_leaves")) & grid["min_child_samples"].eq(
            params.get("min_child_samples")
        )
        grid.insert(0, "Selected", np.where(best, "✅", ""))
        st.dataframe(
            grid.rename(
                columns={
                    "num_leaves": "Max leaves per tree",
                    "min_child_samples": "Min windows per leaf",
                    "best_iteration": "Trees kept",
                    "train_rmse": "Train RMSE",
                    "val_rmse": "Validation RMSE",
                    "val_mae": "Validation MAE",
                }
            ),
            hide_index=True,
            width="stretch",
        )
    figure_note(
        "The four combinations of tree size that were tried. Each was trained on the "
        "training engines and scored on the validation engines.",
        "Lower validation RMSE is better. 'Trees kept' is where early stopping ended "
        "training; the row marked ✅ is the saved model.",
        f"Small trees (15 leaves, at least 50 windows per leaf) generalised best. "
        f"Learning rate {params.get('learning_rate', 0.05)}, 80 % of rows and 80 % of "
        f"features per tree. On the official test set it scores RMSE "
        f"{test.get('rmse', 13.30):.2f}, the best of our models.",
    )

    _figure(
        "lgbm_pred_vs_true_fd001.png",
        "Predicted vs true remaining life (official test set)",
        "One point per official test engine (100) at its last flight: true remaining life "
        "across, LightGBM prediction up.",
        "Points on the dashed line are perfect; above it is optimistic, below is cautious.",
        "Points sit closer to the line than the CNN's, especially near failure (RMSE "
        "13.30). There are a few clear misses, such as an engine with 69 cycles left "
        "predicted at about 31.",
    )
    _figure(
        "lgbm_feature_importance_fd001.png",
        "Which features the trees split on (gain)",
        "For the 20 most useful features, how much all splits on that feature reduced "
        "the training error, summed over all trees.",
        "Longer bars helped more. Colours show the summary type: mean, slope or last "
        "value. The numbers are relative; only the order matters.",
        "Window averages of T30, T50 and htBleed do most of the work, followed by the "
        "slope of Ps30. LightGBM relies on how hot the engine runs and on trends.",
    )
    _figure(
        "shap_summary_fd001.png",
        "How each feature moves predictions (SHAP)",
        "Each dot is one window. Its position is how many cycles that feature added to "
        "or removed from that window's prediction. Its colour is the feature's value "
        "(red high, blue low).",
        "Dots left of the centre line lower the predicted remaining life; dots to the "
        "right raise it. Look at where the red and blue dots sit.",
        "A high average T30 (red) lowers remaining life by up to about 15 cycles: a "
        "hotter compressor outlet means more wear. A rising Ps30 also lowers it, while a "
        "rising phi raises it.",
    )
    _figure(
        "shap_sensor_importance_fd001.png",
        "Importance per sensor (SHAP, all four summaries combined)",
        "The average size of each sensor's SHAP effect, with its four summaries added "
        "together, in cycles.",
        "A longer bar means the sensor moves LightGBM's predictions more on average.",
        "T50 (7.48 cycles) and Ps30 (7.08) lead, then T30 and htBleed. W32 matters least. "
        "Section 6 above compares this ranking with the CNN's.",
    )


# ---------------------------------------------------------------------------
# Ridge
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Measuring feature spread on holdout engines...")
def _holdout_features(_predictor: AeroGuardPredictor, tag: str) -> pd.DataFrame:
    frame, _ = load_demo_fleet(tag, "holdout")
    windows, _, _ = make_windows(
        _predictor._preprocess_df(frame),  # noqa: SLF001
        features=_predictor.features,
        window=WINDOW,
        last_only=False,
    )
    return window_features(windows, _predictor.features)


def _ridge_effects(predictor: AeroGuardPredictor, top: int = 12) -> pd.DataFrame:
    ridge = _load_ridge()
    features = _holdout_features(predictor, "fd001")
    columns = list(getattr(ridge, "feature_names_in_", features.columns))
    spread = features[columns].std(ddof=0).to_numpy()
    effect = np.asarray(ridge.coef_, dtype=np.float64) * spread
    table = pd.DataFrame({"feature": columns, "effect": effect})
    table["label"] = table["feature"].map(_feature_label)
    return table.reindex(table["effect"].abs().sort_values(ascending=False).index).head(top)


def _render_ridge(predictor: AeroGuardPredictor) -> None:
    baselines = _metrics("baselines_fd001.json")
    ridge = _load_ridge()
    val, test = _record(baselines, "ridge", "val"), _record(baselines, "ridge", "test_last")
    cnn_rmse = (
        _metrics("summary.json").get("cnn_quantile", {}).get("test_last", {}).get("rmse", 17.32)
    )
    theme.steps(
        [
            ("Input", "The same 56 window summaries LightGBM uses."),
            ("Weights", "Each summary is multiplied by one learned weight."),
            ("Add up", "Weighted sum plus a constant = RUL."),
            ("Penalty", f"alpha = {ridge.alpha:g} keeps the weights small."),
        ]
    )
    theme.cards(
        [
            ("Validation RMSE", f"{val.get('rmse', 16.05):.2f} cycles", "15 validation engines."),
            ("Test RMSE", f"{test.get('rmse', 16.20):.2f} cycles", "100 official test engines."),
            (
                "Learned weights",
                f"{len(ridge.coef_)} + 1",
                "One per summary plus the intercept.",
            ),
        ]
    )
    figure_note(
        "Ridge regression is the simplest learned model here: a straight-line formula. "
        "Its 'ridge' penalty shrinks the weights so correlated sensors do not cancel out.",
        "Because it is one formula, every weight can be read directly. It is our check "
        "that the more complex models earn their place.",
        f"It beats the CNN on test RMSE ({test.get('rmse', 16.20):.2f} vs {cnn_rmse:.2f}) but not "
        "LightGBM, and it gives no range, so it cannot drive the cost-aware decision.",
    )

    st.markdown("##### The strongest weights, in cycles")
    try:
        effects = _ridge_effects(predictor)
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.warning(f"Ridge weights are unavailable: {exc}")
        return
    ordered = effects.iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=ordered["effect"],
            y=ordered["label"],
            orientation="h",
            marker_color=[
                theme.SERIES_POSITIVE if v > 0 else theme.SERIES_NEGATIVE for v in ordered["effect"]
            ],
            text=[f"{v:+.1f}" for v in ordered["effect"]],
            textposition="outside",
            hovertemplate="%{y}: %{x:+.2f} cycles per typical change<extra></extra>",
        )
    )
    span = float(ordered["effect"].abs().max()) * 1.3
    fig.update_layout(
        title="Ridge: effect of a typical change in each summary",
        xaxis=dict(title="Change in predicted remaining life (cycles)", range=[-span, span]),
        margin=dict(l=10, r=20, t=50, b=40),
        showlegend=False,
    )
    st.plotly_chart(theme.style_figure(fig, height=440), width="stretch", key="gallery_ridge")
    figure_note(
        "The 12 summaries with the largest influence in the saved Ridge model. Each "
        "weight is multiplied by how much that summary usually varies across holdout "
        "windows, so bars are comparable.",
        "A blue bar means a higher value raises the predicted remaining life; a red bar "
        "means it lowers it. Length is the change in cycles for a typical change.",
        "Several sensors move together, so Ridge can split one effect into a large "
        "positive and a large negative weight. Read the bars as what this formula does, "
        "not as physics.",
    )

    grid = pd.DataFrame(baselines.get("ridge_grid", []))
    if not grid.empty:
        st.markdown("##### Penalty strength chosen on the validation engines")
        grid.insert(0, "Selected", np.where(grid["alpha"].eq(ridge.alpha), "✅", ""))
        st.dataframe(
            grid.rename(
                columns={
                    "alpha": "alpha (penalty)",
                    "train_rmse": "Train RMSE",
                    "val_rmse": "Validation RMSE",
                    "val_mae": "Validation MAE",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        figure_note(
            "Four penalty strengths tried, from weak (0.1) to strong (100).",
            "Lower validation RMSE is better; the ✅ row is the saved model.",
            "The weakest penalty worked best, so stronger shrinking only removed useful "
            "information.",
        )


# ---------------------------------------------------------------------------
# Confusion matrices and error heatmaps for all three models
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Scoring all three models on the official test engines...")
def test_set_predictions(_predictor: AeroGuardPredictor, R: float) -> pd.DataFrame:  # noqa: N803
    """Predict every official FD001 test engine at its last flight with all three models.

    Args:
        _predictor: FD001 predictor (not hashed by the cache).
        R: Cost ratio used for the CNN's decision rule.

    Returns:
        One row per engine with the true capped RUL and action, each model's
        estimate (``cnn_q50``, ``lgbm``, ``ridge``) and each model's action.
    """
    fleet, truth = load_demo_fleet("fd001", "test")
    windows, _, meta = make_windows(
        _predictor._preprocess_df(fleet),  # noqa: SLF001
        features=_predictor.features,
        window=WINDOW,
        last_only=True,
    )
    features = window_features(windows, _predictor.features)
    ridge = _load_ridge()
    columns = list(getattr(ridge, "feature_names_in_", features.columns))
    out = pd.DataFrame(
        {
            "engine_id": meta["engine_id"].to_numpy(dtype=int),
            "lgbm": np.asarray(_predictor.lgbm.predict(features), dtype=np.float64),
            "ridge": np.asarray(ridge.predict(features[columns]), dtype=np.float64),
        }
    )
    cnn = _predictor.predict_fleet(fleet, R)[["engine_id", "q50", "action"]]
    out = out.merge(cnn.rename(columns={"q50": "cnn_q50", "action": "cnn_action"}), on="engine_id")
    last = truth.sort_values("cycle").groupby("engine_id").tail(1)[["engine_id", "rul"]]
    out = out.merge(last, on="engine_id")
    out["true_action"] = true_action(out["rul"].to_numpy())
    out["lgbm_action"] = action_from_rul(out["lgbm"].to_numpy())
    out["ridge_action"] = action_from_rul(out["ridge"].to_numpy())
    return out.sort_values("engine_id").reset_index(drop=True)


def _action_scores(preds: pd.DataFrame, column: str) -> dict[str, int | float]:
    urgent = preds["true_action"] == "PULL NOW"
    return {
        "accuracy": float((preds[column] == preds["true_action"]).mean()),
        "urgent": int(urgent.sum()),
        "caught": int((urgent & (preds[column] == "PULL NOW")).sum()),
        "missed": int((urgent & (preds[column] == "SAFE TO FLY")).sum()),
    }


def confusion_figure(preds: pd.DataFrame, R: float) -> go.Figure:  # noqa: N803
    """Three confusion matrices (true action by predicted action), one per model."""
    short = ["Pull now", "Plan soon", "Safe to fly"]
    titles = []
    for name, _, column in _MODEL_COLUMNS:
        s = _action_scores(preds, column)
        label = f"{name} (R={R:g})" if name == "1D-CNN" else name
        titles.append(
            f"<b>{label}</b><br>accuracy {s['accuracy']:.0%}<br>urgent caught "
            f"{s['caught']}/{s['urgent']}"
        )
    fig = make_subplots(rows=1, cols=3, subplot_titles=titles, horizontal_spacing=0.07)
    for index, (_, _, column) in enumerate(_MODEL_COLUMNS, start=1):
        counts = pd.crosstab(
            pd.Categorical(preds["true_action"], categories=_ACTIONS),
            pd.Categorical(preds[column], categories=_ACTIONS),
            dropna=False,
        ).to_numpy()
        share = counts / np.clip(counts.sum(axis=1, keepdims=True), 1, None)
        text = [[f"{counts[r, c]}<br>{share[r, c]:.0%}" for c in range(3)] for r in range(3)]
        fig.add_trace(
            go.Heatmap(
                z=share,
                x=short,
                y=short,
                text=text,
                texttemplate="%{text}",
                textfont=dict(size=13),
                colorscale="Blues",
                zmin=0,
                zmax=1,
                xgap=2,
                ygap=2,
                showscale=index == 3,
                colorbar=dict(title="Share<br>of row", tickformat=".0%"),
                hovertemplate="True: %{y}<br>Predicted: %{x}<br>%{text}<extra></extra>",
            ),
            row=1,
            col=index,
        )
        fig.update_xaxes(title_text="Predicted action", row=1, col=index)
    fig.update_yaxes(autorange="reversed")
    fig.update_yaxes(showticklabels=False, row=1, col=2)
    fig.update_yaxes(showticklabels=False, row=1, col=3)
    fig.update_yaxes(title_text="True action", row=1, col=1)
    fig.update_layout(margin=dict(l=10, r=10, t=105, b=40))
    return theme.style_figure(fig, height=430)


def _band_table(preds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    edges = [-1, PULL_THRESHOLD, PLAN_THRESHOLD, 80, RUL_CAP - 1, RUL_CAP]
    labels = [
        f"0 to {PULL_THRESHOLD}",
        f"{PULL_THRESHOLD + 1} to {PLAN_THRESHOLD}",
        f"{PLAN_THRESHOLD + 1} to 80",
        f"81 to {RUL_CAP - 1}",
        f"{RUL_CAP} (healthy)",
    ]
    band = pd.cut(preds["rul"], bins=edges, labels=labels)
    counts = band.value_counts().reindex(labels).fillna(0).astype(int)
    mae, bias = {}, {}
    for name, estimate, _ in _MODEL_COLUMNS:
        error = (preds[estimate] - preds["rul"]).groupby(band, observed=False)
        mae[name] = error.apply(lambda e: e.abs().mean()).reindex(labels)
        bias[name] = error.mean().reindex(labels)
    columns = [f"{label}<br>n={counts[label]}" for label in labels]
    mae_df = pd.DataFrame(mae).T
    bias_df = pd.DataFrame(bias).T
    mae_df.columns = bias_df.columns = columns
    return mae_df, bias_df, columns


def error_heatmaps(preds: pd.DataFrame) -> go.Figure:
    """Mean absolute error and mean signed error by true-RUL band for each model."""
    mae, bias, columns = _band_table(preds)
    span = float(np.nanmax(np.abs(bias.to_numpy()))) or 1.0
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>Average size of the error</b> (cycles)",
            "<b>Average direction of the error</b> (+ optimistic, − cautious)",
        ),
        horizontal_spacing=0.09,
    )
    fig.add_trace(
        go.Heatmap(
            z=mae.to_numpy(),
            x=columns,
            y=list(mae.index),
            text=np.vectorize(lambda v: f"{v:.1f}")(mae.to_numpy()),
            texttemplate="%{text}",
            colorscale="Blues",
            zmin=0,
            xgap=2,
            ygap=2,
            colorbar=dict(title="cycles", x=0.455, len=0.9, thickness=12),
            hovertemplate="%{y}, true RUL %{x}: error %{text} cycles<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Heatmap(
            z=bias.to_numpy(),
            x=columns,
            y=list(bias.index),
            text=np.vectorize(lambda v: f"{v:+.1f}")(bias.to_numpy()),
            texttemplate="%{text}",
            colorscale="RdBu_r",
            zmid=0,
            zmin=-span,
            zmax=span,
            xgap=2,
            ygap=2,
            colorbar=dict(title="cycles", len=0.9, thickness=12),
            hovertemplate="%{y}, true RUL %{x}: bias %{text} cycles<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_yaxes(showticklabels=False, row=1, col=2)
    fig.update_xaxes(title_text="True remaining life band (cycles)")
    fig.update_layout(margin=dict(l=10, r=10, t=60, b=40))
    return theme.style_figure(fig, height=330)


def _render_comparison(predictor: AeroGuardPredictor, R: float) -> None:  # noqa: N803
    st.markdown("#### Confusion matrices and error heatmaps: all three models")
    st.caption(
        "Computed live: every model predicts the 100 official test engines at their last "
        "flight. Change R in the sidebar to see the CNN's matrix move."
    )
    try:
        preds = test_set_predictions(predictor, float(R))
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.warning(f"Test-set comparison is unavailable: {exc}")
        return
    st.plotly_chart(confusion_figure(preds, R), width="stretch", key="gallery_confusion")
    scores = {name: _action_scores(preds, column) for name, _, column in _MODEL_COLUMNS}
    best = max(scores, key=lambda n: scores[n]["accuracy"])
    figure_note(
        "For each model, how its maintenance action compares with the action perfect "
        "knowledge would give, for the 100 test engines. The CNN uses the cautious "
        "cost-aware rule at the sidebar's R; LightGBM and Ridge apply the same thresholds "
        "(15 and 40 cycles) to their single estimate.",
        "Rows are the true action, columns the predicted one; each cell shows the count "
        "and the share of its row. The diagonal is correct. The top-right cell is the "
        "dangerous one: an engine that needed pulling but was called safe to fly.",
        f"Urgent engines caught: CNN {scores['1D-CNN']['caught']}/"
        f"{scores['1D-CNN']['urgent']}, LightGBM {scores['LightGBM']['caught']}/"
        f"{scores['LightGBM']['urgent']}, Ridge {scores['Ridge']['caught']}/"
        f"{scores['Ridge']['urgent']}. Dangerous misses: CNN {scores['1D-CNN']['missed']}, "
        f"LightGBM {scores['LightGBM']['missed']}, Ridge {scores['Ridge']['missed']}. "
        f"{best} has the highest overall accuracy ({scores[best]['accuracy']:.0%})."
        + (
            " The CNN catches more urgent engines because its cost-aware rule pulls earlier, "
            "which costs some accuracy on engines that could have flown longer."
            if scores["1D-CNN"]["caught"]
            > max(scores["LightGBM"]["caught"], scores["Ridge"]["caught"])
            else " At this R the CNN's rule is not cautious enough to catch more urgent "
            "engines than the other two; raise R to see it pull earlier."
        ),
    )
    st.plotly_chart(error_heatmaps(preds), width="stretch", key="gallery_error_heatmap")
    mae, bias, _ = _band_table(preds)
    near, healthy = mae.columns[0], mae.columns[-1]
    ranked = mae[near].sort_values()
    healthy_note = (
        f" All three under-predict the healthy engines at {RUL_CAP} cycles (blue cells on "
        "the right), so they are cautious there."
        if (bias[healthy] < 0).all()
        else ""
    )
    figure_note(
        "Each model's error on the same 100 engines, grouped by how much life the engine "
        "truly had left. Left: average size of the error. Right: average direction.",
        "Darker blue on the left means larger errors. On the right, red cells are "
        "optimistic (more life predicted than is left, the risky direction) and blue "
        "cells are cautious. 'n' is the number of engines in each band.",
        f"Close to failure, where Pull now decisions are made, {ranked.index[0]} errs by "
        f"{ranked.iloc[0]:.1f} cycles on average, {ranked.index[1]} by {ranked.iloc[1]:.1f} "
        f"and {ranked.index[2]} by {ranked.iloc[2]:.1f}. The "
        f"{mae.columns[2].split('<br>')[0]} band is hard for all three "
        f"({mae[mae.columns[2]].min():.1f} to {mae[mae.columns[2]].max():.1f} cycles)."
        + healthy_note,
    )


def render(
    predictor: AeroGuardPredictor | None = None,
    R: float = 5.0,  # noqa: N803
) -> None:
    """Render section 9 of the Model Performance tab.

    Args:
        predictor: Active predictor; FD001 artifacts are loaded if it is another model.
        R: Cost ratio from the sidebar, used for the CNN's confusion matrix.
    """
    st.subheader("9. Inside the Models: How Each One Works, Every Diagram Explained")
    st.markdown(
        "Pick a model to see how it is built and what each of its diagrams shows. "
        "Everything here describes the FD001 models."
    )
    fd001 = predictor if predictor is not None and predictor.tag == "fd001" else _load_fd001()
    choice = st.radio(
        "Choose a model to look inside",
        options=MODEL_CHOICES,
        horizontal=True,
        key="gallery_model",
    )
    if choice == MODEL_CHOICES[0]:
        _render_cnn(fd001)
    elif choice == MODEL_CHOICES[1]:
        _render_lgbm(fd001)
    else:
        _render_ridge(fd001)
    _render_comparison(fd001, R)
