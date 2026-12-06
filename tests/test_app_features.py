"""Tests for the input range guard, the what-if probe and the newer app features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from aeroguard.config import DATA_SAMPLE, METRICS_DIR, ROOT
from aeroguard.inference import (
    AeroGuardPredictor,
    apply_latest_readings,
    load_demo_fleet,
    validate_upload,
)
from aeroguard.utils import load_json

SENSORS = [f"sensor_{i}" for i in range(1, 22)]


@pytest.fixture(scope="module")
def predictor() -> AeroGuardPredictor:
    return AeroGuardPredictor.from_artifacts("fd001")


@pytest.fixture()
def engine() -> pd.DataFrame:
    return pd.read_csv(DATA_SAMPLE / "sample_degrading_engine.csv")


def test_range_guard_accepts_every_valid_sample(predictor: AeroGuardPredictor) -> None:
    for name in ("healthy", "degrading", "near_failure"):
        frame = pd.read_csv(DATA_SAMPLE / f"sample_{name}_engine.csv")
        assert predictor.check_input_range(frame) == []


def test_range_guard_rejects_zeroed_sensors(
    predictor: AeroGuardPredictor, engine: pd.DataFrame
) -> None:
    engine[SENSORS] = 0.0
    errors = predictor.check_input_range(engine).errors
    assert len(errors) == 1
    assert "out of range" in errors[0]


def test_range_guard_rejects_a_single_wrong_unit_sensor(
    predictor: AeroGuardPredictor, engine: pd.DataFrame
) -> None:
    engine["sensor_4"] *= 10
    assert "sensor_4" in predictor.check_input_range(engine)[0]


def test_validate_upload_rejects_infinite_values(engine: pd.DataFrame) -> None:
    engine = engine.astype({"sensor_4": float})
    engine.loc[engine.index[-1], "sensor_4"] = np.inf
    cleaned, messages = validate_upload(engine)
    assert cleaned is None
    assert "sensor_4" in messages.errors[0]


def test_validate_upload_warns_about_cycle_gaps(engine: pd.DataFrame) -> None:
    cleaned, messages = validate_upload(engine.drop(index=[10, 11]))
    assert cleaned is not None
    assert any("gaps" in warning for warning in messages.warnings)


def test_what_if_zero_shift_matches_prediction(
    predictor: AeroGuardPredictor, engine: pd.DataFrame
) -> None:
    last = int(engine["cycle"].max())
    base = predictor.predict_engine(engine).tail(1)
    same = predictor.what_if(engine, last, {"sensor_4": 0.0})
    assert same["q50"].iloc[0] == pytest.approx(base["q50"].iloc[0], abs=1e-4)


def test_what_if_shift_changes_prediction_and_leaves_input_alone(
    predictor: AeroGuardPredictor, engine: pd.DataFrame
) -> None:
    original = engine.copy()
    last = int(engine["cycle"].max())
    hotter = predictor.what_if(engine, last, {"sensor_4": 2.0})
    base = predictor.what_if(engine, last, {})
    assert hotter["q50"].iloc[0] != pytest.approx(base["q50"].iloc[0], abs=1e-3)
    pd.testing.assert_frame_equal(engine, original)


def test_what_if_rejects_unknown_sensor(
    predictor: AeroGuardPredictor, engine: pd.DataFrame
) -> None:
    with pytest.raises(ValueError, match="sensor_1"):
        predictor.what_if(engine, 50, {"sensor_1": 1.0})


def test_app_blocks_out_of_range_upload() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
    at.radio[0].set_value("Upload CSV").run()
    frame = pd.read_csv(DATA_SAMPLE / "sample_degrading_engine.csv")
    frame[SENSORS] = 0.0
    at.file_uploader[0].upload("zeros.csv", frame.to_csv(index=False).encode()).run()
    assert not at.exception
    assert any("out of range" in error.value for error in at.error)
    assert not any("Decision RUL:" in m.value for m in at.markdown)


def test_app_reliability_button_and_range_chart() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
    at.button(key="run_reliability").click().run()
    assert not at.exception
    table = next(df.value for df in at.dataframe if "Test case" in df.value.columns)
    assert len(table) == 10
    assert (table["Pass"] == "✅").all(), table.to_string()

    view = next(r for r in at.radio if r.label == "Fleet Visualization Mode")
    view.set_value("Uncertainty Ranges").run()
    assert not at.exception


def test_predict_lgbm_reproduces_saved_test_metric(predictor: AeroGuardPredictor) -> None:
    """The app's LightGBM path must preprocess exactly as training and evaluation did."""
    fleet, truth = load_demo_fleet("fd001", "test")
    errors = []
    for engine_id, group in fleet.groupby("engine_id"):
        pred = predictor.predict_lgbm(group)["lgbm_rul"].iloc[-1]
        actual = truth.loc[truth["engine_id"] == engine_id, "rul"].iloc[-1]
        errors.append(pred - actual)
    saved = load_json(METRICS_DIR / "lgbm_fd001.json")["records"]
    expected = next(r["rmse"] for r in saved if r["model"] == "lgbm" and r["split"] == "test_last")
    assert np.sqrt(np.mean(np.square(errors))) == pytest.approx(expected, abs=0.01)


def test_app_shows_both_models() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
    assert not at.exception
    assert any("Second opinion: LightGBM" in m.value for m in at.markdown)


SINGLE = "Enter readings (single prediction)"


def test_apply_latest_readings_shifts_history(engine: pd.DataFrame) -> None:
    original = engine.copy()
    out = apply_latest_readings(engine, {"sensor_4": 1500.0})
    assert len(out) == 30
    assert out["sensor_4"].iloc[-1] == pytest.approx(1500.0)
    tail = engine.sort_values("cycle").tail(30)["sensor_4"].to_numpy()
    assert np.allclose(np.diff(out["sensor_4"].to_numpy()), np.diff(tail))
    assert (out["sensor_11"].to_numpy() == engine.tail(30)["sensor_11"].to_numpy()).all()
    pd.testing.assert_frame_equal(engine, original)


def test_apply_latest_readings_rejects_bad_input(engine: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Unknown"):
        apply_latest_readings(engine, {"cycle": 3.0})
    with pytest.raises(ValueError, match="finite"):
        apply_latest_readings(engine, {"sensor_4": float("nan")})


def test_single_prediction_shows_both_models() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
    at.radio[0].set_value(SINGLE).run()
    assert not at.exception
    at.button(key="single_predict").click().run()
    assert not at.exception
    texts = [m.value for m in at.markdown]
    assert any("Decision RUL:" in t for t in texts)
    assert any("Neural network: 1D-CNN" in t for t in texts)
    assert any("Machine learning: LightGBM" in t for t in texts)

    at.button(key="single_example_near_failure").click().run()
    at.button(key="single_predict").click().run()
    assert any("PULL NOW" in m.value for m in at.markdown)


def test_single_prediction_rejects_impossible_reading() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
    at.radio[0].set_value(SINGLE).run()
    at.number_input(key="single_sensor_4").set_value(0.0).run()
    at.button(key="single_predict").click().run()
    assert not at.exception
    assert any("out of range" in e.value for e in at.error)
    assert not any("Decision RUL:" in m.value for m in at.markdown)


def test_cnn_layer_table_matches_saved_model(predictor: AeroGuardPredictor) -> None:
    from aeroguard.ui.model_gallery import cnn_layer_table

    table = cnn_layer_table(predictor.cnn, len(predictor.features))
    assert table["Parameters"].iloc[-1] == sum(p.numel() for p in predictor.cnn.parameters())
    assert table["Parameters"].iloc[1:-1].sum() == table["Parameters"].iloc[-1]
    assert table["Output shape"].iloc[-2] == "7 values"


def test_lgbm_tree_figure_draws_first_tree(predictor: AeroGuardPredictor) -> None:
    from aeroguard.ui.model_gallery import lgbm_tree_figure

    fig = lgbm_tree_figure(predictor.lgbm, 0)
    texts = [a.text for a in fig.layout.annotations]
    assert any("T30 mean" in t for t in texts)
    assert sum("yes" == t for t in texts) == 7


def test_model_gallery_every_model() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
    assert any("9. Inside the Models" in s.value for s in at.subheader)
    gallery = next(r for r in at.radio if r.label == "Choose a model to look inside")
    for option in gallery.options:
        gallery.set_value(option).run()
        assert not at.exception, option
        gallery = next(r for r in at.radio if r.label == "Choose a model to look inside")


def test_test_set_predictions_match_saved_metrics(predictor: AeroGuardPredictor) -> None:
    from aeroguard.ui.model_gallery import confusion_figure, error_heatmaps, test_set_predictions

    preds = test_set_predictions(predictor, 5.0)
    assert len(preds) == 100
    saved = load_json(METRICS_DIR / "summary.json")
    for column, model in (("lgbm", "lgbm"), ("ridge", "ridge"), ("cnn_q50", "cnn_quantile")):
        rmse = float(np.sqrt(np.mean(np.square(preds[column] - preds["rul"]))))
        assert rmse == pytest.approx(saved[model]["test_last"]["rmse"], abs=0.01), column
    pull = preds["true_action"] == "PULL NOW"
    assert (preds.loc[pull, "cnn_action"] == "PULL NOW").all()
    assert len(confusion_figure(preds, 5.0).data) == 3
    assert len(error_heatmaps(preds).data) == 2


def test_test_upload_csvs_behave_as_documented(predictor: AeroGuardPredictor) -> None:
    """Files 01-09 in data/test_uploads are accepted; files 10-17 are rejected."""
    folder = ROOT / "data" / "test_uploads"
    if not folder.is_dir():
        pytest.skip("data/test_uploads/ is in the repository only, not the submission ZIP")
    files = sorted(folder.glob("*.csv"))
    assert len(files) == 17
    for path in files:
        cleaned, messages = validate_upload(pd.read_csv(path))
        accepted = cleaned is not None and not predictor.check_input_range(cleaned)
        assert accepted == (int(path.name[:2]) <= 9), (path.name, list(messages))
