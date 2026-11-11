from __future__ import annotations

import pytest
import torch
from torch.nn import functional

from aeroguard.config import FEATURES_14, QUANTILES, RUL_CAP, SEED, WINDOW
from aeroguard.metrics import pinball as numpy_pinball
from aeroguard.models.cnn import (
    PointCNN,
    QuantileCNN,
    _Backbone,
    count_parameters,
    load_cnn,
    pinball_loss,
    save_cnn,
)
from aeroguard.utils import set_seed


def test_cnn_output_shapes_shared_backbone_and_param_count() -> None:
    set_seed(SEED)
    n_features = len(FEATURES_14)
    q_model = QuantileCNN(n_features)
    p_model = PointCNN(n_features)

    assert isinstance(q_model.backbone, _Backbone)
    assert isinstance(p_model.backbone, _Backbone)
    assert type(q_model.backbone) is type(p_model.backbone)

    x_batch = torch.randn(8, WINDOW, n_features)
    q_model.eval()
    p_model.eval()

    q_out = q_model(x_batch)
    p_out = p_model(x_batch)
    assert q_out.shape == (8, len(QUANTILES))
    assert p_out.shape == (8,)

    # Single-sample inference must preserve batch dimension (1,), not squeeze to scalar ().
    x_single = torch.randn(1, WINDOW, n_features)
    assert q_model(x_single).shape == (1, len(QUANTILES))
    assert p_model(x_single).shape == (1,)

    # Exact layer parameter count for F=14:
    # conv1(1344+32)+bn1(64)+conv2(6144+64)+bn2(128)+conv3(24576+128)+bn3(256)+fc1(8192+64) = 40992
    # + head QuantileCNN(64*7+7=455) = 41447; PointCNN(64*1+1=65) = 41057
    assert count_parameters(q_model) == 41_447
    assert count_parameters(p_model) == 41_057

    with pytest.raises(ValueError):
        q_model(torch.randn(8, n_features))
    with pytest.raises(ValueError):
        q_model(torch.randn(8, WINDOW, n_features + 1))


def test_quantile_cnn_outputs_monotonic_across_100_random_inputs() -> None:
    set_seed(SEED)
    model = QuantileCNN(len(FEATURES_14))
    # Wide scale exercises both negative and positive softplus inputs.
    x = torch.randn(100, WINDOW, len(FEATURES_14)) * 5.0

    for train_mode in (False, True):
        model.train(train_mode)
        with torch.no_grad():
            preds = model(x)
        assert preds.shape == (100, len(QUANTILES))
        assert torch.all(torch.isfinite(preds))
        diffs = preds[:, 1:] - preds[:, :-1]
        assert torch.all(diffs >= 0.0)


def test_pinball_loss_hand_cases_and_matches_metrics_pinball() -> None:
    # Hand cases matching SPEC §11 / T013 tests
    assert pinball_loss(
        torch.tensor([[0.0]]), torch.tensor([1.0]), [0.1]
    ).item() == pytest.approx(0.1, rel=1e-6, abs=1e-6)
    assert pinball_loss(
        torch.tensor([[1.0]]), torch.tensor([0.0]), [0.1]
    ).item() == pytest.approx(0.9, rel=1e-6, abs=1e-6)

    y_hand = torch.tensor([1.0, 0.0])
    pred_hand = torch.tensor([[0.0, 2.0], [1.0, 0.0]])
    assert pinball_loss(pred_hand, y_hand, [0.1, 0.5]).item() == pytest.approx(
        0.375, rel=1e-6, abs=1e-6
    )

    # Random equivalence with aeroguard.metrics.pinball
    set_seed(SEED)
    pred_rand = torch.randn(32, len(QUANTILES), dtype=torch.float64)
    y_rand = torch.rand(32, dtype=torch.float64)
    torch_val = pinball_loss(pred_rand, y_rand, QUANTILES).item()
    numpy_val = numpy_pinball(y_rand.numpy(), pred_rand.numpy(), QUANTILES)
    assert torch_val == pytest.approx(numpy_val, rel=1e-12, abs=1e-12)

    # Also works when quantiles is passed as a tensor
    taus_tensor = torch.tensor(QUANTILES, dtype=torch.float32)
    pred_f32 = pred_rand.to(torch.float32)
    y_f32 = y_rand.to(torch.float32)
    assert pinball_loss(pred_f32, y_f32, taus_tensor).item() == pytest.approx(
        numpy_pinball(y_f32.numpy(), pred_f32.numpy(), QUANTILES), rel=1e-5, abs=1e-6
    )

    with pytest.raises(ValueError):
        pinball_loss(torch.zeros((4, 2)), torch.zeros((3,)), [0.1, 0.9])
    with pytest.raises(ValueError):
        pinball_loss(torch.zeros((4, 2)), torch.zeros((4,)), [0.1])
    with pytest.raises(ValueError):
        pinball_loss(torch.zeros((4, 1)), torch.zeros((4,)), [1.2])


def test_gradients_flow_to_all_parameters() -> None:
    set_seed(SEED)
    n_features = len(FEATURES_14)
    x = torch.randn(8, WINDOW, n_features)
    y = torch.rand(8)

    q_model = QuantileCNN(n_features)
    q_model.train()
    q_model.zero_grad()
    q_loss = pinball_loss(q_model(x), y, QUANTILES)
    q_loss.backward()
    for name, param in q_model.named_parameters():
        assert param.requires_grad, f"{name} unexpectedly frozen"
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.all(torch.isfinite(param.grad)), f"Non-finite gradient for {name}"
    assert sum(float(p.grad.abs().sum()) for p in q_model.parameters() if p.grad is not None) > 0.0

    p_model = PointCNN(n_features)
    p_model.train()
    p_model.zero_grad()
    p_loss = functional.mse_loss(p_model(x), y)
    p_loss.backward()
    for name, param in p_model.named_parameters():
        assert param.requires_grad, f"{name} unexpectedly frozen"
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.all(torch.isfinite(param.grad)), f"Non-finite gradient for {name}"
    assert sum(float(p.grad.abs().sum()) for p in p_model.parameters() if p.grad is not None) > 0.0


def test_tiny_batch_overfit_reduces_pinball_loss_by_at_least_half() -> None:
    set_seed(SEED)
    n_samples = 64
    x = torch.randn(n_samples, WINDOW, len(FEATURES_14))
    y = torch.rand(n_samples)

    model = QuantileCNN(len(FEATURES_14))
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    with torch.no_grad():
        initial_loss = pinball_loss(model(x), y, QUANTILES).item()

    for _ in range(300):
        optimizer.zero_grad()
        loss = pinball_loss(model(x), y, QUANTILES)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_loss = pinball_loss(model(x), y, QUANTILES).item()

    assert final_loss <= 0.5 * initial_loss


def test_save_and_load_cnn_round_trip_in_eval_mode(tmp_path) -> None:
    set_seed(SEED)
    n_features = len(FEATURES_14)
    x_train = torch.randn(16, WINDOW, n_features)
    x_eval = torch.randn(10, WINDOW, n_features)

    # Update BatchNorm running statistics before saving.
    q_model = QuantileCNN(n_features)
    q_model.train()
    for _ in range(3):
        _ = q_model(x_train + 1.5)
    q_model.eval()
    with torch.no_grad():
        expected_q = q_model(x_eval)

    q_config = {
        "kind": "quantile",
        "n_features": n_features,
        "window": WINDOW,
        "quantiles": list(QUANTILES),
        "rul_cap": RUL_CAP,
        "seed": SEED,
    }
    q_path = save_cnn(q_model, tmp_path / "cnn.pt", q_config)
    raw_ckpt = torch.load(q_path, map_location="cpu", weights_only=False)
    assert all(tensor.device.type == "cpu" for tensor in raw_ckpt["state_dict"].values())

    loaded_q, loaded_q_cfg = load_cnn(q_path)
    assert isinstance(loaded_q, QuantileCNN)
    assert not loaded_q.training
    assert loaded_q_cfg == q_config
    with torch.no_grad():
        assert torch.equal(loaded_q(x_eval), expected_q)

    # Round-trip PointCNN as well
    p_model = PointCNN(n_features)
    p_model.train()
    for _ in range(3):
        _ = p_model(x_train - 0.5)
    p_model.eval()
    with torch.no_grad():
        expected_p = p_model(x_eval)

    p_config = {"kind": "mse", "n_features": n_features, "window": WINDOW, "rul_cap": RUL_CAP}
    p_path = save_cnn(p_model, tmp_path / "cnn_mse.pt", p_config)
    loaded_p, loaded_p_cfg = load_cnn(p_path)
    assert isinstance(loaded_p, PointCNN)
    assert not loaded_p.training
    assert loaded_p_cfg == p_config
    with torch.no_grad():
        assert torch.equal(loaded_p(x_eval), expected_p)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_save_cnn_from_cuda_serializes_cpu_tensors(tmp_path) -> None:
    set_seed(SEED)
    n_features = len(FEATURES_14)
    model = QuantileCNN(n_features).to("cuda")
    model.eval()
    x_cpu = torch.randn(4, WINDOW, n_features)
    with torch.no_grad():
        cuda_out = model(x_cpu.to("cuda")).cpu()

    ckpt_path = save_cnn(
        model,
        tmp_path / "cuda_model.pt",
        {"kind": "quantile", "n_features": n_features},
    )
    loaded, _ = load_cnn(ckpt_path)
    assert next(loaded.parameters()).device.type == "cpu"
    with torch.no_grad():
        cpu_out = loaded(x_cpu)
    assert torch.allclose(cpu_out, cuda_out, atol=1e-5, rtol=1e-5)


def test_load_cnn_validation_errors_and_median_anchor(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_cnn(tmp_path / "missing.pt")

    bad_path = tmp_path / "bad_kind.pt"
    torch.save(
        {"state_dict": {}, "config": {"kind": "unknown", "n_features": len(FEATURES_14)}},
        bad_path,
    )
    with pytest.raises(ValueError, match="Unknown CNN checkpoint kind"):
        load_cnn(bad_path)

    # Verify the monotonic head matches SPEC §8 formula on controlled head weights/bias.
    model = QuantileCNN(len(FEATURES_14))
    model.eval()
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.copy_(torch.tensor([0.5, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0]))
        x = torch.zeros(2, WINDOW, len(FEATURES_14))
        out = model(x)
        raw_bias = model.head.bias
        d = functional.softplus(raw_bias[1:])
        expected = torch.tensor(
            [
                raw_bias[0] - d[0] - d[1] - d[2],
                raw_bias[0] - d[0] - d[1],
                raw_bias[0] - d[0],
                raw_bias[0],
                raw_bias[0] + d[3],
                raw_bias[0] + d[3] + d[4],
                raw_bias[0] + d[3] + d[4] + d[5],
            ]
        )
        assert torch.allclose(out[0], expected, atol=1e-6, rtol=1e-6)
        assert torch.allclose(out[1], expected, atol=1e-6, rtol=1e-6)
