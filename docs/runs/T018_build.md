# T018 build report · round 1

## Files changed
- `aeroguard/models/cnn.py` (created): implements `_Backbone`, `QuantileCNN(n_features, n_quantiles=len(QUANTILES))`, `PointCNN(n_features)`, `pinball_loss(pred, y, quantiles=QUANTILES)`, `count_parameters(model)`, `save_cnn(model, path, config)`, and `load_cnn(path)` per `docs/SPEC.md` §8 and §13.
- `tests/test_cnn.py` (created): 8 tests covering `(B, W, F)` shapes (`B=8, F=14` and `B=1`), shared `_Backbone` and exact parameter counts (`41447` for `QuantileCNN(14)`, `41057` for `PointCNN(14)`), non-decreasing quantile outputs across 100 random inputs in both train/eval modes, pinball hand cases and random equivalence with `aeroguard.metrics.pinball`, gradient flow to every parameter, 64-window 300-step Adam tiny overfit (≥ 50 % loss drop), CPU and CUDA-to-CPU save/load round-trips in eval mode, and checkpoint validation/monotonic head formula checks.
- `docs/runs/T018_build.md` (created): round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion: `QuantileCNN`, `PointCNN`, `pinball_loss` exactly as SPEC §8; shared `_Backbone`; `save_cnn`, `load_cnn`, `count_parameters`; `tests/test_cnn.py` covers all specified checks; tests pass in `< 30 s`; parameter count printed in the log.
  - Status: met.
  - Evidence:
    - `QuantileCNN(14)` trainable parameter count: `41447` (`PointCNN(14)`: `41057`).
    - `tests/test_cnn.py`: `8 passed in 4.97s` (`< 30 s`).
    - Full suite: `74 passed in 22.72s` (`pytest -q`).
    - Linter: `All checks passed!` (`ruff check .`).
    - Spot-check `git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- aeroguard\models\cnn.py`: 0 matches (all constants imported from `aeroguard.config`).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -c "import torch; import torch.nn as nn; import torch.nn.functional as F; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available()); ..."` → 0 → checked `torch==2.11.0+cu128` (`cuda: True`), `softplus`, `AdaptiveAvgPool1d`, `torch.save`, and `torch.load` signatures
- `.\.venv\Scripts\python.exe -m ruff check .; .\.venv\Scripts\python.exe -m pytest tests\test_cnn.py -q` (initial run) → 0 → ruff flagged `N812` and 3 `E501` lines; `7 passed in 5.39s`
- `.\.venv\Scripts\python.exe -m pytest tests\test_cnn.py -q` (Verify, post-fix) → 0 → `8 passed in 4.97s`
- `.\.venv\Scripts\python.exe -c "from aeroguard.models.cnn import QuantileCNN, count_parameters; print(count_parameters(QuantileCNN(14)))"` (Verify) → 0 → `41447`
- `.\.venv\Scripts\python.exe -c "from aeroguard.models.cnn import QuantileCNN, PointCNN, count_parameters; print('QuantileCNN(14):', count_parameters(QuantileCNN(14)), 'PointCNN(14):', count_parameters(PointCNN(14)))"` → 0 → `QuantileCNN(14): 41447 PointCNN(14): 41057`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `74 passed in 22.72s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- aeroguard\models\cnn.py` → 1 → 0 matches (no hard-coded SPEC constants)
- `git status --short` → 0 → `?? aeroguard/models/cnn.py`, `?? tests/test_cnn.py` (plus `docs/runs/T018_build.md`)

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- T019 (`train_cnn.py` + `train_cnn`/`predict_quantiles`/`predict_point` in `aeroguard/models/cnn.py`) can import `_Backbone`, `QuantileCNN`, `PointCNN`, `pinball_loss`, `save_cnn`, `load_cnn`, and `count_parameters` directly from `aeroguard/models/cnn.py`.
- `QuantileCNN(14)` has `41,447` trainable parameters and `PointCNN(14)` has `41,057` trainable parameters; both expect `(B, W, F)` inputs (`W >= 6`) and return scaled outputs (`y / RUL_CAP`). `save_cnn` already clones `state_dict` tensors to CPU, and `load_cnn` reloads with `map_location="cpu", weights_only=False` in `eval()` mode.
