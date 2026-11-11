VERDICT: PASS
SUMMARY: CNN architectures (`QuantileCNN` with 41447 params, `PointCNN` with 41057 params), `pinball_loss`, and CPU-safe checkpoint helpers in `aeroguard/models/cnn.py` match SPEC §8 and §13, passing all 8 tests in `tests/test_cnn.py` (`4.28s`), full `pytest -q` (`74 passed in 22.01s`), and `ruff check .` (`All checks passed!`).

## Re-run evidence (command → exit code → summary line)
- `.\.venv\Scripts\python.exe -m pytest tests\test_cnn.py -q` → `0` → `8 passed in 4.28s`
- `.\.venv\Scripts\python.exe -m pytest tests\test_cnn.py -v` → `0` → `8 passed in 4.68s` (0 skipped; CUDA round-trip test ran and passed)
- `.\.venv\Scripts\python.exe -c "from aeroguard.models.cnn import QuantileCNN, count_parameters; print(count_parameters(QuantileCNN(14)))"` → `0` → `41447`
- `.\.venv\Scripts\python.exe -c "import torch; from aeroguard.models.cnn import QuantileCNN, PointCNN, count_parameters, pinball_loss; ..."` → `0` → `QuantileCNN: 41447 PointCNN: 41057`, `loss: 0.135017 dev: cuda`
- `.\.venv\Scripts\python.exe -m pytest -q` → `0` → `74 passed in 22.01s`
- `.\.venv\Scripts\python.exe -m ruff check .` → `0` → `All checks passed!`
- `git status --short` → `0` → `?? aeroguard/models/cnn.py`, `?? docs/runs/T018_build.md`, `?? tests/test_cnn.py` (no unrelated changes; `git diff -- tests` empty)
- `git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- aeroguard` → `0` → hits only in `aeroguard/config.py` and `aeroguard/models/lgbm.py` (`learning_rate=0.05`); 0 hits in `aeroguard/models/cnn.py`
- `Get-CimInstance Win32_Process -Filter "Name like '%python%' or Name like '%streamlit%'"` → `0` → no `.venv` Python or Streamlit background servers running

## Acceptance criteria (each: PASS/FAIL + evidence)
- **SPEC §8 & §13 architecture, monotonic head, shared `_Backbone`, `pinball_loss`, checkpoint helpers:** PASS — `aeroguard/models/cnn.py` implements `_Backbone` (`Conv1d(F->32)->BN->ReLU->Dropout(0.2)->Conv1d(32->64)->BN->ReLU->MaxPool1d(2)->Conv1d(64->128,pad=0)->BN->ReLU->AdaptiveAvgPool1d(1)->Flatten->Linear(128->64)->ReLU->Dropout(0.2)` with `(B, W, F)` to `(B, F, W)` transpose), `QuantileCNN(n_features, n_quantiles=len(QUANTILES))` (output `(B, 7)` via median-anchored `softplus` cumulative offsets), `PointCNN(n_features)` (shared `_Backbone`, `Linear(64, 1)` returning `(B,)`), vectorised `pinball_loss` matching `aeroguard.metrics.pinball` on CPU and CUDA, `count_parameters`, `save_cnn` (clones state dict tensors to CPU), and `load_cnn` (`map_location="cpu", weights_only=False`, returns `(model, config)` in `eval()` mode).
- **Tests in `tests/test_cnn.py` pass in < 30 s and cover all required checks:** PASS — 8 tests pass in `4.28s` (`-q`) / `4.68s` (`-v`), verifying `(B=8, F=14)` and `(B=1, F=14)` shapes, exact parameter counts (`41447` and `41057`), non-decreasing quantiles across 100 random inputs in train and eval modes, pinball hand cases (`0.1`, `0.9`, `0.375`) and `1e-12` equivalence with `aeroguard.metrics.pinball`, gradient flow to every parameter, 64-window 300-step Adam tiny overfit (`>= 50 %` loss drop), CPU and CUDA-to-CPU save/load eval round-trips, and monotonic head formula verification.
- **Parameter count printed in the log:** PASS — `QuantileCNN(14)` parameter count `41447` (`PointCNN(14)`: `41057`) verified directly and reported in `docs/runs/T018_build.md`.
- **Code quality, SPEC constants, decisions, and test integrity:** PASS — `QUANTILES` imported from `aeroguard/config.py`; module docstring, type hints, Google-style docstrings, and `logging` present; no changes to existing tests (`git diff -- tests` empty) or `docs/DECISIONS.md` entries required.

## Findings
None.
