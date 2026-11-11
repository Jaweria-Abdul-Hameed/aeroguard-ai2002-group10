# T019 build report · round 1

## Files changed
- `aeroguard/models/cnn.py` (modified): added `_validate_sequence_array`, `_validate_targets_array`, `train_cnn` (SPEC §8 Adam `lr=1e-3`, `weight_decay=1e-4`, `batch_size=256`, `ReduceLROnPlateau(factor=0.5, patience=5)`, early stopping patience `12`, `1/RUL_CAP` target scaling, `set_seed`, `get_device()` default, seeded CPU `torch.Generator` DataLoader, per-batch device transfer, per-epoch logging, best-weight restoration onto CPU in `eval()` mode, and per-epoch `train_loss`/`val_loss`/`lr`/`seconds` history), `_predict_cycles`, `predict_quantiles`, and `predict_point`.
- `aeroguard/train_cnn.py` (created): implemented `run_train_cnn`, `parse_args`, and `main` CLI (`--subset`, `--kind quantile|mse`, `--seeds`, `--max-epochs`, `--no-save`) with one-line-per-epoch logging, per-seed final/best validation loss summary, and no disk writes under `--no-save` (full artifact persistence deferred to T020).
- `tests/test_train_cnn.py` (created): added 6 tests covering 2-epoch CPU quantile training/history/best-weight restoration/cycle predictions, same-seed CPU determinism, MSE training + `predict_point`, input validation errors, CLI/runner `--no-save` logging, and a CUDA-to-CPU training test (`pytest.mark.skipif` when no GPU).
- `docs/runs/T019_build.md` (created): round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion: Smoke run works; tests pass; nothing written to `models/` by the smoke run.
  - Status: met.
  - Evidence:
    - Smoke run `.\.venv\Scripts\python.exe -m aeroguard.train_cnn --seeds 42 --max-epochs 2 --no-save` exited 0 in `2.47s` on `device=cuda` (`seed=42: final_val_loss=0.035568, best_val_loss=0.035449 (best_epoch=1/2)`).
    - `.\.venv\Scripts\python.exe -m pytest tests\test_train_cnn.py -q`: `6 passed in 4.71s` (CPU tests + CUDA-to-CPU test).
    - `git status --short models`: empty output (nothing written to `models/`).
    - Global gates: `pytest -q` → `80 passed in 23.02s`; `ruff check .` → `All checks passed!`.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None); help(torch.optim.lr_scheduler.ReduceLROnPlateau); help(torch.utils.data.DataLoader); help(torch.Generator)"` → 0 → `2.11.0+cu128 True NVIDIA GeForce RTX 5060 Laptop GPU` and inspected `ReduceLROnPlateau`, `DataLoader`, and `Generator` signatures.
- `.\.venv\Scripts\python.exe -c "import numpy as np; a = np.ones((2, 7), dtype=np.float32); print(np.__version__, (a * 125.0).dtype, (a * 125).dtype)"` → 0 → `2.5.4 float32 float32`.
- `.\.venv\Scripts\python.exe -c "import torch; from aeroguard.models.cnn import QuantileCNN; m = QuantileCNN(14); m.train(); x = torch.randn(1, 30, 14); print(m(x).shape)"` → 0 → `torch.Size([1, 7])` (verified `BatchNorm1d` handles `B=1, W=30` safely).
- `.\.venv\Scripts\python.exe -m aeroguard.train_cnn --seeds 42 --max-epochs 2 --no-save` (Verify) → 0 → `seed=42: final_val_loss=0.035568, best_val_loss=0.035449 (best_epoch=1/2, device=cuda)`, `runtime=2.47s`, logged one line per epoch.
- `.\.venv\Scripts\python.exe -m pytest tests\test_train_cnn.py -q` (Verify) → 0 → `6 passed in 4.71s`.
- `git status --short models` (Verify) → 0 → no output (clean `models/` directory).
- `.\.venv\Scripts\python.exe -m aeroguard.train_cnn --help` → 0 → printed usage and options (`--subset`, `--kind`, `--seeds`, `--max-epochs`, `--no-save`).
- `git grep -n -E "\b(125|30|0\.05|0\.95|42)\b" -- aeroguard/models/cnn.py aeroguard/train_cnn.py` → 1 → 0 matches (all SPEC constants imported from `aeroguard.config`).
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `80 passed in 23.02s`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`.

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- T020 can build directly on `run_train_cnn(...)` in `aeroguard/train_cnn.py` (which already returns `seed_runs[seed]` with `model`, `history`, `final_val_loss`, `best_val_loss`, `best_epoch`, `epochs_ran`, `device`, plus `best_seed`), and `predict_quantiles` / `predict_point` in `aeroguard/models/cnn.py`.
- `history` returned by `train_cnn` stores per-epoch lists `train_loss`, `val_loss`, `lr`, `seconds` alongside scalar metadata `best_epoch` (1-based), `best_val_loss`, `epochs_ran`, `device`, `kind`, and `seed`.
- `train_cnn` scales `y_train` and `y_val` (passed in cycles) by `1 / RUL_CAP` internally, logs the compute device at start and one line per epoch, and always restores the best validation weights onto CPU in `eval()` mode.
