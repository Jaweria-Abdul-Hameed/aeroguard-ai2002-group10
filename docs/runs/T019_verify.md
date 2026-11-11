VERDICT: PASS
SUMMARY: CNN training loop (`aeroguard/models/cnn.py`) and CLI (`aeroguard/train_cnn.py`) pass the 2-epoch FD001 smoke run (`device=cuda`, `seed=42`, `final_val_loss=0.035568`, `best_val_loss=0.035449`, nothing written to `models/`), all 6 tests in `tests/test_train_cnn.py`, and global gates (`80 passed`, `ruff` clean).

## Re-run evidence (command → exit code → summary line)
- `.\.venv\Scripts\python.exe -m aeroguard.train_cnn --seeds 42 --max-epochs 2 --no-save` → 0 → `seed=42: final_val_loss=0.035568, best_val_loss=0.035449 (best_epoch=1/2, device=cuda)` in `2.55s` with per-epoch logging on `FD001` (`train=(14407, 30, 14)`, `val=(3160, 30, 14)`).
- `.\.venv\Scripts\python.exe -m pytest tests\test_train_cnn.py -q` → 0 → `6 passed in 4.58s` (also verified with `-v`: all 6 tests passed in `3.84s`, including `test_train_cnn_cuda_returns_cpu_model` without skipping).
- `git status --short models` → 0 → empty output (nothing written to `models/`).
- `.\.venv\Scripts\python.exe -m pytest -q` → 0 → `80 passed in 20.39s` (full suite).
- `.\.venv\Scripts\python.exe -m ruff check .` → 0 → `All checks passed!`.
- `.\.venv\Scripts\python.exe -m aeroguard.train_cnn --help` → 0 → CLI help printed for `--subset`, `--kind`, `--seeds`, `--max-epochs`, `--no-save`.
- `git status --short` → 0 → `M aeroguard/models/cnn.py`, `?? aeroguard/train_cnn.py`, `?? docs/runs/T019_build.md`, `?? tests/test_train_cnn.py` (all within T019 scope).
- `git diff -- tests` → 0 → empty output (no prior tests modified, skipped, or weakened).
- `git grep -n -E "\b(125|30|0\.05|0\.95|42|80|15|40)\b" -- aeroguard/models/cnn.py aeroguard/train_cnn.py` → 0 → only `max_epochs=80` (SPEC §8/§13 hyperparameter default); `QUANTILES`, `RUL_CAP`, `SEED`, `CNN_SEEDS`, and `SUBSETS` are imported from `aeroguard.config`.

## Acceptance criteria (each: PASS/FAIL + evidence)
- **Smoke run works; nothing written to `models/` by the smoke run:** PASS — `.\.venv\Scripts\python.exe -m aeroguard.train_cnn --seeds 42 --max-epochs 2 --no-save` exited `0` in `2.55s`, logged device (`cuda`), one line per epoch (`Epoch 01/02`, `Epoch 02/02`), and final/best validation losses (`0.035568` / `0.035449`), while `git status --short models` stayed empty.
- **`train_cnn`, `predict_quantiles`, and `predict_point` in `aeroguard/models/cnn.py` match SPEC §8 & §13:** PASS — inspected `aeroguard/models/cnn.py` (`train_cnn` lines 396–643, `predict_quantiles` lines 690–728, `predict_point` lines 731–768): uses Adam (`lr=1e-3`, `weight_decay=1e-4`), `batch_size=256`, `ReduceLROnPlateau(factor=0.5, patience=5)`, early stopping patience `12`, `1/RUL_CAP` target scaling, `set_seed`, `get_device()` default, seeded CPU `torch.Generator` DataLoader, per-batch device transfer, per-epoch `train_loss`/`val_loss`/`lr`/`seconds` history, best-weight restoration onto CPU in `eval()` mode, and cycle-scaled NumPy predictions.
- **`aeroguard/train_cnn.py` CLI & data integrity:** PASS — inspected `aeroguard/train_cnn.py` (`run_train_cnn`, `parse_args`, `main`): supports `--subset`, `--kind quantile|mse`, `--seeds` (default `CNN_SEEDS`), `--max-epochs` (default `80`), `--no-save`; trains strictly on `train`/`val` splits from `build_standard_dataset` without touching `calib`, `test`, or `test_all`.
- **Tests in `tests/test_train_cnn.py` and global gates pass:** PASS — 6 real behavioral tests covering 2-epoch CPU quantile training/best-weight restoration/cycle prediction, same-seed CPU determinism, MSE training + `predict_point`, validation error handling, CLI/`--no-save` logging, and CUDA-to-CPU training (`test_train_cnn_cuda_returns_cpu_model`); `tests/test_train_cnn.py` (`6 passed in 4.58s`), full `pytest -q` (`80 passed in 20.39s`), and `ruff check .` (`All checks passed!`) all pass.
- **Decisions, code quality, and process hygiene:** PASS — no entries added to `docs/DECISIONS.md` (none required); module/public docstrings, type hints, and logging follow `AGENTS.md` §5; no background servers or Python/Streamlit processes left running.

## Findings
- None.
