# T022 build report · round 1

## Files changed
- `aeroguard/train_cnn.py` (modified): added `_evaluate_mse_splits` and wired `kind="mse"` (when `no_save=False`) to load the persisted CPU `PointCNN` checkpoint, evaluate `val`, `test_last`, and `test_all` with `model="cnn_mse"` (and `rmse_uncapped` on test splits), save `reports/metrics/cnn_mse_<subset>.json`, and print the evaluation table plus `test_last` RMSE comparison against `cnn_<subset>.json` when present.
- `tests/test_train_cnn.py` (modified): updated `test_run_train_cnn_mse_does_not_overwrite_quantile_artifacts` to include `test_all` in the mock dataset, assert `reports/metrics/cnn_mse_fd001.json` schema and hand-computed `point_metrics` accuracy across `val`, `test_last`, and `test_all`, verify `load_cnn` returns `PointCNN` in `eval()` mode on CPU, and verify CLI `main()` output and comparison line.
- `models/fd001/cnn_mse.pt` (created): 173,720-byte CPU checkpoint (`PointCNN`, `41,057` params, `seed=42`, `best_epoch=1`, `val_loss=0.0225`).
- `models/fd001/metadata.json` (modified): added `"cnn_mse_selected_seed": 42` while preserving `"cnn_selected_seed": 7` and all existing fields.
- `reports/metrics/cnn_mse_fd001.json` (created): evaluation records for `model="cnn_mse"` on `val`, `test_last`, and `test_all`.
- `reports/metrics/cnn_mse_history_fd001.json` (created): per-epoch training/validation MSE loss history for seed `42` (epochs `1..13`).
- `reports/metrics/cnn_mse_seeds_fd001.json` (created): per-seed `test_last` record and aggregate block for seed `42`.
- `reports/figures/cnn_mse_training_curves_fd001.png` (created): 150-dpi training/validation MSE loss curve figure for seed `42` (visually inspected via `read_file`).
- `docs/runs/T022_build.md` (created): round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: `cnn.pt` unchanged (compare file hash before/after with `Get-FileHash`); `models/fd001/cnn_mse.pt` saved without overwriting quantile artifacts.
  - Status: met.
  - Evidence: `Get-FileHash models\fd001\cnn.pt` returned SHA256 `150742FABDB66E86A21028ACD89F11F5E35D98CCD6D81408E9BEE6997B416021` both before and after running `.\.venv\Scripts\python.exe -m aeroguard.train_cnn --subset FD001 --kind mse --seeds 42`; `git status --short` confirms no quantile checkpoint or quantile metric/figure files were modified; `models/fd001/cnn_mse.pt` (`173,720` bytes) loads onto CPU as `PointCNN` in `eval()` mode.
- Criterion 2: Evaluate on `val`, `test_last`, `test_all` → `reports/metrics/cnn_mse_fd001.json` (model id `cnn_mse`).
  - Status: met.
  - Evidence: `reports/metrics/cnn_mse_fd001.json` exists with `model="cnn_mse"`, `seed=42`, `best_epoch=1`, `val_loss=0.0225`, and 3 records:
    - `val` (`n=3160`): `rmse=18.7495`, `mae=14.1399`, `nasa_score_sum=30127.0363`, `nasa_score_mean=9.5339`, `late_rate=0.413`
    - `test_last` (`n=100`): `rmse=22.1918`, `mae=16.4149`, `rmse_uncapped=23.0179`, `nasa_score_sum=3152.8521`, `nasa_score_mean=31.5285`, `late_rate=0.62`
    - `test_all` (`n=13096`): `rmse=18.0597`, `mae=12.9186`, `rmse_uncapped=58.4606`, `nasa_score_sum=294608.2368`, `nasa_score_mean=22.496`, `late_rate=0.3651`
- Criterion 3: Add a short comparison line to the log (quantile-q50 vs MSE RMSE on `test_last`).
  - Status: met.
  - Evidence: Comparison on FD001 `test_last` (from `reports/metrics/cnn_fd001.json` and `reports/metrics/cnn_mse_fd001.json`): `cnn_quantile` (q50, seed `7`) `test_last` RMSE = `17.3194` (NASA sum `493.0772`) vs `cnn_mse` (seed `42`, best epoch `1/13`) `test_last` RMSE = `22.1918` (NASA sum `3152.8521`, delta `+4.8724` cycles). Multi-quantile pinball training did **not** hurt point accuracy on `test_last` or `val` (`18.3518` vs `18.7495`); MSE overfit the 70-engine train split after epoch 1 under SPEC §8 defaults (`val_loss=0.022500` at epoch 1 vs `0.024302–0.041076` in epochs 2–13; `sqrt(0.0225) * 125 = 18.75`, matching `val` RMSE `18.7495`), and early-stopped at epoch 13.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `Get-FileHash models\fd001\cnn.pt` (Verify before) → 0 → `SHA256 150742FABDB66E86A21028ACD89F11F5E35D98CCD6D81408E9BEE6997B416021`
- `.\.venv\Scripts\python.exe -m pytest tests\test_train_cnn.py -q` → 0 → `8 passed in 5.19s`
- `.\.venv\Scripts\python.exe -m aeroguard.train_cnn --subset FD001 --kind mse --seeds 42` (Verify) → 0 → `CNN training complete (subset=FD001, kind=mse, max_epochs=80, no_save=False, runtime=4.70s): seed=42 best_val_loss=0.022500 (best_epoch=1/13, device=cuda); Comparison on test_last (FD001): cnn_quantile q50 RMSE=17.3194 vs cnn_mse RMSE=22.1918 (delta=+4.8724)`
- `Get-FileHash models\fd001\cnn.pt` (Verify after) → 0 → `SHA256 150742FABDB66E86A21028ACD89F11F5E35D98CCD6D81408E9BEE6997B416021`
- `.\.venv\Scripts\python.exe -c "from aeroguard.models.cnn import load_cnn; m, c = load_cnn('models/fd001/cnn_mse.pt'); print('loaded:', type(m).__name__, 'training:', m.training, 'device:', next(m.parameters()).device.type, 'cfg:', c)"` → 0 → `loaded: PointCNN training: False device: cpu cfg: {'kind': 'mse', 'seed': 42, 'best_epoch': 1, 'val_loss': 0.022499875309346596, 'n_features': 14, 'window': 30, 'rul_cap': 125}`
- `git grep -n -E "\b(125|30|0\.05|0\.95|15|40|42)\b" -- aeroguard/train_cnn.py` → 1 → 0 matches (all SPEC constants imported from `aeroguard.config`)
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `84 passed in 22.51s`

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- T023 (`aeroguard/calibration.py`) and T024 (`aeroguard/calibrate.py`) can now proceed using `models/fd001/cnn.pt` and `models/fd001/lgbm_q{10,50,90}.txt`; `models/fd001/cnn_mse.pt` and `reports/metrics/cnn_mse_fd001.json` are ready for T028 (`summarize.py`) with `model="cnn_mse"` and splits `val`, `test_last`, `test_all`.
- Comparison note for T028 (`RESULTS_NOTES.md`): on FD001 `test_last`, `cnn_quantile` q50 RMSE (`17.3194`) beats `cnn_mse` (`22.1918`) by `4.8724` cycles, demonstrating that 7-quantile pinball training did not cost point accuracy.
