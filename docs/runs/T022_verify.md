VERDICT: PASS
SUMMARY: MSE CNN ablation (cnn_mse, seed 42, best epoch 1/13) passes all checks with cnn.pt unchanged (SHA256 150742FA...6021), test_last RMSE cnn_quantile q50 17.3194 vs cnn_mse 22.1918 (delta +4.8724; val 18.7495, test_all 18.0597), 84/84 pytest passing, and ruff clean.

## Re-run evidence
- `Get-FileHash models\fd001\cnn.pt` (Verify before) → 0 → `SHA256 150742FABDB66E86A21028ACD89F11F5E35D98CCD6D81408E9BEE6997B416021`
- `.\.venv\Scripts\python.exe -m aeroguard.train_cnn --subset FD001 --kind mse --seeds 42` (Verify) → 0 → `CNN training complete (subset=FD001, kind=mse, max_epochs=80, no_save=False, runtime=4.47s): seed=42 best_val_loss=0.022500 (best_epoch=1/13, device=cuda); Comparison on test_last (FD001): cnn_quantile q50 RMSE=17.3194 vs cnn_mse RMSE=22.1918 (delta=+4.8724)`
- `Get-FileHash models\fd001\cnn.pt` (Verify after) → 0 → `SHA256 150742FABDB66E86A21028ACD89F11F5E35D98CCD6D81408E9BEE6997B416021` (unchanged; `Length=174428`, `LastWriteTime=11/11/2026 11:52:39 AM`)
- `.\.venv\Scripts\python.exe -m pytest tests\test_train_cnn.py -q -rs` → 0 → `8 passed in 4.61s`
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate) → 0 → `84 passed in 23.05s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -c "import torch; from PIL import Image; from aeroguard.models.cnn import load_cnn, PointCNN; ..."` → 0 → `model: PointCNN training: False devices: {'cpu'} cfg: {'kind': 'mse', 'seed': 42, 'best_epoch': 1, 'val_loss': 0.022499875309346596, 'n_features': 14, 'window': 30, 'rul_cap': 125} fig_size: (960, 720) dpi: (150.01239999999999, 150.01239999999999)`
- `.\.venv\Scripts\python.exe -c "import json; from aeroguard.datasets import build_standard_dataset; ..."` → 0 → recomputed `cnn_mse.pt` RMSE (`val=18.7495`, `test=22.1918`, `test_all=18.0597`) matches `reports/metrics/cnn_mse_fd001.json` (`[('val', 18.7495), ('test_last', 22.1918), ('test_all', 18.0597)]`)
- `git grep -n -E "\b(125|30|0\.05|0\.95|15|40|42)\b" -- aeroguard/train_cnn.py` → 1 → 0 matches
- `.\.venv\Scripts\python.exe -m aeroguard.train_cnn --help` → 0 → CLI help rendered cleanly with `--subset`, `--kind`, `--seeds`, `--max-epochs`, `--no-save`
- `git status --short` → 0 → only `aeroguard/train_cnn.py`, `models/fd001/metadata.json`, `tests/test_train_cnn.py`, `docs/runs/T022_build.md`, `models/fd001/cnn_mse.pt`, `reports/figures/cnn_mse_training_curves_fd001.png`, `reports/metrics/cnn_mse_fd001.json`, `reports/metrics/cnn_mse_history_fd001.json`, and `reports/metrics/cnn_mse_seeds_fd001.json` changed/created; `models/fd001/cnn.pt` and quantile metrics/figures untouched.

## Acceptance criteria
- `cnn.pt` unchanged (compare file hash before/after with `Get-FileHash`); `models/fd001/cnn_mse.pt` saved without overwriting quantile artifacts: **PASS** — `Get-FileHash models\fd001\cnn.pt` returned identical SHA256 `150742FABDB66E86A21028ACD89F11F5E35D98CCD6D81408E9BEE6997B416021` before and after running `train_cnn --subset FD001 --kind mse --seeds 42`; `models/fd001/cnn_mse.pt` (`173,720` bytes) loads onto CPU as `PointCNN` in `eval()` mode with CPU `state_dict` tensors; `models/fd001/metadata.json` preserves `"cnn_selected_seed": 7` and adds `"cnn_mse_selected_seed": 42`.
- Evaluate on `val`, `test_last`, `test_all` → `reports/metrics/cnn_mse_fd001.json` (model id `cnn_mse`): **PASS** — `reports/metrics/cnn_mse_fd001.json` exists with `subset="FD001"`, `model="cnn_mse"`, `seed=42`, `best_epoch=1`, `val_loss=0.0225`, and SPEC §12 records for `val` (`n=3160`, `rmse=18.7495`, `mae=14.1399`, `nasa_score_sum=30127.0363`, `nasa_score_mean=9.5339`, `late_rate=0.413`), `test_last` (`n=100`, `rmse=22.1918`, `mae=16.4149`, `rmse_uncapped=23.0179`, `nasa_score_sum=3152.8521`, `nasa_score_mean=31.5285`, `late_rate=0.62`), and `test_all` (`n=13096`, `rmse=18.0597`, `mae=12.9186`, `rmse_uncapped=58.4606`, `nasa_score_sum=294608.2368`, `nasa_score_mean=22.496`, `late_rate=0.3651`), independently verified from `cnn_mse.pt`.
- Add a short comparison line to the log (quantile-q50 vs MSE RMSE on `test_last`): **PASS** — CLI output prints `Comparison on test_last (FD001): cnn_quantile q50 RMSE=17.3194 vs cnn_mse RMSE=22.1918 (delta=+4.8724)`, `docs/runs/T022_build.md` records the comparison, and the `SUMMARY` above embeds the exact comparison for `scripts/tasks.py done` to append to `docs/AGENT_LOG.md`.

## Additional checks
- **Scope & git diff:** Only task-relevant files were touched (`aeroguard/train_cnn.py`, `tests/test_train_cnn.py`, `models/fd001/metadata.json`, `models/fd001/cnn_mse.pt`, `reports/metrics/cnn_mse_*.json`, `reports/figures/cnn_mse_training_curves_fd001.png`, `docs/runs/T022_build.md`).
- **SPEC compliance & scientific integrity:** Constants imported from `aeroguard/config.py`; test splits never used for training, early stopping, or selection (`best_epoch=1/13` selected solely by min `val_loss=0.022500`; MSE overfit the 70-engine train split after epoch 1 under SPEC §8 defaults, cleanly explaining why `cnn_quantile` q50 `test_last` RMSE `17.3194` outperforms `cnn_mse` `22.1918` and confirming multi-quantile pinball training did not cost point accuracy).
- **Tests:** `git diff -- tests` confirms no tests were deleted, skipped, or weakened; `test_run_train_cnn_mse_does_not_overwrite_quantile_artifacts` verifies `cnn.pt` preservation, `cnn_mse_fd001.json` schema and hand-computed `point_metrics` across `val`, `test_last`, and `test_all`, CPU `PointCNN` checkpoint loading, and CLI comparison output.
- **Figure inspection:** `reports/figures/cnn_mse_training_curves_fd001.png` (`960x720`, `150` dpi) inspected directly via `read_file`; title, epoch axis, scaled MSE Loss y-axis, legend, and best-epoch marker (`ep 1`) are clear and legible.
- **DECISIONS.md & processes:** No new entries in `docs/DECISIONS.md`. `Get-Process` shows no Streamlit or task background processes left running.

## Findings
None.
