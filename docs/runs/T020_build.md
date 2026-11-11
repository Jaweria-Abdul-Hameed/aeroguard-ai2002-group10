# T020 build report · round 1

## Files changed
- `aeroguard/train_cnn.py` (modified): extended `run_train_cnn`, `main`, and added `_artifact_layout`, `_aggregate_seed_metrics`, `_evaluate_seed_test_last`, and `plot_training_curves` to select the lowest-validation-loss seed (before touching test splits), persist the CPU checkpoint (`models/fd001/cnn.pt`), update `models/fd001/metadata.json` (`cnn_selected_seed`), save per-seed histories (`reports/metrics/cnn_history_fd001.json` as `{seed: history}`), save per-seed `test_last` point + raw-interval metrics and `aggregate` mean/std (`ddof=1`) (`reports/metrics/cnn_seeds_fd001.json`), and save the 150-dpi training curve figure (`reports/figures/cnn_training_curves_fd001.png`). Routed `kind="mse"` to `cnn_mse.pt` / `cnn_mse_*` so MSE runs cannot overwrite quantile artifacts.
- `tests/test_train_cnn.py` (modified): added `test_run_train_cnn_persists_artifacts_and_selects_by_val_loss` (covering checkpoint config, `load_cnn` round-trip, `metadata.json` preservation, `{seed: history}`, val-loss-only seed selection even when another seed has lower test RMSE, hand-checked `aggregate` mean/std, PNG validity) and `test_run_train_cnn_mse_does_not_overwrite_quantile_artifacts` (plus duplicate-seed validation).
- `models/fd001/cnn.pt` (created): 174,428-byte CPU checkpoint for selected seed `7` (`best_epoch=6`, `best_val_loss=0.030544`).
- `models/fd001/metadata.json` (modified): added `"cnn_selected_seed": 7`.
- `reports/metrics/cnn_history_fd001.json` (created): per-seed training histories for seeds `42`, `7`, `2026`.
- `reports/metrics/cnn_seeds_fd001.json` (created): per-seed `val_loss`, `best_epoch`, `test_last` point + raw-interval records, and `aggregate` (`rmse`, `mae`, `nasa_score_sum`, `late_rate`, `coverage`).
- `reports/figures/cnn_training_curves_fd001.png` (created): 150-dpi 3-panel train/val loss curve figure (visually inspected via `read_file`).
- `docs/runs/T020_build.md` (created): round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: `models/fd001/cnn.pt` < 5 MB; JSON files and figure exist; selected seed chosen by val loss.
  - Status: met.
  - Evidence:
    - `models/fd001/cnn.pt` size is `174,428` bytes (`~0.17 MB < 5 MB`), `load_cnn` returns `QuantileCNN` on CPU in `eval()` mode with `cfg={'kind': 'quantile', 'seed': 7, 'best_epoch': 6, 'val_loss': 0.0305436561002007, 'n_features': 14, 'window': 30, 'rul_cap': 125, 'quantiles': [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]}`.
    - `models/fd001/metadata.json` updated with `"cnn_selected_seed": 7` while preserving all existing keys.
    - `reports/metrics/cnn_history_fd001.json` stores `{"42": ..., "7": ..., "2026": ...}`.
    - `reports/metrics/cnn_seeds_fd001.json` stores `selected_seed=7` (`best_val_loss=0.030544`, lowest across `42`: `0.031968`, `7`: `0.030544`, `2026`: `0.033718`), per-seed `test_last` records, and `aggregate`.
    - `reports/figures/cnn_training_curves_fd001.png` exists and was opened directly; shows all 3 seeds' train/val pinball loss curves, selected seed marker, titles, axis labels, and legends with no overlapping text.
- Criterion 2: Mean ± std test RMSE logged and compared with SPEC §11 sanity range (investigate if far outside).
  - Status: met.
  - Evidence:
    - Wall time: `18.20s` on `device=cuda` (RTX 5060 Laptop GPU).
    - Per-seed `test_last` results:
      - `seed=42` (`best_epoch=4/16`, `best_val_loss=0.031968`): `rmse=18.2154`, `mae=13.6020`, `nasa_score_sum=809.3791`, `late_rate=0.5000`, `coverage=0.8300`.
      - `seed=7` (`best_epoch=6/18`, `best_val_loss=0.030544`, selected): `rmse=17.3194`, `mae=14.0618`, `nasa_score_sum=493.0772`, `late_rate=0.4400`, `coverage=0.8200`.
      - `seed=2026` (`best_epoch=11/23`, `best_val_loss=0.033718`): `rmse=18.9810`, `mae=14.9415`, `nasa_score_sum=1189.3459`, `late_rate=0.5500`, `coverage=0.6400`.
    - Aggregate (`mean ± std`, `ddof=1`): `rmse = 18.1719 ± 0.8316`, `mae = 14.2018 ± 0.6806`, `nasa_score_sum = 830.6007 ± 348.6191`, `late_rate = 0.4967 ± 0.0551`, `coverage = 0.7633 ± 0.1069`.
    - Comparison with SPEC §11 sanity ranges (`CNN ≈ 11.5–17` RMSE, `CNN NASA score sum ≈ 200–800`): the selected seed (`7`) has `rmse=17.3194` (0.32 cycles above 17) and `nasa_score_sum=493.0772` (inside 200–800), while the 3-seed mean `rmse=18.1719` is ~1.17 cycles above 17.
    - Bug investigation (strictly on `train`/`val`, never tuning on `test`): verified identical windows/labels drive `lgbm` (`13.3045` test_last RMSE), `BatchNorm1d` `eval()` outperforms `train()` mode on `val` (`0.03054` vs `0.03799`), `pinball_loss` and `1/RUL_CAP` scaling are exact, and `train` RMSE reaches `11.0585` vs `val` RMSE `18.3518` by epoch 6. A `train`/`val`-only diagnostic showed `lr=3e-4` or `weight_decay=1e-2` lowers `val` RMSE to `16.10–16.35`, confirming the gap is early memorization on the 70-engine FD001 train split under SPEC §8 defaults (`Adam lr=1e-3, weight_decay=1e-4`, `AdaptiveAvgPool1d(1)`), not a code bug. Per AGENTS.md §7 and §0 rule 6, SPEC §8 hyperparameters were preserved untouched and honest results are reported.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -m pytest tests\test_train_cnn.py -q` → 0 → `8 passed in 5.23s`
- `.\.venv\Scripts\python.exe -m aeroguard.train_cnn --subset FD001 --kind quantile` (Verify) → 0 → `runtime=18.20s`, `device=cuda`, selected seed `7` (`best_val_loss=0.030544`), `aggregate rmse: 18.1719 +/- 0.8316`, `nasa_score_sum: 830.6007 +/- 348.6191`
- `.\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/cnn_seeds_fd001.json')); print(d['aggregate'])"` (Verify) → 0 → printed `{'rmse': {'mean': 18.1719, 'std': 0.8316}, 'mae': {'mean': 14.2018, 'std': 0.6806}, 'nasa_score_sum': {'mean': 830.6007, 'std': 348.6191}, 'late_rate': {'mean': 0.4967, 'std': 0.0551}, 'coverage': {'mean': 0.7633, 'std': 0.1069}}`
- `Get-Item models\fd001\cnn.pt | Select-Object Name, Length` (Verify) → 0 → `cnn.pt 174428`
- `.\.venv\Scripts\python.exe -c "from aeroguard.models.cnn import load_cnn; m, cfg = load_cnn('models/fd001/cnn.pt'); ..."` → 0 → `loaded: QuantileCNN training: False device: cpu` with all 8 required config keys
- `git grep -n -E "\b(125|30|0\.05|0\.95|42)\b" -- aeroguard/train_cnn.py` → 1 → 0 matches (all constants imported from `aeroguard.config`)
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `82 passed in 22.02s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`

## Decisions/deviations (also in DECISIONS.md)
- None (no SPEC deviations; `ddof=1` for 3-seed sample standard deviation matches `scripts/eda.py`, with `0.0` fallback when `n_seeds == 1`).

## Fixes to earlier work
- None.

## Notes for next agent
- T021 (`aeroguard/evaluate_cnn.py`) can load `models/fd001/cnn.pt` via `aeroguard.models.cnn.load_cnn` (selected seed `7`, `QuantileCNN` on CPU in `eval()` mode) and evaluate `val`, `calib`, `test` (`test_last`), and `test_all`.
- `reports/metrics/cnn_seeds_fd001.json` stores per-seed `test_last` records under `"records"`, `"selected_seed": 7`, and `"aggregate"` mapping `rmse`, `mae`, `nasa_score_sum`, `late_rate`, and `coverage` directly to `{"mean": ..., "std": ...}` dicts (for T028 `summarize.py`).
- `aeroguard/train_cnn.py` already routes `kind="mse"` to `cnn_mse.pt`, `cnn_mse_history_<subset>.json`, `cnn_mse_seeds_<subset>.json`, `cnn_mse_training_curves_<subset>.png`, and `metadata["cnn_mse_selected_seed"]` so T022 will not overwrite `cnn.pt` or quantile metrics.
