VERDICT: PASS
SUMMARY: Full 3-seed FD001 Quantile 1D-CNN training passes all checks, selecting seed 7 by min validation loss (0.030544; test_last RMSE 17.3194) with 3-seed aggregate test_last RMSE 18.1719 +/- 0.8316, CPU checkpoint 174,428 bytes, 82/82 pytest tests passing, and ruff clean.

## Re-run evidence (command → exit code → summary line)
- `.\.venv\Scripts\python.exe -m aeroguard.train_cnn --subset FD001 --kind quantile` → 0 → `runtime=18.15s`, `device=cuda`, selected seed `7` (`best_val_loss=0.030544`, `best_epoch=6/18`), `aggregate` (`rmse: 18.1719 +/- 0.8316`, `mae: 14.2018 +/- 0.6806`, `nasa_score_sum: 830.6007 +/- 348.6191`, `late_rate: 0.4967 +/- 0.0551`, `coverage: 0.7633 +/- 0.1069`), exact match to pre-existing `models/fd001/cnn.pt` (`SHA256=150742FABDB66E86A21028ACD89F11F5E35D98CCD6D81408E9BEE6997B416021`).
- `.\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/cnn_seeds_fd001.json')); print(d['aggregate'])"` → 0 → `{'rmse': {'mean': 18.1719, 'std': 0.8316}, 'mae': {'mean': 14.2018, 'std': 0.6806}, 'nasa_score_sum': {'mean': 830.6007, 'std': 348.6191}, 'late_rate': {'mean': 0.4967, 'std': 0.0551}, 'coverage': {'mean': 0.7633, 'std': 0.1069}}`.
- `Get-Item models\fd001\cnn.pt | Select-Object Name, Length` → 0 → `cnn.pt 174428` (`0.17 MB < 5 MB`).
- `.\.venv\Scripts\python.exe -m pytest -q` → 0 → `82 passed in 21.75s`.
- `.\.venv\Scripts\python.exe -m ruff check .` → 0 → `All checks passed!`.
- `.\.venv\Scripts\python.exe -c "from aeroguard.models.cnn import load_cnn; ..."` & tensor device check → 0 → loaded `QuantileCNN` in `eval()` mode on `cpu`, all `state_dict` tensors on `cpu`, `config={'kind': 'quantile', 'seed': 7, 'best_epoch': 6, 'val_loss': 0.0305436561002007, 'n_features': 14, 'window': 30, 'rul_cap': 125, 'quantiles': [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]}`.
- Independent metric verification on `models/fd001/cnn.pt` (`FD001` `test_last`) → 0 → `rmse=17.319418`, `mae=14.061831`, `nasa_score_sum=493.077192`, `late_rate=0.44`, `rmse_uncapped=18.859258`, `coverage=0.82` (matches `seed=7` record in `reports/metrics/cnn_seeds_fd001.json`).
- `git grep -n -E "\b(125|30|0\.05|0\.95|42)\b" -- aeroguard/train_cnn.py` → 1 → 0 matches (all SPEC constants imported from `aeroguard.config`).
- `Get-Process -Name python,streamlit -ErrorAction SilentlyContinue` → 0 → no background python/streamlit processes running.

## Acceptance criteria (each: PASS/FAIL + evidence)
- Criterion 1 (`models/fd001/cnn.pt` < 5 MB; JSON files and figure exist; selected seed chosen by val loss): **PASS**.
  - `models/fd001/cnn.pt` is `174,428` bytes (`< 5 MB`), stores CPU-only `state_dict` tensors and all 8 required config keys, and reloads cleanly via `load_cnn` as `QuantileCNN` in `eval()` mode on `cpu`.
  - `models/fd001/metadata.json` preserves all existing keys (`git diff -- models/fd001/metadata.json`) and adds `"cnn_selected_seed": 7`.
  - `reports/metrics/cnn_history_fd001.json` stores `{seed: history}` for seeds `"42"`, `"7"`, and `"2026"` with per-epoch `train_loss`, `val_loss`, `lr`, `seconds`, and scalar metadata.
  - `reports/metrics/cnn_seeds_fd001.json` records `"selected_seed": 7` (`selected_val_loss=0.030544`, lowest across `42`: `0.031968`, `7`: `0.030544`, `2026`: `0.033718`), per-seed `test_last` point + raw-interval records, and `aggregate` (`ddof=1`). In `aeroguard/train_cnn.py:424`, `best_seed` is selected solely from `best_val_loss` before `_evaluate_seed_test_last` runs.
  - `reports/figures/cnn_training_curves_fd001.png` (`2115x720`, `150` dpi) was opened and inspected visually: 3 panels (`Seed 42`, `Seed 7 (Selected)`, `Seed 2026`) show train/val pinball loss vs. epoch, best-epoch marker, axis labels with units, and non-overlapping legends.
- Criterion 2 (Mean ± std test RMSE logged and compared with SPEC §11 sanity range; investigate if far outside): **PASS**.
  - Full training ran on `cuda` (RTX 5060 Laptop GPU) in `18.15s` (`18.20s` in build run), logging per-seed `test_last` RMSE (`42`: `18.2154`, `7`: `17.3194`, `2026`: `18.9810`) and aggregate `18.1719 ± 0.8316` (`nasa_score_sum`: `830.6007 ± 348.6191`; selected seed `7`: `493.0772`).
  - Independent verification on `cnn.pt` confirmed `train` RMSE `11.0585` vs `val` RMSE `18.3518` and exact alignment with `test_last` labels/predictions (`17.3194`), confirming there is no leakage, scaling, or `BatchNorm1d` bug; the ~1.17-cycle gap above SPEC §11's `11.5–17` heuristic range reflects mild early memorization on the 70-engine FD001 train split under unchanged SPEC §8 hyperparameters, and is honestly reported without test-set tuning.
- Scope, SPEC, tests, and decisions: **PASS**.
  - Changed files (`aeroguard/train_cnn.py`, `tests/test_train_cnn.py`, `models/fd001/cnn.pt`, `models/fd001/metadata.json`, `reports/metrics/cnn_history_fd001.json`, `reports/metrics/cnn_seeds_fd001.json`, `reports/figures/cnn_training_curves_fd001.png`, `docs/runs/T020_build.md`) belong strictly to T020.
  - `tests/test_train_cnn.py` preserves all 6 existing tests untouched and adds 2 real behavioral tests (validating val-loss-only selection when another seed scores better on test, `load_cnn` round-trip, `metadata.json` preservation, hand-verified `aggregate` math, `kind="mse"` isolation, and duplicate-seed rejection).
  - `docs/DECISIONS.md` has no new entries (none required).
