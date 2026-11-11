# T014 build report · round 1

## Files changed
- `aeroguard/evaluation.py`: created evaluation record and persistence helpers `make_record`, `save_metrics`, `load_metrics`, `records_to_markdown`, and `save_table` with SPEC §12 schema, 4-dp float rounding via `aeroguard.utils.round_floats`, ISO UTC `created` timestamps on `save_metrics`, GitHub-flavored Markdown formatting (`xx.x %` for `pct_columns`, `-` for missing values), full type hints, Google-style docstrings, and `logging`.
- `aeroguard/plotting.py`: created headless `Agg`-backend plotting helpers `savefig`, `plot_pred_vs_true` (with `y = x` line and optional `[lo, hi]` error bars), `plot_error_hist` (with vertical `0` line and `"late →"` annotation), and `plot_engine_trajectory` (drawing `PULL_THRESHOLD` and `PLAN_THRESHOLD` lines colored via `ACTION_COLORS`), importing all constants from `aeroguard.config` with full type hints and Google-style docstrings.
- `tests/test_evaluation.py`: created 5 unit tests covering `make_record` key schemas/rounding/validation, `save_metrics`/`load_metrics` round-trip and timestamp injection (in `tmp_path`), `records_to_markdown`/`save_table` row counts and `xx.x %` percentage formatting, and PNG creation at `FIG_DPI` with figure cleanup across all plotting helpers in `tmp_path`.
- `docs/runs/T014_build.md`: created round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: Tests pass; helpers documented.
  - Status: met.
  - Evidence: All functions in `aeroguard/evaluation.py` and `aeroguard/plotting.py` have complete type hints and Google-style docstrings (`Args`, `Returns`, `Raises`) passing `ruff check .` (`D` rules enabled); `.\.venv\Scripts\python.exe -m pytest tests\test_evaluation.py -q` passed (`5 passed in 2.16s`), `.\.venv\Scripts\python.exe -m pytest -q` passed (`54 passed in 4.70s`), and `.\.venv\Scripts\python.exe -m ruff check .` passed (`All checks passed!`). Three temporary sample plots generated in the conversation scratch directory were also visually inspected via `read_file` to verify layout, axis labels, legends, `"late →"` annotation, and threshold lines.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T014; Get-ChildItem docs/runs/*_build.md | Sort-Object LastWriteTime -Descending | Select-Object -First 3 -Property Name, LastWriteTime` → 0 → read T014 specification and located recent build reports (`T013_build.md`, `T012_build.md`, `T011_build.md`)
- `.\.venv\Scripts\python.exe -c "import matplotlib, pytest, numpy as np; print('matplotlib:', matplotlib.__version__, 'pytest:', pytest.__version__, 'numpy:', np.__version__)"; git status --short` → 0 → `matplotlib: 3.11.2 pytest: 9.2.0 numpy: 2.5.4` and clean working tree
- `.\.venv\Scripts\python.exe -c "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.figure import Figure; from matplotlib.axes import Axes; help(Figure.tight_layout); help(Figure.savefig); help(Axes.fill_between)" | Select-Object -First 80; Get-ChildItem reports` → 0 → checked Matplotlib 3.11.2 Figure/Axes APIs and existing `reports/` subdirectories
- `.\.venv\Scripts\python.exe -c "from PIL import Image; import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; fig, ax = plt.subplots(); counts, _, _ = ax.hist(np.array([0.0, 0.0]), bins=10); print('PIL ok, counts sum:', counts.sum()); plt.close(fig)"` → 0 → verified Pillow availability and constant-array `hist` behavior
- `.\.venv\Scripts\python.exe -m pytest tests\test_evaluation.py -q` (Verify, post-final-edit) → 0 → `5 passed in 2.16s`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate, post-final-edit) → 0 → `54 passed in 4.70s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate, post-final-edit) → 0 → `All checks passed!`
- `Select-String -Path aeroguard\evaluation.py,aeroguard\plotting.py -Pattern '\b(125|30|0\.05|0\.95|15|40|0\.10|0\.90|0\.20)\b'` → 0 → no hard-coded domain constants found in new modules
- `git status --short` → 0 → only `aeroguard/evaluation.py`, `aeroguard/plotting.py`, `tests/test_evaluation.py` (plus `docs/runs/T014_build.md`) present

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- `aeroguard/evaluation.py` and `aeroguard/plotting.py` are ready for `train_baselines.py` (T015), `train_lgbm.py` (T016), and `evaluate_cnn.py` (T021).
- `plotting.plot_pred_vs_true(y, yhat, title, path, lo=None, hi=None)` accepts optional `lo`/`hi` bounds so T021 (`cnn_pred_vs_true_fd001.png`) can draw `[q10, q90]` error bars directly without duplicating the function.
- `evaluation.save_metrics` writes `<name>.json` into `METRICS_DIR` and injects `"created"` on a shallow copy without mutating the caller's dict; `evaluation.records_to_markdown` formats fractional values in `pct_columns` as `xx.x %` and missing (`None`/`NaN`) cells as `-`.
