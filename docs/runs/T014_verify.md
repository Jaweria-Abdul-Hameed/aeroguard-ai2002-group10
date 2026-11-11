VERDICT: PASS
SUMMARY: Evaluation record/table helpers in aeroguard/evaluation.py and headless Agg plotting helpers in aeroguard/plotting.py match T014 and SPEC §12, passing 5/5 task tests, 54/54 full-suite pytest tests, and ruff with 0 findings.

## Re-run evidence (command → exit code → summary line)
- `python scripts/tasks.py show T014` → exit code `0` → displayed T014 specification, steps, acceptance criterion, and verify command.
- `git status --short` → exit code `0` → `?? aeroguard/evaluation.py`, `?? aeroguard/plotting.py`, `?? docs/runs/T014_build.md`, `?? tests/test_evaluation.py` (all within T014 scope).
- `git diff` → exit code `0` → no output (no tracked project files modified).
- `git diff -- tests` → exit code `0` → no output (no existing tests deleted, skipped, or weakened).
- `.\.venv\Scripts\python.exe -m pytest tests\test_evaluation.py -q` → exit code `0` → `5 passed in 2.25s`.
- `.\.venv\Scripts\python.exe -m pytest -q` → exit code `0` → `54 passed in 4.76s` (49 pre-existing + 5 new tests).
- `.\.venv\Scripts\python.exe -m ruff check .` → exit code `0` → `All checks passed!`.
- `git grep -n -E "\b(125|30|0\.05|0\.95|15|40|0\.10|0\.90|0\.20|150)\b" -- aeroguard/evaluation.py aeroguard/plotting.py` → exit code `1` → no hard-coded domain constants found.
- `.\.venv\Scripts\python.exe -c "..."` (generate 4 sample PNGs via `plot_pred_vs_true`, `plot_error_hist`, `plot_engine_trajectory`, and `savefig` into artifact scratch dir) → exit code `0` → `Generated 4 sample plots.` (inspected visually via `read_file`: clean layout, axis labels with units, legends, `y = x` reference, `0` reference + `"late →"` annotation, and threshold lines at 15 and 40).
- `Get-Process | Where-Object { $_.ProcessName -match 'python|streamlit' } | Select-Object ProcessName, Id, StartTime` → exit code `0` → only unrelated pre-existing `pythonw` (PID 10804, started 04:36:45 AM); no task python/streamlit processes running.

## Acceptance criteria (each: PASS/FAIL + evidence)
1. **Tests pass; helpers documented:** **PASS**
   - `tests/test_evaluation.py` passes `5 passed in 2.25s` and exercises real behavior: hand-computed point/interval/pinball values and 4-dp rounding in `make_record`, unmutated input dict and UTC ISO `created` timestamp round-trip in `save_metrics`/`load_metrics` (using `tmp_path` + `monkeypatch`), header+separator+`n`-row GitHub Markdown output and `xx.x %` percentage formatting plus `-` for `None` in `records_to_markdown`/`save_table`, and valid 150-dpi PNG outputs with figure cleanup (`plt.get_fignums() == []`) across `plot_pred_vs_true`, `plot_error_hist`, `plot_engine_trajectory`, and `savefig`.
   - Both `aeroguard/evaluation.py` and `aeroguard/plotting.py` have module docstrings, type annotations, Google-style docstrings (`Args`, `Returns`, `Raises`) on every public function, `logging` instead of `print`, and import all constants/paths from `aeroguard.config` (`METRICS_DIR`, `TABLES_DIR`, `QUANTILES`, `FIG_DPI`, `PULL_THRESHOLD`, `PLAN_THRESHOLD`, `ACTION_COLORS`).
   - Full suite (`54 passed in 4.76s`) and linter (`All checks passed!`) pass; no entries added to `docs/DECISIONS.md` (none needed).

## Findings
None.
