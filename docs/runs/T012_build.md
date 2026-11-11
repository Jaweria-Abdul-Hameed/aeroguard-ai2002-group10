# T012 build report · round 1

## Files changed
- `scripts/eda.py`: created exploratory data analysis script using `matplotlib.use("Agg")` and `aeroguard.config` constants (`FIG_DPI`, `FIGURES_DIR`, `METRICS_DIR`, `FEATURES_14`, `FD001_DROP_SENSORS`, `RUL_CAP`, `SEED`, `SENSOR_INFO`, `SETTINGS`, `SUBSETS`, `RAW_COLUMNS`, `EXPECTED_ROWS`) to compute descriptive subset/split counts and test RUL stats, compute FD001 train-split sensor stds and RUL correlations (never fitting on test data), write `reports/metrics/eda_summary.json`, and save all 6 figures at 150 dpi.
- `reports/metrics/eda_summary.json`: generated EDA summary containing per-subset row/engine counts, `FD001`/`FD002` split counts, `FD001` engine lifetime stats (`min=128`, `mean=206.31`, `median=199.0`, `max=362`, `std=46.3427`; train split `min=128`, `mean=205.8143`, `median=197.0`, `max=362`, `std=47.9146`), 21-sensor train-split std table, `low_variance_sensors=[1, 5, 6, 10, 16, 18, 19]` (`drop_sensors_match_config=true`), `FEATURES_14` Pearson correlations with capped RUL, and `FD001`–`FD004` test RUL stats.
- `reports/figures/eda_lifetimes_fd001.png`: generated 150 dpi histogram of all 100 `FD001` train engine lifetimes with mean/median lines, title, axis labels with units, and legend (visually inspected).
- `reports/figures/eda_sensor_trends_fd001.png`: generated 150 dpi 5×3 grid showing raw `FEATURES_14` trajectories vs. reversed `rul_raw` for 5 `FD001` train-split engines (`[1, 2, 3, 4, 5]`), `RUL_CAP=125` reference line, physical units, and shared legend (visually inspected).
- `reports/figures/eda_sensor_std_fd001.png`: generated 150 dpi log-y bar chart of all 21 sensors' train-split std with dropped sensors highlighted (`[1, 5, 6, 10, 16, 18, 19]`), `0.01` threshold line, `0.0` floor labels for exact-constant channels and `0.0013` label for `sensor_6`, axis labels, and legend (visually inspected).
- `reports/figures/eda_rul_correlation_fd001.png`: generated 150 dpi horizontal bar chart of `FEATURES_14` Pearson correlations with capped `rul` on the `FD001` train split (`-0.767` for `sensor_11` to `+0.737` for `sensor_12`), axis labels, and legend (visually inspected).
- `reports/figures/eda_rul_target.png`: generated 150 dpi comparison of `rul_raw` vs. piecewise-linear capped `rul` (`RUL_CAP=125`) for `FD001` train-split Engine 1 (`T=192` cycles), axis labels with units, and legend (visually inspected).
- `reports/figures/eda_settings_fd001_vs_fd002.png`: generated 150 dpi side-by-side scatter of `setting_1` vs. `setting_2` on 5,000 sampled train-split rows each from `FD001` (1 sea-level cluster) and `FD002` (6 operating clusters with `FD001` overlay), axis labels, and legends (visually inspected).
- `docs/DATASET.md`: wrote dataset documentation (~1,176 alphanumeric tokens / 876 prose words) covering source & citations (SPEC §17 Refs 1–5), simulation notice, four-subset table, 21-sensor dictionary, target definition and `RUL_CAP=125` rationale, sensor selection evidence citing `eda_sensor_std_fd001.png` and `eda_summary.json`, engine-level splits, normalisation, windowing & replicate-left padding, and all 7 SPEC §4 limitations.
- `docs/runs/T012_build.md`: created round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: 6 figures exist with titles, labels and legends; JSON exists; dropped-sensor check matches config.
  - Status: met.
  - Evidence: `scripts/eda.py` exited 0 and generated all 6 `eda_*.png` files (`48,784` to `1,627,136` bytes) and `reports/metrics/eda_summary.json`; all 6 PNGs were opened and visually inspected via `read_file` confirming clear titles, axis labels with units, and non-overlapping legends; `low_variance_sensors == [1, 5, 6, 10, 16, 18, 19] == FD001_DROP_SENSORS` (`drop_sensors_match_config: true`).
- Criterion 2: `docs/DATASET.md` covers source, features, target, preprocessing and limitations (course requirement).
  - Status: met.
  - Evidence: `docs/DATASET.md` sections 1–7 document C-MAPSS source/citations/simulation nature, all 4 subsets with counts and test RUL stats copied verbatim from `eda_summary.json`, all 26 columns & 21 sensors from SPEC §4, piecewise-linear target capping rationale, sensor selection evidence, engine-level splits/normalisation/windowing/padding, and all 7 SPEC §4 limitations, referencing all 6 EDA figures by filename (`1,176` alphanumeric tokens / `876` non-table words).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T012; Get-Content docs\AGENT_LOG.md -Tail 50; Get-ChildItem docs\runs\*_build.md | Sort-Object LastWriteTime | Select-Object -Last 3 Name, LastWriteTime` → 0 → inspected T012 requirements, recent log entries through T011, and recent build reports
- `.\.venv\Scripts\python.exe -c "import matplotlib, numpy, pandas, scipy; print('matplotlib:', matplotlib.__version__, 'numpy:', numpy.__version__, 'pandas:', pandas.__version__, 'scipy:', scipy.__version__)"` → 0 → `matplotlib: 3.11.2 numpy: 2.5.4 pandas: 3.1.1 scipy: 1.18.1`
- `.\.venv\Scripts\python.exe scripts\eda.py; Get-ChildItem reports\figures\eda_*.png | Select-Object Name, Length; .\.venv\Scripts\python.exe -m ruff check scripts\eda.py` → 1 → initial `scripts/eda.py` run generated all outputs (`match=True`), `ruff` flagged 4 formatting/strict-zip lints (`B905`, `E501`) which were fixed immediately
- `.\.venv\Scripts\python.exe scripts\eda.py` (Verify) → 0 → saved `reports/metrics/eda_summary.json` and 6 `eda_*.png` figures; `Dropped-sensor check (std < 0.01): [1, 5, 6, 10, 16, 18, 19] == config [1, 5, 6, 10, 16, 18, 19] -> match=True`
- `Get-ChildItem reports\figures\eda_*.png | Select-Object Name, Length` (Verify) → 0 → listed 6 PNG files (`eda_lifetimes_fd001.png` 48784, `eda_rul_correlation_fd001.png` 113804, `eda_rul_target.png` 88013, `eda_sensor_std_fd001.png` 134528, `eda_sensor_trends_fd001.png` 1627136, `eda_settings_fd001_vs_fd002.png` 173020)
- `.\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/eda_summary.json')); print(d.keys())"` (Verify) → 0 → `dict_keys(['generated_at', 'subsets', 'splits', 'fd001_lifetimes', 'std_threshold', 'std_ddof', 'fd001_sensor_std_train_split', 'low_variance_sensors', 'config_drop_sensors', 'drop_sensors_match_config', 'kept_features_14', 'fd001_rul_correlations_train_split', 'test_rul_stats'])`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `42 passed in 3.91s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `git status --short; .\.venv\Scripts\python.exe -c "..."` → 0 → verified clean working tree containing only T012 deliverables, `DATASET.md` counts (`1309` split / `1176` alpha tokens / `876` non-table words), and exact numeric match with `eda_summary.json`

## Decisions/deviations (also in DECISIONS.md)
- None (low-variance sensors `[1, 5, 6, 10, 16, 18, 19]` match `FD001_DROP_SENSORS` exactly).

## Fixes to earlier work
- None.

## Notes for next agent
- Phase 1 (Data) is ready for Phase 2 (`aeroguard/metrics.py` in T013 onward). `reports/metrics/eda_summary.json` provides verified dataset/split statistics and `reports/figures/eda_*.png` provide the 6 dataset figures for the report and app.
- Note on constant sensors in `FD001`: `sensor_5`, `sensor_10`, and `sensor_16` each have a single unique value (`nunique == 1`) with ~`1e-17`–`1e-15` IEEE-754 float noise in raw `.std()`; `scripts/eda.py` clamps `nunique <= 1` channels to exact `0.0` for clean plotting and JSON reporting.
