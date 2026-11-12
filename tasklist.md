# AeroGuard — Master Task List

**Progress: 62 / 62 done** · Today's plan starts 11 Nov 2026 · Final submission **Sun 06 Dec 2026** · Demo 07–09 Dec 2026

## How this file works (read first)

- Agents: follow `AGENTS.md` §3. Each chat runs one task with three roles: an **orchestrator** picks it with
  `python scripts/tasks.py next`, a **builder** subagent implements it, a **verifier** subagent checks it
  independently, and the orchestrator marks it done with `python scripts/tasks.py done <ID> --note "..."`.
  Never edit task markers, the progress counter or completion notes by hand.
- Markers: `[ ]` pending · `[x]` done · `[!]` blocked (reason in its Completion note). A check the agent cannot do
  itself (e.g. visual review without a browser) does **not** block: the agent completes the task and adds an item to
  `docs/HUMAN_REVIEW.md`, which the examiner-review task T056 clears.
- Audit tasks (`T017a`, `T028a`, `T043a`) re-verify earlier work; they may reopen a task (`[x]` → `[ ]`).
- Don't read this whole file every time. Read this header, then print your task with
  `python scripts/tasks.py show <ID>` and read that section completely.
- Every remaining task is AGENT-owned. The only HUMAN task (T004, team details) is already done. The two steps
  that only students can do, uploading to Google Classroom and presenting live, are listed in `docs/FINAL_HANDOFF.md`
  (T059).
- A blocked task (`[!]`) is retried once automatically in the next chat. After 2 blocked attempts, `tasks.py next`
  skips it, and later tasks that depend on it report `STALLED`.
- All commands run from the repository root in PowerShell. `PY` below always means `.\.venv\Scripts\python.exe`
  — type the full path, e.g. `.\.venv\Scripts\python.exe -m pytest -q`.
- **Global gates** for every task (from T003 onwards): `.\.venv\Scripts\python.exe -m pytest -q` passes and
  `.\.venv\Scripts\python.exe -m ruff check .` passes.
- "SPEC §n" = section n of `docs/SPEC.md`. Constants and file names there are binding.

## Phase overview

| Phase | Tasks | Target window | Outcome |
|---|---|---|---|
| 0 · Setup | T001–T005 | 11–12 Nov | Repo, venv, config, team info, README |
| 1 · Data | T006–T012 | 12–14 Nov | Raw data, loaders, splits, windows, features, EDA |
| 2 · Metrics & baselines | T013–T017a | 14–16 Nov | Metrics, mean/Ridge/LightGBM (+quantile), audit 1 |
| 3 · Core CNN | T018–T022 | 16–19 Nov | Quantile 1D-CNN trained (3 seeds), evaluated, ablation |
| 4 · Uncertainty & decisions | T023–T028a | 19–22 Nov | CQR calibration, decision rule, policy simulation, summary, audit 2 |
| 5 · Stress tests & XAI | T029–T033 | 22–25 Nov | Cross-condition (zero-shot + regime-aware), SHAP, CNN importance |
| 6 · Streamlit app | T034–T043a | 24–30 Nov | Inference layer, 4-tab app, uploads, QA, audit 3 |
| 7 · Testing & deploy | T044–T049 | 30 Nov–02 Dec | Reproducibility, evidence, code quality, deployment, screenshots |
| 8 · Report & slides | T050–T056 | 02–04 Dec | Report (.docx), slides (.pptx), viva prep, demo script |
| 9 · Submission | T057–T059 | 04–06 Dec | Audit, zip, rehearsal, GCR submission |

---

# Phase 0 · Setup

### [x] T001 · Initialise git repository and project skeleton
- **Owner:** AGENT · **Target:** 11 Nov · **Depends on:** none · **Priority:** Must
- **Goal:** A version-controlled repository with the folder layout from AGENTS.md §12.
- **Steps:**
  1. Run `git init -b main` in the repository root (skip if `.git` already exists).
  2. Create `.gitignore` containing at least: `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`,
     `.ruff_cache/`, `.coverage`, `htmlcov/`, `dist/`, `report/build/`, `*.zip`, `data/raw/_downloads/`,
     `.ipynb_checkpoints/`, `.DS_Store`, `Thumbs.db`, `.streamlit/secrets.toml`.
  3. Create directories with a `.gitkeep` file where empty: `aeroguard/models/`, `aeroguard/ui/`, `scripts/`,
     `tests/`, `data/raw/`, `data/processed/`, `data/sample/`, `models/fd001/`, `models/fd002_regime/`,
     `reports/metrics/`, `reports/figures/`, `reports/tables/`, `reports/screenshots/`, `report/`, `slides/`.
  4. Create empty-but-documented package files: `aeroguard/__init__.py` (module docstring + `__version__ = "1.0.0"`),
     `aeroguard/models/__init__.py`, `aeroguard/ui/__init__.py` (docstrings only).
  5. Confirm `docs/DECISIONS.md`, `docs/AGENT_LOG.md` and `docs/TEAM.md` exist (created during
     project setup); do not modify them except appending your log entry.
  6. Do **not** commit. The orchestrator makes the first commit after verification. That commit intentionally
     includes the existing docs (AGENTS.md, tasklist.md, docs/, scripts/tasks.py).
- **Acceptance criteria:**
  - [x] `.git` exists (`git rev-parse --is-inside-work-tree` prints `true`) on branch `main`.
  - [x] All directories above exist; `.gitignore` contains all listed patterns.
  - [x] `git status --short` lists the new files and nothing ignored (no `.venv`, no caches).
- **Verify:**
  ```powershell
  git log --oneline -n 3
  git status --short
  Get-ChildItem -Directory -Recurse -Depth 1 | Select-Object FullName
  ```
- **Completion note:** 11 Nov 2026 — Git repository initialised on branch main, directory skeleton and .gitignore verified with all 15 required patterns, and aeroguard package imports cleanly with version 1.0.0.

### [x] T002 · Python virtual environment and pinned requirements
- **Owner:** AGENT · **Target:** 11 Nov · **Depends on:** T001 · **Priority:** Must
- **Goal:** A working `.venv` with all libraries, **CUDA PyTorch for the local RTX 5060 GPU**, and pinned requirement
  files (CPU torch for cloud deployment).
- **Steps:**
  1. Prefer Python 3.12 if installed (`py -0` lists versions): `py -V:3.12 -m venv .venv`. Otherwise use the
     default interpreter: `python -m venv .venv` (currently Python 3.14 on this machine).
  2. Upgrade pip: `.\.venv\Scripts\python.exe -m pip install --upgrade pip`.
  3. Install **CUDA** PyTorch. The GPU is an NVIDIA GeForce RTX 5060 Laptop (Blackwell, compute capability 12.0 =
     `sm_120`, 8 GB); it needs a CUDA 12.8 or newer build:
     `.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128`
     (if that index has no wheel for this Python version, try `.../whl/cu129`, then `.../whl/cu130`).
     Then check: `torch.cuda.is_available()` is True and `'sm_120' in torch.cuda.get_arch_list()`. If CUDA does not
     work after trying the three indexes, install the CPU build instead
     (`--index-url https://download.pytorch.org/whl/cpu`), record this in `docs/DECISIONS.md`, and continue — the
     project trains fine on CPU, only slower.
  4. Install runtime libs: `numpy pandas scipy scikit-learn lightgbm shap matplotlib plotly streamlit joblib`.
  5. Install dev libs: `pytest pytest-cov ruff python-pptx pypandoc_binary`.
  6. If any install fails on Python 3.14 (e.g. `shap`/`numba`/`llvmlite` has no wheel): delete `.venv`, install
     Python 3.12 yourself with the Python Install Manager (`py install 3.12`, a per-user install with no admin rights
     needed), recreate the venv with `py -V:3.12 -m venv .venv`, and repeat steps 2–5. Record this in
     `docs/DECISIONS.md`. Do not try to compile packages from source.
  7. Write `requirements.txt` (runtime, used by Streamlit Cloud) with the **installed** versions:
     first line `--extra-index-url https://download.pytorch.org/whl/cpu`, then one `name==version` per runtime
     package. For torch write the version **without** any local suffix (`+cu128`/`+cpu`), e.g. `torch==2.9.1`:
     locally pip accepts the installed CUDA build, while Streamlit Cloud installs the CPU build from the extra index.
  8. Write `requirements-dev.txt`: first line `-r requirements.txt`, then pinned dev packages.
  9. Create `scripts/check_env.py`: prints Python version and each package version; runs a tiny torch matmul on CPU
     **and**, if CUDA is available, on `cuda` (prints GPU name, CUDA version, arch list); a tiny LightGBM fit on 50
     random rows; `import shap`; `import streamlit`; exits with code 1 and a clear message if anything fails, else
     prints `ENV OK (device: cuda|cpu)`.
  10. Write `docs/ENVIRONMENT.md`: Python version, torch version + CUDA build, GPU name, how to recreate the venv.
- **Acceptance criteria:**
  - [x] `.venv` exists and is git-ignored.
  - [x] `requirements.txt` and `requirements-dev.txt` exist with exact pins matching `pip freeze`.
  - [x] `scripts/check_env.py` prints `ENV OK (device: cuda)` — or `cpu` with the fallback recorded in DECISIONS.md.
  - [x] Python version, torch build and GPU status are recorded in the log entry and `docs/ENVIRONMENT.md`.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe --version
  .\.venv\Scripts\python.exe scripts\check_env.py
  .\.venv\Scripts\python.exe -m pip freeze | Select-String -Pattern "torch|lightgbm|shap|streamlit|pandas"
  ```
- **Completion note:** 11 Nov 2026 — Virtual environment .venv created with Python 3.14.6, torch==2.11.0+cu128 (CUDA 12.8) on NVIDIA GeForce RTX 5060 Laptop GPU (sm_120, torch.cuda.is_available()=True), pinned requirements verified, and scripts/check_env.py passed with ENV OK (device: cuda).

### [x] T003 · Tooling config, `config.py`, `utils.py` and first tests
- **Owner:** AGENT · **Target:** 11 Nov · **Depends on:** T002 · **Priority:** Must
- **Goal:** Central constants/paths (SPEC §3), seeding and JSON helpers, lint + test configuration.
- **Steps:**
  1. Create `pyproject.toml`:
     - `[project]` name `aeroguard`, version `1.0.0`, `requires-python = ">=3.11"`.
     - `[tool.ruff]` `line-length = 100`, `target-version = "py311"`, `extend-exclude = [".venv", "report/build", "dist"]`.
     - `[tool.ruff.lint]` `select = ["E", "F", "W", "I", "B", "UP", "N", "D"]`, `ignore = ["D105", "D107"]`;
       `[tool.ruff.lint.pydocstyle] convention = "google"`; `[tool.ruff.lint.per-file-ignores]` `"tests/*" = ["D"]`.
     - `[tool.pytest.ini_options]` `testpaths = ["tests"]`, `pythonpath = ["."]`, `addopts = "-ra"`,
       `markers = ["slow: long-running test"]`.
  2. Create `aeroguard/config.py` containing **every** constant and path from SPEC §3 exactly (names and values),
     plus `RAW_COLUMNS` (the 26 names of SPEC §4), `SENSOR_INFO` (dict sensor column → (symbol, description, unit)
     from SPEC §4), `SUBSETS = ("FD001", "FD002", "FD003", "FD004")`, `EXPECTED_ROWS` (dict from the SPEC §4 table:
     `{"FD001": {"train": 20631, "test": 13096, "train_engines": 100, "test_engines": 100}, ...}`), and
     `FIG_DPI = 150`. `ROOT = Path(__file__).resolve().parent.parent`.
  3. Create `aeroguard/utils.py` with: `set_seed(seed: int) -> None` (random, numpy, torch incl.
     `torch.cuda.manual_seed_all`, `PYTHONHASHSEED`, `torch.backends.cudnn.deterministic = True`,
     `torch.backends.cudnn.benchmark = False`); `get_device(prefer_gpu: bool = True) -> torch.device` (`cuda` if
     available and preferred, else `cpu`; env var `AEROGUARD_DEVICE=cpu` forces CPU);
     `save_json(obj, path)` (creates parent dirs, `indent=2`, converts numpy scalars/arrays and Paths);
     `load_json(path)`; `update_json(path, updates: dict)` (load-merge-save, creating the file if missing);
     `round_floats(obj, ndigits=4)` (recursive); `timestamp()` ISO string; `ensure_dir(path)`.
  4. Create `tests/test_config.py`: checks WINDOW == 30, RUL_CAP == 125, QUANTILES sorted with 0.5 at
     MEDIAN_INDEX, len(FEATURES_14) == 14 and no dropped sensor appears in it, thresholds ordered, ACTIONS has 3
     entries each with a color, RAW_COLUMNS has 26 unique names, paths are under ROOT.
  5. Create `tests/test_utils.py`: round-trip `save_json`/`load_json` with numpy values in a tmp_path; `update_json`
     merges keys; `set_seed` makes `numpy.random.rand()` and `torch.rand(1)` reproducible.
- **Acceptance criteria:**
  - [x] `config.py` matches SPEC §3 exactly (agent must diff values against SPEC by reading both).
  - [x] pytest and ruff gates pass.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -c "import aeroguard.config as c; print(c.WINDOW, c.RUL_CAP, c.QUANTILES, len(c.FEATURES_14), c.ROOT)"
  .\.venv\Scripts\python.exe -m pytest -q
  .\.venv\Scripts\python.exe -m ruff check .
  ```
- **Completion note:** 11 Nov 2026 — Tooling configuration in pyproject.toml, all SPEC §3–§4 constants and paths in aeroguard/config.py, utility helpers in aeroguard/utils.py, and 13 unit tests pass both pytest (13 passed) and ruff gates.

### [x] T004 · Fill in team details (HUMAN)
- **Owner:** HUMAN · **Target:** 12 Nov · **Depends on:** none · **Priority:** Must (blocks T050, T054, T058)
- **Goal:** Personal details needed by the report title page, slides, app About tab and zip name.
- **Steps (team):** Open `docs/TEAM.md` and replace every `TODO` (group id, member names, roll numbers, section,
  instructor, role split). The URL rows are filled in T048; the contribution statement is written by the team
  in T056.
- **Acceptance criteria:**
  - [x] No `TODO` remains in `docs/TEAM.md` except the two URL rows (T048) and the contribution statement (T056).
- **Verify:** `Select-String -Path docs\TEAM.md -Pattern "TODO"` returns only those three lines.
- **Completion note:** 11 Nov 2026 — group 10, SE-A, 3 members and instructors entered by the team.

### [x] T005 · Initial README
- **Owner:** AGENT · **Target:** 12 Nov · **Depends on:** T003 · **Priority:** Should
- **Goal:** A README that explains the project and how to set it up (updated at the end in T057).
- **Steps:**
  1. Write `README.md` with sections: Title + one-line pitch; Problem (3–4 sentences, from SPEC §1); Approach
     (bullet list: quantile 1D-CNN, CQR, cost-aware rule, LightGBM/Ridge baselines, K-Means regime track);
     Data note (simulated NASA C-MAPSS); Setup (Windows PowerShell: create venv, install `requirements-dev.txt`);
     Usage (placeholders: download data, run pipeline `scripts/run_all.py`, run app); Project structure (tree from
     AGENTS.md §12); Results (placeholder line "See reports/tables/ — filled in T057"); Team (link to docs/TEAM.md);
     Disclaimer.
  2. No metric numbers yet.
- **Acceptance criteria:**
  - [x] README renders as valid Markdown, contains every section above, and every command shown is correct
    for PowerShell.
- **Verify:** `Select-String -Path README.md -Pattern "## "` lists all sections.
- **Completion note:** 11 Nov 2026 — Initial README.md passes verification with all 9 required sections, exact repository tree match with AGENTS.md §12, 4 valid relative links, valid PowerShell commands, 0 metric numbers, and green gates (pytest 13 passed, ruff All checks passed!).

---

# Phase 1 · Data

### [x] T006 · Dataset download and verification script
- **Owner:** AGENT · **Target:** 12 Nov · **Depends on:** T003 · **Priority:** Must
- **Goal:** All 12 C-MAPSS text files in `data/raw/`, verified against SPEC §4.
- **Steps:**
  1. Create `scripts/download_data.py` (argparse: `--force`, `--verify-only`):
     - If all 12 files already exist and verify → print `DATA OK` and exit 0 (idempotent).
     - Otherwise try sources in order, with `urllib.request` and a 60 s timeout:
       (a) `https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip`
       (the archive may contain a nested `CMAPSSData.zip`; extract recursively);
       (b) raw GitHub mirror `https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master/<file>` (then `main`).
     - Save downloads to `data/raw/_downloads/` (git-ignored). Extract **only** the 12 expected `.txt` filenames
       (match by basename; never use archive paths → prevents path traversal) plus `readme.txt` if present.
     - Verify: each train/test file parses with `sep=r"\s+"` into exactly 26 columns, row counts and engine counts
       equal `EXPECTED_ROWS`; RUL files have one column and `test_engines` rows. Print a verification table.
     - On total failure print manual instructions: download from Kaggle `behrad3d/nasa-cmaps` or the NASA
       portal, place the 12 files in `data/raw/`, re-run with `--verify-only`. Exit 1.
  2. Create `data/raw/DATA_SOURCE.md`: dataset name, citation (SPEC §17 refs 1–2), source URL actually used,
     download date, file list with row counts, note "simulated data, public NASA dataset".
  3. Run the script. If both sources fail, use web search to find another public mirror of the original C-MAPSS text
     files (e.g. another GitHub copy of `train_FD001.txt` and the other 11 files) and add it as source (c). Accept a
     mirror **only** if every file passes the row/engine/column verification exactly. Never use Kaggle, because it
     needs a login. Mark `[!]` only if no verified source exists.
- **Acceptance criteria:**
  - [x] 12 files present in `data/raw/`; script `--verify-only` prints `DATA OK`.
  - [x] Row counts printed match SPEC §4 exactly (no edits to expected numbers).
  - [x] `data/raw/_downloads/` is ignored by git; the 12 `.txt` files are **not** ignored (they are committed).
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\download_data.py --verify-only
  git status --short data
  ```
- **Completion note:** 11 Nov 2026 — All 12 NASA C-MAPSS raw files (160,359 train rows / 709 train engines and 104,897 test rows / 707 test engines across FD001–FD004) are verified in data/raw/ via scripts/download_data.py --verify-only (DATA OK), data/raw/_downloads/ is git-ignored, and both pytest (13 passed) and ruff (All checks passed!) pass.

### [x] T007 · Data loaders and RUL targets (`aeroguard/data.py`)
- **Owner:** AGENT · **Target:** 13 Nov · **Depends on:** T006 · **Priority:** Must
- **Goal:** Implement SPEC §5 and the `data.py` signatures of SPEC §13 (except splits, done in T008).
- **Steps:**
  1. `load_raw(subset, split)`: validate inputs, read with `sep=r"\s+"`, `header=None`, assign `RAW_COLUMNS`,
     cast `engine_id`, `cycle` to int, sort by `engine_id, cycle`, reset index. Raise `FileNotFoundError` with a
     hint to run `scripts/download_data.py` if missing.
  2. `load_test_rul(subset)`: Series indexed by engine_id 1..N, name `rul_last`.
  3. `add_train_targets(df, cap)`: `rul_raw = max_cycle − cycle`, `rul = min(rul_raw, cap)`, both int.
  4. `add_test_targets(df, rul_last, cap)`: `rul_raw = rul_last[engine] + (last_cycle − cycle)`, `rul = min(…, cap)`.
  5. `tests/test_data.py`: shapes/counts for FD001 train/test match `EXPECTED_ROWS`; no NaNs; cycles start at 1 and
     increase by 1 within each engine; `rul_raw` is 0 at each training engine's last cycle; capped values never
     exceed 125; hand-built 3-engine toy frame gives the exact expected targets; test-target alignment on a toy
     example (last cycle gets `rul_last`, earlier cycles larger); FD001 train lifetimes min 128 / max 362
     (assert, and if it fails investigate the loader — do not change the numbers).
- **Acceptance criteria:**
  - [x] All functions have docstrings and type hints; tests pass; ruff clean.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_data.py -q
  .\.venv\Scripts\python.exe -c "from aeroguard.data import *; d=add_train_targets(load_raw('FD001','train')); print(d.shape, d.rul.max(), d.groupby('engine_id').cycle.max().describe())"
  ```
- **Completion note:** 11 Nov 2026 — Raw C-MAPSS loaders and RUL target builders in aeroguard/data.py match SPEC §5 and §13, FD001 train returns shape (20631, 28) with max capped RUL 125 and engine lifetimes min 128 / max 362 cycles, and all 20 pytest tests (7 in tests/test_data.py) and ruff checks pass.

### [x] T008 · Engine-level train / val / calib split
- **Owner:** AGENT · **Target:** 13 Nov · **Depends on:** T007 · **Priority:** Must
- **Goal:** Leak-free split by engine id (SPEC §6), persisted to JSON.
- **Steps:**
  1. In `data.py` add `split_engines`, `save_splits`, `load_splits`, `filter_engines` (SPEC §13).
     Algorithm: `ids = sorted(unique)`; `perm = np.random.default_rng(seed).permutation(ids)`;
     `n_train = round(0.70 n)`, `n_val = round(0.15 n)`, rest calib; each list sorted.
  2. Add `get_splits(subset) -> dict` that loads `data/processed/splits_<subset lower>.json` if it exists, else creates
     and saves it (so all later tasks share identical splits).
  3. Generate `data/processed/splits_fd001.json` and `splits_fd002.json`.
  4. `tests/test_splits.py`: disjoint, union equals all ids, sizes 70/15/15 for FD001 and 182/39/39 for FD002,
     deterministic (two calls equal), `filter_engines` returns only requested ids, saved file round-trips.
- **Acceptance criteria:**
  - [x] Both split files exist, committed, and tests pass.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_splits.py -q
  .\.venv\Scripts\python.exe -c "from aeroguard.data import get_splits; s=get_splits('FD001'); print({k: len(v) for k, v in s.items()})"
  ```
- **Completion note:** 11 Nov 2026 — Engine-level split utilities in aeroguard/data.py match SPEC §6 and §13, persisted splits_fd001.json (70/15/15) and splits_fd002.json (182/39/39) are verified on disk and trackable in git, and all 26 pytest tests (6 in tests/test_splits.py) and ruff checks pass.

### [x] T009 · Scaling and sliding windows (`aeroguard/preprocessing.py`)
- **Owner:** AGENT · **Target:** 13 Nov · **Depends on:** T008 · **Priority:** Must
- **Goal:** Implement SPEC §7 items 3 and 5.
- **Steps:**
  1. `fit_scaler(df, features)` → `StandardScaler` fitted on `df[features]`.
  2. `apply_scaler(df, scaler, features)` → copy with scaled feature columns (float32), other columns untouched.
  3. `make_windows(df, features, window, label_col, last_only)`: iterate per engine (groupby, sorted by cycle);
     build windows with replicate left-padding; vectorise per engine with numpy (e.g. pad the engine array with
     `window−1` copies of the first row, then use `numpy.lib.stride_tricks.sliding_window_view`). Return
     `X` float32 `(N, window, F)`, `y` float32 (or NaN array when `label_col` is None / missing), `meta` with
     `engine_id, cycle`. `last_only=True` → one window per engine.
  4. `tests/test_preprocessing.py`: (a) scaler fitted on train only — fitting on a toy train frame and applying to a
     shifted test frame gives the expected non-zero mean; (b) toy engine with 5 cycles and window 3 gives windows
     `[r1,r1,r1]`, `[r1,r1,r2]`, `[r1,r2,r3]`, `[r2,r3,r4]`, `[r3,r4,r5]` and labels at the last row;
     (c) windows never mix engines (two toy engines); (d) FD001 train all-cycle windows count == number of rows;
     (e) `last_only` count == number of engines and its window ends at the last cycle; (f) dtype float32.
- **Acceptance criteria:**
  - [x] Building FD001 train windows takes < 5 s; tests pass.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_preprocessing.py -q
  ```
- **Completion note:** 11 Nov 2026 — Scaling and per-engine vectorised sliding-window preprocessing in `aeroguard/preprocessing.py` matches SPEC §7 and §13, builds all 20,631 FD001 train windows of shape `(20631, 30, 14)` (`float32`) in 0.0512 s (< 5 s), and passes all pytest (6/6 task tests, 32/32 full suite) and ruff checks.

### [x] T010 · Tabular window features (`aeroguard/features.py`)
- **Owner:** AGENT · **Target:** 13 Nov · **Depends on:** T009 · **Priority:** Must
- **Goal:** SPEC §7.6 — 56 summary features per window for Ridge/LightGBM.
- **Steps:**
  1. `window_features(X, feature_names)` → DataFrame with columns ordered feature-major:
     `sensor_2_mean, sensor_2_std, sensor_2_slope, sensor_2_last, sensor_3_mean, …`.
     Slope: closed-form least squares with x = 0..W−1 (vectorised over N and F, no Python loop over windows).
  2. `feature_columns(feature_names) -> list[str]` helper returning the column order.
  3. `tests/test_features.py`: a window that is a perfect line `2x + 1` gives slope 2, mean, last, std as hand-computed;
     constant window → std 0, slope 0; output shape `(N, 4F)`; column order as specified.
- **Acceptance criteria:**
  - [x] Tests pass; features for all FD001 train windows computed in < 2 s.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_features.py -q
  ```
- **Completion note:** 11 Nov 2026 — Vectorised tabular window feature extraction in `aeroguard/features.py` matches SPEC §7.6 and §13, extracts 56 feature-major summary columns across all 20,631 FD001 train windows in 0.1001 s (< 2 s), and passes all pytest (5/5 task tests, 37/37 full suite) and ruff checks.

### [x] T011 · Prepared dataset builder (`aeroguard/datasets.py`)
- **Owner:** AGENT · **Target:** 14 Nov · **Depends on:** T010 · **Priority:** Must
- **Goal:** One call that returns every split ready for modelling (standard track), shared by all training tasks.
- **Steps:**
  1. Implement `PreparedData` dataclass (SPEC §13): `subset`, `fit_on`, `features`, `scaler`, and `splits` dict with keys
     `train`, `val`, `calib` (all-cycle windows of those engines from `fit_on` train file), `test` (last-window per
     engine of `subset` test file), `test_all` (all-cycle windows of the test file). Each split is a dict with
     `X`, `y` (capped), `y_uncapped`, `meta`. Add methods `tabular(split) -> pd.DataFrame` (cached) and
     `holdout() -> dict` (val ∪ calib concatenated).
  2. `build_standard_dataset(subset="FD001", fit_on="FD001")`: load + targets, splits from `get_splits(fit_on)`,
     scaler fitted on train-split rows only (`FEATURES_14`), windows per split.
  3. `tests/test_datasets.py`: FD001 split sizes (windows) add up to train-file rows for train/val/calib;
     `test` has 100 windows; engine ids in train/val/calib are disjoint; scaled train features have mean ≈ 0 and
     std ≈ 1 (tolerance 1e-3) while val means are **not** forced to 0; `y` ≤ 125; `test` `y_uncapped` equals the RUL
     file values. Mark the dataset fixture `scope="module"` to keep tests fast.
- **Acceptance criteria:**
  - [x] `build_standard_dataset()` runs in < 10 s; tests pass.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_datasets.py -q
  .\.venv\Scripts\python.exe -c "from aeroguard.datasets import build_standard_dataset as b; p=b(); print({k: v['X'].shape for k, v in p.splits.items()})"
  ```
- **Completion note:** 11 Nov 2026 — Prepared dataset builder in `aeroguard/datasets.py` (`PreparedData` and `build_standard_dataset`) matches SPEC §6, §7, and §13, runs in 0.2054 s (< 10 s) producing FD001 splits `train=(14407, 30, 14)`, `val=(3160, 30, 14)`, `calib=(3064, 30, 14)`, `test=(100, 30, 14)`, and `test_all=(13096, 30, 14)`, and passes all pytest (5/5 task tests, 42/42 full suite) and ruff gates.

### [x] T012 · Exploratory data analysis and dataset documentation
- **Owner:** AGENT · **Target:** 14 Nov · **Depends on:** T008 · **Priority:** Must
- **Goal:** Evidence for the dataset chapter: figures, summary JSON, and `docs/DATASET.md`.
- **Steps:**
  1. Create `scripts/eda.py` (uses only train data + splits; never fits anything on test) producing:
     - `reports/figures/eda_lifetimes_fd001.png` — histogram of FD001 train engine lifetimes.
     - `reports/figures/eda_sensor_trends_fd001.png` — 14 subplots (FEATURES_14) of raw sensor value vs. cycles-to-failure
       (`rul_raw`, x-axis reversed) for 5 training engines.
     - `reports/figures/eda_sensor_std_fd001.png` — bar chart (log y) of each of the 21 sensors' std on the train split,
       dropped sensors highlighted, threshold line at 0.01.
     - `reports/figures/eda_rul_correlation_fd001.png` — Pearson correlation of each FEATURES_14 sensor with capped RUL.
     - `reports/figures/eda_rul_target.png` — raw vs. capped RUL for one engine.
     - `reports/figures/eda_settings_fd001_vs_fd002.png` — scatter of setting_1 vs setting_2 (FD001 one blob vs FD002
       six clusters; sample 5000 rows each).
  2. `reports/metrics/eda_summary.json`: per subset row/engine counts, FD001 lifetime stats (min/mean/median/max),
     sensor std table, list of sensors with std < 0.01 (must equal `FD001_DROP_SENSORS`; if not, record in
     DECISIONS.md and keep the config list from SPEC — never change config silently), correlations, test RUL stats.
  3. Write `docs/DATASET.md` (report-ready prose, ~800–1200 words): source & citation, simulation nature, the four
     subsets table, column/sensor dictionary (from SPEC §4), target definition and capping rationale, sensor
     selection with evidence (cite figure + JSON), normalisation, windowing & padding, splits, limitations (SPEC §4
     list). Reference figures by file name. Numbers must be copied from `eda_summary.json`.
- **Acceptance criteria:**
  - [x] 6 figures exist with titles, labels and legends; JSON exists; dropped-sensor check matches config.
  - [x] `docs/DATASET.md` covers source, features, target, preprocessing and limitations (course requirement).
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\eda.py
  Get-ChildItem reports\figures\eda_*.png | Select-Object Name, Length
  .\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/eda_summary.json')); print(d.keys())"
  ```
- **Completion note:** 11 Nov 2026 — Exploratory data analysis in `scripts/eda.py` and dataset documentation in `docs/DATASET.md` pass all checks, generating `reports/metrics/eda_summary.json` (FD001 train-split low-variance sensors `[1, 5, 6, 10, 16, 18, 19]` matching `FD001_DROP_SENSORS`, `100` FD001 lifetimes `128–362` cycles with mean `206.31`) and 6 readable 150-dpi figures while passing pytest (`42 passed`) and ruff (`All checks passed!`).

---

# Phase 2 · Metrics & baselines

### [x] T013 · Evaluation metrics (`aeroguard/metrics.py`)
- **Owner:** AGENT · **Target:** 14 Nov · **Depends on:** T003 · **Priority:** Must
- **Goal:** SPEC §11 point and interval metrics, exactly as defined.
- **Steps:**
  1. Implement `rmse, mae, nasa_score_sum, nasa_score_mean, late_rate, coverage, mean_width, pinball,
     point_metrics, interval_metrics` (SPEC §13). Inputs converted with `np.asarray(float)`; raise `ValueError` on
     shape mismatch or empty input. `late_rate` returns a fraction. `point_metrics` returns dict with `n, rmse, mae,
     nasa_score_sum, nasa_score_mean, late_rate` (+ `rmse_uncapped` if given). `interval_metrics` → `coverage,
     mean_width`.
  2. `tests/test_metrics.py` with hand-computed cases: rmse([0,0],[3,4]) = sqrt(12.5); NASA d = −13 → e−1;
     d = +10 → e−1; d = 0 → 0; sum vs mean; late rate of d = [−1, 0, 2] → 1/3 (d = 0 is **not** late);
     coverage boundaries inclusive; pinball for τ = 0.1: y=1, ŷ=0 → 0.1 and y=0, ŷ=1 → 0.9; errors on mismatched shapes.
- **Acceptance criteria:**
  - [x] All formulas match SPEC §11 exactly; tests pass.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_metrics.py -q
  ```
- **Completion note:** 11 Nov 2026 — Evaluation metrics module aeroguard/metrics.py implements all 10 SPEC §11/§13 functions accurately, passing all 7 tests in tests/test_metrics.py, all 49 tests in the full suite, and ruff with 0 findings.

### [x] T014 · Evaluation records and plotting helpers
- **Owner:** AGENT · **Target:** 15 Nov · **Depends on:** T013 · **Priority:** Must
- **Goal:** Uniform metric records/JSON files and reusable figures for all models.
- **Steps:**
  1. `aeroguard/evaluation.py`: `make_record(model, subset, split, y, yhat, lo=None, hi=None, Q=None,
     y_uncapped=None, **extra) -> dict` (SPEC §12 schema, rounded to 4 dp); `save_metrics(name, payload)` writes
     `reports/metrics/<name>.json` with `created` timestamp; `load_metrics(name)`; `records_to_markdown(records,
     columns, headers=None, pct_columns=()) -> str` (GitHub table; fractions in `pct_columns` shown as `xx.x %`);
     `save_table(name, markdown)` → `reports/tables/<name>.md`.
  2. `aeroguard/plotting.py` (Agg backend): `plot_pred_vs_true(y, yhat, title, path)` with y = x line;
     `plot_error_hist(errors, title, path)` with vertical line at 0 and "late →" annotation;
     `plot_engine_trajectory(ax, cycles, true_rul, q50, lo=None, hi=None, decision=None)` that draws thresholds
     at 15 and 40 using ACTION_COLORS; `savefig(fig, path)` (dpi FIG_DPI, tight layout, closes fig).
  3. `tests/test_evaluation.py`: record keys and rounding; markdown table has header + n rows; pct formatting;
     plot functions create non-empty PNG files in tmp_path.
- **Acceptance criteria:**
  - [x] Tests pass; helpers documented.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_evaluation.py -q
  ```
- **Completion note:** 11 Nov 2026 — Evaluation record/table helpers in aeroguard/evaluation.py and headless Agg plotting helpers in aeroguard/plotting.py match T014 and SPEC §12, passing 5/5 task tests, 54/54 full-suite pytest tests, and ruff with 0 findings.

### [x] T015 · Mean and Ridge baselines (`aeroguard/train_baselines.py`)
- **Owner:** AGENT · **Target:** 15 Nov · **Depends on:** T011, T014 · **Priority:** Must
- **Goal:** Performance floor (M0) and linear baseline (M1); also persist the FD001 scaler.
- **Steps:**
  1. `aeroguard/models/baselines.py`: `MeanBaseline` (fit stores mean of y; predict returns constant) and
     `fit_ridge(X_tab_train, y_train, X_tab_val, y_val, alphas=(0.1, 1, 10, 100)) -> (model, grid_results)` choosing
     alpha by val RMSE.
  2. `aeroguard/train_baselines.py` CLI (`python -m aeroguard.train_baselines`): build FD001 dataset; save
     `models/fd001/scaler.joblib`; write `models/fd001/metadata.json` via `update_json` (features, window, cap,
     split sizes, library versions, timestamp); fit both models; save `models/fd001/ridge.joblib`; evaluate on
     `val`, `test` (as split name `test_last`) and `test_all` → `reports/metrics/baselines_fd001.json`
     `{"records": [...], "ridge_grid": [...]}`; print a results table.
  3. `tests/test_baselines.py`: MeanBaseline predicts the mean; ridge on a toy linear problem recovers low error.
- **Acceptance criteria:**
  - [x] Files exist; FD001 `test_last` RMSE values printed and stored. Compare with SPEC §11 sanity ranges and
    comment in the log (do not tune on test).
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m aeroguard.train_baselines
  .\.venv\Scripts\python.exe -m pytest tests\test_baselines.py -q
  ```
- **Completion note:** 11 Nov 2026 — Mean and Ridge baselines in aeroguard/models/baselines.py and aeroguard/train_baselines.py persist FD001 artifacts and pass all checks (FD001 test_last RMSE: mean_baseline=41.9148 inside SPEC §11 35-50, ridge alpha=0.1=16.1956 vs SPEC §11 17-26 due to 56 window features with zero leakage; pytest 59 passed, ruff All checks passed!).

### [x] T016 · LightGBM point benchmark (`aeroguard/train_lgbm.py`)
- **Owner:** AGENT · **Target:** 16 Nov · **Depends on:** T015 · **Priority:** Must
- **Goal:** Strong tabular benchmark M2 (SPEC §8) with a small validation grid.
- **Steps:**
  1. `aeroguard/models/lgbm.py`: `fit_lgbm_point(Xtr, ytr, Xval, yval, params) -> LGBMRegressor` (early stopping on
     val via `lightgbm.early_stopping(100, verbose=False)`); `grid_search_lgbm(...) -> (best_model, best_params,
     grid_results)` over SPEC grid; `save_booster(model, path)` / `load_booster(path) -> lightgbm.Booster`.
  2. `aeroguard/train_lgbm.py` CLI: build FD001 dataset; tabular features; grid search (val RMSE); save
     `models/fd001/lgbm_point.txt`; evaluate `val`, `test_last`, `test_all`; write
     `reports/metrics/lgbm_fd001.json` `{"best_params", "best_iteration", "grid", "records"}`; figures
     `lgbm_pred_vs_true_fd001.png`, `lgbm_feature_importance_fd001.png` (top 20 by gain).
  3. `tests/test_lgbm.py`: fit on a small synthetic dataset; saved booster reloads and predicts identically.
- **Acceptance criteria:**
  - [x] Model + JSON + 2 figures exist; runtime < 5 min; test RMSE logged vs sanity range.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m aeroguard.train_lgbm
  .\.venv\Scripts\python.exe -m pytest tests\test_lgbm.py -q
  ```
- **Completion note:** 11 Nov 2026 — LightGBM point benchmark (`M2`) passes all checks on FD001 in 1.94 s (`num_leaves=15`, `min_child_samples=50`, `best_iteration=115`, `val` RMSE `12.5136`, `test_last` RMSE `13.3045` inside SPEC §11 `13–18` range, `test_all` RMSE `12.5881`), with `5/5` task tests, `64/64` full pytest tests, and `ruff` clean.

### [x] T017 · LightGBM quantile models (interval benchmark)
- **Owner:** AGENT · **Target:** 16 Nov · **Depends on:** T016 · **Priority:** Must
- **Goal:** M2q — q10/q50/q90 LightGBM models for a fair interval comparison with the CNN.
- **Steps:**
  1. In `models/lgbm.py` add `fit_lgbm_quantiles(Xtr, ytr, Xval, yval, params, alphas=(0.1, 0.5, 0.9)) -> dict[float, model]`
     (objective `quantile`, early stopping on val with metric `quantile`), and `predict_lgbm_quantiles(models, X) ->
     np.ndarray (N, 3)` sorted per row.
  2. Extend `train_lgbm` CLI with `--quantile` (default on): save `lgbm_q10.txt`, `lgbm_q50.txt`, `lgbm_q90.txt`;
     add records with `model="lgbm_quantile"` containing point metrics of q50 plus raw (uncalibrated) `coverage` and
     `mean_width` of [q10, q90] for `val`, `test_last`, `test_all` into `lgbm_fd001.json` (keep the point records).
  3. Extend `tests/test_lgbm.py`: quantile predictions are sorted and q10 ≤ q90 on synthetic data.
- **Acceptance criteria:**
  - [x] 3 quantile model files exist; JSON contains both model ids; tests pass.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m aeroguard.train_lgbm
  .\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/lgbm_fd001.json')); print(sorted({r['model'] for r in d['records']}))"
  ```
- **Completion note:** 11 Nov 2026 — LightGBM quantile benchmark (M2q) passes all checks on FD001, persisting lgbm_q10.txt/lgbm_q50.txt/lgbm_q90.txt (233/417/585 trees) and lgbm_fd001.json with both ['lgbm', 'lgbm_quantile'] (test_last q50 RMSE 13.7154, raw coverage 0.7300, width 30.2976; point RMSE 13.3045), 66/66 pytest tests, and ruff clean.

### [x] T017a · Audit checkpoint 1 (Phases 0–2)
- **Owner:** AGENT (run this chat with a stronger model if available) · **Target:** 16 Nov · **Depends on:** T017 ·
  **Priority:** Must
- **Goal:** Re-verify finished work independently and catch "passed" claims that were never actually run.
- **Steps:** follow the **Audit procedure** in AGENTS.md §14 for tasks T001–T017.
- **Acceptance criteria:**
  - [x] `docs/AUDIT_LOG.md` has a table row for every audited task; global gates pass; reopened tasks (if any) listed.
- **Completion note:** 11 Nov 2026 — Independent audit checkpoint T017a confirms all 16 AGENT tasks in T001-T017 (plus T004 spot-check) match their logged metrics and commit scopes with zero reopened tasks, passing global pytest (66 passed in 18.28s) and ruff (All checks passed!).

---

# Phase 3 · Core model: quantile 1D-CNN

### [x] T018 · CNN architecture and pinball loss (`aeroguard/models/cnn.py`)
- **Owner:** AGENT · **Target:** 16 Nov · **Depends on:** T003 · **Priority:** Must
- **Goal:** `QuantileCNN`, `PointCNN`, `pinball_loss` exactly as SPEC §8.
- **Steps:**
  1. Implement the backbone and the monotonic head (SPEC §8). `forward(x)` accepts `(B, W, F)` and transposes.
     `QuantileCNN(n_features, n_quantiles=len(QUANTILES))` outputs `(B, 7)` in scaled units ordered as QUANTILES.
     `PointCNN` shares the backbone class (write a `_Backbone` module used by both).
  2. `pinball_loss(pred, y, quantiles)` vectorised (`quantiles` as a tensor on the same device), returns the mean.
  3. `save_cnn(model, path, config)` / `load_cnn(path)` (rebuild model from `config["kind"]` and `n_features`,
     `torch.load(..., map_location="cpu", weights_only=False)`), `count_parameters(model)`.
  4. `tests/test_cnn.py`: output shape for B=8, F=14; outputs non-decreasing along quantile dim for 100 random inputs;
     pinball hand cases (SPEC §11/T013 values) and equality with `metrics.pinball` on random data; gradients flow
     (all params get non-None grad); tiny overfit — 64 random windows, 300 Adam steps → loss drops ≥ 50 %;
     save/load round-trip gives identical outputs in eval mode.
- **Acceptance criteria:**
  - [x] Tests pass in < 30 s; parameter count printed in the log.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_cnn.py -q
  .\.venv\Scripts\python.exe -c "from aeroguard.models.cnn import QuantileCNN, count_parameters; print(count_parameters(QuantileCNN(14)))"
  ```
- **Completion note:** 11 Nov 2026 — CNN architectures (`QuantileCNN` with 41447 params, `PointCNN` with 41057 params), `pinball_loss`, and CPU-safe checkpoint helpers in `aeroguard/models/cnn.py` match SPEC §8 and §13, passing all 8 tests in `tests/test_cnn.py` (`4.28s`), full `pytest -q` (`74 passed in 22.01s`), and `ruff check .` (`All checks passed!`).

### [x] T019 · CNN training loop and CLI (`aeroguard/train_cnn.py`)
- **Owner:** AGENT · **Target:** 17 Nov · **Depends on:** T018, T011 · **Priority:** Must
- **Goal:** Reproducible training with early stopping, LR scheduling and history, verified by a smoke run.
- **Steps:**
  1. In `models/cnn.py` implement `train_cnn(..., device=None)` (SPEC §8 hyper-parameters; targets scaled by 1/RUL_CAP;
     `set_seed` at start; `device = device or utils.get_device()` — trains on the GPU when available; DataLoader with a
     seeded CPU `torch.Generator`, tensors moved to the device per batch; per-epoch `train_loss`, `val_loss`, `lr`,
     `seconds`; restore best weights; return the model **on CPU** in eval mode) and `predict_quantiles(model, X,
     device=None)` / `predict_point(...)` returning cycles as numpy. Log the device used at the start of training.
  2. `aeroguard/train_cnn.py` CLI: `--subset FD001`, `--kind quantile|mse`, `--seeds` (default CNN_SEEDS),
     `--max-epochs` (default 80), `--no-save`. Logs one line per epoch. Saving behaviour is implemented in T020;
     here, make `--no-save` work and print final val loss per seed.
  3. Smoke run: `--seeds 42 --max-epochs 2 --no-save` must finish without error and not write into `models/`.
  4. `tests/test_train_cnn.py` (force `device="cpu"`): training 2 epochs on a tiny synthetic dataset returns a history
     of length ≤ 2 with finite losses; same seed twice → identical val loss (determinism). If CUDA is available, one
     extra test trains 1 epoch on `cuda` and checks the returned model is on CPU (skip with `pytest.mark.skipif` when
     no GPU).
- **Acceptance criteria:**
  - [x] Smoke run works; tests pass; nothing written to `models/` by the smoke run.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m aeroguard.train_cnn --seeds 42 --max-epochs 2 --no-save
  .\.venv\Scripts\python.exe -m pytest tests\test_train_cnn.py -q
  git status --short models
  ```
- **Completion note:** 11 Nov 2026 — CNN training loop (`aeroguard/models/cnn.py`) and CLI (`aeroguard/train_cnn.py`) pass the 2-epoch FD001 smoke run (`device=cuda`, `seed=42`, `final_val_loss=0.035568`, `best_val_loss=0.035449`, nothing written to `models/`), all 6 tests in `tests/test_train_cnn.py`, and global gates (`80 passed`, `ruff` clean).

### [x] T020 · Full CNN training on FD001 (3 seeds)
- **Owner:** AGENT · **Target:** 18 Nov · **Depends on:** T019 · **Priority:** Must
- **Goal:** Trained core model M3, per-seed results and training curves.
- **Steps:**
  1. Extend the CLI to save: per seed history → `reports/metrics/cnn_history_fd001.json` (`{seed: history}`);
     per seed val loss, best epoch and **test_last** point + raw-interval metrics → `reports/metrics/cnn_seeds_fd001.json`
     with an added `aggregate` block (mean and std across seeds for rmse, mae, nasa_score_sum, late_rate, coverage);
     the seed with the lowest val loss → `models/fd001/cnn.pt` (config includes `kind`, `seed`, `best_epoch`,
     `val_loss`, `n_features`, `window`, `quantiles`, `rul_cap`). Update `models/fd001/metadata.json`
     (`cnn_selected_seed`).
     Note: test metrics per seed are **reported**, never used to choose the seed.
  2. Figure `reports/figures/cnn_training_curves_fd001.png` (train/val loss per seed vs epoch).
  3. Run the full training (expected ≈ 2–6 min on the RTX 5060, 5–20 min on CPU). Record wall time and device.
     If GPU memory errors occur, reduce nothing in the SPEC — close other GPU apps or fall back to CPU and log it.
- **Acceptance criteria:**
  - [x] `models/fd001/cnn.pt` < 5 MB; JSON files and figure exist; selected seed chosen by val loss.
  - [x] Mean ± std test RMSE logged and compared with SPEC §11 sanity range (investigate if far outside).
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m aeroguard.train_cnn --subset FD001 --kind quantile
  .\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/cnn_seeds_fd001.json')); print(d['aggregate'])"
  Get-Item models\fd001\cnn.pt | Select-Object Name, Length
  ```
- **Completion note:** 11 Nov 2026 — Full 3-seed FD001 Quantile 1D-CNN training passes all checks, selecting seed 7 by min validation loss (0.030544; test_last RMSE 17.3194) with 3-seed aggregate test_last RMSE 18.1719 +/- 0.8316, CPU checkpoint 174,428 bytes, 82/82 pytest tests passing, and ruff clean.

### [x] T021 · CNN evaluation and figures
- **Owner:** AGENT · **Target:** 18 Nov · **Depends on:** T020, T014 · **Priority:** Must
- **Goal:** Full evaluation of the deployed CNN on val/test with uncalibrated intervals.
- **Steps:**
  1. Create `aeroguard/evaluate_cnn.py` CLI: load `cnn.pt`; predict on `val`, `calib`, `test` (`test_last`), `test_all`;
     records with `model="cnn_quantile"`: point metrics of q50, raw `coverage`/`mean_width` of [q10, q90], `pinball`
     (all 7 quantiles), `rmse_uncapped` for test splits → `reports/metrics/cnn_fd001.json`.
  2. Figures: `cnn_pred_vs_true_fd001.png` (test_last, error bars q10–q90), `cnn_error_hist_fd001.png` (test_last),
     `cnn_engine_trajectories_fd001.png` (2×2 grid: four holdout engines over their whole life — true RUL, q50,
     q10–q90 band, thresholds).
  3. Save per-window test_last predictions to `reports/metrics/cnn_test_predictions_fd001.csv`
     (engine_id, cycle, y, y_uncapped, q05…q95) — used later by the inference consistency test.
- **Acceptance criteria:**
  - [x] Records for 4 splits; 3 figures; CSV with 100 rows.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m aeroguard.evaluate_cnn
  .\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/cnn_fd001.json')); print([(r['split'], r['rmse'], r.get('coverage')) for r in d['records']])"
  ```
- **Completion note:** 11 Nov 2026 — Full FD001 Quantile 1D-CNN evaluation passes all checks (`test_last` RMSE=17.3194, raw [q10, q90] coverage=0.8200, NASA sum=493.0772, 100-row CSV and 3 150-dpi figures verified; 84/84 pytest tests and ruff clean).

### [x] T022 · Ablation: MSE-trained CNN
- **Owner:** AGENT · **Target:** 19 Nov · **Depends on:** T021 · **Priority:** Should
- **Goal:** Show whether quantile training costs point accuracy (fallback model from the risk plan, SPEC M3m).
- **Steps:**
  1. Run `train_cnn --kind mse --seeds 42` saving `models/fd001/cnn_mse.pt` (do **not** overwrite `cnn.pt`; the CLI must
     route `kind=mse` to `cnn_mse.pt` and `cnn_mse_*` metric names).
  2. Evaluate on `val`, `test_last`, `test_all` → `reports/metrics/cnn_mse_fd001.json` (model id `cnn_mse`).
  3. Add a short comparison line to the log (quantile-q50 vs MSE RMSE on test_last).
- **Acceptance criteria:**
  - [x] `cnn.pt` unchanged (compare file hash before/after with `Get-FileHash`); new JSON exists.
- **Verify:**
  ```powershell
  Get-FileHash models\fd001\cnn.pt
  .\.venv\Scripts\python.exe -m aeroguard.train_cnn --subset FD001 --kind mse --seeds 42
  Get-FileHash models\fd001\cnn.pt
  ```
- **Completion note:** 11 Nov 2026 — MSE CNN ablation (cnn_mse, seed 42, best epoch 1/13) passes all checks with cnn.pt unchanged (SHA256 150742FA...6021), test_last RMSE cnn_quantile q50 17.3194 vs cnn_mse 22.1918 (delta +4.8724; val 18.7495, test_all 18.0597), 84/84 pytest passing, and ruff clean.

---

# Phase 4 · Uncertainty, decisions and cost

### [x] T023 · Conformal calibration module (`aeroguard/calibration.py`)
- **Owner:** AGENT · **Target:** 19 Nov · **Depends on:** T013 · **Priority:** Must
- **Goal:** Two-sided CQR and one-sided lower-quantile shifts exactly as SPEC §9.
- **Steps:**
  1. Implement `fit_cqr_interval`, `apply_cqr_interval`, `fit_lower_quantile_shifts`, `apply_lower_quantile_shifts`
     (SPEC §13). Use `np.quantile(..., method="higher")` with the finite-sample level. `apply_lower_quantile_shifts`
     returns keys `0.05, 0.10, 0.25, 0.50` (0.50 = raw median), monotone and clipped at 0.
  2. `tests/test_calibration.py`: synthetic y ~ N(0, 1) (n = 5000 calib, 20000 eval), deliberately narrow interval
     [−0.5, 0.5] → after CQR the eval coverage is 0.80 ± 0.02; too-wide interval [−3, 3] → s negative and coverage
     ≈ 0.80; lower shifts give P(y < q̃_τ) ≈ τ ± 0.02; outputs monotone; lo ≤ median ≤ hi always.
- **Acceptance criteria:**
  - [x] Tests pass; formulas commented with references to SPEC §9 and Romano et al. (2019).
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_calibration.py -q
  ```
- **Completion note:** 11 Nov 2026 — Conformal calibration module (`aeroguard/calibration.py`) and 6 unit tests pass all checks (N(0,1) CQR coverage 0.7961 for both narrow [-0.5, 0.5] and wide [-3.0, 3.0] intervals, lower-quantile empirical rates 0.0457/0.0945/0.2530, 90/90 pytest tests passing, and ruff clean).

### [x] T024 · Calibrate CNN and LightGBM intervals (`aeroguard/calibrate.py`)
- **Owner:** AGENT · **Target:** 20 Nov · **Depends on:** T023, T021, T017 · **Priority:** Must
- **Goal:** Calibrated intervals and decision curve; before/after evidence.
- **Steps:**
  1. CLI `python -m aeroguard.calibrate`: CNN — predict calib windows, fit `s_interval` and lower shifts, save
     `models/fd001/calibration.json` (SPEC §9 fields). LightGBM quantile — fit two-sided CQR on its calib predictions,
     save `models/fd001/lgbm_calibration.json`.
  2. Evaluate raw vs calibrated coverage and mean width on `val`, `test_last`, `test_all` for both models →
     `reports/metrics/calibration_fd001.json` (`records` with `model` ∈ {cnn_quantile, lgbm_quantile},
     `variant` ∈ {raw, calibrated}) plus a `reliability` list for the CNN: for τ ∈ {0.05, 0.10, 0.25, 0.50} the empirical
     P(y < q̃_τ) on test_last and test_all.
  3. Figures: `calibration_coverage_fd001.png` (grouped bars raw vs calibrated, both models, test_last and test_all,
     dashed line at 0.80); `quantile_reliability_fd001.png` (empirical vs nominal τ, diagonal reference).
- **Acceptance criteria:**
  - [x] Both calibration files exist; JSON + 2 figures exist; test coverage (calibrated) reported honestly
    (target 0.80; if far off, discuss engine-level correlation in the log notes).
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m aeroguard.calibrate
  Get-Content models\fd001\calibration.json
  ```
- **Completion note:** 11 Nov 2026 — CQR interval and lower-quantile calibration (`aeroguard/calibrate.py`) passes all verification checks on FD001 (`n_calib=3064`, CNN `s_interval=1.8597`, LightGBM `s_interval=2.2063`, `test_last` calibrated coverage `0.8600` for both models, 92/92 pytest tests passing, and ruff clean).

### [x] T025 · Cost-aware decision rule (`aeroguard/decision.py`)
- **Owner:** AGENT · **Target:** 20 Nov · **Depends on:** T003 · **Priority:** Must
- **Goal:** SPEC §10 implemented and exhaustively tested.
- **Steps:**
  1. Implement `decision_quantile(R)` (validate R ≥ 1; clamp to [0.05, 0.5]), `decision_rul(lower_curve, R)`
     (vectorised `np.interp` per row with ascending τ), `action_from_rul(rul)` and `true_action(y)` (vectorised,
     scalar-friendly), and `explain_tau(R) -> str` (one plain-language sentence used by the app).
  2. `tests/test_decision.py`: τ*(1) = 0.5, τ*(3) = 0.25, τ*(9) = 0.1, τ*(20) = 0.05 (clamped); boundaries 15 → PULL,
     15.01 → PLAN, 40 → PLAN, 40.01 → SAFE, 0 → PULL; decision RUL equals median at R = 1 and equals q̃_0.10 at R = 9;
     decision RUL non-increasing in R over a grid for random monotone curves; action never becomes less
     conservative as R increases; R < 1 raises `ValueError`.
- **Acceptance criteria:**
  - [x] Tests pass; module docstring states the newsvendor justification in 3–5 lines.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_decision.py -q
  ```
- **Completion note:** 11 Nov 2026 — Cost-aware decision rule (`aeroguard/decision.py`) and 14 behavioral tests (`tests/test_decision.py`) pass all SPEC §10/§13 checks (`14 passed in 0.22s`, full suite `106 passed in 27.84s`, `ruff` clean).

### [x] T026 · Decision-level evaluation (`aeroguard/evaluate_decisions.py`)
- **Owner:** AGENT · **Target:** 21 Nov · **Depends on:** T024, T025 · **Priority:** Must
- **Goal:** Prove the slider's effect with action metrics (SPEC §11 decision metrics).
- **Steps:**
  1. CLI: load CNN + calibration; on `test_last` and holdout (`val ∪ calib`, all cycles) compute, for R ∈ {1, 5, 20}:
     3×3 confusion matrix (rows true, cols predicted, order ACTIONS), accuracy, macro-F1 (sklearn), PULL NOW recall,
     critical-miss rate, late rate of decision RUL, mean decision RUL. Also for LightGBM point (single policy using ŷ).
  2. Sweep R from 1 to 20 step 0.5 on both sets: critical-miss rate, late rate, share of PULL NOW predictions.
  3. Save `reports/metrics/decision_fd001.json`; figures `decision_confusion_fd001.png` (1×3 heatmaps for R = 1, 5, 20
     on holdout) and `decision_vs_R_fd001.png` (curves vs R).
- **Acceptance criteria:**
  - [x] JSON + 2 figures; late rate is non-increasing in R (assert in code; if it fails there is a bug).
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m aeroguard.evaluate_decisions
  .\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/decision_fd001.json')); print(list(d.keys()))"
  ```
- **Completion note:** 11 Nov 2026 — Decision-level evaluation (`aeroguard/evaluate_decisions.py`) and 4 behavioral tests (`tests/test_evaluate_decisions.py`) pass all SPEC §10–§13 checks on FD001 (`test_last` late rate drops `0.4400 -> 0.1700 -> 0.0200` and `holdout` drops `0.3695 -> 0.1322 -> 0.0321` across `R = 1, 5, 20`, `critical_miss_rate = 0.0000`, `110 passed in 27.20s`, `ruff` clean).

### [x] T027 · Run-to-failure maintenance policy simulation (`aeroguard/policy.py`, `aeroguard/run_policy.py`)
- **Owner:** AGENT · **Target:** 21 Nov · **Depends on:** T026 · **Priority:** Must
- **Goal:** Quantify failures avoided vs. wasted life vs. R (SPEC §11 policy simulation).
- **Steps:**
  1. `policy.py`: `simulate_policy(trajectories, rul_col, cost_wasted, cost_failure)` returns
     `{"n_engines", "failures", "failure_rate", "mean_wasted_cycles", "total_wasted_cycles", "total_cost",
     "cost_per_engine", "pull_cycles": {engine_id: cycle or None}}`.
  2. `tests/test_policy.py`: toy engine with known decision RUL sequence → exact pull cycle and wasted cycles; engine never
     reaching ≤ 15 → failure; cost arithmetic; oracle policy has 0 failures and wasted ≤ 15 per engine.
  3. `run_policy.py` CLI: holdout engines; per cycle predictions; policies: CNN at each R in POLICY_R_GRID, LightGBM
     point, oracle; cost sensitivity for failure cost ∈ {50, 150, 500}; choose and report the R with the lowest cost for
     each failure cost. Save `reports/metrics/policy_fd001.json`.
  4. Figures: `policy_tradeoff_fd001.png` (failures and mean wasted cycles vs R, comparators as horizontal markers);
     `policy_cost_fd001.png` (total cost vs R for the three failure costs).
- **Acceptance criteria:**
  - [x] Failures non-increasing in R (assert); JSON + 2 figures; tests pass.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_policy.py -q
  .\.venv\Scripts\python.exe -m aeroguard.run_policy
  ```
- **Completion note:** 11 Nov 2026 — Policy simulation on FD001 holdout (30 engines) verified 0 in-service failures across all R in POLICY_R_GRID (mean wasted life 16.17 cycles at R=1 vs. Oracle 15.00 and LightGBM 15.80 cycles) with optimal R*=1 across failure penalties {50, 150, 500}, valid metrics JSON, two 150-dpi figures, and 120/120 passing tests.

### [x] T028 · Results summary and tables (`aeroguard/summarize.py`)
- **Owner:** AGENT · **Target:** 22 Nov · **Depends on:** T022, T024, T027 · **Priority:** Must
- **Goal:** One machine-readable summary + Markdown tables + interpretation notes for the report/slides/app.
- **Steps:**
  1. CLI builds `reports/metrics/summary.json` = `{model_id: {split: {metric: value}}}` (SPEC §12 ids) from baselines,
     lgbm, cnn, cnn_mse, calibration (adds `coverage_calibrated`, `mean_width_calibrated`), plus top-level blocks
     `cnn_seeds` (aggregate), `decision` (key numbers at R = 1, 5, 20), `policy` (failures/wasted/cost per R).
  2. Tables in `reports/tables/`: `model_comparison_fd001.md` (test_last: RMSE, MAE, NASA sum, late rate, RMSE uncapped),
     `interval_comparison_fd001.md` (raw vs calibrated coverage/width), `cnn_seeds_fd001.md`, `decision_fd001.md`,
     `policy_fd001.md`.
  3. Write `reports/tables/RESULTS_NOTES.md`: 8–15 factual bullets interpreting the results (which model wins, by how
     much, calibration effect, slider effect, policy trade-off, surprises). Every number must be copied from
     `summary.json`; cite the key path in brackets, e.g. `[summary.cnn_quantile.test_last.rmse]`.
- **Acceptance criteria:**
  - [x] All files exist; every number in RESULTS_NOTES.md traceable to summary.json (spot-check 5 in the log).
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m aeroguard.summarize
  Get-Content reports\tables\model_comparison_fd001.md
  ```
- **Completion note:** 11 Nov 2026 — Successfully verified summary.json generation across 6 models and 3 top-level blocks, 5 Markdown tables in reports/tables/, and RESULTS_NOTES.md with 14 factual bullets and 55 citations traceable to summary.json with zero mismatches; all 126 pytest tests and ruff linting passed cleanly.

### [x] T028a · Audit checkpoint 2 (Phases 3–4)
- **Owner:** AGENT (run this chat with a stronger model if available) · **Target:** 22 Nov · **Depends on:** T028 ·
  **Priority:** Must
- **Goal:** Re-verify the core model, calibration, decision and policy results before the app is built on them.
- **Steps:** follow the **Audit procedure** in AGENTS.md §14 for tasks T018–T028. Additionally: confirm no code path
  fits, tunes, early-stops or calibrates on `test`/`test_all` (search with
  `Select-String -Path aeroguard\*.py -Pattern "test"` and read every hit); re-derive 3 numbers of
  `reports/metrics/summary.json` with a short independent script (not the project's own `metrics.py`).
- **Acceptance criteria:**
  - [x] Audit rows for T018–T028; test-set check documented; 3 numbers independently reproduced; gates pass.
- **Completion note:** 11 Nov 2026 — Independent audit checkpoint 2 (T028a) verifies all 11 AGENT tasks in Phases 3–4 (T018–T028), confirming zero test-set misuse across aeroguard/*.py, exact independent reproduction of 4 summary metrics (RMSE 17.3194, coverage 0.8200, NASA sum 493.0772, policy wasted 16.1667), and zero defects with 126/126 pytest tests and ruff passing cleanly.

---

# Phase 5 · Stress tests & explainability

### [x] T029 · Cross-condition X1: zero-shot transfer (`aeroguard/cross_condition.py`)
- **Owner:** AGENT · **Target:** 22 Nov · **Depends on:** T028 · **Priority:** Must
- **Goal:** Document how FD001-trained models break on unseen conditions/fault modes (SPEC §11 X1).
- **Steps:**
  1. CLI: for FD002, FD003, FD004 build `build_standard_dataset(subset=..., fit_on="FD001")` (FD001 scaler); evaluate
     FD001 CNN (+ calibrated interval) and LightGBM point on `test_last`; include FD001 itself as reference.
     Records with `track="zero_shot"` → `reports/metrics/cross_condition.json` (`{"records": [...]}`; keep any existing
     `regime_aware` records if the file exists — use load-merge).
  2. Figures: `cross_condition_zero_shot.png` (grouped bars of RMSE and mean NASA score per subset per model);
     `domain_shift_sensor11.png` (histograms of standardised sensor_11 for FD001 vs FD002 test, showing the shift).
  3. Add bullets to `reports/tables/RESULTS_NOTES.md` under a "Cross-condition" heading (numbers from JSON).
- **Acceptance criteria:**
  - [x] JSON + 2 figures; results reported honestly even if catastrophic.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m aeroguard.cross_condition
  ```
- **Completion note:** 11 Nov 2026 — Verified cross-condition zero-shot transfer evaluation (SPEC §11 X1) across FD001-FD004 with honest reporting of operating regime collapse (FD002 CNN RMSE 7563.06 cycles vs. FD001 17.32 cycles, LightGBM 48.57 cycles vs. 13.30 cycles), valid metrics JSON, two 150-dpi figures, RESULTS_NOTES.md updates, and 132/132 passing tests.

### [x] T030 · Operating-regime clustering (`aeroguard/regime.py`)
- **Owner:** AGENT · **Target:** 23 Nov · **Depends on:** T011 · **Priority:** Must
- **Goal:** K-Means regime detection + per-regime normalisation (SPEC §7.4).
- **Steps:**
  1. Implement `fit_regime_model`, `assign_regimes`, `fit_regime_scalers`, `apply_regime_scalers` (SPEC §13). Regime ids
     re-labelled deterministically (sort clusters by centroid of setting_1 then setting_3) so ids are stable.
  2. `tests/test_regime.py`: 6 synthetic well-separated blobs → 6 clusters, each blob mapped to one id; per-regime
     scaling gives mean ≈ 0 within each regime on train; unseen regime-consistent rows get assigned correctly;
     stable labels across two fits with the same seed.
  3. Script snippet inside `aeroguard/train_regime.py` is **not** part of this task. Here, add a small CLI
     `python -m aeroguard.regime --report` that fits on FD002 train split, computes silhouette score on a 20 000-row sample,
     cluster sizes, and FD004 assignment distance stats → `reports/metrics/regime_fd002.json` (`clustering` block), and
     figure `regime_clusters_fd002.png` (setting_1 vs setting_2 colored by regime).
- **Acceptance criteria:**
  - [x] Silhouette score recorded (expect high, > 0.8, for these clean clusters — report the real value).
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_regime.py -q
  .\.venv\Scripts\python.exe -m aeroguard.regime --report
  ```
- **Completion note:** 11 Nov 2026 — Operating-regime clustering fitted on FD002 train split achieves silhouette score 0.9971 across 6 canonical clusters with 0.0018 mean transfer distance on FD004, passing 9 unit tests and all 141 suite tests.

### [x] T031 · Cross-condition X2: regime-aware model on FD002 → FD002/FD004
- **Owner:** AGENT · **Target:** 24 Nov · **Depends on:** T029, T030 · **Priority:** Must
- **Goal:** Show the fix for domain shift and test generalisation to an unseen fault mode.
- **Steps:**
  1. `datasets.build_regime_dataset(subset="FD002")`: splits from `get_splits("FD002")`; regime pipeline fitted on FD002
     train split; windows for train/val/calib/test/test_all; also helper to build a test set for FD004 using the FD002
     regime artifacts. Extend `tests/test_datasets.py` with a regime-dataset shape test (mark `slow` if > 20 s).
  2. `aeroguard/train_regime.py` CLI: train quantile CNN (single seed SEED, same hyper-parameters, GPU when available;
     expected 3–10 min on GPU, 10–30 min on CPU),
     LightGBM point (FD001 best params, early stopping on FD002 val), calibrate CNN on FD002 calib (same SPEC §9
     procedure); save all artifacts in `models/fd002_regime/` (SPEC §12) incl. `metadata.json`.
  3. Evaluate on FD002 `test_last` and FD004 `test_last` → `reports/metrics/regime_fd002.json` (`records`, keep
     `clustering` block) and append `track="regime_aware"` records to `cross_condition.json`.
  4. Figure `cross_condition_comparison.png`: RMSE for FD002 and FD004 — zero-shot FD001 model vs regime-aware model.
  5. Update "Cross-condition" bullets in `RESULTS_NOTES.md`; rerun `python -m aeroguard.summarize` and make summarize
     include a `cross_condition` block.
- **Acceptance criteria:**
  - [x] Artifacts, JSON, figure exist; FD004 result reported honestly (expected worse than FD002 because of the second
    fault mode).
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m aeroguard.train_regime
  .\.venv\Scripts\python.exe -m aeroguard.summarize
  Get-ChildItem models\fd002_regime | Select-Object Name, Length
  ```
- **Completion note:** 11 Nov 2026 — Task T031 is verified; regime-aware Quantile 1D-CNN and LightGBM models trained on FD002 successfully resolve zero-shot collapse (FD002 CNN RMSE drops from 7563.06 to 16.96 cycles, LightGBM from 48.57 to 14.23 cycles) and generalise honestly to FD004 compound shift (CNN RMSE 38.66 cycles, LightGBM 22.32 cycles) with all 7 artifacts saved in models/fd002_regime/, 150-dpi dual-panel comparison figure generated, and global test gates passing (147 passed, ruff clean).

### [x] T032 · Explainability module (`aeroguard/explain.py`)
- **Owner:** AGENT · **Target:** 24 Nov · **Depends on:** T016, T021 · **Priority:** Must
- **Goal:** SHAP for LightGBM, permutation importance and occlusion for the CNN (SPEC §11 explainability).
- **Steps:**
  1. Implement `lgbm_shap_values`, `aggregate_by_sensor`, `cnn_permutation_importance`, `cnn_occlusion` (SPEC §13), plus
     `top_k_contributions(shap_row, feature_columns, k=5) -> list[dict]` (feature, sensor, symbol, value, direction text).
  2. `tests/test_explain.py`: on a tiny synthetic LightGBM where only feature 0 matters, SHAP ranks it first; aggregate
     sums columns by sensor; permutation importance of an untrained CNN returns one value per sensor (finite);
     occlusion of a channel the model ignores (zero weights) gives ≈ 0 change.
- **Acceptance criteria:**
  - [x] Tests pass in < 60 s.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_explain.py -q
  ```
- **Completion note:** 11 Nov 2026 — Explainability module aeroguard/explain.py and unit test suite verified; all 6 behavioral tests pass in 3.55s and full test suite passes with 153 passing tests.

### [x] T033 · Explainability report (`aeroguard/explain_report.py`)
- **Owner:** AGENT · **Target:** 25 Nov · **Depends on:** T032 · **Priority:** Must
- **Goal:** Global explanations, cross-model agreement, physical interpretation.
- **Steps:**
  1. CLI: SHAP on ≤ 2000 val windows (seeded sample) → figures `shap_summary_fd001.png` (beeswarm, top 15 features) and
     `shap_sensor_importance_fd001.png` (sensor-aggregated bar with symbols from SENSOR_INFO); CNN permutation importance
     (3 repeats) → `cnn_permutation_importance_fd001.png`; side-by-side ranking figure
     `importance_comparison_fd001.png`; Spearman ρ and p-value (scipy) between the two sensor rankings.
  2. Save `reports/metrics/explain_fd001.json` (`lgbm_sensor_importance`, `cnn_sensor_importance`, `spearman_rho`,
     `spearman_p`, `top5_lgbm`, `top5_cnn`).
  3. Add an "Explainability" section to `RESULTS_NOTES.md`: name the top sensors with their physical meaning (SPEC §4
     table) and relate them to HPC degradation (e.g. rising temperatures T30/T50, rising Ps30) — state only what the
     numbers show.
- **Acceptance criteria:**
  - [x] 4 figures + JSON; notes updated; runtime < 5 min.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m aeroguard.explain_report
  .\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/explain_fd001.json')); print(d['spearman_rho'], d['top5_lgbm'], d['top5_cnn'])"
  ```
- **Completion note:** 11 Nov 2026 — Explainability reporting CLI and figures verified; consensus top sensor is sensor_4 (T50) with Spearman rho = 0.0901 across 14 sensors, 4 figures generated at 150 dpi, and all 160 tests passing in 34.97s.

---

# Phase 6 · Streamlit application

### [x] T034 · Inference layer (`aeroguard/inference.py`)
- **Owner:** AGENT · **Target:** 25 Nov · **Depends on:** T024, T025, T032 · **Priority:** Must
- **Goal:** The single API the app uses; guaranteed consistent with offline evaluation.
- **Steps:**
  1. Implement `AeroGuardPredictor` (SPEC §13): `from_artifacts(tag)` loads scaler (or regime artifacts for
     `fd002_regime`), `cnn.pt`, `calibration.json`, `lgbm_point.txt` (+ a cached `shap.TreeExplainer`), metadata;
     `predict_engine`, `decide`, `predict_fleet`, `explain_window`. Raise clear errors when artifacts are missing.
     `available_tags() -> list[str]` returns tags whose artifacts exist.
  2. `load_demo_fleet(tag, source) -> tuple[pd.DataFrame, pd.DataFrame | None]`: `source="test"` → raw test file of the tag's
     subset + per-cycle truth; `source="holdout"` → raw train rows of holdout engines + truth (run-to-failure).
  3. `validate_upload(df)` (SPEC §14 schema): normalise header case/whitespace, check required columns, numeric coercion,
     NaNs, positive integer cycles strictly increasing per engine, max 500 engines; return cleaned df + list of
     human-readable error strings (empty = OK) and warnings for engines with < 30 cycles (return warnings via a third
     element or a documented attribute — keep the 2-tuple signature by appending warnings as strings prefixed
     `"WARNING: "`).
  4. `tests/test_inference.py`: q-values from `predict_engine` (which always runs on CPU — the app has no GPU) at each
     test engine's last cycle reproduce `reports/metrics/cnn_test_predictions_fd001.csv` within 0.01 cycles (GPU vs CPU
     float differences); `decide` at R = 1 gives decision RUL = q50;
     `predict_fleet` sorted ascending and has 100 rows for the test fleet; `validate_upload` accepts a valid frame and
     rejects missing columns / non-numeric / non-increasing cycles with specific messages; short engine gives a warning.
- **Acceptance criteria:**
  - [x] Tests pass; `predict_fleet` for 100 engines runs in < 3 s.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_inference.py -q
  .\.venv\Scripts\python.exe -c "import time; from aeroguard.inference import AeroGuardPredictor, load_demo_fleet; p=AeroGuardPredictor.from_artifacts('fd001'); df,_=load_demo_fleet('fd001','test'); t=time.time(); f=p.predict_fleet(df, 5.0); print(f.head(), round(time.time()-t,2), 's')"
  ```
- **Completion note:** 11 Nov 2026 — AeroGuard unified inference layer and high-level API in aeroguard/inference.py verified; 100-engine fleet prediction runs in 0.08 s (<< 3.0 s threshold), offline CNN test predictions reproduced within 0.00003 cycles (< 0.01 tolerance), and all 177 test suite tests and ruff lint pass cleanly.

### [x] T035 · Sample input files (`scripts/make_samples.py`)
- **Owner:** AGENT · **Target:** 26 Nov · **Depends on:** T034 · **Priority:** Must
- **Goal:** Representative CSV inputs for the upload flow, demo and tests.
- **Steps:**
  1. Script writes to `data/sample/` (26 raw columns, header row): `sample_healthy_engine.csv` (a holdout engine,
     first 60 cycles), `sample_degrading_engine.csv` (a test engine whose true last RUL is in 16–40),
     `sample_near_failure_engine.csv` (a holdout engine, full run-to-failure), `sample_short_sequence.csv` (first 12
     cycles of an engine), `sample_fleet_5_engines.csv` (5 test engines), `sample_malformed.csv` (missing `sensor_11`
     column and one non-numeric value). Choose engines deterministically and print which ids were used.
  2. Run every sample through `validate_upload` + predictor and print the resulting action at R = 5; record the outcomes
     in `data/sample/README.md` (schema, purpose of each file, expected outcome — from the actual run).
- **Acceptance criteria:**
  - [x] 6 files; malformed file produces errors, others validate; README documents actual outcomes.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\make_samples.py
  Get-ChildItem data\sample | Select-Object Name, Length
  ```
- **Completion note:** 11 Nov 2026 — scripts/make_samples.py successfully generated 6 representative C-MAPSS sample CSVs and README.md in data/sample/, validated cleanly via validate_upload and AeroGuardPredictor at R=5.0, with 8 new unit tests passing and all global gates green.

### [x] T036 · App skeleton, sidebar, theme and AppTest harness
- **Owner:** AGENT · **Target:** 26 Nov · **Depends on:** T034 · **Priority:** Must
- **Goal:** Running Streamlit app frame with the four tabs and global controls (SPEC §14).
- **Steps:**
  1. `.streamlit/config.toml`: theme (primaryColor `#1F4E79`, light base), `[server] headless = true`.
  2. `app.py` (thin): `st.set_page_config(page_title="AeroGuard", page_icon="✈️", layout="wide")`; title + subtitle;
     cached loaders (`@st.cache_resource` predictor per tag, `@st.cache_data` demo fleets); sidebar from
     `aeroguard/ui/sidebar.py` returning `(tag, R)`; `st.tabs(["🔧 Engine Inspector", "🛫 Fleet Overview",
     "📊 Model Performance", "ℹ️ How it works"])`; each tab calls `render(...)` from `aeroguard/ui/inspector.py`,
     `fleet.py`, `performance.py`, `about.py` (placeholders with `st.info("Coming in Txxx")` for now).
     `aeroguard/ui/components.py`: `action_badge(action, decision_rul)` (large colored HTML block),
     `fmt_interval(lo, hi)`.
  3. Sidebar: model selector (only available tags), R slider (1–20, step 0.5, default 5), live caption from
     `decision.explain_tau(R)`, disclaimer text (SPEC §14).
  4. `tests/test_app.py`: `AppTest.from_file("app.py", default_timeout=120).run()` → no exception, 4 tabs exist, slider
     exists with default 5; setting slider to 20 and rerunning raises no exception.
- **Acceptance criteria:**
  - [x] AppTest passes; manual `streamlit run app.py` starts without errors (stop it afterwards).
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_app.py -q
  ```
- **Completion note:** 11 Nov 2026 — Streamlit application skeleton, config.toml theme, sidebar controls, 4 tab placeholders, reusable HTML badge/interval components, and AppTest suite verified with 190 tests passing and clean ruff check.

### [x] T037 · Tab 1 — Engine Inspector
- **Owner:** AGENT · **Target:** 27 Nov · **Depends on:** T036, T035 · **Priority:** Must
- **Goal:** Complete single-engine flow: input → model execution → understandable result (course requirement).
- **Steps:**
  1. `aeroguard/ui/inspector.py`: source radio (Official test fleet / Holdout run-to-failure engines / Upload CSV);
     engine selectbox; cycle slider (min = 1, max = last cycle, default = last); predictions computed once per engine
     (`st.cache_data` keyed by tag + engine data hash) then sliced by cycle and R.
  2. Display (SPEC §14): action badge; 4 `st.metric` cards (median RUL, calibrated 80 % interval, decision RUL @ R,
     current cycle); Plotly RUL chart (median, shaded interval, decision line, thresholds 15/40 with action colors,
     vertical line at selected cycle, ground-truth line behind a toggle when truth exists); sensor chart (multiselect,
     default `sensor_11`, `sensor_4`, `sensor_12`; last-30-cycle window shaded); explanation panel (SHAP top-5 table with
     sensor symbol/description and direction; CNN occlusion bar chart) + one generated plain-language sentence, e.g.
     "Main drivers: rising T50 and Ps30 over the last 30 cycles pushed the predicted RUL down."
  3. Upload option reuses `validate_upload`: show errors with `st.error`, warnings with `st.warning`.
  4. Extend `tests/test_app.py`: selecting a holdout engine and moving the cycle slider to the last cycle shows a badge
     containing "PULL NOW" at R = 5 (choose an engine where the offline prediction confirms this; if none exists, assert
     the badge text matches `predictor.decide` output instead).
- **Acceptance criteria:**
  - [x] All three actions can be produced by choosing engines/cycles (verify offline and note engine ids + cycles for the
    demo in the log); AppTests pass; interaction < 3 s.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_app.py -q
  ```
- **Completion note:** 11 Nov 2026 — Engine Inspector Tab 1 successfully verified with offline confirmation of all 3 maintenance actions (Holdout Eng 7 cycles 1/178/259), AppTests passing (8/8 in 5.92s), full test suite passing (193 passed in 34.88s), clean ruff lint, and sub-second interaction latency (40 ms).

### [x] T038 · Tab 2 — Fleet Overview
- **Owner:** AGENT · **Target:** 27 Nov · **Depends on:** T037 · **Priority:** Must
- **Goal:** Fleet-wide prioritisation view.
- **Steps:**
  1. `aeroguard/ui/fleet.py`: source radio (test / holdout / last upload); `predict_fleet(df, R)`; 3 metric cards with counts
     per action; styled dataframe (row background by action color, light tints) with columns Engine, Cycle, Median RUL,
     80 % interval, Decision RUL, Action; Plotly histogram/bar of decision RUL colored by action with threshold lines;
     `st.download_button("Download maintenance plan (CSV)")`.
  2. Changing R must re-rank instantly (no model rerun: cache quantile predictions, recompute decisions only).
  3. AppTest: tab renders a dataframe with 100 rows for the test fleet; counts sum to 100.
- **Acceptance criteria:**
  - [x] AppTests pass; R change visibly moves engines between action groups (note an example in the log).
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_app.py -q
  ```
- **Completion note:** 11 Nov 2026 — Tab 2 Fleet Overview renders 100 test engines, re-ranks instantly on R change, exports maintenance plan CSV, and resolves finding 1 with all 196 tests and ruff lint passing cleanly.

### [x] T039 · Tab 3 — Model Performance (evidence of evaluation)
- **Owner:** AGENT · **Target:** 28 Nov · **Depends on:** T038, T028, T031, T033 · **Priority:** Must
- **Goal:** Show the evaluation evidence inside the app, read from JSON (no hard-coded numbers).
- **Steps:**
  1. `aeroguard/ui/performance.py`: sections — Model comparison (table from `summary.json`, test_last), Uncertainty
     calibration (raw vs calibrated coverage table + figure), Decision quality (confusion matrix figure + critical-miss rate
     at R = 1/5/20), Policy simulation (interactive Plotly line chart of failures and wasted cycles vs R from
     `policy_fd001.json`, plus the cost curve for a selectable failure cost), Cross-condition (table + figure),
     Explainability (sensor importance figure + Spearman ρ). Each section has a 1–2 sentence "How to read this".
  2. Gracefully handle missing files (`st.warning("Run python -m aeroguard.summarize")`).
  3. AppTest: tab renders without exception and contains at least one dataframe/table.
- **Acceptance criteria:**
  - [x] Every number shown traces to a metrics JSON; AppTests pass.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_app.py -q
  ```
- **Completion note:** 11 Nov 2026 — Tab 3 (Model Performance) fully verified with all 6 evaluation sections loading dynamically from metrics JSONs, interactive Plotly charts, graceful missing-file fallback warnings, and 13 passing AppTests (198 passed in full test suite).

### [x] T040 · Pipeline, architecture and decision-flow diagrams (`scripts/make_diagrams.py`)
- **Owner:** AGENT · **Target:** 28 Nov · **Depends on:** T003 · **Priority:** Must
- **Goal:** "Proper pipeline diagram" required by the course, plus CNN and decision diagrams, as PNGs.
- **Steps:**
  1. matplotlib-only (boxes with `FancyBboxPatch`, arrows with `annotate`), clean consistent style, readable at slide size
     (≥ 1600 px wide, 150 dpi):
     - `reports/figures/pipeline_diagram.png`: Raw C-MAPSS → targets & capping → engine split (train/val/calib/test) →
       scaling (or K-Means regimes) → 30-cycle windows → {window features → Ridge / LightGBM (+quantile)} and
       {tensor → quantile 1D-CNN} → CQR calibration → cost-aware decision (τ* = 1/(1+R)) → action → Streamlit app;
       evaluation branch (metrics, policy simulation, SHAP).
     - `reports/figures/cnn_architecture.png`: layer stack with tensor shapes (30×14 → 30×32 → 15×64 → 13×128 → 128 → 64 → 7)
       and the monotonic head.
     - `reports/figures/decision_flow.png`: quantiles → calibrated lower curve → τ*(R) → decision RUL → thresholds → badge.
  2. Labels must match SPEC terms exactly.
- **Acceptance criteria:**
  - [x] 3 PNGs, legible text (min font 10 pt at 100 % zoom), no overlapping boxes — open each image file and check visually
    (read the image) before marking done. If you cannot view images, add "check the 3 diagrams" to
    `docs/HUMAN_REVIEW.md`.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\make_diagrams.py
  Get-ChildItem reports\figures\pipeline_diagram.png, reports\figures\cnn_architecture.png, reports\figures\decision_flow.png
  ```
- **Completion note:** 12 Nov 2026 — scripts/make_diagrams.py generated 3 publication-quality PNG diagrams (pipeline_diagram.png, cnn_architecture.png, decision_flow.png; all >= 1600 px wide at 150 dpi) with verified visual legibility, zero overlaps, and 201/201 pytest tests passing.

### [x] T041 · Tab 4 — How it works / About
- **Owner:** AGENT · **Target:** 29 Nov · **Depends on:** T039, T040 · **Priority:** Must
- **Goal:** Self-explanatory app for examiners.
- **Steps:**
  1. `aeroguard/ui/about.py`: problem & user (short); pipeline diagram image; "How the model works" (CNN + quantiles in
     plain words); decision rule with `st.latex` formulas (τ* = 1/(1+R), thresholds); data note & limitations (from SPEC §4);
     team table parsed from `docs/TEAM.md` (fallback text if missing); course/version footer.
  2. AppTest for the tab.
- **Acceptance criteria:**
  - [x] Renders with diagram and formulas; AppTests pass.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_app.py -q
  ```
- **Completion note:** 12 Nov 2026 — Tab 4 (How It Works / About) successfully implemented with interactive diagrams, LaTeX mathematical derivations, SPEC §4 limitations, dynamic team parsing, and full AppTest verification (15/15 app tests and 203/203 global tests passing).

### [x] T042 · Upload flow hardening and app input tests
- **Owner:** AGENT · **Target:** 29 Nov · **Depends on:** T041 · **Priority:** Must
- **Goal:** The app never crashes on bad input; every sample file behaves as documented.
- **Steps:**
  1. Review all user inputs (upload, selectors, sliders) for edge cases: empty file, only header, 1 row, huge file
     (> 5 MB → friendly error), wrong delimiter, duplicate cycles, multiple engines, < 30 cycles (warning + padding).
  2. Add `tests/test_upload_cases.py` that runs `validate_upload` + `predict_engine` for each `data/sample/*.csv` and the
     edge cases above (constructed in-memory), asserting the documented outcomes in `data/sample/README.md`.
  3. Since `AppTest` cannot drive `st.file_uploader` directly, put the upload handling in a pure function
     (`aeroguard/ui/inspector.py::handle_uploaded_dataframe`) and test that function.
- **Acceptance criteria:**
  - [x] All edge cases produce readable messages, no tracebacks; tests pass.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_upload_cases.py -q
  ```
- **Completion note:** 12 Nov 2026 — Upload flow hardening complete; all 6 sample files match data/sample/README.md outcomes, edge cases return readable errors with no unhandled tracebacks, and all 219 tests pass.

### [x] T043 · App QA pass and user guide
- **Owner:** AGENT · **Target:** 30 Nov · **Depends on:** T042 · **Priority:** Must
- **Goal:** A polished, fast, consistent app plus documentation.
- **Steps:**
  1. Start the app in the background (see T049 for the `Start-Process` command), walk through every tab and control
     with the browser tool (if no browser is available, use AppTest outputs and add a "visual QA of every tab" item to
     `docs/HUMAN_REVIEW.md`), fix layout issues, inconsistent labels (must match
     SPEC terms), missing units ("cycles"), and slow paths (time each interaction; target < 3 s).
  2. Write `docs/APP_GUIDE.md`: how to launch, each tab explained, controls, interpretation of badge/interval/decision RUL,
     upload format, troubleshooting, and the **demo engine list** (engine id + cycle for SAFE / PLAN / PULL examples,
     verified this session).
  3. Stop the Streamlit process when done.
- **Acceptance criteria:**
  - [x] Guide complete; QA findings + fixes listed in the log; AppTests pass.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -q
  ```
- **Completion note:** 12 Nov 2026 — Task T043 verified: docs/APP_GUIDE.md is complete and accurate with exact verified demo engines, UI refinements across all 4 tabs pass cleanly, 31 app tests pass in 21.55s, and the full test suite of 219 tests passes in 59.35s with clean ruff check.

### [x] T043a · Audit checkpoint 3 (Phases 5–6)
- **Owner:** AGENT (run this chat with a stronger model if available) · **Target:** 30 Nov · **Depends on:** T043 ·
  **Priority:** Must
- **Goal:** Re-verify stress tests, explainability and the app end-to-end.
- **Steps:** follow the **Audit procedure** in AGENTS.md §14 for tasks T029–T043. Additionally: run the app in the
  background, open it with the browser tool (if available) and exercise every tab at R = 1, 5 and 20; check every
  number on the Model Performance tab against `reports/metrics/*.json`; stop the app. If no browser is available, add
  a "click through the app" item to `docs/HUMAN_REVIEW.md`.
- **Acceptance criteria:**
  - [x] Audit rows for T029–T043; app walkthrough result (or HUMAN_REVIEW item) recorded; gates pass.
- **Completion note:** 12 Nov 2026 — Audit checkpoint 3 (Phases 5–6, T029–T043) verified with all 15 task Verify commands passing, 100% numerical consistency across all 6 Model Performance sections, clean R-sweep across R in {1, 5, 20}, and global gates green (pytest 219 passed, ruff clean).

---

# Phase 7 · Testing, reproducibility and deployment

### [x] T044 · End-to-end pipeline runner and reproducibility check (`scripts/run_all.py`)
- **Owner:** AGENT · **Target:** 30 Nov · **Depends on:** T043 · **Priority:** Must
- **Goal:** One command regenerates every artifact; results reproduce.
- **Steps:**
  1. `scripts/run_all.py` runs, in order, with timing and stop-on-error: download/verify data → eda → train_baselines →
     train_lgbm → train_cnn (quantile) → evaluate_cnn → train_cnn (mse) → calibrate → evaluate_decisions → run_policy →
     cross_condition → regime --report → train_regime → explain_report → summarize → make_diagrams → make_samples.
     Options: `--from-step <name>`, `--list`. Uses `subprocess.run([sys.executable, "-m", ...], check=True)`.
  2. Reproducibility: copy `reports/metrics/*.json` to a temporary folder outside the repo, run `run_all.py` fully
     (≈ 30–60 min), then compare key metrics (all `rmse`, `coverage`, `failures`) old vs new with a small comparison
     script; tolerance: relative difference ≤ 1 %. Record the comparison in `docs/TEST_EVIDENCE.md` (section
     "Reproducibility") — create the file if it does not exist.
  3. If differences exceed tolerance, find the source of non-determinism and fix it (document in DECISIONS.md).
- **Acceptance criteria:**
  - [x] `run_all.py --list` prints all steps; full run succeeds; reproducibility table written.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\run_all.py --list
  .\.venv\Scripts\python.exe scripts\run_all.py
  .\.venv\Scripts\python.exe -m pytest -q
  ```
- **Completion note:** 12 Nov 2026 — scripts/run_all.py executes all 17 pipeline steps end-to-end in 222.76 s with 250/250 exact metric matches (0.000000% max relative diff across 16 JSONs), identical CNN checkpoint hashes, verified docs/TEST_EVIDENCE.md, and all gates green (226 passed, ruff clean).

### [x] T045 · Representative-input scenario tests and test evidence report
- **Owner:** AGENT · **Target:** 01 Dec · **Depends on:** T044 · **Priority:** Must
- **Goal:** Course requirement: "tested using representative inputs … evidence that the system works".
- **Steps:**
  1. `tests/test_scenarios.py` (SPEC §15 scenarios): healthy early-life engine → SAFE TO FLY; holdout engine at last cycle →
     PULL NOW at R = 5; monotonic conservativeness across R for all test engines; malformed CSV → errors; fleet ranking
     sorted; regime-aware model available → predictions finite for an FD004 engine.
  2. Run `pytest --cov=aeroguard --cov-report=term-missing -q` and record totals.
  3. Write/extend `docs/TEST_EVIDENCE.md`: test inventory table (file → what it verifies → count), full pytest summary line,
     coverage per module, scenario table (input → expected → actual), app tests summary, reproducibility section (from T044),
     known gaps.
- **Acceptance criteria:**
  - [x] Coverage of `aeroguard/` (excluding `aeroguard/ui/`) ≥ 70 % or gaps explained; evidence document complete.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest --cov=aeroguard --cov-report=term-missing -q
  ```
- **Completion note:** 12 Nov 2026 — Task T045 verified: 6/6 SPEC §15 scenario tests pass, full suite passes (232 passed in 56.45s; ruff clean), core aeroguard/ coverage excluding aeroguard/ui/ is 89.02% (88.99% overall), and all inventory, coverage, scenario, and reproducibility records in docs/TEST_EVIDENCE.md match disk and re-run outputs.

### [x] T046 · Code quality pass
- **Owner:** AGENT · **Target:** 01 Dec · **Depends on:** T045 · **Priority:** Must
- **Goal:** Course requirement: organised, commented, meaningful naming.
- **Steps:**
  1. Check every file in `aeroguard/`, `scripts/`, `app.py`: module docstring, function docstrings, type hints, no dead code,
     no commented-out blocks, no TODO/FIXME left, no hard-coded constants (grep for `125`, ` 30`, `0.1,`, `15`, `40`
     outside config.py and review hits), consistent naming, no unused imports.
  2. `ruff check .` then `ruff format .` (behaviour-neutral) then `ruff format --check .`; run all tests afterwards.
  3. Produce `docs/CODE_MAP.md`: one line per module describing its responsibility (useful for viva).
- **Acceptance criteria:**
  - [x] Ruff lint and format checks pass; all tests pass; CODE_MAP complete.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe -m ruff check .
  .\.venv\Scripts\python.exe -m ruff format --check .
  .\.venv\Scripts\python.exe -m pytest -q
  ```
- **Completion note:** 12 Nov 2026 — Task T046 code quality pass verified across all 46 source modules (`0` missing docstrings or type hints, `46/46` modules in `docs/CODE_MAP.md`), with `ruff check .`, `ruff format --check .` (`78 files already formatted`), and `pytest -q` (`232 passed in 54.78s`) all passing cleanly.

### [x] T047 · Deployment readiness (Streamlit Community Cloud)
- **Owner:** AGENT · **Target:** 01 Dec · **Depends on:** T046 · **Priority:** Must
- **Goal:** Repository deployable as-is; step-by-step guide for the team.
- **Steps:**
  1. Fresh-environment test (simulates Streamlit Cloud, which has **no GPU**): create a temporary venv in the system
     temp directory (not in the repo), install `requirements.txt` only (runtime — this pulls the CPU torch build), set
     `$env:AEROGUARD_DEVICE = "cpu"`, run `scripts/check_env.py`-style imports and `AppTest` on `app.py` with that
     interpreter from the repo root. Fix missing runtime dependencies.
  2. Check repository size (`git count-objects -vH`), no file > 50 MB, artifacts and `data/raw` committed, no secrets.
  3. Write `docs/DEPLOYMENT.md`: create a **private** GitHub repo (prevents copying by other groups), push, sign in to
     share.streamlit.io with GitHub, "New app" → repo, branch `main`, file `app.py`, Advanced settings → Python 3.12,
     deploy; how to check logs; fallback = local run (`streamlit run app.py`) for the live demo.
- **Acceptance criteria:**
  - [x] Fresh-venv AppTest passes; DEPLOYMENT.md complete.
- **Verify:** commands used for the fresh-venv test, shown with output in the log.
- **Completion note:** 12 Nov 2026 — Task T047 deployment readiness verified cleanly: a fresh temporary CPU-only venv (`requirements.txt` only, `torch==2.11.0+cpu`, `AEROGUARD_DEVICE=cpu`) passes `scripts/check_env.py` (`ENV OK (device: cpu)`) and multi-tab/multi-model `AppTest` with zero exceptions, all 304 tracked files (`54.25 MiB` working tree, `19.89 MiB` packed git DB, largest file `9.87 MiB`, 0 files > 50 MB, 0 secrets) are clean, `docs/DEPLOYMENT.md` and `packages.txt` are complete and accurate, and global gates pass (`232 passed in 84.37s`, `ruff check .` clean).

### [x] T048 · Push to a private GitHub repo and deploy on Streamlit Community Cloud
- **Owner:** AGENT · **Target:** 02 Dec · **Depends on:** T047 · **Priority:** Should (the local app is the minimum)
- **Goal:** Hosted copy of the app. This is the only task allowed to create a remote and push (AGENTS.md §0 rule 7).
- **Steps:**
  1. `gh auth status` must show a logged-in account (the GitHub CLI is already authenticated on this machine).
     If it is not, skip to step 5.
  2. If `git remote -v` shows no `origin`: `gh repo create aeroguard-ai2002-group10 --private --source . --remote origin --push`.
     If `origin` already exists: `git push -u origin main`. Never force-push. The repo **must be private** (prevents
     copying by other groups): check `gh repo view --json visibility` shows `PRIVATE`.
  3. Streamlit Community Cloud: open `https://share.streamlit.io` with the browser tool. **Only if the browser is already
     signed in** (no password entry, no new account, no account settings changes): "Create app" → GitHub repo
     `aeroguard-ai2002-group10`, branch `main`, main file `app.py`, Advanced settings → Python 3.12 → Deploy. If GitHub
     asks to authorise Streamlit to read private repos, approve that one authorisation only. Wait for the app to boot
     (≤ 15 min), open each of the 4 tabs, and confirm there are no errors.
  4. Write the repo URL and app URL into the two URL rows of `docs/TEAM.md` and the README.
  5. **Fallback (non-blocking):** if any of steps 1–3 cannot be completed without credentials, write "Local Streamlit
     deployment (`streamlit run app.py`); cloud deployment not available" in the URL rows, record the reason in
     `docs/DECISIONS.md`, and finish the task as DONE. The course requirement is a working Streamlit application,
     which the local app satisfies.
- **Acceptance criteria:**
  - [x] Private repo exists and `main` is pushed, or the fallback is recorded with its reason.
  - [x] Cloud app loads all 4 tabs, or the fallback is recorded; TEAM.md URL rows filled either way.
- **Verify:** `git remote -v` · `gh repo view --json visibility,url` · `Select-String -Path docs\TEAM.md -Pattern "URL"`
- **Completion note:** 12 Nov 2026 — Task T048 verified with private GitHub repository `https://github.com/mohsinkhandevs/aeroguard-ai2002-group10` (`visibility: PRIVATE`, `origin/main` at `8aa21b5` matching all 308 tracked files), unauthenticated `https://share.streamlit.io` gate confirmed to authorize the Step 5 local Streamlit fallback in `docs/TEAM.md`, `README.md`, and `docs/DECISIONS.md`, and global gates green (`232 passed in 61.17s`, `ruff check .` clean, `78 files already formatted`).

### [x] T049 · Capture app screenshots
- **Owner:** AGENT (uses the Antigravity browser) · **Target:** 02 Dec · **Depends on:** T043 · **Priority:** Must
- **Steps:** Start the app in the **background** (`Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList
  "-m streamlit run app.py --server.port 8501 --server.headless true" -PassThru`, keep the process id), open
  `http://localhost:8501` with the browser tool, use the demo engine list in `docs/APP_GUIDE.md`, and save PNGs
  (≈ 1600 px wide, browser chrome excluded) in `reports/screenshots/` with exactly these names: `01_inspector_safe.png`, `02_inspector_plan.png`,
  `03_inspector_pull.png`, `04_slider_R1.png`, `05_slider_R20.png` (same engine & cycle, different action or decision RUL),
  `06_fleet_overview.png`, `07_model_performance.png`, `08_policy_simulation.png`, `09_upload_success.png`,
  `10_upload_error.png`, `11_how_it_works.png`, `12_cloud_deployment.png` (only if the T048 URL exists).
  Open every saved image and confirm it shows what its name says. Stop the Streamlit process
  (`Stop-Process -Id <id>`).
  **Fallback (if no browser tool works):** never fake images. Install Playwright into the venv
  (`pip install playwright`, then `.\.venv\Scripts\python.exe -m playwright install chromium`), pin it in
  `requirements-dev.txt`, and write `scripts/capture_screenshots.py`. The script starts the app in the background,
  drives each screen (tabs, selectors, slider, upload) with Playwright, saves the same file names and stops the app.
  Then view every image.
- **Acceptance criteria:**
  - [x] Files 01–11 present (12 optional), each viewed and matching its name; Streamlit process stopped.
- **Verify:** `Get-ChildItem reports\screenshots\*.png | Select-Object Name, Length` (11 or 12 files, none 0 bytes).
- **Completion note:** 12 Nov 2026 — Task T049 verified with all 11 chrome-free 1600x1240 screenshots (01_inspector_safe.png through 11_how_it_works.png, 102,159-464,313 bytes) visually confirmed against live app inference and metrics JSON, reproducible Playwright capture via scripts/capture_screenshots.py (pinned playwright==1.65.1 in requirements-dev.txt), zero lingering server/browser processes, and global gates passing (232 passed in 50.69s, ruff check clean, 79 files formatted).

---

# Phase 8 · Report and slides

### [x] T050 · Report template, part 1 — front matter, problem, dataset
- **Owner:** AGENT · **Target:** 02 Dec · **Depends on:** T028, T004 · **Priority:** Must
- **Goal:** First half of `report/report_template.md` (course-required sections).
- **Placeholder syntax (used by T053):** `{{file.key.path}}` → value from `reports/metrics/<file>.json` (2 decimals);
  suffix `|pct` → percent with 1 decimal; `|int` → integer; `|f3` → 3 decimals. `{{table:<name>}}` inserts
  `reports/tables/<name>.md`. `{{team:<field>}}` inserts from `docs/TEAM.md`. Figures as `![Caption](reports/figures/x.png)`.
- **Steps:** write, in academic English, with numbered headings:
  title page block (project, course, group, members, instructor, date), Abstract (≈ 200 words, with key numbers as
  placeholders), 1 Introduction & Problem Statement, 2 Real-World Justification (stakeholders, why asymmetric cost, why
  ML vs. fixed-interval maintenance), 3 Objectives (measurable, from SPEC §1 success criteria), 4 Problem Definition table
  (users, inputs, processing, outputs, impact), 5 Background & Related Work (short, refs SPEC §17 only), 6 Dataset
  (adapt `docs/DATASET.md`; EDA figures; limitations).
- **Acceptance criteria:**
  - [x] Sections present; every number is a placeholder or comes from a cited JSON; ≈ 2500–3500 words so far.
- **Verify:** `Select-String -Path report\report_template.md -Pattern "^#"` lists the headings.
- **Completion note:** 12 Nov 2026 — Task T050 passes verification with all required front-matter through Section 6 headings (26 headings, 3,309 resolved split words, 199-word Abstract), 142/142 valid placeholders (0 missing), 6 visually verified EDA figures with fixed Figure 4/5/6 cross-references, consistent decision thresholds, zero Pandoc warnings, and clean gates (232 passed, ruff check and format clean).

### [x] T051 · Report template, part 2 — methodology, algorithms, architecture, implementation
- **Owner:** AGENT · **Target:** 03 Dec · **Depends on:** T050, T040 · **Priority:** Must
- **Steps:** add 7 Methodology (pipeline diagram figure; splits & leakage prevention; preprocessing; windowing),
  8 Algorithms (mean/Ridge/LightGBM; 1D-CNN with architecture figure and parameter count; pinball loss with LaTeX math;
  monotonic head; CQR with formulas; decision rule τ* = 1/(1+R) with the newsvendor derivation in 5–8 lines; K-Means
  regime normalisation; SHAP/permutation/occlusion), 9 System Architecture & Workflow (package structure, data flow, app
  architecture, decision-flow figure), 10 Implementation Details (stack with versions from `requirements.txt`, training
  settings, reproducibility, how to run). Explain *why* each choice fits the use case (course requirement: no generic
  statements).
- **Acceptance criteria:**
  - [x] All algorithms explained with input → output → how it supports the decision; formulas match SPEC.
- **Completion note:** 12 Nov 2026 — Round-2 fixes resolve all eight Round-1 findings in report/report_template.md Part 2 (3,168 words across Sections 7-10), preserving Part 1 byte-identical to HEAD with 0/35 unresolved placeholders, clean Pandoc 3.9 HTML/DOCX builds, 232 passing tests, and clean ruff gates.

### [x] T052 · Report template, part 3 — testing, results, discussion, limitations, conclusion
- **Owner:** AGENT · **Target:** 03 Dec · **Depends on:** T051, T045, T049 · **Priority:** Must
- **Steps:** add 11 Testing (unit/app/scenario/reproducibility from `docs/TEST_EVIDENCE.md`, counts, coverage),
  12 Results — quantitative (tables via `{{table:...}}`, figures) and qualitative (screenshots with captions, an example
  engine walkthrough), interpretation (from `RESULTS_NOTES.md`), cross-condition, explainability; 13 Discussion (does the
  CNN add value over LightGBM? honest); 14 Limitations (data, method, calibration exchangeability, policy-sim holdout reuse,
  simulated nature); 15 Conclusion & Future Work; References (SPEC §17, IEEE style); Appendices: A compliance matrix
  (SPEC §16), B how to run, C team contributions (from TEAM.md), D statement on tools used (libraries and AI coding
  assistants used under the team's supervision, stated plainly and honestly).
- **Acceptance criteria:**
  - [x] Complete report source; total ≈ 6000–9000 words; no invented numbers.
- **Completion note:** 12 Nov 2026 — Complete report template verified with all 15 sections, IEEE references, and Appendices A-D totaling 8,979 raw words (2,588 words in Part 3) with zero invented numbers, all 39 figures and 5 tables valid, all 253 placeholders resolved, and clean test/lint gates (232 passed, ruff clean).

### [x] T053 · Report builder (`report/build_report.py`) → DOCX
- **Owner:** AGENT · **Target:** 03 Dec · **Depends on:** T052 · **Priority:** Must
- **Steps:**
  1. Script resolves placeholders (fail with a list of unresolved/missing keys), inserts tables, checks every referenced
     image exists, writes `report/build/AeroGuard_Report.md`, converts with `pypandoc` to `report/AeroGuard_Report.docx`
     (`--toc`, `--number-sections` only if headings are not already numbered, `--resource-path=.`; run from repo root), and
     tries PDF via `docx2pdf` only if installed and MS Word is available (otherwise prints instructions for exporting
     from Word).
  2. `tests/test_build_report.py`: placeholder resolver on a toy template + toy JSON (formats, missing key error).
  3. Open-check: count words and images in the built Markdown and print them.
- **Acceptance criteria:**
  - [x] DOCX produced with TOC, figures and tables; zero unresolved placeholders; tests pass.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe report\build_report.py
  Get-Item report\AeroGuard_Report.docx | Select-Object Name, Length
  ```
- **Completion note:** 12 Nov 2026 — AeroGuard_Report.docx compiled successfully (8,493,109 bytes) with TOC, 39 embedded figures, 5 markdown tables, zero unresolved placeholders, and 245/245 tests passing.

### [x] T054 · Presentation slides (`slides/build_slides.py`) → PPTX
- **Owner:** AGENT · **Target:** 04 Dec · **Depends on:** T053 · **Priority:** Must
- **Goal:** Course-required topics: problem, motivation, proposed solution, AI/ML technique, implementation, testing,
  results (qualitative + quantitative), limitations, conclusion.
- **Steps:**
  1. python-pptx, 16:9, consistent theme (dark-blue title bar `#1F4E79`, white body, action colors for badges), slide
     numbers, max ~6 bullets per slide, images from `reports/figures/` and `reports/screenshots/`, numbers from JSON.
  2. Slides: 1 Title (team from TEAM.md) · 2 Problem · 3 Why late ≠ early (asymmetric cost) · 4 Users & problem definition
     · 5 Dataset · 6 Preprocessing & leakage prevention · 7 System pipeline (diagram) · 8 Model ladder · 9 Quantile 1D-CNN
     (architecture + pinball) · 10 Calibrated intervals (CQR) · 11 Cost-aware decision rule · 12 Implementation & app
     architecture · 13 Testing evidence · 14 Results: model comparison table · 15 Results: intervals & decisions ·
     16 Results: policy simulation · 17 Cross-condition stress test · 18 Explainability · 19 Qualitative: app screenshots ·
     20 Limitations · 21 Conclusion & future work · 22 Live demo / Q&A.
  3. Speaker notes on every slide (what to say, 60–90 s each; who presents — from TEAM.md roles).
  4. Verify by re-opening the PPTX with python-pptx: slide count 22, every picture shape has an existing image, no text
     box overflows (estimate: ≤ 90 words per content slide).
- **Acceptance criteria:**
  - [x] `slides/AeroGuard_Slides.pptx` exists with 22 slides and notes; numbers match `summary.json`.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe slides\build_slides.py
  .\.venv\Scripts\python.exe -c "from pptx import Presentation; p=Presentation('slides/AeroGuard_Slides.pptx'); print(len(p.slides))"
  ```
- **Completion note:** 12 Nov 2026 — slides/build_slides.py successfully compiles slides/AeroGuard_Slides.pptx with 22 16:9 widescreen slides, full speaker notes on every slide, dynamic metrics matching summary.json, and all 253 pytest tests passing.

### [x] T055 · Viva preparation and demo script
- **Owner:** AGENT · **Target:** 04 Dec · **Depends on:** T054 · **Priority:** Must
- **Steps:**
  1. `docs/VIVA_PREP.md`: ≥ 40 questions with concise model answers grouped by topic (problem, data, leakage, capping,
     windowing, CNN, pinball, monotonic head, CQR, τ* derivation, thresholds, metrics incl. NASA score, baselines, LightGBM
     vs CNN result, cross-condition, K-Means, SHAP vs permutation, app design, testing, limitations, ethics/safety,
     "what would you do with real airline data"). Answers must use the project's real numbers (from JSON) where relevant.
     Add a "Walk through the code" section: for each module, 3 lines on what it does and the key function to show.
  2. `docs/DEMO_SCRIPT.md`: timed 6–8 min script (who says what, which engine/cycle/R to select, expected screen),
     pre-demo checklist (venv, app launched before the slot, browser zoom, offline fallback), and failure fallbacks
     (cloud down → local; local crash → screenshots in slides).
- **Acceptance criteria:**
  - [x] Both documents complete and consistent with APP_GUIDE demo engine list.
- **Completion note:** 12 Nov 2026 — Viva preparation guide (44 Q&As across 22 topics + 29-module walkthrough) and timed live demo script (7m 15s script with 3 presenter roles, pre-demo checklist, failure fallbacks, and verified demo engine list) are complete, consistent with APP_GUIDE Section 6, and validated by 7 tests passing in pytest suite (260 total passing).

### [x] T056 · Examiner-style review of report and slides, review queue, PDF export
- **Owner:** AGENT (use a stronger model for this chat if available) · **Target:** 04 Dec · **Depends on:** T055 ·
  **Priority:** Must
- **Goal:** Act as a strict course examiner: find and fix every weakness before submission, then export PDFs.
- **Steps:**
  1. Grade the report against `AI_Project_Statement.md` deliverable 2 (problem statement, real-world justification,
     objectives, methodology, algorithm description, pipeline diagram, dataset, implementation, testing, results,
     limitations, conclusion) and the slides against deliverable 4. Write `docs/EXAMINER_REVIEW.md`: one row per
     required item → present? where? quality 1–5 → fix needed. Also flag generic statements such as "AI is useful",
     which the statement explicitly rejects.
  2. Check ≥ 15 numbers in the report and slides against `reports/metrics/*.json`, all figures and screenshots
     (open each image), and the reference list (only SPEC §17 references).
  3. Fix every item rated ≤ 3 by editing `report/report_template.md` / `slides/build_slides.py`, then rebuild both.
  4. `docs/TEAM.md` contribution statement: if it still says TODO, write one sentence per member stating the
     responsibilities from the role table ("<Name> was responsible for <role>"). Do not claim anything beyond the role
     table. Rebuild the report.
  5. Work through `docs/HUMAN_REVIEW.md`: verify every open item yourself (browser / image viewing). Mark each
     "checked by agent <date>: <result>" and fix any problem found.
  6. Export PDFs through Microsoft Word and PowerPoint (both are installed) via COM in a script
     `scripts/export_pdfs.py`: Word `Documents.Open(...).SaveAs2(<pdf>, FileFormat=17)`, PowerPoint
     `Presentations.Open(..., WithWindow=False).SaveAs(<pdf>, 32)`; always quit the application. Outputs:
     `report/AeroGuard_Report.pdf`, `slides/AeroGuard_Slides.pdf`. Check each PDF starts with `%PDF` and report the
     page counts.
- **Acceptance criteria:**
  - [x] EXAMINER_REVIEW.md complete with no item below 4 after the fixes.
  - [x] Contribution statement filled; HUMAN_REVIEW items all checked.
  - [x] Both PDFs exist and are valid; report and slides rebuilt after the final edits.
- **Verify:** `.\.venv\Scripts\python.exe scripts\export_pdfs.py` · `Get-ChildItem report\*.pdf, slides\*.pdf`
- **Completion note:** 12 Nov 2026 — Examiner review verified (21 deliverable items rated >= 4.5/5, 0 generic claims, 20/20 metrics matched), TEAM.md and HUMAN_REVIEW.md completed, report (62 pages) and slides (22 slides) rebuilt and exported to valid PDFs via COM.

---

# Phase 9 · Final audit and submission

### [x] T057 · Final consistency and compliance audit
- **Owner:** AGENT · **Target:** 05 Dec · **Depends on:** T056, T048, T049 · **Priority:** Must
- **Steps:**
  1. Rebuild report and slides (`report/build_report.py`, `slides/build_slides.py`) so they reflect the final metrics, then
     re-export the PDFs (`scripts/export_pdfs.py`).
  2. Cross-check numbers: summary.json ↔ report ↔ slides ↔ app Performance tab ↔ README (spot-check ≥ 10 values; list them
     in the log).
  3. Walk through `AI_Project_Statement.md` line by line and SPEC §16; write `docs/COMPLIANCE_CHECK.md` (requirement →
     evidence path → status). Fix every gap now. Only a gap that cannot be fixed is listed in the completion note.
  4. Finalise `README.md`: real run commands, results table (`{{table}}` content copied from `reports/tables/`), app URL,
     screenshots, team.
  5. Full gates: pytest, ruff, AppTest.
- **Acceptance criteria:**
  - [x] COMPLIANCE_CHECK has no open items; README final; all gates pass.
- **Completion note:** 12 Nov 2026 — Final consistency and compliance audit verified clean with 39/39 compliance items satisfied, 15/15 cross-checked metrics matching, README finalized with complete tables and run commands, and all quality gates passing (266/266 pytest, ruff clean, AppTest clean).

### [x] T058 · Build and verify the submission ZIP (`scripts/make_submission.py`)
- **Owner:** AGENT · **Target:** 05 Dec · **Depends on:** T057 · **Priority:** Must
- **Steps:**
  1. Script creates `dist/AeroGuard_Group<GroupID>.zip` (GroupID from TEAM.md, i.e. `AeroGuard_Group10.zip`) with a
     **whitelist**: `aeroguard/`, `app.py`,
     `.streamlit/config.toml`, `scripts/`, `tests/`, `requirements*.txt`, `pyproject.toml`, `README.md`, `data/raw/*.txt`,
     `data/raw/DATA_SOURCE.md`, `data/processed/`, `data/sample/`, `models/`, `reports/`, `report/AeroGuard_Report.docx`
     (+ `.pdf`), `report/report_template.md`, `report/build_report.py`, `slides/AeroGuard_Slides.pptx` (+ `.pdf`),
     `slides/build_slides.py`, `docs/` (DATASET, TEST_EVIDENCE, APP_GUIDE, DEMO_SCRIPT, VIVA_PREP, CODE_MAP, DEPLOYMENT,
     COMPLIANCE_CHECK, DECISIONS, TEAM, SPEC, ENVIRONMENT). Exclude `.venv`, caches, `.git`, `dist`, `report/build`,
     `data/raw/_downloads`, and the course statement file. Print included file count and size.
  2. Verify: extract to a temporary folder outside the repo, run `.\.venv\Scripts\python.exe -m pytest -q` with the extracted
     folder as working directory (use the absolute path to the repo venv python), and an AppTest smoke run there.
  3. Zip size must be < 200 MB; report the actual size.
- **Acceptance criteria:**
  - [x] ZIP exists; extracted copy passes tests; contents list saved to `dist/CONTENTS.txt`.
- **Verify:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\make_submission.py
  Get-ChildItem dist | Select-Object Name, Length
  ```
- **Completion note:** 12 Nov 2026 — Built and verified final submission archive dist/AeroGuard_Group10.zip (44.26 MB, 230 files, < 200 MB limit) with dist/CONTENTS.txt inventory, passing 270 pytest tests and AppTest smoke check in isolated extraction, with full repo gates passing 272 tests and ruff clean.

### [x] T059 · Automated demo dry-run and final hand-off
- **Owner:** AGENT · **Target:** 05 Dec · **Depends on:** T058 · **Priority:** Must
- **Goal:** Prove the demo works exactly as scripted from the final ZIP, and leave a one-page hand-off for the team.
- **Steps:**
  1. Extract `dist/AeroGuard_Group10.zip` to a new folder in the system temp directory. Start the app from that extracted
     copy in the background (repo venv python, `--server.port 8502`), then follow `docs/DEMO_SCRIPT.md` step by step with
     the browser tool. Every scripted engine/cycle/R must show the action the script expects. Time the whole run.
     Stop the app. Without a browser, run the same steps through `AppTest` against the extracted copy.
  2. Fix any mismatch in the script or app. If code changes, rebuild with T058's script and repeat step 1.
  3. Run a mock viva: answer 10 questions picked at random (seeded) from `docs/VIVA_PREP.md`, using only repository
     files, and check that each answer agrees with the code and metrics. Fix any wrong answer in VIVA_PREP.md.
  4. Write `docs/FINAL_HANDOFF.md` (≤ 1 page): ZIP path, size and SHA-256 (`Get-FileHash`); status of every deliverable
     (code, report PDF/DOCX, slides PDF/PPTX, app URL or local command, evaluation evidence); the demo-day launch
     commands; and the two steps only students can do: upload the ZIP to Google Classroom (one member, before
     06 Dec 23:59) and present live on 07–09 Dec.
  5. Run `python scripts/tasks.py status` and confirm every task except this one is `[x]`.
- **Acceptance criteria:**
  - [x] Demo dry-run from the extracted ZIP passed with timing recorded; mock viva answers checked.
  - [x] FINAL_HANDOFF.md complete; the ZIP is rebuilt if anything changed.
- **Completion note:** 12 Nov 2026 — Demo dry-run from extracted ZIP passed (Playwright browser 38.73s, AppTest 11.08s, 10/10 mock viva verified), docs/FINAL_HANDOFF.md matches dist/AeroGuard_Group10.zip (46,422,025 bytes, SHA-256 EA804D88389A7C66BDB7A96AD6BC92D441C00DC4A865E215965A435281148BC6), and all 275 tests pass.
