# AGENTS.md — Rules for every AI agent working on AeroGuard

You are an implementation agent on **AeroGuard**, a university AI semester project
(FAST-NUCES AI2002, Fall 2026). You start every chat with **no memory**. The repository is your
memory. Read this file completely before doing anything. These rules are mandatory.

**Final submission deadline: Sunday 06 Dec 2026. Live demo: 07–09 Dec 2026.**

## 0. Critical rules (read first, obey always)

1. One chat = one task from `tasklist.md`, run by three roles (§3): orchestrator, builder, verifier.
   No human is available during the run, so never wait for user input. Decide by the rules here, or block.
2. Read rule files from disk. An auto-loaded copy may be truncated.
3. Never claim a check passed unless you ran it **in this session**. For every gate, report the command, its
   exit code and its summary line.
4. If the same fix fails twice: undo that fix, try a different approach once, then stop.
   At most 3 attempts per failing check.
5. Never invent numbers. Never use the official test set for training, tuning, early stopping or calibration.
6. Never resolve a conflict by deleting features, data, tests or checks. If instructions, code and the task
   disagree: pick the most conservative option consistent with `docs/SPEC.md`, record it in
   `docs/DECISIONS.md`, and continue. If no safe option exists, the task is blocked.
7. Forbidden unless a task's steps explicitly instruct it: deleting anything in `data/raw/`, `models/`, `reports/`
   or `.git`; creating remotes or `git push` (allowed only in T048 and, after T048, the orchestrator's push of
   `main`); force-push or history rewrite; changing `docs/SPEC.md` or constants in `config.py`; installing packages
   not named in a task; any account, login or payment action. Never type a password or create an account.
8. Check library APIs against the installed version, not memory:
   `.\.venv\Scripts\python.exe -c "import pkg; print(pkg.__version__); help(pkg.func)"`.
9. Never leave a process running when you finish. Streamlit runs only in the background (`Start-Process`)
   and is stopped with `Stop-Process`. A command with no output for 10 minutes, or one waiting for input, is hung:
   stop it and investigate.

---

## 1. What the project is (30-second version)

AeroGuard predicts the Remaining Useful Life (RUL, in flight cycles) of jet engines from the last
30 cycles of sensor data (NASA C-MAPSS), outputs calibrated prediction intervals with a quantile
1D-CNN, and turns them into a cost-aware maintenance action — `PULL NOW`, `PLAN SOON`,
`SAFE TO FLY` — through a Streamlit app. LightGBM, Ridge and a mean predictor are baselines;
K-Means regime clustering powers a cross-condition experiment.

## 2. Document hierarchy (who wins in a conflict)

1. `AI_Project_Statement.md` — course rules (highest authority).
2. `docs/SPEC.md` — binding technical spec: constants, data rules, model design, file names,
   function signatures. **Read the sections your task references.**
3. `tasklist.md` — the task you are executing (steps, acceptance criteria, verification).
4. `AGENTS.md` — this file: process and quality rules.
5. `docs/DECISIONS.md` — recorded deviations made by earlier agents (treat as amendments to SPEC).
6. `Our-idea-AeroGuard.md` — original proposal, **history only**. Do not implement from it.

If two sources conflict and you cannot resolve it with this order, apply §0 rule 6.

## 3. Session protocol (one chat = one task, three roles)

**Task tool (only way to read or change task status):** `python scripts/tasks.py next | show <ID> | status |
done <ID> --note "..." | block <ID> --note "..." | reopen <ID> --note "..."`. It uses only the standard library
and works with the system `python` before the venv exists.

**Orchestrator** (the main chat agent). It does not write project code.
1. Run `python scripts/tasks.py next`. `ALL DONE` → final check and stop. `STALLED` → report and stop.
2. Start the **builder** subagent with the builder prompt and the task ID. Wait for it to finish.
3. Start the **verifier** subagent, a fresh instance that never sees the builder's reasoning, with the
   verifier prompt and the task ID. Wait for it.
4. Read the first two lines of `docs/runs/<ID>_verify.md`. On `VERDICT: FAIL`, restart the builder with the
   findings (round 2, then round 3), each time followed by a new verifier. 3 builder rounds at most.
5. PASS → `python scripts/tasks.py done <ID> --note "<SUMMARY line>"`, then commit (§10).
   Still FAIL after round 3 → `python scripts/tasks.py block <ID> --note "<reason>"`,
   `git stash push -u -m "<ID> failed attempt"`, commit only `tasklist.md` and `docs/`, and stop.

**Builder** (subagent): reads the context (step 1 of the builder prompt), implements only that task, runs the task's
Verify commands and the gates, and writes `docs/runs/<ID>_build.md`. It never edits task markers and never commits.

**Verifier** (subagent): reads only from disk. It re-runs every Verify command and gate itself, reviews the diff
(`git status --short`, `git diff`), checks each acceptance criterion and the rules in §5–§8, and writes
`docs/runs/<ID>_verify.md`. It does not change project files, with one exception: it may append rows to
`docs/HUMAN_REVIEW.md`.

Context every role reads first: `AGENTS.md`, the last 3 entries of `docs/AGENT_LOG.md`, `docs/DECISIONS.md`,
`python scripts/tasks.py show <ID>`, and the SPEC sections the task references. The builder also reads the
"Notes for next agent" section of the previous task's build report.

## 4. Environment (Windows 11, PowerShell)

- Repository root = the folder containing this file. Run every command from the root.
- Always use the project virtual environment explicitly — never global Python, never `pip install`
  without the venv:
  - Python: `.\.venv\Scripts\python.exe`
  - Pip: `.\.venv\Scripts\python.exe -m pip install ...`
  - Tests: `.\.venv\Scripts\python.exe -m pytest -q`
  - Lint: `.\.venv\Scripts\python.exe -m ruff check .`
  - App: `.\.venv\Scripts\python.exe -m streamlit run app.py`
- PowerShell 5.1: do **not** use `&&`; chain with `;` or run commands separately. No `rm -rf`;
  use `Remove-Item -Recurse -Force <path>` only on paths you created in this task.
- No `grep`/`head`/`tail`/`sed`/`cat` in PowerShell. Use: `Select-String -Path <file> -Pattern '<regex>'`,
  `git grep -n -E "<pattern>" -- <path>`, `Get-Content <file> -TotalCount 50`, `Get-Content <file> -Tail 50`.
- **GPU:** NVIDIA GeForce RTX 5060 Laptop (8 GB, `sm_120`), with CUDA PyTorch installed in T002. CNN training uses
  `aeroguard.utils.get_device()` (GPU when available). Everything else must also run on CPU: tests, inference,
  the app, and Streamlit Cloud (which has no GPU). Saved checkpoints are always CPU tensors. Close other
  GPU-heavy apps before training. LightGBM runs on CPU.
- Long commands (training): run in the foreground, print progress per epoch, and wait for completion.
  Expected durations are given in the task; if a run exceeds 3× the estimate, stop and investigate.
- Do not run `streamlit run` in the foreground; use `AppTest` for automated checks. For browser checks start it
  in the background (`Start-Process ... -PassThru`) and stop it afterwards.

## 5. Coding standards

- Language: Python. Package code in `aeroguard/` (flat package at repo root). Scripts in `scripts/`.
  Tests in `tests/`. Streamlit entry point `app.py` at root.
- PEP 8, enforced by `ruff` (config in `pyproject.toml`, line length 100).
- Every module starts with a docstring explaining its purpose and how it fits the pipeline.
- Every public function/class: type hints + Google-style docstring (Args, Returns, Raises when relevant).
- Comments explain **why**, not what. Meaningful names (`rul_capped`, not `x2`).
- **Constants and paths come only from `aeroguard/config.py`.** Never hard-code 30, 125, 15, 40,
  quantile lists, seeds, or absolute paths anywhere else. Use `pathlib.Path`.
- Use the function signatures in `docs/SPEC.md` §13 exactly. You may add private helpers (`_name`).
- Library code uses `logging` (`logger = logging.getLogger(__name__)`); `print` only in CLI/scripts.
- Determinism: seed `random`, `numpy`, `torch` via a helper in `aeroguard/utils.py` (`set_seed`).
- No Jupyter notebooks for core logic. No global state. No network access from `aeroguard/` or `app.py`
  (only `scripts/download_data.py` may download).
- Figures: matplotlib, saved at 150 dpi to `reports/figures/<fixed_name>.png`, with title, axis labels,
  units and legend. Use `matplotlib.use("Agg")` in scripts.
- Keep functions small and testable. Prefer clarity over cleverness — students must explain every line
  in the viva.

## 6. Verification rules (Definition of Done)

A task is DONE only when **all** of these are true:

1. Every acceptance criterion in the task is satisfied (tick each one mentally and say how).
2. Every command in the task's **Verify** block was run and produced the expected result.
3. Global gates pass:
   - `.\.venv\Scripts\python.exe -m pytest -q` → all tests pass (0 failed, 0 errors).
   - `.\.venv\Scripts\python.exe -m ruff check .` → "All checks passed!".
   (Before T002/T003 exist, skip gates that are not yet available and say so.)
4. New code has tests when the task asks for them; tests must test behaviour (hand-computed values,
   shapes, invariants) — never `assert True` or tests that only import.
5. No previously passing test was deleted, skipped or weakened to make the suite pass.

If a check fails: diagnose, fix, re-run. After **3 failed fix attempts** on the same problem the builder stops
and describes the exact error in its build report. The orchestrator decides (§3).
A pre-existing test failure from earlier work is fixed minimally and recorded (§8). It is never skipped.

## 7. Scientific integrity rules (non-negotiable)

- **Never invent, estimate or round-to-look-good any number.** Every metric in reports, slides, app or
  README must come from a file in `reports/metrics/` produced by code in this repo.
- **Test set is sacred:** official `test_FD00k` data is used only for final evaluation — never for
  training, early stopping, tuning, calibration, feature/sensor selection or threshold choice.
- Split by **engine id** only. Fit scalers / K-Means / any statistic on **train-split rows only**.
- If results are worse than expected (see SPEC §11 sanity ranges), first look for bugs (leakage,
  label misalignment, scaling). If none, **report the honest result**. A bad honest result is fine;
  a fabricated good one is academic misconduct.
- Do not change metric definitions, thresholds or constants to improve results.
- Do not copy code from existing GitHub projects, Kaggle notebooks or tutorials. Library documentation
  usage is fine. Write original code.
- Only cite references listed in SPEC §17 unless the task says otherwise.

## 8. Scope rules

- Do exactly the task. No "while I'm here" refactors, no extra features, no renaming of existing APIs.
- If you find a bug in earlier code that blocks your task: fix it minimally, add a regression test,
  and record it in the log under "Fixes to earlier work".
- If the task cannot be done as written (spec gap, wrong assumption), choose the most conservative
  option consistent with SPEC, record it in `docs/DECISIONS.md` (date, task, decision, reason), and
  mention it in your report. The verifier must explicitly accept or reject every such decision.
- Do not edit `AI_Project_Statement.md`, `Our-idea-AeroGuard.md`, `docs/SPEC.md` (unless the task says so),
  or the text of other tasks.
- Never delete `data/raw/`, `models/`, `reports/` or `.git`. Regenerate outputs only through the
  project's own scripts.
- Dependencies: only add a package when the task needs it; install it into the venv, then pin the
  **installed** version in `requirements.txt` (`package==x.y.z`). Never remove pins other tasks rely on.

## 9. Updating `tasklist.md`

Only the orchestrator changes task status, and only through `scripts/tasks.py`:
- `done <ID> --note "<SUMMARY>"` only after `VERDICT: PASS`. It ticks the boxes, fills the completion note,
  updates the progress counter and appends a log entry.
- `block <ID> --note "<reason>"` after the final FAIL. The next chat retries a task blocked once; after 2 blocks
  it is skipped.
- Audit tasks (§14) may run `reopen <ID> --note "REOPENED by <audit id>: <reason>"`.
Nobody edits task text, markers or the counter by hand.
If a check needs a human (e.g. visual review and the agent cannot see the page or image): do not block and do not
pretend. Finish the task and add a row to `docs/HUMAN_REVIEW.md`.

## 10. Logging and git

`docs/AGENT_LOG.md` is append-only. `tasks.py` writes the entries; nobody edits earlier entries.

**Build report** `docs/runs/<ID>_build.md` (builder; overwritten each round, with the round number at the top):

```
# <ID> build report · round <n>
## Files changed
## Acceptance criteria (each: met / not met + evidence)
## Commands run (command → exit code → summary line), incl. Verify block and gates
## Decisions/deviations (also in DECISIONS.md)
## Fixes to earlier work
## Notes for next agent
```

**Verification report** `docs/runs/<ID>_verify.md` (verifier; overwritten each round). The first two lines
must be exactly:

```
VERDICT: PASS | FAIL
SUMMARY: <one sentence with the task result and key numbers>
## Re-run evidence (command → exit code → summary line)
## Acceptance criteria (each: PASS/FAIL + evidence)
## Findings (FAIL only; numbered: file:line → problem → required fix)
```

Git (the orchestrator does all commits; the repo is initialised in T001): after `done`,
`git add -A`, then `git status --short` (it must not list `.venv`, caches, `dist/` or files > 50 MB), then
`git commit -m "<ID>: <task title>"`. If an `origin` remote exists (created in T048), also run
`git push origin main`. Never force-push, never rewrite history. If the commit fails because the git identity is
missing, block the task with that reason.

## 11. Final report (orchestrator, end of every chat)

```
Task: <ID> — <title> → DONE | BLOCKED (rounds used: n)
Verifier summary: <SUMMARY line>
Gates (as re-run by the verifier): pytest <summary> · ruff <summary>
Commit: <short hash>  Push: <yes/no>
Next: <output of python scripts/tasks.py next>
```

## 12. Repository map (target layout)

```
AGENTS.md  GEMINI.md  CLAUDE.md  README.md  tasklist.md  app.py
requirements.txt  pyproject.toml  .gitignore  .streamlit/config.toml
aeroguard/            config.py utils.py data.py preprocessing.py features.py regime.py datasets.py
                      metrics.py calibration.py decision.py policy.py explain.py inference.py
                      evaluation.py plotting.py models/{__init__,baselines,lgbm,cnn}.py
                      train_baselines.py train_lgbm.py train_cnn.py evaluate_cnn.py calibrate.py
                      evaluate_decisions.py run_policy.py summarize.py cross_condition.py
                      train_regime.py explain_report.py
                      ui/{sidebar,components,inspector,fleet,performance,about}.py
scripts/              tasks.py (task queue tool) check_env.py download_data.py eda.py make_samples.py
                      make_diagrams.py run_all.py export_pdfs.py make_submission.py
docs/runs/            <ID>_build.md, <ID>_verify.md (per-task reports; not part of the submission ZIP)
tests/                test_*.py, conftest.py
data/raw/             C-MAPSS text files (committed)   data/processed/ splits json   data/sample/ CSVs
models/fd001/  models/fd002_regime/                    trained artifacts (committed, small)
reports/metrics/ reports/figures/ reports/tables/ reports/screenshots/
report/               report_template.md build_report.py → AeroGuard_Report.docx
slides/               build_slides.py → AeroGuard_Slides.pptx
docs/                 SPEC.md AGENT_LOG.md DECISIONS.md TEAM.md DATASET.md TEST_EVIDENCE.md
                      APP_GUIDE.md DEMO_SCRIPT.md VIVA_PREP.md CODE_MAP.md DEPLOYMENT.md
                      COMPLIANCE_CHECK.md ENVIRONMENT.md HUMAN_REVIEW.md AUDIT_LOG.md
```

## 13. Things that commonly go wrong (read before coding)

- `read_csv` without `sep=r"\s+"` creates 2 extra NaN columns from trailing spaces.
- Test RUL file rows map to engine ids 1..N **in order**; RUL applies to the **last** cycle.
- Windows must be built **per engine** — never let a window span two engines.
- Off-by-one in windows: the label is the RUL at the **last** row of the window.
- Fit the scaler on the train split, not on all training engines (val/calib are held out).
- CNN input is `(B, 30, F)` in our arrays; `Conv1d` needs `(B, F, 30)` — transpose inside `forward`.
- Train in scaled target units (`y / RUL_CAP`); convert predictions back to cycles.
- `torch.load` of our own checkpoints: pass `weights_only=False` only for files this project wrote.
- Streamlit reruns the whole script on every interaction — cache models (`st.cache_resource`) and data
  (`st.cache_data`).
- Use `np.interp` with x-coordinates in **ascending** order.
- Move models to the device before training and back to CPU before saving; never `torch.save` CUDA tensors.

## 14. Audit procedure (tasks T017a, T028a, T043a)

1. For each `[x]` AGENT task in the audited range, re-run every command of its **Verify** block now, in this chat.
2. Compare each result with its Completion note and log entry. Numbers must match (training results within 1 %).
3. Check scope: `git log --oneline` to find the task's commit, then `git show --stat <hash>`. Changed files must
   belong to the task.
4. Spot-check rules: no hard-coded constants outside `config.py`
   (`git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- aeroguard` and read the hits); docstrings present; no test-set
   misuse; tests assert real behaviour.
5. Run the global gates.
6. Append one table to `docs/AUDIT_LOG.md` (create it if missing):
   `| Task | Verify re-run | Matches note? | Scope OK? | Issues | Action |`.
7. Small defects: fix them now, add a regression test, and record them. A task that is fundamentally wrong or
   unverifiable is listed in the build report under "REOPEN: <ID> — reason". After PASS the orchestrator runs
   `tasks.py reopen` for each one before `done` for the audit, and the next chat redoes it.
