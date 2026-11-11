# T040 build report · round 1

## Files changed
- `scripts/make_diagrams.py`: CLI script and diagram generator functions (`build_pipeline_diagram`, `build_cnn_architecture_diagram`, `build_decision_flow_diagram`) using Matplotlib (`FancyBboxPatch`, `annotate`), exact SPEC terms, slide dimensions (≥ 1600 px wide at 150 dpi), minimum 10 pt font, and zero box/label overlaps.
- `reports/figures/pipeline_diagram.png`: Generated end-to-end pipeline architecture diagram (2700 × 1770 px, 708 KB).
- `reports/figures/cnn_architecture.png`: Generated Quantile 1D-CNN layer stack and monotonic head architecture diagram (2520 × 1680 px, 446 KB).
- `reports/figures/decision_flow.png`: Generated cost-aware maintenance decision flow diagram (2520 × 1680 px, 539 KB).
- `tests/test_diagrams.py`: Unit and integration test suite testing diagram generation in isolated directories, verifying dimensions (width ≥ 1600 px, height ≥ 1000 px), PNG validity via Pillow, non-empty file size (> 100 KB), and CLI execution.
- `docs/HUMAN_REVIEW.md`: Appended item 2 to human review queue for visual review of the 3 presentation diagrams.

## Acceptance criteria (each: met / not met + evidence)
- [x] 3 PNGs, legible text (min font 10 pt at 100 % zoom), no overlapping boxes: MET.
  - Evidence: All 3 images exist in `reports/figures/` (`pipeline_diagram.png`: 2700 × 1770 px, `cnn_architecture.png`: 2520 × 1680 px, `decision_flow.png`: 2520 × 1680 px; all ≥ 1600 px wide at 150 dpi). Visually reviewed via `read_file` image inspector; confirmed minimum 10 pt typography throughout, clean semantic color palettes, and zero overlapping boxes or arrow labels. Added verification item 2 to `docs/HUMAN_REVIEW.md`.
- [x] Diagram 1 (pipeline_diagram.png): Raw C-MAPSS → targets & capping → engine split → scaling (or K-Means regimes) → 30-cycle windows → dual modeling branches → CQR calibration → cost-aware decision (τ* = 1/(1+R)) → action → Streamlit app; evaluation branch (metrics, policy simulation, SHAP): MET.
  - Evidence: `build_pipeline_diagram` accurately maps all 10 stages from raw data ingest through sacred test barrier, normalization tracks (Standard FD001 vs Regime FD002), sequence windowing (W=30), tabular features (56 stats) vs deep tensor (30×14), conformal calibration (CQR), asymmetric decision rule (τ* = 1/(1+R)), Streamlit UI tabs, and multi-faceted evaluation branch (point benchmarks, CQR coverage, policy simulation, and XAI explainability).
- [x] Diagram 2 (cnn_architecture.png): layer stack with tensor shapes (30×14 → 30×32 → 15×64 → 13×128 → 128 → 64 → 7) and monotonic head: MET.
  - Evidence: `build_cnn_architecture_diagram` explicitly renders each ConvBlock with full layer details and tensor dimensions (30×14 input → 30×32 ConvBlock 1 → 15×64 ConvBlock 2 with MaxPool → 13×128 ConvBlock 3 → 128 AdaptiveAvgPool & Flatten → 64 Dense → 7 raw output logits `[m, d1..d6]`). The right panel details the Monotonic Quantile Head formulas (`q50 = m`, subtractive lower offsets `q25, q10, q05`, additive upper offsets `q75, q90, q95`), proves strict ordering via `softplus(x) > 0`, rescale by `RUL_CAP = 125`, and outlines multi-quantile Pinball Loss optimization.
- [x] Diagram 3 (decision_flow.png): quantiles → calibrated lower curve → τ*(R) → decision RUL → thresholds → badge: MET.
  - Evidence: `build_decision_flow_diagram` presents a 4-column progressive workflow: Step 1 (Raw CNN Quantiles) → Step 2 (Calibrated Lower Curve via CQR shifts) → Step 3 (Planner Risk Ratio R ∈ [1, 20]) → Step 4 (Optimal Quantile τ*(R) = 1/(1+R)) → Step 5 (Continuous Decision RUL Interpolation via `np.interp`) → Step 6 (Fixed Operational Thresholds & Action Badges: PULL NOW ≤ 15, PLAN SOON 16..40, SAFE TO FLY > 40).
- [x] Labels match SPEC terms exactly: MET.
  - Evidence: Checked all terms against `docs/SPEC.md` and `aeroguard/config.py`. All constants (`RUL_CAP`, `WINDOW`, `PULL_THRESHOLD`, `PLAN_THRESHOLD`, `FIG_DPI`) imported from config; zero hardcoded constants outside config (`git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- scripts/make_diagrams.py` returned 0 matches).
- [x] Test suite: MET.
  - Evidence: `tests/test_diagrams.py` passed 3/3 tests verifying generation, isolated directory output, PNG format, resolution (width ≥ 1600 px, height ≥ 1000 px), and CLI invocation.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- scripts/make_diagrams.py` → 1 (0 matches) → no hardcoded constants outside config
- `git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- tests/test_diagrams.py` → 1 (0 matches) → no hardcoded constants outside config
- `.\.venv\Scripts\python.exe -m ruff check scripts\make_diagrams.py tests\test_diagrams.py` → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -m pytest tests\test_diagrams.py -q` → 0 → `3 passed in 7.45s`
- `.\.venv\Scripts\python.exe scripts\make_diagrams.py` (Task Verify command 1) → 0 → `Generated 3 diagrams successfully in reports\figures`
- `Get-ChildItem reports\figures\pipeline_diagram.png, reports\figures\cnn_architecture.png, reports\figures\decision_flow.png` (Task Verify command 2) → 0 → `pipeline_diagram.png (708,257 B), cnn_architecture.png (445,699 B), decision_flow.png (539,253 B)`
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate 2) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate 1) → 0 → `201 passed in 61.69s`

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- Task T041 (Tab 4 — How it works / About) can now directly display `pipeline_diagram.png` in Streamlit via `st.image("reports/figures/pipeline_diagram.png")` alongside the model explainability, decision rule formulas, and C-MAPSS dataset documentation.
- The three generated PNGs are also ready for report compilation (T047–T050) and viva presentation slides.
