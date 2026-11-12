# T050 build report · round 2

## Files changed
- `report/report_template.md` (modified): Fixed both findings from `docs/runs/T050_verify.md` round 1:
  1. Line 59 (Section 2.1): Updated `PLAN SOON` window from `($16$–$40$ cycles)` to `($15 < \text{Decision RUL} \le 40$ cycles)` to align strictly with `docs/SPEC.md` §3/§15 and Sections 1.3 and 4.
  2. Lines 188 & 192 (Section 6.5): Fixed swapped figure cross-references so line 188 references `(Figure 4)` right above `eda_sensor_std_fd001.png` (Figure 4) and line 192 references `Figure 5` and `Figure 6` right above `eda_sensor_trends_fd001.png` (Figure 5) and `eda_rul_correlation_fd001.png` (Figure 6).

## Acceptance criteria (each: met / not met + evidence)
- [x] **Sections present; every number is a placeholder or comes from a cited JSON; ≈ 2500–3500 words so far:** **met**
  - `Select-String -Path report\report_template.md -Pattern "^#"` lists all 26 required headings: `# {{team:Project}}`, `## Project Team`, `# Abstract`, `# 1. Introduction & Problem Statement` (`1.1`–`1.3`), `# 2. Real-World Justification` (`2.1`–`2.3`), `# 3. Objectives`, `# 4. Problem Definition`, `# 5. Background & Related Work` (`5.1`–`5.4`), and `# 6. Dataset` (`6.1`–`6.7`).
  - All `142` placeholders (`120` unique) resolve with `0` missing keys (`Missing placeholders: []`) against `reports/metrics/eda_summary.json`, `reports/metrics/summary.json`, `reports/metrics/regime_fd002.json`, and `docs/TEAM.md`; Table 3 matches `aeroguard.config.SENSOR_INFO` and `FD001_DROP_SENSORS` across all `21` channels; only `docs/SPEC.md` §17 citations `[1]`–`[13]` are used.
  - All `6` embedded EDA figures in `reports/figures/` exist (`Missing images: []`), were visually inspected, and match prose cross-references `Figure 1` through `Figure 6` in document order (`146`: Figures 1–2; `182`: Figure 3; `188`: Figure 4; `192`: Figures 5–6).
  - Continuous decision threshold wording in Section 2.1 (`$15 < \text{Decision RUL} \le 40$ cycles`) matches `docs/SPEC.md` §3/§15 and Sections 1.3 and 4.
  - Word counts: Abstract = `199` resolved words (`≈ 200 words`); full document = `3,223` raw split tokens / `3,309` resolved split tokens (`3,491` resolved alphanumeric words), within `2500–3500`. `pypandoc` renders cleanly to HTML (`37,178` chars) and DOCX (`2,116,475` bytes).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `Select-String -Path report\report_template.md -Pattern "^#"` (Verify) → `0` → Listed all 26 Markdown headings (`# {{team:Project}}`, `## Project Team`, `# Abstract`, `# 1.`–`# 6.`).
- `.\.venv\Scripts\python.exe -` (placeholder, image/cross-ref, Table 3 vs `config.py`, citation, word-count, and `pypandoc` HTML/DOCX check) → `0` → `Placeholders total: 142 unique: 120`, `Missing placeholders: []`, `Images: 6 Missing images: []`, `Figure refs lines: [(146, ['Figure 1', 'Figure 2']), (182, ['Figure 3']), (188, ['Figure 4']), (192, ['Figure 5', 'Figure 6'])]`, `Citations: [1..13]`, `Abstract words: 199`, `Total raw split: 3223 resolved split: 3309 resolved alnum: 3491`, `Table 3 vs config: OK (21 rows)`, `Pandoc HTML chars: 37178 DOCX bytes: 2116475`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate) → `0` → `All checks passed!`.
- `.\.venv\Scripts\python.exe -m ruff format --check .` → `0` → `79 files already formatted`.
- `git status --short; Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'streamlit|chromium|chrome' }` → `0` → Only `?? docs/runs/T050_build.md`, `?? docs/runs/T050_verify.md`, `?? report/report_template.md`; zero lingering processes.
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate) → `0` → `232 passed in 55.09s`.

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- **T051 / T052 (`report/report_template.md` parts 2 & 3):**
  - Headings in Part 1 are already explicitly numbered (`# 1. Introduction & Problem Statement`, `## 1.1 ...`, ..., `# 6. Dataset`, `## 6.7 ...`), while `# {{team:Project}}`, `## Project Team`, and `# Abstract` are unnumbered front matter. Continue numbering from `# 7. Methodology` through `# 15. Conclusion & Future Work` (`References` and `Appendices A–D` after Section 15).
  - Keep citing only `docs/SPEC.md` §17 references `[1]`–`[13]`, and preserve `Figure 1`–`Figure 6` numbering when introducing `Figure 7+` in Part 2/Part 3.
- **T053 (`report/build_report.py`):**
  - Because headings are already numbered in Markdown, invoke Pandoc with `--toc` and `--resource-path=.` **without** `--number-sections` (per T053 step 1).
  - Supported placeholder conventions used in `report/report_template.md`:
    1. `{{file.key.path}}` (2 decimals), `{{file.key.path|pct}}` (multiplies fraction in `[0, 1]` by `100` and appends `%` with 1 decimal), `{{file.key.path|int}}` (rounded integer), `{{file.key.path|f3}}` (3 decimals). Every JSON key path uses pure dot-separated dict keys (`Mapping` traversal, no list indexing).
    2. `{{team:Project}}`, `{{team:Course}}`, `{{team:University}}`, `{{team:Group ID}}`, `{{team:Section}}`, `{{team:Instructor}}`, `{{team:GitHub repository URL}}`, `{{team:Streamlit app URL}}` match exact `Field` names in `docs/TEAM.md`; `{{team:Members}}` inserts the `## Members` Markdown table from `docs/TEAM.md`.
