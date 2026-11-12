# Decision Log

Deviations from `docs/SPEC.md` or choices the SPEC left open. Agents append rows; these rows act as
amendments to the SPEC. Planned changes vs. the original proposal are in SPEC §2 and are not repeated here.

| Date | Task | Decision | Reason |
|---|---|---|---|
| 11 Nov 2026 | T023 | Add optional `clip_zero: bool = True` parameter to `apply_cqr_interval` and `apply_lower_quantile_shifts` (defaulting to `True` for SPEC §9 non-negative RUL clipping). | SPEC §9 clips calibrated lower bounds and quantiles at `0` (RUL ≥ 0), whereas T023 step 2 tests standard normal `y ~ N(0, 1)` with `[-0.5, 0.5]` and `[-3, 3]` where negative values must remain unclipped to verify ~80% CQR coverage and `P(y < q̃_τ) ≈ τ`. Default `clip_zero=True` keeps all SPEC §13 call sites identical to SPEC §9 while allowing `clip_zero=False` for real-valued synthetic tests; when `clip_zero=True`, `0.50` in `apply_lower_quantile_shifts` and `hi` in `apply_cqr_interval` are also clipped at `0.0` so curve monotonicity and `0 <= lo <= hi` hold even if raw `q50 < 0`. |
| 12 Nov 2026 | T046 | Add `[tool.ruff.format] exclude = ["*.md"]` in `pyproject.toml`. | Installed `ruff 0.17.4` includes `*.md` by default and attempts to reformat fenced Python blocks inside `docs/SPEC.md`, which `AGENTS.md` §0 rule 7 and §8 forbid editing; excluding `*.md` from `ruff format` keeps `docs/SPEC.md` untouched while still formatting and checking all Python source and test files cleanly. |
| 12 Nov 2026 | T047 | Add `packages.txt` at the repository root containing `libgomp1`. | `requirements.txt` passes the fresh CPU-only Windows verification (`torch==2.11.0+cpu`, `ENV OK`, `AppTest` 0 exceptions), but Streamlit Community Cloud runs on a minimal Debian Linux container where the `lightgbm==4.7.0` `manylinux` wheel links against `libgomp.so.1` (`libgomp1` apt package). Adding `packages.txt` ensures cloud builds install `libgomp1` automatically without affecting local Python or test runs. |
