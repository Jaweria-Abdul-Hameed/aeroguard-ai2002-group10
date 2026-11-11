# Human Review Queue

Checks an agent could not perform itself (for example visual review without a browser). Agents append items;
the team ticks them in T056. Agents never tick items here.

| # | Added (date, task) | What to check | Where | Done |
|---|---|---|---|---|
| 1 | 11 Nov 2026, T033 | Visual review of 4 explainability figures: SHAP beeswarm (`shap_summary_fd001.png`), LightGBM aggregated bar (`shap_sensor_importance_fd001.png`), CNN permutation bar (`cnn_permutation_importance_fd001.png`), side-by-side ranking comparison (`importance_comparison_fd001.png`). Verify labels, symbols, and formatting at 150 dpi. | `reports/figures/` | [ ] |
