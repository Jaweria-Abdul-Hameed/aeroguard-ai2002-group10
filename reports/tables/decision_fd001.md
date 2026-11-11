| Split | Policy / Model | R | τ* | Accuracy | Macro-F1 | PULL NOW Recall | Critical-Miss Rate | Late Rate | Mean Decision RUL |
|---|---|---|---|---|---|---|---|---|---|
| test_last | Quantile CNN (R=1) | 1 | 0.5000 | 88.0 % | 0.7615 | 70.0 % | 0.0 % | 44.0 % | 72.6391 |
| test_last | Quantile CNN (R=5) | 5 | 0.1667 | 86.0 % | 0.7292 | 100.0 % | 0.0 % | 17.0 % | 56.8315 |
| test_last | Quantile CNN (R=20) | 20 | 0.0500 | 75.0 % | 0.5827 | 100.0 % | 0.0 % | 2.0 % | 44.2134 |
| test_last | LightGBM Point (ŷ) | - | - | 93.0 % | 0.8346 | 70.0 % | 0.0 % | 62.0 % | 77.1556 |
| holdout | Quantile CNN (R=1) | 1 | 0.5000 | 92.6 % | 0.8164 | 86.5 % | 0.0 % | 37.0 % | 81.9342 |
| holdout | Quantile CNN (R=5) | 5 | 0.1667 | 89.0 % | 0.7383 | 99.8 % | 0.0 % | 13.2 % | 67.3482 |
| holdout | Quantile CNN (R=20) | 20 | 0.0500 | 77.9 % | 0.5995 | 100.0 % | 0.0 % | 3.2 % | 55.4039 |
| holdout | LightGBM Point (ŷ) | - | - | 95.2 % | 0.8919 | 88.8 % | 0.0 % | 43.7 % | 86.7134 |
