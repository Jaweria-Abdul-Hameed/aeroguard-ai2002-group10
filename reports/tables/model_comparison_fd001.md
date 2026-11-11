| Model | RMSE | MAE | NASA Score (Sum) | Late Rate | RMSE (Uncapped) |
|---|---|---|---|---|---|
| Mean Baseline | 41.9148 | 34.83 | 33055.1562 | 50.0 % | 43.043 |
| Ridge Regression | 16.1956 | 13.2928 | 448.0277 | 56.0 % | 17.3962 |
| LightGBM (Point) | 13.3045 | 9.963 | 277.794 | 62.0 % | 14.4129 |
| LightGBM (Quantile q50) | 13.7154 | 10.1064 | 323.1926 | 65.0 % | 14.4932 |
| Quantile 1D-CNN (q50) | 17.3194 | 14.0618 | 493.0772 | 44.0 % | 18.8593 |
| MSE 1D-CNN (Ablation) | 22.1918 | 16.4149 | 3152.8521 | 62.0 % | 23.0179 |
