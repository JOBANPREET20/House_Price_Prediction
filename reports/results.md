# Results — House Price Prediction

Selected model: **Stacking Ensemble** (highest mean CV RMSE).

## Cross-validation (5-fold x 1 repeats, training set, n=16512)

| Model | RMSE | MAE | MAPE | R² | Fit time (s) |
|---|---|---|---|---|---|
| **Stacking Ensemble** | 45,274 ± 1,253 | 29,527 ± 430 | 0.164 ± 0.003 | 0.847 ± 0.005 | 12.02 |
| LightGBM | 46,007 ± 1,171 | 29,973 ± 429 | 0.165 ± 0.003 | 0.842 ± 0.005 | 0.82 |
| CatBoost | 46,426 ± 1,159 | 30,725 ± 372 | 0.171 ± 0.004 | 0.839 ± 0.005 | 0.55 |
| XGBoost | 46,802 ± 1,459 | 30,782 ± 574 | 0.172 ± 0.004 | 0.836 ± 0.007 | 20.55 |
| Random Forest | 49,470 ± 1,239 | 32,951 ± 583 | 0.184 ± 0.004 | 0.817 ± 0.006 | 8.02 |
| Ridge Regression | 68,596 ± 1,470 | 49,663 ± 1,106 | 0.286 ± 0.007 | 0.648 ± 0.015 | 0.02 |
| Dummy baseline | 115,617 ± 1,360 | 91,391 ± 1,127 | 0.621 ± 0.016 | -0.000 ± 0.000 | 0.02 |

## Held-out test set (n=4128), 95% bootstrap CI

| Model | RMSE | MAE | MAPE | R² |
|---|---|---|---|---|
| Stacking Ensemble | 44,081 (42,134–46,024) | 29,001 (27,972–29,999) | 0.161 (0.152–0.173) | 0.852 (0.838–0.865) |
| LightGBM | 45,180 (43,094–47,119) | 29,538 (28,441–30,576) | 0.165 (0.156–0.177) | 0.844 (0.830–0.858) |
| CatBoost | 45,080 (43,228–47,032) | 30,194 (29,218–31,223) | 0.172 (0.162–0.184) | 0.845 (0.831–0.857) |
| XGBoost | 45,208 (43,331–47,189) | 29,850 (28,835–30,850) | 0.168 (0.159–0.180) | 0.844 (0.830–0.857) |
| Random Forest | 49,307 (47,091–51,355) | 32,280 (31,152–33,426) | 0.182 (0.171–0.194) | 0.814 (0.799–0.830) |
| Ridge Regression | 70,077 (67,609–72,593) | 50,684 (49,181–52,082) | 0.292 (0.281–0.304) | 0.625 (0.602–0.648) |
| Dummy baseline | 114,486 (111,956–117,159) | 90,607 (88,487–92,693) | 0.629 (0.606–0.650) | -0.000 (-0.002–-0.000) |
| **Final: Stacking Ensemble** | 44,081 (42,134–46,024) | 29,001 (27,972–29,999) | 0.161 (0.152–0.173) | 0.852 (0.838–0.865) |

## Statistical comparison (corrected resampled t-test on CV RMSE)

| Comparison | t | p-value |
|---|---|---|
| Stacking Ensemble vs Dummy baseline | -193.89 | <0.0001 |
| Stacking Ensemble vs Ridge Regression | -28.84 | <0.0001 |
| Stacking Ensemble vs Random Forest | -24.69 | <0.0001 |
| Stacking Ensemble vs XGBoost | -4.18 | 0.0140 |
| Stacking Ensemble vs LightGBM | -6.54 | 0.0028 |
| Stacking Ensemble vs CatBoost | -10.19 | 0.0005 |
