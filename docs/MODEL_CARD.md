# Model Card — House Price Prediction

Following Mitchell et al. (2019), *Model Cards for Model Reporting*.

## Model details
- **Developer:** Jobanpreet Gill ([@JOBANPREET20](https://github.com/JOBANPREET20)), 2026.
- **Model:** Stacking Ensemble, selected from 7 candidates by 5-fold x 1 repeats cross-validated RMSE.
- **Hyper-parameters:** tuned with Optuna (12 trials); see `reports/best_params.json`.
- **Output:** point estimate of Median House Value.
- **License:** Apache 2.0.

## Intended use
- **Primary use:** education, research and demonstration of a rigorous ML workflow in real-estate valuation.
- **Out of scope:** real-world financial, lending or pricing decisions; use on populations unlike the training data.

## Factors
- Training population: California census block groups (1990 U.S. Census).
- Performance has not been audited across demographic subgroups; subgroup sample sizes are small.

## Metrics
RMSE, MAE, MAPE and R². Uncertainty is quantified with 95% bootstrap confidence intervals.

## Training and evaluation data
- California Housing (1990 U.S. Census) — n = 20,640; 16,512 training / 4,128 held-out test rows (seed 42).
- See [DATASHEET.md](DATASHEET.md).

## Quantitative analysis (held-out test set)
| Metric | Value |
|---|---|
| RMSE | 44,081 (95% CI 42,134–46,024) |
| MAE | 29,001 (95% CI 27,972–29,999) |
| MAPE | 16.1% (95% CI 15.2%–17.3%) |
| R² | 0.852 (95% CI 0.838–0.865) |

## Ethical considerations
- Prices are 1990 census block-group **medians**, capped at $500,001; the model cannot predict individual homes or today's prices.
- Spatial autocorrelation: random train/test splits overstate performance compared with a geographically held-out split.
- Features are aggregated over block groups, so ecological-fallacy caveats apply.

## Caveats and recommendations
- Internal validation only; validate externally before any real-world use.
- Re-check calibration when applying to a new population.
- SHAP values explain model behaviour, not causal mechanisms.
