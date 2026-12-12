# 🏠 House Price Prediction: a reproducible machine-learning study

[![CI](https://github.com/JOBANPREET20/House_Price_Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/JOBANPREET20/House_Price_Prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-orange)
![License](https://img.shields.io/badge/license-Apache%202.0-green)

> **Abstract.** Estimate the median house value of a California district from location, housing and income data. We study regression of **Median House Value** on the public *California Housing (1990 U.S. Census)* dataset
> (n = 20,640, 9 features). 7 model families — from a dummy baseline and
> ridge regression to gradient-boosted trees (XGBoost, LightGBM, CatBoost)
> and a stacking ensemble — were tuned with Bayesian optimisation (Optuna TPE) and compared with
> 5-fold x 1 repeats cross-validation. The best model by mean CV RMSE, **Stacking Ensemble**, achieved a held-out
> R² of **0.852 (95% CI 0.838–0.865)**, RMSE 44,081 (95% CI 42,134–46,024) and MAE 29,001. All results are reported with 95% bootstrap confidence intervals, and predictions are explained
> with SHAP. The most influential features were Longitude, Latitude, Median Income (in $10,000s), Ocean Proximity and Total Rooms in District.

<p align="center"><img src="reports/figures/cv_model_comparison.png" width="80%"></p>

## Contents

1. [Introduction](#1-introduction)
2. [Data](#2-data)
3. [Methods](#3-methods)
4. [Results](#4-results)
5. [Explainability](#5-explainability)
6. [Limitations and ethical considerations](#6-limitations-and-ethical-considerations)
7. [Reproducing this study](#7-reproducing-this-study)
8. [Interactive app](#8-interactive-app)
9. [Citation](#9-citation)
10. [References](#10-references)

## 1. Introduction

Machine-learning models in real-estate valuation are often reported with a single accuracy number from a single
train/test split, which hides variance, miscalibration and the gap to simple baselines. This repository applies a
more rigorous protocol, following the TRIPOD reporting guideline (Collins et al., 2015) where applicable:

- every model is compared against a **dummy baseline** and a **linear model**;
- hyper-parameters are tuned **inside** the training data only; the test set is used **once**;
- performance is reported as **mean ± SD over repeated cross-validation** and with **bootstrap confidence intervals**;
- differences between models are tested with the **corrected resampled t-test** (Nadeau & Bengio, 2003);
- the deployed model is **calibrated** and is **explained with SHAP**;
- a [model card](docs/MODEL_CARD.md) and a [datasheet](docs/DATASHEET.md) document intended use and data provenance.

## 2. Data

| Property | Value |
|---|---|
| Source | [California Housing (1990 U.S. Census)](https://github.com/ageron/handson-ml2/tree/master/datasets/housing) |
| Population | California census block groups (1990 U.S. Census) |
| Rows / features | 20,640 / 9 (8 numeric, 1 categorical) |
| Target | `median_house_value` — regression of **Median House Value** |
| Missing values | 0.1% of feature cells (imputed inside the CV pipeline) |
| Split | stratified (random) 80% train (n = 16,512) / 20% test (n = 4,128), seed 42 |

![target distribution](reports/figures/target_distribution.png)

See [`docs/DATASHEET.md`](docs/DATASHEET.md) for collection details and known biases.

## 3. Methods

**Pre-processing.** Median imputation and standardisation for numeric features; most-frequent imputation and
one-hot encoding for categorical features. All steps are fitted inside each CV fold (scikit-learn `Pipeline`) to
avoid information leakage.

**Models.** Dummy baseline, Ridge Regression, Random Forest, XGBoost, LightGBM, CatBoost, Stacking Ensemble. The stacking ensemble combines the tuned base learners with a
ridge meta-learner trained on out-of-fold predictions.

**Hyper-parameter optimisation.** Optuna TPE sampler (Akiba et al., 2019), 12 trials per model,
3-fold CV on the training set, objective = RMSE.

**Model selection.** 5-fold x 1 repeats cross-validation on the training set; the model with
the best mean RMSE is selected and refitted on the full training set.

**Evaluation.**
- Held-out test metrics with 95% percentile bootstrap confidence intervals (1,000 resamples).
- Corrected resampled t-test comparing the selected model with every other model on CV RMSE.
- **Error analysis.** Predicted-vs-actual and residual plots on the held-out test set.
- **Caveats.** Hyper-parameters were tuned on the same training data used for repeated CV, so CV scores are
  mildly optimistic and are used only to rank models; the held-out test set gives the unbiased estimate.
  Percentile bootstrap intervals collapse to a single value when a rate is 0% or 100% on the test set
  (e.g. no false positives); such intervals understate uncertainty. The t-test p-values compare the CV winner on
  the same folds that selected it and are not adjusted for selection or multiple comparisons, so treat them as
  descriptive.

**Explainability.** Model-agnostic SHAP values (Lundberg & Lee, 2017) computed in the original feature space for the
complete deployed pipeline, using a background sample of 50 training rows.

All settings live in [`config.yaml`](config.yaml); the full pipeline is in [`src/train.py`](src/train.py).

## 4. Results

Selected model: **Stacking Ensemble** (highest mean CV RMSE).

### Cross-validation (5-fold x 1 repeats, training set, n=16512)

| Model | RMSE | MAE | MAPE | R² | Fit time (s) |
|---|---|---|---|---|---|
| **Stacking Ensemble** | 45,274 ± 1,253 | 29,527 ± 430 | 0.164 ± 0.003 | 0.847 ± 0.005 | 12.02 |
| LightGBM | 46,007 ± 1,171 | 29,973 ± 429 | 0.165 ± 0.003 | 0.842 ± 0.005 | 0.82 |
| CatBoost | 46,426 ± 1,159 | 30,725 ± 372 | 0.171 ± 0.004 | 0.839 ± 0.005 | 0.55 |
| XGBoost | 46,802 ± 1,459 | 30,782 ± 574 | 0.172 ± 0.004 | 0.836 ± 0.007 | 20.55 |
| Random Forest | 49,470 ± 1,239 | 32,951 ± 583 | 0.184 ± 0.004 | 0.817 ± 0.006 | 8.02 |
| Ridge Regression | 68,596 ± 1,470 | 49,663 ± 1,106 | 0.286 ± 0.007 | 0.648 ± 0.015 | 0.02 |
| Dummy baseline | 115,617 ± 1,360 | 91,391 ± 1,127 | 0.621 ± 0.016 | -0.000 ± 0.000 | 0.02 |

### Held-out test set (n=4128), 95% bootstrap CI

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

### Statistical comparison (corrected resampled t-test on CV RMSE)

| Comparison | t | p-value |
|---|---|---|
| Stacking Ensemble vs Dummy baseline | -193.89 | <0.0001 |
| Stacking Ensemble vs Ridge Regression | -28.84 | <0.0001 |
| Stacking Ensemble vs Random Forest | -24.69 | <0.0001 |
| Stacking Ensemble vs XGBoost | -4.18 | 0.0140 |
| Stacking Ensemble vs LightGBM | -6.54 | 0.0028 |
| Stacking Ensemble vs CatBoost | -10.19 | 0.0005 |


| | |
|---|---|
| ![predicted vs actual](reports/figures/predicted_vs_actual.png) | ![residuals](reports/figures/residuals.png) |

Machine-readable results: [`reports/metrics.json`](reports/metrics.json), [`reports/cv_results.csv`](reports/cv_results.csv),
[`reports/test_metrics.csv`](reports/test_metrics.csv), [`reports/best_params.json`](reports/best_params.json).

## 5. Explainability

| Global importance (mean \|SHAP\|) | SHAP summary (beeswarm) |
|---|---|
| ![SHAP importance](reports/figures/shap_importance.png) | ![SHAP summary](reports/figures/shap_summary.png) |

The five most important features were **Longitude**, **Latitude**, **Median Income (in $10,000s)**, **Ocean Proximity**, **Total Rooms in District**. SHAP values describe the model's behaviour, not
causal effects. The app shows a per-prediction SHAP waterfall for every input.

## 6. Limitations and ethical considerations

- Prices are 1990 census block-group **medians**, capped at $500,001; the model cannot predict individual homes or today's prices.
- Spatial autocorrelation: random train/test splits overstate performance compared with a geographically held-out split.
- Features are aggregated over block groups, so ecological-fallacy caveats apply.
- Results come from a single public dataset with internal validation only; **external validation** on an independent cohort has not been performed.
- This is a research and educational project and must not be used for real financial decisions.

## 7. Reproducing this study

```bash
git clone https://github.com/JOBANPREET20/House_Price_Prediction.git && cd House_Price_Prediction
python -m venv .venv && source .venv/bin/activate
make install     # pip install -r requirements.txt
make train       # full study: tuning, repeated CV, bootstrap CIs, SHAP (~8 min on 2 CPUs)
make test        # unit, data, model and app tests (pytest)
make app         # streamlit run app.py
```

`python -m src.train --fast --output-dir /tmp/run` runs a quick smoke version (used in CI). Results are
deterministic for a fixed `seed` in `config.yaml`. The study was run with Python 3.10.12,
scikit-learn 1.7.2, XGBoost 3.2.0, LightGBM
4.7.0, CatBoost 1.2.10, Optuna 5.1.0 and
SHAP 0.49.1.

```
House_Price_Prediction/
├── app.py                 # Streamlit app (prediction + SHAP, model comparison, dataset, model card)
├── config.yaml            # experiment configuration (features, models, tuning, evaluation)
├── dataset/               # raw public dataset
├── src/
│   ├── data.py            # loading, target mapping, stratified split
│   ├── features.py        # leakage-safe preprocessing pipeline
│   ├── models.py          # model zoo, search spaces, stacking, Platt calibration
│   ├── tuning.py          # Optuna hyper-parameter search
│   ├── evaluation.py      # metrics, repeated CV, bootstrap CIs, corrected t-test, decision curves
│   ├── explain.py         # SHAP in the raw feature space
│   ├── plots.py           # publication-style figures
│   ├── predict.py         # inference API
│   └── train.py           # end-to-end experiment
├── reports/               # generated tables, metrics and figures
├── saved_models/          # final model bundle (joblib)
├── docs/                  # model card, datasheet, references
├── tests/                 # pytest suite
└── .github/workflows/     # continuous integration
```

## 8. Interactive app

`streamlit run app.py` opens an app with five pages: **Prediction** (with a calibrated
estimate and a per-prediction SHAP explanation), **Model Comparison**, **Explainability**,
**Dataset** and **Model Card**.

## 9. Citation

If you use this code, please cite it (see also [`CITATION.cff`](CITATION.cff)) and the original dataset:

```bibtex
@software{gill2026house,
  author = {Gill, Jobanpreet},
  title = {House Price Prediction: a reproducible machine-learning study},
  year = {2026},
  url = {https://github.com/JOBANPREET20/House_Price_Prediction},
  license = {Apache-2.0}
}

@article{pace1997sparse,
  author = {Pace, R. Kelley and Barry, Ronald},
  title = {Sparse spatial autoregressions},
  journal = {Statistics \& Probability Letters},
  volume = {33},
  number = {3},
  pages = {291--297},
  year = {1997},
  doi = {10.1016/S0167-7152(96)00140-X}
}
```

## 10. References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*.
- Collins, G. S., Reitsma, J. B., Altman, D. G., & Moons, K. G. M. (2015). Transparent reporting of a multivariable prediction model for individual prognosis or diagnosis (TRIPOD). *BMJ*, 350, g7594.
- Gebru, T., et al. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12).
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Mitchell, M., et al. (2019). Model cards for model reporting. *FAT\**.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3).
- Platt, J. (1999). Probabilistic outputs for support vector machines. *Advances in Large Margin Classifiers*.
- Prokhorenkova, L., et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*.
- Dataset: see [`docs/references.bib`](docs/references.bib).

## License

Code is released under the [Apache 2.0 License](LICENSE). The dataset is redistributed under its original terms; see the source link above.
