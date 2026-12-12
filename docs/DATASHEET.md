# Datasheet — California Housing (1990 U.S. Census)

Following Gebru et al. (2021), *Datasheets for Datasets*. Facts are from the public source; this repository did not collect any data.

## Motivation
- **Purpose:** public benchmark for real-estate valuation.
- **Source:** [https://github.com/ageron/handson-ml2/tree/master/datasets/housing](https://github.com/ageron/handson-ml2/tree/master/datasets/housing).

## Composition
- **Instances:** 20,640 rows; each row is one record.
- **Target:** `median_house_value`.
- **Population:** California census block groups (1990 U.S. Census).
- **Missing data:** 0.1% of feature cells overall.

| Column | Description | Type | Missing |
|---|---|---|---|
| `longitude` | Longitude | numeric | 0.0% |
| `latitude` | Latitude | numeric | 0.0% |
| `housing_median_age` | Housing Median Age (years) | numeric | 0.0% |
| `total_rooms` | Total Rooms in District | numeric | 0.0% |
| `total_bedrooms` | Total Bedrooms in District | numeric | 1.0% |
| `population` | District Population | numeric | 0.0% |
| `households` | Households in District | numeric | 0.0% |
| `median_income` | Median Income (in $10,000s) | numeric | 0.0% |
| `ocean_proximity` | Ocean Proximity | categorical | 0.0% |

## Collection process
See the original source and citation. Collection protocol, consent and sampling are as documented by the dataset authors.

## Preprocessing in this repository
- rows with missing target and exact duplicate records dropped (so duplicates cannot straddle train/test or CV folds).
- Imputation, scaling and encoding happen inside the model pipeline (see `src/features.py`); the raw CSV in `dataset/` is unchanged.

## Uses and known limitations
- Prices are 1990 census block-group **medians**, capped at $500,001; the model cannot predict individual homes or today's prices.
- Spatial autocorrelation: random train/test splits overstate performance compared with a geographically held-out split.
- Features are aggregated over block groups, so ecological-fallacy caveats apply.

## Distribution and maintenance
Redistributed here for reproducibility under the source's terms. Please cite the original authors:

```bibtex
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
