# 🏠 House Price Prediction

Estimate the median house value of a California district from location, housing and income data. Built with **Streamlit** and **scikit-learn**.

## Features

- Interactive prediction form with sensible default values
- Instant price/cost estimate
- Insights page: model metrics, feature importance, target distribution, correlation heatmap, map of locations and dataset explorer
- Single scikit-learn `Pipeline` (imputation, scaling, one-hot encoding and model) saved as one pickle file

## Project Structure

```
House_Price_Prediction/
│
├── app.py                 # Streamlit web application
├── train_model.py         # Trains the model and saves it to saved_models/
├── requirements.txt       # Python dependencies
├── dataset/
│   └── housing.csv         # Dataset
├── saved_models/
│   ├── model.pkl          # Trained pipeline
│   └── metrics.json       # Test metrics and feature importance
└── README.md
```

## Setup and Installation

1. **Clone the repository**
   ```
   git clone https://github.com/JOBANPREET20/House_Price_Prediction.git
   cd House_Price_Prediction
   ```

2. **Create and activate a virtual environment**
   ```
   python -m venv .venv
   .\.venv\Scripts\activate     # Windows
   source .venv/bin/activate    # Linux/Mac
   ```

3. **Install required packages**
   ```
   pip install -r requirements.txt
   ```

4. **(Optional) Retrain the model**
   ```
   python train_model.py
   ```

5. **Run the application**
   ```
   streamlit run app.py
   ```

## Inputs

- Longitude
- Latitude
- Housing Median Age (years)
- Total Rooms in District
- Total Bedrooms in District
- District Population
- Households in District
- Median Income (in $10,000s)
- Ocean Proximity

## Model

- **Task:** Regression of `median_house_value`
- **Algorithm:** Histogram-based Gradient Boosting Regressor
- **Train/test split:** 80/20 (16512 / 4128 rows)
- **Most important features:** Longitude, Median Income (in $10,000s), Latitude, District Population, Ocean Proximity

| Metric | Test score |
|---|---|
| R2 Score | 0.8354 |
| MAE | 31,180 |
| RMSE | 46,444 |

## Dataset

[California Housing (1990 U.S. Census)](https://github.com/ageron/handson-ml2/tree/master/datasets/housing) — 20,640 rows, 10 columns.

## Disclaimer

This project is for educational purposes only and must not be used as financial advice.

## Acknowledgements

- Dataset: California Housing (1990 U.S. Census)
- Streamlit for the interactive web interface
- Scikit-learn for machine learning models
