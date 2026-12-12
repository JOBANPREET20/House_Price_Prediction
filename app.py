import json
import os
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from streamlit_option_menu import option_menu

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "saved_models", "model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "saved_models", "metrics.json")
DATA_PATH = os.path.join(BASE_DIR, "dataset", "housing.csv")

TASK = "regression"
TARGET = "median_house_value"
TARGET_LABEL = 'Median House Value'
VALUE_PREFIX = '$'
VALUE_SUFFIX = ''

# Input form definition: one entry per model feature.
FEATURES = [
    {
        "name": "longitude",
        "label": "Longitude",
        "type": "number",
        "min": -124.35,
        "max": -114.31,
        "value": -118.49,
        "step": 0.01,
        "format": "%.2f"
    },
    {
        "name": "latitude",
        "label": "Latitude",
        "type": "number",
        "min": 32.54,
        "max": 41.95,
        "value": 34.26,
        "step": 0.01,
        "format": "%.2f"
    },
    {
        "name": "housing_median_age",
        "label": "Housing Median Age (years)",
        "type": "number",
        "min": 1,
        "max": 52,
        "value": 29,
        "step": 1
    },
    {
        "name": "total_rooms",
        "label": "Total Rooms in District",
        "type": "number",
        "min": 2,
        "max": 39320,
        "value": 2127,
        "step": 1
    },
    {
        "name": "total_bedrooms",
        "label": "Total Bedrooms in District",
        "type": "number",
        "min": 1,
        "max": 6445,
        "value": 435,
        "step": 1
    },
    {
        "name": "population",
        "label": "District Population",
        "type": "number",
        "min": 3,
        "max": 35682,
        "value": 1166,
        "step": 1
    },
    {
        "name": "households",
        "label": "Households in District",
        "type": "number",
        "min": 1,
        "max": 6082,
        "value": 409,
        "step": 1
    },
    {
        "name": "median_income",
        "label": "Median Income (in $10,000s)",
        "type": "number",
        "min": 0.4,
        "max": 15.1,
        "value": 3.5,
        "step": 0.1,
        "format": "%.1f"
    },
    {
        "name": "ocean_proximity",
        "label": "Ocean Proximity",
        "type": "select",
        "options": [
            "NEAR BAY",
            "<1H OCEAN",
            "INLAND",
            "NEAR OCEAN",
            "ISLAND"
        ],
        "index": 1
    }
]

st.markdown(
    """
<style>
    :root {
        --primary-color: #0984e3;
        --secondary-color: #74b9ff;
    }
    .main .block-container { padding-top: 1rem; }
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #0984e3 0%, #74b9ff 100%);
        color: white;
        text-align: center;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
    }
    .sub-header {
        font-size: 1.6rem;
        color: var(--primary-color);
        border-bottom: 2px solid var(--secondary-color);
        padding-bottom: 0.4rem;
        margin: 1rem 0;
    }
    .explanation-box {
        background: linear-gradient(135deg, #f5f7fa 0%, #e4e8f0 100%);
        padding: 1.2rem;
        border-radius: 10px;
        margin-bottom: 1.2rem;
        border-left: 5px solid var(--primary-color);
        color: #2d3436;
    }
    .prediction-result {
        font-size: 1.5rem;
        font-weight: bold;
        padding: 1.2rem;
        border-radius: 10px;
        margin-top: 1rem;
        text-align: center;
        color: #2d3436;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .bad-result { background: linear-gradient(135deg, #ff9a9e 0%, #fad0c4 100%); }
    .good-result { background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%); }
    .value-result { background: linear-gradient(135deg, #a1c4fd 0%, #c2e9fb 100%); }
    .stButton button {
        background: linear-gradient(135deg, #0984e3 0%, #74b9ff 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.6rem 2rem;
        border-radius: 2rem;
        transition: all 0.3s ease;
    }
    .stButton button:hover { transform: translateY(-2px); color: white; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


def render_input(feature):
    if feature["type"] == "number":
        return st.number_input(
            feature["label"],
            min_value=feature["min"],
            max_value=feature["max"],
            value=feature["value"],
            step=feature["step"],
            format=feature.get("format"),
            key=feature["name"],
        )
    options = feature["options"]
    if isinstance(options, dict):
        choice = st.selectbox(feature["label"], list(options), key=feature["name"])
        return options[choice]
    return st.selectbox(feature["label"], options, index=feature.get("index", 0), key=feature["name"])


def render_form():
    values = {}
    groups = list(dict.fromkeys(f.get("group") for f in FEATURES))
    containers = st.tabs(groups) if groups != [None] else [st.container()]
    for group, container in zip(groups, containers):
        with container:
            cols = st.columns(3)
            group_features = [f for f in FEATURES if f.get("group") == group]
            for i, feature in enumerate(group_features):
                with cols[i % 3]:
                    values[feature["name"]] = render_input(feature)
    return pd.DataFrame([values])[[f["name"] for f in FEATURES]]


def show_prediction(model, input_df):
    value = float(model.predict(input_df)[0])
    st.markdown(
        f'<div class="prediction-result value-result">{TARGET_LABEL}: '
        f"{VALUE_PREFIX}{value:,.0f}{VALUE_SUFFIX}</div>",
        unsafe_allow_html=True,
    )


def prediction_page():
    st.markdown('<div class="main-header">🏠 House Price Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="explanation-box">Estimate the median house value of a California district from location, housing and income data. Fill in the details below and click '
        "<b>Predict</b>.</div>",
        unsafe_allow_html=True,
    )
    model = load_model()
    input_df = render_form()
    if st.button("Predict"):
        show_prediction(model, input_df)
        with st.expander("Input summary"):
            st.dataframe(input_df.T.rename(columns={0: "value"}), use_container_width=True)


def insights_page():
    st.markdown('<div class="main-header">📊 Data & Model Insights</div>', unsafe_allow_html=True)
    df = load_dataset()
    info = load_metrics()

    st.markdown('<div class="sub-header">Model Performance</div>', unsafe_allow_html=True)
    cols = st.columns(len(info["metrics"]))
    for col, (name, value) in zip(cols, info["metrics"].items()):
        col.metric(name, f"{value:,.4f}" if abs(value) < 10 else f"{value:,.0f}")
    st.caption(f"Evaluated on a held-out test set of {info['test_size']} rows ({info['train_size']} used for training).")

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="sub-header">Feature Importance</div>', unsafe_allow_html=True)
        importance = pd.Series(info["feature_importance"]).sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(6, max(3, 0.35 * len(importance))))
        importance.plot.barh(ax=ax, color="#0984e3")
        ax.set_xlabel("Permutation importance")
        st.pyplot(fig)
    with right:
        st.markdown('<div class="sub-header">Target Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        if TASK == "classification":
            sns.countplot(x=df[TARGET].astype(str), ax=ax, color="#74b9ff")
        else:
            sns.histplot(df[TARGET], bins=40, kde=True, ax=ax, color="#74b9ff")
        ax.set_xlabel(TARGET)
        st.pyplot(fig)

    st.markdown('<div class="sub-header">Correlation Heatmap</div>', unsafe_allow_html=True)
    numeric = df.select_dtypes("number")
    fig, ax = plt.subplots(figsize=(min(16, 1 + 0.6 * numeric.shape[1]), min(12, 1 + 0.45 * numeric.shape[1])))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, annot=numeric.shape[1] <= 12, fmt=".2f", ax=ax)
    st.pyplot(fig)

    st.markdown('<div class="sub-header">Locations</div>', unsafe_allow_html=True)
    st.map(df.sample(min(3000, len(df)), random_state=42)[["latitude", "longitude"]])

    st.markdown('<div class="sub-header">Dataset Preview</div>', unsafe_allow_html=True)
    st.write(f"{df.shape[0]:,} rows × {df.shape[1]} columns")
    st.dataframe(df.head(100), use_container_width=True)
    with st.expander("Summary statistics"):
        st.dataframe(df.describe(include="all").T, use_container_width=True)


def about_page():
    st.markdown('<div class="main-header">ℹ️ About</div>', unsafe_allow_html=True)
    st.markdown(
        """
### 🏠 House Price Prediction

Estimate the median house value of a California district from location, housing and income data.

**Dataset:** [California Housing (1990 U.S. Census)](https://github.com/ageron/handson-ml2/tree/master/datasets/housing) — 20,640 records.

**Model:** Histogram-based Gradient Boosting Regressor inside a scikit-learn `Pipeline` (median/most-frequent imputation, scaling and one-hot encoding).

**Pages:**
- **Prediction** — enter values and get an instant prediction
- **Insights** — model metrics, feature importance, charts and the dataset

⚠️ *This app is for educational purposes only and is not financial advice.*
"""
    )


with st.sidebar:
    selected = option_menu(
        "House Price Prediction",
        ["Prediction", "Insights", "About"],
        icons=["house", "bar-chart-line", "info-circle"],
        menu_icon="cpu",
        default_index=0,
    )

if selected == "Prediction":
    prediction_page()
elif selected == "Insights":
    insights_page()
else:
    about_page()
