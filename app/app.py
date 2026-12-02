import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict_event
from src.preprocessing import CorrelationSelector, FeatureEngineer, IQRClipper


DATA_PATH = PROJECT_ROOT / "data" / "synthetic_disaster_events_2025.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
METRICS_PATH = PROJECT_ROOT / "reports" / "model_metrics.json"
COMPARISON_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"
EXPERIMENT_PATH = PROJECT_ROOT / "reports" / "experiment_log.csv"
IMPORTANCE_PATH = PROJECT_ROOT / "reports" / "feature_importance.csv"
PREDICTION_LOG = PROJECT_ROOT / "logs" / "predictions.csv"
TARGET = "is_major_disaster"

st.set_page_config(page_title="Disaster Events ML Project", layout="wide")
st.title("Disaster Events Machine Learning Project")


@st.cache_data
def load_dataset():
    frame = pd.read_csv(DATA_PATH)
    frame.columns = frame.columns.str.strip().str.lower().str.replace(r"\W+", "_", regex=True)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    return frame.drop_duplicates()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


df = load_dataset()
model = load_model()
metrics = load_json(METRICS_PATH)
sprint1, sprint2, sprint3, sprint4 = st.tabs([
    "Sprint 1: Data Understanding & Preprocessing",
    "Sprint 2: Model Building & Evaluation",
    "Sprint 3: Optimization & Final Model",
    "Sprint 4: Deployment & MLOps",
])


with sprint1:
    st.header("Data Collection & Loading")
    st.metric("Rows", f"{df.shape[0]:,}")
    st.metric("Columns", df.shape[1])
    st.subheader("Initial Data Inspection")
    with st.expander("head()"):
        st.dataframe(df.head())
    with st.expander("tail()"):
        st.dataframe(df.tail())
    with st.expander("info()"):
        info = pd.DataFrame({"column": df.columns, "data_type": df.dtypes.astype(str).values, "non_missing": df.notna().sum().values, "unique_values": df.nunique().values})
        st.dataframe(info, hide_index=True)
    with st.expander("describe()"):
        st.dataframe(df.describe(include="all").transpose())
    st.subheader("Missing Values, Unique Values & Data Consistency")
    inspection = pd.DataFrame({
        "data_type": df.dtypes.astype(str),
        "missing_values": df.isna().sum(),
        "unique_values": df.nunique(),
    })
    st.dataframe(inspection, use_container_width=True)
    st.metric("Duplicate rows", int(df.duplicated().sum()))
    st.subheader("Data Cleaning")
    st.dataframe(pd.DataFrame({"missing_values": df.isna().sum(), "duplicates": df.duplicated().sum()}), use_container_width=True)
    st.subheader("Exploratory Data Analysis")
    numeric_columns = [column for column in df.select_dtypes(include=np.number).columns if column != TARGET]
    feature = st.selectbox("Distribution plots", numeric_columns, key="distribution_feature")
    figure, axis = plt.subplots(figsize=(8, 4))
    sns.histplot(df[feature].dropna(), kde=True, ax=axis)
    axis.set_title(feature)
    st.pyplot(figure)
    figure, axis = plt.subplots(figsize=(7, 4))
    sns.countplot(data=df, x=TARGET, ax=axis)
    axis.set_title("Feature vs Target")
    st.pyplot(figure)
    st.subheader("Skewness")
    st.dataframe(df[numeric_columns].skew().rename("skewness").to_frame(), use_container_width=True)
    st.subheader("Feature Means by Target")
    st.dataframe(df.groupby(TARGET)[numeric_columns].mean().transpose(), use_container_width=True)
    left, right = st.columns(2)
    with left:
        bivariate_feature = st.selectbox("Bivariate Analysis", numeric_columns, key="bivariate_feature")
        figure, axis = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df, x=TARGET, y=bivariate_feature, ax=axis)
        st.pyplot(figure)
    with right:
        figure, axis = plt.subplots(figsize=(8, 5))
        sns.heatmap(df.select_dtypes(include=np.number).corr(), cmap="coolwarm", center=0, ax=axis)
        axis.set_title("Correlation Analysis")
        st.pyplot(figure)
    st.subheader("Multivariate Analysis")
    pair_features = numeric_columns[:4] + [TARGET]
    pair_data = df[pair_features].sample(min(600, len(df)), random_state=42)
    pair_figure = sns.pairplot(pair_data, hue=TARGET, corner=True, plot_kws={"alpha": 0.4, "s": 12})
    st.pyplot(pair_figure.figure)
    st.subheader("Outlier Detection & Treatment")
    outlier_rows = []
    for column in numeric_columns:
        q1, q3 = df[column].quantile([0.25, 0.75])
        spread = q3 - q1
        outlier_rows.append({"feature": column, "lower_iqr": q1 - 1.5 * spread, "upper_iqr": q3 + 1.5 * spread, "outlier_count": int(((df[column] < q1 - 1.5 * spread) | (df[column] > q3 + 1.5 * spread)).sum())})
    st.dataframe(pd.DataFrame(outlier_rows), hide_index=True, use_container_width=True)
    st.subheader("Feature Encoding, Scaling & Train-Test Split")
    st.write("One-Hot Encoding")
    st.write("Label Encoding")
    st.write("Standardization")
    st.write("80% training, 20% testing")


with sprint2:
    st.header("Baseline Model")
    comparison = pd.read_csv(COMPARISON_PATH)
    baseline = metrics["baseline_metrics"]
    st.dataframe(pd.DataFrame([
        {"data split": "Training", **{key: value for key, value in baseline["train"].items() if key != "confusion_matrix"}},
        {"data split": "Testing", **{key: value for key, value in baseline["test"].items() if key != "confusion_matrix"}},
    ]), hide_index=True, use_container_width=True)
    st.subheader("Model Comparison Table")
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    st.write("Best performing baseline model")
    st.write(metrics["best_baseline_model"])
    st.subheader("Model Evaluation")
    st.dataframe(pd.DataFrame([
        {"data split": "Training", **{key: value for key, value in metrics["train_metrics"].items() if key != "confusion_matrix"}},
        {"data split": "Testing", **{key: value for key, value in metrics["test_metrics"].items() if key != "confusion_matrix"}},
    ]), hide_index=True, use_container_width=True)
    st.write("Confusion Matrix")
    st.dataframe(pd.DataFrame(metrics["test_metrics"]["confusion_matrix"], index=["Actual 0", "Actual 1"], columns=["Predicted 0", "Predicted 1"]))


with sprint3:
    st.header("Feature Engineering")
    st.dataframe(pd.DataFrame({"created_feature": ["event_year", "event_month", "event_day_of_year", "loss_per_affected_person", "affected_per_severity"]}), hide_index=True)
    st.subheader("Feature Selection")
    st.write("Correlated features removed")
    st.dataframe(pd.DataFrame({"feature": metrics["correlated_features_removed"]}), hide_index=True)
    st.write("Recursive Feature Elimination selected features")
    st.dataframe(pd.DataFrame({"feature": metrics["selected_features"]}), hide_index=True)
    st.write("Feature importance")
    st.dataframe(pd.read_csv(IMPORTANCE_PATH), hide_index=True, use_container_width=True)
    st.subheader("Hyperparameter Tuning")
    st.write("RandomizedSearchCV")
    st.json(metrics["best_params"])
    st.subheader("Final Model & Final Evaluation")
    st.write(metrics["model_name"])
    st.metric("Best cross-validation F1 Score", f"{metrics['best_cv_f1_score']:.3f}")
    st.dataframe(pd.DataFrame([{key: value for key, value in metrics["test_metrics"].items() if key != "confusion_matrix"}]), hide_index=True, use_container_width=True)
    st.subheader("Model Serialization")
    st.write("models/model.joblib")


with sprint4:
    st.header("Build ML Pipeline")
    st.write("Preprocessing + Model")
    st.subheader("User Inputs")
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            disaster_type = st.selectbox("Disaster type", sorted(df["disaster_type"].dropna().unique()))
            location = st.selectbox("Location", sorted(df["location"].dropna().unique()))
            event_date = st.date_input("Date", value=date(2025, 1, 1))
            latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=20.0)
        with col2:
            longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=78.0)
            severity = st.slider("Severity level", 1, 10, 5)
            affected_population = st.number_input("Affected population", min_value=0, max_value=1_000_000, value=25000)
            economic_loss = st.number_input("Estimated economic loss (USD)", min_value=0.0, max_value=1_000_000_000.0, value=5_000_000.0, step=100_000.0)
        with col3:
            response_time = st.number_input("Response time (hours)", min_value=0.0, max_value=1000.0, value=36.0, step=0.5)
            aid = st.selectbox("Aid provided", sorted(df["aid_provided"].dropna().unique()))
            infrastructure_damage = st.slider("Infrastructure damage index", 0.0, 1.0, 0.55, 0.01)
        submitted = st.form_submit_button("Predict")
    if submitted:
        inputs = pd.DataFrame([{
            "disaster_type": disaster_type,
            "location": location,
            "latitude": latitude,
            "longitude": longitude,
            "date": pd.Timestamp(event_date),
            "severity_level": severity,
            "affected_population": affected_population,
            "estimated_economic_loss_usd": economic_loss,
            "response_time_hours": response_time,
            "aid_provided": aid,
            "infrastructure_damage_index": infrastructure_damage,
        }])
        prediction = int(predict_event(inputs, model=model)[0])
        label = "Major disaster" if prediction == 1 else "Not a major disaster"
        st.subheader("Prediction")
        st.write(label)
        PREDICTION_LOG.parent.mkdir(parents=True, exist_ok=True)
        log_entry = inputs.copy()
        log_entry.insert(0, "timestamp_utc", datetime.now(timezone.utc).isoformat())
        log_entry["predicted_label"] = prediction
        log_entry.to_csv(PREDICTION_LOG, mode="a", header=not PREDICTION_LOG.exists(), index=False)
    st.subheader("Experiment Tracking")
    st.dataframe(pd.read_csv(EXPERIMENT_PATH), hide_index=True, use_container_width=True)
    st.subheader("Logging & Monitoring")
    if PREDICTION_LOG.exists():
        prediction_history = pd.read_csv(PREDICTION_LOG)
        st.metric("Logged predictions", len(prediction_history))
        st.dataframe(prediction_history.tail(10), hide_index=True, use_container_width=True)
    else:
        st.metric("Logged predictions", 0)
    st.subheader("Project Structure")
    st.code("""project/
├── data/
├── src/
│   ├── preprocessing.py
│   └── train.py
├── models/
│   └── model.joblib
├── app/
│   └── app.py
├── reports/
├── logs/
├── requirements.txt
└── README.md""")
