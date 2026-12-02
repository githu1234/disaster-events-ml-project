# Disaster Events Machine Learning Project

## Problem Statement

Classify whether a disaster event is a major disaster using the supplied synthetic disaster events dataset.

## Approach

The project follows the four sprint workflow: data understanding and preprocessing, model building and evaluation, optimization and final model, and deployment and MLOps. The target is `is_major_disaster`. The dataset is split into 80% training and 20% testing. The preprocessing pipeline engineers date and ratio features, removes highly correlated features, clips numeric outliers using training data, imputes missing values, scales numeric features, and one-hot encodes categorical features.

## Results

The Decision Tree had the best cross-validation F1 score. On the held-out test set, accuracy, precision, recall, and F1 score were each 1.00. Model comparison and evaluation results are saved in `reports/model_comparison.csv` and `reports/model_metrics.json`.

## How to Run Project

Install the requirements and run the Streamlit app from the project root:

```text
pip install -r requirements.txt
streamlit run app/app.py
```

To retrain and save the model:

```text
python -m src.train
```
