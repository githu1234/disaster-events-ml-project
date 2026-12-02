import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance

from src.preprocessing import CorrelationSelector, FeatureEngineer, IQRClipper


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_disaster_events_2025.csv"
TARGET = "is_major_disaster"
RANDOM_STATE = 42


def clean_data(frame):
    frame = frame.copy()
    frame.columns = frame.columns.str.strip().str.lower().str.replace(r"\W+", "_", regex=True)
    frame = frame.drop_duplicates()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    frame = frame.dropna(subset=[TARGET])
    frame[TARGET] = frame[TARGET].astype(int)
    return frame


def build_preprocessor():
    numeric = Pipeline([
        ("outlier_treatment", IQRClipper()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=np.number)),
        ("categorical", categorical, make_column_selector(dtype_include=["object", "category"])),
    ], remainder="drop", verbose_feature_names_out=True)


def build_pipeline(classifier, use_rfe=False):
    steps = [
        ("feature_engineering", FeatureEngineer()),
        ("feature_selection", CorrelationSelector(threshold=0.95)),
        ("preprocessor", build_preprocessor()),
    ]
    if use_rfe:
        steps.append(("rfe", RFE(
            estimator=LogisticRegression(max_iter=1500, solver="liblinear", class_weight="balanced"),
            n_features_to_select=0.75,
            step=0.2,
        )))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def metric_values(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def model_factories():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=140, random_state=RANDOM_STATE, class_weight="balanced_subsample", n_jobs=-1),
        "SVM": LinearSVC(max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE),
        "Naive Bayes": GaussianNB(),
    }


def parameter_distributions(model_name):
    choices = {
        "Logistic Regression": {"classifier__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0], "classifier__class_weight": [None, "balanced"]},
        "Decision Tree": {"classifier__max_depth": [None, 4, 6, 10, 16], "classifier__min_samples_split": [2, 5, 10], "classifier__min_samples_leaf": [1, 2, 4]},
        "Random Forest": {"classifier__n_estimators": [100, 160, 220], "classifier__max_depth": [None, 10, 18], "classifier__min_samples_leaf": [1, 2, 4], "classifier__max_features": ["sqrt", 0.8]},
        "SVM": {"classifier__C": [0.01, 0.1, 0.5, 1.0, 2.0], "classifier__class_weight": [None, "balanced"]},
        "Naive Bayes": {"classifier__var_smoothing": np.logspace(-10, -7, 8).tolist()},
    }
    return choices[model_name]


def main():
    for directory in [ROOT / "data", ROOT / "models", ROOT / "reports", ROOT / "logs"]:
        directory.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(DATA_PATH)
    clean = clean_data(raw)
    clean.to_csv(ROOT / "data" / "cleaned_dataset.csv", index=False)
    X = clean.drop(columns=[TARGET])
    y = LabelEncoder().fit_transform(clean[TARGET])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    baseline = build_pipeline(DummyClassifier(strategy="most_frequent"))
    baseline.fit(X_train, y_train)
    baseline_train = metric_values(y_train, baseline.predict(X_train))
    baseline_test = metric_values(y_test, baseline.predict(X_test))

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    rows = [{
        "model": "Baseline",
        "cv_f1_score": None,
        "train_accuracy": baseline_train["accuracy"],
        "test_accuracy": baseline_test["accuracy"],
        "train_f1_score": baseline_train["f1_score"],
        "test_f1_score": baseline_test["f1_score"],
        "overfitting": False,
        "remarks": "Baseline model",
    }]
    fitted = {}
    for name, classifier in model_factories().items():
        pipeline = build_pipeline(classifier)
        cv_f1 = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1", n_jobs=1).mean()
        pipeline.fit(X_train, y_train)
        train_metrics = metric_values(y_train, pipeline.predict(X_train))
        test_metrics = metric_values(y_test, pipeline.predict(X_test))
        fitted[name] = (pipeline, train_metrics, test_metrics, float(cv_f1))
        rows.append({
            "model": name,
            "cv_f1_score": float(cv_f1),
            "train_accuracy": train_metrics["accuracy"],
            "test_accuracy": test_metrics["accuracy"],
            "train_f1_score": train_metrics["f1_score"],
            "test_f1_score": test_metrics["f1_score"],
            "overfitting": bool(train_metrics["f1_score"] - test_metrics["f1_score"] > 0.10),
        })

    model_name = max(fitted, key=lambda name: fitted[name][3])
    for row in rows[1:]:
        row["remarks"] = "Best cross-validation F1" if row["model"] == model_name else "Comparison model"
    classifier = model_factories()[model_name]
    search = RandomizedSearchCV(
        build_pipeline(classifier, use_rfe=True),
        param_distributions=parameter_distributions(model_name),
        n_iter=8,
        scoring="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    final_model = search.best_estimator_
    train_metrics = metric_values(y_train, final_model.predict(X_train))
    test_metrics = metric_values(y_test, final_model.predict(X_test))
    joblib.dump(final_model, ROOT / "models" / "model.joblib")

    comparison = pd.DataFrame(rows)
    comparison.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
    transformed_names = final_model.named_steps["preprocessor"].get_feature_names_out()
    selected_names = transformed_names[final_model.named_steps["rfe"].support_].tolist()
    dropped_correlated = final_model.named_steps["feature_selection"].dropped_features_
    permutation = permutation_importance(
        final_model, X_test, y_test, n_repeats=3, random_state=RANDOM_STATE, scoring="f1", n_jobs=1
    )
    importance = pd.DataFrame({
        "feature": X_test.columns,
        "importance": permutation.importances_mean,
    }).sort_values("importance", ascending=False)
    importance.to_csv(ROOT / "reports" / "feature_importance.csv", index=False)

    metrics = {
        "target": TARGET,
        "target_classes": [0, 1],
        "best_baseline_model": model_name,
        "train_test_split": {"train": 0.8, "test": 0.2, "random_state": RANDOM_STATE},
        "model_name": model_name,
        "best_cv_f1_score": float(search.best_score_),
        "best_params": search.best_params_,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "baseline_metrics": {"train": baseline_train, "test": baseline_test},
        "selected_features": selected_names,
        "correlated_features_removed": dropped_correlated,
    }
    (ROOT / "reports" / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    event_counts = clean[TARGET].value_counts().sort_index().to_dict()
    eda = {
        "rows": int(clean.shape[0]),
        "columns": int(clean.shape[1]),
        "duplicate_rows_removed": int(len(raw) - clean.shape[0] - raw[TARGET].isna().sum()),
        "missing_cells": int(raw.isna().sum().sum()),
        "target_counts": {str(key): int(value) for key, value in event_counts.items()},
        "numeric_skewness": clean.select_dtypes(include=np.number).drop(columns=[TARGET], errors="ignore").skew().to_dict(),
        "feature_means_by_target": clean.groupby(TARGET).mean(numeric_only=True).drop(columns=["event_id"], errors="ignore").to_dict(),
    }
    (ROOT / "reports" / "eda_report.json").write_text(json.dumps(eda, indent=2), encoding="utf-8")

    log_row = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "parameters": json.dumps(search.best_params_, sort_keys=True),
        "best_cv_f1_score": search.best_score_,
        "test_accuracy": test_metrics["accuracy"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1_score": test_metrics["f1_score"],
    }
    pd.DataFrame([log_row]).to_csv(ROOT / "reports" / "experiment_log.csv", index=False)
    print(json.dumps({"model": model_name, "test_metrics": test_metrics, "best_params": search.best_params_}, indent=2))


if __name__ == "__main__":
    main()
