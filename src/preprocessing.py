import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        frame.columns = [str(column).strip().lower().replace(" ", "_") for column in frame.columns]
        dates = pd.to_datetime(frame["date"], errors="coerce")
        frame["event_year"] = dates.dt.year
        frame["event_month"] = dates.dt.month
        frame["event_day_of_year"] = dates.dt.dayofyear
        affected = pd.to_numeric(frame["affected_population"], errors="coerce").replace(0, np.nan)
        severity = pd.to_numeric(frame["severity_level"], errors="coerce").replace(0, np.nan)
        loss = pd.to_numeric(frame["estimated_economic_loss_usd"], errors="coerce")
        frame["loss_per_affected_person"] = loss / affected
        frame["affected_per_severity"] = affected / severity
        frame = frame.drop(columns=["event_id", "date"], errors="ignore")
        return frame


class CorrelationSelector(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        numeric = frame.select_dtypes(include=[np.number])
        correlation = numeric.corr().abs()
        upper = correlation.where(np.triu(np.ones(correlation.shape), k=1).astype(bool))
        self.dropped_features_ = [column for column in upper.columns if (upper[column] > self.threshold).any()]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.selected_features_ = [column for column in frame.columns if column not in self.dropped_features_]
        return self

    def transform(self, X):
        return pd.DataFrame(X).loc[:, self.selected_features_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.selected_features_, dtype=object)


class IQRClipper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(values, 0.25, axis=0) - 1.5 * (np.nanquantile(values, 0.75, axis=0) - np.nanquantile(values, 0.25, axis=0))
        self.upper_ = np.nanquantile(values, 0.75, axis=0) + 1.5 * (np.nanquantile(values, 0.75, axis=0) - np.nanquantile(values, 0.25, axis=0))
        self.feature_names_in_ = np.asarray(getattr(X, "columns", range(values.shape[1])), dtype=object)
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        return np.clip(values, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_
