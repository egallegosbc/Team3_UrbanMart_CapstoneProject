"""
Multiple Linear Regression (MLR) used as a classifier: the linear probability model.

An ordinary least-squares regression is fitted on the 0/1 churn label. Its prediction
is clipped to [0, 1] and used as P(churn), so it can be benchmarked with the same
metrics (ROC-AUC, F1, confusion matrix, R2) as the other classifiers.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression
from sklearn.utils.class_weight import compute_sample_weight


class LinearProbabilityModel(BaseEstimator, ClassifierMixin):
    """MLR on the 0/1 target with balanced sample weights (same idea as class_weight)."""

    def __init__(self, balanced=True):
        self.balanced = balanced

    def fit(self, x, y):
        """Fit OLS; balanced weights stop the model from always predicting 'no churn'."""
        y = np.asarray(y)
        weights = compute_sample_weight("balanced", y) if self.balanced else None
        self.regressor_ = LinearRegression().fit(x, y, sample_weight=weights)
        self.classes_ = np.array([0, 1])
        self.coef_ = self.regressor_.coef_
        self.intercept_ = self.regressor_.intercept_
        return self

    def predict_proba(self, x):
        """Return [P(no churn), P(churn)] with the linear prediction clipped to [0, 1]."""
        p = np.clip(self.regressor_.predict(x), 0.0, 1.0)
        return np.column_stack([1 - p, p])

    def predict(self, x):
        """Class 1 when P(churn) >= 0.5."""
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)
