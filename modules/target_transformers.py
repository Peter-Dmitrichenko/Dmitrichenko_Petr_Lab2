import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class Log1pTargetTransformer(BaseEstimator, TransformerMixin):
    def fit(self, y, X=None):
        return self

    def transform(self, y):
        if hasattr(y, "to_numpy"):
            return np.log1p(y.to_numpy(dtype="float64"))
        return np.log1p(np.asarray(y, dtype="float64"))

    def inverse_transform(self, y_log):
        if hasattr(y_log, "to_numpy"):
            return np.expm1(y_log.to_numpy(dtype="float64"))
        return np.expm1(np.asarray(y_log, dtype="float64"))