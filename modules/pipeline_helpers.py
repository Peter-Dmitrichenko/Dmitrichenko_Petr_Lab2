import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder


class DummyTransformer(BaseEstimator, TransformerMixin):
    """Гарантирует, что последний шаг пайплайна всегда имеет состояние fitted."""
    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        return X


class AutoEncodeToNumeric(BaseEstimator, TransformerMixin):
    """Автоматически приводит числовые колонки к float64 и кодирует оставшиеся категории через OneHotEncoder."""
    def __init__(self, drop_cols=None):
        self.drop_cols = drop_cols if drop_cols is not None else ["listing_id", "publication_date"]

    @staticmethod
    def _looks_numeric(s):
        if pd.api.types.is_numeric_dtype(s):
            return True
        if s.notna().sum() == 0:
            return True
        probe = pd.to_numeric(
            s.astype(str).str.replace(",", ".", regex=False), errors="coerce"
        )
        return probe.notna().sum() == s.notna().sum()

    def fit(self, X, y=None):
        df = pd.DataFrame(X).copy()

        drop_cols = [c for c in self.drop_cols if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)

        self.numeric_cols_ = []
        self.cat_cols_ = []

        for c in df.columns:
            if self._looks_numeric(df[c]):
                self.numeric_cols_.append(c)
            else:
                self.cat_cols_.append(c)

        self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        if self.cat_cols_:
            self.ohe_.fit(df[self.cat_cols_].astype(str))
            self.ohe_feature_names_ = self.ohe_.get_feature_names_out(self.cat_cols_)
        else:
            self.ohe_feature_names_ = np.array([])

        return self

    def get_feature_names_out(self, input_features=None):
        names = list(self.numeric_cols_)
        if len(self.ohe_feature_names_) > 0:
            ohe_names = [n if isinstance(n, str) else n.decode("utf-8") for n in self.ohe_feature_names_]
            names.extend(ohe_names)
        return np.array(names)

    def transform(self, X):
        df = pd.DataFrame(X).copy()

        drop_cols = [c for c in self.drop_cols if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)

        parts = []
        curr_num_cols = [c for c in self.numeric_cols_ if c in df.columns]
        curr_cat_cols = [c for c in self.cat_cols_ if c in df.columns]

        if curr_num_cols:
            num = df[curr_num_cols].apply(
                lambda s: pd.to_numeric(
                    s.astype(str).str.replace(",", ".", regex=False), errors="coerce"
                )
            )
            num = num.apply(lambda col: col.where(np.isfinite(col), np.nan))
            parts.append(num.to_numpy(dtype=np.float64))

        if curr_cat_cols:
            ohe_result = self.ohe_.transform(df[curr_cat_cols].astype(str)).astype(np.float64)
            ohe_result = np.where(np.isfinite(ohe_result), ohe_result, np.nan)
            parts.append(ohe_result)

        if not parts:
            return np.empty((len(df), 0))

        result = np.hstack(parts) if len(parts) > 1 else parts[0]
        result = np.where(np.isfinite(result), result, np.nan)
        return result
