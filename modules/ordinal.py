import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class OrdinalMapper(BaseEstimator, TransformerMixin):
    """
    Порядковое кодирование категорий по словарю.
    fit: запоминает ORDINAL_MAPS и проверяет покрытие.
    transform: создаёт <col>_ord (Int64), исходную колонку не трогает.
    """

    def __init__(self, ordinal_maps=None, drop_original=False):
        self.ordinal_maps = ordinal_maps or {
            "renovation": {"без ремонта": 0, "косметический": 1,
                           "евроремонт": 2, "дизайнерский": 3},
            "furniture":  {"нет": 0, "частично": 1, "полностью": 2},
            "parking":    {"нет": 0, "открытая": 1, "подземная": 2},
        }
        self.drop_original = drop_original

    def fit(self, X, y=None):
        # проверяем, что все значения в данных покрыты словарём
        self.unknown_ = {}
        for c, m in self.ordinal_maps.items():
            if c not in X.columns:
                continue
            s = X[c].astype("string").str.strip().str.lower()
            unknown = sorted(set(s.dropna().unique()) - set(m))
            if unknown:
                self.unknown_[c] = unknown
        return self

    def transform(self, X):
        X = X.copy()
        for c, m in self.ordinal_maps.items():
            if c not in X.columns:
                continue
            s = X[c].astype("string").str.strip().str.lower()
            X[f"{c}_ord"] = s.map(m).astype("Int64")
            if self.drop_original:
                X = X.drop(columns=[c])
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_ord" for c in self.ordinal_maps
                         if c in (input_features or self.ordinal_maps)])