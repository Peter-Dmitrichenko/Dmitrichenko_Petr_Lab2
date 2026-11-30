import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


# ============================================================
# 1) Числовые -> float
# ============================================================
class NumericCaster(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns:
            if c in X.columns:
                X[c] = pd.to_numeric(
                    X[c].astype("string")
                        .str.replace(r"[\s\xa0]", "", regex=True)
                        .str.replace(",", ".", regex=False),
                    errors="coerce",
                )
        return X


# ============================================================
# 2) Структурные пропуски
# ============================================================
class StructuralImputer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "photos_count" in X.columns:
            X["photos_count"] = X["photos_count"].fillna(0)
        if "owner_rating" in X.columns:
            X["owner_rating_missing"] = X["owner_rating"].isna().astype("Int64")
        return X


# ============================================================
# 3) Медиана по группе + fallback
# ============================================================
class GroupMedianImputer(BaseEstimator, TransformerMixin):
    def __init__(self, columns, group_col):
        self.columns = columns
        self.group_col = group_col

    def fit(self, X, y=None):
        self.group_medians_ = {}
        self.global_medians_ = {}
        for c in self.columns:
            if c not in X.columns:
                continue
            if self.group_col in X.columns:
                self.group_medians_[c] = (
                    X.groupby(self.group_col, observed=True)[c].median()
                )
            self.global_medians_[c] = X[c].median()
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns:
            if c not in X.columns:
                continue

            was_int = isinstance(X[c].dtype, pd.Int64Dtype)
            if was_int:
                X[c] = X[c].astype("float64")

            if self.group_col in X.columns:
                med = X[self.group_col].map(self.group_medians_.get(c, {}))
                X[c] = X[c].fillna(med)

            X[c] = X[c].fillna(self.global_medians_.get(c))

            if was_int:
                X[c] = X[c].round().astype("Int64")
        return X


# ============================================================
# 4) «Не указано» -> новый уровень
# ============================================================
class MissingCategoryFiller(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        if "balcony" in X.columns:
            X["balcony"] = (
                pd.to_numeric(X["balcony"], errors="coerce")
                  .fillna(-1)
                  .astype("Int64")
            )

        for c in ["renovation", "furniture", "parking"]:
            if c in X.columns:
                X[c] = (X[c].astype("string").str.strip().str.lower()
                          .fillna("none").astype("category"))
                oc = f"{c}_ord"
                if oc in X.columns:
                    X[oc] = pd.to_numeric(X[oc], errors="coerce").fillna(-1).astype("Int64")

        if "district" in X.columns:
            X["district"] = (X["district"].astype("string").str.strip()
                               .fillna("unknown").astype("category"))
        return X


# ============================================================
# 5) Приведение типов под модель
# ============================================================
class FinalTypeCaster(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "rent_rub" in X.columns:
            X["rent_rub"] = X["rent_rub"].astype("float64")
        for c in ["year_built", "max_tenants", "photos_count"]:
            if c in X.columns:
                X[c] = pd.to_numeric(X[c], errors="coerce").round().astype("Int64")
        return X