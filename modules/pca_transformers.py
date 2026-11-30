"""
Трансформеры для подготовки признаков, стандартизации и PCA.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ============================================================
# 1. FeaturePreparationTransformer
# ============================================================

class FeaturePreparationTransformer(BaseEstimator, TransformerMixin):
    """
    Трансформер для подготовки матрицы признаков.
    """
    
    def __init__(self, target_col="rent_rub", num_cols=None, 
                 cat_cols=None, exclude_from_num=None, drop_first=True):
        self.target_col = target_col
        self.num_cols = num_cols
        self.cat_cols = cat_cols if cat_cols is not None else []
        self.exclude_from_num = exclude_from_num or []
        self.drop_first = drop_first
        
        if "rent_rub_log" not in self.exclude_from_num:
            self.exclude_from_num.append("rent_rub_log")
    
    def fit(self, X, y=None):
        df = X.copy()
        
        if self.num_cols is None:
            all_num = [c for c in df.select_dtypes(include=[np.number]).columns
                      if c not in ([self.target_col] + self.exclude_from_num)]
            self.num_cols_ = all_num
        else:
            self.num_cols_ = [c for c in self.num_cols if c in df.columns]
        
        self.cat_cols_ = [c for c in self.cat_cols if c in df.columns]
        
        X_num = df[self.num_cols_].astype("float64")
        
        if self.cat_cols_:
            X_cat = pd.get_dummies(
                df[self.cat_cols_].astype("string"),
                drop_first=self.drop_first,
                dtype="float64"
            )
        else:
            X_cat = pd.DataFrame(index=df.index)
        
        X_full = pd.concat([X_num, X_cat], axis=1)
        X_full = X_full.fillna(X_full.median(numeric_only=True))
        X_full = X_full.loc[:, X_full.std(axis=0) > 0]
        
        self.features_ = list(X_full.columns)
        self.median_ = X_full.median(numeric_only=True)
        
        return self
    
    def transform(self, X):
        df = X.copy()
        
        X_num = df.reindex(columns=self.num_cols_).astype("float64")
        
        if self.cat_cols_:
            X_cat = pd.get_dummies(
                df[self.cat_cols_].astype("string"),
                drop_first=self.drop_first,
                dtype="float64"
            )
        else:
            X_cat = pd.DataFrame(index=df.index)
        
        X_full = pd.concat([X_num, X_cat], axis=1)
        X_full = X_full.reindex(columns=self.features_)
        X_full = X_full.fillna(self.median_)
        
        return X_full
    
    def get_feature_names_out(self, input_features=None):
        return np.array(self.features_)


# ============================================================
# 2. StandardizationTransformer
# ============================================================

class StandardizationTransformer(BaseEstimator, TransformerMixin):
    """
    Трансформер для стандартизации данных с помощью StandardScaler.
    """
    
    def __init__(self, with_mean=True, with_std=True):
        self.with_mean = with_mean
        self.with_std = with_std
    
    def fit(self, X, y=None):
        self.scaler_ = StandardScaler(
            with_mean=self.with_mean,
            with_std=self.with_std
        )
        self.scaler_.fit(X)
        return self
    
    def transform(self, X):
        return self.scaler_.transform(X)
    
    def inverse_transform(self, X):
        return self.scaler_.inverse_transform(X)


# ============================================================
# 3. PCATransformer
# ============================================================

class PCATransformer(BaseEstimator, TransformerMixin):
    """
    Трансформер для PCA с различными стратегиями выбора числа компонент.
    """
    
    def __init__(self, n_components=None, variance_threshold=0.95, 
                 random_state=42):
        self.n_components = n_components
        self.variance_threshold = variance_threshold
        self.random_state = random_state
    
    def fit(self, X, y=None):
        n_samples, n_features = X.shape
        
        # Сохраняем полный PCA для доступа к pca_full
        self.pca_full_ = PCA(svd_solver="full", random_state=self.random_state)
        self.pca_full_.fit(X)
        
        self.eigenvalues_ = self.pca_full_.explained_variance_
        self.explained_variance_ratio_ = self.pca_full_.explained_variance_ratio_
        cumulative_variance = np.cumsum(self.explained_variance_ratio_)
        
        if self.n_components is None or isinstance(self.n_components, str):
            if self.n_components == "kaiser":
                k_kaiser = int((self.eigenvalues_ > 1).sum())
                self.n_components_ = max(1, k_kaiser)
            elif self.n_components == "variance_95" or self.n_components is None:
                k_var = int(np.searchsorted(cumulative_variance, 
                                           self.variance_threshold) + 1)
                self.n_components_ = max(1, min(k_var, n_features))
            else:
                raise ValueError(f"Неизвестная стратегия: {self.n_components}")
        elif isinstance(self.n_components, float):
            if 0 < self.n_components < 1:
                k = int(np.searchsorted(cumulative_variance, 
                                       self.n_components) + 1)
                self.n_components_ = max(1, min(k, n_features))
            else:
                raise ValueError("float n_components должен быть в (0, 1)")
        else:
            self.n_components_ = min(int(self.n_components), n_features)
        
        self.pca_ = PCA(n_components=self.n_components_, 
                       random_state=self.random_state)
        self.pca_.fit(X)
        
        self.components_ = self.pca_.components_.T
        
        return self
    
    def transform(self, X):
        return self.pca_.transform(X)
    
    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)
    
    def get_n_components(self):
        return self.n_components_
    
    def get_explained_variance(self):
        return np.cumsum(self.explained_variance_ratio_[:self.n_components_])


# ============================================================
# Вспомогательная функция для создания PCA_ARTIFACTS 
# в формате оригинального кода
# ============================================================

def create_pca_artifacts(feature_prep, scaler, pca_transformer, X_full):
    """
    Создает PCA_ARTIFACTS в формате оригинального кода для совместимости.
    """
    K = pca_transformer.n_components_
    
    PCA_ARTIFACTS = {
        "features":   feature_prep.features_,
        "median":     X_full.median(numeric_only=True),
        "scaler":     scaler.scaler_,
        "components": pca_transformer.components_,
        "explained":  pca_transformer.explained_variance_ratio_[:K],
    }
    
    return PCA_ARTIFACTS


def pca_transform(df_new, artifacts):
    """
    Функция трансформации в формате оригинального кода.
    """
    Xn = df_new.reindex(columns=artifacts["features"])
    Xn = Xn.fillna(artifacts["median"])
    Xs = artifacts["scaler"].transform(Xn)
    return Xs @ artifacts["components"]