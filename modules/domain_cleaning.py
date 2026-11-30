import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class NumericCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, num_cols=None):
        self.num_cols = num_cols or [
            "year_built", "floors_total", "floor", "ceiling_height",
            "total_area", "living_area", "kitchen_area", "distance_to_center_km",
            "metro_distance_m", "photos_count", "rent_rub", "owner_rating",
            "max_tenants", "rooms"
        ]

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        X = X.copy()
        for c in self.num_cols:
            if c in X.columns:
                X[c] = pd.to_numeric(
                    X[c].astype("string").str.replace(r"[\s\xa0]", "", regex=True)
                         .str.replace(",", ".", regex=False),
                    errors="coerce"
                )
        return X


class PhysicalConstraintsCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, verbose=True):
        self.verbose = verbose
        # Инициализируем атрибуты, чтобы они всегда были
        self.bad_year_ = pd.Series([False])
        self.bad_floor_ = pd.Series([False])
        self.bad_floor2_ = pd.Series([False])
        self.bad_ceil_ = pd.Series([False])
        self.bad_dist_ = pd.Series([False])
        self.bad_area_ = pd.Series([False])

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        X = X.copy()
        
        # year_built > 2026
        self.bad_year_ = X["year_built"] > 2026
        if self.verbose:
            print(f"\nyear_built > 2026: {int(self.bad_year_.sum())} строк")
            if self.bad_year_.any():
                print(X.loc[self.bad_year_, ["year_built", "publication_date"]].head().to_string())
        X.loc[self.bad_year_, "year_built"] = np.nan

        # floor > floors_total
        self.bad_floor_ = X["floor"] > X["floors_total"]
        if self.verbose:
            print(f"\nfloor > floors_total: {int(self.bad_floor_.sum())} строк")
            if self.bad_floor_.any():
                print(X.loc[self.bad_floor_, ["floor", "floors_total"]].head().to_string())
        X.loc[self.bad_floor_, "floor"] = X.loc[self.bad_floor_, "floors_total"].values

        # floor < 1
        self.bad_floor2_ = X["floor"] < 1
        if self.verbose:
            print(f"\nfloor < 1: {int(self.bad_floor2_.sum())} строк")
            if self.bad_floor2_.any():
                print(X.loc[self.bad_floor2_, ["floor", "floors_total"]].head().to_string())
        X.loc[self.bad_floor2_, "floor"] = 1

        # ceiling_height вне [1.5, 10]
        self.bad_ceil_ = (X["ceiling_height"] < 1.5) | (X["ceiling_height"] > 10)
        if self.verbose:
            print(f"\nceiling_height вне [1.5, 10]: {int(self.bad_ceil_.sum())} строк")
            if self.bad_ceil_.any():
                print(X.loc[self.bad_ceil_, ["ceiling_height"]].head().to_string())
        X.loc[self.bad_ceil_, "ceiling_height"] = np.nan

        # distance_to_center_km <= 0
        self.bad_dist_ = X["distance_to_center_km"] <= 0
        if self.verbose:
            print(f"\ndistance_to_center_km <= 0: {int(self.bad_dist_.sum())} строк")
            if self.bad_dist_.any():
                print(X.loc[self.bad_dist_, ["distance_to_center_km", "district"]].head().to_string())

        # total_area <= 0
        self.bad_area_ = X["total_area"] <= 0
        if self.verbose:
            print(f"\ntotal_area <= 0: {int(self.bad_area_.sum())} строк")
        X.loc[self.bad_area_, "total_area"] = np.nan

        return X


class CustomWinsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, area_threshold=150, rent_threshold=20000, 
                 area_q=0.99, rent_q=0.01, verbose=True):
        self.area_threshold = area_threshold
        self.rent_threshold = rent_threshold
        self.area_q = area_q
        self.rent_q = rent_q
        self.verbose = verbose
        # Инициализация
        self.outlier_mask_ = pd.Series([False])
        self.quantiles_ = pd.Series()
        self.area_cap_ = 0
        self.rent_floor_ = 0

    def fit(self, X, y=None):
        self.area_cap_ = X["total_area"].quantile(self.area_q)
        self.rent_floor_ = X["rent_rub"].quantile(self.rent_q)
        self.quantiles_ = X["total_area"].quantile([0.5, 0.9, 0.95, 0.99, 0.995, 1.0])
        return self

    def transform(self, X, y=None):
        X = X.copy()
        
        if self.verbose:
            print("\nквантили total_area:")
            print(self.quantiles_.round(1).to_string())
            
            big = X["total_area"] > self.area_threshold
            print(f"\ntotal_area > {self.area_threshold} кв.м: {int(big.sum())} строк")
        
        self.outlier_mask_ = (X["total_area"] > self.area_threshold) & (X["rent_rub"] < self.rent_threshold)
        
        if self.verbose:
            print(f"\nWinsorize (total_area > {self.area_threshold} AND rent_rub < {self.rent_threshold}): {int(self.outlier_mask_.sum())} строк")
            if self.outlier_mask_.any():
                print(X.loc[self.outlier_mask_, ["total_area", "rent_rub", "renovation", "house_type"]].to_string())
                print(f"\n  total_area: cap на {int(self.area_q*100)}-м перцентиле = {self.area_cap_:.1f}")
                print(f"  rent_rub:   floor на {int(self.rent_q*100)}-м перцентиле = {self.rent_floor_:.0f}")

        X.loc[self.outlier_mask_, "total_area"] = X.loc[self.outlier_mask_, "total_area"].clip(upper=self.area_cap_)
        X.loc[self.outlier_mask_, "rent_rub"] = X.loc[self.outlier_mask_, "rent_rub"].clip(lower=self.rent_floor_)
        return X


class DegenerateFeatureDropper(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.98, exclude_cols=None, verbose=True):
        self.threshold = threshold
        self.exclude_cols = exclude_cols or ["rent_rub", "publication_date"]
        self.verbose = verbose
        # Инициализация
        self.degenerate_cols_ = []
        self.dominance_ = pd.Series()

    def fit(self, X, y=None):
        feature_cols = [c for c in X.columns if c not in self.exclude_cols]
        dominance = {}
        
        for c in feature_cols:
            s = X[c].dropna()
            if len(s) > 0:
                dominance[c] = s.value_counts(normalize=True).iloc[0]
        
        self.dominance_ = pd.Series(dominance).sort_values(ascending=False)
        self.degenerate_cols_ = self.dominance_[self.dominance_ > self.threshold].index.tolist()
        
        if self.verbose:
            print("Кандидаты на удаление (доля модального значения):")
            degenerate = self.dominance_[self.dominance_ > self.threshold]
            if len(degenerate) > 0:
                print((degenerate * 100).round(1).to_string())
                
                corr_deg = X[degenerate.index.tolist() + ["rent_rub"]].corr(method="kendall")["rent_rub"]
                print("\nКорреляция с rent_rub (Kendall):")
                print(corr_deg.drop("rent_rub").round(3).to_string())
            else:
                print("Нет вырожденных признаков.")
        
        return self

    def transform(self, X, y=None):
        if self.verbose:
            print(f"\nРазмер после удаления вырожденных: {X.shape} -> ", end="")
        X = X.drop(columns=self.degenerate_cols_, errors='ignore')
        if self.verbose:
            print(f"{X.shape}")
        return X


class SkewnessLogTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, candidates=None, skew_threshold=0.9, verbose=True):
        self.candidates = candidates or [
            "total_area", "living_area", "kitchen_area",
            "distance_to_center_km", "metro_distance_m", "photos_count"
        ]
        self.skew_threshold = skew_threshold
        self.verbose = verbose
        # Инициализация
        self.cols_to_log_ = []
        self.skews_ = pd.Series()

    def fit(self, X, y=None):
        num_cols = [c for c in self.candidates if c in X.columns]
        self.skews_ = X[num_cols].apply(lambda s: s.skew())
        
        self.cols_to_log_ = [
            c for c in num_cols 
            if self.skews_[c] > self.skew_threshold and X[c].min() >= 0
        ]
        
        if self.verbose:
            print(f"Логарифмируем {len(self.cols_to_log_)} признаков:")
            if self.cols_to_log_:
                print(self.skews_[self.cols_to_log_].sort_values(ascending=False).round(2).to_string())
        return self

    def transform(self, X, y=None):
        X = X.copy()
        for c in self.cols_to_log_:
            X[c] = np.log1p(X[c])
            
        if "rent_rub" in X.columns:
            X["rent_rub_log"] = np.log1p(X["rent_rub"])
        
        if self.verbose:
            print(f"\nLOG_TRANSFORMED ({len(self.cols_to_log_)}): {self.cols_to_log_}")
            print(f"Размер: {X.shape}")
        return X