import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


# ============================================================
# 1) Числовые: запятая -> точка, пробелы -> ничего
# ============================================================
class NumericCleaner(BaseEstimator, TransformerMixin):
    """
    Приводит строковые числа к float64:
    '46,4' -> 46.4, '10 000' -> 10000, '', '—', 'n/a' -> NaN.
    Stateless: fit ничего не запоминает.
    """
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns:
            if c in X.columns:
                X[c] = pd.to_numeric(
                    X[c].astype("string").str.strip()
                        .str.replace(r"[\s\xa0]", "", regex=True)
                        .str.replace(",", ".", regex=False)
                        .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA,
                                  "—": pd.NA, "-": pd.NA, "n/a": pd.NA}),
                    errors="coerce",
                )
        return X


# ============================================================
# 2) rooms: 'студия' -> 0
# ============================================================
class RoomsCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "rooms" in X.columns:
            X["rooms"] = pd.to_numeric(
                X["rooms"].astype("string").str.strip().str.lower()
                    .replace({"студия": "0"}),
                errors="coerce",
            ).astype("Int64")
        return X


# ============================================================
# 3) balcony: float -> Int64
# ============================================================
class BalconyCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "balcony" in X.columns:
            X["balcony"] = pd.to_numeric(X["balcony"], errors="coerce") \
                            .round().astype("Int64")
        return X


# ============================================================
# 4) Дата: строка -> datetime
# ============================================================
class DateParser(BaseEstimator, TransformerMixin):
    def __init__(self, column="publication_date", fmt="%d.%m.%Y"):
        self.column = column
        self.fmt = fmt

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.column in X.columns:
            X[self.column] = pd.to_datetime(
                X[self.column], format=self.fmt, errors="coerce"
            )
        return X


# ============================================================
# 5) Нормализация district (универсальная, без списка)
# ============================================================
class DistrictNormalizer(BaseEstimator, TransformerMixin):
    """
    Универсальная нормализация района:
    - нижний регистр, удаление слов-паразитов, пунктуации
    - стеммер (грубый) для сравнения
    - каноны строятся ИЗ ДАННЫХ (по частоте), без ручного списка
    - нечёткое сопоставление (SequenceMatcher, порог 0.6)
    - 'ж д' / 'жд' -> 'железнодорожный' (ручное правило)
    """
    STOPWORDS = ["район","р-н","рн","мкр","микрорайон","город","г",
                 "пос","поселок","с","село","обл","область"]
    MANUAL_FIX = {"ж д": "железнодорожный", "жд": "железнодорожный"}

    def __init__(self, column="district", threshold=0.6):
        self.column = column
        self.threshold = threshold

    def _stop_re(self):
        return re.compile(
            r"\b(" + "|".join(map(re.escape, self.STOPWORDS)) + r")\b",
            flags=re.IGNORECASE,
        )

    def _clean_full(self, s):
        if pd.isna(s): return "unknown"
        x = str(s).lower().strip()
        x = self._stop_re().sub(" ", x)
        x = re.sub(r"[^\w\s]", " ", x)
        return re.sub(r"\s+", " ", x).strip()

    def _stem(self, s):
        return re.sub(
            r"(ый|ий|ой|ая|яя|ое|ее|ые|ие|ого|его|ому|ему|ым|им|ых|их|ую|юю|а|я|ы|и|у|ю|е|о)$",
            "", s,
        )

    def _clean_stem(self, s):
        return self._stem(self._clean_full(s))

    def fit(self, X, y=None):
        from difflib import SequenceMatcher
        values = X[self.column].astype("string")

        stemmed = values.dropna().map(self._clean_stem)
        freq = stemmed.value_counts()
        uniq_stems = freq.index.tolist()

        self.canon_map_ = {}
        canons = []
        for stem_val in uniq_stems:
            raw_for_stem = values[values.map(self._clean_stem) == stem_val]
            full = self._clean_full(raw_for_stem.value_counts().index[0])

            matched = None
            for canon_stem, canon_full in canons:
                score = SequenceMatcher(None, stem_val, canon_stem).ratio()
                if canon_stem in stem_val or stem_val in canon_stem:
                    score = max(score, 0.9)
                if score >= self.threshold:
                    matched = canon_full
                    break

            if matched is None:
                canons.append((stem_val, full))
                self.canon_map_[stem_val] = full
            else:
                self.canon_map_[stem_val] = matched

        return self

    def transform(self, X):
        X = X.copy()
        if self.column in X.columns:
            def normalize(s):
                if pd.isna(s):
                    return "unknown"
                return self.canon_map_.get(self._clean_stem(s), self._clean_full(s))

            X[self.column] = (X[self.column].astype("string")
                              .map(normalize)
                              .replace(self.MANUAL_FIX)
                              .astype("category"))
        return X


# ============================================================
# 6) Номинальные категории: house_type и др.
# ============================================================
class NominalCaster(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns:
            if c in X.columns:
                X[c] = X[c].astype("string").str.strip().astype("category")
        return X


# ============================================================
# 7) Бинарные: no/yes -> 0/1, собственник/агентство -> 0/1
# ============================================================
class BinaryMapper(BaseEstimator, TransformerMixin):
    MAPPINGS = {
        "elevator":     {"no": 0, "yes": 1},
        "appliances":   {"no": 0, "yes": 1},
        "pets_allowed": {"no": 0, "yes": 1},
        "seller_type":  {"собственник": 0, "агентство": 1},
    }

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c, m in self.MAPPINGS.items():
            if c in X.columns:
                X[c] = pd.to_numeric(
                    X[c].astype("string").str.strip().str.lower().map(m),
                    errors="coerce",
                ).astype("Int64")
        return X

class DropColumns(BaseEstimator, TransformerMixin):
    """Удаляет колонки, которые не признаки (id, дата, таргет)."""
    def __init__(self, columns=None):
        self.columns = columns or ["listing_id", "publication_date",
                                   "rent_rub", "rent_rub_log"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=[c for c in self.columns if c in X.columns],
                      errors="ignore")