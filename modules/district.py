import re
import pandas as pd
from difflib import SequenceMatcher
from sklearn.base import BaseEstimator, TransformerMixin


class DistrictNormalizer(BaseEstimator, TransformerMixin):
    """
    Универсальная нормализация district:
    - чистка: нижний регистр, слова-паразиты, пунктуация, пробелы
    - стеммер (грубый) для сравнения
    - каноны строятся ИЗ ДАННЫХ (по частоте), без ручного списка
    - нечёткое сопоставление (SequenceMatcher, порог 0.6)
    - abbr-бонус (ж д -> жд)
    - MANUAL_FIX для аббревиатур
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

    def _stem_ru(self, s):
        return re.sub(
            r"(ый|ий|ой|ая|яя|ое|ее|ые|ие|ого|его|ому|ему|ым|им|ых|их|ую|юю|а|я|ы|и|у|ю|е|о)$",
            "", s,
        )

    def _clean_full(self, s):
        if pd.isna(s): return "unknown"
        x = str(s).lower().strip()
        x = self._stop_re().sub(" ", x)
        x = re.sub(r"[^\w\s]", " ", x)
        return re.sub(r"\s+", " ", x).strip()

    def _clean_stem(self, s):
        return self._stem_ru(self._clean_full(s))

    def _abbr_bonus(self, stem_val, canon_stem):
        initials = "".join(w[0] for w in canon_stem.split())
        return 0.9 if stem_val.replace(" ", "") == initials else 0.0

    def fit(self, X, y=None):
        values = X[self.column].astype("string")

        # если уже нормализовано — каноны = сами значения
        already_clean = not values.str.lower().str.contains(
            r"р-н|район|мкр", regex=True, na=False
        ).any()
        if already_clean:
            self.already_clean_ = True
            self.canon_map_ = {}
            return self
        self.already_clean_ = False

        stemmed = values.dropna().map(self._clean_stem)
        freq = stemmed.value_counts()
        uniq_stems = freq.index.tolist()

        self.canon_map_ = {}   # stem -> full_canon
        canons = []            # [(stem, full), ...]
        for stem_val in uniq_stems:
            raw_for_stem = values[values.map(self._clean_stem) == stem_val]
            full = self._clean_full(raw_for_stem.value_counts().index[0])

            matched = None
            for canon_stem, canon_full in canons:
                score = SequenceMatcher(None, stem_val, canon_stem).ratio()
                if canon_stem in stem_val or stem_val in canon_stem:
                    score = max(score, 0.9)
                score = max(score, self._abbr_bonus(stem_val, canon_stem))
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
        if self.column not in X.columns:
            return X

        if self.already_clean_:
            # ничего не меняем, только приводим к category
            X[self.column] = X[self.column].astype("string").astype("category")
            return X

        def normalize(s):
            if pd.isna(s):
                return "unknown"
            return self.canon_map_.get(self._clean_stem(s), self._clean_full(s))

        X[self.column] = (X[self.column].astype("string")
                          .map(normalize)
                          .replace(self.MANUAL_FIX)
                          .astype("category"))
        return X