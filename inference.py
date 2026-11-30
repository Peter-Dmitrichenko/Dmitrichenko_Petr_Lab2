# ============================================================
# ЭТАП 3. ИНФЕРЕНС НА ТЕСТЕ — inference.py
# ============================================================
import os
import sys
import argparse
import glob
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Привязываем корень проекта к расположению скрипта (для импорта modules и поиска models/)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# ============================================================
# КОНСТАНТЫ
# ============================================================
MODELS_PATH = os.path.join(BASE_DIR, "models")
SEP = ";"
ENCODING = "utf-8"
TARGET_COL = "rent_rub"


# ============================================================
# ФУНКЦИИ
# ============================================================
def clean_target_series(s):
    """Очистка целевой переменной от пробелов и запятых."""
    s_clean = s.astype(str).str.replace(" ", "", regex=False).replace(",", ".", regex=False)
    return pd.to_numeric(s_clean, errors="coerce")


def find_best_model_path():
    """
    Ищем файл лучшей модели в MODELS_PATH.
    Приоритет: best_model.joblib, иначе — единственный *_model*.joblib.
    """
    preferred = os.path.join(MODELS_PATH, "best_model.joblib")
    if os.path.exists(preferred):
        return preferred

    candidates = sorted(glob.glob(os.path.join(MODELS_PATH, "*model*.joblib")))
    candidates = [c for c in candidates if "meta" not in os.path.basename(c).lower()]
    if not candidates:
        raise FileNotFoundError(f"Не найдена сохранённая модель в {MODELS_PATH}")
    return candidates[0]


def load_artifacts():
    """Загружаем лучшую модель, метаданные и соответствующий пайплайн предобработки."""
    model_path = find_best_model_path()

    meta_path = os.path.join(MODELS_PATH, "model_meta.joblib")
    meta = joblib.load(meta_path) if os.path.exists(meta_path) else {}

    # Подтягиваем нужный пайплайн из метаданных (по умолчанию — preprocessing_scaled.joblib)
    prep_variant = meta.get("preprocessing_variant", "preprocessing_scaled.joblib")
    if not prep_variant.endswith(".joblib"):
        prep_variant += ".joblib"

    prep_path = os.path.join(MODELS_PATH, prep_variant)
    if not os.path.exists(prep_path):
        fallback_path = os.path.join(MODELS_PATH, "preprocessing_scaled.joblib")
        if os.path.exists(fallback_path):
            prep_path = fallback_path
        else:
            raise FileNotFoundError(f"Не найден пайплайн предобработки: {prep_path}")

    model = joblib.load(model_path)
    prep = joblib.load(prep_path)

    print(f"✅ Модель загружена:        {model_path}")
    print(f"✅ Предобработка загружена: {prep_path}")
    if meta:
        print(f"   Модель по метаданным:    {meta.get('best_model')}")
        print(f"   Вариант предобработки:   {meta.get('preprocessing_variant')}")
        print(f"   Лог-трансформация таргета: {meta.get('is_log_transformed')}")

    return model, prep, meta


def predict(model, prep, X_raw, is_log):
    """
    Функция предсказания.
    Возвращает неотрицательные предсказания в исходных единицах (руб.).
    """
    X_proc = prep.transform(X_raw)
    X_proc = np.asarray(X_proc, dtype=np.float64)

    pred = model.predict(X_proc)
    if pred.ndim > 1:
        pred = pred.ravel()

    if is_log:
        pred = np.expm1(pred)

    pred = np.clip(pred, 0, None)
    return pred


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Инференс модели аренды на тестовой выборке.")
    parser.add_argument(
        "--test_path",
        type=str,
        required=True,
        help="Путь к сырой тестовой выборке (CSV)."
    )
    args = parser.parse_args()

    test_path = args.test_path
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Тестовый файл не найден: {test_path}")

    # ---------- 1. Загрузка артефактов ----------
    model, prep, meta = load_artifacts()
    is_log = bool(meta.get("is_log_transformed", False))

    # ---------- 2. Загрузка теста ----------
    test_raw = pd.read_csv(test_path, sep=SEP, encoding=ENCODING, dtype=str)
    print(f"📄 Тест загружен: {test_path}  shape={test_raw.shape}")

    # Отделяем таргет, если он есть (для подсчёта метрик)
    has_target = TARGET_COL in test_raw.columns
    if has_target:
        y_true = clean_target_series(test_raw[TARGET_COL])
        mask = y_true.notna().values
        X_test = test_raw.drop(columns=[TARGET_COL])
    else:
        y_true = None
        mask = np.ones(len(test_raw), dtype=bool)
        X_test = test_raw

    # ---------- 3. Предсказания ----------
    print("🔮 Получаем предсказания...")
    y_pred_all = predict(model, prep, X_test, is_log)

    # ---------- 4. Метрики ----------
    if has_target and mask.any():
        y_true_masked = y_true.values[mask]
        y_pred_masked = y_pred_all[mask]

        r2 = r2_score(y_true_masked, y_pred_masked)
        mae = mean_absolute_error(y_true_masked, y_pred_masked)
        rmse = np.sqrt(mean_squared_error(y_true_masked, y_pred_masked))

        print("\n" + "=" * 50)
        print("МЕТРИКИ НА ТЕСТЕ")
        print("=" * 50)
        print(f"  R²   = {r2:.4f}")
        print(f"  MAE  = {mae:.4f}")
        print(f"  RMSE = {rmse:.4f}")
        print("=" * 50)

        metrics_line = f"R2={r2}|MAE={mae}|RMSE={rmse}"
    else:
        print("⚠️  В тестовой выборке нет валидных значений таргета — метрики не считаются.")
        metrics_line = "R2=NA|MAE=NA|RMSE=NA"

    # ---------- 5. Сохранение предсказаний ----------
    test_dir = os.path.dirname(os.path.abspath(test_path))
    test_filename = os.path.splitext(os.path.basename(test_path))[0]

    preds_df = test_raw.copy()
    preds_df["predict"] = y_pred_all

    preds_path = os.path.join(test_dir, f"{test_filename}_predicts.csv")
    preds_df.to_csv(preds_path, index=False, sep=SEP, encoding=ENCODING)
    print(f"\n💾 Предсказания сохранены: {preds_path}")

    # ---------- 6. Сохранение метрик ----------
    metrics_path = os.path.join(test_dir, f"{test_filename}_metrics.txt")
    with open(metrics_path, "w", encoding=ENCODING) as f:
        f.write(metrics_line)
    print(f"💾 Метрики сохранены:      {metrics_path}")
    print(f"   {metrics_line}")


if __name__ == "__main__":
    main()
