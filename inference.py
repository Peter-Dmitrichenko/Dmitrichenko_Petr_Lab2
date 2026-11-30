# ============================================================
# ЭТАП 3. ИНФЕРЕНС НА ТЕСТЕ — inference.py
# ============================================================
import os
import sys
import argparse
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
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")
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


def predict(model, X_raw):
    """
    Принимает сырой DataFrame и сразу возвращает прогноз в рублях.
    (Вся предобработка и обратное преобразование expm1 уже внутри единого Pipeline.)
    """
    pred = model.predict(X_raw)
    if pred.ndim > 1:
        pred = pred.ravel()
    return np.clip(pred, 0, None)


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

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Не найден файл единой модели: {MODEL_PATH}")

    # ---------- 1. Загрузка единого Pipeline ----------
    model = joblib.load(MODEL_PATH)
    print(f"✅ Единый Pipeline загружен: {MODEL_PATH}")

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
    y_pred_all = predict(model, X_test)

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
