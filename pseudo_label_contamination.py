"""
Стоимость оценки модели против псевдо-меток (§5.4 статьи).

Воспроизводит третью конфигурацию: обе когорты объединяются ДО сплита,
поэтому псевдо-размеченные записи попадают и в обучение, и в тест. Ошибка
затем раскладывается по происхождению метки.

Это НЕ основная конфигурация статьи (см. train_model.py, где вызывается
prepare_supervised) и НЕ эксперимент с аугментацией (там тест остаётся
чисто размеченным). Скрипт существует только чтобы измерить, насколько
завысился бы заявленный результат при объединении.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ort_features import prepare_combined, prepare_supervised, prepare_unsup_ready

_DIR       = Path(__file__).parent
OUTPUT_DIR = _DIR / "outputs" / "contamination"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in df.columns if df[c].dtype == object]
    num_cols = [c for c in df.columns if c not in cat_cols]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])


print("=" * 62)
print("  СТОИМОСТЬ ОЦЕНКИ ПРОТИВ ПСЕВДО-МЕТОК")
print("=" * 62)

x_sup, y_sup, _ = prepare_supervised()
x_uns, _        = prepare_unsup_ready()
x, y, _         = prepare_combined()

n_sup = len(x_sup)
# prepare_combined склеивает supervised, затем unsup (ignore_index=True),
# поэтому происхождение метки определяется позицией
origin = np.array(["labelled"] * n_sup + ["pseudo"] * len(x_uns))

print(f"\n  размеченных (реальный ОРТ): {n_sup}")
print(f"  псевдо-размеченных:         {len(x_uns)}")
print(f"  объединённых:               {len(x)}")

idx = np.arange(len(x))
i_tr, i_te = train_test_split(idx, test_size=0.2, random_state=42)
o_te = origin[i_te]

print(f"\n  сплит 80/20: train={len(i_tr)}  test={len(i_te)}")
share = 100 * (o_te == "pseudo").sum() / len(i_te)
print(f"  доля псевдо-меток в тесте:  {(o_te == 'pseudo').sum()}/{len(i_te)} = {share:.1f}%")

pipe = Pipeline([
    ("preprocess", build_preprocessor(x.iloc[i_tr])),
    ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
])
pipe.fit(x.iloc[i_tr], y.iloc[i_tr])
pred = pipe.predict(x.iloc[i_te])
y_te = y.iloc[i_te].values

rows = []
print(f"\n  {'подгруппа теста':<26} {'n':>4} {'MAE':>8} {'RMSE':>8} {'R²':>9}")
print("  " + "-" * 58)
for grp, label in (("labelled", "реальный ОРТ"), ("pseudo", "псевдо-метка")):
    mask = o_te == grp
    mae  = mean_absolute_error(y_te[mask], pred[mask])
    rmse = float(np.sqrt(mean_squared_error(y_te[mask], pred[mask])))
    r2   = r2_score(y_te[mask], pred[mask])
    print(f"  {label:<26} {mask.sum():>4} {mae:>8.3f} {rmse:>8.3f} {r2:>9.4f}")
    rows.append({"subset": grp, "n": int(mask.sum()), "mae": mae, "rmse": rmse, "r2": r2})

mae_all  = mean_absolute_error(y_te, pred)
rmse_all = float(np.sqrt(mean_squared_error(y_te, pred)))
r2_all   = r2_score(y_te, pred)
print("  " + "-" * 58)
print(f"  {'объединённый (отчёт)':<26} {len(y_te):>4} {mae_all:>8.3f} {rmse_all:>8.3f} {r2_all:>9.4f}")
rows.append({"subset": "pooled", "n": int(len(y_te)), "mae": mae_all, "rmse": rmse_all, "r2": r2_all})

# честный ориентир: та же модель, но только размеченные данные
xs_tr, xs_te, ys_tr, ys_te = train_test_split(x_sup, y_sup, test_size=0.2, random_state=42)
clean = Pipeline([
    ("preprocess", build_preprocessor(xs_tr)),
    ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
])
clean.fit(xs_tr, ys_tr)
mae_clean = mean_absolute_error(ys_te, clean.predict(xs_te))
rows.append({"subset": "supervised_only_reference", "n": int(len(ys_te)),
             "mae": mae_clean, "rmse": float("nan"), "r2": float("nan")})

infl = 100 * (mae_clean - mae_all) / mae_clean
print(f"\n  честный результат (только размеченные, n_test={len(ys_te)}): MAE = {mae_clean:.3f}")
print(f"  завышение от объединения: {mae_clean:.2f} -> {mae_all:.2f}  =  {infl:.1f}%")

pd.DataFrame(rows).to_csv(OUTPUT_DIR / "contamination_results.csv", index=False)
print("\n  Сохранено: outputs/contamination/contamination_results.csv")
