"""
Ablation study: влияние calc_mean на качество модели.
Learning curves: стабилизировалась ли модель на 374 студентах.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ort_features import prepare_supervised

_DIR       = Path(__file__).parent
OUTPUT_DIR = _DIR / "outputs" / "ablation"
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


def make_pipe(x_train: pd.DataFrame) -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessor(x_train)),
        ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
    ])


print("=" * 60)
print("  ABLATION STUDY + LEARNING CURVES")
print("=" * 60)

x, y, _ = prepare_supervised()
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# ── Ablation study ───────────────────────────────────────────
calc_cols = [c for c in x.columns if c.startswith("calc_")]
no_calc_cols = [c for c in x.columns if not c.startswith("calc_")]

print(f"\n[Ablation] Всего признаков: {x.shape[1]}")
print(f"  calc_* признаков: {len(calc_cols)}  → {calc_cols}")
print(f"  Оставшихся:       {len(no_calc_cols)}")

configs = {
    "Полная модель (все признаки)":     x.columns.tolist(),
    "Без calc_mean":                     [c for c in x.columns if c != "calc_mean"],
    "Без всех calc_* признаков":         no_calc_cols,
    "Только calc_* + категориальные":    calc_cols + [c for c in x.columns if x[c].dtype == object],
    "Только calc_mean":                  ["calc_mean"] + [c for c in x.columns if x[c].dtype == object],
    # Позиция Baker et al. (2023): демографию использовать для проверки
    # справедливости, а не как предикторы. Здесь измеряется её цена.
    "Без демографических признаков":     [c for c in x.columns if x[c].dtype != object],
}

ablation_results = []
print(f"\n  {'Конфигурация':<42}  {'MAE':>7}  {'R²':>7}  {'Δ MAE':>8}")
print(f"  {'-'*70}")

baseline_mae = None
for label, cols in configs.items():
    cols = [c for c in cols if c in x.columns]
    pipe = make_pipe(x_train[cols])
    pipe.fit(x_train[cols], y_train)
    preds = pipe.predict(x_test[cols])
    mae = mean_absolute_error(y_test, preds)
    r2  = r2_score(y_test, preds)
    if baseline_mae is None:
        baseline_mae = mae
    delta = mae - baseline_mae
    print(f"  {label:<42}  {mae:>7.3f}  {r2:>7.4f}  {delta:>+8.3f}")
    ablation_results.append({"config": label, "n_features": len(cols), "mae": mae, "r2": r2, "delta_mae": delta})

pd.DataFrame(ablation_results).to_csv(OUTPUT_DIR / "ablation_results.csv", index=False)
print("\n  Сохранено: outputs/ablation/ablation_results.csv")

# График ablation
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Ablation study: вклад calc_* признаков", fontsize=13, fontweight="bold")
labels = [r["config"].replace(" ", "\n") for r in ablation_results]
maes   = [r["mae"] for r in ablation_results]
r2s    = [r["r2"]  for r in ablation_results]
colors = ["#2196F3" if i == 0 else "#FF9800" for i in range(len(ablation_results))]

bars = axes[0].barh(labels, maes, color=colors, edgecolor="white", alpha=0.85)
axes[0].axvline(maes[0], color="red", linestyle="--", linewidth=1.5, label=f"Полная модель={maes[0]:.2f}")
axes[0].set_xlabel("MAE (баллы ОРТ)")
axes[0].set_title("MAE — меньше лучше")
axes[0].legend(fontsize=8)
for bar, v in zip(bars, maes):
    axes[0].text(v + 0.1, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=8)

bars2 = axes[1].barh(labels, r2s, color=colors, edgecolor="white", alpha=0.85)
axes[1].axvline(r2s[0], color="red", linestyle="--", linewidth=1.5, label=f"Полная модель={r2s[0]:.3f}")
axes[1].set_xlabel("R²")
axes[1].set_title("R² — больше лучше")
axes[1].legend(fontsize=8)
for bar, v in zip(bars2, r2s):
    axes[1].text(v + 0.001, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "ablation_barplot.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Сохранено: outputs/ablation/ablation_barplot.png")

# ── Learning curves ──────────────────────────────────────────
print("\n[Learning curves] Вычисление (может занять минуту)...")

full_pipe = Pipeline([
    ("preprocess", build_preprocessor(x)),
    ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
])

train_sizes, train_scores, val_scores = learning_curve(
    full_pipe, x, y,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=5, scoring="neg_mean_absolute_error",
    random_state=42, n_jobs=-1,
)

train_mae = -train_scores
val_mae   = -val_scores

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(train_sizes, train_mae.mean(axis=1), "o-", color="#2196F3",
        label="Train MAE", linewidth=2)
ax.fill_between(train_sizes,
                train_mae.mean(axis=1) - train_mae.std(axis=1),
                train_mae.mean(axis=1) + train_mae.std(axis=1),
                alpha=0.15, color="#2196F3")
ax.plot(train_sizes, val_mae.mean(axis=1), "s-", color="#F44336",
        label="Validation MAE (CV)", linewidth=2)
ax.fill_between(train_sizes,
                val_mae.mean(axis=1) - val_mae.std(axis=1),
                val_mae.mean(axis=1) + val_mae.std(axis=1),
                alpha=0.15, color="#F44336")
ax.set_xlabel("Размер тренировочного набора (студентов)")
ax.set_ylabel("MAE (баллы ОРТ)")
ax.set_title("Learning curves — Random Forest (полная модель)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "learning_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Сохранено: outputs/ablation/learning_curves.png")

# Вывод: стабилизировалась ли модель
final_val   = val_mae.mean(axis=1)[-1]
prev_val    = val_mae.mean(axis=1)[-2]
improvement = prev_val - final_val
print(f"\n  Validation MAE при 80% данных: {prev_val:.3f}")
print(f"  Validation MAE при 100% данных: {final_val:.3f}")
print(f"  Улучшение от последнего шага: {improvement:.3f}")
if improvement < 0.5:
    print("  → Кривая обучения стабилизировалась: больше данных даст малый прирост.")
else:
    print("  → Кривая ещё не сошлась: дополнительные данные помогут.")

print("\n  Готово. Файлы в outputs/ablation/")
