"""
Fairness analysis: MAE и R² по подгруппам
(пол, язык, тип школы, регион).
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
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from ort_features import prepare_supervised

_DIR       = Path(__file__).parent
MODEL_PATH = _DIR / "models" / "ort_model.joblib"
OUTPUT_DIR = _DIR / "outputs" / "fairness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("  FAIRNESS ANALYSIS ПО ПОДГРУППАМ")
print("=" * 60)

if not MODEL_PATH.exists():
    print("\n  ОШИБКА: модель не найдена. Запустите train_model.py.")
    sys.exit(1)

model = joblib.load(MODEL_PATH)
x, y, _ = prepare_supervised()
preds    = pd.Series(model.predict(x).clip(0, 245), index=x.index, name="predicted")
actual   = y.reset_index(drop=True)
preds    = preds.reset_index(drop=True)

# Собираем категориальные признаки из x
cat_cols = [c for c in ["region", "language", "gender", "school_type"] if c in x.columns]
meta     = x[cat_cols].reset_index(drop=True)
df       = pd.concat([meta, actual.rename("actual"), preds], axis=1)

all_results = []

for col in cat_cols:
    print(f"\n  ── {col.upper()} ──────────────────────────")
    groups = df[col].dropna().unique()
    for grp in sorted(groups):
        sub = df[df[col] == grp]
        if len(sub) < 5:
            print(f"    {str(grp):<20}  n={len(sub):>3}  (слишком мало, пропускаем)")
            continue
        mae = mean_absolute_error(sub["actual"], sub["predicted"])
        r2  = r2_score(sub["actual"], sub["predicted"]) if len(sub) >= 2 else float("nan")
        print(f"    {str(grp):<20}  n={len(sub):>3}  MAE={mae:.2f}  R²={r2:.4f}")
        all_results.append({"group_col": col, "group_val": str(grp),
                            "n": len(sub), "mae": mae, "r2": r2})

results_df = pd.DataFrame(all_results)
results_df.to_csv(OUTPUT_DIR / "fairness_results.csv", index=False)
print("\n  Сохранено: outputs/fairness/fairness_results.csv")

# ── График MAE по группам ────────────────────────────────────
n_cols = len(cat_cols)
fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
if n_cols == 1:
    axes = [axes]
fig.suptitle("Fairness: MAE по подгруппам (Random Forest)", fontsize=13, fontweight="bold")

for ax, col in zip(axes, cat_cols):
    sub_df = results_df[results_df["group_col"] == col].sort_values("mae")
    if sub_df.empty:
        continue
    overall_mae = mean_absolute_error(df["actual"], df["predicted"])
    colors = ["#F44336" if v > overall_mae * 1.1 else "#4CAF50" for v in sub_df["mae"]]
    bars = ax.barh(sub_df["group_val"].astype(str) + "\n(n=" + sub_df["n"].astype(str) + ")",
                   sub_df["mae"], color=colors, edgecolor="white", alpha=0.85)
    ax.axvline(overall_mae, color="navy", linestyle="--", linewidth=1.5,
               label=f"Общий MAE={overall_mae:.2f}")
    ax.set_xlabel("MAE (баллы ОРТ)")
    ax.set_title(col)
    ax.legend(fontsize=8)
    for bar, v in zip(bars, sub_df["mae"]):
        ax.text(v + 0.1, bar.get_y() + bar.get_height() / 2,
                f"{v:.2f}", va="center", fontsize=8)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fairness_mae_by_group.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Сохранено: outputs/fairness/fairness_mae_by_group.png")

# ── Итоговый вывод ────────────────────────────────────────────
overall_mae = mean_absolute_error(df["actual"], df["predicted"])
print(f"\n  Общий MAE по всем студентам: {overall_mae:.3f}")
high_bias = results_df[results_df["mae"] > overall_mae * 1.2]
if not high_bias.empty:
    print("  Подгруппы с повышенным MAE (>20% выше среднего):")
    for _, row in high_bias.iterrows():
        print(f"    {row['group_col']}={row['group_val']}  n={row['n']}  MAE={row['mae']:.2f}")
else:
    print("  Значительного смещения между группами не обнаружено.")

print("\n  Готово. Файлы в outputs/fairness/")
