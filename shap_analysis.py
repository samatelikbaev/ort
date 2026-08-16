"""
SHAP Explainability Analysis — ORT Score Prediction
Generates feature importance explanations using SHAP values.
Inspired by GRE score prediction research (EDM 2024).
"""
import sys
import warnings
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

from ort_features import prepare_supervised

_DIR       = Path(__file__).parent
MODEL_DIR  = _DIR / "models"
OUTPUT_DIR = _DIR / "outputs" / "shap"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("  SHAP EXPLAINABILITY ANALYSIS — ORT PREDICTION")
print("=" * 60)

# ── 1. Load model and data ────────────────────────────────────
print("\n[1] Загрузка модели и данных...")
model_path = MODEL_DIR / "ort_model.joblib"
if not model_path.exists():
    print(f"\n  ОШИБКА: модель не найдена: {model_path}")
    print("  Запустите train_model.py перед shap_analysis.py.")
    sys.exit(1)
model = joblib.load(model_path)

x, y, info = prepare_supervised()
x = x.reset_index(drop=True)
y = y.reset_index(drop=True)
print(f"  Студентов: {len(x)},  признаков: {len(x.columns)}")

# ── 2. Transform features through pipeline preprocessor ───────
print("\n[2] Трансформация признаков через препроцессор...")
pre = model.named_steps["preprocess"]
X_transformed = pre.transform(x)

# Get feature names from ColumnTransformer
try:
    feature_names = pre.get_feature_names_out()
except AttributeError:
    # Fallback for older sklearn
    num_names = pre.transformers_[0][2]
    cat_ohe   = pre.transformers_[1][1].named_steps["onehot"]
    cat_names = cat_ohe.get_feature_names_out(pre.transformers_[1][2]).tolist()
    feature_names = num_names + cat_names

feature_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
X_df = pd.DataFrame(X_transformed, columns=feature_names)

# ── 3. Determine model type and create explainer ───────────────
print("\n[3] Создание SHAP explainer...")
estimator = model.named_steps["model"]
model_type = type(estimator).__name__

if model_type in ("RandomForestRegressor", "GradientBoostingRegressor", "XGBRegressor"):
    explainer   = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(X_transformed)
    print(f"  TreeExplainer для {model_type}")
elif model_type == "VotingRegressor":
    # Use LinearExplainer approximation for ensemble
    explainer   = shap.LinearExplainer(estimator, X_transformed, feature_perturbation="correlation_dependent")
    shap_values = explainer.shap_values(X_transformed)
    print(f"  LinearExplainer для {model_type} (ансамбль)")
else:
    explainer   = shap.LinearExplainer(estimator, X_transformed)
    shap_values = explainer.shap_values(X_transformed)
    print(f"  LinearExplainer для {model_type}")

print(f"  SHAP values shape: {shap_values.shape}")

# ── 4. Global feature importance (mean |SHAP|) ────────────────
print("\n[4] Глобальная важность признаков...")
mean_abs_shap = np.abs(shap_values).mean(axis=0)
importance_df = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": mean_abs_shap
}).sort_values("mean_abs_shap", ascending=False)

print("\n  Топ-10 наиболее важных признаков:")
print(f"  {'Признак':<25} {'Mean |SHAP|':>12}")
print(f"  {'-'*39}")
for _, row in importance_df.head(10).iterrows():
    print(f"  {row['feature']:<25} {row['mean_abs_shap']:>12.4f}")

importance_df.to_csv(OUTPUT_DIR / "shap_importance.csv", index=False)
print(f"\n  -> outputs/shap/shap_importance.csv")

# ── 5. SHAP Summary Bar Plot ──────────────────────────────────
print("\n[5] График глобальной важности (bar plot)...")
top_n   = 15
top_idx = importance_df.head(top_n).index.tolist()
top_features = importance_df.head(top_n)["feature"].tolist()
top_shap     = importance_df.head(top_n)["mean_abs_shap"].tolist()

fig, ax = plt.subplots(figsize=(9, 6))
colors = ["#d62728" if "calc" in f or "math" in f else "#1f77b4" for f in top_features]
bars = ax.barh(range(top_n), top_shap[::-1], color=colors[::-1])
ax.set_yticks(range(top_n))
ax.set_yticklabels(top_features[::-1], fontsize=9)
ax.set_xlabel("Среднее |SHAP|  (влияние на прогноз ОРТ)", fontsize=10)
ax.set_title(f"SHAP Feature Importance — {model_type}\nТоп-{top_n} признаков", fontsize=12)
ax.axvline(x=0, color="black", linewidth=0.8)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "shap_bar.png", dpi=150)
plt.close(fig)
print(f"  -> outputs/shap/shap_bar.png")

# ── 6. SHAP Beeswarm/Summary Plot ─────────────────────────────
print("\n[6] SHAP summary beeswarm plot...")
top15_idx = [list(feature_names).index(f) for f in top_features if f in feature_names]
fig, ax = plt.subplots(figsize=(10, 7))
shap.summary_plot(
    shap_values[:, top15_idx],
    X_df[top_features],
    plot_type="dot",
    show=False,
    max_display=top_n,
)
plt.title(f"SHAP Summary — {model_type}", fontsize=12, pad=12)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"  -> outputs/shap/shap_summary.png")

# ── 7. Individual explanation for 3 students ──────────────────
print("\n[7] Индивидуальные объяснения (3 студента)...")
preds = model.predict(x)
# Best, median, worst predicted
sorted_idx = np.argsort(preds)
examples = {
    "top":    sorted_idx[-1],
    "median": sorted_idx[len(sorted_idx) // 2],
    "bottom": sorted_idx[0],
}
labels_ru = {"top": "Лучший", "median": "Средний", "bottom": "Слабый"}

for key, idx in examples.items():
    sv = shap_values[idx]
    top5_feat_idx = np.argsort(np.abs(sv))[::-1][:5]
    print(f"\n  {labels_ru[key]} студент (прогноз ОРТ={preds[idx]:.1f}, реальный={y.iloc[idx]:.1f})")
    print(f"  {'Признак':<22} {'SHAP':>8}  Направление")
    for fi in top5_feat_idx:
        direction = "↑ повышает" if sv[fi] > 0 else "↓ снижает"
        print(f"  {feature_names[fi]:<22} {sv[fi]:>8.3f}  {direction}")

# ── 8. Save SHAP matrix for further analysis ──────────────────
shap_df = pd.DataFrame(shap_values, columns=feature_names)
shap_df["actual_ort"] = y.values
shap_df["predicted_ort"] = preds
shap_df.to_csv(OUTPUT_DIR / "shap_values.csv", index=False)
print(f"\n  -> outputs/shap/shap_values.csv")

# ── 9. SHAP Interaction values (top features) ─────────────────
print("\n[9] SHAP interaction values (топ-5 признаков)...")
if model_type in ("RandomForestRegressor", "GradientBoostingRegressor"):
    try:
        top5_names = importance_df.head(5)["feature"].tolist()
        top5_idx   = [list(feature_names).index(f) for f in top5_names]
        X_top5     = X_transformed[:, top5_idx]

        interaction_vals = explainer.shap_interaction_values(X_transformed)
        # Extract top5×top5 submatrix
        ia_matrix = np.abs(interaction_vals[:, :, :][:, top5_idx, :][:, :, top5_idx]).mean(axis=0)
        ia_df = pd.DataFrame(ia_matrix, index=top5_names, columns=top5_names)
        ia_df.to_csv(OUTPUT_DIR / "shap_interactions.csv")
        print("  -> outputs/shap/shap_interactions.csv")

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(ia_matrix, cmap="YlOrRd", aspect="auto")
        plt.colorbar(im, ax=ax, label="Mean |SHAP interaction|")
        ax.set_xticks(range(len(top5_names)))
        ax.set_yticks(range(len(top5_names)))
        ax.set_xticklabels(top5_names, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(top5_names, fontsize=9)
        for i in range(len(top5_names)):
            for j in range(len(top5_names)):
                ax.text(j, i, f"{ia_matrix[i, j]:.2f}",
                        ha="center", va="center", fontsize=8,
                        color="white" if ia_matrix[i, j] > ia_matrix.max() * 0.6 else "black")
        ax.set_title("SHAP Interaction values (топ-5 признаков)", fontsize=12)
        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "shap_interactions.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("  -> outputs/shap/shap_interactions.png")

        print("\n  Сильнейшие попарные взаимодействия:")
        pairs = []
        for i, fi in enumerate(top5_names):
            for j, fj in enumerate(top5_names):
                if i < j:
                    pairs.append((fi, fj, ia_matrix[i, j]))
        for fi, fj, v in sorted(pairs, key=lambda t: -t[2])[:5]:
            print(f"    {fi}  ×  {fj}:  {v:.4f}")
    except Exception as e:
        print(f"  Interaction values недоступны: {e}")
else:
    print(f"  Interaction values поддерживаются только для RF/GB, пропускаем ({model_type}).")

print("\n" + "=" * 60)
print("  ИТОГ")
print("=" * 60)
print(f"  Модель: {model_type}")
print(f"  Важнейший признак: {importance_df.iloc[0]['feature']}"
      f"  (Mean |SHAP|={importance_df.iloc[0]['mean_abs_shap']:.4f})")
print(f"  Файлы сохранены в: outputs/shap/")
print("=" * 60)
