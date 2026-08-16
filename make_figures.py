# -*- coding: utf-8 -*-
"""
Генерация рисунков для статьи — англоязычные подписи, векторный PDF.
Источник данных: тот же supervised-only пайплайн (n=374, сплит 299/75).
"""
from __future__ import annotations

import sys, warnings
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ort_features import prepare_supervised

_DIR = Path(__file__).parent
OUT = _DIR / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 150,
})

x, y, _ = prepare_supervised()
print("cohort: %d students, %d features" % x.shape)


def build_pre(df):
    cat = [c for c in df.columns if df[c].dtype == object]
    num = [c for c in df.columns if c not in cat]
    return ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median"))]), num),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


# ── Figure 1: learning curve ────────────────────────────────────────────────
print("\n[1/3] learning curve ...")
pipe = Pipeline([("preprocess", build_pre(x)),
                 ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1))])
sizes, train_scores, val_scores = learning_curve(
    pipe, x, y, train_sizes=np.linspace(0.1, 1.0, 10),
    cv=5, scoring="neg_mean_absolute_error", random_state=42, n_jobs=-1)
tr, va = -train_scores, -val_scores

fig, ax = plt.subplots(figsize=(5.4, 3.4))
ax.plot(sizes, tr.mean(axis=1), "o-", color="#1f77b4", lw=1.8, ms=4, label="Training MAE")
ax.fill_between(sizes, tr.mean(1) - tr.std(1), tr.mean(1) + tr.std(1), alpha=0.15, color="#1f77b4")
ax.plot(sizes, va.mean(axis=1), "s-", color="#d62728", lw=1.8, ms=4, label="Validation MAE (5-fold CV)")
ax.fill_between(sizes, va.mean(1) - va.std(1), va.mean(1) + va.std(1), alpha=0.15, color="#d62728")
ax.set_xlabel("Number of labelled training students")
ax.set_ylabel("MAE (ORT points)")
ax.legend(frameon=False)
ax.grid(True, alpha=0.25, lw=0.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig_learning_curve.pdf", bbox_inches="tight")
plt.close(fig)
print("    80%% -> %.3f   100%% -> %.3f   delta %.3f"
      % (va.mean(1)[-2], va.mean(1)[-1], va.mean(1)[-2] - va.mean(1)[-1]))

# ── Figure 2: SHAP beeswarm ─────────────────────────────────────────────────
print("\n[2/3] SHAP beeswarm ...")
import shap
model = joblib.load(_DIR / "models" / "ort_model.joblib")
pre, rf = model.named_steps["preprocess"], model.named_steps["model"]
Xt = pre.transform(x)
try:
    names = list(pre.get_feature_names_out())
    names = [n.split("__", 1)[-1] for n in names]
except Exception:
    names = ["f%d" % i for i in range(Xt.shape[1])]

expl = shap.TreeExplainer(rf)
sv = expl.shap_values(Xt, check_additivity=False)
fig = plt.figure(figsize=(5.4, 4.0))
shap.summary_plot(sv, Xt, feature_names=names, max_display=10, show=False, plot_size=None)
plt.xlabel("SHAP value (impact on predicted ORT score)")
plt.tight_layout()
plt.savefig(OUT / "fig_shap_beeswarm.pdf", bbox_inches="tight")
plt.close("all")
imp = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False)
print("    top-3:", ", ".join("%s=%.2f" % (k, v) for k, v in imp.head(3).items()))

# ── Figure 3: fairness by subgroup ──────────────────────────────────────────
print("\n[3/3] fairness ...")
f = pd.read_csv(_DIR / "outputs" / "fairness" / "fairness_results.csv")
preds = pd.Series(model.predict(x).clip(0, 245))
overall = mean_absolute_error(y.reset_index(drop=True), preds)

pretty = {"talas": "Talas", "yssykkol": "Issyk-Kul", "batken": "Batken", "narin": "Naryn",
          "chuy": "Chuy", "osh": "Osh", "djalal_abad": "Jalal-Abad",
          "kyr": "Kyrgyz", "rus": "Russian", "f": "Female", "m": "Male"}
titles = {"region": "Region (oblast)", "language": "Instruction language", "gender": "Gender"}

cols = [c for c in ["region", "language", "gender"] if c in set(f.group_col)]
fig, axes = plt.subplots(1, len(cols), figsize=(9.0, 3.2),
                         gridspec_kw={"width_ratios": [2.0, 1.0, 1.0][:len(cols)]})
for ax, col in zip(np.atleast_1d(axes), cols):
    sub = f[f.group_col == col].sort_values("mae")
    lab = ["%s (n=%d)" % (pretty.get(v, v), n) for v, n in zip(sub.group_val, sub.n)]
    ax.barh(lab, sub.mae, color="#4C72B0", alpha=0.9, height=0.62)
    ax.axvline(overall, color="#d62728", ls="--", lw=1.2)
    for i, v in enumerate(sub.mae):
        ax.text(v + 0.06, i, "%.2f" % v, va="center", fontsize=7)
    ax.set_xlabel("MAE (ORT points)")
    ax.set_title(titles.get(col, col))
    ax.set_xlim(0, max(f.mae) * 1.22)
    # headroom above the top bar so the reference-line label never collides
    # with the value labels (it did when drawn as a lower-right legend)
    ax.set_ylim(-0.6, len(sub) - 1 + 1.1)
    ax.text(overall, len(sub) - 1 + 0.42, " overall = %.2f" % overall,
            color="#d62728", fontsize=7, va="bottom", ha="left")
    ax.grid(True, axis="x", alpha=0.25, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig_fairness.pdf", bbox_inches="tight")
plt.close(fig)
print("    overall MAE = %.3f" % overall)

print("\nSaved to %s" % OUT)
for p in sorted(OUT.glob("*.pdf")):
    print("   %-28s %6.0f KB" % (p.name, p.stat().st_size / 1024))
