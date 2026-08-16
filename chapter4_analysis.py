"""
==============================================================
ORT Project — Глава 4: Дополнения по регрессии
==============================================================
Темы (Practical Statistics for Data Scientists, Ch. 4):
  1. Простая линейная регрессия  (calc_mean → ort)
  2. Полная OLS сводка            (statsmodels, t-stat, p-value, CI)
  3. Пошаговый отбор по AIC       (forward stepwise)
  4. k-Кратная кросс-валидация    (5-fold)
  5. Диагностика регрессии        (Q-Q, Cook's D, Durbin-Watson, остатки)
  6. Полиномиальная регрессия     (calc_mean + calc_mean²)
  7. Интервал прогноза            (bootstrap 95%)
  8. Сравнение моделей            (все линейные варианты)
==============================================================
"""

import sys
import os
import warnings

sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats as scipy_stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from ort_features import prepare_supervised

from pathlib import Path
_BASE = Path(__file__).parent
OUTPUT_DIR = _BASE / "outputs" / "chapter4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'figure.dpi': 150, 'font.size': 10})


def savefig(name):
    plt.savefig(OUTPUT_DIR / name, bbox_inches='tight')
    plt.close()
    print(f"  -> сохранено: {name}")


print("=" * 62)
print("  ORT — ГЛАВА 4: РЕГРЕССИОННЫЙ АНАЛИЗ")
print("=" * 62)


# ════════════════════════════════════════════════════════════
# ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# ════════════════════════════════════════════════════════════
print("\n[Данные] Загрузка и подготовка...")
X_raw, y, info = prepare_supervised()

cat_cols = [c for c in X_raw.columns if X_raw[c].dtype == object]
num_cols = [c for c in X_raw.columns if c not in cat_cols]

# Заполнение пропусков медианой по числовым признакам
imp = SimpleImputer(strategy='median')
X_num = pd.DataFrame(imp.fit_transform(X_raw[num_cols]), columns=num_cols)

# One-hot кодирование категориальных признаков
try:
    enc = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
except TypeError:
    enc = OneHotEncoder(sparse=False, drop='first', handle_unknown='ignore')

X_cat = pd.DataFrame(
    enc.fit_transform(X_raw[cat_cols].fillna('unknown')),
    columns=enc.get_feature_names_out(cat_cols)
)

X_all = pd.concat([X_num.reset_index(drop=True), X_cat.reset_index(drop=True)], axis=1)
y = y.reset_index(drop=True)

print(f"  Строк: {len(X_all)},  Числовых: {len(num_cols)},  После кодирования: {X_all.shape[1]}")

X_train_all, X_test_all, y_train, y_test = train_test_split(
    X_all, y, test_size=0.2, random_state=42
)
# Сбрасываем индексы чтобы избежать ошибок выравнивания в statsmodels
X_train_all = X_train_all.reset_index(drop=True)
X_test_all  = X_test_all.reset_index(drop=True)
y_train     = y_train.reset_index(drop=True)
y_test      = y_test.reset_index(drop=True)

# Числовые признаки отдельно — для пошагового OLS и диагностики
X_num_df = X_num.copy()
X_train_num = X_num_df.iloc[X_train_all.index if hasattr(X_train_all, '_orig_idx') else
              X_num_df.index[:len(X_train_all)]].reset_index(drop=True)
X_test_num  = X_num_df.iloc[len(X_train_all):].reset_index(drop=True)

# Перестраиваем числовые подмножества через общий split по тем же индексам
X_num_train, X_num_test = train_test_split(X_num_df, test_size=0.2, random_state=42)
X_train_num = X_num_train.reset_index(drop=True)
X_test_num  = X_num_test.reset_index(drop=True)
y_train_r   = y_train
y_test_r    = y_test


# ════════════════════════════════════════════════════════════
# ШАГ 1 — ПРОСТАЯ ЛИНЕЙНАЯ РЕГРЕССИЯ (calc_mean → ort)
# ════════════════════════════════════════════════════════════
print("\n[Шаг 1] Простая линейная регрессия: calc_mean → ort")

slr_X_sm = sm.add_constant(X_num_df['calc_mean'].astype(float))
slr_sm = sm.OLS(y.astype(float), slr_X_sm).fit()
print(slr_sm.summary())

x_line = np.linspace(X_num_df['calc_mean'].min(), X_num_df['calc_mean'].max(), 300)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Шаг 1: Простая линейная регрессия (calc_mean → ort)',
             fontsize=13, fontweight='bold')

axes[0].scatter(X_num_df['calc_mean'], y, alpha=0.45, color='#2196F3', s=18, label='Данные')
axes[0].plot(x_line,
             slr_sm.params['const'] + slr_sm.params['calc_mean'] * x_line,
             'r-', linewidth=2,
             label=f"ŷ = {slr_sm.params['calc_mean']:.2f}·x + {slr_sm.params['const']:.1f}")
axes[0].set_xlabel('Средний взвешенный балл пробников (calc_mean)')
axes[0].set_ylabel('Итоговый ОРТ')
axes[0].set_title(f'R² = {slr_sm.rsquared:.4f}')
axes[0].legend()

axes[1].scatter(slr_sm.fittedvalues, slr_sm.resid, alpha=0.45, color='#4CAF50', s=18)
axes[1].axhline(0, color='red', linestyle='--', linewidth=2)
axes[1].set_xlabel('Предсказанные значения')
axes[1].set_ylabel('Остатки')
axes[1].set_title('Остатки простой ЛР')

plt.tight_layout()
savefig('step1_simple_lr.png')

slr_sk = LinearRegression().fit(X_train_num[['calc_mean']], y_train_r)
y_pred_slr = slr_sk.predict(X_test_num[['calc_mean']])
rmse_slr = np.sqrt(mean_squared_error(y_test_r, y_pred_slr))
r2_slr   = r2_score(y_test_r, y_pred_slr)
mae_slr  = mean_absolute_error(y_test_r, y_pred_slr)
print(f"\n  Тест: RMSE={rmse_slr:.2f}  R²={r2_slr:.4f}  MAE={mae_slr:.2f}")


# ════════════════════════════════════════════════════════════
# ШАГ 2 — ПОЛНАЯ OLS СВОДКА (числовые + категориальные признаки)
# ════════════════════════════════════════════════════════════
print("\n[Шаг 2] Множественная OLS регрессия (все признаки)...")

X_train_sm = sm.add_constant(X_train_all.astype(float))
X_test_sm  = sm.add_constant(X_test_all.astype(float))
# Выравниваем столбцы тестовой матрицы по тренировочной
X_test_sm = X_test_sm.reindex(columns=X_train_sm.columns, fill_value=0)

mlr = sm.OLS(y_train_r.astype(float), X_train_sm).fit()

with open(OUTPUT_DIR / 'ols_full_summary.txt', 'w', encoding='utf-8') as f:
    f.write(str(mlr.summary()))
print(mlr.summary())

y_pred_mlr = mlr.predict(X_test_sm)
rmse_mlr = np.sqrt(mean_squared_error(y_test_r, y_pred_mlr))
r2_mlr   = r2_score(y_test_r, y_pred_mlr)
mae_mlr  = mean_absolute_error(y_test_r, y_pred_mlr)
print(f"\n  Тест: RMSE={rmse_mlr:.2f}  R²={r2_mlr:.4f}  MAE={mae_mlr:.2f}")

# Важность признаков по |t-статистике|
coef_df = pd.DataFrame({
    'Feature': mlr.params.index[1:],
    'Coef':    mlr.params.values[1:],
    'tStat':   mlr.tvalues.values[1:],
    'pValue':  mlr.pvalues.values[1:],
}).sort_values('tStat', key=abs, ascending=True)

top20 = coef_df.tail(20)
fig, ax = plt.subplots(figsize=(10, 8))
colors_t = ['#4CAF50' if t > 0 else '#F44336' for t in top20['tStat']]
ax.barh(top20['Feature'], top20['tStat'], color=colors_t, edgecolor='white', height=0.7)
ax.axvline(0, color='black', linewidth=0.8)
ax.axvline(2,  color='gray', linestyle='--', linewidth=1, label='t=±2 (значимо)')
ax.axvline(-2, color='gray', linestyle='--', linewidth=1)
ax.set_xlabel('t-статистика')
ax.set_title('Шаг 2: Важность признаков (топ-20 по |t|)')
ax.legend()
plt.tight_layout()
savefig('step2_feature_importance.png')

print(f"\n  {'Признак':<30} {'Коэф':>10} {'t-stat':>8} {'p-value':>9}")
print(f"  {'-'*60}")
for _, row in coef_df.sort_values('tStat', key=abs, ascending=False).head(15).iterrows():
    sig = '***' if row['pValue'] < 0.001 else ('**' if row['pValue'] < 0.01 else
          ('*' if row['pValue'] < 0.05 else ''))
    print(f"  {row['Feature']:<30} {row['Coef']:>10.2f} {row['tStat']:>8.2f}"
          f" {row['pValue']:>9.4f} {sig}")


# ════════════════════════════════════════════════════════════
# ШАГ 3 — ПОШАГОВЫЙ ОТБОР ПО AIC (forward stepwise, числовые)
# ════════════════════════════════════════════════════════════
print("\n[Шаг 3] Пошаговый отбор признаков по AIC (forward stepwise)...")
print("  (по числовым признакам — стандартная практика для групп категорий)")


def forward_aic(y_tr, X_cand):
    selected, remaining = [], list(X_cand.columns)
    best_aic = np.inf
    while remaining:
        trial_aic = {}
        for feat in remaining:
            cols = selected + [feat]
            aic = sm.OLS(y_tr, sm.add_constant(X_cand[cols])).fit().aic
            trial_aic[feat] = aic
        best_feat = min(trial_aic, key=trial_aic.get)
        if trial_aic[best_feat] < best_aic:
            best_aic = trial_aic[best_feat]
            selected.append(best_feat)
            remaining.remove(best_feat)
        else:
            break
    return selected


selected_feats = forward_aic(y_train_r.astype(float), X_train_num.astype(float))
print(f"\n  Отобрано: {len(selected_feats)} из {X_train_num.shape[1]} числовых признаков")
print(f"  Признаки: {selected_feats}")

X_step_train_sm = sm.add_constant(X_train_num[selected_feats].astype(float))
X_step_test_sm  = sm.add_constant(X_test_num[selected_feats].astype(float))
step_model = sm.OLS(y_train_r.astype(float), X_step_train_sm).fit()

with open(OUTPUT_DIR / 'ols_stepwise_summary.txt', 'w', encoding='utf-8') as f:
    f.write(str(step_model.summary()))
print(step_model.summary())

y_pred_step = step_model.predict(X_step_test_sm)
rmse_step = np.sqrt(mean_squared_error(y_test_r, y_pred_step))
r2_step   = r2_score(y_test_r, y_pred_step)
mae_step  = mean_absolute_error(y_test_r, y_pred_step)
print(f"  Тест: RMSE={rmse_step:.2f}  R²={r2_step:.4f}  MAE={mae_step:.2f}")
print(f"  AIC пошаговой модели: {step_model.aic:.1f}")

step_coef = pd.DataFrame({
    'Feature': step_model.params.index[1:],
    'tStat':   step_model.tvalues.values[1:],
}).sort_values('tStat', key=abs, ascending=True)

fig, ax = plt.subplots(figsize=(9, 5))
colors_s = ['#4CAF50' if t > 0 else '#F44336' for t in step_coef['tStat']]
ax.barh(step_coef['Feature'], step_coef['tStat'], color=colors_s, edgecolor='white', height=0.65)
ax.axvline(0,  color='black', linewidth=0.8)
ax.axvline(2,  color='gray', linestyle='--', linewidth=1, label='t=±2 (значимо)')
ax.axvline(-2, color='gray', linestyle='--', linewidth=1)
ax.set_xlabel('t-статистика')
ax.set_title(f'Шаг 3: Пошаговая AIC-модель ({len(selected_feats)} признаков)')
ax.legend()
plt.tight_layout()
savefig('step3_stepwise_aic.png')


# ════════════════════════════════════════════════════════════
# ШАГ 4 — k-КРАТНАЯ КРОСС-ВАЛИДАЦИЯ (5-fold)
# ════════════════════════════════════════════════════════════
print("\n[Шаг 4] 5-кратная кросс-валидация (пошаговая модель)...")

X_step_all = X_num_df[selected_feats].astype(float)
step_sk    = LinearRegression()
kf         = KFold(n_splits=5, shuffle=True, random_state=42)

cv_r2   = cross_val_score(step_sk, X_step_all, y.astype(float), cv=kf, scoring='r2')
cv_rmse = np.sqrt(-cross_val_score(step_sk, X_step_all, y.astype(float), cv=kf,
                                    scoring='neg_mean_squared_error'))
cv_mae  = -cross_val_score(step_sk, X_step_all, y.astype(float), cv=kf,
                            scoring='neg_mean_absolute_error')

print(f"  R²:   {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
print(f"  RMSE: {cv_rmse.mean():.2f} ± {cv_rmse.std():.2f}")
print(f"  MAE:  {cv_mae.mean():.2f} ± {cv_mae.std():.2f}")

labels = [f'Фолд {i+1}' for i in range(5)]
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Шаг 4: 5-кратная кросс-валидация', fontsize=13, fontweight='bold')

b1 = axes[0].bar(labels, cv_r2, color='#2196F3', edgecolor='white', alpha=0.85)
axes[0].axhline(cv_r2.mean(), color='red', linestyle='--', linewidth=2,
                label=f'Среднее R² = {cv_r2.mean():.4f}')
axes[0].set_title('R² по фолдам')
axes[0].set_ylim(0, 1.05)
axes[0].legend()
for bar, v in zip(b1, cv_r2):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{v:.3f}', ha='center', fontsize=9)

b2 = axes[1].bar(labels, cv_rmse, color='#FF9800', edgecolor='white', alpha=0.85)
axes[1].axhline(cv_rmse.mean(), color='red', linestyle='--', linewidth=2,
                label=f'Среднее RMSE = {cv_rmse.mean():.2f}')
axes[1].set_title('RMSE по фолдам')
axes[1].legend()
for bar, v in zip(b2, cv_rmse):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                 f'{v:.2f}', ha='center', fontsize=9)

plt.tight_layout()
savefig('step4_cross_validation.png')


# ════════════════════════════════════════════════════════════
# ШАГ 5 — ДИАГНОСТИКА РЕГРЕССИИ
# ════════════════════════════════════════════════════════════
print("\n[Шаг 5] Диагностика регрессии (пошаговая OLS)...")

resid_train  = step_model.resid
fitted_train = step_model.fittedvalues
influence    = step_model.get_influence()
cooks_d      = influence.cooks_distance[0]

fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle('Шаг 5: Диагностика регрессии', fontsize=13, fontweight='bold')

# Q-Q график нормальности остатков
sm.qqplot(resid_train, line='45', ax=axes[0, 0],
          markerfacecolor='#2196F3', alpha=0.4, markersize=4)
axes[0, 0].set_title('Q-Q график (нормальность остатков)')

# Остатки vs предсказанные (гетероскедастичность)
axes[0, 1].scatter(fitted_train, resid_train, alpha=0.4, color='#4CAF50', s=14)
axes[0, 1].axhline(0, color='red', linestyle='--', linewidth=2)
axes[0, 1].set_xlabel('Предсказанные значения')
axes[0, 1].set_ylabel('Остатки')
axes[0, 1].set_title('Остатки vs Предсказанные (гетероскедастичность)')

# |Остатки| vs предсказанные
axes[1, 0].scatter(fitted_train, np.abs(resid_train), alpha=0.4, color='#9C27B0', s=14)
axes[1, 0].set_xlabel('Предсказанные значения')
axes[1, 0].set_ylabel('|Остатки|')
axes[1, 0].set_title('|Остатки| vs Предсказанные')

# Расстояние Кука
thresh_c  = 4 / len(resid_train)
colors_c  = ['#F44336' if d > thresh_c else '#607D8B' for d in cooks_d]
axes[1, 1].scatter(range(len(cooks_d)), cooks_d, color=colors_c, s=10, alpha=0.75)
axes[1, 1].axhline(thresh_c, color='red', linestyle='--', linewidth=2,
                    label=f'Порог = {thresh_c:.4f}')
axes[1, 1].set_xlabel('Индекс студента')
axes[1, 1].set_ylabel('Расстояние Кука')
axes[1, 1].set_title('Расстояние Кука (влиятельные студенты)')
axes[1, 1].legend()

plt.tight_layout()
savefig('step5_diagnostics.png')

n_influential = int((cooks_d > thresh_c).sum())
jb_stat, jb_pval = scipy_stats.jarque_bera(resid_train)
dw_stat = sm.stats.stattools.durbin_watson(resid_train)

print(f"  Влиятельных студентов (Cook's D > {thresh_c:.4f}): {n_influential}")
print(f"  Тест Жарка-Бера p-value:  {jb_pval:.4f}  (< 0.05 → ненормальные остатки)")
print(f"  Дарбин-Уотсон:            {dw_stat:.4f}  (≈ 2 → нет автокорреляции)")


# ════════════════════════════════════════════════════════════
# ШАГ 6 — ПОЛИНОМИАЛЬНАЯ РЕГРЕССИЯ (calc_mean + calc_mean²)
# ════════════════════════════════════════════════════════════
print("\n[Шаг 6] Полиномиальная регрессия (calc_mean + calc_mean²)...")

cm_range = np.linspace(X_num_df['calc_mean'].min(), X_num_df['calc_mean'].max(), 300)
coef1 = np.polyfit(X_num_df['calc_mean'], y, 1)
coef2 = np.polyfit(X_num_df['calc_mean'], y, 2)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Шаг 6: Полиномиальная регрессия', fontsize=13, fontweight='bold')

axes[0].scatter(X_num_df['calc_mean'], y, alpha=0.3, color='#607D8B', s=12)
axes[0].plot(cm_range, np.polyval(coef1, cm_range), 'b-', linewidth=2,
             label='Линейная (степень 1)')
axes[0].plot(cm_range, np.polyval(coef2, cm_range), 'r-', linewidth=2,
             label='Полиномиальная (степень 2)')
axes[0].set_xlabel('calc_mean')
axes[0].set_ylabel('ОРТ')
axes[0].set_title('calc_mean: линейная vs полиномиальная')
axes[0].legend()

# Полная модель с добавлением calc_mean²
X_train_poly = X_train_num.copy()
X_train_poly['calc_mean_sq'] = X_train_poly['calc_mean'] ** 2
X_test_poly  = X_test_num.copy()
X_test_poly['calc_mean_sq']  = X_test_poly['calc_mean'] ** 2

poly_sk      = LinearRegression().fit(X_train_poly, y_train_r)
y_pred_poly  = poly_sk.predict(X_test_poly)
rmse_poly    = np.sqrt(mean_squared_error(y_test_r, y_pred_poly))
r2_poly      = r2_score(y_test_r, y_pred_poly)
mae_poly     = mean_absolute_error(y_test_r, y_pred_poly)
print(f"  Полиномиальная LR: RMSE={rmse_poly:.2f}  R²={r2_poly:.4f}  MAE={mae_poly:.2f}")

# Частичные остатки для plot
mlr_poly_sm = sm.OLS(
    y_train_r.astype(float),
    sm.add_constant(X_train_poly.astype(float))
).fit()
partial_res = (mlr_poly_sm.resid
               + mlr_poly_sm.params.get('calc_mean', 0) * X_train_poly['calc_mean'].values)

x_sorted = np.sort(X_train_poly['calc_mean'].values)
axes[1].scatter(X_train_poly['calc_mean'], partial_res, alpha=0.3, color='#2196F3', s=12)
axes[1].plot(x_sorted,
             mlr_poly_sm.params.get('calc_mean', 0) * x_sorted
             + mlr_poly_sm.params.get('calc_mean_sq', 0) * x_sorted ** 2,
             'r-', linewidth=2, label='Полиномиальный фит')
axes[1].set_xlabel('calc_mean')
axes[1].set_ylabel('Частичные остатки')
axes[1].set_title('График частичных остатков (calc_mean)')
axes[1].legend()

plt.tight_layout()
savefig('step6_polynomial.png')


# ════════════════════════════════════════════════════════════
# ШАГ 7 — ИНТЕРВАЛ ПРОГНОЗА (bootstrap 95%)
# ════════════════════════════════════════════════════════════
print("\n[Шаг 7] Bootstrap интервал прогноза (95%)...")

# Обучаем пошаговую sklearn-модель и сохраняем остатки тренировочного набора
step_sk_fit  = LinearRegression().fit(X_train_num[selected_feats], y_train_r)
train_resids = y_train_r.values - step_sk_fit.predict(X_train_num[selected_feats])

# Пример прогноза с интервалом (первый студент из тест-выборки)
example = X_test_num[selected_feats].iloc[[0]]
pred_point = float(step_sk_fit.predict(example)[0])

rng   = np.random.default_rng(42)
boots = rng.choice(train_resids, size=5000, replace=True)
pi_lo = float(pred_point + np.percentile(boots, 2.5))
pi_hi = float(pred_point + np.percentile(boots, 97.5))
actual = float(y_test_r.iloc[0])

print(f"\n  Пример (студент №1 из тестовой выборки):")
print(f"    Точечный прогноз:  {pred_point:.1f} баллов")
print(f"    95% PI:            [{pi_lo:.1f} — {pi_hi:.1f}] баллов")
print(f"    Фактический ОРТ:   {actual:.1f} баллов")

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(train_resids, bins=30, color='#2196F3', edgecolor='white', alpha=0.85, density=True)
xn = np.linspace(train_resids.min(), train_resids.max(), 300)
ax.plot(xn, scipy_stats.norm.pdf(xn, train_resids.mean(), train_resids.std()),
        'r-', linewidth=2, label='Нормальное распределение')
ax.axvline(np.percentile(train_resids, 2.5),  color='orange', linestyle='--',
           linewidth=2, label='2.5% / 97.5% квантиль')
ax.axvline(np.percentile(train_resids, 97.5), color='orange', linestyle='--', linewidth=2)
ax.set_xlabel('Остатки (баллы ОРТ)')
ax.set_ylabel('Плотность')
ax.set_title('Шаг 7: Распределение остатков (основа bootstrap PI)')
ax.legend()
plt.tight_layout()
savefig('step7_prediction_interval.png')

np.save(_BASE / 'outputs' / 'train_residuals_linear.npy', train_resids)
print("  -> сохранено: outputs/train_residuals_linear.npy")


# ════════════════════════════════════════════════════════════
# ШАГ 8 — СРАВНЕНИЕ ВСЕХ ЛИНЕЙНЫХ МОДЕЛЕЙ
# ════════════════════════════════════════════════════════════
print("\n[Шаг 8] Сравнение всех линейных моделей...")

model_names = [
    'Простая ЛР\n(calc_mean)',
    'Множественная ЛР\n(все признаки)',
    'Пошаговая ЛР\n(AIC-отбор)',
    'Полиномиальная ЛР\n(+calc_mean²)',
]
rmses  = [rmse_slr, rmse_mlr, rmse_step, rmse_poly]
r2s    = [r2_slr,   r2_mlr,   r2_step,   r2_poly]
maes   = [mae_slr,  mae_mlr,  mae_step,  mae_poly]
colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']

print(f"\n  {'Модель':<35} {'RMSE':>7} {'R²':>7} {'MAE':>7}")
print(f"  {'-'*58}")
for name, r, r2, m in zip(model_names, rmses, r2s, maes):
    label = name.replace('\n', ' ')
    print(f"  {label:<35} {r:>7.2f} {r2:>7.4f} {m:>7.2f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Шаг 8: Сравнение моделей (Глава 4)', fontsize=13, fontweight='bold')

bars1 = axes[0].bar(model_names, rmses, color=colors, edgecolor='white', alpha=0.85)
axes[0].set_ylabel('RMSE (баллы ОРТ)')
axes[0].set_title('RMSE — меньше лучше')
for bar, v in zip(bars1, rmses):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                 f'{v:.2f}', ha='center', fontsize=9, fontweight='bold')

bars2 = axes[1].bar(model_names, r2s, color=colors, edgecolor='white', alpha=0.85)
axes[1].set_ylabel('R²')
axes[1].set_title('R² — больше лучше')
axes[1].set_ylim(0, 1.1)
for bar, v in zip(bars2, r2s):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{v:.4f}', ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
savefig('step8_model_comparison.png')


# ════════════════════════════════════════════════════════════
# ИТОГОВАЯ СВОДКА
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("  ИТОГОВАЯ СВОДКА — ГЛАВА 4")
print("=" * 62)
print(f"  Данные:              {len(X_all)} студентов, {X_all.shape[1]} признаков")
print(f"  Тестовая выборка:    20% ({len(X_test_all)} студентов)")
print()
print(f"  Простая ЛР:          RMSE={rmse_slr:.2f}  R²={r2_slr:.4f}  MAE={mae_slr:.2f}")
print(f"  Множественная ЛР:    RMSE={rmse_mlr:.2f}  R²={r2_mlr:.4f}  MAE={mae_mlr:.2f}")
print(f"  Пошаговая AIC:       RMSE={rmse_step:.2f}  R²={r2_step:.4f}  MAE={mae_step:.2f}")
print(f"  Полиномиальная ЛР:   RMSE={rmse_poly:.2f}  R²={r2_poly:.4f}  MAE={mae_poly:.2f}")
print()
print(f"  5-fold CV (пошаговая):  R²={cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
print(f"                          RMSE={cv_rmse.mean():.2f} ± {cv_rmse.std():.2f}")
print(f"                          MAE={cv_mae.mean():.2f} ± {cv_mae.std():.2f}")
print()
print(f"  Диагностика (пошаговая OLS):")
print(f"    Влиятельных студентов: {n_influential}")
print(f"    Жарка-Бера p-value:    {jb_pval:.4f}")
print(f"    Дарбин-Уотсон:         {dw_stat:.4f}")
print()
print(f"  Файлы:  outputs/chapter4/   (графики + OLS сводки)")
print(f"          outputs/train_residuals_linear.npy  (остатки линейной модели, глава 4)")
print("=" * 62)
