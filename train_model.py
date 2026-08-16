from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (KFold, RandomizedSearchCV, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from ort_features import (SUP_PATH, UNSUP_READY_PATH, prepare_combined,
                           prepare_supervised, prepare_unsup_ready)

_DIR       = Path(__file__).parent
OUTPUT_DIR = _DIR / "outputs"
MODEL_DIR  = _DIR / "models"


def build_preprocessor(feature_df: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = [c for c in feature_df.columns if feature_df[c].dtype == object]
    numeric_cols     = [c for c in feature_df.columns if c not in categorical_cols]
    numeric_pipe     = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot",  OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe,     numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])


def evaluate_model(model, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    preds = model.predict(x_test)
    return {
        "mae":   float(mean_absolute_error(y_test, preds)),
        "rmse":  float(np.sqrt(mean_squared_error(y_test, preds))),
        "r2":    float(r2_score(y_test, preds)),
        "preds": preds,
    }


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray,
                 n_boot: int = 2000, seed: int = 42) -> dict:
    """95% bootstrap confidence intervals for MAE and R²."""
    rng = np.random.default_rng(seed)
    n   = len(y_true)
    maes, r2s = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        maes.append(mean_absolute_error(y_true[idx], y_pred[idx]))
        r2s.append(r2_score(y_true[idx], y_pred[idx]))
    return {
        "mae_ci_lo": float(np.percentile(maes, 2.5)),
        "mae_ci_hi": float(np.percentile(maes, 97.5)),
        "r2_ci_lo":  float(np.percentile(r2s,  2.5)),
        "r2_ci_hi":  float(np.percentile(r2s,  97.5)),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    # SUPERVISED-ONLY: основной эксперимент считается только на 374 студентах
    # с реальными баллами ОРТ. Псевдо-метки участвуют лишь в отдельном
    # эксперименте ниже (Table III).
    x, y, info = prepare_supervised()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    preprocessor = build_preprocessor(x_train)

    models = {
        "linear":            LinearRegression(),
        "ridge":             Ridge(alpha=1.0),
        "lasso":             Lasso(alpha=1.0, max_iter=10000),
        "elasticnet":        ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000),
        "random_forest":     RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
        "xgboost":           XGBRegressor(n_estimators=300, learning_rate=0.05,
                                          max_depth=4, subsample=0.8, random_state=42, verbosity=0),
        "lightgbm":          LGBMRegressor(n_estimators=300, random_state=42, verbose=-1),
        "catboost":          CatBoostRegressor(n_estimators=300, random_state=42, verbose=0),
    }

    results = []
    best_name, best_mae, best_model = None, float("inf"), None
    trained_pipes: dict = {}

    # Наивный базовый предиктор
    _bl = np.full(len(y_test), float(y_train.mean()))
    results.append({
        "model": "naive_baseline",
        "mae":  float(mean_absolute_error(y_test, _bl)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, _bl))),
        "r2":   float(r2_score(y_test, _bl)),
    })
    print(f"  {'naive_baseline':<22}  MAE={results[-1]['mae']:.3f}  RMSE={results[-1]['rmse']:.3f}  R²={results[-1]['r2']:.4f}")

    for name, estimator in models.items():
        model = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        model.fit(x_train, y_train)
        metrics = evaluate_model(model, x_test, y_test)
        results.append({"model": name, "mae": metrics["mae"], "rmse": metrics["rmse"], "r2": metrics["r2"]})
        trained_pipes[name] = model
        print(f"  {name:<22}  MAE={metrics['mae']:.3f}  RMSE={metrics['rmse']:.3f}  R²={metrics['r2']:.4f}")
        if metrics["mae"] < best_mae:
            best_mae, best_name, best_model = metrics["mae"], name, model

    # Ensemble: RF + GB + XGBoost
    ensemble_pipe = Pipeline([
        ("preprocess", build_preprocessor(x_train)),
        ("model", VotingRegressor(estimators=[
            ("rf",  RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
            ("gb",  GradientBoostingRegressor(random_state=42)),
            ("xgb", XGBRegressor(n_estimators=300, learning_rate=0.05,
                                 max_depth=4, subsample=0.8, random_state=42, verbosity=0)),
        ])),
    ])
    ensemble_pipe.fit(x_train, y_train)
    ens_m = evaluate_model(ensemble_pipe, x_test, y_test)
    results.append({"model": "ensemble_voting", "mae": ens_m["mae"], "rmse": ens_m["rmse"], "r2": ens_m["r2"]})
    print(f"  {'ensemble_voting':<22}  MAE={ens_m['mae']:.3f}  RMSE={ens_m['rmse']:.3f}  R²={ens_m['r2']:.4f}")
    if ens_m["mae"] < best_mae:
        best_mae, best_name, best_model = ens_m["mae"], "ensemble_voting", ensemble_pipe

    print(f"\n  Лучшая модель (до тюнинга): {best_name}  (MAE={best_mae:.3f})")
    pd.DataFrame(results).sort_values("mae").to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    if best_model is None:
        raise RuntimeError("No model trained")

    # ── 5-fold кросс-валидация ────────────────────────────────────────────────
    print(f"\n[CV] 5-fold кросс-валидация для модели: {best_name}")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    if best_name == "ensemble_voting":
        cv_pipeline = Pipeline([
            ("preprocess", build_preprocessor(x)),
            ("model", VotingRegressor(estimators=[
                ("rf",  RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
                ("gb",  GradientBoostingRegressor(random_state=42)),
                ("xgb", XGBRegressor(n_estimators=300, learning_rate=0.05,
                                     max_depth=4, subsample=0.8, random_state=42, verbosity=0)),
            ])),
        ])
    else:
        cv_pipeline = Pipeline([
            ("preprocess", build_preprocessor(x)),
            ("model", models[best_name]),
        ])
    cv_r2   = cross_val_score(cv_pipeline, x, y, cv=kf, scoring="r2")
    cv_rmse = np.sqrt(-cross_val_score(cv_pipeline, x, y, cv=kf, scoring="neg_mean_squared_error"))
    cv_mae  = -cross_val_score(cv_pipeline, x, y, cv=kf, scoring="neg_mean_absolute_error")
    print(f"  R²:   {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
    print(f"  RMSE: {cv_rmse.mean():.2f} ± {cv_rmse.std():.2f}")
    print(f"  MAE:  {cv_mae.mean():.2f} ± {cv_mae.std():.2f}")
    cv_results = {
        "model": best_name,
        "cv_r2_mean": float(cv_r2.mean()),   "cv_r2_std":   float(cv_r2.std()),
        "cv_rmse_mean": float(cv_rmse.mean()), "cv_rmse_std": float(cv_rmse.std()),
        "cv_mae_mean":  float(cv_mae.mean()),  "cv_mae_std":  float(cv_mae.std()),
    }
    (OUTPUT_DIR / "cv_results.json").write_text(json.dumps(cv_results, indent=2), encoding="utf-8")

    # ── Гиперпараметр оптимизация (RandomizedSearchCV) ───────────────────────
    param_grids = {
        "random_forest": {
            "model__n_estimators":   [200, 300, 500],
            "model__max_depth":      [None, 10, 20, 30],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf":  [1, 2, 4],
            "model__max_features":   ["sqrt", "log2", 0.5],
        },
        "xgboost": {
            "model__n_estimators":      [200, 300, 500],
            "model__learning_rate":     [0.01, 0.05, 0.1],
            "model__max_depth":         [3, 4, 5, 6],
            "model__subsample":         [0.6, 0.8, 1.0],
            "model__colsample_bytree":  [0.6, 0.8, 1.0],
        },
        "lightgbm": {
            "model__n_estimators":  [200, 300, 500],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__num_leaves":    [31, 50, 100],
            "model__subsample":     [0.6, 0.8, 1.0],
        },
        "catboost": {
            "model__iterations":    [200, 300, 500],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__depth":         [4, 6, 8],
        },
        "gradient_boosting": {
            "model__n_estimators":  [100, 200, 300],
            "model__learning_rate": [0.05, 0.1, 0.2],
            "model__max_depth":     [3, 4, 5],
        },
    }
    if best_name in param_grids:
        print(f"\n[Tuning] RandomizedSearchCV для {best_name} (20 итераций, 5-fold)...")
        tuned_pipe = Pipeline([
            ("preprocess", build_preprocessor(x_train)),
            ("model", models[best_name]),
        ])
        search = RandomizedSearchCV(
            tuned_pipe, param_grids[best_name],
            n_iter=20, cv=5, scoring="neg_mean_absolute_error",
            random_state=42, n_jobs=-1, refit=True,
        )
        search.fit(x_train, y_train)
        tuned_m = evaluate_model(search.best_estimator_, x_test, y_test)
        print(f"  Лучшие параметры: {search.best_params_}")
        print(f"  После тюнинга:   MAE={tuned_m['mae']:.3f}  RMSE={tuned_m['rmse']:.3f}  R²={tuned_m['r2']:.4f}")
        if tuned_m["mae"] < best_mae:
            best_mae   = tuned_m["mae"]
            best_model = search.best_estimator_
            best_name  = f"{best_name}_tuned"
            print(f"  → Тюнинг улучшил результат, используем тюнингованную модель")
        (OUTPUT_DIR / "tuning_results.json").write_text(
            json.dumps({"best_params": search.best_params_,
                        "mae": tuned_m["mae"], "r2": tuned_m["r2"]}, indent=2),
            encoding="utf-8"
        )
    else:
        print(f"\n[Tuning] Тюнинг для {best_name} не настроен, пропускаем.")

    # ── Сравнение псевдо-разметки (Таблица II) ───────────────────────────────
    print("\n[Pseudo-labelling] supervised vs +pseudo-labelled (Random Forest)...")
    x_sup, y_sup, _ = prepare_supervised()
    x_tr_s, x_te_s, y_tr_s, y_te_s = train_test_split(
        x_sup, y_sup, test_size=0.2, random_state=42
    )
    rf_sup_pipe = Pipeline([
        ("preprocess", build_preprocessor(x_tr_s)),
        ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
    ])
    rf_sup_pipe.fit(x_tr_s, y_tr_s)
    m_sup = evaluate_model(rf_sup_pipe, x_te_s, y_te_s)
    print(f"  Только supervised   ntrain={len(x_tr_s)}  MAE={m_sup['mae']:.3f}  R²={m_sup['r2']:.4f}")

    x_uns, _ = prepare_unsup_ready()
    pseudo_labels = pd.Series(rf_sup_pipe.predict(x_uns).clip(0, 245), name="ort")
    common_cols = [c for c in x_tr_s.columns if c in x_uns.columns]
    x_aug = pd.concat([x_tr_s[common_cols], x_uns[common_cols]], ignore_index=True)
    y_aug = pd.concat([y_tr_s.reset_index(drop=True), pseudo_labels], ignore_index=True)
    rf_aug_pipe = Pipeline([
        ("preprocess", build_preprocessor(x_aug)),
        ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
    ])
    rf_aug_pipe.fit(x_aug, y_aug)
    m_aug = evaluate_model(rf_aug_pipe, x_te_s[common_cols], y_te_s)
    print(f"  + Pseudo-labelled   ntrain={len(x_aug)}  MAE={m_aug['mae']:.3f}  R²={m_aug['r2']:.4f}")
    pd.DataFrame([
        {"training_set": "supervised_only", "ntrain": len(x_tr_s),
         "mae": m_sup["mae"], "r2": m_sup["r2"]},
        {"training_set": "pseudo_labelled",  "ntrain": len(x_aug),
         "mae": m_aug["mae"], "r2": m_aug["r2"]},
    ]).to_csv(OUTPUT_DIR / "pseudo_label_comparison.csv", index=False)
    print("  Сохранено: outputs/pseudo_label_comparison.csv")

    # ── Сохранение предсказаний и артефактов ─────────────────────────────────
    best_metrics = evaluate_model(best_model, x_test, y_test)
    pd.DataFrame({"actual": y_test.values, "predicted": best_metrics["preds"]}).to_csv(
        OUTPUT_DIR / "predictions.csv", index=False
    )

    # ── Bootstrap CI для метрик лучшей модели ────────────────────────────────
    print(f"\n[Bootstrap CI] 95% доверительные интервалы ({best_name})...")
    ci = bootstrap_ci(y_test.values, best_metrics["preds"])
    print(f"  MAE: {best_metrics['mae']:.3f}  95% CI: [{ci['mae_ci_lo']:.3f} — {ci['mae_ci_hi']:.3f}]")
    print(f"  R²:  {best_metrics['r2']:.4f}  95% CI: [{ci['r2_ci_lo']:.4f} — {ci['r2_ci_hi']:.4f}]")
    (OUTPUT_DIR / "bootstrap_ci.json").write_text(
        json.dumps({"model": best_name, "mae": best_metrics["mae"], "r2": best_metrics["r2"], **ci},
                   indent=2),
        encoding="utf-8"
    )

    joblib.dump(best_model, MODEL_DIR / "ort_model.joblib")

    train_preds  = best_model.predict(x_train)
    train_resids = y_train.values - train_preds
    np.save(OUTPUT_DIR / "train_residuals.npy", train_resids)

    sup = pd.read_excel(SUP_PATH, sheet_name="supervised")
    uns = pd.read_excel(UNSUP_READY_PATH, sheet_name="combined")
    categories = {
        col: sorted(set(
            (sup[col].dropna().astype(str).str.strip().str.lower().unique().tolist() if col in sup.columns else []) +
            (uns[col].dropna().astype(str).str.strip().str.lower().unique().tolist() if col in uns.columns else [])
        ))
        for col in ["region", "language", "gender", "school_type"]
        if col in sup.columns or col in uns.columns
    }
    (MODEL_DIR / "categories.json").write_text(
        json.dumps(categories, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (MODEL_DIR / "dataset_info.json").write_text(
        json.dumps({"feature_columns": info.feature_columns, "n_samples": info.n_samples}, indent=2),
        encoding="utf-8",
    )
    (OUTPUT_DIR / "best_model.txt").write_text(
        f"best_model={best_name}\nmae={best_mae:.3f}\n", encoding="utf-8"
    )
    summary = {"rows": int(x.shape[0]), "features": int(x.shape[1]),
               "missing_values": int(x.isna().sum().sum())}
    (OUTPUT_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  Финальная лучшая модель: {best_name}  MAE={best_mae:.3f}")


if __name__ == "__main__":
    main()
