from __future__ import annotations

import json
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import joblib
import numpy as np

from ort_features import ALL_MOCKS, SUBJECTS, WEIGHTS, build_single_input

MAX_SCORES = {"math": 60, "analogy": 30, "reading": 30, "grammar": 30}
SUBJ_RU    = {"math": "Математика", "analogy": "Аналогия", "reading": "Чтение", "grammar": "Грамматика"}

_DIR = Path(__file__).parent
MODEL_PATH      = _DIR / "models" / "ort_model.joblib"
CATEGORIES_PATH = _DIR / "models" / "categories.json"
BEST_MODEL_PATH = _DIR / "outputs" / "best_model.txt"
RESIDUALS_PATH  = _DIR / "outputs" / "train_residuals.npy"


def _load_mae() -> float:
    if BEST_MODEL_PATH.exists():
        for line in BEST_MODEL_PATH.read_text(encoding="utf-8").splitlines():
            if line.startswith("mae="):
                return float(line.split("=")[1])
    return 0.0


def _bootstrap_pi(prediction: float, residuals: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """95% bootstrap prediction interval используя остатки тренировочного набора."""
    rng   = np.random.default_rng(0)
    boots = rng.choice(residuals, size=5000, replace=True)
    lo = float(prediction + np.percentile(boots, alpha / 2 * 100))
    hi = float(prediction + np.percentile(boots, (1 - alpha / 2) * 100))
    return lo, hi


def formula_score(mock_scores: dict[int, dict]) -> float:
    totals = [
        sum(scores.get(s, 0) * w for s, w in WEIGHTS.items())
        for scores in mock_scores.values()
        if any(scores.values())
    ]
    return sum(totals) / len(totals) if totals else 0.0


def main() -> None:
    if not MODEL_PATH.exists():
        messagebox.showerror("Модель не найдена", "Сначала запустите train_model.py.")
        return

    model = joblib.load(MODEL_PATH)
    mae = _load_mae()
    residuals = np.load(RESIDUALS_PATH) if RESIDUALS_PATH.exists() else None
    categories = {"region": [], "language": [], "gender": []}
    if CATEGORIES_PATH.exists():
        categories.update(json.loads(CATEGORIES_PATH.read_text(encoding="utf-8")))
    # Список регионов берётся строго из categories.json, то есть из тех категорий,
    # которые модель видела при обучении (7 областей). Раньше здесь принудительно
    # добавлялся 'bishkek' — это осталось от версии, где в поле region лежали
    # города. Такое значение модель не знает: OneHotEncoder(handle_unknown=
    # 'ignore') молча кодирует его нулями, и пользователь получает прогноз
    # «регион не указан», думая, что указал Бишкек. Бишкек входит в Чуйскую
    # область — его и следует выбирать.

    root = tk.Tk()
    root.title("Предсказание ОРТ")
    root.geometry("860x720")

    canvas = tk.Canvas(root)
    scrollbar = ttk.Scrollbar(root, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)

    main_frame = ttk.Frame(canvas, padding=10)
    canvas_win = canvas.create_window((0, 0), window=main_frame, anchor="nw")

    def on_frame_configure(_):
        canvas.configure(scrollregion=canvas.bbox("all"))

    def on_canvas_configure(event):
        canvas.itemconfig(canvas_win, width=event.width)

    main_frame.bind("<Configure>", on_frame_configure)
    canvas.bind("<Configure>", on_canvas_configure)

    # Информация об ученике
    meta_frame = ttk.LabelFrame(main_frame, text="Информация об ученике", padding=10)
    meta_frame.grid(row=0, column=0, sticky="ew", pady=(0, 8))

    ttk.Label(meta_frame, text="Регион").grid(row=0, column=0, sticky="w")
    region_var = tk.StringVar()
    ttk.Combobox(meta_frame, textvariable=region_var, values=categories["region"], width=18).grid(
        row=0, column=1, sticky="ew", padx=5
    )

    ttk.Label(meta_frame, text="Язык").grid(row=0, column=2, sticky="w")
    language_var = tk.StringVar()
    ttk.Combobox(meta_frame, textvariable=language_var, values=categories["language"], width=10).grid(
        row=0, column=3, sticky="ew", padx=5
    )

    ttk.Label(meta_frame, text="Пол").grid(row=1, column=0, sticky="w", pady=(4, 0))
    gender_var = tk.StringVar()
    ttk.Combobox(meta_frame, textvariable=gender_var, values=categories["gender"], width=10).grid(
        row=1, column=1, sticky="ew", padx=5, pady=(4, 0)
    )

    ttk.Label(meta_frame, text="Тип школы").grid(row=1, column=2, sticky="w", pady=(4, 0))
    school_type_var = tk.StringVar()
    ttk.Combobox(
        meta_frame, textvariable=school_type_var,
        values=["government", "private"], width=14, state="readonly"
    ).grid(row=1, column=3, sticky="ew", padx=5, pady=(4, 0))

    for i in range(4):
        meta_frame.columnconfigure(i, weight=1)

    # Результаты пробных экзаменов
    test_frame = ttk.LabelFrame(main_frame, text="Результаты ЦООМО (оставьте пустым если не сдавали)", padding=10)
    test_frame.grid(row=1, column=0, sticky="nsew", pady=8)

    headers = ["Математика (/60)", "Аналогия (/30)", "Чтение (/30)", "Грамматика (/30)"]
    for j, h in enumerate(headers, start=1):
        ttk.Label(test_frame, text=h, font=("Segoe UI", 9, "bold")).grid(row=0, column=j, padx=8, pady=2)

    entry_vars: dict[int, dict[str, tk.StringVar]] = {}
    for i, mock_num in enumerate(ALL_MOCKS, start=1):
        ttk.Label(test_frame, text=f"ЦООМО {mock_num}").grid(row=i, column=0, sticky="w", padx=(0, 10))
        entry_vars[mock_num] = {}
        for j, subj in enumerate(SUBJECTS, start=1):
            var = tk.StringVar()
            entry_vars[mock_num][subj] = var
            ttk.Entry(test_frame, textvariable=var, width=10).grid(row=i, column=j, padx=8, pady=2)

    # Результат
    output_frame = ttk.LabelFrame(main_frame, text="Результат", padding=10)
    output_frame.grid(row=2, column=0, sticky="ew", pady=(0, 8))
    result_var = tk.StringVar(value="Введите результаты и нажмите Предсказать")
    ttk.Label(output_frame, textvariable=result_var, font=("Segoe UI", 12, "bold")).grid(
        row=0, column=0, sticky="w"
    )

    def predict() -> None:
        try:
            mock_scores: dict[int, dict[str, float]] = {}
            for mock_num, subj_vars in entry_vars.items():
                row = {}
                for subj, var in subj_vars.items():
                    val = var.get().strip()
                    if val:
                        row[subj] = float(val)
                if row:
                    mock_scores[mock_num] = row

            if not mock_scores:
                messagebox.showerror("Ошибка", "Введите результаты хотя бы одного ЦООМО.")
                return

            features = build_single_input(
                mock_scores,
                region=region_var.get().strip(),
                language=language_var.get().strip(),
                gender=gender_var.get().strip(),
                school_type=school_type_var.get().strip(),
            )
            prediction = float(model.predict(features)[0])
            prediction = max(0.0, min(245.0, prediction))
            fscore = formula_score(mock_scores)
            mocks_used = sorted(mock_scores.keys())

            if residuals is not None:
                # Bootstrap 95% интервал прогноза (Глава 4)
                lo, hi = _bootstrap_pi(prediction, residuals)
                lo = max(0.0, lo)
                hi = min(245.0, hi)
                interval_str = f"95% интервал (bootstrap):  [{lo:.0f} — {hi:.0f}]"
            else:
                # Запасной вариант: ± MAE
                lo = max(0.0, prediction - mae)
                hi = min(245.0, prediction + mae)
                interval_str = f"Примерный диапазон (±MAE): [{lo:.0f} — {hi:.0f}]"

            # Weak section analysis
            subj_pcts = {}
            for subj in SUBJECTS:
                vals = [scores[subj] for scores in mock_scores.values() if subj in scores and scores[subj] > 0]
                if vals:
                    subj_pcts[subj] = np.mean(vals) / MAX_SCORES[subj] * 100
            if subj_pcts:
                weakest = min(subj_pcts, key=subj_pcts.get)
                strongest = max(subj_pcts, key=subj_pcts.get)
                weak_str = (f"Слабая секция:  {SUBJ_RU[weakest]} ({subj_pcts[weakest]:.0f}%)"
                            f"  |  Сильная: {SUBJ_RU[strongest]} ({subj_pcts[strongest]:.0f}%)")
            else:
                weak_str = ""

            result_var.set(
                f"Предсказанный балл ОРТ:    {prediction:.1f} / 245\n"
                f"{interval_str}\n"
                f"Формульный балл (среднее): {fscore:.1f} / 245\n"
                f"Использованные ЦООМО:      {mocks_used}\n"
                + (f"{weak_str}" if weak_str else "")
            )
        except ValueError:
            messagebox.showerror("Ошибка ввода", "Пожалуйста, вводите только числа.")
        except Exception as exc:
            messagebox.showerror("Ошибка предсказания", str(exc))

    def clear() -> None:
        for subj_vars in entry_vars.values():
            for var in subj_vars.values():
                var.set("")
        result_var.set("Введите результаты и нажмите Предсказать")

    btn_frame = ttk.Frame(main_frame)
    btn_frame.grid(row=3, column=0, sticky="ew")
    ttk.Button(btn_frame, text="Предсказать", command=predict).grid(row=0, column=0, padx=5)
    ttk.Button(btn_frame, text="Очистить", command=clear).grid(row=0, column=1, padx=5)

    root.mainloop()


if __name__ == "__main__":
    main()
