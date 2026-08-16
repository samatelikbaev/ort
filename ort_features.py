from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

WEIGHTS: Dict[str, float] = {
    "math": 1.12,
    "analogy": 2.1,
    "reading": 1.93,
    "grammar": 1.9,
}
SUBJECTS = ["math", "analogy", "reading", "grammar"]

# Chronological mock order
SUPERVISED_MOCKS = [16, 17, 19, 20, 21]
ALL_MOCKS = [15, 16, 17, 18, 19, 20, 21, 22]

# Пути относительно расположения этого файла — работает из любой директории
_DIR = Path(__file__).parent
SUP_PATH         = str(_DIR / "supervised_dataset.xlsx")
UNSUP_READY_PATH = str(_DIR / "unsup_data_ready.xlsx")


@dataclass
class DatasetInfo:
    feature_columns: List[str]
    n_samples: int


def _add_calc(df: pd.DataFrame, mocks: List[int]) -> pd.DataFrame:
    df = df.copy()
    for m in mocks:
        cols = [f"mock{m}_{s}" for s in SUBJECTS]
        if all(c in df.columns for c in cols):
            df[f"mock{m}_calc"] = sum(df[f"mock{m}_{s}"] * w for s, w in WEIGHTS.items())
    return df


def _agg_features(df: pd.DataFrame, mocks: List[int]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for subj in SUBJECTS + ["calc"]:
        cols = [f"mock{m}_{subj}" for m in mocks if f"mock{m}_{subj}" in df.columns]
        if not cols:
            continue
        src = df[cols]
        out[f"{subj}_mean"] = src.mean(axis=1)
        out[f"{subj}_last"] = src.apply(
            lambda r: r.dropna().iloc[-1] if r.notna().any() else np.nan, axis=1
        )
        first = src.apply(
            lambda r: r.dropna().iloc[0] if r.notna().any() else np.nan, axis=1
        )
        out[f"{subj}_trend"] = out[f"{subj}_last"] - first
        out[f"{subj}_std"] = src.std(axis=1)
    return out


def _add_cats(feats: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    for col in ["region", "language", "gender", "school_type"]:
        if col in source.columns:
            feats[col] = source[col].astype(str).str.strip().str.lower()
        else:
            feats[col] = pd.Series(dtype=object, index=feats.index)  # object dtype → treated as categorical
    return feats


def prepare_supervised() -> Tuple[pd.DataFrame, pd.Series, DatasetInfo]:
    df = pd.read_excel(SUP_PATH, sheet_name="supervised")
    df = df[df["ort"].notna()].reset_index(drop=True)
    df = _add_calc(df, SUPERVISED_MOCKS)
    feats = _agg_features(df, SUPERVISED_MOCKS)
    feats = _add_cats(feats, df)
    info = DatasetInfo(feature_columns=list(feats.columns), n_samples=len(feats))
    return feats, df["ort"], info


def prepare_unsup_ready() -> Tuple[pd.DataFrame, pd.Series]:
    """Загружает unsup_data_ready.xlsx и возвращает признаки + predicted_ort как псевдо-метки."""
    df = pd.read_excel(UNSUP_READY_PATH, sheet_name="combined")
    df = df[df["predicted_ort"].notna()].reset_index(drop=True)
    available = [m for m in ALL_MOCKS if f"mock{m}_math" in df.columns]
    df = _add_calc(df, available)
    feats = _agg_features(df, available)
    feats = _add_cats(feats, df)
    return feats, df["predicted_ort"]


def prepare_combined() -> Tuple[pd.DataFrame, pd.Series, DatasetInfo]:
    """Объединяет supervised (реальный ОРТ) + unsup_ready (псевдо-метки) в один датасет."""
    x_sup, y_sup, _ = prepare_supervised()
    x_uns, y_uns    = prepare_unsup_ready()
    # Используем только признаки, присутствующие в обоих датасетах
    common_cols = [c for c in x_sup.columns if c in x_uns.columns]
    x_combined  = pd.concat([x_sup[common_cols], x_uns[common_cols]], ignore_index=True)
    y_combined  = pd.concat([y_sup.reset_index(drop=True),
                              y_uns.reset_index(drop=True)], ignore_index=True)
    info = DatasetInfo(feature_columns=common_cols, n_samples=len(x_combined))
    return x_combined, y_combined, info


def build_single_input(
    mock_scores: Dict[int, Dict[str, float]],
    region: str,
    language: str,
    gender: str,
    school_type: str = "",
) -> pd.DataFrame:
    """mock_scores: {mock_number: {math, analogy, reading, grammar}}, any subset of ALL_MOCKS."""
    mock_nums = sorted(mock_scores.keys())
    row: Dict[str, float] = {}
    for m in mock_nums:
        for s in SUBJECTS:
            row[f"mock{m}_{s}"] = float(mock_scores[m].get(s, np.nan))
    df = pd.DataFrame([row])
    df = _add_calc(df, mock_nums)
    feats = _agg_features(df, mock_nums)
    feats["region"]      = region.strip().lower()
    feats["language"]    = language.strip().lower()
    feats["gender"]      = gender.strip().lower()
    feats["school_type"] = school_type.strip().lower() if school_type else np.nan
    return feats
