# -*- coding: utf-8 -*-
"""Ablation bỏ ``Marital status`` (và ``Course``) — thí nghiệm S7.

EDA §3.4 khuyến nghị bắt buộc chạy 3 kịch bản vì 16/16 sinh viên có
``Marital status = Yes`` đều khai trầm cảm:

    A_all6              : đủ 6 đặc trưng (tương đương E0)
    B_no_marital        : bỏ ``Marital status``
    C_no_marital_course : bỏ ``Marital status`` và ``What is your course?``

Script dùng lại đúng folds, pipeline và hàm đánh giá của E0 (seed = 42),
không sửa code lõi. Kết quả ghi vào ``results/ml/tables/ablation_marital_*.csv``.

Chạy:  python src/ablation_marital.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pipelines  # noqa: E402
from config import (  # noqa: E402
    CATEGORICAL_COLUMNS,
    N_REPEATS,
    N_SPLITS,
    SEED,
    TABLES_DIR,
)
from evaluation import compute_fold_metrics, get_scores  # noqa: E402
from train import load_xy, make_folds, run_cv_experiment  # noqa: E402

MARITAL = "Marital status"

SCENARIOS = {
    "A_all6": dict(drop=[], course_mode="onehot"),
    "B_no_marital": dict(drop=[MARITAL], course_mode="onehot"),
    "C_no_marital_course": dict(drop=[MARITAL], course_mode="drop"),
}


def _models_for(drop: list[str], course_mode: str):
    """Tạo dict mô hình với danh sách cột phân loại đã bỏ ``drop``."""
    original = list(pipelines.CATEGORICAL_COLUMNS)
    pipelines.CATEGORICAL_COLUMNS = [c for c in CATEGORICAL_COLUMNS if c not in drop]
    try:
        return pipelines.get_models(course_mode=course_mode)
    finally:
        pipelines.CATEGORICAL_COLUMNS = original


def _repeated_cv(models, X, y) -> pd.DataFrame:
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    rows = []
    for name, pipe in models.items():
        for i, (tr, te) in enumerate(rskf.split(X, y)):
            p = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
            m = compute_fold_metrics(y.iloc[te].values, p.predict(X.iloc[te]), get_scores(p, X.iloc[te]))
            m.update(model=name, split=i)
            rows.append(m)
    return pd.DataFrame(rows)


def main() -> None:
    X, y = load_xy()
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    folds = make_folds(X, y)

    per_fold, repeated = [], []
    for scen, cfg in SCENARIOS.items():
        print(f"\n=== {scen} ===")
        models = _models_for(cfg["drop"], cfg["course_mode"])
        Xs = X.drop(columns=cfg["drop"])
        m_df, _ = run_cv_experiment(f"S7_{scen}", models, Xs, y, folds, save=False)
        m_df["scenario"] = scen
        per_fold.append(m_df)
        r_df = _repeated_cv(models, Xs, y)
        r_df["scenario"] = scen
        repeated.append(r_df)

    pf = pd.concat(per_fold, ignore_index=True)
    rp = pd.concat(repeated, ignore_index=True)
    cols = ["accuracy", "precision_yes", "recall_yes", "f1_yes", "roc_auc", "pr_auc"]

    summ = pf.groupby(["scenario", "model"])[cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    rsumm = rp.groupby(["scenario", "model"])[cols].agg(["mean", "std"])
    rsumm.columns = [f"{a}_{b}" for a, b in rsumm.columns]

    pf.to_csv(TABLES_DIR / "ablation_marital_per_fold.csv", index=False, encoding="utf-8")
    summ.round(4).to_csv(TABLES_DIR / "ablation_marital_summary.csv", encoding="utf-8")
    rsumm.round(4).to_csv(TABLES_DIR / "ablation_marital_repeated_summary.csv", encoding="utf-8")

    show = ["f1_yes_mean", "f1_yes_std", "recall_yes_mean", "roc_auc_mean", "roc_auc_std"]
    print("\n--- 5-fold CV (cùng folds với E0) ---")
    print(summ[show].round(3).to_string())
    print(f"\n--- Repeated CV {N_SPLITS}x{N_REPEATS} ---")
    print(rsumm[show].round(3).to_string())


if __name__ == "__main__":
    main()
