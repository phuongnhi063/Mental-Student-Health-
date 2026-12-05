# -*- coding: utf-8 -*-
"""Chạy end-to-end: làm sạch → huấn luyện → kiểm tra tái lập → dự đoán mẫu.

Ví dụ::

    python src/run_all.py                 # kiểm tra tái lập nhanh (E0) + dự đoán mẫu
    python src/run_all.py --full          # chạy toàn bộ thí nghiệm (tương đương train.py --experiments all)
    python src/run_all.py --no-train      # chỉ dự đoán mẫu, không huấn luyện

Các bước:

1. ``preprocessing``: đọc + làm sạch (không sửa file gốc), kiểm tra hash SHA-256.
2. ``train.py``: chạy thí nghiệm (mặc định E0) và ghi lại metrics.
3. **Kiểm tra tái lập**: chạy lại E0 lần hai và so sánh bit-for-bit với CSV.
4. ``inference``: dự đoán một hồ sơ mẫu kèm miễn trừ trách nhiệm.

Exit code khác 0 nếu bất kỳ bước kiểm tra nào thất bại.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

_SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = _SRC_DIR.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import N_SPLITS, SEED, TABLES_DIR  # noqa: E402
from preprocessing import RAW_PATH  # noqa: E402
from evaluation import compute_fold_metrics, get_scores  # noqa: E402
from inference import (  # noqa: E402
    format_prediction,
    load_clean_dataframe,
    predict_single,
    train_full_model,
)
from pipelines import get_models  # noqa: E402


def _sha256(path: Path) -> str:
    """Băm SHA-256 của file (dùng để chứng minh file gốc không bị sửa)."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def step_preprocessing() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Bước 1: đọc + làm sạch, xác nhận file gốc không đổi."""
    print("\n" + "=" * 72)
    print("BƯỚC 1 — TIỀN XỬ LÝ")
    print("=" * 72)

    hash_before = _sha256(RAW_PATH)
    cleaned, X, y = load_clean_dataframe()
    hash_after = _sha256(RAW_PATH)

    print(f"  File gốc        : {RAW_PATH.name}")
    print(f"  SHA-256 trước   : {hash_before}")
    print(f"  SHA-256 sau     : {hash_after}")
    print(f"  File gốc nguyên vẹn: {hash_before == hash_after}")
    print(f"  Shape đã làm sạch  : {cleaned.shape}")
    print(f"  Số giá trị thiếu   : {int(cleaned.isnull().sum().sum())} (giữ nguyên cho Pipeline)")
    print(f"  X shape / y        : {X.shape} / {y.shape}")
    print(f"  Phân bố nhãn       : {y.value_counts().to_dict()}")

    if hash_before != hash_after:
        raise RuntimeError("File gốc đã bị thay đổi — dừng.")
    if list(X.columns) != [
        "Choose your gender", "Age", "What is your course?",
        "Your current year of Study", "What is your CGPA?", "Marital status",
    ]:
        raise RuntimeError(f"X không khớp 6 feature quy định: {list(X.columns)}")
    return cleaned, X, y


def step_train(full: bool) -> None:
    """Bước 2: gọi train.py qua CLI."""
    print("\n" + "=" * 72)
    print("BƯỚC 2 — HUẤN LUYỆN")
    print("=" * 72)
    cmd = [sys.executable, str(_SRC_DIR / "train.py"),
           "--experiments", "all" if full else "e0"]
    print("  $ " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(REPO_ROOT), text=True)
    if result.returncode != 0:
        raise RuntimeError(f"train.py thất bại (exit={result.returncode})")


def step_verify_reproducible(X: pd.DataFrame, y: pd.Series) -> bool:
    """Bước 3: chạy lại E0 và so sánh với metrics_per_fold.csv."""
    print("\n" + "=" * 72)
    print("BƯỚC 3 — KIỂM TRA TÁI LẬP (E0)")
    print("=" * 72)

    path = TABLES_DIR / "metrics_per_fold.csv"
    if not path.exists():
        print("  [BỎ QUA] Chưa có metrics_per_fold.csv")
        return True

    saved = pd.read_csv(path, encoding="utf-8")
    saved = saved[saved["experiment"] == "E0_main"].reset_index(drop=True)
    if saved.empty:
        print("  [BỎ QUA] Không có dòng E0_main")
        return True

    Xr, yr = X.reset_index(drop=True), y.reset_index(drop=True)
    folds = list(
        StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(Xr, yr)
    )

    rows = []
    for name, pipe0 in get_models().items():
        for fold_idx, (tr, te) in enumerate(folds):
            pipe = clone(pipe0)
            pipe.fit(Xr.iloc[tr], yr.iloc[tr])
            y_pred = pipe.predict(Xr.iloc[te])
            y_score = get_scores(pipe, Xr.iloc[te])
            metrics = compute_fold_metrics(yr.iloc[te].to_numpy(), y_pred, y_score)
            metrics.update({"model": name, "fold": fold_idx})
            rows.append(metrics)
    rerun = pd.DataFrame(rows)

    merged = saved.merge(rerun, on=["model", "fold"], suffixes=("_csv", "_new"))
    ok = True
    for col in ["accuracy", "precision_yes", "recall_yes", "f1_yes", "roc_auc", "pr_auc"]:
        diff = float(np.abs(merged[f"{col}_csv"] - merged[f"{col}_new"]).max())
        status = "OK" if diff < 1e-9 else "LỆCH"
        ok &= diff < 1e-9
        print(f"  {col:14s} max|diff| = {diff:.3e}  [{status}]")
    print(f"  So sánh {len(merged)} dòng (model × fold) → {'TÁI LẬP THÀNH CÔNG' if ok else 'KHÔNG TÁI LẬP'}")
    return ok


def step_inference() -> None:
    """Bước 4: dự đoán một hồ sơ mẫu kèm miễn trừ trách nhiệm."""
    print("\n" + "=" * 72)
    print("BƯỚC 4 — DỰ ĐOÁN MẪU (DEMO)")
    print("=" * 72)

    _, X, y = load_clean_dataframe()
    pipeline = train_full_model("LogisticRegression", X, y)
    sample = {
        "Choose your gender": "Female",
        "Age": 21,
        "What is your course?": "Engineering",
        "Your current year of Study": "year 3",
        "What is your CGPA?": "3.00 - 3.49",
        "Marital status": "No",
    }
    result = predict_single(pipeline, sample, threshold=0.5)
    print(format_prediction(result, sample))


def main() -> int:
    """Điểm vào end-to-end."""
    parser = argparse.ArgumentParser(description="Chạy end-to-end pipeline đồ án.")
    parser.add_argument("--full", action="store_true",
                        help="Chạy toàn bộ thí nghiệm (mặc định chỉ E0).")
    parser.add_argument("--no-train", action="store_true",
                        help="Bỏ qua bước huấn luyện.")
    parser.add_argument("--no-inference", action="store_true",
                        help="Bỏ qua bước dự đoán mẫu.")
    args = parser.parse_args()

    t0 = time.time()
    cleaned, X, y = step_preprocessing()

    if not args.no_train:
        step_train(full=args.full)

    reproducible = step_verify_reproducible(X, y)

    if not args.no_inference:
        step_inference()

    print("\n" + "=" * 72)
    print(f"HOÀN TẤT trong {time.time() - t0:.1f}s — "
          f"tái lập: {'PASS' if reproducible else 'FAIL'}")
    print("=" * 72)
    return 0 if reproducible else 1


if __name__ == "__main__":
    sys.exit(main())
