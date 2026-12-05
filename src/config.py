# -*- coding: utf-8 -*-
"""Hằng số cấu hình cho phần ML & Evaluation (TV3).

Module này chỉ chứa hằng số — không chứa logic.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Import từ TV1 (không sửa preprocessing.py)
# ---------------------------------------------------------------------------
import sys

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from preprocessing import FEATURE_COLUMNS, TARGET_COLUMN  # noqa: E402

# ---------------------------------------------------------------------------
# Seed và tham số CV
# ---------------------------------------------------------------------------
SEED: int = 42
N_SPLITS: int = 5
INNER_SPLITS: int = 3
N_REPEATS: int = 10
POSITIVE_LABEL: int = 1

# ---------------------------------------------------------------------------
# Đường dẫn
# ---------------------------------------------------------------------------
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
RESULTS_DIR: Path = REPO_ROOT / "results" / "ml"
TABLES_DIR: Path = RESULTS_DIR / "tables"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
REPORT_PATH: Path = REPO_ROOT / "report" / "experimental_results.md"

# Tạo thư mục nếu chưa có
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Cột feature
# ---------------------------------------------------------------------------
NUMERIC_COLUMNS: list[str] = ["Age"]
CATEGORICAL_COLUMNS: list[str] = [
    c for c in FEATURE_COLUMNS if c not in NUMERIC_COLUMNS
]

# Sanity check: NUMERIC + CATEGORICAL phải bằng FEATURE_COLUMNS
assert set(NUMERIC_COLUMNS + CATEGORICAL_COLUMNS) == set(FEATURE_COLUMNS), (
    f"NUMERIC_COLUMNS + CATEGORICAL_COLUMNS không khớp FEATURE_COLUMNS.\n"
    f"FEATURE_COLUMNS: {FEATURE_COLUMNS}\n"
    f"NUMERIC_COLUMNS: {NUMERIC_COLUMNS}\n"
    f"CATEGORICAL_COLUMNS: {CATEGORICAL_COLUMNS}"
)
assert len(NUMERIC_COLUMNS) + len(CATEGORICAL_COLUMNS) == len(FEATURE_COLUMNS), (
    "Số cột không khớp (có thể có trùng lặp)"
)

# Cột Course (lấy từ FEATURE_COLUMNS, không gõ tay)
COURSE_COLUMN: str = [c for c in FEATURE_COLUMNS if "course" in c.lower()][0]
MIN_FREQUENCY_COURSE: int = 5

# ---------------------------------------------------------------------------
# Thứ tự tự nhiên (ordinal) cho Year & CGPA — dùng ở S4
# ---------------------------------------------------------------------------
YEAR_COLUMN: str = "Your current year of Study"
CGPA_COLUMN: str = "What is your CGPA?"

YEAR_ORDER: list[str] = ["year 1", "year 2", "year 3", "year 4"]
CGPA_ORDER: list[str] = [
    "0 - 1.99",
    "2.00 - 2.49",
    "2.50 - 2.99",
    "3.00 - 3.49",
    "3.50 - 4.00",
]

# ---------------------------------------------------------------------------
# Chuẩn hóa Course có kiểm chứng (S5)
# ---------------------------------------------------------------------------
# CHỈ gộp các biến thể viết hoa/thường và các lỗi viết tắt/chính tả HIỂN NHIÊN.
# KHÔNG gộp các mã ngành khác nhau (KOE, KIRKHS, KENMS, MHSC, ...) vì chưa có
# từ điển ngành chính thức để xác minh.
COURSE_NORMALIZATION_MAP: dict[str, str] = {
    # --- Biến thể viết hoa/thường của cùng một chuỗi ---
    "KIRKHS": "KIRKHS",
    "Kirkhs": "KIRKHS",
    "KOE": "KOE",
    "Koe": "KOE",
    "koe": "KOE",
    "BENL": "BENL",
    "Benl": "BENL",
    "Psychology": "Psychology",
    "psychology": "Psychology",
    "Islamic Education": "Islamic Education",
    "Islamic education": "Islamic Education",
    "Pendidikan Islam": "Pendidikan Islam",
    "Pendidikan islam": "Pendidikan Islam",
    # --- Viết tắt / chính tả hiển nhiên của cùng một ngành ---
    "Engineering": "Engineering",
    "Engine": "Engineering",   # cắt cụt của "Engineering"
    "engin": "Engineering",    # lỗi chính tả của "Engineering"
    "Laws": "Laws",
    "Law": "Laws",             # số ít của cùng ngành Luật
    # --- Sửa lỗi chính tả (không gộp nhóm, chỉ đổi tên) ---
    "Mathemathics": "Mathematics",
    "Econs": "Economics",
}

#: Giải trình cho từng nhóm gộp — dùng để sinh log chuẩn hóa.
COURSE_NORMALIZATION_REASONS: dict[str, str] = {
    "Engineering": "Gộp biến thể viết hoa/thường + viết tắt 'Engine' + lỗi chính tả 'engin'",
    "KIRKHS": "Gộp biến thể viết hoa/thường 'Kirkhs'",
    "KOE": "Gộp biến thể viết hoa/thường 'Koe', 'koe'",
    "BENL": "Gộp biến thể viết hoa/thường 'Benl'",
    "Psychology": "Gộp biến thể viết hoa/thường 'psychology'",
    "Islamic Education": "Gộp biến thể viết hoa/thường 'Islamic education'",
    "Pendidikan Islam": "Gộp biến thể viết hoa/thường 'Pendidikan islam'",
    "Laws": "Gộp 'Law' (số ít) và 'Laws' (số nhiều) — cùng ngành Luật",
    "Mathematics": "Sửa lỗi chính tả 'Mathemathics'",
    "Economics": "Sửa lỗi viết tắt 'Econs'",
}

# ---------------------------------------------------------------------------
# Threshold tuning (S6) — phục vụ RQ3
# ---------------------------------------------------------------------------
#: Chỉ số dùng để chọn ngưỡng trên inner-CV của tập train.
THRESHOLD_OBJECTIVE: str = "f2"  # tối đa F2 (ưu tiên Recall lớp Yes)
#: Lưới ngưỡng khảo sát.
THRESHOLD_GRID: list[float] = [i / 100 for i in range(5, 96, 1)]
#: Mức Recall mục tiêu cố định (báo cáo bổ sung) — None để bỏ qua.
RECALL_TARGETS: list[float] = [0.70, 0.80]

# Cột bị loại khỏi mô hình chính
EXCLUDED_COLUMNS: list[str] = [
    "Timestamp",
    "Do you have Anxiety?",
    "Do you have Panic attack?",
    "Did you seek any specialist for a treatment?",
]

# Cột thêm cho thí nghiệm phụ S3 (không bao gồm Treatment — quyết định D7)
EXTRA_COLUMNS_S3: list[str] = [
    "Do you have Anxiety?",
    "Do you have Panic attack?",
]

# ---------------------------------------------------------------------------
# Tên mô hình
# ---------------------------------------------------------------------------
MODEL_NAMES: list[str] = [
    "Dummy",
    "LogisticRegression",
    "DecisionTree",
    "RandomForest",
    "SVM",
]

# ---------------------------------------------------------------------------
# Metric
# ---------------------------------------------------------------------------
PRIMARY_METRIC: str = "f1_yes"
CO_PRIMARY_METRIC: str = "recall_yes"
METRIC_COLUMNS: list[str] = [
    "accuracy",
    "precision_yes",
    "recall_yes",
    "f1_yes",
    "roc_auc",
    "pr_auc",
]

# ---------------------------------------------------------------------------
# ID thí nghiệm
# ---------------------------------------------------------------------------
EXPERIMENT_IDS: list[str] = [
    "E0_main",
    "E1_nested",
    "E2_repeated",
    "S1a_drop_course",
    "S1b_course_min_freq5",
    "S2_class_weight_balanced",
    "S3_plus_anxiety_panic",
    "S4_ordinal_year_cgpa",
    "S5_course_normalized",
    "S6_threshold_tuning",
]
