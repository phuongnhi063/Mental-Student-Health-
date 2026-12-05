# -*- coding: utf-8 -*-
"""Suy luận mẫu (inference) cho mô hình dự đoán trầm cảm tự khai báo (TV1).

Mục đích: cung cấp **một hàm dự đoán duy nhất** dùng chung cho demo/báo cáo,
trả về nhãn ``Yes``/``No``, xác suất, và **cảnh báo miễn trừ trách nhiệm học
thuật** bắt buộc (đề xuất mục 4.3).

Hàm dự đoán KHÔNG tự huấn luyện lại từ đầu ở mỗi lần gọi: mô hình được fit một
lần trên toàn bộ dữ liệu bằng ``train_full_model()`` rồi truyền vào. Lưu ý quan
trọng: mô hình fit trên toàn bộ dữ liệu **chỉ dùng cho demo**, mọi ước lượng
hiệu năng phải lấy từ cross-validation (``results/ml/tables/``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from sklearn.base import clone  # noqa: E402

from config import FEATURE_COLUMNS, TARGET_COLUMN  # noqa: E402
from pipelines import get_models  # noqa: E402
from preprocessing import (  # noqa: E402
    RAW_PATH,
    clean_raw_data,
    get_feature_target_split,
)

#: Văn bản miễn trừ trách nhiệm — phải xuất hiện trong mọi kết quả dự đoán.
DISCLAIMER: str = (
    "CẢNH BÁO HỌC THUẬT: Kết quả này là đầu ra của một mô hình học máy huấn luyện "
    "trên bộ dữ liệu khảo sát tự khai báo cỡ rất nhỏ (n = 101). Đây KHÔNG phải "
    "chẩn đoán y khoa, KHÔNG phải công cụ sàng lọc lâm sàng, và KHÔNG được dùng "
    "để đưa ra bất kỳ quyết định nào về sức khỏe tâm thần của một cá nhân. "
    "Nhãn 'Depression' trong dữ liệu là câu trả lời tự khai, không phải chẩn đoán "
    "của chuyên gia. Mọi kết quả chỉ mô tả mối liên hệ thống kê trong mẫu, "
    "không phải quan hệ nhân quả."
)


def load_clean_dataframe(
    raw_path: Path | str = RAW_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Đọc, làm sạch và tách dữ liệu.

    Returns:
        (cleaned_df, X, y)
    """
    raw = pd.read_csv(raw_path, encoding="utf-8")
    cleaned = clean_raw_data(raw)
    X, y = get_feature_target_split(cleaned)
    return cleaned, X, y


def train_full_model(
    model_name: str = "LogisticRegression",
    X: pd.DataFrame | None = None,
    y: pd.Series | None = None,
):
    """Fit một pipeline trên toàn bộ dữ liệu (CHỈ dùng cho demo/inference).

    Args:
        model_name: Tên mô hình trong ``get_models()``.
        X: Đặc trưng (mặc định đọc từ file gốc).
        y: Nhãn (mặc định đọc từ file gốc).

    Returns:
        Pipeline đã fit.
    """
    if X is None or y is None:
        _, X, y = load_clean_dataframe()
    pipeline = clone(get_models()[model_name])
    pipeline.fit(X, y)
    return pipeline


def predict_single(
    fitted_pipeline,
    sample: dict,
    threshold: float = 0.5,
    model_name: str = "LogisticRegression",
) -> dict:
    """Dự đoán cho một hồ sơ sinh viên.

    Args:
        fitted_pipeline: Pipeline đã fit (từ :func:`train_full_model`).
        sample: Dict chứa đủ 6 feature (giá trị thô, chưa cần chuẩn hóa).
        threshold: Ngưỡng xác suất để gán nhãn ``Yes``.
        model_name: Tên mô hình (chỉ dùng cho phần mô tả kết quả).

    Returns:
        Dict gồm ``label`` ("Yes"/"No"), ``probability``, ``threshold``,
        ``model``, ``disclaimer``.
    """
    missing = [c for c in FEATURE_COLUMNS if c not in sample]
    if missing:
        raise ValueError(f"Thiếu feature bắt buộc: {missing}")

    row = pd.DataFrame([{c: sample[c] for c in FEATURE_COLUMNS}])

    if hasattr(fitted_pipeline, "predict_proba"):
        proba = float(fitted_pipeline.predict_proba(row)[0, 1])
    else:  # decision_function → sigmoid để về [0, 1]
        import numpy as np

        score = float(fitted_pipeline.decision_function(row)[0])
        proba = float(1 / (1 + np.exp(-score)))

    label = "Yes" if proba >= threshold else "No"
    return {
        "label": label,
        "probability": round(proba, 4),
        "threshold": threshold,
        "model": model_name,
        "disclaimer": DISCLAIMER,
    }


def format_prediction(result: dict, sample: dict | None = None) -> str:
    """Định dạng kết quả dự đoán kèm cảnh báo miễn trừ trách nhiệm."""
    lines = []
    if sample:
        lines.append("Hồ sơ đầu vào:")
        for key in FEATURE_COLUMNS:
            lines.append(f"  • {key}: {sample.get(key)}")
        lines.append("")
    lines.append(f"Mô hình            : {result['model']}")
    lines.append(f"Xác suất Depression: {result['probability']:.4f}")
    lines.append(f"Ngưỡng quyết định  : {result['threshold']}")
    lines.append(f"Nhãn dự đoán       : {result['label']}")
    lines.append("")
    lines.append(result["disclaimer"])
    return "\n".join(lines)


def main() -> None:
    """Demo: huấn luyện LR trên toàn bộ dữ liệu và dự đoán 1 hồ sơ mẫu."""
    cleaned, X, y = load_clean_dataframe()
    print(f"[inference] Dữ liệu: {cleaned.shape}, nhãn: {y.value_counts().to_dict()}")

    pipeline = train_full_model("LogisticRegression", X, y)

    sample = {
        "Choose your gender": "Female",
        "Age": 21,
        "What is your course?": "Engineering",
        "Your current year of Study": "year 3",
        "What is your CGPA?": "3.00 - 3.49",
        "Marital status": "No",
    }
    result = predict_single(pipeline, sample, threshold=0.5, model_name="LogisticRegression")
    print("\n" + "=" * 70)
    print(format_prediction(result, sample))
    print("=" * 70)


if __name__ == "__main__":
    main()
