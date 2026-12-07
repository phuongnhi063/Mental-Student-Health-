# Mental Student Health — Dự đoán Trầm cảm Tự khai báo của Sinh viên

> **Đề tài:** Research Track — Trí tuệ Nhân tạo (*Student Depression Self-report Prediction Using Classical Machine Learning*)  
> **Bộ dữ liệu:** [Student Mental Health (Kaggle, `shariful07`)](https://www.kaggle.com/datasets/shariful07/student-mental-health) — `n = 101` bản ghi × `11` cột  
> **Mục tiêu:** Xây dựng và đánh giá quy trình học máy có giám sát (Machine Learning cổ điển) không rò rỉ dữ liệu cho bài toán phân loại nhị phân nhãn trầm cảm tự khai báo (`Yes` / `No`).

> ⚠️ **Lưu ý phạm vi & đạo đức:** Nhãn `Do you have Depression?` là **tự khai báo** (`No`: 66 [65,35%], `Yes`: 35 [34,65%]), không phải chẩn đoán lâm sàng. Với cỡ mẫu nhỏ (`n = 101`), mô hình **không phải công cụ chẩn đoán hay sàng lọc lâm sàng**; mọi kết quả chỉ phản ánh mối liên hệ thống kê trong mẫu và không diễn giải theo nghĩa nhân quả.

---

## Thành viên Nhóm

| Mã | Họ và tên | Vai trò chính |
|---|---|---|
| **TV1** | Hoàng Phương Nhi | Dữ liệu, làm sạch, EDA, thống kê bổ sung & end-to-end runner |
| **TV2** | Ngô Khánh Linh | Khảo sát tài liệu, cơ sở lý thuyết & thiết kế phương pháp |
| **TV3** | Nguyễn Ngọc Quỳnh | Pipeline ML, cross-validation, đánh giá mô hình & phân tích sai số |

---

## Cấu trúc Repository

```text
├── data/
│   ├── raw/Student Mental health.csv              # Dữ liệu gốc (chỉ đọc, không chỉnh sửa)
│   └── processed/student_mental_health_cleaned.csv # Dữ liệu đã chuẩn hóa định dạng (giữ nguyên NaN)
├── src/
│   ├── preprocessing.py    # TV1 — làm sạch dữ liệu & kiểm tra toàn vẹn
│   ├── stats_analysis.py   # TV1 — Table 1, Fisher/Monte Carlo χ², Mann-Whitney U, Cramér's V
│   ├── report_figures.py   # TV1 — sinh các biểu đồ thống kê bổ sung (dpi=300)
│   ├── ablation_marital.py # S7 — ablation bỏ Marital status (± Course)
│   ├── inference.py        # TV1 — hàm dự đoán mẫu kèm miễn trừ trách nhiệm học thuật
│   ├── run_all.py          # TV1 — chạy end-to-end & kiểm tra tái lập
│   ├── config.py           # TV3 — hằng số, đường dẫn, cấu hình thí nghiệm
│   ├── pipelines.py        # TV3 — ColumnTransformer & Pipeline cho 5 mô hình
│   ├── evaluation.py       # TV3 — metric, biểu đồ & phân tích sai số
│   └── train.py            # TV3 — huấn luyện, cross-validation & CLI
├── notebooks/
│   ├── 01_data_inspection.ipynb          # TV1 — kiểm tra cấu trúc, kiểu dữ liệu, thiếu/trùng
│   ├── 02_eda.ipynb                      # TV1 — phân tích khám phá dữ liệu (EDA)
│   ├── 03_pipeline_leakage_check.ipynb   # TV3 — kiểm tra chống rò rỉ dữ liệu (C1–C10)
│   ├── 04_model_comparison.ipynb         # TV3 — tổng hợp bảng và hình so sánh mô hình
│   ├── 05_error_analysis.ipynb           # TV3 — phân tích sai số FN/FP & tầm quan trọng biến
│   └── 06_statistical_analysis.ipynb     # TV1 — kiểm định thống kê bổ sung & hình minh họa
├── results/
│   ├── figures/            # 14 hình PNG (EDA & thống kê dữ liệu)
│   ├── tables/             # 16 bảng CSV (Table 1, crosstab, kiểm định, Cramér's V, ...)
│   └── ml/
│       ├── figures/        # 11 hình PNG (confusion matrix, ROC/PR, CV, cây DT, threshold, ...)
│       └── tables/         # Bảng metric từng fold, mean ± std, OOF, paired diff, run_config.json
├── report/
│   ├── EDA.md                            # TV1 — báo cáo phân tích khám phá dữ liệu
│   ├── literature_review_methodology.md  # TV2 — tổng quan tài liệu & phương pháp luận
│   ├── theory_and_experimental_design.md # TV2 — cơ sở lý thuyết & thiết kế thực nghiệm
│   ├── experimental_results.md           # TV3 — báo cáo thực nghiệm, sai số & thống kê bổ sung
│   └── final_report.md                   # Báo cáo tổng hợp (sinh tự động từ 4 báo cáo trên)
├── tools/
│   └── build_final_report.py             # Ghép 4 báo cáo thành final_report.md
├── ai_log/                               # Nhật ký sử dụng AI
├── dataset_info.md         # TV1 — tài liệu mô tả bộ dữ liệu (Data Dictionary)
├── requirements.txt        # Thư viện Python cần thiết
└── LICENSE
```

---

## Cài đặt Môi trường

Yêu cầu: **Python ≥ 3.12** (do `numpy ≥ 2.5` yêu cầu Python 3.12 trở lên; `pandas ≥ 3.0` và `scikit-learn ≥ 1.9` yêu cầu ≥ 3.11), **scikit-learn ≥ 1.9.1** (sử dụng `sparse_output`, `min_frequency`).

```bash
pip install -r requirements.txt
```

Trên Windows (PowerShell/CMD), thiết lập UTF-8 trước khi chạy nếu cần:

```bash
set PYTHONUTF8=1
```

---

## Hướng dẫn Chạy & Tái lập

### 1. Chạy end-to-end nhanh

```bash
# Tiền xử lý -> chạy E0 -> kiểm tra tái lập (bit-for-bit) -> dự đoán mẫu
python src/run_all.py

# Chạy toàn bộ thí nghiệm (E0–E2, S1–S6)
python src/run_all.py --full

# Chỉ demo dự đoán một hồ sơ mẫu (kèm miễn trừ trách nhiệm)
python src/inference.py
```

`run_all.py` xác minh dữ liệu gốc `data/raw/Student Mental health.csv` không bị chỉnh sửa (SHA-256), đối chiếu lại kết quả `E0` với file CSV đã lưu và in kết quả dự đoán mẫu.

### 2. Chạy thí nghiệm ML theo nhóm (`src/train.py`)

```bash
# Chỉ chạy kết quả chính (E0)
python src/train.py --experiments e0

# Chạy tất cả thí nghiệm (E0, E1, E2, S1a, S1b, S2, S3, S4, S5, S6)
python src/train.py --experiments all

# Chạy các nhóm tùy chọn
python src/train.py --experiments e0 e1 s1 s2
```

| Mã CLI | ID thí nghiệm | Mô tả |
|---|---|---|
| `e0` | `E0_main` | **Kết quả chính** — Stratified 5-Fold CV, siêu tham số cố định |
| `e1` | `E1_nested` | Nested CV (outer=5, inner=3) — tuning siêu tham số không rò rỉ |
| `e2` | `E2_repeated` | Repeated Stratified CV (5×10 = 50 fold) — đo độ dao động |
| `s1` | `S1a_drop_course`, `S1b_course_min_freq5` | Phân tích độ nhạy cho cột `What is your course?` |
| `s2` | `S2_class_weight_balanced` | Thử `class_weight='balanced'` cho lớp thiểu số `Yes` |
| `s3` | `S3_plus_anxiety_panic` | Thí nghiệm phụ thêm `Anxiety` & `Panic attack` (khác khung chính) |
| `s4` | `S4_ordinal_year_cgpa` | `OrdinalEncoder` cho `Year of Study` và `CGPA` thay cho one-hot |
| `s5` | `S5_course_normalized` | Chuẩn hóa tên `Course` theo từ điển biến thể có kiểm chứng |
| `s6` | `S6_threshold_tuning` | Tối ưu ngưỡng quyết định trên inner-CV (F2, Recall ≥ 0,70 / 0,80) |

### 3. Thứ tự chạy đầy đủ toàn bộ Notebook & Pipeline

```bash
# 1. Kiểm tra dữ liệu & EDA
python -m nbconvert --to notebook --execute --inplace notebooks/01_data_inspection.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/02_eda.ipynb

# 2. Chạy toàn bộ thí nghiệm ML
python src/train.py --experiments all

# 3. Kiểm tra chống rò rỉ dữ liệu (C1–C10)
python -m nbconvert --to notebook --execute --inplace notebooks/03_pipeline_leakage_check.ipynb

# 4. Sinh biểu đồ so sánh & phân tích sai số
python -m nbconvert --to notebook --execute --inplace notebooks/04_model_comparison.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/05_error_analysis.ipynb

# 5. Thống kê bổ sung (Table 1, Fisher/Monte Carlo, Cramér's V) & hình cho báo cáo
python -m nbconvert --to notebook --execute --inplace notebooks/06_statistical_analysis.ipynb

# 6. Ablation S7 (bỏ Marital status / Course)
python src/ablation_marital.py

# 7. (Tuỳ chọn) Ghép lại báo cáo tổng hợp
python tools/build_final_report.py
```

---

## Kết quả Chính (E0 — Stratified 5-Fold CV)

> **Đọc kết quả này cùng phần "Phát hiện quan trọng" bên dưới:** gần như toàn bộ tín hiệu dự đoán đến từ biến `Marital status`.

| Mô hình | F1(Yes) mean ± std | Recall(Yes) mean | ROC-AUC mean |
|---|---:|---:|---:|
| `Dummy` (`most_frequent`) | 0.000 ± 0.000 | 0.000 | 0.500 |
| `LogisticRegression` | **0.666 ± 0.111** | **0.543** | **0.806** |
| `SVM` (RBF, calibrated) | 0.659 ± 0.120 | 0.543 | 0.776 |
| `DecisionTree` | 0.620 ± 0.117 | 0.457 | 0.760 |
| `RandomForest` | 0.620 ± 0.117 | 0.457 | 0.726 |

*(Nguồn: [`results/ml/tables/metrics_summary.csv`](results/ml/tables/metrics_summary.csv), seed = 42. Mọi mô hình ML đều vượt qua `Dummy` ở 5/5 fold, nhưng khác biệt giữa các mô hình ML nhỏ hơn độ lệch chuẩn giữa các fold nên chưa đủ bằng chứng để xếp hạng tuyệt đối.)*

**E0 so với E1 (Nested CV, tuning không rò rỉ)** — E1 là ước lượng ít lạc quan hơn:

| Mô hình | F1(Yes) E0 | F1(Yes) E1 | ROC-AUC E0 | ROC-AUC E1 |
|---|---:|---:|---:|---:|
| `LogisticRegression` | 0.666 | 0.626 | 0.806 | 0.817 |
| `SVM` | 0.659 | 0.628 | 0.776 | 0.780 |
| `RandomForest` | 0.620 | 0.620 | 0.726 | 0.756 |
| `DecisionTree` | 0.620 | 0.600 | 0.760 | 0.697 |

### Phát hiện quan trọng: ablation `Marital status` (S7)

Cả 16 sinh viên có `Marital status = Yes` đều khai trầm cảm (16/16). `DecisionTree` và `RandomForest` có metric giống hệt nhau ở E0 vì cả hai chỉ đoán `Yes` cho đúng 16 ca này (16 TP, 0 FP). Khi bỏ biến này, hiệu năng rơi về mức gần ngẫu nhiên:

| Kịch bản (5-fold, cùng folds với E0) | LR F1(Yes) | LR ROC-AUC |
|---|---:|---:|
| A — đủ 6 biến (≡ E0) | 0.666 | 0.806 |
| B — bỏ `Marital status` | 0.196 | 0.526 |
| C — bỏ `Marital status` + `Course` | 0.207 | 0.562 |

Vì vậy kết quả E0 **không** chứng minh được rằng 6 biến cùng dự đoán được trầm cảm; cần xác minh ý nghĩa/mã hóa của biến này với nguồn dữ liệu gốc. Chạy lại bằng `python src/ablation_marital.py` (kết quả: `results/ml/tables/ablation_marital_*.csv`; chi tiết: `report/experimental_results.md` §8.4).

---

## Danh mục Báo cáo & Kết quả Đầu ra

### Báo cáo & Tài liệu

| Tài liệu | Phụ trách | Nội dung |
|---|---|---|
| [`dataset_info.md`](dataset_info.md) | TV1 | Mô tả 11 cột, kiểu dữ liệu, thiếu/trùng và lỗi định dạng |
| [`report/EDA.md`](report/EDA.md) | TV1 | Quy trình làm sạch, phân bố biến, quan hệ đơn biến & giới hạn |
| [`report/literature_review_methodology.md`](report/literature_review_methodology.md) | TV2 | Tổng quan 5 nghiên cứu liên quan, khoảng trống & so sánh phương pháp |
| [`report/theory_and_experimental_design.md`](report/theory_and_experimental_design.md) | TV2 | Cơ sở lý thuyết thuật toán, CV phân tầng/Nested CV & thiết kế thí nghiệm |
| [`report/experimental_results.md`](report/experimental_results.md) | TV3 & TV1 | Kết quả E0–E2, S1–S7, phân tích sai số, RQ1–RQ4 & thống kê bổ sung |
| [`report/final_report.md`](report/final_report.md) | Cả nhóm | Báo cáo tổng hợp, sinh bằng `python tools/build_final_report.py` |

### Bảng & Biểu đồ Kết quả

| Vị trí | Nội dung |
|---|---|
| `results/figures/01_*.png` … `17_*.png` | 14 biểu đồ EDA & thống kê (`target`, `age`, `course`, crosstab, Cramér's V, `treatment`, `marital` breakdown) |
| `results/tables/*.csv` | 16 bảng thống kê (`table1_baseline_characteristics.csv`, `association_tests.csv`, `age_normality_mwu.csv`, `cramers_v_matrix.csv`, `crosstab_*`, `duplicate_feature_groups.csv`, `course_normalization_log.csv`, `course_long_tail.csv`) |
| `results/ml/figures/01_*.png` … `11_*.png` | 11 biểu đồ đánh giá ML (confusion matrix, ROC/PR OOF, metric theo fold, E0 vs E1, repeated CV, sensitivity, error by group, permutation importance, LR coefficients, Decision Tree, threshold curves) |
| [`results/ml/tables/metrics_per_fold.csv`](results/ml/tables/metrics_per_fold.csv) | Metric chi tiết từng mô hình × từng fold × từng thí nghiệm |
| [`results/ml/tables/metrics_summary.csv`](results/ml/tables/metrics_summary.csv) | Tổng hợp `mean ± std` của tất cả thí nghiệm |
| [`results/ml/tables/oof_predictions.csv`](results/ml/tables/oof_predictions.csv) | Dự đoán out-of-fold (OOF) |
| [`results/ml/tables/best_params.csv`](results/ml/tables/best_params.csv) | Siêu tham số tối ưu mỗi outer fold (E1) |
| [`results/ml/tables/metrics_repeated.csv`](results/ml/tables/metrics_repeated.csv) | Kết quả Repeated CV 5×10 (E2, 250 dòng) |
| [`results/ml/tables/paired_differences.csv`](results/ml/tables/paired_differences.csv) | So sánh cặp giữa các mô hình theo từng fold |
| [`results/ml/tables/metrics_threshold_summary.csv`](results/ml/tables/metrics_threshold_summary.csv) | Tổng hợp thí nghiệm tối ưu ngưỡng quyết định (S6) |
| [`results/ml/tables/run_config.json`](results/ml/tables/run_config.json) | Toàn bộ cấu hình chạy, random seed và phiên bản thư viện |

---

## Tái lập (Reproducibility)

- Random seed cố định: `42`.
- Xóa `results/ml/` và chạy lại `python src/train.py --experiments all` sẽ tái tạo lại kết quả giống hệt (xác nhận qua `src/run_all.py`).
- Chi tiết phiên bản môi trường xem tại [`results/ml/tables/run_config.json`](results/ml/tables/run_config.json).
