# Mental Student Health — Dự đoán Trầm cảm Tự khai báo của Sinh viên

> **Đề tài:** Research Track — Trí tuệ Nhân tạo  
> **Bộ dữ liệu:** Student Mental Health (Kaggle, n=101)  
> **Mục tiêu:** Dự đoán tình trạng trầm cảm tự khai báo bằng Machine Learning cổ điển.

---

## Cấu trúc Repo

```
data/
├── raw/Student Mental health.csv        # Dữ liệu gốc (chỉ đọc)
└── processed/student_mental_health_cleaned.csv
src/
├── preprocessing.py    # TV1 — làm sạch dữ liệu (KHÔNG SỬA)
├── stats_analysis.py   # TV1 — Table 1, Fisher/Monte Carlo, Cramér's V
├── report_figures.py   # TV1 — hình bổ sung cho báo cáo (dpi=300)
├── inference.py        # TV1 — hàm dự đoán mẫu + miễn trừ trách nhiệm
├── run_all.py          # TV1 — chạy end-to-end + kiểm tra tái lập
├── config.py           # TV3 — hằng số, đường dẫn, tên mô hình
├── pipelines.py        # TV3 — preprocessor và pipeline các mô hình
├── evaluation.py       # TV3 — metric, hình, helper error analysis
└── train.py            # TV3 — huấn luyện, CLI
notebooks/
├── 01_data_inspection.ipynb    # TV1
├── 02_eda.ipynb                # TV1
├── 03_pipeline_leakage_check.ipynb   # TV3 — kiểm tra chống rò rỉ
├── 04_model_comparison.ipynb         # TV3 — bảng và hình so sánh
├── 05_error_analysis.ipynb           # TV3 — phân tích sai số
└── 06_statistical_analysis.ipynb     # TV1 — thống kê bổ sung & hình minh họa
results/
├── figures/  # 14 hình EDA + thống kê (TV1)
├── tables/   # Bảng thống kê EDA (TV1)
└── ml/
    ├── tables/   # CSV kết quả (do train.py sinh ra)
    └── figures/  # Hình (11 hình PNG)
report/
├── EDA.md                        # TV1 — Phân tích khám phá dữ liệu
├── literature_review_methodology.md      # TV2 — Tổng quan tài liệu & phương pháp
├── theory_and_experimental_design.md     # TV2 — Cơ sở lý thuyết & thiết kế thực nghiệm
├── experimental_results.md       # TV3 — Kết quả thực nghiệm
└── final_report.md               # Báo cáo tổng hợp (ghép 4 file trên)
tools/
└── build_final_report.py         # Sinh report/final_report.md từ 4 báo cáo thành phần
dataset_info.md                 # TV1
requirements.txt
```

---

## Phần ML & Evaluation (TV3)

### Cài đặt

```bash
pip install -r requirements.txt
```

Yêu cầu: Python ≥ 3.10, scikit-learn ≥ 1.9.1 (dùng `sparse_output`, `min_frequency`).  
Trên Windows: `set PYTHONUTF8=1` trước khi chạy.

### Chạy thí nghiệm

```bash
# Từ thư mục gốc repo:

# Chỉ chạy kết quả chính (E0)
python src/train.py --experiments e0

# Chạy tất cả thí nghiệm (E0, E1, E2, S1a, S1b, S2, S3, S4, S5, S6)
python src/train.py --experiments all

# Chạy từng nhóm tùy chọn
python src/train.py --experiments e0 e1 s1 s2
```

| Mã | Thí nghiệm | Mô tả |
|----|-----------|-------|
| `e0` | E0_main | **Kết quả chính** — 5-fold CV, siêu tham số cố định |
| `e1` | E1_nested | Nested CV — tuning không rò rỉ |
| `e2` | E2_repeated | Repeated CV (5×10) — đo độ dao động |
| `s1` | S1a + S1b | Phân tích độ nhạy cho cột Course |
| `s2` | S2_class_weight_balanced | class_weight='balanced' |
| `s3` | S3_plus_anxiety_panic | +Anxiety +Panic (phụ, khác khung chính) |
| `s4` | S4_ordinal_year_cgpa | `OrdinalEncoder` cho Year/CGPA thay one-hot |
| `s5` | S5_course_normalized | Course chuẩn hóa theo từ điển có kiểm chứng |
| `s6` | S6_threshold_tuning | Ngưỡng chọn trên inner-CV (F2, Recall≥0.70/0.80) |

### Chạy end-to-end (TV1)

```bash
python src/run_all.py          # tiền xử lý → E0 → kiểm tra tái lập → dự đoán mẫu
python src/run_all.py --full   # chạy toàn bộ thí nghiệm
python src/inference.py        # chỉ demo dự đoán một hồ sơ
```

`run_all.py` xác nhận file gốc không bị sửa (SHA-256), so sánh lại E0 với CSV đã lưu
(bit-for-bit) và in kết quả dự đoán mẫu kèm cảnh báo miễn trừ trách nhiệm học thuật.

### Thứ tự chạy đầy đủ

```bash
# 1. Chạy tất cả thí nghiệm
python src/train.py --experiments all

# 2. Kiểm tra dữ liệu nguyên trạng (không sửa file gốc)
python -m nbconvert --to notebook --execute --inplace notebooks/01_data_inspection.ipynb

# 3. Phân tích khám phá dữ liệu (EDA) — sinh results/figures/ và results/tables/
python -m nbconvert --to notebook --execute --inplace notebooks/02_eda.ipynb

# 4. Kiểm tra chống rò rỉ (C1–C10)
python -m nbconvert --to notebook --execute --inplace notebooks/03_pipeline_leakage_check.ipynb

# 5. Sinh hình và bảng so sánh
python -m nbconvert --to notebook --execute --inplace notebooks/04_model_comparison.ipynb

# 6. Phân tích sai số
python -m nbconvert --to notebook --execute --inplace notebooks/05_error_analysis.ipynb

# 7. Thống kê bổ sung (Table 1, Fisher, Cramér's V) + hình minh họa
python -m nbconvert --to notebook --execute --inplace notebooks/06_statistical_analysis.ipynb
```

> Thứ tự có ý nghĩa phụ thuộc: notebook `04`–`06` đọc CSV do `train.py` sinh ra ở bước 1;
> notebook `06` dùng lại hình/bảng của `02` và `04`.

### Kết quả nằm ở đâu

| File | Nội dung |
|------|---------|
| `results/ml/tables/metrics_per_fold.csv` | Metric mỗi mô hình × mỗi fold × mỗi thí nghiệm |
| `results/ml/tables/metrics_summary.csv` | Mean ± std tổng hợp |
| `results/ml/tables/oof_predictions.csv` | Dự đoán out-of-fold |
| `results/ml/tables/best_params.csv` | Tham số tốt nhất (E1) |
| `results/ml/tables/metrics_repeated.csv` | Kết quả E2 (250 dòng) |
| `results/ml/tables/paired_differences.csv` | So sánh cặp mô hình |
| `results/ml/tables/metrics_threshold_tuning.csv` | S6 — metric theo từng ngưỡng × fold |
| `results/ml/tables/metrics_threshold_summary.csv` | S6 — tổng hợp theo chiến lược ngưỡng |
| `results/ml/tables/threshold_chosen.csv` | S6 — ngưỡng chọn trên inner-CV mỗi fold |
| `results/ml/tables/threshold_curves_lr_svm.csv` | Đường cong Precision/Recall/F1/F2 theo ngưỡng |
| `results/ml/tables/run_config.json` | Cấu hình chạy, phiên bản thư viện |
| `results/ml/figures/01_*.png` … `11_*.png` | 11 hình PNG (gồm `10_decision_tree.png`, `11_threshold_curves.png`) |
| `results/figures/01_*.png` … `17_*.png` | 14 hình EDA + thống kê (TV1) |
| `report/experimental_results.md` | Báo cáo thực nghiệm đầy đủ |

Bảng thống kê TV1 (`results/tables/`): `table1_baseline_characteristics.csv`,
`association_tests.csv`, `age_normality_mwu.csv`, `cramers_v_matrix.csv`,
`crosstab_depression_treatment.csv`, `duplicate_feature_groups.csv`,
`course_normalization_log.csv`, `course_long_tail.csv`.

### Kết quả chính (E0 — 5-Fold CV)

| Mô hình | F1(Yes) mean ± std | Recall(Yes) mean | ROC-AUC mean |
|---------|-------------------|-----------------|-------------|
| Dummy | 0.000 ± 0.000 | 0.000 | 0.500 |
| LogisticRegression | **0.666 ± 0.111** | **0.543** | **0.806** |
| DecisionTree | 0.620 ± 0.117 | 0.457 | 0.760 |
| RandomForest | 0.620 ± 0.117 | 0.457 | 0.726 |
| SVM | 0.659 ± 0.120 | 0.543 | 0.776 |

*(Nguồn: `results/ml/tables/metrics_summary.csv` — không điền tay)*

> ⚠️ Nhãn là **tự khai báo**, n=101. Mô hình **không phải công cụ chẩn đoán**. Kết quả chỉ áp dụng trên bộ dữ liệu này.

### Tái lập

Seed = 42. Xóa `results/ml/` và chạy lại `python src/train.py --experiments all` → kết quả y hệt.  
Xem chi tiết cấu hình tại `results/ml/tables/run_config.json`.

---

## Phần Data & EDA (TV1)

Xem `dataset_info.md` và `report/EDA.md`.

## Phần Literature & Methodology (TV2)

- [`report/literature_review_methodology.md`](report/literature_review_methodology.md) — Tổng quan tài liệu, so sánh phương pháp, cơ sở lý thuyết các thuật toán và hệ thống thí nghiệm.
- [`report/theory_and_experimental_design.md`](report/theory_and_experimental_design.md) — Cơ sở lý thuyết, thiết kế pipeline và 10 kịch bản thực nghiệm (E0–E2, S1–S6).

## Báo cáo tổng hợp

[`report/final_report.md`](report/final_report.md) ghép 4 báo cáo thành một tài liệu duy nhất theo mạch:
Đặt vấn đề & Phạm vi → Tổng quan tài liệu → Dữ liệu & EDA → Phương pháp & Thiết kế thực nghiệm →
Kết quả & Phân tích sai số → Thảo luận RQ1–RQ4 & Hạn chế → Tài liệu tham khảo.
