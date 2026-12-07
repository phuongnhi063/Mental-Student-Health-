# Kết quả Thực nghiệm — Dự đoán Trầm cảm Tự khai báo của Sinh viên

> **Người thực hiện:** TV3 — ML & Evaluation  
> **Ngày tạo:** 23/11/2026  
> **Lưu ý quan trọng:** Mọi số liệu trong báo cáo này được lấy trực tiếp từ file CSV do `src/train.py` sinh ra. Không điền số từ trí nhớ hoặc ước lượng.

---

## 1. Mục tiêu và Phạm vi

Báo cáo này trình bày kết quả thực nghiệm sử dụng các thuật toán Machine Learning cổ điển để **dự đoán tình trạng trầm cảm tự khai báo** của sinh viên đại học.

> **Giới hạn bắt buộc:**
> - Nhãn dự đoán là **tự khai báo** ("Do you have Depression?"), không phải chẩn đoán lâm sàng.
> - Cỡ mẫu **n = 101** — rất nhỏ, kết quả chỉ áp dụng trên bộ dữ liệu này.
> - Mô hình **không phải công cụ chẩn đoán hoặc sàng lọc lâm sàng**.
> - Mọi nhận xét về feature sử dụng ngôn ngữ liên hệ ("có liên hệ với", "tỷ lệ cao/thấp hơn trong mẫu"), không phải nhân quả.

---

## 2. Dữ liệu và Tiền xử lý

### 2.1 Bộ dữ liệu

Tham chiếu chi tiết: `dataset_info.md` và `report/EDA.md` (TV1).

| Mục | Giá trị |
|-----|---------|
| Nguồn | Student Mental Health (Kaggle) |
| Kích thước | 101 dòng × 11 cột |
| Nhãn (`Do you have Depression?`) | No = 66 (≈ 65,35%), Yes = 35 (≈ 34,65%) |
| Giá trị thiếu | 1 ô (`Age`, dòng 43, nhãn No) |

### 2.2 Sáu đặc trưng đầu vào (mô hình chính)

| Cột | Kiểu | Ghi chú |
|-----|------|---------|
| `Choose your gender` | Phân loại | Female/Male |
| `Age` | Số | 18–24; 1 giá trị thiếu được điền median trong pipeline |
| `What is your course?` | Phân loại | 48 giá trị duy nhất; 38 giá trị chỉ xuất hiện 1 lần |
| `Your current year of Study` | Phân loại | year 1–4 (đã chuẩn hóa chữ thường) |
| `What is your CGPA?` | Phân loại | 5 khoảng (3.50–4.00 chiếm đa số) |
| `Marital status` | Phân loại | No=85, Yes=16; **toàn bộ 16 người Yes đều có nhãn Yes** |

### 2.3 Bốn cột bị loại khỏi mô hình chính

| Cột | Lý do loại |
|-----|-----------|
| `Timestamp` | Không liên quan đến trạng thái sức khỏe |
| `Do you have Anxiety?` | Có thể chồng lấn khái niệm; giữ lại cho thí nghiệm phụ S3 |
| `Do you have Panic attack?` | Như trên |
| `Did you seek any specialist for a treatment?` | Proxy mạnh của nhãn, có thể gây rò rỉ khái niệm |

### 2.4 Quy trình tiền xử lý (trong Pipeline, tránh rò rỉ)

```
X (101 × 6) → ColumnTransformer (fit CHỈ trên train fold) →
  - Cột số (Age): SimpleImputer(median) → StandardScaler (nếu cần)
  - Cột phân loại: SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore')
→ Pipeline → Classifier
```

Số cột sau one-hot thay đổi theo fold (do `Course` có nhiều hạng mục hiếm chỉ xuất hiện trong một số fold train). Xem chi tiết ở notebook 03 (C10).

### 2.5 Các biến thể tiền xử lý (thí nghiệm độ nhạy)

| Cấu hình | Mã hóa `Year`/`CGPA` | Xử lý `Course` | Thí nghiệm |
|---|---|---|---|
| Mặc định | One-hot | One-hot đầy đủ (48 cột) | E0, E1, E2, S2, S3 |
| Bỏ `Course` | One-hot | — | S1a |
| `Course` gộp hiếm | One-hot | `min_frequency=5` | S1b |
| **Ordinal** | **`OrdinalEncoder`** (`year 1<2<3<4`, 5 mức CGPA) | One-hot | **S4** |
| **Chuẩn hóa chính tả** | One-hot | Từ điển có kiểm chứng → 38 nhãn | **S5** |

Cột thứ tự cho `OrdinalEncoder` được khai báo tường minh trong [src/config.py](../src/config.py)
(`YEAR_ORDER`, `CGPA_ORDER`), không suy ra từ dữ liệu — nên không gây rò rỉ.
Từ điển chuẩn hóa `Course` (`COURSE_NORMALIZATION_MAP`) chỉ gộp biến thể viết hoa/thường và
các lỗi viết tắt hiển nhiên, mỗi mục đều có giải trình trong `COURSE_NORMALIZATION_REASONS`
và được xuất ra `results/tables/course_normalization_log.csv`.

### 2.6 Threshold tuning (S6)

Ngưỡng quyết định **không** cố định ở 0.5. Với mỗi (mô hình, outer fold), ngưỡng được chọn
trên **inner-CV 3-fold của riêng tập train** (tối đa F2 — ưu tiên Recall lớp Yes), rồi áp lên
outer test. Nhờ vậy đây là ước lượng **không rò rỉ** của chiến lược "ưu tiên Recall".
Ngoài ra báo cáo thêm hai chiến lược ngưỡng cố định theo mức Recall mục tiêu (≥ 0.70 và ≥ 0.80).

---

## 3. Thiết kế Thực nghiệm

### 3.1 Metric

- **Metric chính:** F1(Yes) — cân bằng Precision và Recall cho lớp Yes
- **Metric đồng chính:** Recall(Yes) — số ca Yes không bị bỏ sót (RQ3)
- **Metric phụ:** Accuracy, Precision(Yes), ROC-AUC, PR-AUC
- Nhãn dương: Yes = 1; `zero_division=0`; `ddof=1` cho std

### 3.2 Chín thí nghiệm

| ID | Mô tả | Vai trò |
|----|-------|---------|
| E0_main | 5-Fold CV, siêu tham số cố định | **Kết quả chính** |
| E1_nested | Nested CV (outer=5 fold, inner=3 fold), GridSearch | Tuning không rò rỉ |
| E2_repeated | Repeated CV (5×10 = 50 fold), cấu hình E0 | Đo độ dao động |
| S1a_drop_course | E0 nhưng bỏ cột Course | Phân tích độ nhạy |
| S1b_course_min_freq5 | E0 nhưng Course: min_frequency=5 | Phân tích độ nhạy |
| S2_class_weight_balanced | E0 nhưng class_weight='balanced' | Phân tích độ nhạy |
| S3_plus_anxiety_panic | E0 + thêm Anxiety, Panic attack | **Phụ — khác khung nghiên cứu chính** |
| **S4_ordinal_year_cgpa** | E0 nhưng `Year`/`CGPA` dùng `OrdinalEncoder` | Phân tích độ nhạy (giữ cấu trúc thứ tự, giảm chiều) |
| **S5_course_normalized** | E0 nhưng `Course` chuẩn hóa theo từ điển có kiểm chứng | Phân tích độ nhạy |
| **S6_threshold_tuning** | Ngưỡng chọn trên inner-CV (F2, Recall≥0.70, Recall≥0.80) | **Phục vụ RQ3** |

### 3.3 Quy tắc chống rò rỉ

- Toàn bộ impute/scale/encode trong `Pipeline` + `ColumnTransformer`, chỉ `fit` trên train fold.
- Mọi mô hình (trừ E2) dùng **cùng 5 fold** (`StratifiedKFold(shuffle=True, seed=42)`).
- Kiểm tra C1–C10 trong notebook 03 — tất cả PASS.
- Tham số chốt trước khi chạy, không thay đổi sau khi thấy kết quả.

---

## 4. Giải thích Mô hình

| Mô hình | Nguyên lý | Lý do chọn | Tham số (E0) | Ưu điểm | Nhược điểm (dữ liệu nhỏ) |
|---------|-----------|------------|-------------|---------|------------------------|
| **Dummy** | Luôn đoán nhãn đa số (No) | Baseline tối thiểu; mọi mô hình phải vượt qua | `strategy='most_frequent'` | Không có bias về feature; dễ hiểu | F1(Yes)=0, không có giá trị dự đoán |
| **Logistic Regression (LR)** | Mô hình tuyến tính; ước lượng xác suất qua hàm sigmoid; tham số là hệ số tuyến tính | Hiểu được hệ số; baseline mạnh cho bài toán phân loại nhị phân; ổn định với dữ liệu nhỏ | `C=1.0`, `max_iter=1000`, `random_state=42`, scale | Hội tụ nhanh; hệ số có thể xem xét (không diễn giải nhân quả) | Giả định quan hệ tuyến tính; nhạy với multicollinearity |
| **Decision Tree (DT)** | Phân chia không gian feature theo ngưỡng để tối đa hóa độ thuần; giải thích được qua cây | Trực quan; không cần scale; phát hiện quan hệ phi tuyến đơn giản | `max_depth=3`, `min_samples_leaf=3`, `random_state=42` | Dễ giải thích; không cần scale; nhanh | Dễ overfit; không ổn định; với n=101 mỗi lá có rất ít mẫu |
| **Random Forest (RF)** | Ensemble nhiều cây quyết định trên bootstrap; dự đoán bằng bình quân | Giảm phương sai so với DT đơn; ổn định hơn | `n_estimators=300`, `max_depth=3`, `min_samples_leaf=3`, `random_state=42`, `n_jobs=1` | Ổn định hơn DT; ít overfit | Khó giải thích; tầm quan trọng impurity thiên lệch khi nhiều hạng mục |
| **SVM** | Tìm siêu phẳng tối đa hóa margin; kernel RBF cho quan hệ phi tuyến | Hiệu quả với không gian feature nhiều chiều; ít overfit khi C nhỏ | `SVC(kernel='rbf', C=1.0, gamma='scale')`, `CalibratedClassifierCV`, scale | Ổn định với n nhỏ; kernel RBF linh hoạt | Chậm với n lớn; khó giải thích; nhạy với scale |

---

## 5. Kết quả Chính E0

> Dưới đây là số liệu từ `results/ml/tables/metrics_summary.csv` và `metrics_per_fold.csv`.

### 5.1 Bảng mean ± std

| model | f1_yes_mean | f1_yes_std | recall_yes_mean | recall_yes_std | accuracy_mean | roc_auc_mean | pr_auc_mean |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Dummy | 0.000 | 0.000 | 0.000 | 0.000 | 0.653 | 0.500 | 0.347 |
| LogisticRegression | 0.666 | 0.111 | 0.543 | 0.120 | 0.812 | 0.806 | 0.814 |
| DecisionTree | 0.620 | 0.117 | 0.457 | 0.120 | 0.812 | 0.760 | 0.699 |
| RandomForest | 0.620 | 0.117 | 0.457 | 0.120 | 0.812 | 0.726 | 0.734 |
| SVM | 0.659 | 0.120 | 0.543 | 0.120 | 0.802 | 0.776 | 0.809 |

*(Nguồn: `results/ml/tables/metrics_summary.csv`)*

> **Lưu ý về DecisionTree và RandomForest:** hai mô hình có accuracy, precision, recall và F1 giống hệt nhau vì dự đoán nhãn trùng 100% — cả hai chỉ đoán `Yes` cho đúng 16 sinh viên có `Marital status = Yes` (16 TP, 0 FP). Chúng chỉ khác nhau ở điểm số xác suất (ROC-AUC, PR-AUC). Xem S7 (§8.4).
>
> **Lưu ý về Dummy:** Precision và F1 của Dummy = 0 vì chiến lược "most_frequent" không bao giờ dự đoán Yes (`zero_division=0`). Accuracy ≈ 0.653 phản ánh tỷ lệ nhãn No trong mẫu.

### 5.2 So sánh cặp với Dummy (F1(Yes), E0)

| model | mean_diff | std_diff | n_folds_better |
|:---|---:|---:|---:|
| LogisticRegression | 0.666 | 0.111 | 5 |
| DecisionTree | 0.620 | 0.117 | 5 |
| RandomForest | 0.620 | 0.117 | 5 |
| SVM | 0.659 | 0.120 | 5 |

*(Nguồn: `results/ml/tables/paired_differences.csv`)*

Theo quy tắc: `mean_diff > std_diff` VÀ `n_folds_better ≥ 4/5` → **tất cả 4 mô hình đều có liên hệ tốt hơn Dummy trong mẫu** theo F1(Yes).

### 5.3 Mô hình tốt nhất theo F1(Yes) — E0

Theo F1(Yes) trung bình: **LogisticRegression (0.666)** > SVM (0.659) > DT = RF (0.620) > Dummy (0.000).

Theo Recall(Yes) trung bình: LR = SVM (0.543) > DT = RF (0.457) > Dummy (0.000).

Thứ hạng F1 và Recall nhất quán trong bộ dữ liệu này (xem RQ3, Mục 10).

> **Cảnh báo:** Chọn "mô hình tốt nhất" trên cùng CV có thiên lệch lạc quan. Ước lượng ít thiên lệch hơn là E1 (Mục 6).

Hình: `results/ml/figures/01_confusion_matrices_e0.png`, `02_roc_pr_oof_e0.png`, `03_metrics_by_fold_e0.png`.

---

## 6. Nested CV (E1) — Tuning Không Rò rỉ

Outer = 5 fold của E0; Inner = StratifiedKFold(3); tối ưu F1(Yes).

Kết quả E1 xem tại `results/ml/tables/metrics_summary.csv` (experiment=E1_nested) và `best_params.csv`.

> **Lưu ý quan trọng:** Mỗi inner-validation chỉ có khoảng **9 ca Yes** → lựa chọn tham số **rất bất ổn**; kết quả E1 không nhất thiết tốt hơn E0. Đây là ước lượng hiệu năng ít thiên lệch hơn E0.

Hình: `results/ml/figures/04_model_comparison_e0_e1.png`.

---

## 7. Độ dao động (E2 — Repeated CV)

`RepeatedStratifiedKFold(5×10 = 50 fold)`, cấu hình E0.

> **Lưu ý:** Các fold trong E2 **không độc lập** (mẫu được chia lại từ cùng 101 quan sát). Std chỉ mang tính tham khảo; không dùng để kiểm định thống kê. E2 là phân tích phụ, không thay thế E0.

Hình: `results/ml/figures/05_repeated_cv_distribution.png`.
Chi tiết: `results/ml/tables/metrics_repeated.csv` (250 dòng) và `metrics_repeated_summary.csv`.

---

## 8. Phân tích Phụ (S1–S7)

S1–S5 và S7 dùng cấu hình E0 (không tuning), cùng 5 fold; S6 là chiến lược chọn ngưỡng riêng.

| Thí nghiệm | Mô tả | Mục đích |
|-----------|-------|---------|
| S1a | Bỏ cột Course | Đo đóng góp của Course |
| S1b | Course: OneHotEncoder(min_frequency=5) | Giảm chiều Course, hạng mục hiếm gộp tự động trong fold |
| S2 | class_weight='balanced' | Bù trọng số cho lớp thiểu số (Yes) |
| S3 | +Anxiety, +Panic attack | **Khác khung nghiên cứu chính; chồng lấn khái niệm; không so sánh trực tiếp** |
| S4 | `OrdinalEncoder` cho Year/CGPA | Kiểm tra cấu trúc thứ tự + giảm chiều |
| S5 | Course chuẩn hóa có kiểm chứng | Kiểm tra đóng góp của việc làm sạch chính tả |
| S6 | Threshold tuning trên inner-CV | Trả lời RQ3 (đánh đổi Precision–Recall) |
| S7 | Ablation: bỏ `Marital status` (± `Course`) | Kiểm tra mức phụ thuộc vào biến tách biệt gần hoàn hảo |

**Quy tắc:** Không bao giờ thay kết quả chính (E0) bằng cấu hình phụ cho điểm cao hơn.

Hình: `results/ml/figures/06_sensitivity.png`.
Chi tiết: `results/ml/tables/metrics_summary.csv` (experiment=S1a_drop_course, S1b_course_min_freq5, S2_class_weight_balanced, S3_plus_anxiety_panic).

### 8.1 S4 — Mã hóa thứ tự cho `Year` và `CGPA`

Mục đích: kiểm tra xem việc giữ cấu trúc thứ tự (`year 1 < 2 < 3 < 4`; 5 mức CGPA) và giảm
số chiều one-hot có cải thiện F1/Recall trên mẫu nhỏ hay không.

| model | F1(Yes) E0 (one-hot) | F1(Yes) S4 (ordinal) | Recall E0 | Recall S4 | ROC-AUC E0 | ROC-AUC S4 |
|:---|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.666 ± 0.111 | **0.635 ± 0.150** | 0.543 | 0.514 | 0.806 | 0.786 |
| SVM | 0.659 ± 0.120 | 0.659 ± 0.120 | 0.543 | 0.543 | 0.776 | 0.748 |
| DecisionTree | 0.620 ± 0.117 | 0.620 ± 0.117 | 0.457 | 0.457 | 0.760 | 0.751 |
| RandomForest | 0.620 ± 0.117 | 0.620 ± 0.117 | 0.457 | 0.457 | 0.726 | 0.709 |

**Kết luận:** Ordinal encoding **không cải thiện** F1/Recall trong mẫu này; với LR, F1 còn
giảm 0.031 và độ lệch chuẩn tăng (0.111 → 0.150) — dao động lớn hơn trên chỉ 5 fold.
Điều này hợp lý vì thông tin thứ tự của `Year`/`CGPA` rất yếu so với `Marital status`
(xem §9.1), nên việc giảm chiều không tạo ra tín hiệu mới. Giữ one-hot làm cấu hình chính.

### 8.2 S5 — Chuẩn hóa `Course` có kiểm chứng

| model | F1(Yes) E0 | F1(Yes) S5 | Recall E0 | Recall S5 | Số cột one-hot |
|:---|---:|---:|---:|---:|---:|
| LogisticRegression | 0.666 ± 0.111 | 0.659 ± 0.120 | 0.543 | 0.543 | 48 → 38 |
| SVM | 0.659 ± 0.120 | 0.647 ± 0.115 | 0.543 | 0.543 | 48 → 38 |
| DecisionTree | 0.620 ± 0.117 | 0.620 ± 0.117 | 0.457 | 0.457 | 48 → 38 |
| RandomForest | 0.620 ± 0.117 | 0.620 ± 0.117 | 0.457 | 0.457 | 48 → 38 |

**Kết luận:** giảm 10 nhãn (48 → 38) **không** thay đổi đáng kể hiệu năng (chênh ≤ 0.012, nhỏ
hơn 1 std). Từ điển chuẩn hóa vì vậy chủ yếu có giá trị về **tính nhất quán dữ liệu và khả
năng diễn giải**, không phải cải thiện điểm số. Log giải trình: `results/tables/course_normalization_log.csv`.

### 8.3 S6 — Threshold tuning (phục vụ RQ3)

Ngưỡng chọn trên inner-CV của train fold (tối đa F2), đánh giá trên outer test — không rò rỉ.

| model | chiến lược | ngưỡng | Precision | Recall | F1 | F2 | Accuracy |
|:---|:---|---:|---:|---:|---:|---:|---:|
| LogisticRegression | cố định 0.5 | 0.500 | 0.914 | 0.543 | 0.666 | 0.584 | 0.812 |
| LogisticRegression | **tuned F2** | 0.194 | 0.461 | 0.829 | 0.570 | **0.693** | 0.553 |
| LogisticRegression | **Recall ≥ 0.70** | 0.340 | **0.720** | **0.657** | 0.642 | 0.643 | 0.742 |
| LogisticRegression | Recall ≥ 0.80 | 0.256 | 0.510 | 0.800 | 0.606 | 0.703 | 0.642 |
| SVM | cố định 0.5 | 0.500 | 0.900 | 0.543 | 0.659 | 0.581 | 0.802 |
| SVM | tuned F2 | 0.100 | 0.352 | 0.943 | 0.510 | **0.703** | 0.377 |
| SVM | **Recall ≥ 0.70** | 0.284 | 0.702 | 0.714 | **0.690** | 0.700 | 0.771 |
| SVM | Recall ≥ 0.80 | 0.184 | 0.509 | 0.800 | 0.607 | 0.702 | 0.622 |

**Kết luận cho RQ3:** hạ ngưỡng **có** nâng Recall nhưng phải trả giá bằng Precision và
Accuracy. Điểm đáng chú ý là **SVM với ngưỡng Recall ≥ 0.70 đạt F1 = 0.690 — cao hơn cả F1
tại ngưỡng 0.5 (0.659)** — tức có một vùng ngưỡng vừa tăng Recall vừa tăng F1, nhưng đây là
hiện tượng của mẫu nhỏ (5 fold, 7 ca Yes mỗi fold) và không nên coi là quy luật.
Ngưỡng tối đa F2 thuần tuý (0.10–0.20) đẩy Recall lên 0.83–0.94 nhưng Accuracy rơi xuống
0.38–0.55, tức mô hình dự đoán "Yes" quá nhiều — không dùng được nếu triển khai thực tế.

Chi tiết: `results/ml/tables/metrics_threshold_tuning.csv`, `metrics_threshold_summary.csv`,
`threshold_chosen.csv`, `threshold_curves_lr_svm.csv`.
Hình: `results/ml/figures/11_threshold_curves.png`.

### 8.4 S7 — Ablation bỏ `Marital status` (và `Course`)

EDA §3.4 khuyến nghị bắt buộc chạy 3 kịch bản vì 16/16 sinh viên có `Marital status = Yes` đều khai trầm cảm.
Thí nghiệm S7 (`src/ablation_marital.py`) dùng đúng 5 fold, pipeline và hàm đánh giá của E0 (seed = 42); kịch bản A
tái tạo chính xác E0 (F1 LR = 0.666), xác nhận script không làm lệch quy trình.

**5-fold CV (cùng folds với E0):**

| Kịch bản | Mô hình | F1(Yes) | Recall(Yes) | ROC-AUC |
|:---|:---|---:|---:|---:|
| A — đủ 6 biến (≡ E0) | Dummy | 0.000 ± 0.000 | 0.000 | 0.500 ± 0.000 |
| A — đủ 6 biến (≡ E0) | LogisticRegression | 0.666 ± 0.111 | 0.543 | 0.806 ± 0.117 |
| A — đủ 6 biến (≡ E0) | DecisionTree | 0.620 ± 0.117 | 0.457 | 0.760 ± 0.099 |
| A — đủ 6 biến (≡ E0) | RandomForest | 0.620 ± 0.117 | 0.457 | 0.726 ± 0.072 |
| A — đủ 6 biến (≡ E0) | SVM | 0.659 ± 0.120 | 0.543 | 0.776 ± 0.069 |
| B — bỏ `Marital status` | Dummy | 0.000 ± 0.000 | 0.000 | 0.500 ± 0.000 |
| B — bỏ `Marital status` | LogisticRegression | 0.196 ± 0.226 | 0.171 | 0.526 ± 0.200 |
| B — bỏ `Marital status` | DecisionTree | 0.213 ± 0.168 | 0.171 | 0.513 ± 0.160 |
| B — bỏ `Marital status` | RandomForest | 0.000 ± 0.000 | 0.000 | 0.465 ± 0.144 |
| B — bỏ `Marital status` | SVM | 0.098 ± 0.135 | 0.086 | 0.352 ± 0.188 |
| C — bỏ `Marital status` + `Course` | Dummy | 0.000 ± 0.000 | 0.000 | 0.500 ± 0.000 |
| C — bỏ `Marital status` + `Course` | LogisticRegression | 0.207 ± 0.132 | 0.171 | 0.562 ± 0.147 |
| C — bỏ `Marital status` + `Course` | DecisionTree | 0.161 ± 0.171 | 0.114 | 0.531 ± 0.176 |
| C — bỏ `Marital status` + `Course` | RandomForest | 0.036 ± 0.081 | 0.029 | 0.534 ± 0.130 |
| C — bỏ `Marital status` + `Course` | SVM | 0.050 ± 0.112 | 0.057 | 0.451 ± 0.169 |

**Repeated CV 5×10 (50 lần chia):** F1(Yes) của LR là 0.647 (A) so với 0.232 (B) và 0.208 (C); ROC-AUC của LR là 0.829 (A) so với 0.581 (B) và 0.585 (C). Chi tiết: `ablation_marital_repeated_summary.csv`.

**Kết luận từ S7.** Khi bỏ `Marital status`, mọi mô hình rơi về mức gần ngẫu nhiên (ROC-AUC trong khoảng 0.35–0.56,
F1(Yes) tối đa 0.21). Nghĩa là **gần như toàn bộ tín hiệu dự đoán của E0 đến từ một biến duy nhất**, trong khi các biến
còn lại (giới tính, tuổi, ngành, năm học, CGPA) không cho thấy tín hiệu đáng kể trong mẫu này. Hệ quả:
(i) không nên diễn giải E0 như bằng chứng rằng 6 biến *cùng* dự đoán được trầm cảm; (ii) việc DecisionTree và
RandomForest có accuracy/precision/recall/F1 giống hệt nhau ở E0 là do cả hai chỉ đoán `Yes` cho đúng 16 ca đã kết hôn
(16 TP, 0 FP) — khác nhau chỉ ở điểm số xác suất nên ROC-AUC khác nhau; (iii) cần xác minh ý nghĩa/mã hóa của biến
này với nguồn dữ liệu gốc trước khi dùng kết quả cho mục đích nào khác.

---

## 9. Phân tích Sai số

*(Xem chi tiết tại notebook 05 và `results/ml/tables/error_*.csv`)*

### 9.1 Marital status (Phân tích bắt buộc — D6)

Toàn bộ **16/16 người có Marital status = Yes đều có nhãn Yes** trong mẫu.
Quy tắc đơn giản "đoán Yes nếu Marital=Yes" (chỉ tham chiếu, không phải mô hình ML):
- **Precision = 1.000, Recall = 0.457** (toàn mẫu)

**Nhận xét:** Marital status có liên hệ rất mạnh với nhãn trong mẫu. Mô hình dựa mạnh vào feature này: ablation S7 (§8.4) cho thấy khi bỏ biến, mọi mô hình rơi về mức gần ngẫu nhiên. Chưa đủ căn cứ để suy rộng. Không diễn giải nhân quả.

### 9.2 FN và FP

Bảng FN/FP chi tiết: `error_fn_<model>.csv`, `error_fp_<model>.csv`.
FN (False Negative) là ca Yes bị bỏ sót — vấn đề chính khi Recall chỉ đạt **45.7%–54.3%** ở
ngưỡng mặc định 0.5. Thí nghiệm S6 (§8.3) cho thấy có thể nâng Recall lên **65.7%–94.3%**
bằng cách hạ ngưỡng, đổi lại Precision và Accuracy giảm.

### 9.3 Tỷ lệ sai theo nhóm

Tỷ lệ sai theo Marital status, CGPA, năm học, giới tính, nhóm tuổi (18–19, 20–22, 23–24).
Chi tiết: `error_by_group.csv`. Các nhóm có n < 10 rất bất ổn — không kết luận.

Hình: `results/ml/figures/07_error_rate_by_group.png`.

### 9.4 Dòng bị mọi mô hình sai

Chi tiết: `error_consistent.csv`. Đối chiếu với **5 nhóm dòng trùng vector feature** để xem
nhãn có mâu thuẫn giữa các dòng giống nhau.

Bảng trích xuất đầy đủ: `results/tables/duplicate_feature_groups.csv` (5 nhóm = 10 dòng,
**2/5 nhóm có nhãn mâu thuẫn**). Hai dòng có cùng vector feature mà nhãn khác nhau tạo ra
**trần hiệu năng**: không mô hình nào phân biệt được chúng, nên Accuracy tối đa trên toàn mẫu
bị chặn dưới 1.0 một cách không thể khắc phục.

### 9.5 Kiểm định thống kê phù hợp cỡ mẫu nhỏ

Chi tiết tại §14. Tóm tắt: `Marital status` (Fisher p < 0.001, Cramér's V = 0.60) là biến
có liên hệ mạnh nhất; `Treatment` (Fisher p = 0.001, V = 0.35) là proxy của nhãn; `CGPA`
nằm sát ngưỡng (χ² p = 0.061; Monte Carlo χ² p = 0.051) nên **vẫn chưa đủ căn cứ kết luận**.

### 9.5 Tầm quan trọng feature

- **Permutation Importance** (trên test fold, Course là 1 cột nguyên): xem `error_permutation_importance.csv`.
- **Hệ số LR** (fit trên toàn bộ dữ liệu — chỉ minh họa): `error_lr_coefficients.csv`.
- **Cây DT** (fit trên toàn bộ dữ liệu — chỉ minh họa): xem notebook 05.

> Không diễn giải nhân quả. Course có nhiều hạng mục hiếm nên dùng permutation thay vì impurity của RF.

Hình: `results/ml/figures/08_permutation_importance.png`, `09_lr_coefficients.png`.

---

## 10. Thảo luận theo Câu hỏi Nghiên cứu

### RQ1: Liệu 6 feature có cung cấp tín hiệu dự đoán so với baseline Dummy?

Tất cả 4 mô hình ML đều có F1(Yes) trung bình cao hơn Dummy (0.000) trong mọi fold (`n_folds_better=5/5`). Tuy nhiên:
- Marital status có liên hệ rất mạnh với nhãn trong mẫu (16/16 Yes). Tín hiệu này có thể không tổng quát hóa được.
- Cỡ mẫu n=101, mỗi fold chỉ 7 ca Yes → ước lượng rất bất ổn.
- Chưa đủ căn cứ để kết luận về khả năng tổng quát hóa.

### RQ2: Mô hình nào có liên hệ tốt nhất trong mẫu?

Theo quy tắc (mean_diff > std_diff VÀ n_folds_better ≥ 4/5), so sánh giữa các mô hình ML:
LR vs SVM: mean_diff nhỏ (<0.01), **chưa đủ bằng chứng** để kết luận LR tốt hơn SVM.

**Các cặp model-vs-model còn lại đều KHÔNG thoả quy tắc.** Kiểm tra trực tiếp trên
`paired_differences.csv` (metric F1, E0):

| Cặp | mean_diff | std_diff | \|mean_diff\| > std_diff? |
|:---|---:|---:|:---:|
| DecisionTree − LR | −0.0466 | 0.0797 | **Không** |
| RandomForest − LR | −0.0466 | 0.0797 | **Không** |
| SVM − LR | −0.0076 | 0.0170 | **Không** |

⇒ **Không có khác biệt nào giữa các mô hình ML vượt quá độ dao động giữa các fold.** Các so
sánh với `Dummy` tuy thoả quy tắc nhưng là **so sánh tầm thường**: `Dummy` có F1 ≡ 0 và
std ≡ 0, nên bất kỳ mô hình nào có F1 > 0 đều "thắng" một cách hiển nhiên — đây không phải
bằng chứng về chất lượng tương đối.

Nhìn chung: trong mẫu này, LR và SVM có F1(Yes) trung bình cao hơn DT và RF, nhưng khác biệt
**nhỏ hơn độ lệch chuẩn giữa các fold** nên không thể xếp hạng.

### RQ3: Thứ hạng theo F1(Yes) và Recall(Yes) có khác nhau không?

Trong E0 (ngưỡng 0.5): LR = SVM về Recall(Yes) (0.543); LR > SVM về F1(Yes) (0.666 vs 0.659).
Thứ hạng tổng thể nhất quán: LR ≥ SVM > DT = RF > Dummy. Không có sự đảo ngược thứ hạng
đáng kể trong mẫu này.

**Khi cho phép chọn ngưỡng (S6, §8.3)** thì thứ hạng **thay đổi rõ rệt** — đây là câu trả lời
đầy đủ cho RQ3:

| Chiến lược | Recall(Yes) | F1(Yes) tốt nhất | Accuracy |
|:---|---:|---:|---:|
| Ngưỡng 0.5 (E0) | 0.543 | 0.666 (LR) | 0.812 (LR) |
| Ngưỡng cho Recall ≥ 0.70 | **0.657–0.714** | **0.690 (SVM)** | 0.742–0.771 |
| Ngưỡng tối đa F2 | 0.829–0.943 | 0.570 (LR) | 0.377–0.553 |

Ở ngưỡng 0.5, **SVM bị xếp sau LR** về F1; nhưng ở chiến lược Recall ≥ 0.70, **SVM vượt lên
dẫn đầu (F1 = 0.690)**. Vậy thứ hạng phụ thuộc vào ngưỡng, không phải thuộc tính cố định của
mô hình — thêm một lý do để không tuyên bố "mô hình tốt nhất".

### RQ4: Các hạn chế về mẫu và dữ liệu

- **Cỡ mẫu:** n=101, chỉ ~7 ca Yes mỗi fold → ước lượng metric rất bất ổn.
- **Nhãn tự khai báo:** không phải chẩn đoán lâm sàng.
- **5 nhóm dòng gần trùng vector feature** (10 dòng, 2/5 nhóm có nhãn mâu thuẫn): đặt trần hiệu năng, gây khó khăn cho mô hình.
- **Course:** 48 giá trị, 38 chỉ xuất hiện 1 lần → số chiều one-hot thay đổi theo fold.
- **Marital status:** feature quá mạnh trong mẫu này; ablation S7 cho thấy gần như toàn bộ tín hiệu dự đoán đến từ biến này, các biến còn lại không có tín hiệu đáng kể; kết quả có thể không tổng quát.

---

## 11. Hạn chế và Hướng Phát triển

**Hạn chế:**
- Cỡ mẫu quá nhỏ (n=101) để rút ra kết luận tổng quát.
- Nhãn tự khai báo có thể không nhất quán hoặc thiên lệch.
- Marital status quá mạnh trong mẫu → mô hình có thể phụ thuộc vào 1 feature.
- Hạng mục hiếm trong Course làm không gian feature không ổn định giữa các fold.

**Hướng phát triển:**
- Chuẩn hóa tên Course sâu hơn nếu có danh sách ngành chính thức (hiện mới gộp biến thể viết
  hoa/thường và lỗi chính tả hiển nhiên: 48 → 38 nhãn, xem S5).
- Xác nhận trên bộ dữ liệu độc lập lớn hơn.
- Xác minh ý nghĩa/mã hóa của `Marital status` với nguồn dữ liệu gốc (S7 đã cho thấy mô hình phụ thuộc gần như hoàn toàn vào biến này; vẫn cần loại trừ khả năng lỗi mã hóa).
- Báo cáo khoảng tin cậy (bootstrap) cho từng metric thay vì chỉ mean ± std qua 5 fold.

> **Đã hoàn thành trong phiên bản này:** mã hóa thứ tự cho Year/CGPA (S4 — không cải thiện
> hiệu năng), tối ưu ngưỡng quyết định (S6 — nâng Recall từ 0.543 lên tới 0.714), và ablation
> bỏ `Marital status` (S7 — hiệu năng rơi về mức gần ngẫu nhiên).

---

## 12. Tái lập

```bash
# 1. Cài đặt môi trường
pip install -r requirements.txt

# 2. Chạy tất cả thí nghiệm (xóa kết quả cũ và chạy lại từ đầu)
python src/train.py --experiments all

# 2b. Chỉ chạy các thí nghiệm bổ sung
python src/train.py --experiments s4 s5 s6

# 3. Chạy kiểm tra chống rò rỉ
jupyter nbconvert --to notebook --execute --inplace notebooks/03_pipeline_leakage_check.ipynb

# 4. Tạo hình và phân tích
jupyter nbconvert --to notebook --execute --inplace notebooks/04_model_comparison.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/05_error_analysis.ipynb

# 5. Thống kê bổ sung (Table 1, Fisher, Cramér's V) + hình cho báo cáo
jupyter nbconvert --to notebook --execute --inplace notebooks/06_statistical_analysis.ipynb

# 5b. Ablation S7 (bỏ Marital status / Course)
python src/ablation_marital.py

# 6. Chạy end-to-end (tiền xử lý → huấn luyện → kiểm tra tái lập → dự đoán mẫu)
python src/run_all.py            # kiểm tra tái lập nhanh (E0)
python src/run_all.py --full     # chạy toàn bộ thí nghiệm
```

### 12.1 Dự đoán mẫu (inference)

```python
import sys; sys.path.insert(0, "src")
from inference import train_full_model, predict_single, format_prediction

pipeline = train_full_model("LogisticRegression")     # CHỈ dùng cho demo
sample = {
    "Choose your gender": "Female", "Age": 21,
    "What is your course?": "Engineering",
    "Your current year of Study": "year 3",
    "What is your CGPA?": "3.00 - 3.49",
    "Marital status": "No",
}
result = predict_single(pipeline, sample, threshold=0.5)
print(format_prediction(result, sample))   # nhãn + xác suất + miễn trừ trách nhiệm
```

Hàm dự đoán luôn trả kèm `DISCLAIMER` (miễn trừ trách nhiệm học thuật) như yêu cầu mục 4.3
của đề xuất. Mô hình trong `train_full_model` được fit trên **toàn bộ** dữ liệu nên **không**
dùng để báo cáo hiệu năng — mọi ước lượng hiệu năng phải lấy từ cross-validation.

**Seed:** 42. **Kết quả:** `results/ml/tables/` và `results/ml/figures/`.
**Cấu hình đầy đủ (phiên bản thư viện, tham số):** `results/ml/tables/run_config.json`.

---

## 13. Phụ lục — Thông tin Chi tiết Mỗi Lần Chạy

| Mục | Giá trị |
|-----|---------|
| Dữ liệu | Student Mental Health (Kaggle), `data/raw/Student Mental health.csv` |
| Target | `Do you have Depression?` (Yes=1, No=0); nhãn dương = Yes |
| Feature | 6 cột: gender, Age, course, year, CGPA, marital status |
| Tiền xử lý | Median impute (Age) + OneHotEncoder trong Pipeline; fit trên train fold |
| Đánh giá | StratifiedKFold(5, shuffle, seed=42); F1(Yes) chính; nested CV cho tuning |
| Mô hình | Dummy, LogisticRegression, DecisionTree, RandomForest, SVM |
| Metric | accuracy, precision_yes, recall_yes, f1_yes, roc_auc, pr_auc (+ f2_yes cho S6) |
| Môi trường | Python 3.14.0, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1 |
| Kết quả | `results/ml/tables/metrics_summary.csv` |
| Giới hạn | n=101; nhãn tự khai báo; không phải công cụ chẩn đoán |

---

## 14. Thống kê bổ sung cho dữ liệu

Thực hiện trong `notebooks/06_statistical_analysis.ipynb`; mã nguồn tại
`src/stats_analysis.py`. Toàn bộ chỉ mô tả mức tương thích với giả thuyết độc lập **trong
mẫu** — không phải quan hệ nhân quả.

### 14.1 Vì sao phải đổi kiểm định

χ² Pearson giả định mọi ô có expected count đủ lớn. Trên n = 101 điều này **bị vi phạm**:

| Biến | Số ô expected < 5 | Expected nhỏ nhất | Kết luận |
|:---|---:|---:|:---|
| `What is your CGPA?` | 6/10 | 0.69 | **Vi phạm nặng** → dùng Monte Carlo χ² |
| `Your current year of Study` | 1/8 | 2.77 | Vi phạm nhẹ → dùng Monte Carlo χ² |
| `Did you seek any specialist...` | 2/4 | 2.08 | Vi phạm → dùng Fisher exact |
| `Marital status`, `gender`, `Anxiety`, `Panic` | 0 | ≥ 5.54 | Đạt → Fisher exact (2×2) |

### 14.2 Table 1 — Baseline characteristics by Depression status

`results/tables/table1_baseline_characteristics.csv`

| Biến | Tổng (n=101) | No (n=66) | Yes (n=35) | p |
|:---|:---|:---|:---|---:|
| **Age** (Mean ± SD) | 20.53 ± 2.50 | 20.66 ± 2.56 | 20.29 ± 2.40 | 0.569 (MWU) |
| **Age** (Median [IQR]) | 19.0 [18–23] | 19.0 [18–24] | 19.0 [18–23] | — |
| Female | 75 (74.3%) | 46 (69.7%) | 29 (82.9%) | 0.231 (Fisher) |
| Male | 26 (25.7%) | 20 (30.3%) | 6 (17.1%) | |
| year 1 | 43 (42.6%) | 29 (43.9%) | 14 (40.0%) | 0.486 (MC χ²) |
| year 2 | 26 (25.7%) | 16 (24.2%) | 10 (28.6%) | |
| year 3 | 24 (23.8%) | 14 (21.2%) | 10 (28.6%) | |
| year 4 | 8 (7.9%) | 7 (10.6%) | 1 (2.9%) | |
| CGPA 0–1.99 | 4 (4.0%) | 4 (6.1%) | 0 (0.0%) | 0.051 (MC χ²) |
| CGPA 2.00–2.49 | 2 (2.0%) | 2 (3.0%) | 0 (0.0%) | |
| CGPA 2.50–2.99 | 4 (4.0%) | 1 (1.5%) | 3 (8.6%) | |
| CGPA 3.00–3.49 | 43 (42.6%) | 24 (36.4%) | 19 (54.3%) | |
| CGPA 3.50–4.00 | 48 (47.5%) | 35 (53.0%) | 13 (37.1%) | |
| Marital = No | 85 (84.2%) | 66 (100.0%) | 19 (54.3%) | **< 0.001 (Fisher)** |
| Marital = Yes | 16 (15.8%) | 0 (0.0%) | 16 (45.7%) | |

### 14.3 Kiểm định `Age`

- **Shapiro–Wilk**: No (W = 0.784) và Yes (W = 0.787), **p < 0.001** ở cả hai nhóm ⇒ tuổi
  **không phân bố chuẩn** (phân bố lưỡng đỉnh) ⇒ dùng kiểm định phi tham số là phù hợp.
- **Mann–Whitney U = 1214.5, p = 0.569** ⇒ chưa đủ căn cứ để nói `Age` khác nhau giữa hai nhóm.
- Kiểm tra confounding: Kruskal–Wallis cho `Age` theo các biến phân loại đều **p > 0.11**
  (`year` 0.115; `marital` 0.243; `gender` 0.948; `CGPA` 0.957) ⇒ tuổi không tập trung ở
  nhóm nào, đặc biệt **16 ca `Marital = Yes` không phải chỉ là sinh viên lớn tuổi**.

### 14.4 `Treatment` × `Depression` — định lượng nguy cơ rò rỉ

`results/tables/crosstab_depression_treatment.csv`

| | Depression = No | Depression = Yes | % dương tính |
|:---|---:|---:|---:|
| Không tìm chuyên gia | 66 | 29 | 30.5% |
| **Có tìm chuyên gia** | **0** | **6** | **100.0%** |

RR (quan sát) = **3.28**; Fisher exact **p = 0.0013**; Cramér's V = **0.35**; expected nhỏ
nhất = 2.08 (vi phạm giả định χ²). 6/6 người từng điều trị đều tự khai trầm cảm ⇒ đây là
**proxy của nhãn**, xác nhận định lượng cho quyết định loại biến khỏi mô hình chính.

### 14.5 Cramér's V — Feature–Feature

`results/tables/cramers_v_matrix.csv`, `results/figures/14_cramers_v_heatmap.png`

Các cặp mạnh nhất (ngoài Feature–Target):

| Cặp | Cramér's V | Diễn giải |
|:---|---:|:---|
| CGPA ↔ Treatment | 0.42 | Nhóm CGPA khác nhau có tỉ lệ điều trị khác nhau |
| Marital ↔ Treatment | 0.35 | |
| Marital ↔ Year of Study | 0.34 | Người kết hôn tập trung ở năm 2–3 (7 + 7 trên 16) |
| Year ↔ Age | 0.26 | Hợp lý về mặt cơ chế (năm học gắn với tuổi) |

**Feature–Feature đều ở mức yếu–trung bình (≤ 0.42)** ⇒ không có đa cộng tuyến nghiêm trọng
giữa 6 feature. Ngược lại, `Marital status` ↔ `Depression` = **0.60** — cao hơn hẳn mọi cặp
khác, củng cố cảnh báo ở §9.1.

### 14.6 Trùng vector feature & đuôi dài `Course`

- `results/tables/duplicate_feature_groups.csv`: **5 nhóm (10 dòng)**, trong đó **2 nhóm có
  nhãn mâu thuẫn** → trần hiệu năng của dữ liệu.
- `results/tables/course_long_tail.csv`: **38/48 ngành (79.2%) chỉ có 1 mẫu**, chiếm 37.6%
  số sinh viên; chỉ 3 ngành có ≥ 10 mẫu nhưng chiếm 44.6% số sinh viên.
- Hình: `results/figures/16_course_long_tail.png` (đuôi dài + so sánh 48 → 4 cột khi
  `min_frequency = 5`).

### 14.7 16 ca `Marital status = Yes`

`results/figures/17_marital_yes_breakdown.png`

Tuổi trải **toàn dải 18–24** (18 tuổi: 3 ca; 24 tuổi: 5 ca), đủ **4 năm học** (năm 1: 1,
năm 2: 7, năm 3: 7, năm 4: 1) và **cả hai giới** (nữ 13, nam 3). Tất cả 16 ca đều có nhãn
`Depression = Yes`. Vì nhóm này **không** phải một cụm nhân khẩu học đặc thù, mức tách biệt
100% càng đáng ngờ và cần xác minh ý nghĩa biến với nguồn dữ liệu gốc.

---

## Tài liệu tham khảo

\[1\] Geasela, Y. M., Bernanda, D. Y., Andry, J. F., Jusuf, C. K., Winata, S., Lydia, & Everlin, S. (2024). *Analysis of Student Mental Health Dataset Using Mining Techniques*. Journal of Computer Science, 20(1), 121–128. https://thescipub.com/abstract/jcssp.2024.121.128

\[2\] Dodake, S., & Sudake, J. (2025). *Machine Learning-Based Analysis of Student Mental Health: From Clustering Profiles to Depression Risk Prediction*. International Journal of Engineering Development and Research, 13(4), 453–455. https://rjwave.org/ijedr/papers/IJEDR2504183.pdf

\[3\] Hasan, F., Khatun, R., Salman, M., Sayed, M. A., Chandra, A., Islam, M. S., & Kabir, M. P. (2024). *Predicting Student Mental Health Using Machine Learning Approaches*. Journal of Electrical Systems, 20(3), 9037–9046. https://journal.esrgroups.org/jes/article/download/8369/5634/15230

\[4\] Kakkerla, P. (2025). *Predicting Mental Health Issues in College Students Using Machine Learning* \[Preprint, chưa bình duyệt\]. Preprints.org. https://doi.org/10.20944/preprints202512.0023.v1

\[5\] Drira, M., Ben Hassine, S., Zhang, M., & Smith, S. (2024). *Machine Learning Methods in Student Mental Health Research: An Ethics-Centered Systematic Literature Review*. Applied Sciences, 14(24), 11738. https://doi.org/10.3390/app142411738

\[6\] Shariful07. (2020). *Student Mental Health* \[Data set\]. Kaggle. https://www.kaggle.com/datasets/shariful07/student-mental-health

\[7\] Pedregosa, F. và cs. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

\[8\] scikit-learn. Tài liệu *LogisticRegression*, *SVC*, *OneHotEncoder* và *OrdinalEncoder*: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html ; https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC ; https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html ; https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OrdinalEncoder.html

\[9\] Nhóm nghiên cứu. report/EDA.md, report/literature_review_methodology.md, report/theory_and_experimental_design.md, notebooks/03_pipeline_leakage_check.ipynb, notebooks/06_statistical_analysis.ipynb.
