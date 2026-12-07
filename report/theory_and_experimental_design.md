# SP2: Cơ sở Lý thuyết và Thiết kế Thực nghiệm

> **Đề tài:** Student Depression Self-report Prediction Using Classical Machine Learning  
> **Bộ dữ liệu:** Kaggle — *Student Mental Health* ($n = 101$ quan sát $\times$ 11 cột)  

> **Tài liệu tham chiếu nội bộ:** [`report/EDA.md`](EDA.md), [`report/literature_review_methodology.md`](literature_review_methodology.md), [`report/experimental_results.md`](experimental_results.md), [`report/final_report.md`](final_report.md), [`notebooks/03_pipeline_leakage_check.ipynb`](../notebooks/03_pipeline_leakage_check.ipynb), [`notebooks/06_statistical_analysis.ipynb`](../notebooks/06_statistical_analysis.ipynb)

---

## 1. Cơ sở Lý thuyết

### 1.1 Phát biểu bài toán phân loại nhị phân có giám sát

Bài toán đặt ra là dự đoán trạng thái trầm cảm tự khai báo (`Do you have Depression?`) của sinh viên đại học dựa trên 6 đặc trưng nhân khẩu học và học tập nền tảng (`Choose your gender`, `Age`, `What is your course?`, `Your current year of Study`, `What is your CGPA?`, `Marital status`).

Cho tập dữ liệu gồm $N = 101$ quan sát $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$, trong đó $\mathbf{x}_i \in \mathbb{R}^d$ là vector đặc trưng đầu vào sau biến đổi qua `ColumnTransformer` và $y_i \in \{0, 1\}$ là nhãn mục tiêu tự khai báo (`0`: No — 66 mẫu [65.35%], `1`: Yes — 35 mẫu [34.65%]). Mục tiêu là xây dựng hàm ước lượng xác suất $\hat{p}(\mathbf{x}) = P(y = 1 \mid \mathbf{x})$ ánh xạ sang dự đoán $\hat{y} \in \{0, 1\}$ sao cho tối đa hóa khả năng nhận diện lớp thiểu số `Yes` mà không làm rò rỉ dữ liệu.

> **Ràng buộc diễn giải bắt buộc:** Dữ liệu mang tính chất cắt ngang (*cross-sectional*), tự khai báo (*self-report*) và cỡ mẫu nhỏ ($n = 101$). Nhãn dự đoán không phải chẩn đoán lâm sàng, và mô hình không phải công cụ chẩn đoán hay sàng lọc lâm sàng. Mọi trọng số hay mức độ quan trọng đặc trưng học được từ thuật toán chỉ phản ánh **mối liên hệ thống kê quan sát được trong mẫu**, không phải quan hệ nhân quả; kết quả chỉ áp dụng trên bộ dữ liệu này.

---

### 1.2 Nguyên lý các mô hình học máy sử dụng

#### 1.2.1 Mô hình chuẩn tối thiểu: Dummy Classifier (`most_frequent`)
* **Nguyên lý:** Không sử dụng thông tin từ ma trận đặc trưng $\mathbf{X}$, luôn dự đoán nhãn xuất hiện nhiều nhất trong tập huấn luyện (`y = 0`, tức `No`).
* **Ý nghĩa lý thuyết:** Thiết lập ngưỡng sàn (*lower-bound baseline*) về độ chính xác phân loại ngây thơ. Do không bao giờ dự đoán `Yes`, Precision(Yes) và F1(Yes) của Dummy bằng $0$ (với `zero_division=0`), còn Accuracy xấp xỉ tỷ lệ nhãn `No` trong mẫu ($\approx 0.653$ trung bình 5 fold; ROC-AUC $= 0.500$). Mọi mô hình học máy có tín hiệu dự đoán thực chất phải vượt qua `Dummy` một cách nhất quán qua các phân vùng kiểm thử (tiêu chí cụ thể ở mục 2.3b).

#### 1.2.2 Mô hình tuyến tính chủ lực: Logistic Regression (LR)
* **Nguyên lý:** Mô hình hóa log-odds của lớp dương tính dưới dạng tổ hợp tuyến tính của các đặc trưng đầu vào:
  $$z = w_0 + \mathbf{w}^T \mathbf{x}$$
  Xác suất hậu nghiệm thuộc lớp `Yes` được ước lượng thông qua hàm kích hoạt **Sigmoid**:
  $$\hat{p}(\mathbf{x}) = \sigma(z) = \frac{1}{1 + e^{-z}}$$
* **Hàm mất mát và điều chuẩn $L_2$:** Bộ tham số $(\mathbf{w}, w_0)$ được tối ưu bằng cách cực tiểu hóa hàm **Binary Cross-Entropy (Log-Loss)** kèm thành phần phạt $L_2$ nhằm kiểm soát độ lớn trọng số và hạn chế quá khớp trên tập dữ liệu nhỏ ($n = 101$). Theo dạng mục tiêu mà `scikit-learn` sử dụng:
  $$\mathcal{L}_{L2}(\mathbf{w}, w_0) = \frac{1}{2}\|\mathbf{w}\|_2^2 - C \sum_{i=1}^{N} \left[ y_i \ln \hat{p}(\mathbf{x}_i) + (1 - y_i) \ln \big(1 - \hat{p}(\mathbf{x}_i)\big) \right]$$
  trong đó $C > 0$ là nghịch đảo cường độ điều chuẩn ($C$ càng nhỏ thì điều chuẩn càng mạnh). Cấu hình chuẩn E0: `C=1.0`, `max_iter=1000`, `random_state=42`, đặc trưng số được chuẩn hóa (`StandardScaler`).

#### 1.2.3 Mô hình biên phi tuyến: Support Vector Machine (SVM — RBF Kernel)
* **Nguyên lý:** Tìm siêu phẳng phân tách $\mathbf{w}^T \phi(\mathbf{x}) + b = 0$ trong không gian đặc trưng ánh xạ sao cho lề (*margin*) giữa hai lớp là lớn nhất, đồng thời cho phép sai số mềm có kiểm soát qua biến bù $\xi_i \ge 0$:
  $$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^{N} \xi_i \quad \text{sao cho } y'_i (\mathbf{w}^T \phi(\mathbf{x}_i) + b) \ge 1 - \xi_i,\; \xi_i \ge 0$$
  với $y'_i \in \{-1, +1\}$.
* **Hàm nhân RBF và hiệu chuẩn xác suất:** Thay vì tính tường minh phép biến đổi phi tuyến $\phi(\mathbf{x})$, SVM sử dụng hạt nhân **Radial Basis Function (RBF)**:
  $$K(\mathbf{x}_i, \mathbf{x}_j) = \exp\big(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|_2^2\big)$$
  Cấu hình E0: `SVC(kernel='rbf', C=1.0, gamma='scale')`, đặc trưng số được chuẩn hóa (do SVM dựa trên khoảng cách), kết hợp `CalibratedClassifierCV` để ánh xạ khoảng cách tới siêu phẳng thành xác suất phục vụ tính toán ROC-AUC và PR-AUC.

#### 1.2.4 Mô hình cây đơn lẻ: Decision Tree (DT)
* **Nguyên lý:** Phân hoạch đệ quy không gian đặc trưng thành các vùng rời rạc theo các quy tắc ngưỡng trực giao (*If–Else*). Tại mỗi nút $m$, thuật toán chọn cặp đặc trưng và ngưỡng chia làm giảm tối đa độ hỗn loạn **Gini Impurity**:
  $$G(m) = 1 - \sum_{k \in \{0, 1\}} p_{m,k}^2$$
  trong đó $p_{m,k}$ là tỷ lệ mẫu thuộc lớp $k$ tại nút $m$. Quá trình dừng khi đạt độ sâu tối đa hoặc số mẫu tối thiểu ở lá.
* **Kiểm soát độ phức tạp:** Do cỡ mẫu nhỏ ($n = 101$) và tồn tại đặc trưng tách biệt mạnh (`Marital status = Yes` gồm 16/16 ca `Yes`), cây quyết định bị ràng buộc bởi `max_depth=3`, `min_samples_leaf=3` (và `random_state=42`) để tránh hiện tượng học thuộc nhiễu (*overfitting*). Cây không cần chuẩn hóa thang đo.

#### 1.2.5 Mô hình tổ hợp: Random Forest (RF)
* **Nguyên lý:** Phương pháp học tập tổ hợp (*Ensemble Learning*) theo cơ chế **Bagging** (*Bootstrap Aggregating*), huấn luyện $B$ cây quyết định độc lập (`n_estimators=300`) trên các tập mẫu lấy lại có hoàn lại (*bootstrap samples*) từ tập huấn luyện. Tại mỗi nút chia của từng cây, thuật toán chỉ xét ngẫu nhiên một tập con đặc trưng ứng viên nhằm giảm tương quan giữa các cây thành phần.
* **Tổng hợp dự đoán:** Xác suất dự đoán cuối cùng được tính bằng trung bình cộng xác suất đầu ra của toàn bộ $B$ cây quyết định:
  $$\hat{p}_{\text{RF}}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} \hat{p}_b(\mathbf{x})$$
  giúp giảm phương sai (*variance*) và tăng độ ổn định so với một cây quyết định đơn lẻ.
* **Cấu hình E0:** `n_estimators=300`, `max_depth=3`, `min_samples_leaf=3`, `random_state=42`, `n_jobs=1`; không cần chuẩn hóa thang đo. Độ quan trọng đặc trưng dạng impurity của RF thiên lệch khi biến có nhiều hạng mục (như `Course`), nên đề tài dùng Permutation Importance (mục 2.3b).

---

### 1.3 Cơ sở lý thuyết về Cross-Validation phân tầng và Nested CV

1. **Stratified $K$-Fold Cross-Validation:** Với $n = 101$ và tỷ lệ lớp `Yes` là 34.65%, mỗi fold trong 5-Fold CV chỉ có khoảng 20 quan sát (~7 ca `Yes`). Kỹ thuật chia phân tầng (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) đảm bảo tỷ lệ nhãn $\approx 65.35\% / 34.65\%$ được giữ nguyên trên từng fold, tránh tình trạng fold kiểm định bị lệch nghiêm trọng hoặc thiếu hoàn toàn mẫu dương tính. Toàn bộ bộ biến đổi tiền xử lý chỉ được `fit` trên 4 fold huấn luyện và `transform` trên 1 fold kiểm định để triệt tiêu rò rỉ dữ liệu.
2. **Nested Cross-Validation:** Khi tối ưu siêu tham số bằng `GridSearchCV`, việc chọn tham số và đánh giá trên cùng một quy trình CV sẽ gây thiên lệch lạc quan (*optimistic bias*). **Nested CV** tách quy trình thành hai vòng lồng nhau:
   * **Vòng ngoài (*Outer loop* — 5 folds, chính là 5 folds của E0):** Đánh giá khả năng khái quát hóa khách quan trên tập kiểm định độc lập.
   * **Vòng trong (*Inner loop* — `StratifiedKFold(3)`):** Thực hiện `GridSearchCV` tối ưu chỉ số `F1(Yes)` hoàn toàn bên trong phần dữ liệu huấn luyện của từng outer fold, ngăn chặn rò rỉ thông tin từ tập kiểm định.
   * **Lưu ý trên mẫu nhỏ:** Mỗi inner-validation chỉ có khoảng 9 ca `Yes` nên việc chọn siêu tham số rất bất ổn; kết quả E1 không nhất thiết tốt hơn E0 mà là ước lượng hiệu năng ít thiên lệch hơn.

---

## 2. Thiết kế Thực nghiệm

### 2.1 Lựa chọn biến và Quy trình tiền xử lý chống rò rỉ (Pipeline)

* **Tập đặc trưng chính (6 biến):** `Choose your gender`, `Age`, `What is your course?`, `Your current year of Study`, `What is your CGPA?`, `Marital status`.
* **Các biến loại khỏi khung chính (4 biến):**
  * `Timestamp`: không mang thông tin sức khỏe.
  * `Did you seek any specialist for a treatment?`: proxy mạnh của nhãn, có nguy cơ gây rò rỉ khái niệm.
  * `Do you have Anxiety?` và `Do you have Panic attack?`: triệu chứng đồng diễn, chồng lấn khái niệm với trầm cảm (EDA §4: liên hệ có ý nghĩa với nhãn, $p \approx 0.006$ và $p \approx 0.013$), chỉ được giữ lại cho thí nghiệm phụ S3.

Toàn bộ quy trình biến đổi dữ liệu được đóng gói trong `ColumnTransformer` và `Pipeline` (`fit` **duy nhất** trên tập huấn luyện của từng fold, `transform` trên tập kiểm định):

```text
X (101 × 6) ──► ColumnTransformer (fit chỉ trên train fold)
                  ├── Nhánh biến số [Age]:
                  │     SimpleImputer(strategy="median") ──► StandardScaler() (cho LR, SVM)
                  └── Nhánh biến phân loại [gender, course, year, CGPA, marital]:
                        SimpleImputer(strategy="most_frequent") ──► OneHotEncoder(handle_unknown="ignore")
            ──► Classifier (Dummy / LR / DT / RF / SVM)
```

> **Lưu ý kỹ thuật:**
> * Giá trị thiếu duy nhất ở cột `Age` (dòng chỉ số 43, nhãn `No`) không được điền trước khi chia fold, nhằm loại bỏ hoàn toàn nguy cơ rò rỉ thống kê từ tập kiểm định; việc điền median do `SimpleImputer` thực hiện bên trong Pipeline (`notebooks/03_pipeline_leakage_check.ipynb`, các kiểm tra C1–C10 đều PASS).
> * Tham số `handle_unknown="ignore"` đảm bảo mô hình xử lý an toàn các hạng mục hiếm của `What is your course?` (48 giá trị duy nhất, trong đó 38 ngành chỉ xuất hiện 1 lần) khi gặp ở tập kiểm định. Số cột sau one-hot vì vậy thay đổi theo từng fold.
> * `Your current year of Study` và `What is your CGPA?` được mã hóa One-Hot trong cấu hình chính (E0). Mã hóa thứ tự (ordinal) mà EDA §5 khuyến nghị **đã được triển khai thành thí nghiệm S4** (`OrdinalEncoder` với thứ tự khai báo tường minh trong `src/config.py`); kết quả cho thấy ordinal không cải thiện F1/Recall trên mẫu này, nên One-Hot vẫn là cấu hình chính.

---

### 2.2 Hệ thống các kịch bản thực nghiệm (E0–E2 và S1–S6)

Thực nghiệm được thiết kế gồm **10 thí nghiệm**: **3 thí nghiệm cốt lõi (E0–E2)** và **7 thí nghiệm phụ/phân tích độ nhạy (S1a, S1b, S2, S3, S4, S5, S6)**. Mọi thí nghiệm **trừ E2** dùng chung bộ 5 folds (`StratifiedKFold(5, shuffle=True, seed=42)`) để đảm bảo tính so sánh nhất quán; E2 tự chia lại 50 folds. Siêu tham số được chốt trước khi chạy và không thay đổi sau khi thấy kết quả.

| Mã thí nghiệm | Cấu hình thực nghiệm | Vai trò / Mục tiêu kiểm chứng |
| :--- | :--- | :--- |
| **E0_main** | `StratifiedKFold(5, shuffle=True, seed=42)`, siêu tham số cố định (`LR: C=1.0, max_iter=1000`; `DT: max_depth=3, min_samples_leaf=3`; `RF: n_estimators=300, max_depth=3, min_samples_leaf=3`; `SVM: RBF, C=1.0, gamma='scale'`). | **Kết quả chính:** So sánh hiệu năng chuẩn giữa 5 mô hình trên cùng 5 phân vùng dữ liệu. |
| **E1_nested** | Nested CV (`outer=5` folds của E0, `inner=StratifiedKFold(3)` với `GridSearchCV` tối ưu `F1(Yes)`). | **Tuning không rò rỉ:** Đo lường hiệu năng khi tinh chỉnh siêu tham số, ước lượng ít thiên lệch hơn E0. |
| **E2_repeated** | `RepeatedStratifiedKFold(n_splits=5, n_repeats=10)` (tổng 50 folds) với cấu hình E0. | **Đo độ dao động:** Khảo sát mức biến thiên của các chỉ số qua nhiều lần chia ngẫu nhiên. Các fold không độc lập (cùng 101 quan sát) nên std chỉ mang tính tham khảo, không dùng để kiểm định thống kê; E2 là phân tích phụ, không thay thế E0. |
| **S1a_drop_course** | Cấu hình E0 nhưng loại bỏ đặc trưng `What is your course?`. | **Độ nhạy:** Đo mức đóng góp thực hoặc nhiễu chiều dữ liệu do biến phân mảnh 48 hạng mục gây ra. |
| **S1b_course_min_freq5** | Cấu hình E0 với `OneHotEncoder(min_frequency=5)` áp dụng cho cột `Course`. | **Độ nhạy:** Giảm chiều `Course`; hạng mục có tần suất $< 5$ được gộp tự động thành nhóm hiếm bên trong từng train fold. |
| **S2_class_weight_balanced** | Cấu hình E0 bổ sung `class_weight='balanced'`. | **Độ nhạy:** Bù trọng số cho lớp thiểu số `Yes`, kiểm tra khả năng cải thiện `Recall(Yes)`. |
| **S3_plus_anxiety_panic** | Cấu hình E0 đưa thêm 2 biến `Anxiety` và `Panic attack` vào tập đặc trưng. | **Phụ — khác khung nghiên cứu chính:** Đối chứng mức chồng lấn khái niệm đồng diễn; không so sánh trực tiếp với E0. |
| **S4_ordinal_year_cgpa** | Cấu hình E0 nhưng `Your current year of Study` và `What is your CGPA?` dùng `OrdinalEncoder` với thứ tự khai báo tường minh (`year 1<2<3<4`; 5 mức CGPA). | **Độ nhạy:** Kiểm tra xem việc giữ cấu trúc thứ tự và giảm số chiều One-Hot có cải thiện F1/Recall trên mẫu nhỏ hay không. |
| **S5_course_normalized** | Cấu hình E0 nhưng `Course` được ánh xạ qua từ điển chuẩn hóa có kiểm chứng (chỉ gộp biến thể viết hoa/thường và lỗi viết tắt hiển nhiên) trước khi One-Hot. | **Độ nhạy:** Đo đóng góp của việc làm sạch chính tả; đối chiếu với S1b. |
| **S6_threshold_tuning** | Với mỗi (mô hình, outer fold): chọn ngưỡng trên inner-CV 3-fold của tập train (tối đa F2), rồi áp lên outer test. Báo cáo thêm hai chiến lược ngưỡng theo Recall mục tiêu (≥ 0.70; ≥ 0.80). | **Phục vụ RQ3:** Đo đánh đổi Precision–Recall khi ưu tiên Recall lớp `Yes`, không rò rỉ vì ngưỡng không bao giờ chọn trên tập test. |

> **Quy tắc:** Không bao giờ thay kết quả chính (E0) bằng một cấu hình phụ cho điểm cao hơn.
>
> **Bổ sung (S7):** Sau thiết kế ban đầu, nhóm bổ sung thí nghiệm ablation bỏ `Marital status` (± `Course`) theo khuyến nghị của EDA §3.4, chạy bằng `src/ablation_marital.py` trên cùng 5 fold của E0; xem báo cáo thực nghiệm §8.4. Biến này vẫn được kiểm tra thêm qua phân tích sai số bắt buộc ở mục 2.3b.

---

### 2.3 Bộ chỉ số đánh giá và Quy tắc kết luận

#### (a) Hệ thống chỉ số đánh giá (Lớp dương tính: `Yes = 1`)
* **Chỉ số chính — `F1(Yes)`:** Trung bình điều hòa giữa Precision và Recall của lớp `Yes`, cân bằng giữa việc hạn chế cảnh báo nhầm và tránh bỏ sót ca dương tính:
  $$\text{F1(Yes)} = \frac{2 \cdot \text{Precision(Yes)} \cdot \text{Recall(Yes)}}{\text{Precision(Yes)} + \text{Recall(Yes)}}$$
* **Chỉ số đồng chính — `Recall(Yes)`:** Tỷ lệ phát hiện đúng trên tổng số sinh viên thực sự tự khai báo có trầm cảm (giảm thiểu âm tính giả *False Negatives*):
  $$\text{Recall(Yes)} = \frac{TP}{TP + FN}$$
* **Các chỉ số bổ trợ:** `Precision(Yes)`, `Accuracy`, `ROC-AUC` (diện tích dưới đường cong ROC) và `PR-AUC` (diện tích dưới đường cong Precision–Recall, nhạy hơn với lớp thiểu số `Yes`).
* **Quy ước tính toán:** `zero_division=0`; độ lệch chuẩn tính với `ddof=1`.

#### (b) Quy tắc so sánh mô hình và phân tích sai số
1. **Tiêu chuẩn so sánh cặp:** Mọi chỉ số được báo cáo dưới dạng $\text{mean} \pm \text{std}$ (`ddof=1`). Mô hình $A$ chỉ được kết luận là vượt trội hơn mô hình $B$ trong mẫu khi thỏa mãn đồng thời: chênh lệch hiệu năng trung bình lớn hơn độ lệch chuẩn của hiệu số ($\text{mean\_diff} > \text{std\_diff}$) và thắng ở tối thiểu $4/5$ folds ($\text{n\_folds\_better} \ge 4/5$). Kết luận chỉ mang tính liên hệ trong mẫu, không phải khẳng định tổng quát hóa.
2. **Phân tích sai số:**
   * Phân tích **bắt buộc** trên `Marital status`: đối chiếu quy tắc cơ sở "đoán `Yes` nếu `Marital status = Yes`" (chỉ để tham chiếu, không phải mô hình ML; trên toàn mẫu `Precision = 1.000`, `Recall = 0.457`).
   * Phân tích các ca âm tính giả (FN) và dương tính giả (FP) của từng mô hình.
   * Tỷ lệ sai theo nhóm: `Marital status`, `CGPA`, năm học, giới tính và nhóm tuổi (18–19, 20–22, 23–24); các nhóm có $n < 10$ rất bất ổn nên không đưa ra kết luận.
   * Các dòng bị mọi mô hình dự đoán sai, đối chiếu với 5 nhóm dòng (10 dòng) trùng vector đặc trưng — trong đó 2/5 nhóm có nhãn mâu thuẫn — để xem nhãn có thể mâu thuẫn giữa các dòng giống nhau.
3. **Tầm quan trọng đặc trưng:** Sử dụng **Permutation Importance** trên test fold (coi `Course` là một cột nguyên) thay vì impurity importance của Random Forest để tránh thiên lệch đối với biến có nhiều hạng mục như `Course`. Hệ số LR và cây DT (fit trên toàn bộ dữ liệu) chỉ mang tính minh họa. Mọi nhận xét về đặc trưng không được diễn giải theo nghĩa nhân quả.