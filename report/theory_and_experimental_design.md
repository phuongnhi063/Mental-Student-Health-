# SP2: Báo cáo Nghiên cứu và Kết quả Thực nghiệm

> **Đề tài:** Dự đoán Trầm cảm Tự khai báo của Sinh viên bằng Học máy Cổ điển (*Student Depression Self-report Prediction Using Classical Machine Learning*)  
> **Học phần:** Trí tuệ Nhân tạo — Research Track  
> **Bộ dữ liệu:** Kaggle — *Student Mental Health* (`shariful07`, $n = 101$ quan sát $\times$ 11 cột)  
> **Tài liệu và mã nguồn liên quan:** [`report/EDA.md`](EDA.md), [`report/literature_review_methodology.md`](literature_review_methodology.md), [`report/experimental_results.md`](experimental_results.md), [`dataset_info.md`](../dataset_info.md), [`src/`](../src/), [`notebooks/`](../notebooks/), [`results/`](../results/)


> **Nguyên tắc diễn giải bắt buộc:**
> 1. Dữ liệu là **khảo sát cắt ngang (*cross-sectional*), tự khai báo (*self-report*), cỡ mẫu rất nhỏ ($n = 101$)**.
> 2. Nhãn `Do you have Depression?` phản ánh tự đánh giá tại thời điểm khảo sát (**No = 66 [65,35%], Yes = 35 [34,65%]**), **không phải chẩn đoán lâm sàng**; mô hình **không phải công cụ chẩn đoán hay sàng lọc y khoa**.
> 3. Toàn bộ phân tích và trọng số đặc trưng chỉ phản ánh **mối liên hệ thống kê quan sát được trong mẫu**, tuyệt đối **không diễn giải nhân quả**.
> 4. Kết quả chỉ có giá trị trong phạm vi bộ dữ liệu này và **không suy rộng** cho quần thể sinh viên nói chung.

---

## 1. Giới thiệu và Tổng quan Chủ đề

### 1.1 Bối cảnh và tính cấp thiết

Sức khỏe tâm thần ở sinh viên đại học ngày càng được quan tâm trong giáo dục và y tế cộng đồng, song các tập dữ liệu công khai ở cấp độ cá nhân có cấu trúc rõ ràng vẫn còn hạn chế. Trong bối cảnh đó, bộ dữ liệu *Student Mental Health* trên Kaggle [6] ($n = 101$ phản hồi khảo sát, 11 thuộc tính) thường được sử dụng trong nhiều bài báo ứng dụng học máy để dự đoán tình trạng trầm cảm tự khai báo của sinh viên.

Tuy nhiên, việc áp dụng học máy trên dữ liệu khảo sát bảng kích thước nhỏ đặt ra nhiều thách thức phương pháp luận nghiêm trọng: nguy cơ rò rỉ dữ liệu khi tiền xử lý trước lúc chia tập kiểm định, thiên lệch lạc quan (*optimistic bias*) khi đánh giá trên một lần chia train/test cố định, hiện tượng chồng lấn khái niệm (*conceptual overlap / proxy leakage*) khi dùng các triệu chứng tâm lý đồng diễn để dự đoán lẫn nhau, và sự mất cân bằng nhẹ của biến mục tiêu khiến chỉ số Accuracy dễ gây hiểu nhầm. Do đó, cần một quy trình nghiên cứu chặt chẽ, minh bạch, kiểm soát rò rỉ triệt để và báo cáo trung thực giới hạn trên mẫu nhỏ.

### 1.2 Tổng quan các công trình liên quan

Qua khảo sát các công trình ứng dụng học máy trên bộ dữ liệu *Student Mental Health* (Kaggle) và các tập khảo sát sức khỏe tâm thần sinh viên dạng bảng tương đồng (chi tiết tại [`report/literature_review_methodology.md`](literature_review_methodology.md)), 5 nghiên cứu tiêu biểu được tổng hợp dưới đây:

| STT | Nghiên cứu (Năm) | Dữ liệu & Quy mô | Thuật toán chính | Kết quả nổi bật | Hạn chế & Hàm ý cho đề tài |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Geasela và cs. (2024) [1] | Kaggle *Student Mental Health*; bài báo nêu 200 bản ghi (70 ca có vấn đề sức khỏe tâm thần) | Decision Tree (RapidMiner) | Ghi nhận 58/70 sinh viên có vấn đề không tìm đến chuyên gia | Chỉ dùng 1 cây quyết định, không nêu kiểm soát quá khớp hay CV; quy mô 200 khác bản gốc 101 dòng nên không so sánh số liệu trực tiếp |
| 2 | Dodake & Sudake (2025) [2] | Kaggle *Student Mental Health*; dùng CGPA, Anxiety, Panic attack | Random Forest (200 cây, `class_weight` cân bằng), đối chiếu LR, DT, KNN | Random Forest đạt Accuracy 0,89 và F1 0,88 trên 20% test | Dùng `Anxiety` và `Panic attack` làm đặc trưng đầu vào (chồng lấn khái niệm); chỉ chia train/test 80/20 một lần |
| 3 | Hasan, Khatun và cs. (2024) [3] | Khảo sát 150 sinh viên Bangladesh, 32 thuộc tính, 3 lớp | Linear Regression, LR, KNN, DT, Naive Bayes, RF, ExtraTrees, Bagging | Random Forest đạt Accuracy 96,66%, báo cáo thêm ROC | Mẫu nhỏ tự khai báo; nhiều mô hình có $R^2$ huấn luyện bằng 1,0 gợi ý quá khớp; chủ yếu dùng Accuracy |
| 4 | Kakkerla (2025, Preprint) [4] | Cùng bộ Kaggle *Student Mental Health* ($n = 101$, còn 100 sau khi loại 1 dòng thiếu) | LR, RF, XGBoost kèm 5 phương pháp suy luận nhân quả | AUC-ROC 0,52–0,71 (tốt nhất XGBoost); `Marital status` quan trọng nhất (~35%–38%) | Chưa bình duyệt; tập kiểm tra chỉ 20 mẫu; nhấn mạnh vai trò `Marital status` nhất quán với EDA của nhóm |
| 5 | Drira và cs. (2024) [5] | Tổng quan hệ thống (2015–2024) về AI/ML trong sức khỏe tâm thần sinh viên | Tổng hợp nhiều họ thuật toán ML | Phân 4 nhóm ứng dụng; đề xuất khung đánh giá đạo đức (công bằng, riêng tư, minh bạch, giải thích được) | Không đi sâu dữ liệu bảng cỡ nhỏ; củng cố yêu cầu minh bạch, không lạm dụng chẩn đoán và phân tích sai số theo nhóm |

### 1.3 Khoảng trống nghiên cứu và định hướng khắc phục

Đối chiếu 5 công trình trên với đặc điểm thực tế của bộ dữ liệu ($n = 101$) qua phân tích khám phá ([`report/EDA.md`](EDA.md)), đề tài tập trung giải quyết 4 khoảng trống phương pháp luận:

1. **Kiểm soát rò rỉ dữ liệu và thiên lệch lạc quan trên mẫu nhỏ:** Thay vì chia 80/20 một lần như [2], [4], toàn bộ quy trình điền khuyết (`SimpleImputer`), chuẩn hóa (`StandardScaler`) và mã hóa (`OneHotEncoder` / `OrdinalEncoder`) được đóng gói trong `Pipeline` và `ColumnTransformer`, chỉ `fit` trên tập huấn luyện của từng fold, kết hợp đánh giá bằng **Stratified 5-Fold CV (`E0`)**, **Nested CV (`E1`)** và **Repeated Stratified CV 5$\times$10 (`E2`)**.
2. **Loại bỏ rò rỉ khái niệm từ biến đồng diễn và biến đại diện:** Khác với [2], mô hình chính chỉ sử dụng **6 đặc trưng nhân khẩu học và học tập nền tảng**; loại bỏ hoàn toàn biến tìm kiếm điều trị (`Treatment`, proxy mạnh) và tách riêng `Anxiety`, `Panic attack` sang thí nghiệm đối chứng phụ `S3`.
3. **Đánh giá độ nhạy với biến phân mảnh và biến tách biệt mạnh:** Tiến hành chuỗi thí nghiệm độ nhạy cho `What is your course?` (48 giá trị, 38 nhãn đơn lẻ) qua `S1a`, `S1b`, `S5`, thử nghiệm `OrdinalEncoder` qua `S4`, và thực hiện kiểm định ablation bắt buộc trên `Marital status` (`S7`) vì biến này tách hoàn toàn 16/16 ca kết hôn sang nhãn `Yes`.
4. **Ưu tiên chỉ số phù hợp cho lớp thiểu số và phân tích đánh đổi ngưỡng:** Vì lớp `Yes` chỉ chiếm 34,65% (~7 ca mỗi fold trong 5-Fold CV) và `Dummy` đoán toàn `No` đã đạt Accuracy 65,35%, nghiên cứu sử dụng **F1(Yes)** và **Recall(Yes)** làm trọng tâm, kèm phân tích chọn ngưỡng không rò rỉ (`S6`).

---

## 2. Phát biểu Bài toán và Mục tiêu Nghiên cứu

### 2.1 Phát biểu bài toán

Bài toán được xây dựng dưới dạng **phân loại nhị phân có giám sát (*supervised binary classification*)** trên dữ liệu bảng khảo sát.

Cho tập dữ liệu $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$ với $N = 101$ quan sát, trong đó:
- Vector đặc trưng đầu vào $\mathbf{x}_i$ trước mã hóa gồm **6 thuộc tính nền tảng**: `Choose your gender`, `Age`, `What is your course?`, `Your current year of Study`, `What is your CGPA?`, `Marital status` (sau biến đổi qua `ColumnTransformer` trở thành $\tilde{\mathbf{x}}_i \in \mathbb{R}^d$).
- Biến mục tiêu nhị phân $y_i \in \{0, 1\}$ tương ứng với câu trả lời tự khai báo `Do you have Depression?`, với $y = 0$ (`No`, 66 mẫu — 65,35%) và $y = 1$ (`Yes`, 35 mẫu — 34,65%).

Mục tiêu là học hàm ước lượng xác suất $\hat{p}(\mathbf{x}) = P(y = 1 \mid \mathbf{x})$ và ánh xạ sang nhãn dự đoán $\hat{y} \in \{0, 1\}$ thông qua quy trình đánh giá chéo không rò rỉ dữ liệu, nhằm kiểm chứng khả năng nhận diện lớp thiểu số `Yes` bằng các thuật toán học máy cổ điển.

### 2.2 Mục tiêu và câu hỏi nghiên cứu

Nghiên cứu hướng tới đánh giá một cách định lượng và trung thực khả năng dự đoán của học máy cổ điển trên dữ liệu khảo sát cỡ nhỏ thông qua 4 câu hỏi nghiên cứu (**RQ1–RQ4**):

| Mã | Câu hỏi nghiên cứu |
| :--- | :--- |
| **RQ1** | Sáu đặc trưng nhân khẩu học và học tập nền tảng có cung cấp tín hiệu dự đoán vượt qua mô hình cơ sở `Dummy` (`most_frequent`) hay không? |
| **RQ2** | Trong phạm vi mẫu này, mô hình học máy cổ điển nào cho hiệu năng tốt nhất và sự khác biệt giữa các mô hình có vượt quá độ dao động giữa các fold hay không? |
| **RQ3** | Khi ưu tiên `Recall(Yes)` để giảm bỏ sót ca tự khai báo trầm cảm, sự đánh đổi Precision–Recall diễn ra như thế nào và thứ hạng mô hình có thay đổi theo ngưỡng quyết định không? |
| **RQ4** | Những hạn chế nào của dữ liệu (cỡ mẫu $n = 101$, nhãn tự khai báo, biến `Course` phân mảnh, biến `Marital status` tách biệt mạnh, hồ sơ trùng lặp mâu thuẫn nhãn) giới hạn khả năng suy rộng của kết quả? |

### 2.3 Phạm vi nghiên cứu

- **Trong phạm vi:** kiểm tra toàn vẹn và làm sạch dữ liệu chỉ chuẩn hóa định dạng; phân tích khám phá EDA và kiểm định thống kê phi tham số/mẫu nhỏ; xây dựng pipeline tiền xử lý chống rò rỉ; huấn luyện, đánh giá và so sánh 5 mô hình (`Dummy`, `Logistic Regression`, `Decision Tree`, `Random Forest`, `SVM–RBF`); thực hiện các phân tích độ nhạy, ngưỡng quyết định, ablation và phân tích sai số.
- **Ngoài phạm vi:** chẩn đoán hoặc sàng lọc lâm sàng, triển khai ứng dụng thực tế trên người dùng cuối, suy luận nhân quả, mô hình học sâu, dữ liệu chuỗi thời gian hay dữ liệu văn bản phi cấu trúc.

---

## 3. Mô tả và Tiền xử lý Dữ liệu

### 3.1 Tổng quan bộ dữ liệu và mô tả thuộc tính

Bộ dữ liệu nguồn là [`data/raw/Student Mental health.csv`](../data/raw/Student%20Mental%20health.csv) (Kaggle, `shariful07` [6]), gồm **101 dòng $\times$ 11 cột**, không có dòng trùng lặp hoàn toàn, có **1 ô thiếu duy nhất** tại cột `Age` (dòng chỉ số 43, nhãn `No`). Chi tiết mô tả từng cột xem tại [`dataset_info.md`](../dataset_info.md).

| STT | Tên cột gốc | Kiểu (sau đọc) | Đặc điểm giá trị thô | Vai trò trong mô hình chính |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `Timestamp` | chuỗi | Thời điểm nộp biểu mẫu (định dạng ngày–giờ không đồng nhất) | **Loại** (không mang thông tin sức khỏe) |
| 2 | `Choose your gender` | phân loại | `Female` (75; 74,26%), `Male` (26; 25,74%) | **Đặc trưng đầu vào (1/6)** |
| 3 | `Age` | số (`float64`) | 18–24 tuổi; 1 giá trị thiếu (`NaN`) tại dòng 43 | **Đặc trưng đầu vào (2/6)** |
| 4 | `What is your course?` | phân loại | 49 giá trị thô (còn 48 sau `.strip()`), 38 ngành chỉ xuất hiện 1 lần | **Đặc trưng đầu vào (3/6)** |
| 5 | `Your current year of Study` | phân loại | 7 chuỗi viết hoa/thường lẫn lộn (`Year 1`/`year 1`, …) | **Đặc trưng đầu vào (4/6)** |
| 6 | `What is your CGPA?` | phân loại | 5 khoảng điểm (6 chuỗi thô do `'3.50 - 4.00 '` thừa dấu cách cuối) | **Đặc trưng đầu vào (5/6)** |
| 7 | `Marital status` | phân loại | `No` (85; 84,16%), `Yes` (16; 15,84%) | **Đặc trưng đầu vào (6/6)** |
| 8 | `Do you have Depression?` | phân loại | `No` (66; 65,35%), `Yes` (35; 34,65%) | **Biến mục tiêu (`y`: 0 / 1)** |
| 9 | `Do you have Anxiety?` | phân loại | `No` (67), `Yes` (34) | **Loại** (triệu chứng đồng diễn; dùng ở `S3`) |
| 10 | `Do you have Panic attack?` | phân loại | `No` (68), `Yes` (33) | **Loại** (triệu chứng đồng diễn; dùng ở `S3`) |
| 11 | `Did you seek any specialist for a treatment?` | phân loại | `No` (95), `Yes` (6; 6/6 đều có `Depression = Yes`) | **Loại** (proxy mạnh của nhãn, gây rò rỉ khái niệm) |

### 3.2 Quy trình làm sạch dữ liệu bảo toàn tính nguyên vẹn

Hàm `clean_raw_data` trong [`src/preprocessing.py`](../src/preprocessing.py) đọc tệp gốc ở chế độ chỉ đọc (xác minh không đổi bằng mã băm SHA-256) và xuất [`data/processed/student_mental_health_cleaned.csv`](../data/processed/student_mental_health_cleaned.csv) theo nguyên tắc **chỉ chuẩn hóa định dạng, không làm biến đổi ngữ nghĩa và không tạo rò rỉ**:

1. **Làm việc trên bản sao (`df.copy()`)** và cắt khoảng trắng thừa ở tên cột (`df.columns.str.strip()`).
2. **Cắt khoảng trắng thừa ở giá trị chuỗi (`.str.strip()`):** loại bỏ 7 giá trị thừa dấu cách cuối ở `What is your course?` (giảm 49 $\to$ 48 nhãn) và 1 giá trị ở `What is your CGPA?` (`'3.50 - 4.00 '`, giảm 6 $\to$ 5 mức).
3. **Chuẩn hóa chữ thường cột năm học (`.str.lower()`):** đưa `Your current year of Study` từ 7 chuỗi về đúng 4 mức (`year 1`: 43; `year 2`: 26; `year 3`: 24; `year 4`: 8).
4. **Giữ nguyên 1 `NaN` ở cột `Age`:** không điền median trước khi chia CV để tránh rò rỉ thống kê từ tập kiểm định sang tập huấn luyện.
5. **Không gộp thủ công tên ngành `What is your course?`:** giữ nguyên 48 nhãn trong dữ liệu chuẩn để tránh phán đoán chủ quan khi thiếu từ điển ngành chính thức; việc gộp có kiểm chứng được đánh giá riêng trong thí nghiệm độ nhạy `S1b` và `S5`.

### 3.3 Phát hiện chính từ EDA và kiểm định thống kê bổ sung

Các phân tích trong [`report/EDA.md`](EDA.md), [`notebooks/02_eda.ipynb`](../notebooks/02_eda.ipynb) và [`notebooks/06_statistical_analysis.ipynb`](../notebooks/06_statistical_analysis.ipynb) (xem [`results/tables/`](../results/tables/) và [`results/figures/`](../results/figures/)) cho thấy 6 đặc điểm cấu trúc chi phối trực tiếp thiết kế mô hình:

- **Mất cân bằng nhẹ ở nhãn mục tiêu:** `No` = 66 (65,35%) so với `Yes` = 35 (34,65%), tỷ lệ 1,89 : 1 ([`01_target_distribution.png`](../results/figures/01_target_distribution.png)).
- **Mẫu lệch về nhân khẩu học và học lực:** Nữ chiếm 74,26% (75/101), sinh viên năm 1 chiếm 42,57% (43/101), và 90,10% (91/101) có CGPA từ 3,00 trở lên ([`02_05_categorical_distributions.png`](../results/figures/02_05_categorical_distributions.png)).
- **Tuổi (`Age`) phân bố lưỡng đỉnh và không phân biệt nhãn:** Dải tuổi 18–24 có hai đỉnh rõ rệt tại 18 tuổi (32 ca) và 24 tuổi (23 ca), mean $20,53 \pm 2,50$, median $19,0$ [IQR 18–23] ([`06_age_distribution.png`](../results/figures/06_age_distribution.png)). Kiểm định Shapiro–Wilk bác bỏ phân bố chuẩn ở cả hai nhóm nhãn ($W = 0,784$ và $W = 0,787$, đều $p < 0,001$); kiểm định Mann–Whitney U ($U = 1214,5$, $p = 0,569$) cho thấy chưa đủ căn cứ về khác biệt tuổi giữa hai nhóm ([`12_age_vs_depression.png`](../results/figures/12_age_vs_depression.png)).
- **`Course` phân mảnh đuôi dài:** 38/48 ngành (79,2%) chỉ có 1 quan sát (chiếm 37,6% số sinh viên); chỉ 3 ngành có $\ge 10$ mẫu (`BCS`: 18, `Engineering`: 17, `BIT`: 10) ([`07_course_top10.png`](../results/figures/07_course_top10.png), [`16_course_long_tail.png`](../results/figures/16_course_long_tail.png)).
- **Tách biệt hoàn hảo 100% ở `Marital status = Yes`:** Tất cả **16/16 sinh viên khai `Marital status = Yes` đều khai `Depression = Yes`** (100,0% so với 22,4% ở nhóm `No`; Fisher exact $p < 0,001$, Cramér's V $= 0,596 \approx 0,60$, RR quan sát $\approx 4,47$) ([`11_marital_vs_depression.png`](../results/figures/11_marital_vs_depression.png)). Phân rã 16 ca này ([`17_marital_yes_breakdown.png`](../results/figures/17_marital_yes_breakdown.png)) cho thấy họ trải rộng trên toàn dải tuổi 18–24 (kể cả 3 ca 18 tuổi), đủ 4 năm học và cả hai giới (13 nữ, 3 nam) — làm dấy lên nghi vấn về ý nghĩa mã hóa hoặc thiên lệch chọn mẫu và đòi hỏi kiểm chứng ablation bắt buộc (`S7`).
- **Kiểm định liên hệ và trùng lặp hồ sơ:**
  - *Các biến đầu vào khác:* `CGPA` có xu hướng mô tả (2,50–2,99: 3/4 = 75,0%; 3,00–3,49: 19/43 = 44,2%; 3,50–4,00: 13/48 = 27,1%) nhưng Monte Carlo $\chi^2$ (10.000 hoán vị, dùng thay Pearson $\chi^2$ vì 6/10 ô có expected count $< 5$, min expected $= 0,69$) cho $p = 0,051$ (sát ngưỡng, chưa vượt dưới 0,05). `Choose your gender` (Fisher $p = 0,231$, $V = 0,14$) và `Your current year of Study` (Monte Carlo $\chi^2$ $p = 0,486$, $V = 0,16$) không có ý nghĩa thống kê.
  - *Các biến loại trừ:* `Treatment` có 6/6 ca điều trị đều khai `Depression = Yes` (Fisher $p = 0,0013$, $V = 0,35$, RR $= 3,28$, [`15_treatment_vs_depression.png`](../results/figures/15_treatment_vs_depression.png)); `Anxiety` (Fisher $p = 0,008$, $V = 0,27$) và `Panic attack` (Fisher $p = 0,016$, $V = 0,25$) đồng diễn mạnh với trầm cảm ([`13_comorbid_heatmaps.png`](../results/figures/13_comorbid_heatmaps.png)).
  - *Đa cộng tuyến giữa 6 đặc trưng:* Mọi cặp Feature–Feature đều có Cramér's V $\le 0,42$ ([`cramers_v_matrix.csv`](../results/tables/cramers_v_matrix.csv), [`14_cramers_v_heatmap.png`](../results/figures/14_cramers_v_heatmap.png)), không có đa cộng tuyến nghiêm trọng.
  - *Trùng vector đặc trưng:* Có **5 nhóm gồm 10 dòng** trùng hệt nhau trên cả 6 đặc trưng ([`duplicate_feature_groups.csv`](../results/tables/duplicate_feature_groups.csv)), trong đó **2 nhóm có nhãn mâu thuẫn** (dòng `[54, 61]` và `[20, 82]`), đặt ra **trần hiệu năng bất khả kháng** dưới 1,0 cho mọi mô hình.

### 3.4 Quy trình tiền xử lý chống rò rỉ trong Pipeline

Để đảm bảo không có thông tin nào từ tập kiểm định rò rỉ vào quá trình biến đổi dữ liệu, toàn bộ các bước tiền xử lý được đóng gói trong `ColumnTransformer` và `Pipeline` ([`src/pipelines.py`](../src/pipelines.py)), chỉ gọi `.fit()` trên **train fold** của từng vòng chia:

```text
X (101 × 6) ──► ColumnTransformer (fit CHỈ trên train fold)
                  ├── Nhánh biến số [Age]:
                  │     SimpleImputer(strategy="median") ──► StandardScaler() [cho LR, SVM]
                  └── Nhánh biến phân loại [gender, course, year, CGPA, marital]:
                        SimpleImputer(strategy="most_frequent") ──► OneHotEncoder(handle_unknown="ignore")
            ──► Classifier (Dummy / LR / DT / RF / SVM)
```

Toàn bộ 10 bài kiểm tra chống rò rỉ (C1–C10) trong [`notebooks/03_pipeline_leakage_check.ipynb`](../notebooks/03_pipeline_leakage_check.ipynb) đều đạt (**PASS**), xác nhận median của `Age`, tham số chuẩn hóa và từ điển danh mục của `OneHotEncoder` thay đổi độc lập theo từng train fold và xử lý an toàn các nhãn ngành hiếm chưa từng gặp ở validation fold.

Ngoài cấu hình chính (`onehot`), 4 biến thể tiền xử lý được thiết kế để kiểm định độ nhạy một cách có kiểm soát:
- `S1a`: loại bỏ cột `What is your course?`.
- `S1b`: áp dụng `OneHotEncoder(min_frequency=5, handle_unknown="infrequent_if_exist")` riêng cho cột `Course`.
- `S4`: thay One-Hot bằng `OrdinalEncoder` (và `StandardScaler` cho LR/SVM) trên `Your current year of Study` và `What is your CGPA?` theo thứ tự khai báo tường minh trong [`src/config.py`](../src/config.py) (`year 1 < 2 < 3 < 4` và 5 khoảng CGPA từ `0 - 1.99` đến `3.50 - 4.00`), không học thứ tự từ nhãn.
- `S5`: áp dụng `CourseNormalizer` (ánh xạ từ điển tĩnh các lỗi viết hoa/thường và lỗi chính tả hiển nhiên như `Engine`/`engin` $\to$ `Engineering`, `Law` $\to$ `Laws`, giảm 48 $\to$ 38 nhãn; xuất log tại [`course_normalization_log.csv`](../results/tables/course_normalization_log.csv)) bên trong Pipeline trước khi One-Hot.

---

## 4. Cơ sở Lý thuyết và Phương pháp Cuối cùng

### 4.1 Lý giải lựa chọn hệ thống mô hình đối chiếu

Do dữ liệu hỗn hợp (1 biến số rời rạc + 5 biến phân loại) và kích thước rất nhỏ ($n = 101$), đề tài không chọn đơn lẻ một thuật toán mà thiết lập hệ thống gồm **1 mốc sàn tối thiểu** và **4 mô hình học máy cổ điển** đại diện cho 4 họ thuật toán khác nhau (tuyến tính, biên phi tuyến kernel, cây đơn lẻ, tổ hợp bagging):

| Tiêu chí | Dummy (`most_frequent`) | Logistic Regression (LR) | SVM (RBF Kernel) | Decision Tree (DT) | Random Forest (RF) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Cơ chế** | Luôn dự đoán lớp đa số (`No`) | Tuyến tính trên log-odds + hàm Sigmoid + phạt $L_2$ | Siêu phẳng tối đa lề trong không gian hạt nhân RBF | Chia đệ quy trực giao theo Gini Impurity | Bagging 300 cây quyết định trên mẫu bootstrap |
| **Biểu diễn quan hệ** | Không dùng đặc trưng | Cộng tính tuyến tính | Phi tuyến trơn | Phi tuyến dạng luật bậc thang (*If–Else*) | Phi tuyến phức tạp, giảm phương sai nhờ trung bình hóa |
| **Yêu cầu chuẩn hóa** | Không | **Có** (`StandardScaler`) | **Có** (`StandardScaler`) | Không | Không |
| **Tính giải thích** | Mốc sàn (*lower bound*) | **Cao** (hệ số $\beta_j$) | **Thấp** (không gian kernel) | **Cao** (trực quan cây luật) | **Trung bình** (dùng Permutation Importance) |

### 4.2 Nguyên lý toán học của các thuật toán

1. **Dummy Classifier (`strategy="most_frequent"`):** Không sử dụng $\mathbf{X}$, luôn gán $\hat{y} = 0$ (`No`). Với `zero_division=0`, `Precision(Yes)` $= 0$ và `F1(Yes)` $= 0$; Accuracy xấp xỉ tỷ lệ lớp đa số ($\approx 0,653$) và ROC-AUC $= 0,500$. Đây là mốc sàn bắt buộc mà mọi mô hình có tín hiệu đều phải vượt qua.
2. **Logistic Regression (LR):** Biểu diễn log-odds dưới dạng $z = w_0 + \mathbf{w}^T \tilde{\mathbf{x}}$ và ước lượng xác suất hậu nghiệm qua hàm Sigmoid $\hat{p}(\tilde{\mathbf{x}}) = \sigma(z) = \frac{1}{1 + e^{-z}}$. Tham số $(\mathbf{w}, w_0)$ tối thiểu hóa hàm mất mát Binary Cross-Entropy kèm điều chuẩn $L_2$ theo dạng của `scikit-learn`:
   $$\mathcal{L}_{L2}(\mathbf{w}, w_0) = \frac{1}{2}\|\mathbf{w}\|_2^2 - C \sum_{i=1}^{N_{\text{train}}} \left[ y_i \ln \hat{p}(\tilde{\mathbf{x}}_i) + (1 - y_i) \ln \big(1 - \hat{p}(\tilde{\mathbf{x}}_i)\big) \right]$$
   trong đó $C > 0$ là nghịch đảo cường độ điều chuẩn ($C = 1,0$ ở cấu hình chính E0).
3. **Support Vector Machine (SVM — RBF Kernel):** Tìm siêu phẳng $\mathbf{w}^T\phi(\tilde{\mathbf{x}}) + b = 0$ tối đa hóa lề hình học với biến bù $\xi_i \ge 0$ và $y'_i \in \{-1, +1\}$:
   $$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2}\|\mathbf{w}\|_2^2 + C\sum_{i=1}^{N_{\text{train}}} \xi_i \quad \text{sao cho } y'_i\big(\mathbf{w}^T\phi(\tilde{\mathbf{x}}_i) + b\big) \ge 1 - \xi_i,\; \xi_i \ge 0$$
   thông qua hàm nhân Radial Basis Function $K(\tilde{\mathbf{x}}_i, \tilde{\mathbf{x}}_j) = \exp\big(-\gamma\|\tilde{\mathbf{x}}_i - \tilde{\mathbf{x}}_j\|_2^2\big)$ với $\gamma = \text{scale}$, $C = 1,0$. Để xuất xác suất phục vụ tính ROC-AUC, PR-AUC và điều chỉnh ngưỡng, bộ phân loại được bọc trong `CalibratedClassifierCV(method='sigmoid')` (Platt scaling nội bộ trên tập huấn luyện của fold).
4. **Decision Tree (DT):** Phân hoạch không gian đặc trưng bằng cách chọn cặp đặc trưng–ngưỡng làm giảm tối đa độ hỗn loạn Gini Impurity tại nút $m$:
   $$G(m) = 1 - \sum_{k \in \{0, 1\}} p_{m,k}^2$$
   Ràng buộc chặt `max_depth=3`, `min_samples_leaf=3` nhằm hạn chế học thuộc nhiễu trên $n = 101$.
5. **Random Forest (RF):** Huấn luyện $B = 300$ cây quyết định độc lập trên các mẫu bootstrap, tại mỗi nút chia xét ngẫu nhiên $\sqrt{d}$ đặc trưng (`max_features='sqrt'`), và lấy trung bình xác suất dự đoán $\hat{p}_{\text{RF}}(\tilde{\mathbf{x}}) = \frac{1}{B}\sum_{b=1}^{B}\hat{p}_b(\tilde{\mathbf{x}})$. Cấu hình ràng buộc độ sâu `max_depth=3`, `min_samples_leaf=3`. Để tránh thiên lệch của impurity importance đối với biến nhiều hạng mục (`Course`), mức độ quan trọng được đánh giá bằng **Permutation Importance** trên test fold với `Course` là một cột nguyên.

### 4.3 Cơ sở lý thuyết về Cross-Validation phân tầng và Nested CV

- **Stratified $K$-Fold Cross-Validation ($K = 5$):** Với $n = 101$ và 35 ca `Yes`, mỗi fold kiểm định chỉ có ~20 mẫu (~7 ca `Yes`). Chia phân tầng (`StratifiedKFold`) bảo toàn tỷ lệ ~65,35% / 34,65% trên cả 5 fold, tránh trường hợp fold kiểm định mất cân bằng nghiêm trọng.
- **Nested Cross-Validation:** Việc chọn siêu tham số bằng `GridSearchCV` và báo cáo kết quả trên cùng một vòng CV sẽ tạo ra thiên lệch lạc quan (*optimistic bias*). Nested CV tách biệt vòng ngoài (*outer loop*, 5 folds) chỉ để ước lượng hiệu năng tổng quát hóa, còn vòng trong (*inner loop*, `StratifiedKFold(3)`) thực hiện tìm kiếm lưới tối ưu `F1(Yes)` hoàn toàn bên trong phần dữ liệu huấn luyện của từng outer fold. Trên cỡ mẫu $n = 101$, mỗi inner-validation chỉ chứa khoảng 9 ca `Yes` nên tham số tối ưu chọn được có độ bất ổn cao; do đó `E1` đóng vai trò ước lượng ít thiên lệch hơn để kiểm chứng `E0`.

### 4.4 Phương pháp cuối cùng

Phương pháp chuẩn cuối cùng (**`E0_main`**) được xác lập theo nguyên tắc **chốt cấu hình trước khi đánh giá và không thay đổi kết quả chính bằng cấu hình phụ cho điểm cao hơn**:
- **Đặc trưng:** 6 biến nhân khẩu học và học tập nền tảng (`gender`, `Age`, `course`, `year`, `CGPA`, `marital status`).
- **Tiền xử lý trong Pipeline:** `SimpleImputer(median)` (+ `StandardScaler` cho LR, SVM) với `Age`; `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown='ignore')` cho 5 biến phân loại (thử nghiệm `OrdinalEncoder` ở `S4` và chuẩn hóa `Course` ở `S5` không cải thiện điểm số nên giữ One-Hot làm cấu hình chuẩn).
- **Mô hình chủ lực và chiến lược ngưỡng:** `LogisticRegression` (`C=1.0`, `L2`) và `SVM-RBF` (`CalibratedClassifierCV`) là hai mô hình có cân bằng tốt nhất giữa `F1(Yes)`, `Recall(Yes)`, `ROC-AUC` và `PR-AUC`, được đối chiếu cùng `DecisionTree`, `RandomForest` và `Dummy`. Để đáp ứng bài toán ưu tiên không bỏ sót ca dương tính (**RQ3**), phương pháp bổ sung bước chọn ngưỡng quyết định không rò rỉ trên inner-CV (`S6`) cho `LR` và `SVM`.

---

## 5. Thiết kế và Cấu hình Thực nghiệm

### 5.1 Hệ thống các thí nghiệm

Toàn bộ thực nghiệm gồm **11 kịch bản**: 3 kịch bản cốt lõi (`E0–E2`), 7 kịch bản độ nhạy/ngữ cảnh (`S1a–S6`) trong [`src/train.py`](../src/train.py) và 1 kịch bản ablation (`S7`) trong [`src/ablation_marital.py`](../src/ablation_marital.py). Mọi thí nghiệm trừ `E2` sử dụng **cùng bộ 5 phân vùng** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.

| ID | Cấu hình | Vai trò |
| :--- | :--- | :--- |
| **`E0_main`** | 5-Fold Stratified CV, 6 biến, One-Hot, siêu tham số cố định | **Kết quả chính** |
| **`E1_nested`** | Nested CV (outer = 5 fold của E0, inner = 3 fold), `GridSearchCV` tối ưu `F1(Yes)` | **Tuning không rò rỉ**, ước lượng ít thiên lệch |
| **`E2_repeated`** | `RepeatedStratifiedKFold(n_splits=5, n_repeats=10)` = 50 fold, cấu hình E0 | **Đo độ dao động** qua nhiều lần chia (chú ý: 50 fold không độc lập) |
| **`S1a_drop_course`** | E0 nhưng loại bỏ `What is your course?` | Độ nhạy: đo tác động của biến phân mảnh 48 nhãn |
| **`S1b_course_min_freq5`** | E0 nhưng `Course` dùng `OneHotEncoder(min_frequency=5)` | Độ nhạy: gộp nhóm hiếm tự động trong từng train fold |
| **`S2_class_weight_balanced`** | E0 nhưng bật `class_weight='balanced'` | Độ nhạy: bù trọng số lớp thiểu số `Yes` |
| **`S3_plus_anxiety_panic`** | E0 cộng thêm `Anxiety` và `Panic attack` | **Phụ — khác khung chính**; đối chứng mức chồng lấn khái niệm |
| **`S4_ordinal_year_cgpa`** | E0 nhưng `Year` và `CGPA` dùng `OrdinalEncoder` | Độ nhạy: giữ cấu trúc thứ tự, giảm số chiều |
| **`S5_course_normalized`** | E0 nhưng `Course` qua `CourseNormalizer` (48 $\to$ 38 nhãn) | Độ nhạy: đo hiệu quả của làm sạch chính tả có kiểm chứng |
| **`S6_threshold_tuning`** | Chọn ngưỡng trên inner-CV 3-fold của train fold (tối đa `F2`; mục tiêu Recall $\ge 0,70$ và $\ge 0,80$) | **Phục vụ RQ3**: đánh đổi Precision–Recall không rò rỉ |
| **`S7_ablation_marital`** | 3 kịch bản (A: đủ 6 biến; B: bỏ `Marital status`; C: bỏ `Marital status` + `Course`) trên 5-fold E0 và Repeated 5$\times$10 | **Kiểm chứng bắt buộc từ EDA**: đo mức phụ thuộc vào biến tách biệt 100% |

### 5.2 Cấu hình siêu tham số

Thông số đầy đủ được lưu trong [`results/ml/tables/run_config.json`](../results/ml/tables/run_config.json):

| Mô hình | Cấu hình cố định (`E0` và `S1–S7`) | Không gian tìm kiếm ở `E1_nested` (`PARAM_GRIDS_E1`) |
| :--- | :--- | :--- |
| **Dummy** | `strategy='most_frequent'` | Không tuning |
| **LogisticRegression** | `C=1.0`, `l1_ratio=0.0` ($L_2$), `solver='lbfgs'`, `max_iter=1000`, `random_state=42` | `clf__C`: `[0.1, 1, 10]` |
| **DecisionTree** | `criterion='gini'`, `max_depth=3`, `min_samples_leaf=3`, `random_state=42` | `clf__max_depth`: `[2, 3, 4]`; `clf__min_samples_leaf`: `[1, 3, 5]` |
| **RandomForest** | `n_estimators=300`, `max_depth=3`, `min_samples_leaf=3`, `max_features='sqrt'`, `random_state=42`, `n_jobs=1` | `clf__max_depth`: `[3, None]`; `clf__min_samples_leaf`: `[1, 3]` |
| **SVM** | `CalibratedClassifierCV(SVC(kernel='rbf', C=1.0, gamma='scale'), method='sigmoid')` | `clf__estimator__C`: `[0.1, 1, 10]` |

### 5.3 Bộ chỉ số đánh giá và quy tắc kết luận

- **Chỉ số chính:** `F1(Yes)` — trung bình điều hòa giữa Precision và Recall của lớp dương `Yes = 1`.
- **Chỉ số đồng chính:** `Recall(Yes)` — tỷ lệ phát hiện đúng trên tổng số ca `Yes` (phục vụ RQ3).
- **Chỉ số phụ:** `Precision(Yes)`, `Accuracy`, `ROC-AUC`, `PR-AUC` (`average_precision_score`), và `F2(Yes)` riêng cho mục tiêu ưu tiên Recall ở `S6`.
- **Quy ước tính toán:** `zero_division=0`, độ lệch chuẩn mẫu tính với `ddof=1`.
- **Quy tắc kết luận so sánh cặp:** Mô hình $A$ chỉ được xem là vượt trội hơn mô hình $B$ trong mẫu khi thỏa đồng thời hai điều kiện: (i) $|\text{mean\_diff}| > \text{std\_diff}$ và (ii) thắng ở tối thiểu **4/5 folds** (`n_folds_better >= 4`).

### 5.4 Môi trường thực thi và tái lập

Mọi kết quả trong báo cáo được trích xuất trực tiếp từ các tệp CSV do [`src/train.py`](../src/train.py) và [`src/ablation_marital.py`](../src/ablation_marital.py) sinh ra tại [`results/ml/tables/`](../results/ml/tables/) với hạt giống ngẫu nhiên cố định `SEED = 42`. Môi trường chạy chuẩn: Python `3.14.6`, `scikit-learn 1.9.1`, `pandas 3.1.1`, `numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`. Chạy lại toàn bộ qua `python src/run_all.py --full` và `python src/ablation_marital.py` cho kết quả tái lập hoàn toàn.

---

## 6. Kết quả Thực nghiệm

### 6.1 Kết quả chính E0 (Stratified 5-Fold CV)

Bảng dưới đây tổng hợp hiệu năng `mean ± std` của 5 mô hình trong thí nghiệm chuẩn `E0_main` ([`metrics_summary.csv`](../results/ml/tables/metrics_summary.csv)):

| Mô hình | Accuracy | Precision(Yes) | Recall(Yes) | F1(Yes) | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dummy** (`most_frequent`) | 0,653 $\pm$ 0,007 | 0,000 $\pm$ 0,000 | 0,000 $\pm$ 0,000 | 0,000 $\pm$ 0,000 | 0,500 $\pm$ 0,000 | 0,347 $\pm$ 0,007 |
| **LogisticRegression** | 0,812 $\pm$ 0,074 | 0,914 $\pm$ 0,192 | **0,543 $\pm$ 0,120** | **0,666 $\pm$ 0,111** | **0,806 $\pm$ 0,117** | **0,814 $\pm$ 0,094** |
| **SVM** (RBF, calibrated) | 0,802 $\pm$ 0,094 | 0,900 $\pm$ 0,224 | **0,543 $\pm$ 0,120** | 0,659 $\pm$ 0,120 | 0,776 $\pm$ 0,069 | 0,809 $\pm$ 0,073 |
| **DecisionTree** | **0,812 $\pm$ 0,038** | **1,000 $\pm$ 0,000** | 0,457 $\pm$ 0,120 | 0,620 $\pm$ 0,117 | 0,760 $\pm$ 0,099 | 0,699 $\pm$ 0,089 |
| **RandomForest** | **0,812 $\pm$ 0,038** | **1,000 $\pm$ 0,000** | 0,457 $\pm$ 0,120 | 0,620 $\pm$ 0,117 | 0,726 $\pm$ 0,072 | 0,734 $\pm$ 0,060 |

*(Minh họa trực quan: [`01_confusion_matrices_e0.png`](../results/ml/figures/01_confusion_matrices_e0.png), [`02_roc_pr_oof_e0.png`](../results/ml/figures/02_roc_pr_oof_e0.png), [`03_metrics_by_fold_e0.png`](../results/ml/figures/03_metrics_by_fold_e0.png)).*

**Nhận xét định lượng:**
- Theo `F1(Yes)` trung bình: `LogisticRegression` (0,666) > `SVM` (0,659) > `DecisionTree` = `RandomForest` (0,620) > `Dummy` (0,000).
- Theo `Recall(Yes)` trung bình: `LogisticRegression` = `SVM` (0,543) > `DecisionTree` = `RandomForest` (0,457) > `Dummy` (0,000).
- **Hiện tượng `DecisionTree` trùng `RandomForest`:** Hai mô hình cây cho Accuracy (0,812), Precision(Yes) (1,000), Recall(Yes) (0,457) và F1(Yes) (0,620) giống hệt nhau trên cả 5 fold vì dự đoán nhãn nhị phân trùng 100% — cả hai chỉ dự đoán `Yes` cho đúng 16 sinh viên có `Marital status = Yes` (16 TP, 0 FP, 19 FN). Chúng chỉ khác nhau ở điểm xác suất đầu ra (`ROC-AUC` 0,760 vs 0,726; `PR-AUC` 0,699 vs 0,734).

### 6.2 Kết quả Nested CV (E1) và tham số tối ưu

Kết quả `E1_nested` so với `E0_main` ([`metrics_summary.csv`](../results/ml/tables/metrics_summary.csv), [`best_params.csv`](../results/ml/tables/best_params.csv), hình [`04_model_comparison_e0_e1.png`](../results/ml/figures/04_model_comparison_e0_e1.png)):

| Mô hình | F1(Yes) E0 | F1(Yes) E1 | Recall(Yes) E1 | ROC-AUC E0 | ROC-AUC E1 | Tham số chọn qua 5 outer fold (E1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **LogisticRegression** | 0,666 $\pm$ 0,111 | 0,626 $\pm$ 0,136 | 0,571 $\pm$ 0,175 | 0,806 | **0,817** | `C=1` (2 fold), `C=10` (3 fold) |
| **SVM** | 0,659 $\pm$ 0,120 | **0,628 $\pm$ 0,154** | 0,514 $\pm$ 0,163 | 0,776 | 0,780 | `C=0.1` (3 fold), `C=1` (2 fold) |
| **RandomForest** | 0,620 $\pm$ 0,117 | 0,620 $\pm$ 0,156 | 0,543 $\pm$ 0,212 | 0,726 | 0,756 | `max_depth=3, min_leaf=1` (1 fold); `None, 1` (4 fold) |
| **DecisionTree** | 0,620 $\pm$ 0,117 | 0,600 $\pm$ 0,129 | 0,486 $\pm$ 0,128 | 0,760 | 0,697 | `depth=4, leaf=1` (3 fold); `4, 5` (1); `2, 1` (1) |

Khi loại bỏ thiên lệch chọn mô hình nhờ Nested CV, `F1(Yes)` của LR (0,666 $\to$ 0,626) và SVM (0,659 $\to$ 0,628) giảm nhẹ và gần như san bằng nhau, đồng thời độ lệch chuẩn tăng lên (0,136–0,156) do mỗi inner-CV chỉ có khoảng 9 ca `Yes` khiến việc chọn siêu tham số dao động mạnh giữa các fold.

### 6.3 Kết quả Repeated Stratified CV 5$\times$10 (E2)

Kết quả trung bình qua 50 fold của `E2_repeated` ([`metrics_repeated_summary.csv`](../results/ml/tables/metrics_repeated_summary.csv), hình [`05_repeated_cv_distribution.png`](../results/ml/figures/05_repeated_cv_distribution.png)):

| Mô hình | Accuracy | Precision(Yes) | Recall(Yes) | F1(Yes) (mean $\pm$ std 50 fold) | Std giữa 10 lần lặp | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** | **0,825** | 0,900 | **0,529** | **0,647 $\pm$ 0,217** | 0,037 | **0,829** | **0,822** |
| **SVM** | 0,817 | 0,901 | 0,523 | 0,640 $\pm$ 0,197 | 0,044 | 0,794 | 0,811 |
| **RandomForest** | 0,810 | **0,940** | 0,451 | 0,598 $\pm$ 0,200 | 0,024 | 0,773 | 0,770 |
| **DecisionTree** | 0,775 | 0,807 | 0,471 | 0,573 $\pm$ 0,199 | 0,035 | 0,737 | 0,686 |

*(Lưu ý: các fold của 10 lần lặp không độc lập về mặt thống kê vì lấy lại trên cùng 101 quan sát; độ lệch chuẩn ~0,20 phản ánh độ nhạy lớn của metric trước từng phân vùng ngẫu nhiên).*

### 6.4 Kết quả phân tích độ nhạy và biến thể tiền xử lý (S1–S5)

Bảng dưới tổng hợp `F1(Yes)`, `Recall(Yes)` và `ROC-AUC` của các thí nghiệm phụ `S1a`, `S1b`, `S2`, `S3`, `S4`, `S5` so với chuẩn `E0` ([`metrics_summary.csv`](../results/ml/tables/metrics_summary.csv), hình [`06_sensitivity.png`](../results/ml/figures/06_sensitivity.png)):

| Thí nghiệm | LR (F1 / Rec / AUC) | SVM (F1 / Rec / AUC) | DT (F1 / Rec / AUC) | RF (F1 / Rec / AUC) | Nhận xét chính |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`E0_main`** (chuẩn) | 0,666 / 0,543 / 0,806 | 0,659 / 0,543 / 0,776 | 0,620 / 0,457 / 0,760 | 0,620 / 0,457 / 0,726 | Mốc đối chiếu chính |
| **`S1a_drop_course`** | 0,633 / 0,486 / 0,821 | **0,696 / 0,600 / 0,754** | 0,620 / 0,457 / 0,761 | 0,620 / 0,457 / 0,808 | Bỏ `Course` làm SVM tăng F1 (+0,037) nhưng LR giảm (-0,033); RF tăng AUC (0,726 $\to$ 0,808) |
| **`S1b_course_min_freq5`** | 0,654 / 0,543 / 0,780 | 0,654 / 0,543 / 0,717 | 0,628 / 0,486 / 0,744 | 0,609 / 0,457 / 0,744 | Gộp ngành hiếm `min_freq=5` cho điểm gần tương đương E0 (chênh $\le 0,012$) |
| **`S2_class_weight_balanced`** | 0,651 / **0,657** / 0,808 | 0,633 / 0,543 / 0,805 | 0,608 / **0,714** / 0,776 | 0,621 / 0,543 / 0,770 | Nâng `Recall(Yes)` của LR (+0,114) và DT (+0,257) nhưng giảm Precision và Accuracy (DT rơi xuống 0,663) |
| **`S4_ordinal_year_cgpa`** | 0,635 / 0,514 / 0,786 | 0,659 / 0,543 / 0,748 | 0,620 / 0,457 / 0,751 | 0,620 / 0,457 / 0,709 | `OrdinalEncoder` không cải thiện điểm; LR giảm F1 (-0,031) và tăng std (0,111 $\to$ 0,150) |
| **`S5_course_normalized`** | 0,659 / 0,543 / 0,797 | 0,647 / 0,543 / 0,767 | 0,620 / 0,457 / 0,754 | 0,620 / 0,457 / 0,734 | Giảm 48 $\to$ 38 nhãn giúp nhất quán dữ liệu, chênh điểm không đáng kể ($\le 0,012$) |
| *`S3_plus_anxiety_panic`* *(khung phụ)* | *0,677 / 0,600 / 0,844* | *0,703 / 0,600 / 0,815* | *0,604 / 0,514 / 0,798* | *0,620 / 0,457 / 0,797* | *Khác bài toán chính; tăng hiệu năng do đồng diễn triệu chứng* |

### 6.5 Kết quả tối ưu ngưỡng quyết định (S6 — phục vụ RQ3)

Ngưỡng quyết định được chọn trên inner-CV 3-fold của từng train fold và áp lên outer test fold ([`metrics_threshold_summary.csv`](../results/ml/tables/metrics_threshold_summary.csv), hình [`11_threshold_curves.png`](../results/ml/figures/11_threshold_curves.png)):

| Mô hình | Chiến lược ngưỡng | Ngưỡng TB | Precision(Yes) | Recall(Yes) | F1(Yes) | F2(Yes) | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** | Cố định 0,50 (E0) | 0,500 | 0,914 | 0,543 | **0,666** | 0,584 | **0,812** |
| **LogisticRegression** | Tối đa F2 (inner-CV) | 0,194 | 0,461 | 0,829 | 0,570 | 0,693 | 0,553 |
| **LogisticRegression** | Recall mục tiêu $\ge 0,70$ | 0,340 | 0,720 | 0,657 | 0,642 | 0,643 | 0,742 |
| **LogisticRegression** | Recall mục tiêu $\ge 0,80$ | 0,256 | 0,510 | 0,800 | 0,606 | **0,703** | 0,642 |
| **SVM** | Cố định 0,50 (E0) | 0,500 | 0,900 | 0,543 | 0,659 | 0,581 | 0,802 |
| **SVM** | Tối đa F2 (inner-CV) | 0,100 | 0,352 | **0,943** | 0,510 | **0,703** | 0,377 |
| **SVM** | **Recall mục tiêu $\ge 0,70$** | **0,284** | 0,702 | **0,714** | **0,690** | 0,700 | 0,771 |
| **SVM** | Recall mục tiêu $\ge 0,80$ | 0,184 | 0,509 | 0,800 | 0,607 | 0,702 | 0,622 |
| **DecisionTree** | Recall mục tiêu $\ge 0,70$ | 0,302 | 0,613 | 0,657 | 0,603 | 0,626 | 0,693 |
| **RandomForest** | Recall mục tiêu $\ge 0,70$ | 0,300 | 0,449 | 0,686 | 0,527 | 0,605 | 0,573 |

Hạ ngưỡng quyết định nâng `Recall(Yes)` rõ rệt nhưng đánh đổi bằng `Precision(Yes)` và `Accuracy`. Đáng chú ý, `SVM` ở ngưỡng `Recall >= 0.70` (ngưỡng trung bình 0,284) đạt `F1(Yes)` = **0,690** và `Recall(Yes)` = **0,714**, vượt qua `LogisticRegression` ở cùng chiến lược (0,642) và thậm chí cao hơn cả `LR` tại ngưỡng 0,5 (0,666). Ngược lại, tối đa F2 thuần túy đẩy ngưỡng xuống quá thấp (0,100–0,194), làm Accuracy tụt xuống 0,377–0,553 do dự đoán `Yes` tràn lan.

### 6.6 Kết quả Ablation `Marital status` (S7)

Kết quả chạy [`src/ablation_marital.py`](../src/ablation_marital.py) trên cùng 5 fold với E0 ([`ablation_marital_summary.csv`](../results/ml/tables/ablation_marital_summary.csv)) và trên Repeated CV 5$\times$10 ([`ablation_marital_repeated_summary.csv`](../results/ml/tables/ablation_marital_repeated_summary.csv)):

| Kịch bản (5-Fold CV) | Mô hình | F1(Yes) (mean $\pm$ std) | Recall(Yes) | ROC-AUC (mean $\pm$ std) |
| :--- | :--- | :---: | :---: | :---: |
| **A — Đủ 6 biến ($\equiv$ E0)** | `LogisticRegression` | 0,666 $\pm$ 0,111 | 0,543 | 0,806 $\pm$ 0,117 |
| **A — Đủ 6 biến ($\equiv$ E0)** | `SVM` | 0,659 $\pm$ 0,120 | 0,543 | 0,776 $\pm$ 0,069 |
| **A — Đủ 6 biến ($\equiv$ E0)** | `DecisionTree` / `RandomForest` | 0,620 $\pm$ 0,117 | 0,457 | 0,760 / 0,726 |
| **B — Bỏ `Marital status`** | `LogisticRegression` | **0,196 $\pm$ 0,226** | 0,171 | **0,526 $\pm$ 0,200** |
| **B — Bỏ `Marital status`** | `DecisionTree` | 0,213 $\pm$ 0,168 | 0,171 | 0,513 $\pm$ 0,160 |
| **B — Bỏ `Marital status`** | `SVM` | 0,098 $\pm$ 0,135 | 0,086 | 0,352 $\pm$ 0,188 |
| **B — Bỏ `Marital status`** | `RandomForest` | 0,000 $\pm$ 0,000 | 0,000 | 0,465 $\pm$ 0,144 |
| **C — Bỏ `Marital status` + `Course`** | `LogisticRegression` | 0,207 $\pm$ 0,132 | 0,171 | 0,562 $\pm$ 0,147 |
| **C — Bỏ `Marital status` + `Course`** | `DecisionTree` | 0,161 $\pm$ 0,171 | 0,114 | 0,531 $\pm$ 0,176 |
| **C — Bỏ `Marital status` + `Course`** | `SVM` | 0,050 $\pm$ 0,112 | 0,057 | 0,451 $\pm$ 0,169 |
| **C — Bỏ `Marital status` + `Course`** | `RandomForest` | 0,036 $\pm$ 0,081 | 0,029 | 0,534 $\pm$ 0,130 |

Trên Repeated CV 5$\times$10, `F1(Yes)` của `LogisticRegression` giảm từ **0,647** (A) xuống **0,232** (B) và **0,208** (C); `ROC-AUC` giảm từ **0,829** (A) xuống **0,581** (B) và **0,585** (C). Điều này chứng minh **gần như toàn bộ tín hiệu dự đoán trong E0 đến từ một mình `Marital status`**; 5 biến còn lại không mang tín hiệu phân biệt đáng kể trong mẫu này.

### 6.7 Phân tích sai số và tầm quan trọng đặc trưng

- **Lỗi âm tính giả (FN) và dương tính giả (FP) trong E0:**
  - `LogisticRegression` ([`error_fn_LogisticRegression.csv`](../results/ml/tables/error_fn_LogisticRegression.csv), [`error_fp_LogisticRegression.csv`](../results/ml/tables/error_fp_LogisticRegression.csv)): ghi nhận **16 FN** và **3 FP** (cả 3 FP đều ở fold 1, đều là `Female`, `Engineering`, `year 1`, `Marital status = No`).
  - `RandomForest` / `DecisionTree` ([`error_fn_RandomForest.csv`](../results/ml/tables/error_fn_RandomForest.csv), [`error_fp_RandomForest.csv`](../results/ml/tables/error_fp_RandomForest.csv)): **19 FN** (chính là toàn bộ 19 ca `Depression = Yes` nhưng `Marital status = No`) và **0 FP**.
- **Các dòng bị mọi mô hình dự đoán sai ([`error_consistent.csv`](../results/ml/tables/error_consistent.csv)):** Có đúng **16 quan sát** bị cả 4 mô hình ML dự đoán sai trong E0; **16/16 dòng này đều có `y_true = 1` (`Yes`)** và đều thuộc nhóm `Marital status = No` (các mô hình đoán `No`). Đặc biệt, trong số này có dòng `54` và `82` nằm trong 2 nhóm hồ sơ trùng vector đặc trưng mâu thuẫn nhãn (`[54, 61]` và `[20, 82]`), nơi không mô hình nào có thể phân tách cả hai nhãn bằng 6 đặc trưng hiện có.
- **Tỷ lệ sai theo nhóm ([`error_by_group.csv`](../results/ml/tables/error_by_group.csv), [`07_error_rate_by_group.png`](../results/ml/figures/07_error_rate_by_group.png)):** Nhóm `Marital status = Yes` có tỷ lệ sai **0,0%** (0/16), nhóm `No` là **22,4%** (19/85). Nhóm `year 1` có tỷ lệ sai cao nhất trong các nhóm đủ cỡ (**30,2%**, 13/43), `CGPA 3.00–3.49` là **27,9%** (12/43) so với `3.50–4.00` là **12,5%** (6/48). Các nhóm $n < 10$ (`year 4`, CGPA $< 3,00$) có tỷ lệ rất bất ổn nên không đưa ra kết luận.
- **Tầm quan trọng đặc trưng (Permutation Importance, [`error_permutation_importance.csv`](../results/ml/tables/error_permutation_importance.csv), [`08_permutation_importance.png`](../results/ml/figures/08_permutation_importance.png)):**
  - Trên `LogisticRegression`: `Marital status` dẫn đầu tuyệt đối (**0,276 $\pm$ 0,133**), bỏ xa `CGPA` (0,041 $\pm$ 0,093), `Year of Study` (0,013 $\pm$ 0,040), `Gender` (0,008 $\pm$ 0,058), `Age` (0,007 $\pm$ 0,048), còn `Course` có giá trị âm nhẹ (-0,006 $\pm$ 0,079).
  - Trên `RandomForest`: `Marital status` đạt **0,261 $\pm$ 0,128**, `CGPA` đạt 0,022 $\pm$ 0,076, trong khi `Course` đạt **-0,056 $\pm$ 0,068** (gây nhiễu nhẹ).
  - Hệ số LR fit toàn mẫu ([`error_lr_coefficients.csv`](../results/ml/tables/error_lr_coefficients.csv), [`09_lr_coefficients.png`](../results/ml/figures/09_lr_coefficients.png)) và cây DT ([`10_decision_tree.png`](../results/ml/figures/10_decision_tree.png)) chỉ mang tính minh họa và tái khẳng định nút chia gốc / trọng số lớn nhất nằm ở `Marital status` ($\beta_{\text{Yes}} = +1,768$, $\beta_{\text{No}} = -1,769$).

---

## 7. So sánh với các Phương pháp Đối chứng

### 7.1 Đối chứng nội bộ: So sánh cặp giữa các mô hình

Theo quy tắc kiểm chứng đặt ra ở §5.3 (`|mean_diff| > std_diff` VÀ `n_folds_better >= 4/5`), số liệu từ [`paired_differences.csv`](../results/ml/tables/paired_differences.csv) trên chỉ số `F1(Yes)` cho thấy:

| Thí nghiệm | Cặp so sánh | `mean_diff` | `std_diff` | `n_folds_better` | Đạt quy tắc (`|mean_diff| > std_diff` & $\ge 4/5$)? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **E0** | `LogisticRegression` $-$ `Dummy` | +0,666 | 0,111 | 5/5 | Có *(so sánh với sàn F1 $\equiv 0$)* |
| **E0** | `SVM` $-$ `Dummy` | +0,659 | 0,120 | 5/5 | Có *(so sánh với sàn F1 $\equiv 0$)* |
| **E0** | `DecisionTree` $-$ `Dummy` | +0,620 | 0,117 | 5/5 | Có *(so sánh với sàn F1 $\equiv 0$)* |
| **E0** | `RandomForest` $-$ `Dummy` | +0,620 | 0,117 | 5/5 | Có *(so sánh với sàn F1 $\equiv 0$)* |
| **E0** | `DecisionTree` $-$ `LogisticRegression` | -0,047 | 0,080 | 1/5 | **Không** |
| **E0** | `RandomForest` $-$ `LogisticRegression` | -0,047 | 0,080 | 1/5 | **Không** |
| **E0** | `SVM` $-$ `LogisticRegression` | -0,008 | 0,017 | 0/5 | **Không** |
| **E1** | `SVM` $-$ `LogisticRegression` | +0,002 | 0,112 | 2/5 | **Không** |
| **E1** | `RandomForest` $-$ `LogisticRegression` | -0,005 | 0,093 | 2/5 | **Không** |
| **E1** | `DecisionTree` $-$ `LogisticRegression` | -0,026 | 0,124 | 1/5 | **Không** |

**Kết luận đối chứng nội bộ:** Mọi mô hình ML đều thắng `Dummy` ở 5/5 fold, nhưng đó là phép so sánh hiển nhiên với một bộ phân loại luôn cho `F1(Yes) = 0`. Ngược lại, **không có cặp mô hình ML nào tạo ra khác biệt vượt quá độ lệch chuẩn giữa các fold** ở cả `E0` và `E1`.

### 7.2 Đối chứng với quy tắc đơn biến `Marital status` và khung phụ `S3`, `S7`

- **Đối chứng với quy tắc tham chiếu "đoán `Yes` nếu `Marital status = Yes`":** Quy tắc đơn giản này trên toàn mẫu đạt `Precision = 1,000`, `Recall = 0,457` (16 TP, 0 FP, 19 FN) — trùng khớp hoàn toàn với đầu ra của `DecisionTree` và `RandomForest` trong `E0` (`F1 = 0,620`, `Recall = 0,457`). `LogisticRegression` và `SVM` chỉ nhỉnh hơn về `Recall` (0,543 vs 0,457) và `F1` (0,666 / 0,659 vs 0,620), nhưng mức chênh vẫn nhỏ hơn 1 độ lệch chuẩn giữa các fold.
- **Đối chứng với khung đồng diễn `S3` (+Anxiety, +Panic attack):** Việc đưa thêm hai triệu chứng đồng diễn giúp `SVM` đạt `F1(Yes) = 0,703` và `LR` đạt `ROC-AUC = 0,844`, minh họa rõ lượng điểm số cộng thêm từ chồng lấn khái niệm mà các nghiên cứu giữ lại hai biến này thường báo cáo.
- **Đối chứng với ablation `S7`:** Khi loại `Marital status`, hiệu năng rơi tự do về gần đoán ngẫu nhiên (`ROC-AUC` 0,352–0,562; `F1(Yes)` $\le 0,213$), khẳng định gần như không có tín hiệu dự đoán độc lập nào từ 5 đặc trưng còn lại.

### 7.3 Đối chứng với các công trình nghiên cứu liên quan

| Nguồn đối chứng | Khác biệt phương pháp so với nghiên cứu này | Ý nghĩa khi đặt cạnh kết quả của nhóm |
| :--- | :--- | :--- |
| **Dodake & Sudake (2025) [2]** | Dùng `Anxiety`, `Panic attack` làm đặc trưng; chia 80/20 một lần | Điểm số cao (Accuracy 0,89; F1 0,88) chịu tác động từ chồng lấn khái niệm triệu chứng đồng diễn và phương sai của một lần chia duy nhất |
| **Hasan và cs. (2024) [3]** | Tập khảo sát 150 sinh viên Bangladesh, 32 đặc trưng, 3 lớp; có mô hình $R^2$ train = 1,0 | Khác dữ liệu và số lớp; Accuracy 96,66% không phản ánh năng lực tổng quát hóa trên mẫu nhỏ khi chưa có Nested CV |
| **Geasela và cs. (2024) [1]** | Nêu 200 bản ghi (khác bản gốc 101 dòng), chỉ dùng một cây Decision Tree | Không thể đối chiếu trực tiếp con số hiệu năng; cây đơn lẻ trên mẫu nhỏ dễ bị chi phối bởi biến mạnh nhất |
| **Kakkerla (2025, Preprint) [4]** | Cùng bộ Kaggle ($n=100$), chia 80/20 (test 20 mẫu), dùng LR/RF/XGBoost + suy luận nhân quả | `AUC-ROC` (0,52–0,71) và phát hiện `Marital status` đứng đầu (~35%–38% tầm quan trọng) nhất quán với kết quả của nhóm (`Permutation Importance` 0,26–0,28 và kết quả `S7`), nhưng nhóm tránh diễn giải nhân quả trên dữ liệu cắt ngang |

---

## 8. Phân tích và Thảo luận Kết quả

### 8.1 Tổng hợp trả lời các câu hỏi nghiên cứu (RQ1–RQ4)

- **RQ1 (Tín hiệu dự đoán so với `Dummy`):** Trong `E0`, cả 4 mô hình ML đều đạt `F1(Yes)` 0,620–0,666 và thắng `Dummy` (0,000) ở 5/5 fold. Tuy nhiên, xét kết hợp với `S7` (ablation bỏ `Marital status`), **tín hiệu này gần như phụ thuộc hoàn toàn vào một biến duy nhất (`Marital status = Yes` với 16/16 ca trầm cảm)**. Do đó, chưa đủ căn cứ để khẳng định 6 đặc trưng nền tảng *cùng nhau* cung cấp tín hiệu dự đoán ổn định hoặc có khả năng tổng quát hóa ngoài mẫu.
- **RQ2 (Mô hình tốt nhất và ý nghĩa thống kê của xếp hạng):** Trên `E0`, `LogisticRegression` đạt `F1(Yes)` trung bình cao nhất (0,666), theo sau sát nút là `SVM` (0,659), rồi đến `DecisionTree` = `RandomForest` (0,620). Tuy nhiên, trong `E1_nested`, `SVM` (0,628) và `LogisticRegression` (0,626) gần như bằng nhau; và theo quy tắc so sánh cặp, **không có sự khác biệt nào giữa 4 mô hình ML vượt qua được độ lệch chuẩn giữa các fold** ($|\text{mean\_diff}| \le 0,047 < \text{std\_diff} \approx 0,080$). Do đó, không có cơ sở để tuyên bố một "mô hình tốt nhất tuyệt đối" trên bộ dữ liệu này.
- **RQ3 (Đánh đổi Precision–Recall và sự thay đổi thứ hạng theo ngưỡng):** Ở ngưỡng mặc định 0,50, thứ hạng `F1(Yes)` là `LR` (0,666) > `SVM` (0,659) > `DT` = `RF` (0,620). Khi áp dụng chọn ngưỡng không rò rỉ (`S6`), hạ ngưỡng giúp nâng `Recall(Yes)` lên 0,657–0,943 nhưng làm `Precision` giảm từ ~0,90 xuống 0,35–0,72 và `Accuracy` giảm từ ~0,81 xuống 0,38–0,77. Đặc biệt, tại mục tiêu `Recall >= 0.70`, **`SVM` đạt `F1(Yes) = 0,690` (`Recall = 0,714`), đảo ngược vị trí để vượt lên trên `LogisticRegression` (`F1 = 0,642`, `Recall = 0,657`)**. Điều này chứng minh thứ hạng mô hình phụ thuộc vào ngưỡng quyết định và mục tiêu bài toán, không phải thuộc tính bất biến của thuật toán.
- **RQ4 (Các hạn chế của dữ liệu chi phối khả năng suy rộng):** Kết quả chịu giới hạn đồng thời bởi 5 yếu tố định lượng: (i) $n = 101$ (~7 ca `Yes`/fold), sai số lấy mẫu lớn; (ii) nhãn tự khai báo không phải chẩn đoán y khoa; (iii) `Course` phân mảnh 48 nhãn (38 nhãn đơn lẻ) làm không gian đặc trưng biến thiên theo fold; (iv) `Marital status` tách biệt 100% bất thường (nghi vấn lỗi mã hóa hoặc thiên lệch mẫu); và (v) 2/5 nhóm hồ sơ trùng đặc trưng nhưng mâu thuẫn nhãn tạo trần hiệu năng không thể vượt qua.

### 8.2 Thảo luận sâu về bản chất tín hiệu và thiết kế mô hình

1. **Vì sao các biến thể tiền xử lý (`S1b`, `S4`, `S5`) không tạo đột phá:** Thực nghiệm `S4` (`OrdinalEncoder`) và `S5` (chuẩn hóa `Course` 48 $\to$ 38 nhãn) đều cho hiệu năng tương đương hoặc kém hơn `E0` (LR giảm 0,031 ở `S4` và chênh $\le 0,012$ ở `S5`). Điều này nhất quán với `Permutation Importance` và `S7`: khi `Year`, `CGPA` và `Course` chỉ mang tín hiệu rất yếu hoặc nhiễu trong mẫu $n = 101$, việc tinh chỉnh cách mã hóa chúng không thể bù đắp cho sự thiếu hụt thông tin phân biệt ở nhóm `Marital status = No` (nơi tập trung toàn bộ 19 ca dương tính còn lại).
2. **Giá trị của quy trình chống rò rỉ và Nested CV:** Việc `E1_nested` làm giảm `F1(Yes)` của LR từ 0,666 xuống 0,626 và cho thấy sự thay đổi siêu tham số liên tục giữa các outer fold khẳng định rằng tinh chỉnh siêu tham số trên tập dữ liệu 101 mẫu dễ rơi vào *overfitting* vòng validation nội bộ; giữ mô hình tuyến tính hoặc kernel có điều chuẩn mặc định (`C=1.0`) là lựa chọn hợp lý hơn.

---

## 9. Hạn chế và Hướng Phát triển

### 9.1 Hạn chế của nghiên cứu

- **Cỡ mẫu cực nhỏ ($n = 101$):** Khoảng tin cậy 95% của tỷ lệ dương tính 34,65% rộng khoảng 26%–44%; mỗi fold kiểm định chỉ có 20–21 mẫu (~7 ca `Yes`), dẫn đến độ lệch chuẩn `F1(Yes)` giữa các fold lên tới 0,11–0,16 (và ~0,20 ở `E2`).
- **Tính chất tự khai báo và thiết kế cắt ngang:** Không có thang đo lâm sàng chuẩn hóa (như PHQ-9, DASS-21), không theo dõi dọc thời gian, nên nhãn dễ nhiễu và không thể xác lập thứ tự thời gian hay quan hệ nhân quả.
- **Lệch cấu trúc mẫu và bất thường biến phân loại:** Mẫu nghiêng mạnh về nữ (74,3%) và sinh viên học lực khá/giỏi (90,1% CGPA $\ge 3,00$). Biến `Marital status = Yes` tách 100% nhãn `Yes` ngay cả ở độ tuổi 18–19 khiến toàn bộ mô hình phụ thuộc gần như tuyệt đối vào biến này (đã chứng minh qua `S7`).
- **Phân mảnh dữ liệu và trần hiệu năng:** 38/48 ngành học chỉ xuất hiện 1 lần làm tăng chiều thưa khi One-Hot; 2/5 nhóm hồ sơ trùng vector đặc trưng mang nhãn trái ngược nhau giới hạn độ chính xác tối đa.
- **Thiếu tập kiểm định ngoài (*external validation*):** Mọi ước lượng đều thực hiện nội bộ trên cùng 101 quan sát.

### 9.2 Hướng phát triển

1. **Xác minh nguồn gốc và mã hóa biến `Marital status`:** Liên hệ hoặc đối chiếu tài liệu khảo sát gốc trên Kaggle để kiểm tra xem giá trị `Yes` có bị gán nhãn sai, đảo nghĩa hoặc chịu lỗi thu thập mẫu hay không trước khi sử dụng trong bất kỳ phân tích tiếp theo nào.
2. **Mở rộng quy mô và chuẩn hóa thang đo:** Thu thập hoặc kiểm định chéo trên các tập dữ liệu độc lập có cỡ mẫu lớn hơn ($n \ge 500$–$1.000$), cân bằng nhân khẩu học và sử dụng nhãn dựa trên thang đo tâm lý được chuẩn hóa.
3. **Chuẩn hóa danh mục ngành học theo từ điển chính thức:** Nếu có danh sách mã ngành của đơn vị khảo sát (ví dụ phân biệt rõ `KOE`, `KIRKHS`, `KENMS`, `MHSC`), gom nhóm theo cấp khoa/nhóm ngành thay vì chỉ sửa biến thể chính tả hiển nhiên như hiện tại (`S5`).
4. **Cải tiến ước lượng bất định:** Bổ sung khoảng tin cậy Bootstrap (*bootstrap confidence intervals*) cho `F1(Yes)`, `Recall(Yes)` và `PR-AUC` bên cạnh `mean ± std` của 5-Fold CV.

> **Ghi nhận các khuyến nghị từ EDA đã hoàn thành trong phiên bản hiện tại:** đã triển khai và đánh giá đầy đủ mã hóa thứ tự `Year`/`CGPA` (`S4` — không cải thiện), chuẩn hóa `Course` có kiểm chứng (`S5` — giữ nhất quán dữ liệu), tối ưu ngưỡng quyết định không rò rỉ phục vụ RQ3 (`S6` — nâng Recall lên 0,657–0,714 ở chiến lược mục tiêu $\ge 0,70$), kiểm định thống kê phù hợp mẫu nhỏ (Fisher exact, Monte Carlo $\chi^2$, Shapiro–Wilk, Mann–Whitney U) và ablation bắt buộc loại bỏ `Marital status` (`S7`).

---

## 10. Danh mục Tài liệu Tham khảo

\[1\] Geasela, Y. M., Bernanda, D. Y., Andry, J. F., Jusuf, C. K., Winata, S., Lydia, & Everlin, S. (2024). *Analysis of Student Mental Health Dataset Using Mining Techniques*. Journal of Computer Science, 20(1), 121–128. https://thescipub.com/abstract/jcssp.2024.121.128

\[2\] Dodake, S., & Sudake, J. (2025). *Machine Learning-Based Analysis of Student Mental Health: From Clustering Profiles to Depression Risk Prediction*. International Journal of Engineering Development and Research, 13(4), 453–455. https://rjwave.org/ijedr/papers/IJEDR2504183.pdf

\[3\] Hasan, F., Khatun, R., Salman, M., Sayed, M. A., Chandra, A., Islam, M. S., & Kabir, M. P. (2024). *Predicting Student Mental Health Using Machine Learning Approaches*. Journal of Electrical Systems, 20(3), 9037–9046. https://journal.esrgroups.org/jes/article/download/8369/5634/15230

\[4\] Kakkerla, P. (2025). *Predicting Mental Health Issues in College Students Using Machine Learning* \[Preprint, chưa bình duyệt\]. Preprints.org. https://doi.org/10.20944/preprints202512.0023.v1

\[5\] Drira, M., Ben Hassine, S., Zhang, M., & Smith, S. (2024). *Machine Learning Methods in Student Mental Health Research: An Ethics-Centered Systematic Literature Review*. Applied Sciences, 14(24), 11738. https://doi.org/10.3390/app142411738

\[6\] Shariful07. (2020). *Student Mental Health* \[Data set\]. Kaggle. https://www.kaggle.com/datasets/shariful07/student-mental-health

\[7\] Pedregosa, F. và cs. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

\[8\] scikit-learn. Tài liệu *LogisticRegression*, *SVC*, *CalibratedClassifierCV*, *OneHotEncoder*, *OrdinalEncoder*, *SimpleImputer* và *Pipeline*: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html ; https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html ; https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html ; https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OrdinalEncoder.html

\[9\] Nhóm nghiên cứu. [`report/EDA.md`](EDA.md), [`report/literature_review_methodology.md`](literature_review_methodology.md), [`report/experimental_results.md`](experimental_results.md), [`notebooks/03_pipeline_leakage_check.ipynb`](../notebooks/03_pipeline_leakage_check.ipynb), [`notebooks/06_statistical_analysis.ipynb`](../notebooks/06_statistical_analysis.ipynb).
