# Báo cáo Nghiên cứu Tổng hợp

**Đề tài:** Student Depression Self-report Prediction Using Classical Machine Learning

**Học phần:** Research Track — Trí tuệ Nhân tạo

**Bộ dữ liệu:** Kaggle — *Student Mental Health* (n = 101 quan sát × 11 cột)

> **Tài liệu này là bản tổng hợp** của bốn báo cáo thành phần trong `report/`:
> [`EDA.md`](EDA.md) (dữ liệu & EDA), [`literature_review_methodology.md`](literature_review_methodology.md)
> (tổng quan tài liệu & phương pháp), [`theory_and_experimental_design.md`](theory_and_experimental_design.md)
> (cơ sở lý thuyết & thiết kế thực nghiệm) và [`experimental_results.md`](experimental_results.md)
> (kết quả thực nghiệm). Khi có khác biệt, các tệp gốc là nguồn chuẩn.

---

## Mục lục

1. **Phần 1 — Đặt vấn đề & Phạm vi**
2. **Phần 2 — Tổng quan tài liệu**
3. **Phần 3 — Dữ liệu & Phân tích khám phá (EDA)**
4. **Phần 4 — Phương pháp & Thiết kế thực nghiệm**
5. **Phần 5 — Kết quả thực nghiệm & Phân tích sai số**
6. **Phần 6 — Thảo luận RQ1–RQ4, Hạn chế & Tái lập**
7. **Phần 7 — Tài liệu tham khảo**

---

> ## Cảnh báo phạm vi (áp dụng cho toàn báo cáo)
>
> 1. Dữ liệu là **khảo sát cắt ngang (cross-sectional), tự khai báo (self-report), cỡ mẫu rất nhỏ (n = 101)**.
> 2. Nhãn `Do you have Depression?` là câu trả lời tự khai, **không phải chẩn đoán lâm sàng**;
>    mô hình **không phải công cụ chẩn đoán hay sàng lọc**.
> 3. Toàn bộ nội dung mô tả **mối liên hệ thống kê quan sát được trong mẫu**, tuyệt đối không
>    khẳng định quan hệ nhân quả.
> 4. Kết quả chỉ áp dụng trên bộ dữ liệu này và không suy rộng cho quần thể sinh viên nói chung.

---

## Phần 1 — Đặt vấn đề & Phạm vi

### 1.1. Đặt vấn đề

Sức khỏe tâm thần của sinh viên đại học là vấn đề được quan tâm ngày càng nhiều, nhưng dữ liệu
công khai ở cấp độ cá nhân vẫn khan hiếm. Bộ dữ liệu *Student Mental Health* trên Kaggle cung cấp
101 phản hồi khảo sát với 11 thuộc tính, trong đó nhãn `Do you have Depression?` là câu tự khai
nhị phân. Bài toán đặt ra là: **với 6 đặc trưng nhân khẩu học và học tập nền tảng, các thuật toán
học máy cổ điển có tạo ra được tín hiệu dự đoán vượt mức ngẫu nhiên hay không, và tín hiệu đó có
đáng tin cậy về mặt phương pháp hay không?**

Câu hỏi này được cụ thể hoá thành bốn câu hỏi nghiên cứu:

| Mã | Câu hỏi nghiên cứu |
|:---|:---|
| **RQ1** | Sáu đặc trưng nền tảng có cung cấp tín hiệu dự đoán so với baseline Dummy hay không? |
| **RQ2** | Trong mẫu này, mô hình nào cho hiệu năng tốt nhất và khác biệt có vượt quá độ dao động giữa các fold không? |
| **RQ3** | Khi ưu tiên Recall của lớp `Yes`, đánh đổi Precision–Recall diễn ra thế nào và thứ hạng mô hình có thay đổi theo ngưỡng quyết định không? |
| **RQ4** | Những hạn chế nào của dữ liệu (cỡ mẫu, tính tự khai báo, biến phân mảnh, biến tách biệt mạnh) giới hạn khả năng suy rộng của kết quả? |

### 1.2. Phạm vi

**Trong phạm vi:** mô tả và kiểm định chất lượng dữ liệu; phân tích khám phá; pipeline tiền xử lý
chống rò rỉ dữ liệu; huấn luyện và đánh giá năm mô hình học máy cổ điển (Dummy, Logistic
Regression, Decision Tree, Random Forest, SVM–RBF) bằng cross-validation phân tầng; phân tích độ
nhạy, phân tích sai số và phân tích ngưỡng quyết định.

**Ngoài phạm vi:** chẩn đoán y khoa, sàng lọc lâm sàng, triển khai thực tế cho cá nhân, mô hình
học sâu, dữ liệu chuỗi thời gian hoặc dữ liệu văn bản.

### 1.3. Sản phẩm bàn giao

| Thành phần | Vị trí |
|:---|:---|
| Làm sạch dữ liệu (chỉ đọc, không sửa file gốc) | `src/preprocessing.py` |
| Thống kê bổ sung (Table 1, Fisher, Cramér's V) | `src/stats_analysis.py`, `notebooks/06_statistical_analysis.ipynb` |
| Pipeline & huấn luyện | `src/pipelines.py`, `src/train.py` |
| Suy luận mẫu + miễn trừ trách nhiệm | `src/inference.py` |
| Chạy end-to-end & kiểm tra tái lập | `src/run_all.py` |
| Kết quả (bảng/hình) | `results/tables/`, `results/figures/`, `results/ml/` |
| Báo cáo tổng hợp | `report/final_report.md` |

> *Nguồn: `report/literature_review_methodology.md §0` — số mục được giữ nguyên như tệp gốc để bảo toàn tham chiếu chéo.*

Tương tự các nguyên tắc thống nhất của nhóm trong bước phân tích khám phá (EDA.md) và thực nghiệm (experimental_results.md), toàn bộ quá trình tổng quan tài liệu và thiết kế phương pháp tuân thủ 3 giới hạn cốt lõi:
 
1.  **Không diễn giải nhân quả:** Bộ dữ liệu là khảo sát cắt ngang (*cross-sectional*), tự khai báo (*self-report*), cỡ mẫu nhỏ ($n = 101$). Các đặc trưng đầu vào chỉ phản ánh **mối liên hệ thống kê quan sát được trong mẫu**, tuyệt đối không kết luận yếu tố nhân khẩu học hay học tập "gây ra" trầm cảm.
 
2.  **Tách biệt thông tin đồng diễn để tránh rò rỉ khái niệm:** Các biến triệu chứng đồng diễn (Do you have Anxiety?, Do you have Panic attack?) và hành vi tìm kiếm điều trị (Did you seek any specialist for a treatment?) bị loại khỏi mô hình chính vì có khả năng chồng lấn khái niệm và gây rò rỉ nhãn (*proxy leakage*).
 
3.  **Nhãn tự khai báo không phải chẩn đoán lâm sàng:** Biến mục tiêu Do you have Depression? (No = 66 \[65.35%\], Yes = 35 \[34.65%\]) phản ánh nhận thức tự đánh giá của sinh viên tại thời điểm khảo sát, không thay thế thang đo chuẩn hóa hay chẩn đoán y khoa. Do đó mô hình trong báo cáo này không phải công cụ chẩn đoán hoặc sàng lọc lâm sàng.

## Phần 2 — Tổng quan tài liệu

Phần này tổng hợp các công trình liên quan, xác định khoảng trống nghiên cứu, so sánh các nhóm
thuật toán và trình bày cơ sở lý thuyết của những mô hình được lựa chọn.

> *Nguồn: `report/literature_review_methodology.md` — số mục được giữ nguyên như tệp gốc để bảo toàn tham chiếu chéo.*

#### 1.1 Tổng hợp các công trình tiêu biểu
 
Qua khảo sát các công trình khoa học ứng dụng học máy trên bộ dữ liệu *Student Mental Health* (shariful07, Kaggle) và các tập dữ liệu khảo sát sức khỏe tâm thần sinh viên dạng bảng (*tabular survey data*) có đặc điểm tương đồng, nhóm tổng hợp 5 nghiên cứu đại diện:
 
|     |                                                                                                                                                                     |                                                                                                                    |                                                                                                                                                                                    |                                                                                                                                                                           |                                                                                                                                                                                                           |
|-----|---------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| STT | Nghiên cứu (Năm)                                                                                                                                                    | Nguồn dữ liệu & Quy mô                                                                                             | Thuật toán sử dụng                                                                                                                                                                 | Kết quả & Phát hiện chính                                                                                                                                                 | Hạn chế & Hàm ý cho đề tài                                                                                                                                                                                |
| 1   | *Analysis of Student Mental Health Dataset Using Mining Techniques* (Geasela và cs., Journal of Computer Science, 20(1), 2024)                                      | Dataset Kaggle về sức khỏe tâm thần sinh viên; bài báo nêu 200 bản ghi (70 sinh viên có vấn đề sức khỏe tâm thần). | Decision Tree (RapidMiner).                                                                                                                                                        | Báo cáo 58/70 sinh viên có vấn đề sức khỏe tâm thần không tìm đến chuyên gia; đề xuất nâng cao nhận thức và khả năng tiếp cận dịch vụ.                                    | Hạn chế: chỉ dùng một cây quyết định; phần tóm tắt không nêu kiểm soát quá khớp hay đánh giá chéo. Hàm ý: số bản ghi (200) khác bộ Kaggle gốc 101 dòng mà nhóm dùng, nên không so sánh số liệu trực tiếp. |
| 2   | *Machine Learning-Based Analysis of Student Mental Health: From Clustering Profiles to Depression Risk Prediction* (Dodake & Sudake, IJEDR, 13(4), 11/2025)         | Bộ dữ liệu sức khỏe tâm thần sinh viên (Kaggle); đặc trưng gồm CGPA, Anxiety, Panic attack.                        | Random Forest (200 cây, class_weight cân bằng); bảng so sánh có thêm Logistic Regression, Decision Tree, KNN. “Clustering” chỉ xuất hiện ở từ khóa, bài không mô tả bước phân cụm. | Random Forest đạt accuracy 0,89 và F1 0,88 trên 20% dữ liệu kiểm tra; sinh viên có Anxiety hoặc Panic attack có xu hướng trầm cảm nhiều hơn.                              | Hạn chế: dùng Anxiety và Panic attack làm đặc trưng (triệu chứng đồng diễn mà nhóm loại khỏi mô hình chính); chỉ một lần chia 80/20. Hàm ý: điểm số cao có thể phản ánh chồng lấn khái niệm.              |
| 3   | *Predicting Student Mental Health Using Machine Learning Approaches* (Hasan, Khatun và cs., Journal of Electrical Systems, 20(3), 2024)                             | Khảo sát 150 sinh viên Bangladesh, 32 thuộc tính, 3 lớp (Healthy / At Risk / Distressed).                          | Linear Regression, Logistic Regression, KNN, Decision Tree, Naive Bayes, Random Forest, ExtraTrees, Bagging (không có SVM).                                                        | Random Forest cao nhất với accuracy 96,66%; có báo cáo thêm đường ROC.                                                                                                    | Hạn chế: mẫu nhỏ, tự khai báo; nhiều mô hình có R² huấn luyện bằng 1,0, gợi ý nguy cơ quá khớp; chủ yếu dùng accuracy. Hàm ý: accuracy cao trên mẫu nhỏ không nên đọc như năng lực tổng quát hóa.         |
| 4   | *Predicting Mental Health Issues in College Students Using Machine Learning* (Kakkerla, Preprints.org, 12/2025, chưa bình duyệt)                                    | Cùng bộ Student Mental Health (Kaggle), n = 101 (còn 100 sau khi loại 1 dòng thiếu dữ liệu).                       | Logistic Regression, Random Forest, XGBoost; kèm 5 phương pháp suy luận nhân quả (giới tính là yếu tố phơi nhiễm).                                                                 | AUC-ROC trong khoảng 0,52–0,71, tốt nhất là XGBoost; Marital status là đặc trưng quan trọng nhất (khoảng 38% ở Random Forest, 35% ở XGBoost).                             | Hạn chế: chưa bình duyệt; tập kiểm tra chỉ 20 mẫu; SMOTE chỉ được nhắc ở phần tổng quan, không áp dụng. Hàm ý: kết quả về Marital status nhất quán với EDA của nhóm; nhóm không dùng khung nhân quả.      |
| 5   | *Machine Learning Methods in Student Mental Health Research: An Ethics-Centered Systematic Literature Review* (Drira và cs., Applied Sciences, 14(24), 11738, 2024) | Tổng quan hệ thống các nghiên cứu AI/ML về sức khỏe tâm thần sinh viên, giai đoạn 2015–2024.                       | Nhiều thuật toán ML (tổng hợp từ các nghiên cứu được khảo sát).                                                                                                                    | Chia các nghiên cứu thành bốn nhóm ứng dụng, chủ yếu là phát hiện và chẩn đoán; đề xuất điểm đạo đức dựa trên công bằng, quyền riêng tư, minh bạch và khả năng diễn giải. | Hạn chế: không tập trung vào dữ liệu bảng cỡ nhỏ. Hàm ý: củng cố yêu cầu về tính diễn giải và phân tích sai số theo nhóm của nhóm.                                                                        |
 
#### 1.2 Khoảng trống nghiên cứu (Research Gaps) và Định hướng của nhóm
 
Từ việc đối chiếu 5 tài liệu trên với đặc điểm thực tế của bộ dữ liệu qua phân tích EDA.md, nhóm xác định 4 vấn đề phương pháp luận cần giải quyết triệt để:
 
1.  **Kiểm soát rò rỉ dữ liệu và thiên lệch lạc quan trên mẫu nhỏ ($n = 101$):** Các nghiên cứu 2, 3 và 4 trong bảng 1.1 chủ yếu dựa trên một lần chia train/test (80/20 ở nghiên cứu 2 và 4; nghiên cứu 4 có thêm 5-fold CV trên tập huấn luyện) và không thấy báo cáo Nested CV; với n nhỏ, cách này cho ước lượng hiệu năng rất dao động. Nhóm thiết lập toàn bộ bước điền khuyết (SimpleImputer), chuẩn hóa (StandardScaler) và mã hóa (OneHotEncoder) bên trong Pipeline + ColumnTransformer, chỉ fit trên từng tập huấn luyện (*train fold*), đồng thời bổ sung đánh giá **Nested CV (E1)** bên cạnh **5-Fold Stratified CV (E0)** và **Repeated Stratified CV 5×10 (E2)**.
 
2.  **Loại bỏ rò rỉ khái niệm từ biến đồng diễn:** Khác với nghiên cứu 2 (dùng CGPA, Anxiety và Panic attack làm đặc trưng dự đoán trầm cảm), mô hình chính của nhóm chỉ sử dụng **6 đặc trưng nền tảng** (Choose your gender, Age, What is your course?, Your current year of Study, What is your CGPA?, Marital status). Hai biến Anxiety và Panic attack được tách riêng sang thí nghiệm phụ **S3** để đối chứng mức độ chồng lấn khái niệm.
 
3.  **Đánh giá độ nhạy với biến phân mảnh và phân tích sai số với biến tách biệt mạnh:** Kết quả EDA cho thấy What is your course? có tới 48 giá trị (38 giá trị chỉ xuất hiện 1 lần) và Marital status = Yes tách hoàn hảo nhãn (16/16 ca đều là Yes). Nhóm thiết kế các thí nghiệm độ nhạy **S1a** (bỏ Course), **S1b** (min_frequency=5) và phân tích sai số bắt buộc trên Marital status thay vì chỉ báo cáo một con số tổng hợp. Lưu ý: S1a/S1b chỉ áp dụng cho Course; kịch bản loại bỏ Marital status (ablation) theo khuyến nghị của EDA.md được bổ sung ở thí nghiệm S7 (xem báo cáo thực nghiệm §8.4): khi bỏ biến này, mọi mô hình rơi về mức gần ngẫu nhiên.
 
4.  **Ưu tiên chỉ số phù hợp với lớp thiểu số:** Với tỷ lệ lớp Yes là 34.65% (~7 mẫu/fold trong 5-Fold CV), một bộ phân loại ngây thơ luôn đoán No (Dummy) vẫn đạt Accuracy 65.35%. Do đó nhóm sử dụng **F1(Yes)** và **Recall(Yes)** làm chỉ số trọng tâm thay vì chỉ dựa vào Accuracy.

#### 2.1 Bảng so sánh các nhóm thuật toán học máy cổ điển
 
Trên cơ sở tổng quan tài liệu và tính chất dữ liệu hỗn hợp (1 biến số Age và 5 biến phân loại sau mã hóa), nhóm so sánh 4 nhóm thuật toán học máy cổ điển cùng 1 mô hình chuẩn tối thiểu (Dummy):
 
|                                               |                                              |                                                                                                 |                                                                                   |                                                                                                  |                                                                                                                   |
|-----------------------------------------------|----------------------------------------------|-------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|
| Tiêu chí so sánh                              | Dummy Classifier                             | Logistic Regression (LR)                                                                        | Support Vector Machine (SVM - RBF)                                                | Decision Tree (DT)                                                                               | Random Forest (RF)                                                                                                |
| **Cơ chế hoạt động**                          | Luôn dự đoán nhãn đa số (most_frequent: No). | Mô hình tuyến tính ước lượng xác suất hậu nghiệm qua hàm Sigmoid với điều chuẩn $L_{2}$.      | Tìm siêu phẳng tối ưu hóa lề (*margin*) trong không gian ánh xạ qua hạt nhân RBF. | Chia không gian đặc trưng theo các ngưỡng cắt trực giao để tối đa hóa độ thuần nút.              | Tổ hợp (*Ensemble - Bagging*) nhiều cây quyết định huấn luyện trên các mẫu bootstrap.                             |
| **Khả năng biểu diễn quan hệ**                | Không sử dụng thông tin từ đặc trưng.        | Nắm bắt quan hệ cộng tính tuyến tính trên không gian đặc trưng đã mã hóa.                       | Nắm bắt ranh giới phi tuyến trơn nhờ nhân RBF.                                    | Nắm bắt tương tác phi tuyến dạng luật bậc thang (*If–Else*).                                     | Nắm bắt tương tác phi tuyến phức tạp và giảm phương sai nhờ trung bình hóa nhiều cây.                             |
| **Độ ổn định trên mẫu nhỏ ($n = 101$)** | Cố định (F1(Yes) = 0).                       | **Cao:** Ít tham số tự do khi có điều chuẩn $L_{2}$ (C=1.0), hội tụ ổn định.                  | **Khá cao:** Kiểm soát tốt độ phức tạp nhờ tham số phạt C và gamma='scale'.       | **Thấp:** Rất nhạy cảm với biến động mẫu nhỏ; bắt buộc giới hạn max_depth=3, min_samples_leaf=3. | **Trung bình – Khá:** Ổn định hơn DT đơn lẻ nhưng vẫn chịu ảnh hưởng khi mỗi lá có ít mẫu.                        |
| **Yêu cầu tiền xử lý**                        | Không yêu cầu.                               | Bắt buộc điền khuyết + chuẩn hóa (StandardScaler) + mã hóa One-Hot.                             | Bắt buộc điền khuyết + chuẩn hóa (StandardScaler) do dựa trên khoảng cách.        | Không cần chuẩn hóa thang đo; chỉ cần điền khuyết và mã hóa.                                     | Không cần chuẩn hóa thang đo; chỉ cần điền khuyết và mã hóa.                                                      |
| **Tính giải thích**                           | Tham chiếu sàn (*lower bound*).              | **Rất cao:** Hệ số hồi quy $\beta_{j}$ phản ánh chiều hướng và độ lớn liên hệ từng đặc trưng. | **Thấp:** Ranh giới phi tuyến trong không gian kernel khó diễn giải trực tiếp.    | **Rất cao:** Trực quan hóa thành cây luật quyết định dễ kiểm tra.                                | **Trung bình:** Đánh giá qua *Permutation Importance* (tránh thiên lệch impurity với biến nhiều nhãn như Course). |
 
**Lưu ý:** Dòng “Độ ổn định trên mẫu nhỏ” là đánh giá lý thuyết dựa trên đặc tính thuật toán, chưa phải kết quả đo được. Ở thực nghiệm E0 (experimental_results.md, mục 5.1), độ lệch chuẩn F1(Yes) giữa các fold của bốn mô hình gần như tương đương (LR 0,111; DT 0,117; RF 0,117; SVM 0,120), và DT trùng RF về cả F1(Yes) lẫn Recall(Yes) trung bình (0,620 và 0,457). Vì vậy dữ liệu hiện có chưa đủ căn cứ để khẳng định mô hình nào ổn định hơn trong mẫu này.
 
#### 2.2 Lý giải lựa chọn hệ thống mô hình thực nghiệm
 
Thay vì chỉ chọn đơn lẻ một thuật toán, nhóm xây dựng bộ đối chiếu gồm **1 mốc sàn tối thiểu** và **4 mô hình học máy cổ điển** để kiểm chứng giả thuyết tuyến tính so với phi tuyến trên dữ liệu nhỏ:
 
1.  **Mốc chuẩn tối thiểu (Lower-bound Baseline) — DummyClassifier(strategy='most_frequent'):** Thiết lập ngưỡng sàn bắt buộc. Mọi mô hình học máy có giá trị thực tiễn đều phải vượt qua Dummy theo quy tắc kiểm chứng của nhóm (mean_diff > std_diff và thắng ở $\geq 4/5$ folds).
 
2.  **Baseline tuyến tính chủ lực — Logistic Regression:** Được chọn làm mô hình chuẩn tuyến tính nhờ tính ổn định cao trên dữ liệu ít quan sát ($n = 101$), tốc độ hội tụ nhanh và khả năng trích xuất hệ số mô hình để đối chiếu với kết quả phân tích đơn biến trong EDA.
 
3.  **Mô hình biên phi tuyến — Support Vector Machine (SVC, kernel='rbf'):** Được chọn để kiểm tra liệu việc ánh xạ không gian đặc trưng sau One-Hot sang không gian phi tuyến có cải thiện khả năng phân tách so với ranh giới tuyến tính của Logistic Regression hay không (kết hợp CalibratedClassifierCV để ước lượng xác suất tính ROC-AUC và PR-AUC).
 
4.  **Mô hình cây đơn lẻ — Decision Tree:** Được giữ lại từ các nghiên cứu tiền nhiệm để trực quan hóa các luật phân tách (đặc biệt kiểm chứng cách cây khai thác biến Marital status), với ràng buộc chặt (max_depth=3, min_samples_leaf=3) nhằm hạn chế quá khớp.
 
5.  **Mô hình tổ hợp — Random Forest:** Được lựa chọn nhằm khắc phục phương sai cao của Decision Tree đơn lẻ thông qua cơ chế *Bagging* (n_estimators=300, max_depth=3, min_samples_leaf=3), đồng thời đối chiếu hiệu năng giữa họ mô hình cây và họ mô hình tuyến tính/kernel trên dữ liệu bảng quy mô nhỏ.

#### 3.1 Bài toán phân loại nhị phân có giám sát
 
Cho tập dữ liệu huấn luyện $\mathcal{D} = \left( \mathbf{x}_{\mathbf{i}},y_{i} \right)_{i = 1}^{N}$ với $\mathbf{x}_{\mathbf{i}} \in {\mathbb{R}}^{d}$ là vector đặc trưng sau biến đổi qua ColumnTransformer và $y_{i} \in \{ 0,1\}$ là nhãn tự khai báo (0: No, 1: Yes). Mục tiêu là học hàm ước lượng xác suất $\widehat{p}(\mathbf{x}) = P\left( y = 1\mid\mathbf{x} \right)$ và ánh xạ sang nhãn dự đoán $\widehat{y} \in \{ 0,1\}$.
 
#### 3.2 Nguyên lý các thuật toán học máy được chọn
 
##### (a) Logistic Regression
 
Mô hình biểu diễn log-odds của lớp dương tính dưới dạng tổ hợp tuyến tính của các đặc trưng đầu vào:
 
$$z = w_{0} + \mathbf{w}^{\mathbf{T}}\mathbf{x}$$
 
Xác suất dự đoán lớp $y = 1$ được tính qua hàm kích hoạt **Sigmoid**:
 
$$\widehat{p}(\mathbf{x}) = \sigma(z) = \frac{1}{1 + e^{- z}}$$
 
Bộ tham số $\left( \mathbf{w},w_{0} \right)$ được tối ưu bằng cách cực tiểu hóa hàm mất mát **Binary Cross-Entropy** kèm điều chuẩn $L_{2}$:
 
$$\mathcal{L}\left( \mathbf{w},w_{0} \right) = \frac{1}{2}\left\| \mathbf{w} \right\|^{2} + C\sum_{i = 1}^{N}{- \left\lbrack y_{i}\ln{\widehat{p}\left( \mathbf{x}_{i} \right)} + \left( 1 - y_{i} \right)\ln\left( 1 - \widehat{p}\left( \mathbf{x}_{i} \right) \right) \right\rbrack}$$
 
trong đó $C >  0$ là hệ số nghịch đảo của cường độ điều chuẩn, hàm mục tiêu được viết theo dạng của scikit-learn (hệ số chặn không bị phạt; C=1.0 trong cấu hình E0).
 
##### (b) Support Vector Machine (SVM) với hạt nhân RBF
 
SVM tìm siêu phẳng phân tách $\mathbf{w}^{\mathbf{T}}\phi(\mathbf{x}) + b = 0$ sao cho lề hình học giữa hai lớp là lớn nhất, đồng thời cho phép vi phạm lề có kiểm soát thông qua biến bù $\xi_{i} \geq 0$:
 
$$\min_{\mathbf{w},b,{\mathbf{ξ}}}{\frac{1}{2}\left\| \mathbf{w} \right\|^{2} + C\sum_{i = 1}^{N}\xi_{i}}\text{   với điều kiện   }y_{i}^{\prime}\left( \mathbf{w}^{\mathbf{T}}\phi\left( \mathbf{x}_{i} \right) + b \right) \geq 1 - \xi_{i},   \xi_{i} \geq 0$$
 
trong đó $y_{i}^{\prime} \in \{ - 1, + 1\}$. Thay vì tính tường minh ánh xạ $\phi(\mathbf{x})$, thuật toán sử dụng hàm nhân **Radial Basis Function (RBF)**:
 
$$K\left( \mathbf{x}_{i},\mathbf{x}_{j} \right) = \exp\left( - \gamma\left\| \mathbf{x}_{i} - \mathbf{x}_{j} \right\|_{2}^{2} \right)$$
 
giúp tạo ranh giới phân tách phi tuyến trong không gian đặc trưng gốc.
 
##### (c) Decision Tree và Random Forest
 
- **Decision Tree:** Phân hoạch đệ quy không gian đặc trưng thành các vùng rời rạc. Tại mỗi nút $m$, thuật toán chọn cặp đặc trưng và ngưỡng chia làm giảm tối đa độ hỗn loạn **Gini Impurity**:
 
$$G(m) = 1 - \sum_{k \in \text{\{}0,1\text{\}}}^{}p_{m,k}^{2}$$
 
với $p_{m,k}$ là tỷ lệ quan sát thuộc lớp $k$ tại nút $m$. Quá trình dừng lại khi đạt độ sâu tối đa (max_depth=3) hoặc số mẫu tối thiểu ở lá (min_samples_leaf=3).
 
- **Random Forest:** Xây dựng $B$ cây quyết định độc lập (n_estimators=300 trong E0). Mỗi cây $b$ được huấn luyện trên một tập mẫu lấy lại có hoàn lại (*bootstrap sample*) từ tập huấn luyện, đồng thời tại mỗi nút chia chỉ xét ngẫu nhiên một tập con đặc trưng nhằm giảm tương quan giữa các cây. Xác suất dự đoán cuối cùng của rừng cây là trung bình cộng xác suất dự đoán từ toàn bộ $B$ cây:
 
$$\widehat{p_{\text{RF}}}(\mathbf{x}) = \frac{1}{B}\sum_{b = 1}^{B}{\widehat{p_{b}}(\mathbf{x})}$$
 
#### 3.3 Cơ sở lý thuyết về Cross-Validation phân tầng và Nested CV
 
- **Stratified $K$-Fold Cross-Validation:** Chia tập dữ liệu $N = 101$ thành $K = 5$ phần bằng nhau sao cho tỷ lệ lớp Yes (~34.65%, tương đương ~7 mẫu/fold) được bảo toàn đồng đều ở mọi fold. Toàn bộ bộ biến đổi tiền xử lý (SimpleImputer, StandardScaler, OneHotEncoder) chỉ được fit trên 4 folds huấn luyện và transform trên 1 fold kiểm định để triệt tiêu rò rỉ dữ liệu.
 
- **Nested Cross-Validation (E1):** Khi thực hiện tìm kiếm siêu tham số (GridSearchCV), việc chọn siêu tham số và đánh giá hiệu năng trên cùng một vòng lặp CV sẽ tạo ra thiên lệch lạc quan (*optimistic bias*). Nested CV tách biệt hai vòng lặp: vòng ngoài (*outer loop*, 5 folds) chỉ dùng để ước lượng hiệu năng khái quát hóa khách quan, trong khi vòng trong (*inner loop*, StratifiedKFold(3)) thực hiện GridSearchCV tối ưu chỉ số F1(Yes) trên từng phần huấn luyện của vòng ngoài.

## Phần 3 — Dữ liệu & Phân tích khám phá (EDA)

Phần này mô tả quy trình làm sạch dữ liệu (chỉ chuẩn hóa định dạng, **không** điền giá trị thiếu,
**không** gộp nhóm tùy tiện) và ba nhóm phân tích khám phá: phân bố đơn biến, mối liên hệ với biến
mục tiêu, và khảo sát triệu chứng đồng diễn. Nguyên tắc diễn giải đã nêu ở §1.4 vẫn áp dụng.

> *Nguồn: `report/EDA.md` — số mục được giữ nguyên như tệp gốc.*

#### 1.1 Nguyên tắc thiết kế

Quy trình chỉ chuẩn hóa **định dạng**, **không** thay đổi ngữ nghĩa, **không** điền giá trị thiếu, **không** gộp nhóm. File gốc `data/raw/Student Mental health.csv` được mở ở chế độ **chỉ đọc** và không bao giờ bị ghi đè (đã kiểm chứng bằng hash SHA-256 trước/sau khi chạy: không đổi).

#### 1.2 Các bước đã thực hiện

| # | Thao tác | Phạm vi | Kết quả |
|---|---|---|---|
| 1 | `df.copy()` | Toàn bộ DataFrame | Làm việc trên bản sao, dữ liệu gốc trong bộ nhớ không bị thay đổi |
| 2 | `df.columns.str.strip()` | Tên 11 cột | Không phát hiện khoảng trắng thừa ở tên cột |
| 3 | `.str.strip()` | Giá trị các cột kiểu chuỗi | Xóa 7 giá trị thừa khoảng trắng cuối ở `What is your course?` và 1 ở `What is your CGPA?` |
| 4 | `.str.lower()` | `Your current year of Study` | 7 giá trị → **4** giá trị (`year 1`…`year 4`) |
| 5 | **Không** điền giá trị thiếu | `Age` | Giữ nguyên **1 NaN** |
| 6 | **Không** gộp tên ngành | `What is your course?` | 49 → **48** giá trị (chỉ do strip trùng khớp, không gộp thủ công) |

#### 1.3 Hai quyết định quan trọng cần nêu rõ trong báo cáo

**(a) Giữ nguyên 1 giá trị thiếu ở `Age` — không điền tại bước này.**
Giá trị thiếu nằm ở dòng chỉ số 43 (`Timestamp = 8/7/2020 15:07`, giới tính Male, ngành BIT, `year 1`, CGPA `0 - 1.99`, không trầm cảm). Nếu điền median **trước khi** chia cross-validation, giá trị median được tính từ chính tập kiểm định ⇒ thông tin của tập test rò rỉ vào tập train (**data leakage**). Vì vậy `Age` được giữ nguyên NaN và việc điền sẽ do `SimpleImputer(strategy="median")` thực hiện **bên trong** `Pipeline`, fit riêng trên từng fold train của Member 3.

**(b) Không gộp tùy tiện các tên ngành ở `Course`.**
Các giá trị như `Engineering` (17), `Engine` (2), `engin` (1) hay `KOE`/`Koe`/`koe` (4 + 1 + 1) rất có thể là cùng một ngành, nhưng **chưa có căn cứ xác minh** (không có từ điển ngành của trường, không có tài liệu mô tả mã ngành). Việc tự gộp sẽ tạo ra một biến mới mang phán đoán chủ quan của người làm sạch, không thể tái lập và có thể che giấu khác biệt thật. Do đó **chỉ strip**, giữ nguyên 48 giá trị, và ghi nhận đây là hạn chế cần xử lý ở bước mô hình hóa (xem §2.4 và §5).

#### 1.4 Trạng thái dữ liệu sau làm sạch

| Chỉ số | Giá trị |
|---|---|
| Kích thước | 101 × 11 |
| Dòng trùng lặp hoàn toàn | 0 |
| Ô thiếu | 1 (`Age`) |
| Số feature sau khi tách | 6 (`X` shape = 101 × 6) |
| Nhãn | `y`: 66 × `0` (No), 35 × `1` (Yes) |

---

#### 2.1 Biến mục tiêu `Do you have Depression?`

![Phân bố biến mục tiêu](../results/figures/01_target_distribution.png)

| Nhãn | Số lượng | Tỷ lệ |
|---|---|---|
| No (0) | 66 | 65.35% |
| Yes (1) | 35 | 34.65% |

**① Quan sát nổi bật nhất.** Nhãn `No` chiếm 66/101 (65.35%), `Yes` chiếm 35/101 (34.65%), tương quan **1.89 : 1**. Đây là mất cân bằng nhẹ (mild imbalance) — không nghiêm trọng như bài toán gian lận tài chính, nhưng đủ để một mô hình "ngây thơ" đoán toàn bộ `No` đạt accuracy 65.35% mà không học được gì.

**② Nhóm chiếm tỷ lệ lớn nhất / nhỏ nhất.** Lớn nhất: `No` (65.35%). Nhỏ nhất: `Yes` (34.65%) — là **lớp thiểu số**, đồng thời là lớp mà đề tài quan tâm (positive class).

**③ Khác biệt về tỷ lệ Depression.** Không áp dụng (đây là chính biến mục tiêu).

**④ Hàm ý cho mô hình của Member 3.**
- Bắt buộc dùng **Stratified K-Fold** (khuyến nghị 5-fold, lặp 10 lần — `RepeatedStratifiedKFold`) để mỗi fold giữ tỷ lệ ≈ 65/35; với 5-fold mỗi fold chỉ có ~20 mẫu, trong đó ~7 mẫu `Yes`, nên chia ngẫu nhiên thường (non-stratified) có thể cho ra fold lệch nghiêm trọng.
- **Không dùng Accuracy làm chỉ số chính.** Ưu tiên **F1-score của lớp Yes**, **ROC-AUC**, và **PR-AUC / Average Precision** (nhạy với lớp thiểu số hơn).
- Cân nhắc `class_weight="balanced"` cho Logistic Regression / Random Forest / SVM; nếu dùng resampling (SMOTE) thì **chỉ áp dụng trên tập train trong từng fold**, không áp dụng lên toàn bộ dữ liệu trước khi chia fold.
- Báo cáo kèm confusion matrix và ngưỡng quyết định (threshold) thay vì chỉ mặc định 0.5.

**⑤ Giới hạn.** 35 mẫu dương tính là rất ít: khoảng tin cậy 95% của tỷ lệ 34.65% (Wilson) xấp xỉ **26%–44%**, tức sai số ±9 điểm phần trăm. Mọi so sánh giữa các mô hình có chênh lệch F1 dưới ~0.05 gần như không phân biệt được về mặt thống kê.

---

#### 2.2 Giới tính, Năm học, Khoảng CGPA, Tình trạng hôn nhân

![Phân bố các biến phân loại](../results/figures/02_05_categorical_distributions.png)

| Biến | Giá trị | Số lượng | Tỷ lệ |
|---|---|---|---|
| `Choose your gender` | Female | 75 | 74.26% |
| | Male | 26 | 25.74% |
| `Your current year of Study` | year 1 | 43 | 42.57% |
| | year 2 | 26 | 25.74% |
| | year 3 | 24 | 23.76% |
| | year 4 | 8 | 7.92% |
| `What is your CGPA?` | 3.50 – 4.00 | 48 | 47.52% |
| | 3.00 – 3.49 | 43 | 42.57% |
| | 2.50 – 2.99 | 4 | 3.96% |
| | 0 – 1.99 | 4 | 3.96% |
| | 2.00 – 2.49 | 2 | 1.98% |
| `Marital status` | No | 85 | 84.16% |
| | Yes | 16 | 15.84% |

**① Quan sát nổi bật nhất.** Mẫu bị lệch mạnh về **sinh viên nữ (74.26%)** và **sinh viên năm 1 (42.57%)**; đồng thời **91/101 (90.1%)** sinh viên có CGPA từ 3.00 trở lên. Ba đặc điểm này cho thấy mẫu khảo sát là một nhóm rất đồng nhất về mặt học lực — gần như không có sinh viên học lực yếu.

**② Nhóm lớn nhất / nhỏ nhất.**
- `gender`: lớn nhất Female 75 (74.26%), nhỏ nhất Male 26 (25.74%).
- `year of Study`: lớn nhất **year 1 = 43 (42.57%)**, nhỏ nhất **year 4 = 8 (7.92%)** — chênh 5.4 lần.
- `CGPA`: lớn nhất **3.50 – 4.00 = 48 (47.52%)**, nhỏ nhất **2.00 – 2.49 = 2 (1.98%)**. Nhóm CGPA < 3.00 chỉ có 10 người (9.9%).
- `Marital status`: lớn nhất **No = 85 (84.16%)**, nhỏ nhất **Yes = 16 (15.84%)**.

**③ Khác biệt về tỷ lệ Depression.** Phân tích chi tiết ở §3.1–§3.4. Tóm tắt trước: khác biệt rõ nhất xuất hiện ở `Marital status` (Yes: 100% trầm cảm vs No: 22.4%), kế đến là `CGPA` (nhóm 2.50–2.99: 75% vs nhóm 3.50–4.00: 27.1%), trong khi `gender` và `year of Study` chỉ cho thấy khác biệt nhỏ, chưa có ý nghĩa thống kê.

**④ Hàm ý cho mô hình của Member 3.**
- **Biến gần như hằng số theo giá trị:** `Marital status` (85/16) và `year 4` (8 người) tạo ra các nhóm rất nhỏ → ước lượng cho các nhóm này rất bất định.
- **CGPA cần xử lý thứ tự (ordinal) chứ không phải one-hot ngây thơ.** Đây là 5 khoảng có thứ tự tự nhiên; dùng `OrdinalEncoder` với thứ tự `["0 - 1.99", "2.00 - 2.49", "2.50 - 2.99", "3.00 - 3.49", "3.50 - 4.00"]` sẽ giữ được thông tin "điểm cao hơn", dùng ít chiều hơn và tránh phân mảnh 5 cột dummy cho 101 dòng. Nếu One-Hot, phải gộp 3 khoảng dưới 3.00 thành "dưới 3.00" **trong Pipeline** (có căn cứ: mỗi khoảng chỉ 2–4 quan sát).
- **`year of Study`** đã được chuẩn hóa chữ thường ở bước làm sạch nên chỉ còn 4 nhãn; vẫn nên encode theo thứ tự năm học (ordinal) thay vì one-hot.
- **`gender`** nhị phân, chỉ cần 1 cột 0/1.
- **Kiểm tra stratification theo cả nhãn và giới tính** nếu muốn; nhưng với 101 dòng, stratify theo 2 biến cùng lúc có thể làm fold mất cân bằng — ưu tiên stratify theo nhãn.

**⑤ Giới hạn.** Vì mẫu nghiêng về nữ, năm 1 và học lực khá/giỏi, các kết luận **không đại diện** cho sinh viên nam, sinh viên năm cuối hay sinh viên học lực yếu. Mô hình huấn luyện trên mẫu này có thể kém chính xác khi triển khai cho nhóm ít xuất hiện trong mẫu.

---

#### 2.3 Tuổi (`Age`)

![Phân bố tuổi](../results/figures/06_age_distribution.png)

| Chỉ số | Giá trị |
|---|---|
| n hợp lệ | 100 (1 thiếu) |
| Mean | 20.53 |
| Median | 19.00 |
| Min – Max | 18 – 24 |
| Q1 – Q3 | 18.00 – 23.00 |
| IQR | 5.00 |
| Skewness | 0.38 |

Phân bố theo từng tuổi: 18 tuổi: **32**; 19: 21; 20: 6; 21: 3; 22: 2; 23: 13; 24: **23** (tổng 100).

**① Quan sát nổi bật nhất.** Phân bố **lưỡng đỉnh (bimodal)** chứ không phải phân bố chuẩn: đỉnh thứ nhất ở **tuổi 18 (32 người, 32.0%)**, sau đó giảm mạnh xuống đáy ở **tuổi 22 (2 người, 2.0%)** rồi tăng trở lại ở **tuổi 24 (23 người, 23.0%)**. Skewness chỉ 0.38 nhưng mean (20.53) lệch khỏi median (19) tới 1.53 năm — dấu hiệu của phân bố hai đỉnh chứ không phải phân bố lệch đơn thuần.

**② Nhóm chiếm tỷ lệ lớn nhất / nhỏ nhất.** Lớn nhất: tuổi 18 (32 người, 32.0%). Nhỏ nhất: tuổi 22 (**2 người, 2.0%**). Boxplot cho thấy Q1 = 18 và Q3 = 23 nên "hộp" chiếm tới 50% dữ liệu chỉ trong 5 năm tuổi.

**③ Khác biệt về tỷ lệ Depression.** So sánh giữa hai nhóm nhãn (chi tiết ở §3.5): median tuổi **giống hệt nhau (19.0)**, mean gần như trùng (No 20.66 vs Yes 20.29). Không có dấu hiệu tuổi phân biệt hai nhóm.

**④ Hàm ý cho mô hình của Member 3.**
- `Age` là biến số duy nhất → cần **impute + scale trong Pipeline**. Vì phân bố lưỡng đỉnh và lệch nhẹ, **median** phù hợp hơn mean cho `SimpleImputer`, và `StandardScaler`/`RobustScaler` nên đặt **sau** bước impute.
- Bản chất `Age` là số nguyên rời rạc (18–24, chỉ 7 giá trị) → có thể dùng trực tiếp như biến số (đơn giản, ít tham số) hoặc thử thêm biến nhị phân `Age >= 23` (nhóm năm cuối/trễ tốt nghiệp) trong bước feature engineering, và so sánh bằng cross-validation.
- Vì tuổi gần như không phân biệt nhãn, đừng kỳ vọng `Age` là feature mạnh — nếu mô hình cho hệ số/importance lớn cho `Age`, đó là dấu hiệu cần kiểm tra lại (nghi overfitting).

**⑤ Giới hạn.** Dải tuổi hẹp (18–24, chỉ 7 giá trị) nên **không thể** khảo sát quan hệ giữa tuổi và trầm cảm trên phạm vi rộng, cũng không thể phát hiện quan hệ phi tuyến đáng tin cậy. 1 giá trị thiếu (1%) sẽ được impute; tỷ lệ thiếu thấp nên ảnh hưởng không đáng kể.

---

#### 2.4 Top 10 ngành học phổ biến nhất (`What is your course?`)

![Top 10 ngành học](../results/figures/07_course_top10.png)

| Hạng | Ngành | Số lượng | Tỷ lệ |
|---|---|---|---|
| 1 | BCS | 18 | 17.8% |
| 2 | Engineering | 17 | 16.8% |
| 3 | BIT | 10 | 9.9% |
| 4 | KOE | 4 | 4.0% |
| 5 | Biomedical science | 4 | 4.0% |
| 6 | Laws | 2 | 2.0% |
| 7 | Engine | 2 | 2.0% |
| 8 | BENL | 2 | 2.0% |
| 9 | Pendidikan Islam | 2 | 2.0% |
| 10 | psychology | 2 | 2.0% |

Bảng đầy đủ: [`results/tables/course_top10_frequency.csv`](../results/tables/course_top10_frequency.csv)

**① Quan sát nổi bật nhất.** Biến này **phân mảnh cực mạnh**: 48 giá trị phân biệt cho 101 quan sát, trong đó **38/48 ngành (79.2%) chỉ xuất hiện đúng 1 lần**. Chỉ **3 ngành có ≥ 5 quan sát** (BCS 18, Engineering 17, BIT 10) và **7 ngành có 2–4 quan sát**. Top 10 chỉ phủ 63/101 = **62.4%** số quan sát.

**② Nhóm chiếm tỷ lệ lớn nhất / nhỏ nhất.** Lớn nhất: **BCS 18 (17.8%)**, kế tiếp **Engineering 17 (16.8%)** và **BIT 10 (9.9%)**. Nhỏ nhất: 38 ngành chỉ có **1 quan sát (1.0% mỗi ngành)** — chiếm gần 4/5 số nhãn nhưng chỉ 37.6% số quan sát.

**③ Khác biệt về tỷ lệ Depression.** Với 1–2 quan sát mỗi ngành, tỷ lệ trầm cảm theo ngành chỉ có thể là 0%, 50% hoặc 100% — **không thể so sánh có ý nghĩa**. Vì vậy báo cáo này **không** đưa ra kết luận về khác biệt trầm cảm giữa các ngành; đây là quyết định có chủ đích, không phải thiếu sót.

**④ Hàm ý cho mô hình của Member 3.**
- One-Hot Encoding ngây thơ sẽ tạo **48 cột dummy cho 101 dòng**; mỗi cột trung bình chỉ có 2 quan sát, 38 cột chỉ có 1 quan sát → **ma trận cực thưa (sparse), variance gần 0, hệ số không ước lượng được ổn định**.
- Khuyến nghị theo thứ tự ưu tiên:
  1. `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5)` — gộp các ngành hiếm vào nhóm `infrequent_sklearn` **một cách có quy tắc, tái lập được**, không dựa trên phán đoán chủ quan.
  2. Giữ nguyên 48 nhãn nhưng dùng mô hình dạng cây (Random Forest / Gradient Boosting) vốn ít nhạy với biến nhiều nhãn.
  3. **Không** dùng target encoding trên toàn bộ dữ liệu (rò rỉ nhãn); nếu dùng phải thực hiện **bên trong** từng fold bằng `TargetEncoder` trong `Pipeline`.
- Nên chạy **ablation**: mô hình có `Course` vs không có `Course` để đo đóng góp thực của biến này; với 38 ngành 1 quan sát, khả năng cao `Course` chỉ đóng góp rất ít hoặc gây nhiễu.
- Ghi nhận quan sát (chỉ để Member 3 cân nhắc, **không** tự động gộp): `Engineering`(17) + `Engine`(2) + `engin`(1) = 20; `KOE`(4) + `Koe`(1) + `koe`(1) = 6. Nếu có tài liệu xác minh mã ngành, có thể gộp — nhưng phải ghi rõ căn cứ trong báo cáo.

**⑤ Giới hạn.** Với n = 101, biến 48 nhãn là **quá nhiều chiều so với cỡ mẫu** (gần 0.5 tham số/người nếu one-hot). Mọi kết luận ở cấp ngành học đều **không có cơ sở thống kê**, và bất kỳ mô hình nào khai thác được "ngành hiếm" đều gần như chắc chắn là **học thuộc (memorization)** chứ không phải học quy luật.

---

#### 3.1 Depression theo Giới tính

![Gender và Depression](../results/figures/08_gender_vs_depression.png)

| Giới tính | No | Yes | Tổng | % Yes (theo hàng) | % góp vào No | % góp vào Yes |
|---|---|---|---|---|---|---|
| Female | 46 | 29 | 75 | **38.7%** | 69.7% | 82.9% |
| Male | 20 | 6 | 26 | **23.1%** | 30.3% | 17.1% |
| Tổng | 66 | 35 | 101 | 34.7% | 100% | 100% |

Bảng: [`results/tables/crosstab_gender_depression.csv`](../results/tables/crosstab_gender_depression.csv)

**① Quan sát nổi bật nhất.** Tỷ lệ tự khai trầm cảm ở nữ là **38.7% (29/75)** so với **23.1% (6/26)** ở nam — chênh 15.6 điểm phần trăm, tương đương **tỷ số nguy cơ quan sát RR ≈ 1.68**. Tuy vậy 82.9% tổng số ca `Yes` đến từ nữ, phần lớn vì nữ chiếm 74.3% mẫu.

**② Nhóm lớn nhất / nhỏ nhất.** Female: 75 người (74.26%) — lớn nhất. Male: 26 người (25.74%) — nhỏ nhất, với chỉ **6 ca dương tính**.

**③ Khác biệt về tỷ lệ Depression.** Có khác biệt mô tả (38.7% vs 23.1%) nhưng **chưa đủ mạnh để kết luận có liên hệ thống kê**: χ²(1) = 2.07, p ≈ 0.15, Cramér's V = 0.14 (liên hệ yếu). Khác biệt này hoàn toàn có thể do dao động lấy mẫu.

**④ Hàm ý cho mô hình của Member 3.** `gender` là biến nhị phân đơn giản (1 cột 0/1), rẻ về số chiều nên **vẫn nên đưa vào** mô hình dù liên hệ yếu; nhưng không nên kỳ vọng nó là feature chính. Nếu mô hình cho `gender` importance rất cao, cần xem lại vì nhóm Male chỉ 26 quan sát. Cũng cần lưu ý: nếu một mô hình chỉ dựa vào gender, nó sẽ thiên về dự đoán `No` cho nam — cần kiểm tra **recall riêng cho từng giới tính** (fairness/subgroup analysis) chứ không chỉ chỉ số tổng.

**⑤ Giới hạn.** Mẫu lệch nữ (3:1) khiến ước lượng cho nam kém tin cậy (n = 26, chỉ 6 ca dương tính; khoảng tin cậy 95% của 23.1% rất rộng, khoảng 11%–42%). Không thể suy rộng ra tỷ lệ trầm cảm theo giới trong toàn bộ sinh viên.

---

#### 3.2 Depression theo Năm học

![Năm học và Depression](../results/figures/09_year_vs_depression.png)

| Năm học | No | Yes | Tổng | % Yes (theo hàng) |
|---|---|---|---|---|
| year 1 | 29 | 14 | 43 | 32.6% |
| year 2 | 16 | 10 | 26 | 38.5% |
| year 3 | 14 | 10 | 24 | **41.7%** |
| year 4 | 7 | 1 | 8 | **12.5%** |
| Tổng | 66 | 35 | 101 | 34.7% |

Bảng: [`results/tables/crosstab_year_depression.csv`](../results/tables/crosstab_year_depression.csv)

**① Quan sát nổi bật nhất.** Tỷ lệ `Yes` tăng dần từ năm 1 (32.6%) đến năm 3 (**41.7%**), rồi giảm mạnh ở năm 4 (**12.5%**, chỉ 1/8 người). Điểm đáng chú ý là **năm 4 có tỷ lệ thấp nhất nhưng cỡ nhóm nhỏ nhất** — chỉ cần 1 người đổi nhãn thì tỷ lệ nhảy từ 12.5% lên 25%.

**② Nhóm lớn nhất / nhỏ nhất.** Lớn nhất: **year 1 = 43 (42.57%)**. Nhỏ nhất: **year 4 = 8 (7.92%)**.

**③ Khác biệt về tỷ lệ Depression.** Khác biệt mô tả giữa year 3 (41.7%) và year 4 (12.5%) là 29.2 điểm phần trăm (RR ≈ 3.33), nhưng **không có ý nghĩa thống kê**: χ²(3) = 2.51, p ≈ 0.47, Cramér's V = 0.16. Toàn bộ biến thiên quan sát được nằm trong phạm vi dao động ngẫu nhiên của một mẫu n = 101.

**④ Hàm ý cho mô hình của Member 3.** Giữ `year of Study` dưới dạng **ordinal** (1→4) vì có thứ tự tự nhiên và chỉ 4 mức; dùng one-hot sẽ tạo 4 cột gần như trùng lặp thông tin. Vì liên hệ với nhãn rất yếu, cần đặc biệt cảnh giác nếu mô hình gán importance cao cho biến này — đó có thể là dấu hiệu overfitting vào nhóm year 4 (8 quan sát). Với 4 fold nhỏ như vậy, nên **stratify theo nhãn** để tránh có fold không có ca `Yes` nào ở một số năm học.

**⑤ Giới hạn.** Nhóm year 4 (n = 8, 1 ca dương tính) quá nhỏ để kết luận bất cứ điều gì. Nhìn chung, dữ liệu cắt ngang không cho biết sinh viên có thay đổi trạng thái tâm lý theo thời gian hay không — so sánh "năm 1 vs năm 4" ở đây là so sánh **các nhóm người khác nhau**, không phải theo dõi cùng một người.

---

#### 3.3 Depression theo Khoảng CGPA

![CGPA và Depression](../results/figures/10_cgpa_vs_depression.png)

| CGPA | No | Yes | Tổng | % Yes (theo hàng) |
|---|---|---|---|---|
| 0 – 1.99 | 4 | 0 | 4 | 0.0% |
| 2.00 – 2.49 | 2 | 0 | 2 | 0.0% |
| 2.50 – 2.99 | 1 | 3 | 4 | **75.0%** |
| 3.00 – 3.49 | 24 | 19 | 43 | 44.2% |
| 3.50 – 4.00 | 35 | 13 | 48 | 27.1% |

Bảng: [`results/tables/crosstab_cgpa_depression.csv`](../results/tables/crosstab_cgpa_depression.csv)

**① Quan sát nổi bật nhất.** Bức tranh **không đơn điệu**: nhóm CGPA **2.50–2.99** có tỷ lệ `Yes` cao nhất (**75.0%**, 3/4), trong khi hai nhóm CGPA thấp nhất (0–1.99 và 2.00–2.49, tổng 6 người) lại có **0% `Yes`**. Nhóm lớn nhất 3.50–4.00 có tỷ lệ thấp nhất trong các nhóm đủ lớn (**27.1%**, 13/48), còn nhóm 3.00–3.49 là **44.2%** (19/43).

**② Nhóm lớn nhất / nhỏ nhất.** Lớn nhất: **3.50 – 4.00 = 48 (47.52%)**. Nhỏ nhất: **2.00 – 2.49 = 2 (1.98%)**.

**③ Khác biệt về tỷ lệ Depression.** Có khác biệt mô tả rõ nhất trong các biến nhân khẩu: 2.50–2.99 (75.0%) vs 3.50–4.00 (27.1%) ⇒ **RR ≈ 2.77**. χ²(4) = 9.00, p ≈ 0.061, Cramér's V = 0.30 — **sát ngưỡng 0.05 nhưng chưa đạt**, và quan trọng hơn: **giả định của kiểm định χ² bị vi phạm** (ô nhỏ nhất có expected count = 0.69 < 1, chỉ 6/101 quan sát nằm dưới CGPA 3.00).

> **Cập nhật (kiểm định không dựa vào giả định χ²):** đã bổ sung **Monte Carlo permutation test**
> (10.000 hoán vị) — xem `notebooks/06_statistical_analysis.ipynb` và
> `results/tables/association_tests.csv`. Kết quả **p = 0.051**, tức vẫn **sát ngưỡng nhưng
> chưa vượt qua 0.05**. Kết luận "chưa đủ căn cứ khẳng định có liên hệ" vì vậy **giữ nguyên**,
> nay được củng cố bằng hai kiểm định độc lập (χ² tiệm cận p = 0.061; Monte Carlo p = 0.051).

**④ Hàm ý cho mô hình của Member 3.** Đây là biến có **tín hiệu mô tả mạnh nhất trong 6 feature chính**, nhưng cũng là biến **dễ gây ảo giác nhất**: 3 nhóm dưới CGPA 3.00 chỉ có 10 quan sát, one-hot sẽ tạo 3 cột gần như hằng số. Khuyến nghị: (a) encode **ordinal** theo 5 mức; hoặc (b) gộp thành 3 mức có căn cứ (`< 3.00`: 10 người; `3.00–3.49`: 43; `3.50–4.00`: 48) — việc gộp này có cơ sở thống kê rõ ràng (cỡ nhóm) và phải thực hiện **bên trong Pipeline**; (c) chạy thêm mô hình **chỉ với CGPA** để xem biến này tự nó giải thích được bao nhiêu, tránh nhầm lẫn với các biến khác. Không được viết "CGPA thấp gây trầm cảm" — chỉ được viết "trong mẫu, nhóm CGPA 2.50–2.99 có tỷ lệ tự khai trầm cảm cao hơn".

**⑤ Giới hạn.** Đây là ví dụ điển hình của **nguy cơ diễn giải sai do cỡ nhóm nhỏ**: 75% chỉ dựa trên **3 người**. Nếu khảo sát lại, tỷ lệ này có thể đảo hoàn toàn. Ngoài ra, CGPA là tự khai báo theo khoảng, không phải điểm thực, và không có dữ liệu về thời điểm — không thể xác định trầm cảm xuất hiện trước hay sau khi kết quả học tập thay đổi.

---

#### 3.4 Depression theo Tình trạng hôn nhân

![Marital status và Depression](../results/figures/11_marital_vs_depression.png)

| Marital status | No | Yes | Tổng | % Yes (theo hàng) |
|---|---|---|---|---|
| No | 66 | 19 | 85 | 22.4% |
| Yes | 0 | 16 | 16 | **100.0%** |
| Tổng | 66 | 35 | 101 | 34.7% |

Bảng: [`results/tables/crosstab_marital_depression.csv`](../results/tables/crosstab_marital_depression.csv)

**① Quan sát nổi bật nhất.** **Toàn bộ 16 sinh viên khai `Marital status = Yes` đều khai có trầm cảm (16/16 = 100.0%)**, trong khi nhóm `No` chỉ 22.4% (19/85). Đây là mức tách biệt gần hoàn hảo (RR ≈ 4.47; χ²(1) = 35.85, **p < 0.0001**, Cramér's V = **0.60** — liên hệ mạnh nhất trong toàn bộ EDA).

**② Nhóm lớn nhất / nhỏ nhất.** Lớn nhất: **No = 85 (84.16%)**. Nhỏ nhất: **Yes = 16 (15.84%)**.

**③ Khác biệt về tỷ lệ Depression.** Đây là khác biệt lớn nhất và có ý nghĩa thống kê duy nhất trong 4 biến nhân khẩu. **Tuy nhiên phải đọc kèm cảnh báo:** tỷ lệ 100% là dấu hiệu của **một trong ba khả năng**, và EDA **không đủ khả năng phân biệt** chúng:
1. Liên hệ thật giữa tình trạng hôn nhân và trầm cảm;
2. **Lỗi mã hóa biến** (ví dụ cột này thực chất ghi nhận một thông tin khác, hoặc `Yes` được hiểu sai nghĩa);
3. **Lỗi chọn mẫu/đăng ký** — nhóm nhỏ 16 người không đại diện.

Kiểm tra nhanh cho thấy nhóm `Yes` **không phải chỉ là sinh viên lớn tuổi**: tuổi của 16 người này trải từ 18 đến 24 (18 tuổi có 3 người, 19 tuổi 4 người, 20 tuổi 1, 22 tuổi 1, 23 tuổi 2, 24 tuổi 5). Nghĩa là hiện tượng "kết hôn → 100% trầm cảm" xuất hiện ở cả sinh viên 18 tuổi, điều rất bất thường và càng củng cố nghi vấn lỗi dữ liệu.

**④ Hàm ý cho mô hình của Member 3 — cảnh báo quan trọng nhất của báo cáo này.**
- `Marital status` sẽ **gần như tách hoàn hảo** nhãn: chỉ cần một luật `if Marital == Yes then Depression = Yes` đã đạt **precision 100%** trên 16 ca đó. Bất kỳ mô hình nào (đặc biệt cây quyết định) sẽ **học thuộc luật này ngay ở split đầu tiên**, khiến CV score tăng vọt nhưng **không phản ánh năng lực dự báo thật**.
- Đây là dạng **near-perfect separation / potential leakage by proxy**, tương tự trường hợp `Did you seek any specialist for a treatment?` mà nhóm đã loại bỏ — và cần được xử lý với mức cảnh báo tương đương.
- **Khuyến nghị bắt buộc:** chạy **3 kịch bản** và báo cáo song song: (i) đủ 6 feature; (ii) bỏ `Marital status`; (iii) bỏ cả `Marital status` và `Course`. Nếu mô hình ở (i) tốt hơn hẳn so với (ii), phải nêu rõ trong báo cáo rằng hiệu năng chủ yếu đến từ một biến có nghi vấn chất lượng.
- **Cần xác minh với nguồn dữ liệu gốc** (mô tả khảo sát trên Kaggle) trước khi dùng biến này để kết luận. Nếu không xác minh được, phương án an toàn là **loại `Marital status` khỏi mô hình chính** và chỉ trình bày như một phát hiện EDA.
- Nếu vẫn giữ biến, phải thực hiện **stratified CV theo cả nhãn và `Marital status`** để tránh fold không có ca `Marital = Yes`, và ghi chú trong phần hạn chế.

**⑤ Giới hạn.** n = 16 là rất nhỏ; tỷ lệ 100% có khoảng tin cậy 95% (Wilson) khoảng **80%–100%** — vẫn rất cao, nhưng cỡ nhóm nhỏ cộng với mức tách biệt bất thường khiến **nghi vấn chất lượng dữ liệu quan trọng hơn bản thân con số**. Trong dữ liệu tự khai báo về chủ đề nhạy cảm, sai lệch báo cáo (social desirability bias) và lỗi nhập liệu cũng có khả năng cao hơn bình thường.

---

#### 3.5 Tuổi theo nhóm Depression

![Age theo Depression](../results/figures/12_age_vs_depression.png)

| Nhóm | n | Mean | Median | Q1 | Q3 | IQR |
|---|---|---|---|---|---|---|
| Depression = No | 65 | 20.66 | 19.0 | 18.0 | 24.0 | 6.0 |
| Depression = Yes | 35 | 20.29 | 19.0 | 18.0 | 23.0 | 5.0 |

**① Quan sát nổi bật nhất.** Hai phân bố tuổi **gần như trùng khít**: median bằng nhau (19.0), mean chênh chỉ **0.37 năm**, Q1 bằng nhau (18.0), Q3 chênh 1 năm. Violin plot cho thấy cả hai nhóm đều **lưỡng đỉnh** với đỉnh tại ~18–19 và ~24 tuổi, và hình dạng gần như đồng nhất.

**② Nhóm lớn nhất / nhỏ nhất.** Về cỡ nhóm: No (n = 65) lớn hơn Yes (n = 35). Về giá trị tuổi: cả hai nhóm đều trải toàn dải 18–24, không nhóm nào chiếm một vùng tuổi riêng.

**③ Khác biệt về tỷ lệ Depression.** **Không có khác biệt đáng chú ý.** IQR của nhóm `No` rộng hơn 1 năm và Q3 cao hơn 1 năm, nhưng đây là khác biệt rất nhỏ so với độ phân tán của dữ liệu (sd ≈ 2.4–2.6). Tuổi **không** phải biến phân biệt hai nhóm trong mẫu này.

**④ Hàm ý cho mô hình của Member 3.** Đây là **tín hiệu âm (negative result) có giá trị**: nếu mô hình gán importance lớn cho `Age`, đó là dấu hiệu **overfitting** hoặc **rò rỉ** chứ không phải quy luật thật. Nên dùng kết quả này làm **baseline kiểm tra độ hợp lý** (sanity check) của mô hình. Về mặt kỹ thuật, vẫn giữ `Age` trong Pipeline (impute median + scale) vì chi phí thấp, nhưng cần nêu rõ trong báo cáo rằng biến này không cho thấy khác biệt mô tả.

**⑤ Giới hạn.** Dải tuổi hẹp (18–24) và phân bố lưỡng đỉnh khiến các kiểm định vị trí (t-test, Mann–Whitney) có **power rất thấp**; kết quả "không khác biệt" có thể là do thiếu power chứ không hẳn do không có liên hệ. Ngoài ra tuổi trong khảo sát sinh viên thường gắn chặt với năm học, nên hai biến có thể che khuất nhau (confounding) — EDA đơn biến không tách được hiệu ứng này.

---

> **Lưu ý phạm vi:** `Do you have Anxiety?` và `Do you have Panic attack?` **chỉ phục vụ phân tích ngữ cảnh**, **không** được đưa vào tập feature chính (cùng lý do với `Did you seek any specialist for a treatment?`: triệu chứng đồng diễn và thông tin phát sinh sau, có nguy cơ gây rò rỉ nhãn).

![Heatmap triệu chứng đồng diễn](../results/figures/13_comorbid_heatmaps.png)

**Bảng 1 — Depression × Anxiety**

| | Anxiety = No | Anxiety = Yes | Tổng | % Anxiety = Yes (theo hàng) |
|---|---|---|---|---|
| Depression = No | 50 | 16 | 66 | 24.2% |
| Depression = Yes | 17 | 18 | 35 | **51.4%** |
| Tổng | 67 | 34 | 101 | — |

Bảng: [`results/tables/crosstab_depression_anxiety.csv`](../results/tables/crosstab_depression_anxiety.csv)

**Bảng 2 — Depression × Panic attack**

| | Panic = No | Panic = Yes | Tổng | % Panic = Yes (theo hàng) |
|---|---|---|---|---|
| Depression = No | 50 | 16 | 66 | 24.2% |
| Depression = Yes | 18 | 17 | 35 | **48.6%** |
| Tổng | 68 | 33 | 101 | — |

Bảng: [`results/tables/crosstab_depression_panic_attack.csv`](../results/tables/crosstab_depression_panic_attack.csv)

**① Quan sát nổi bật nhất.** Tỷ lệ đồng mắc rất cao và **gần như đối xứng**: trong 35 người khai có trầm cảm, **18 người (51.4%)** cũng khai có lo âu và **17 người (48.6%)** cũng khai có cơn hoảng loạn. Ở chiều ngược lại: trong 34 người khai có lo âu, **18 người (52.9%)** khai có trầm cảm — so với **25.4% (17/67)** ở nhóm không lo âu (**RR ≈ 2.09**). Với panic attack: **51.5% (17/33)** vs **26.5% (18/68)** (**RR ≈ 1.95**).

**② Nhóm lớn nhất / nhỏ nhất.** Ô lớn nhất ở cả hai bảng là **Depression = No & symptom = No (50 người)**. Ô nhỏ nhất: **Depression = No & Anxiety = Yes (16)** và **Depression = Yes & Panic = Yes (17)** — tức cả 4 ô của mỗi bảng đều có cỡ 16–50, đủ lớn để mô tả.

**③ Khác biệt về tỷ lệ Depression.** Có liên hệ thống kê **có ý nghĩa** với cả hai triệu chứng: Anxiety χ²(1) = 7.57, **p ≈ 0.006**, V = 0.27; Panic attack χ²(1) = 6.15, **p ≈ 0.013**, V = 0.25. Cả hai đều ở mức liên hệ **yếu đến trung bình**, và không kiểm định nào cho phép kết luận nhân quả hay thứ tự xuất hiện.

**④ Hàm ý cho mô hình của Member 3.** Đây chính là **minh chứng định lượng cho quyết định loại hai biến này khỏi feature chính**:
- Nếu đưa `Anxiety` vào mô hình, chỉ riêng nó đã nâng xác suất dự đoán `Depression = Yes` lên hơn gấp đôi → mô hình sẽ đạt AUC cao "giả tạo" nhưng vô dụng trong thực tế, vì khi triển khai ta **không có** thông tin triệu chứng đồng diễn để dự báo trầm cảm (và nếu có thì đã biết bệnh nhân có vấn đề tâm lý rồi).
- Đây là dạng **rò rỉ dữ liệu do biến đại diện (proxy leakage)**, không phải feature hợp lệ.
- Nếu nhóm muốn có một mô hình "sàng lọc bằng bảng hỏi triệu chứng", đó là **bài toán khác** và phải khai báo rõ trong phần phương pháp, không được trộn với mô hình chính.
- Có thể dùng hai biến này cho **phân tích phụ** (ví dụ mô tả gánh nặng đồng mắc) trong phần thảo luận.

**⑤ Giới hạn.** Đây là **tự khai báo đồng thời tại một thời điểm** trong cùng một bảng hỏi ⇒ không thể xác định cái nào xuất hiện trước, không thể phân biệt "triệu chứng của cùng một hội chứng" với "hai rối loạn độc lập", và chịu ảnh hưởng của **thiên lệch trả lời nhất quán** (người đã khai `Yes` cho một câu về sức khỏe tâm lý có xu hướng khai `Yes` cho các câu tiếp theo). Do đó con số 51.4% không nên được trích dẫn như tỷ lệ đồng mắc thực tế trong quần thể.

---

| # | Phát hiện từ EDA | Hành động cụ thể trong Pipeline |
|---|---|---|
| 1 | Mất cân bằng nhẹ 65.35% / 34.65% | `StratifiedKFold(n_splits=5, shuffle=True, random_state=...)`, lặp nhiều lần; chỉ số chính = F1 (lớp Yes) + ROC-AUC + PR-AUC; `class_weight="balanced"` |
| 2 | 1 NaN ở `Age` (dòng index 43) | `SimpleImputer(strategy="median")` **bên trong** Pipeline, fit trên từng fold train — không điền trước khi chia fold |
| 3 | `Age` là số, phân bố lưỡng đỉnh, dải hẹp 18–24 | Impute median → `StandardScaler`; không kỳ vọng importance cao |
| 4 | `Course`: 48 nhãn, 38 nhãn chỉ 1 quan sát | `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5)`; hoặc dùng mô hình cây; **ablation có/không có `Course`** |
| 5 | `CGPA` là khoảng có thứ tự, 90.1% từ 3.00 trở lên, 3 nhóm dưới 3.00 chỉ 10 người | `OrdinalEncoder` theo thứ tự 5 mức, hoặc gộp 3 mức (`<3.00`, `3.00–3.49`, `3.50–4.00`) — gộp **trong** Pipeline |
| 6 | `year of Study` chỉ 4 mức có thứ tự | Encode ordinal 1→4, không one-hot |
| 7 | `gender` nhị phân, liên hệ yếu (p ≈ 0.15) | 1 cột 0/1; báo cáo thêm recall theo từng giới tính |
| 8 | **`Marital status` tách hoàn hảo nhãn (16/16 = 100% Yes)** | **Cảnh báo:** chạy ablation (i) đủ 6 biến / (ii) bỏ `Marital status`; xác minh ý nghĩa biến với nguồn dữ liệu gốc; nếu không xác minh được → loại khỏi mô hình chính |
| 9 | Anxiety/Panic liên hệ có ý nghĩa (p ≈ 0.006 / 0.013) | **Không** đưa vào feature; chỉ trình bày ở phần phân tích ngữ cảnh/thảo luận |
| 10 | n = 101, mỗi fold ~20 mẫu (~7 ca Yes) | Báo cáo mean ± std qua nhiều lần lặp; không chọn mô hình dựa trên một lần chia; không tinh chỉnh quá nhiều siêu tham số (nguy cơ overfit vào CV) |

---

1. **Cỡ mẫu nhỏ (n = 101).** Mỗi fold 5-fold chỉ có ~20 quan sát (~7 ca dương tính). Khoảng tin cậy của mọi tỷ lệ đều rộng (ví dụ tỷ lệ dương tính 34.65% có CI 95% ≈ 26%–44%). Mọi khác biệt dưới ~10 điểm phần trăm giữa các nhóm nhỏ gần như không phân biệt được với nhiễu.
2. **Tính chất tự khai báo (self-report).** Nhãn trầm cảm là câu hỏi tự đánh giá `Yes/No`, **không** dựa trên thang đo chuẩn hóa (PHQ-9, DASS-21) hay chẩn đoán lâm sàng. Do đó nhãn phản ánh **nhận thức chủ quan**, chịu ảnh hưởng của social desirability bias, định kiến về sức khỏe tâm thần và khả năng hiểu câu hỏi khác nhau giữa người trả lời. Đây là **nhãn nhiễu (noisy label)**, đặt trần cho độ chính xác tối đa mà mô hình có thể đạt.
3. **Thiết kế cắt ngang.** Chỉ một thời điểm, không theo dõi dọc ⇒ **không thể** suy ra thứ tự thời gian hay quan hệ nhân quả (đã nêu ở §0).
4. **Mẫu không đại diện.** Nghiêng mạnh về nữ (74.3%), năm 1 (42.6%), CGPA ≥ 3.00 (90.1%). Không có thông tin về trường/địa phương, không có nhóm đối chứng, không có trọng số khảo sát ⇒ kết quả **không suy rộng** được cho toàn bộ sinh viên.
5. **Chất lượng biến phân loại.** `Course` phân mảnh 48 nhãn với 38 nhãn đơn lẻ; `Marital status` tách hoàn hảo nhãn (nghi vấn lỗi dữ liệu/mã hóa). Cả hai đều là **rủi ro trực tiếp** cho bước mô hình hóa.
6. **Không có kiểm định đa biến.** EDA này chỉ khảo sát từng biến với nhãn; không kiểm soát confounding (ví dụ tuổi ↔ năm học ↔ tình trạng hôn nhân có thể đan xen). Mọi kết luận "biến X liên hệ với nhãn" ở đây là **liên hệ thô (marginal), chưa hiệu chỉnh**.
7. **Không có tập kiểm định ngoài (external validation).** Mọi đánh giá mô hình chỉ trong nội bộ mẫu; hiệu năng CV không đảm bảo giữ nguyên trên dữ liệu mới.

---

#### 7.1 Kiểm định thống kê bổ sung (ngoài notebook, cùng dữ liệu đã làm sạch)

Kiểm định χ² Pearson (không hiệu chỉnh liên tục), Cramér's V, và tỷ số nguy cơ quan sát (RR). **Chỉ mang tính thăm dò**; các giá trị p **không** được dùng để khẳng định nhân quả và **không** thay thế kiểm định đa biến.

| Biến so với nhãn | χ² | df | p | Cramér's V | Expected count nhỏ nhất | Ghi chú |
|---|---|---|---|---|---|---|
| `Choose your gender` | 2.07 | 1 | 0.150 | 0.143 | 9.01 | Đủ điều kiện χ² |
| `Your current year of Study` | 2.51 | 3 | 0.474 | 0.157 | 2.77 | 1/8 ô có expected < 5 → diễn giải thận trọng |
| `What is your CGPA?` | 9.00 | 4 | 0.061 | 0.298 | **0.69** | **Vi phạm giả định** (6/10 ô có expected < 5, nhỏ nhất 0.69) → không kết luận |
| `Marital status` | 35.85 | 1 | **< 0.0001** | **0.596** | 5.54 | Liên hệ mạnh nhất; **kèm cảnh báo lỗi dữ liệu** |
| `Do you have Anxiety?` | 7.57 | 1 | **0.006** | 0.274 | 11.78 | Biến loại khỏi feature chính |
| `Do you have Panic attack?` | 6.15 | 1 | **0.013** | 0.247 | 11.44 | Biến loại khỏi feature chính |

Tỷ số nguy cơ quan sát (RR) đáng chú ý: Married vs Not **4.47**; CGPA 2.50–2.99 vs 3.50–4.00 **2.77**; Anxiety Yes vs No **2.09**; Panic Yes vs No **1.95**; Female vs Male **1.68**; year 3 vs year 4 **3.33** (dựa trên 1 ca ở year 4 → không đáng tin).

> **Bổ sung — kiểm định phù hợp cỡ mẫu nhỏ:** xem `notebooks/06_statistical_analysis.ipynb`,
> `results/tables/association_tests.csv`, `results/tables/age_normality_mwu.csv`,
> `results/tables/table1_baseline_characteristics.csv`. Tóm tắt: Fisher exact xác nhận
> `Marital status` (p < 0.001, V = 0.60) và `Treatment` (p = 0.001, V = 0.35); Monte Carlo χ²
> cho `CGPA` p = 0.051 (biên); Shapiro–Wilk cho thấy `Age` không phân bố chuẩn (p < 0.001)
> nên Mann–Whitney U (p = 0.569) là kiểm định đúng và không cho thấy khác biệt.

#### 7.2 Bảng ánh xạ biểu đồ ↔ mục báo cáo

| Tệp | Nội dung | Mục |
|---|---|---|
| `01_target_distribution.png` | Phân bố nhãn | §2.1 |
| `02_05_categorical_distributions.png` | 4 biến phân loại | §2.2 |
| `06_age_distribution.png` | Histogram + KDE, Boxplot tuổi | §2.3 |
| `07_course_top10.png` | Top 10 ngành | §2.4 |
| `08_gender_vs_depression.png` | Gender × nhãn (số lượng + 100%) | §3.1 |
| `09_year_vs_depression.png` | Năm học × nhãn | §3.2 |
| `10_cgpa_vs_depression.png` | CGPA × nhãn | §3.3 |
| `11_marital_vs_depression.png` | Hôn nhân × nhãn | §3.4 |
| `12_age_vs_depression.png` | Boxplot + Violin tuổi theo nhãn | §3.5 |
| `13_comorbid_heatmaps.png` | Heatmap Anxiety & Panic | §4 |
| `14_cramers_v_heatmap.png` | Ma trận Cramér's V toàn bộ biến (bổ sung) | §7.1 |
| `15_treatment_vs_depression.png` | `Treatment` × nhãn (bổ sung) | §7.1 |
| `16_course_long_tail.png` | Đuôi dài `Course` + so sánh `min_frequency=5` | §2.4 |
| `17_marital_yes_breakdown.png` | Phân rã 16 ca `Marital = Yes` theo tuổi/năm/gới tính | §3.4 |

#### 7.3 Bảng số liệu đã xuất

`course_top10_frequency.csv`, `crosstab_gender_depression.csv`, `crosstab_year_depression.csv`, `crosstab_cgpa_depression.csv`, `crosstab_marital_depression.csv`, `crosstab_depression_anxiety.csv`, `crosstab_depression_panic_attack.csv` — tất cả trong [`results/tables/`](../results/tables).

Bổ sung (sinh bởi `notebooks/06_statistical_analysis.ipynb`): `table1_baseline_characteristics.csv`,
`association_tests.csv`, `age_normality_mwu.csv`, `age_vs_categorical.csv`, `cramers_v_matrix.csv`,
`crosstab_depression_treatment.csv`, `duplicate_feature_groups.csv`,
`course_normalization_log.csv`, `course_long_tail.csv`.

## Phần 4 — Phương pháp & Thiết kế thực nghiệm

Phần này trình bày lý do lựa chọn mô hình, kiến trúc pipeline chống rò rỉ dữ liệu, cơ sở lý thuyết
của từng thuật toán và hệ thống **10 kịch bản thực nghiệm** (E0–E2, S1a–S1b, S2–S6).

> *Nguồn: `report/literature_review_methodology.md §4` — số mục được giữ nguyên như tệp gốc để bảo toàn tham chiếu chéo.*

#### 4.1 Luồng xử lý dữ liệu trong Pipeline
 
Dữ liệu đầu vào gồm 101 quan sát và 6 đặc trưng được xử lý khép kín theo sơ đồ chống rò rỉ (notebooks/03_pipeline_leakage_check.ipynb):
 
X (101 × 6) → ColumnTransformer (fit CHỈ trên train fold) →  
├── Cột số (Age): SimpleImputer(strategy="median") → StandardScaler (cho LR, SVM)  
└── Cột phân loại (5 biến): SimpleImputer(strategy="most_frequent") → OneHotEncoder(handle_unknown="ignore")  
→ Pipeline → Classifier
 
#### 4.2 Chỉ số đánh giá
 
- **Chỉ số chính:** F1(Yes), cân bằng giữa Precision và Recall của lớp Yes.
 
- **Chỉ số đồng chính:** Recall(Yes), tức tỷ lệ ca Yes không bị bỏ sót.
 
- **Chỉ số phụ:** Accuracy, Precision(Yes), ROC-AUC, PR-AUC.
 
- Quy ước: nhãn dương là Yes = 1; zero_division=0; độ lệch chuẩn tính với ddof=1.
 
Accuracy chỉ mang tính tham khảo vì Dummy luôn đoán No vẫn đạt khoảng 65,35%.
 
#### 4.3 Mười thí nghiệm
 
|                          |                                                        |                                                           |
|--------------------------|--------------------------------------------------------|-----------------------------------------------------------|
| **ID**                   | **Mô tả**                                              | **Vai trò**                                               |
| E0_main                  | 5-Fold CV phân tầng, siêu tham số cố định              | Kết quả chính                                             |
| E1_nested                | Nested CV (outer = 5 fold, inner = 3 fold), GridSearch | Tuning không rò rỉ                                        |
| E2_repeated              | Repeated CV (5×10 = 50 fold), cấu hình E0              | Đo độ dao động                                            |
| S1a_drop_course          | E0 nhưng bỏ cột Course                                 | Phân tích độ nhạy                                         |
| S1b_course_min_freq5     | E0 nhưng Course dùng min_frequency=5                   | Phân tích độ nhạy                                         |
| S2_class_weight_balanced | E0 nhưng class_weight='balanced'                       | Phân tích độ nhạy                                         |
| S3_plus_anxiety_panic    | E0 cộng thêm Anxiety và Panic attack                   | Phụ; khác khung nghiên cứu chính, không so sánh trực tiếp |
| S4_ordinal_year_cgpa     | E0 nhưng `Year`/`CGPA` dùng `OrdinalEncoder`           | Độ nhạy: kiểm tra cấu trúc thứ tự và giảm số chiều        |
| S5_course_normalized     | E0 nhưng `Course` chuẩn hóa theo từ điển có kiểm chứng | Độ nhạy: đo đóng góp của việc làm sạch chính tả            |
| S6_threshold_tuning      | Ngưỡng chọn trên inner-CV (F2; Recall ≥ 0.70 / 0.80)   | Phục vụ RQ3 — đánh đổi Precision–Recall                   |
 
Quy tắc: không thay kết quả chính (E0) bằng một cấu hình phụ chỉ vì cấu hình đó cho điểm cao hơn.

Với S4, thứ tự hạng mục được khai báo tường minh (`year 1 < year 2 < year 3 < year 4`;
`0 - 1.99 < 2.00 - 2.49 < 2.50 - 2.99 < 3.00 - 3.49 < 3.50 - 4.00`) trong `src/config.py`,
không suy ra từ dữ liệu nên không phát sinh rò rỉ. Với S5, từ điển chuẩn hóa `Course` chỉ gộp
các biến thể viết hoa/thường và lỗi viết tắt hiển nhiên, mỗi mục đều có giải trình và được xuất
log ra `results/tables/course_normalization_log.csv` (48 → 38 nhãn). Với S6, ngưỡng được chọn
trên inner-CV của riêng tập train rồi mới áp lên outer test, nên ước lượng vẫn không rò rỉ.
 
#### 4.4 Quy tắc chống rò rỉ dữ liệu
 
- Toàn bộ bước impute, scale và encode nằm trong Pipeline + ColumnTransformer, chỉ fit trên train fold.
 
- Mọi mô hình (trừ E2) dùng cùng 5 fold: StratifiedKFold(shuffle=True, random_state=42).
 
- Tham số được chốt trước khi chạy, không thay đổi sau khi xem kết quả.
 
- Việc kiểm tra các mục C1–C10 trong notebooks/03_pipeline_leakage_check.ipynb được báo cáo là đạt trong experimental_results.md.
 
#### 4.5 Hạn chế đã ghi nhận so với khuyến nghị của EDA
 
- Mã hóa thứ tự cho CGPA và Year: EDA khuyến nghị và **đã được triển khai** thành thí nghiệm S4.
  Kết quả cho thấy ordinal **không cải thiện** F1/Recall (với LR, F1 giảm từ 0.666 xuống 0.635),
  nên One-Hot vẫn là cấu hình chính. Đây là kết luận dựa trên thực nghiệm, không còn là hướng phát triển.

- Chuẩn hóa `Course` có kiểm chứng: đã triển khai thành S5 (48 → 38 nhãn). Hiệu năng chênh
  không đáng kể (≤ 0.012, nhỏ hơn 1 std), nên giá trị của bước này nằm ở tính nhất quán dữ
  liệu chứ không phải điểm số.
 
- Tối ưu ngưỡng quyết định cho RQ3: đã triển khai thành S6, nâng Recall(Yes) từ 0.543 lên
  0.657–0.714 khi ràng buộc Recall ≥ 0.70.

- EDA yêu cầu ablation bỏ Marital status: đã bổ sung thành S7 (`src/ablation_marital.py`). Kết quả cho thấy
  gần như toàn bộ tín hiệu dự đoán đến từ biến này; vẫn cần xác minh ý nghĩa/mã hóa của biến với nguồn dữ liệu gốc.

> *Nguồn: `report/theory_and_experimental_design.md` — số mục được giữ nguyên như tệp gốc.*

#### 1.1 Phát biểu bài toán phân loại nhị phân có giám sát

Bài toán đặt ra là dự đoán trạng thái trầm cảm tự khai báo (`Do you have Depression?`) của sinh viên đại học dựa trên 6 đặc trưng nhân khẩu học và học tập nền tảng (`Choose your gender`, `Age`, `What is your course?`, `Your current year of Study`, `What is your CGPA?`, `Marital status`).

Cho tập dữ liệu gồm $N = 101$ quan sát $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$, trong đó $\mathbf{x}_i \in \mathbb{R}^d$ là vector đặc trưng đầu vào sau biến đổi qua `ColumnTransformer` và $y_i \in \{0, 1\}$ là nhãn mục tiêu tự khai báo (`0`: No — 66 mẫu [65.35%], `1`: Yes — 35 mẫu [34.65%]). Mục tiêu là xây dựng hàm ước lượng xác suất $\hat{p}(\mathbf{x}) = P(y = 1 \mid \mathbf{x})$ ánh xạ sang dự đoán $\hat{y} \in \{0, 1\}$ sao cho tối đa hóa khả năng nhận diện lớp thiểu số `Yes` mà không làm rò rỉ dữ liệu.

> **Ràng buộc diễn giải bắt buộc:** Dữ liệu mang tính chất cắt ngang (*cross-sectional*), tự khai báo (*self-report*) và cỡ mẫu nhỏ ($n = 101$). Nhãn dự đoán không phải chẩn đoán lâm sàng, và mô hình không phải công cụ chẩn đoán hay sàng lọc lâm sàng. Mọi trọng số hay mức độ quan trọng đặc trưng học được từ thuật toán chỉ phản ánh **mối liên hệ thống kê quan sát được trong mẫu**, không phải quan hệ nhân quả; kết quả chỉ áp dụng trên bộ dữ liệu này.

---

#### 1.2 Nguyên lý các mô hình học máy sử dụng

##### 1.2.1 Mô hình chuẩn tối thiểu: Dummy Classifier (`most_frequent`)
* **Nguyên lý:** Không sử dụng thông tin từ ma trận đặc trưng $\mathbf{X}$, luôn dự đoán nhãn xuất hiện nhiều nhất trong tập huấn luyện (`y = 0`, tức `No`).
* **Ý nghĩa lý thuyết:** Thiết lập ngưỡng sàn (*lower-bound baseline*) về độ chính xác phân loại ngây thơ. Do không bao giờ dự đoán `Yes`, Precision(Yes) và F1(Yes) của Dummy bằng $0$ (với `zero_division=0`), còn Accuracy xấp xỉ tỷ lệ nhãn `No` trong mẫu ($\approx 0.653$ trung bình 5 fold; ROC-AUC $= 0.500$). Mọi mô hình học máy có tín hiệu dự đoán thực chất phải vượt qua `Dummy` một cách nhất quán qua các phân vùng kiểm thử (tiêu chí cụ thể ở mục 2.3b).

##### 1.2.2 Mô hình tuyến tính chủ lực: Logistic Regression (LR)
* **Nguyên lý:** Mô hình hóa log-odds của lớp dương tính dưới dạng tổ hợp tuyến tính của các đặc trưng đầu vào:
  $$z = w_0 + \mathbf{w}^T \mathbf{x}$$
  Xác suất hậu nghiệm thuộc lớp `Yes` được ước lượng thông qua hàm kích hoạt **Sigmoid**:
  $$\hat{p}(\mathbf{x}) = \sigma(z) = \frac{1}{1 + e^{-z}}$$
* **Hàm mất mát và điều chuẩn $L_2$:** Bộ tham số $(\mathbf{w}, w_0)$ được tối ưu bằng cách cực tiểu hóa hàm **Binary Cross-Entropy (Log-Loss)** kèm thành phần phạt $L_2$ nhằm kiểm soát độ lớn trọng số và hạn chế quá khớp trên tập dữ liệu nhỏ ($n = 101$). Theo dạng mục tiêu mà `scikit-learn` sử dụng:
  $$\mathcal{L}_{L2}(\mathbf{w}, w_0) = \frac{1}{2}\|\mathbf{w}\|_2^2 - C \sum_{i=1}^{N} \left[ y_i \ln \hat{p}(\mathbf{x}_i) + (1 - y_i) \ln \big(1 - \hat{p}(\mathbf{x}_i)\big) \right]$$
  trong đó $C > 0$ là nghịch đảo cường độ điều chuẩn ($C$ càng nhỏ thì điều chuẩn càng mạnh). Cấu hình chuẩn E0: `C=1.0`, `max_iter=1000`, `random_state=42`, đặc trưng số được chuẩn hóa (`StandardScaler`).

##### 1.2.3 Mô hình biên phi tuyến: Support Vector Machine (SVM — RBF Kernel)
* **Nguyên lý:** Tìm siêu phẳng phân tách $\mathbf{w}^T \phi(\mathbf{x}) + b = 0$ trong không gian đặc trưng ánh xạ sao cho lề (*margin*) giữa hai lớp là lớn nhất, đồng thời cho phép sai số mềm có kiểm soát qua biến bù $\xi_i \ge 0$:
  $$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^{N} \xi_i \quad \text{sao cho } y'_i (\mathbf{w}^T \phi(\mathbf{x}_i) + b) \ge 1 - \xi_i,\; \xi_i \ge 0$$
  với $y'_i \in \{-1, +1\}$.
* **Hàm nhân RBF và hiệu chuẩn xác suất:** Thay vì tính tường minh phép biến đổi phi tuyến $\phi(\mathbf{x})$, SVM sử dụng hạt nhân **Radial Basis Function (RBF)**:
  $$K(\mathbf{x}_i, \mathbf{x}_j) = \exp\big(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|_2^2\big)$$
  Cấu hình E0: `SVC(kernel='rbf', C=1.0, gamma='scale')`, đặc trưng số được chuẩn hóa (do SVM dựa trên khoảng cách), kết hợp `CalibratedClassifierCV` để ánh xạ khoảng cách tới siêu phẳng thành xác suất phục vụ tính toán ROC-AUC và PR-AUC.

##### 1.2.4 Mô hình cây đơn lẻ: Decision Tree (DT)
* **Nguyên lý:** Phân hoạch đệ quy không gian đặc trưng thành các vùng rời rạc theo các quy tắc ngưỡng trực giao (*If–Else*). Tại mỗi nút $m$, thuật toán chọn cặp đặc trưng và ngưỡng chia làm giảm tối đa độ hỗn loạn **Gini Impurity**:
  $$G(m) = 1 - \sum_{k \in \{0, 1\}} p_{m,k}^2$$
  trong đó $p_{m,k}$ là tỷ lệ mẫu thuộc lớp $k$ tại nút $m$. Quá trình dừng khi đạt độ sâu tối đa hoặc số mẫu tối thiểu ở lá.
* **Kiểm soát độ phức tạp:** Do cỡ mẫu nhỏ ($n = 101$) và tồn tại đặc trưng tách biệt mạnh (`Marital status = Yes` gồm 16/16 ca `Yes`), cây quyết định bị ràng buộc bởi `max_depth=3`, `min_samples_leaf=3` (và `random_state=42`) để tránh hiện tượng học thuộc nhiễu (*overfitting*). Cây không cần chuẩn hóa thang đo.

##### 1.2.5 Mô hình tổ hợp: Random Forest (RF)
* **Nguyên lý:** Phương pháp học tập tổ hợp (*Ensemble Learning*) theo cơ chế **Bagging** (*Bootstrap Aggregating*), huấn luyện $B$ cây quyết định độc lập (`n_estimators=300`) trên các tập mẫu lấy lại có hoàn lại (*bootstrap samples*) từ tập huấn luyện. Tại mỗi nút chia của từng cây, thuật toán chỉ xét ngẫu nhiên một tập con đặc trưng ứng viên nhằm giảm tương quan giữa các cây thành phần.
* **Tổng hợp dự đoán:** Xác suất dự đoán cuối cùng được tính bằng trung bình cộng xác suất đầu ra của toàn bộ $B$ cây quyết định:
  $$\hat{p}_{\text{RF}}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} \hat{p}_b(\mathbf{x})$$
  giúp giảm phương sai (*variance*) và tăng độ ổn định so với một cây quyết định đơn lẻ.
* **Cấu hình E0:** `n_estimators=300`, `max_depth=3`, `min_samples_leaf=3`, `random_state=42`, `n_jobs=1`; không cần chuẩn hóa thang đo. Độ quan trọng đặc trưng dạng impurity của RF thiên lệch khi biến có nhiều hạng mục (như `Course`), nên đề tài dùng Permutation Importance (mục 2.3b).

---

#### 1.3 Cơ sở lý thuyết về Cross-Validation phân tầng và Nested CV

1. **Stratified $K$-Fold Cross-Validation:** Với $n = 101$ và tỷ lệ lớp `Yes` là 34.65%, mỗi fold trong 5-Fold CV chỉ có khoảng 20 quan sát (~7 ca `Yes`). Kỹ thuật chia phân tầng (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) đảm bảo tỷ lệ nhãn $\approx 65.35\% / 34.65\%$ được giữ nguyên trên từng fold, tránh tình trạng fold kiểm định bị lệch nghiêm trọng hoặc thiếu hoàn toàn mẫu dương tính. Toàn bộ bộ biến đổi tiền xử lý chỉ được `fit` trên 4 fold huấn luyện và `transform` trên 1 fold kiểm định để triệt tiêu rò rỉ dữ liệu.
2. **Nested Cross-Validation:** Khi tối ưu siêu tham số bằng `GridSearchCV`, việc chọn tham số và đánh giá trên cùng một quy trình CV sẽ gây thiên lệch lạc quan (*optimistic bias*). **Nested CV** tách quy trình thành hai vòng lồng nhau:
   * **Vòng ngoài (*Outer loop* — 5 folds, chính là 5 folds của E0):** Đánh giá khả năng khái quát hóa khách quan trên tập kiểm định độc lập.
   * **Vòng trong (*Inner loop* — `StratifiedKFold(3)`):** Thực hiện `GridSearchCV` tối ưu chỉ số `F1(Yes)` hoàn toàn bên trong phần dữ liệu huấn luyện của từng outer fold, ngăn chặn rò rỉ thông tin từ tập kiểm định.
   * **Lưu ý trên mẫu nhỏ:** Mỗi inner-validation chỉ có khoảng 9 ca `Yes` nên việc chọn siêu tham số rất bất ổn; kết quả E1 không nhất thiết tốt hơn E0 mà là ước lượng hiệu năng ít thiên lệch hơn.

---

#### 2.1 Lựa chọn biến và Quy trình tiền xử lý chống rò rỉ (Pipeline)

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

#### 2.2 Hệ thống các kịch bản thực nghiệm (E0–E2 và S1–S6)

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

#### 2.3 Bộ chỉ số đánh giá và Quy tắc kết luận

##### (a) Hệ thống chỉ số đánh giá (Lớp dương tính: `Yes = 1`)
* **Chỉ số chính — `F1(Yes)`:** Trung bình điều hòa giữa Precision và Recall của lớp `Yes`, cân bằng giữa việc hạn chế cảnh báo nhầm và tránh bỏ sót ca dương tính:
  $$\text{F1(Yes)} = \frac{2 \cdot \text{Precision(Yes)} \cdot \text{Recall(Yes)}}{\text{Precision(Yes)} + \text{Recall(Yes)}}$$
* **Chỉ số đồng chính — `Recall(Yes)`:** Tỷ lệ phát hiện đúng trên tổng số sinh viên thực sự tự khai báo có trầm cảm (giảm thiểu âm tính giả *False Negatives*):
  $$\text{Recall(Yes)} = \frac{TP}{TP + FN}$$
* **Các chỉ số bổ trợ:** `Precision(Yes)`, `Accuracy`, `ROC-AUC` (diện tích dưới đường cong ROC) và `PR-AUC` (diện tích dưới đường cong Precision–Recall, nhạy hơn với lớp thiểu số `Yes`).
* **Quy ước tính toán:** `zero_division=0`; độ lệch chuẩn tính với `ddof=1`.

##### (b) Quy tắc so sánh mô hình và phân tích sai số
1. **Tiêu chuẩn so sánh cặp:** Mọi chỉ số được báo cáo dưới dạng $\text{mean} \pm \text{std}$ (`ddof=1`). Mô hình $A$ chỉ được kết luận là vượt trội hơn mô hình $B$ trong mẫu khi thỏa mãn đồng thời: chênh lệch hiệu năng trung bình lớn hơn độ lệch chuẩn của hiệu số ($\text{mean\_diff} > \text{std\_diff}$) và thắng ở tối thiểu $4/5$ folds ($\text{n\_folds\_better} \ge 4/5$). Kết luận chỉ mang tính liên hệ trong mẫu, không phải khẳng định tổng quát hóa.
2. **Phân tích sai số:**
   * Phân tích **bắt buộc** trên `Marital status`: đối chiếu quy tắc cơ sở "đoán `Yes` nếu `Marital status = Yes`" (chỉ để tham chiếu, không phải mô hình ML; trên toàn mẫu `Precision = 1.000`, `Recall = 0.457`).
   * Phân tích các ca âm tính giả (FN) và dương tính giả (FP) của từng mô hình.
   * Tỷ lệ sai theo nhóm: `Marital status`, `CGPA`, năm học, giới tính và nhóm tuổi (18–19, 20–22, 23–24); các nhóm có $n < 10$ rất bất ổn nên không đưa ra kết luận.
   * Các dòng bị mọi mô hình dự đoán sai, đối chiếu với 5 nhóm dòng (10 dòng) trùng vector đặc trưng — trong đó 2/5 nhóm có nhãn mâu thuẫn — để xem nhãn có thể mâu thuẫn giữa các dòng giống nhau.
3. **Tầm quan trọng đặc trưng:** Sử dụng **Permutation Importance** trên test fold (coi `Course` là một cột nguyên) thay vì impurity importance của Random Forest để tránh thiên lệch đối với biến có nhiều hạng mục như `Course`. Hệ số LR và cây DT (fit trên toàn bộ dữ liệu) chỉ mang tính minh họa. Mọi nhận xét về đặc trưng không được diễn giải theo nghĩa nhân quả.

## Phần 5 — Kết quả thực nghiệm & Phân tích sai số

Toàn bộ số liệu dưới đây được lấy trực tiếp từ file CSV do `src/train.py` sinh ra trong
`results/ml/tables/`; không có giá trị nào được điền tay hoặc ước lượng lại.

> *Nguồn: `report/experimental_results.md` — số mục được giữ nguyên như tệp gốc để bảo toàn tham chiếu chéo.*

#### 2.1 Bộ dữ liệu

Tham chiếu chi tiết: `dataset_info.md` và `report/EDA.md` (TV1).

| Mục | Giá trị |
|-----|---------|
| Nguồn | Student Mental Health (Kaggle) |
| Kích thước | 101 dòng × 11 cột |
| Nhãn (`Do you have Depression?`) | No = 66 (≈ 65,35%), Yes = 35 (≈ 34,65%) |
| Giá trị thiếu | 1 ô (`Age`, dòng 43, nhãn No) |

#### 2.2 Sáu đặc trưng đầu vào (mô hình chính)

| Cột | Kiểu | Ghi chú |
|-----|------|---------|
| `Choose your gender` | Phân loại | Female/Male |
| `Age` | Số | 18–24; 1 giá trị thiếu được điền median trong pipeline |
| `What is your course?` | Phân loại | 48 giá trị duy nhất; 38 giá trị chỉ xuất hiện 1 lần |
| `Your current year of Study` | Phân loại | year 1–4 (đã chuẩn hóa chữ thường) |
| `What is your CGPA?` | Phân loại | 5 khoảng (3.50–4.00 chiếm đa số) |
| `Marital status` | Phân loại | No=85, Yes=16; **toàn bộ 16 người Yes đều có nhãn Yes** |

#### 2.3 Bốn cột bị loại khỏi mô hình chính

| Cột | Lý do loại |
|-----|-----------|
| `Timestamp` | Không liên quan đến trạng thái sức khỏe |
| `Do you have Anxiety?` | Có thể chồng lấn khái niệm; giữ lại cho thí nghiệm phụ S3 |
| `Do you have Panic attack?` | Như trên |
| `Did you seek any specialist for a treatment?` | Proxy mạnh của nhãn, có thể gây rò rỉ khái niệm |

#### 2.4 Quy trình tiền xử lý (trong Pipeline, tránh rò rỉ)

```
X (101 × 6) → ColumnTransformer (fit CHỈ trên train fold) →
  - Cột số (Age): SimpleImputer(median) → StandardScaler (nếu cần)
  - Cột phân loại: SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore')
→ Pipeline → Classifier
```

Số cột sau one-hot thay đổi theo fold (do `Course` có nhiều hạng mục hiếm chỉ xuất hiện trong một số fold train). Xem chi tiết ở notebook 03 (C10).

#### 2.5 Các biến thể tiền xử lý (thí nghiệm độ nhạy)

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

#### 2.6 Threshold tuning (S6)

Ngưỡng quyết định **không** cố định ở 0.5. Với mỗi (mô hình, outer fold), ngưỡng được chọn
trên **inner-CV 3-fold của riêng tập train** (tối đa F2 — ưu tiên Recall lớp Yes), rồi áp lên
outer test. Nhờ vậy đây là ước lượng **không rò rỉ** của chiến lược "ưu tiên Recall".
Ngoài ra báo cáo thêm hai chiến lược ngưỡng cố định theo mức Recall mục tiêu (≥ 0.70 và ≥ 0.80).

---

#### 3.1 Metric

- **Metric chính:** F1(Yes) — cân bằng Precision và Recall cho lớp Yes
- **Metric đồng chính:** Recall(Yes) — số ca Yes không bị bỏ sót (RQ3)
- **Metric phụ:** Accuracy, Precision(Yes), ROC-AUC, PR-AUC
- Nhãn dương: Yes = 1; `zero_division=0`; `ddof=1` cho std

#### 3.2 Chín thí nghiệm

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

#### 3.3 Quy tắc chống rò rỉ

- Toàn bộ impute/scale/encode trong `Pipeline` + `ColumnTransformer`, chỉ `fit` trên train fold.
- Mọi mô hình (trừ E2) dùng **cùng 5 fold** (`StratifiedKFold(shuffle=True, seed=42)`).
- Kiểm tra C1–C10 trong notebook 03 — tất cả PASS.
- Tham số chốt trước khi chạy, không thay đổi sau khi thấy kết quả.

---

| Mô hình | Nguyên lý | Lý do chọn | Tham số (E0) | Ưu điểm | Nhược điểm (dữ liệu nhỏ) |
|---------|-----------|------------|-------------|---------|------------------------|
| **Dummy** | Luôn đoán nhãn đa số (No) | Baseline tối thiểu; mọi mô hình phải vượt qua | `strategy='most_frequent'` | Không có bias về feature; dễ hiểu | F1(Yes)=0, không có giá trị dự đoán |
| **Logistic Regression (LR)** | Mô hình tuyến tính; ước lượng xác suất qua hàm sigmoid; tham số là hệ số tuyến tính | Hiểu được hệ số; baseline mạnh cho bài toán phân loại nhị phân; ổn định với dữ liệu nhỏ | `C=1.0`, `max_iter=1000`, `random_state=42`, scale | Hội tụ nhanh; hệ số có thể xem xét (không diễn giải nhân quả) | Giả định quan hệ tuyến tính; nhạy với multicollinearity |
| **Decision Tree (DT)** | Phân chia không gian feature theo ngưỡng để tối đa hóa độ thuần; giải thích được qua cây | Trực quan; không cần scale; phát hiện quan hệ phi tuyến đơn giản | `max_depth=3`, `min_samples_leaf=3`, `random_state=42` | Dễ giải thích; không cần scale; nhanh | Dễ overfit; không ổn định; với n=101 mỗi lá có rất ít mẫu |
| **Random Forest (RF)** | Ensemble nhiều cây quyết định trên bootstrap; dự đoán bằng bình quân | Giảm phương sai so với DT đơn; ổn định hơn | `n_estimators=300`, `max_depth=3`, `min_samples_leaf=3`, `random_state=42`, `n_jobs=1` | Ổn định hơn DT; ít overfit | Khó giải thích; tầm quan trọng impurity thiên lệch khi nhiều hạng mục |
| **SVM** | Tìm siêu phẳng tối đa hóa margin; kernel RBF cho quan hệ phi tuyến | Hiệu quả với không gian feature nhiều chiều; ít overfit khi C nhỏ | `SVC(kernel='rbf', C=1.0, gamma='scale')`, `CalibratedClassifierCV`, scale | Ổn định với n nhỏ; kernel RBF linh hoạt | Chậm với n lớn; khó giải thích; nhạy với scale |

---

> Dưới đây là số liệu từ `results/ml/tables/metrics_summary.csv` và `metrics_per_fold.csv`.

#### 5.1 Bảng mean ± std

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

#### 5.2 So sánh cặp với Dummy (F1(Yes), E0)

| model | mean_diff | std_diff | n_folds_better |
|:---|---:|---:|---:|
| LogisticRegression | 0.666 | 0.111 | 5 |
| DecisionTree | 0.620 | 0.117 | 5 |
| RandomForest | 0.620 | 0.117 | 5 |
| SVM | 0.659 | 0.120 | 5 |

*(Nguồn: `results/ml/tables/paired_differences.csv`)*

Theo quy tắc: `mean_diff > std_diff` VÀ `n_folds_better ≥ 4/5` → **tất cả 4 mô hình đều có liên hệ tốt hơn Dummy trong mẫu** theo F1(Yes).

#### 5.3 Mô hình tốt nhất theo F1(Yes) — E0

Theo F1(Yes) trung bình: **LogisticRegression (0.666)** > SVM (0.659) > DT = RF (0.620) > Dummy (0.000).

Theo Recall(Yes) trung bình: LR = SVM (0.543) > DT = RF (0.457) > Dummy (0.000).

Thứ hạng F1 và Recall nhất quán trong bộ dữ liệu này (xem RQ3, Mục 10).

> **Cảnh báo:** Chọn "mô hình tốt nhất" trên cùng CV có thiên lệch lạc quan. Ước lượng ít thiên lệch hơn là E1 (Mục 6).

Hình: `results/ml/figures/01_confusion_matrices_e0.png`, `02_roc_pr_oof_e0.png`, `03_metrics_by_fold_e0.png`.

---

Outer = 5 fold của E0; Inner = StratifiedKFold(3); tối ưu F1(Yes).

Kết quả E1 xem tại `results/ml/tables/metrics_summary.csv` (experiment=E1_nested) và `best_params.csv`.

> **Lưu ý quan trọng:** Mỗi inner-validation chỉ có khoảng **9 ca Yes** → lựa chọn tham số **rất bất ổn**; kết quả E1 không nhất thiết tốt hơn E0. Đây là ước lượng hiệu năng ít thiên lệch hơn E0.

Hình: `results/ml/figures/04_model_comparison_e0_e1.png`.

---

`RepeatedStratifiedKFold(5×10 = 50 fold)`, cấu hình E0.

> **Lưu ý:** Các fold trong E2 **không độc lập** (mẫu được chia lại từ cùng 101 quan sát). Std chỉ mang tính tham khảo; không dùng để kiểm định thống kê. E2 là phân tích phụ, không thay thế E0.

Hình: `results/ml/figures/05_repeated_cv_distribution.png`.
Chi tiết: `results/ml/tables/metrics_repeated.csv` (250 dòng) và `metrics_repeated_summary.csv`.

---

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

#### 8.1 S4 — Mã hóa thứ tự cho `Year` và `CGPA`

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

#### 8.2 S5 — Chuẩn hóa `Course` có kiểm chứng

| model | F1(Yes) E0 | F1(Yes) S5 | Recall E0 | Recall S5 | Số cột one-hot |
|:---|---:|---:|---:|---:|---:|
| LogisticRegression | 0.666 ± 0.111 | 0.659 ± 0.120 | 0.543 | 0.543 | 48 → 38 |
| SVM | 0.659 ± 0.120 | 0.647 ± 0.115 | 0.543 | 0.543 | 48 → 38 |
| DecisionTree | 0.620 ± 0.117 | 0.620 ± 0.117 | 0.457 | 0.457 | 48 → 38 |
| RandomForest | 0.620 ± 0.117 | 0.620 ± 0.117 | 0.457 | 0.457 | 48 → 38 |

**Kết luận:** giảm 10 nhãn (48 → 38) **không** thay đổi đáng kể hiệu năng (chênh ≤ 0.012, nhỏ
hơn 1 std). Từ điển chuẩn hóa vì vậy chủ yếu có giá trị về **tính nhất quán dữ liệu và khả
năng diễn giải**, không phải cải thiện điểm số. Log giải trình: `results/tables/course_normalization_log.csv`.

#### 8.3 S6 — Threshold tuning (phục vụ RQ3)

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

#### 8.4 S7 — Ablation bỏ `Marital status` (và `Course`)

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

*(Xem chi tiết tại notebook 05 và `results/ml/tables/error_*.csv`)*

#### 9.1 Marital status (Phân tích bắt buộc — D6)

Toàn bộ **16/16 người có Marital status = Yes đều có nhãn Yes** trong mẫu.
Quy tắc đơn giản "đoán Yes nếu Marital=Yes" (chỉ tham chiếu, không phải mô hình ML):
- **Precision = 1.000, Recall = 0.457** (toàn mẫu)

**Nhận xét:** Marital status có liên hệ rất mạnh với nhãn trong mẫu. Mô hình dựa mạnh vào feature này: ablation S7 (§8.4) cho thấy khi bỏ biến, mọi mô hình rơi về mức gần ngẫu nhiên. Chưa đủ căn cứ để suy rộng. Không diễn giải nhân quả.

#### 9.2 FN và FP

Bảng FN/FP chi tiết: `error_fn_<model>.csv`, `error_fp_<model>.csv`.
FN (False Negative) là ca Yes bị bỏ sót — vấn đề chính khi Recall chỉ đạt **45.7%–54.3%** ở
ngưỡng mặc định 0.5. Thí nghiệm S6 (§8.3) cho thấy có thể nâng Recall lên **65.7%–94.3%**
bằng cách hạ ngưỡng, đổi lại Precision và Accuracy giảm.

#### 9.3 Tỷ lệ sai theo nhóm

Tỷ lệ sai theo Marital status, CGPA, năm học, giới tính, nhóm tuổi (18–19, 20–22, 23–24).
Chi tiết: `error_by_group.csv`. Các nhóm có n < 10 rất bất ổn — không kết luận.

Hình: `results/ml/figures/07_error_rate_by_group.png`.

#### 9.4 Dòng bị mọi mô hình sai

Chi tiết: `error_consistent.csv`. Đối chiếu với **5 nhóm dòng trùng vector feature** để xem
nhãn có mâu thuẫn giữa các dòng giống nhau.

Bảng trích xuất đầy đủ: `results/tables/duplicate_feature_groups.csv` (5 nhóm = 10 dòng,
**2/5 nhóm có nhãn mâu thuẫn**). Hai dòng có cùng vector feature mà nhãn khác nhau tạo ra
**trần hiệu năng**: không mô hình nào phân biệt được chúng, nên Accuracy tối đa trên toàn mẫu
bị chặn dưới 1.0 một cách không thể khắc phục.

#### 9.5 Kiểm định thống kê phù hợp cỡ mẫu nhỏ

Chi tiết tại §14. Tóm tắt: `Marital status` (Fisher p < 0.001, Cramér's V = 0.60) là biến
có liên hệ mạnh nhất; `Treatment` (Fisher p = 0.001, V = 0.35) là proxy của nhãn; `CGPA`
nằm sát ngưỡng (χ² p = 0.061; Monte Carlo χ² p = 0.051) nên **vẫn chưa đủ căn cứ kết luận**.

#### 9.5 Tầm quan trọng feature

- **Permutation Importance** (trên test fold, Course là 1 cột nguyên): xem `error_permutation_importance.csv`.
- **Hệ số LR** (fit trên toàn bộ dữ liệu — chỉ minh họa): `error_lr_coefficients.csv`.
- **Cây DT** (fit trên toàn bộ dữ liệu — chỉ minh họa): xem notebook 05.

> Không diễn giải nhân quả. Course có nhiều hạng mục hiếm nên dùng permutation thay vì impurity của RF.

Hình: `results/ml/figures/08_permutation_importance.png`, `09_lr_coefficients.png`.

---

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

Thực hiện trong `notebooks/06_statistical_analysis.ipynb`; mã nguồn tại
`src/stats_analysis.py`. Toàn bộ chỉ mô tả mức tương thích với giả thuyết độc lập **trong
mẫu** — không phải quan hệ nhân quả.

#### 14.1 Vì sao phải đổi kiểm định

χ² Pearson giả định mọi ô có expected count đủ lớn. Trên n = 101 điều này **bị vi phạm**:

| Biến | Số ô expected < 5 | Expected nhỏ nhất | Kết luận |
|:---|---:|---:|:---|
| `What is your CGPA?` | 6/10 | 0.69 | **Vi phạm nặng** → dùng Monte Carlo χ² |
| `Your current year of Study` | 1/8 | 2.77 | Vi phạm nhẹ → dùng Monte Carlo χ² |
| `Did you seek any specialist...` | 2/4 | 2.08 | Vi phạm → dùng Fisher exact |
| `Marital status`, `gender`, `Anxiety`, `Panic` | 0 | ≥ 5.54 | Đạt → Fisher exact (2×2) |

#### 14.2 Table 1 — Baseline characteristics by Depression status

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

#### 14.3 Kiểm định `Age`

- **Shapiro–Wilk**: No (W = 0.784) và Yes (W = 0.787), **p < 0.001** ở cả hai nhóm ⇒ tuổi
  **không phân bố chuẩn** (phân bố lưỡng đỉnh) ⇒ dùng kiểm định phi tham số là phù hợp.
- **Mann–Whitney U = 1214.5, p = 0.569** ⇒ chưa đủ căn cứ để nói `Age` khác nhau giữa hai nhóm.
- Kiểm tra confounding: Kruskal–Wallis cho `Age` theo các biến phân loại đều **p > 0.11**
  (`year` 0.115; `marital` 0.243; `gender` 0.948; `CGPA` 0.957) ⇒ tuổi không tập trung ở
  nhóm nào, đặc biệt **16 ca `Marital = Yes` không phải chỉ là sinh viên lớn tuổi**.

#### 14.4 `Treatment` × `Depression` — định lượng nguy cơ rò rỉ

`results/tables/crosstab_depression_treatment.csv`

| | Depression = No | Depression = Yes | % dương tính |
|:---|---:|---:|---:|
| Không tìm chuyên gia | 66 | 29 | 30.5% |
| **Có tìm chuyên gia** | **0** | **6** | **100.0%** |

RR (quan sát) = **3.28**; Fisher exact **p = 0.0013**; Cramér's V = **0.35**; expected nhỏ
nhất = 2.08 (vi phạm giả định χ²). 6/6 người từng điều trị đều tự khai trầm cảm ⇒ đây là
**proxy của nhãn**, xác nhận định lượng cho quyết định loại biến khỏi mô hình chính.

#### 14.5 Cramér's V — Feature–Feature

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

#### 14.6 Trùng vector feature & đuôi dài `Course`

- `results/tables/duplicate_feature_groups.csv`: **5 nhóm (10 dòng)**, trong đó **2 nhóm có
  nhãn mâu thuẫn** → trần hiệu năng của dữ liệu.
- `results/tables/course_long_tail.csv`: **38/48 ngành (79.2%) chỉ có 1 mẫu**, chiếm 37.6%
  số sinh viên; chỉ 3 ngành có ≥ 10 mẫu nhưng chiếm 44.6% số sinh viên.
- Hình: `results/figures/16_course_long_tail.png` (đuôi dài + so sánh 48 → 4 cột khi
  `min_frequency = 5`).

#### 14.7 16 ca `Marital status = Yes`

`results/figures/17_marital_yes_breakdown.png`

Tuổi trải **toàn dải 18–24** (18 tuổi: 3 ca; 24 tuổi: 5 ca), đủ **4 năm học** (năm 1: 1,
năm 2: 7, năm 3: 7, năm 4: 1) và **cả hai giới** (nữ 13, nam 3). Tất cả 16 ca đều có nhãn
`Depression = Yes`. Vì nhóm này **không** phải một cụm nhân khẩu học đặc thù, mức tách biệt
100% càng đáng ngờ và cần xác minh ý nghĩa biến với nguồn dữ liệu gốc.

---

## Phần 6 — Thảo luận RQ1–RQ4, Hạn chế & Tái lập

> *Nguồn: `report/experimental_results.md` — số mục được giữ nguyên như tệp gốc để bảo toàn tham chiếu chéo.*

#### RQ1: Liệu 6 feature có cung cấp tín hiệu dự đoán so với baseline Dummy?

Tất cả 4 mô hình ML đều có F1(Yes) trung bình cao hơn Dummy (0.000) trong mọi fold (`n_folds_better=5/5`). Tuy nhiên:
- Marital status có liên hệ rất mạnh với nhãn trong mẫu (16/16 Yes). Tín hiệu này có thể không tổng quát hóa được.
- Cỡ mẫu n=101, mỗi fold chỉ 7 ca Yes → ước lượng rất bất ổn.
- Chưa đủ căn cứ để kết luận về khả năng tổng quát hóa.

#### RQ2: Mô hình nào có liên hệ tốt nhất trong mẫu?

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

#### RQ3: Thứ hạng theo F1(Yes) và Recall(Yes) có khác nhau không?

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

#### RQ4: Các hạn chế về mẫu và dữ liệu

- **Cỡ mẫu:** n=101, chỉ ~7 ca Yes mỗi fold → ước lượng metric rất bất ổn.
- **Nhãn tự khai báo:** không phải chẩn đoán lâm sàng.
- **5 nhóm dòng gần trùng vector feature** (10 dòng, 2/5 nhóm có nhãn mâu thuẫn): đặt trần hiệu năng, gây khó khăn cho mô hình.
- **Course:** 48 giá trị, 38 chỉ xuất hiện 1 lần → số chiều one-hot thay đổi theo fold.
- **Marital status:** feature quá mạnh trong mẫu này; ablation S7 cho thấy gần như toàn bộ tín hiệu dự đoán đến từ biến này, các biến còn lại không có tín hiệu đáng kể; kết quả có thể không tổng quát.

---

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

#### 12.1 Dự đoán mẫu (inference)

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

## Phần 7 — Tài liệu tham khảo

\[1\] Geasela, Y. M., Bernanda, D. Y., Andry, J. F., Jusuf, C. K., Winata, S., Lydia, & Everlin, S. (2024). *Analysis of Student Mental Health Dataset Using Mining Techniques*. Journal of Computer Science, 20(1), 121–128. https://thescipub.com/abstract/jcssp.2024.121.128

\[2\] Dodake, S., & Sudake, J. (2025). *Machine Learning-Based Analysis of Student Mental Health: From Clustering Profiles to Depression Risk Prediction*. International Journal of Engineering Development and Research, 13(4), 453–455. https://rjwave.org/ijedr/papers/IJEDR2504183.pdf

\[3\] Hasan, F., Khatun, R., Salman, M., Sayed, M. A., Chandra, A., Islam, M. S., & Kabir, M. P. (2024). *Predicting Student Mental Health Using Machine Learning Approaches*. Journal of Electrical Systems, 20(3), 9037–9046. https://journal.esrgroups.org/jes/article/download/8369/5634/15230

\[4\] Kakkerla, P. (2025). *Predicting Mental Health Issues in College Students Using Machine Learning* \[Preprint, chưa bình duyệt\]. Preprints.org. https://doi.org/10.20944/preprints202512.0023.v1

\[5\] Drira, M., Ben Hassine, S., Zhang, M., & Smith, S. (2024). *Machine Learning Methods in Student Mental Health Research: An Ethics-Centered Systematic Literature Review*. Applied Sciences, 14(24), 11738. https://doi.org/10.3390/app142411738

\[6\] Shariful07. (2020). *Student Mental Health* \[Data set\]. Kaggle. https://www.kaggle.com/datasets/shariful07/student-mental-health

\[7\] Pedregosa, F. và cs. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

\[8\] scikit-learn. Tài liệu *LogisticRegression*, *SVC*, *OneHotEncoder*, *OrdinalEncoder*, *SimpleImputer* và *Pipeline*: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html ; https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC ; https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html ; https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OrdinalEncoder.html

\[9\] Nhóm nghiên cứu. `report/EDA.md`, `report/literature_review_methodology.md`, `report/theory_and_experimental_design.md`, `report/experimental_results.md`, `notebooks/03_pipeline_leakage_check.ipynb`, `notebooks/06_statistical_analysis.ipynb`.
