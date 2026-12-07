# SP1: Báo cáo Khảo sát Tài liệu và Lựa chọn Phương pháp (Literature Review & Methodology)
 
> **Đề tài:** Dự đoán Trầm cảm Tự khai báo của Sinh viên  
> **Bộ dữ liệu:** Kaggle — *Student Mental Health* (101 bản ghi × 11 cột)  
> **Tài liệu tham chiếu nội bộ:** report/EDA.md, report/theory_and_experimental_design.md, report/experimental_results.md, report/final_report.md, notebooks/03_pipeline_leakage_check.ipynb, notebooks/06_statistical_analysis.ipynb
 
## 0. Nguyên tắc diễn giải và phạm vi phương pháp
 
Tương tự các nguyên tắc thống nhất của nhóm trong bước phân tích khám phá (EDA.md) và thực nghiệm (experimental_results.md), toàn bộ quá trình tổng quan tài liệu và thiết kế phương pháp tuân thủ 3 giới hạn cốt lõi:
 
1.  **Không diễn giải nhân quả:** Bộ dữ liệu là khảo sát cắt ngang (*cross-sectional*), tự khai báo (*self-report*), cỡ mẫu nhỏ ($n = 101$). Các đặc trưng đầu vào chỉ phản ánh **mối liên hệ thống kê quan sát được trong mẫu**, tuyệt đối không kết luận yếu tố nhân khẩu học hay học tập "gây ra" trầm cảm.
 
2.  **Tách biệt thông tin đồng diễn để tránh rò rỉ khái niệm:** Các biến triệu chứng đồng diễn (Do you have Anxiety?, Do you have Panic attack?) và hành vi tìm kiếm điều trị (Did you seek any specialist for a treatment?) bị loại khỏi mô hình chính vì có khả năng chồng lấn khái niệm và gây rò rỉ nhãn (*proxy leakage*).
 
3.  **Nhãn tự khai báo không phải chẩn đoán lâm sàng:** Biến mục tiêu Do you have Depression? (No = 66 \[65.35%\], Yes = 35 \[34.65%\]) phản ánh nhận thức tự đánh giá của sinh viên tại thời điểm khảo sát, không thay thế thang đo chuẩn hóa hay chẩn đoán y khoa. Do đó mô hình trong báo cáo này không phải công cụ chẩn đoán hoặc sàng lọc lâm sàng.
 
## 1. Tổng quan các nghiên cứu liên quan (Literature Review)
 
### 1.1 Tổng hợp các công trình tiêu biểu
 
Qua khảo sát các công trình khoa học ứng dụng học máy trên bộ dữ liệu *Student Mental Health* (shariful07, Kaggle) và các tập dữ liệu khảo sát sức khỏe tâm thần sinh viên dạng bảng (*tabular survey data*) có đặc điểm tương đồng, nhóm tổng hợp 5 nghiên cứu đại diện:
 
|     |                                                                                                                                                                     |                                                                                                                    |                                                                                                                                                                                    |                                                                                                                                                                           |                                                                                                                                                                                                           |
|-----|---------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| STT | Nghiên cứu (Năm)                                                                                                                                                    | Nguồn dữ liệu & Quy mô                                                                                             | Thuật toán sử dụng                                                                                                                                                                 | Kết quả & Phát hiện chính                                                                                                                                                 | Hạn chế & Hàm ý cho đề tài                                                                                                                                                                                |
| 1   | *Analysis of Student Mental Health Dataset Using Mining Techniques* (Geasela và cs., Journal of Computer Science, 20(1), 2024)                                      | Dataset Kaggle về sức khỏe tâm thần sinh viên; bài báo nêu 200 bản ghi (70 sinh viên có vấn đề sức khỏe tâm thần). | Decision Tree (RapidMiner).                                                                                                                                                        | Báo cáo 58/70 sinh viên có vấn đề sức khỏe tâm thần không tìm đến chuyên gia; đề xuất nâng cao nhận thức và khả năng tiếp cận dịch vụ.                                    | Hạn chế: chỉ dùng một cây quyết định; phần tóm tắt không nêu kiểm soát quá khớp hay đánh giá chéo. Hàm ý: số bản ghi (200) khác bộ Kaggle gốc 101 dòng mà nhóm dùng, nên không so sánh số liệu trực tiếp. |
| 2   | *Machine Learning-Based Analysis of Student Mental Health: From Clustering Profiles to Depression Risk Prediction* (Dodake & Sudake, IJEDR, 13(4), 11/2025)         | Bộ dữ liệu sức khỏe tâm thần sinh viên (Kaggle); đặc trưng gồm CGPA, Anxiety, Panic attack.                        | Random Forest (200 cây, class_weight cân bằng); bảng so sánh có thêm Logistic Regression, Decision Tree, KNN. “Clustering” chỉ xuất hiện ở từ khóa, bài không mô tả bước phân cụm. | Random Forest đạt accuracy 0,89 và F1 0,88 trên 20% dữ liệu kiểm tra; sinh viên có Anxiety hoặc Panic attack có xu hướng trầm cảm nhiều hơn.                              | Hạn chế: dùng Anxiety và Panic attack làm đặc trưng (triệu chứng đồng diễn mà nhóm loại khỏi mô hình chính); chỉ một lần chia 80/20. Hàm ý: điểm số cao có thể phản ánh chồng lấn khái niệm.              |
| 3   | *Predicting Student Mental Health Using Machine Learning Approaches* (Hasan, Khatun và cs., Journal of Electrical Systems, 20(3), 2024)                             | Khảo sát 150 sinh viên Bangladesh, 32 thuộc tính, 3 lớp (Healthy / At Risk / Distressed).                          | Linear Regression, Logistic Regression, KNN, Decision Tree, Naive Bayes, Random Forest, ExtraTrees, Bagging (không có SVM).                                                        | Random Forest cao nhất với accuracy 96,66%; có báo cáo thêm đường ROC.                                                                                                    | Hạn chế: mẫu nhỏ, tự khai báo; nhiều mô hình có R² huấn luyện bằng 1,0, gợi ý nguy cơ quá khớp; chủ yếu dùng accuracy. Hàm ý: accuracy cao trên mẫu nhỏ không nên đọc như năng lực tổng quát hóa.         |
| 4   | *Predicting Mental Health Issues in College Students Using Machine Learning* (Kakkerla, Preprints.org, 12/2025, chưa bình duyệt)                                    | Cùng bộ Student Mental Health (Kaggle), n = 101 (còn 100 sau khi loại 1 dòng thiếu dữ liệu).                       | Logistic Regression, Random Forest, XGBoost; kèm 5 phương pháp suy luận nhân quả (giới tính là yếu tố phơi nhiễm).                                                                 | AUC-ROC trong khoảng 0,52–0,71, tốt nhất là XGBoost; Marital status là đặc trưng quan trọng nhất (khoảng 38% ở Random Forest, 35% ở XGBoost).                             | Hạn chế: chưa bình duyệt; tập kiểm tra chỉ 20 mẫu; SMOTE chỉ được nhắc ở phần tổng quan, không áp dụng. Hàm ý: kết quả về Marital status nhất quán với EDA của nhóm; nhóm không dùng khung nhân quả.      |
| 5   | *Machine Learning Methods in Student Mental Health Research: An Ethics-Centered Systematic Literature Review* (Drira và cs., Applied Sciences, 14(24), 11738, 2024) | Tổng quan hệ thống các nghiên cứu AI/ML về sức khỏe tâm thần sinh viên, giai đoạn 2015–2024.                       | Nhiều thuật toán ML (tổng hợp từ các nghiên cứu được khảo sát).                                                                                                                    | Chia các nghiên cứu thành bốn nhóm ứng dụng, chủ yếu là phát hiện và chẩn đoán; đề xuất điểm đạo đức dựa trên công bằng, quyền riêng tư, minh bạch và khả năng diễn giải. | Hạn chế: không tập trung vào dữ liệu bảng cỡ nhỏ. Hàm ý: củng cố yêu cầu về tính diễn giải và phân tích sai số theo nhóm của nhóm.                                                                        |
 
### 1.2 Khoảng trống nghiên cứu (Research Gaps) và Định hướng của nhóm
 
Từ việc đối chiếu 5 tài liệu trên với đặc điểm thực tế của bộ dữ liệu qua phân tích EDA.md, nhóm xác định 4 vấn đề phương pháp luận cần giải quyết triệt để:
 
1.  **Kiểm soát rò rỉ dữ liệu và thiên lệch lạc quan trên mẫu nhỏ ($n = 101$):** Các nghiên cứu 2, 3 và 4 trong bảng 1.1 chủ yếu dựa trên một lần chia train/test (80/20 ở nghiên cứu 2 và 4; nghiên cứu 4 có thêm 5-fold CV trên tập huấn luyện) và không thấy báo cáo Nested CV; với n nhỏ, cách này cho ước lượng hiệu năng rất dao động. Nhóm thiết lập toàn bộ bước điền khuyết (SimpleImputer), chuẩn hóa (StandardScaler) và mã hóa (OneHotEncoder) bên trong Pipeline + ColumnTransformer, chỉ fit trên từng tập huấn luyện (*train fold*), đồng thời bổ sung đánh giá **Nested CV (E1)** bên cạnh **5-Fold Stratified CV (E0)** và **Repeated Stratified CV 5×10 (E2)**.
 
2.  **Loại bỏ rò rỉ khái niệm từ biến đồng diễn:** Khác với nghiên cứu 2 (dùng CGPA, Anxiety và Panic attack làm đặc trưng dự đoán trầm cảm), mô hình chính của nhóm chỉ sử dụng **6 đặc trưng nền tảng** (Choose your gender, Age, What is your course?, Your current year of Study, What is your CGPA?, Marital status). Hai biến Anxiety và Panic attack được tách riêng sang thí nghiệm phụ **S3** để đối chứng mức độ chồng lấn khái niệm.
 
3.  **Đánh giá độ nhạy với biến phân mảnh và phân tích sai số với biến tách biệt mạnh:** Kết quả EDA cho thấy What is your course? có tới 48 giá trị (38 giá trị chỉ xuất hiện 1 lần) và Marital status = Yes tách hoàn hảo nhãn (16/16 ca đều là Yes). Nhóm thiết kế các thí nghiệm độ nhạy **S1a** (bỏ Course), **S1b** (min_frequency=5) và phân tích sai số bắt buộc trên Marital status thay vì chỉ báo cáo một con số tổng hợp. Lưu ý: S1a/S1b chỉ áp dụng cho Course; kịch bản loại bỏ Marital status (ablation) theo khuyến nghị của EDA.md được bổ sung ở thí nghiệm S7 (xem báo cáo thực nghiệm §8.4): khi bỏ biến này, mọi mô hình rơi về mức gần ngẫu nhiên.
 
4.  **Ưu tiên chỉ số phù hợp với lớp thiểu số:** Với tỷ lệ lớp Yes là 34.65% (~7 mẫu/fold trong 5-Fold CV), một bộ phân loại ngây thơ luôn đoán No (Dummy) vẫn đạt Accuracy 65.35%. Do đó nhóm sử dụng **F1(Yes)** và **Recall(Yes)** làm chỉ số trọng tâm thay vì chỉ dựa vào Accuracy.
 
## 2. So sánh phương pháp và Lựa chọn mô hình
 
### 2.1 Bảng so sánh các nhóm thuật toán học máy cổ điển
 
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
 
### 2.2 Lý giải lựa chọn hệ thống mô hình thực nghiệm
 
Thay vì chỉ chọn đơn lẻ một thuật toán, nhóm xây dựng bộ đối chiếu gồm **1 mốc sàn tối thiểu** và **4 mô hình học máy cổ điển** để kiểm chứng giả thuyết tuyến tính so với phi tuyến trên dữ liệu nhỏ:
 
1.  **Mốc chuẩn tối thiểu (Lower-bound Baseline) — DummyClassifier(strategy='most_frequent'):** Thiết lập ngưỡng sàn bắt buộc. Mọi mô hình học máy có giá trị thực tiễn đều phải vượt qua Dummy theo quy tắc kiểm chứng của nhóm (mean_diff > std_diff và thắng ở $\geq 4/5$ folds).
 
2.  **Baseline tuyến tính chủ lực — Logistic Regression:** Được chọn làm mô hình chuẩn tuyến tính nhờ tính ổn định cao trên dữ liệu ít quan sát ($n = 101$), tốc độ hội tụ nhanh và khả năng trích xuất hệ số mô hình để đối chiếu với kết quả phân tích đơn biến trong EDA.
 
3.  **Mô hình biên phi tuyến — Support Vector Machine (SVC, kernel='rbf'):** Được chọn để kiểm tra liệu việc ánh xạ không gian đặc trưng sau One-Hot sang không gian phi tuyến có cải thiện khả năng phân tách so với ranh giới tuyến tính của Logistic Regression hay không (kết hợp CalibratedClassifierCV để ước lượng xác suất tính ROC-AUC và PR-AUC).
 
4.  **Mô hình cây đơn lẻ — Decision Tree:** Được giữ lại từ các nghiên cứu tiền nhiệm để trực quan hóa các luật phân tách (đặc biệt kiểm chứng cách cây khai thác biến Marital status), với ràng buộc chặt (max_depth=3, min_samples_leaf=3) nhằm hạn chế quá khớp.
 
5.  **Mô hình tổ hợp — Random Forest:** Được lựa chọn nhằm khắc phục phương sai cao của Decision Tree đơn lẻ thông qua cơ chế *Bagging* (n_estimators=300, max_depth=3, min_samples_leaf=3), đồng thời đối chiếu hiệu năng giữa họ mô hình cây và họ mô hình tuyến tính/kernel trên dữ liệu bảng quy mô nhỏ.
 
## 3. Cơ sở lý thuyết các thuật toán và kỹ thuật đánh giá
 
### 3.1 Bài toán phân loại nhị phân có giám sát
 
Cho tập dữ liệu huấn luyện $\mathcal{D} = \left( \mathbf{x}_{\mathbf{i}},y_{i} \right)_{i = 1}^{N}$ với $\mathbf{x}_{\mathbf{i}} \in {\mathbb{R}}^{d}$ là vector đặc trưng sau biến đổi qua ColumnTransformer và $y_{i} \in \{ 0,1\}$ là nhãn tự khai báo (0: No, 1: Yes). Mục tiêu là học hàm ước lượng xác suất $\widehat{p}(\mathbf{x}) = P\left( y = 1\mid\mathbf{x} \right)$ và ánh xạ sang nhãn dự đoán $\widehat{y} \in \{ 0,1\}$.
 
### 3.2 Nguyên lý các thuật toán học máy được chọn
 
#### (a) Logistic Regression
 
Mô hình biểu diễn log-odds của lớp dương tính dưới dạng tổ hợp tuyến tính của các đặc trưng đầu vào:
 
$$z = w_{0} + \mathbf{w}^{\mathbf{T}}\mathbf{x}$$
 
Xác suất dự đoán lớp $y = 1$ được tính qua hàm kích hoạt **Sigmoid**:
 
$$\widehat{p}(\mathbf{x}) = \sigma(z) = \frac{1}{1 + e^{- z}}$$
 
Bộ tham số $\left( \mathbf{w},w_{0} \right)$ được tối ưu bằng cách cực tiểu hóa hàm mất mát **Binary Cross-Entropy** kèm điều chuẩn $L_{2}$:
 
$$\mathcal{L}\left( \mathbf{w},w_{0} \right) = \frac{1}{2}\left\| \mathbf{w} \right\|^{2} + C\sum_{i = 1}^{N}{- \left\lbrack y_{i}\ln{\widehat{p}\left( \mathbf{x}_{i} \right)} + \left( 1 - y_{i} \right)\ln\left( 1 - \widehat{p}\left( \mathbf{x}_{i} \right) \right) \right\rbrack}$$
 
trong đó $C >  0$ là hệ số nghịch đảo của cường độ điều chuẩn, hàm mục tiêu được viết theo dạng của scikit-learn (hệ số chặn không bị phạt; C=1.0 trong cấu hình E0).
 
#### (b) Support Vector Machine (SVM) với hạt nhân RBF
 
SVM tìm siêu phẳng phân tách $\mathbf{w}^{\mathbf{T}}\phi(\mathbf{x}) + b = 0$ sao cho lề hình học giữa hai lớp là lớn nhất, đồng thời cho phép vi phạm lề có kiểm soát thông qua biến bù $\xi_{i} \geq 0$:
 
$$\min_{\mathbf{w},b,{\mathbf{ξ}}}{\frac{1}{2}\left\| \mathbf{w} \right\|^{2} + C\sum_{i = 1}^{N}\xi_{i}}\text{   với điều kiện   }y_{i}^{\prime}\left( \mathbf{w}^{\mathbf{T}}\phi\left( \mathbf{x}_{i} \right) + b \right) \geq 1 - \xi_{i},   \xi_{i} \geq 0$$
 
trong đó $y_{i}^{\prime} \in \{ - 1, + 1\}$. Thay vì tính tường minh ánh xạ $\phi(\mathbf{x})$, thuật toán sử dụng hàm nhân **Radial Basis Function (RBF)**:
 
$$K\left( \mathbf{x}_{i},\mathbf{x}_{j} \right) = \exp\left( - \gamma\left\| \mathbf{x}_{i} - \mathbf{x}_{j} \right\|_{2}^{2} \right)$$
 
giúp tạo ranh giới phân tách phi tuyến trong không gian đặc trưng gốc.
 
#### (c) Decision Tree và Random Forest
 
- **Decision Tree:** Phân hoạch đệ quy không gian đặc trưng thành các vùng rời rạc. Tại mỗi nút $m$, thuật toán chọn cặp đặc trưng và ngưỡng chia làm giảm tối đa độ hỗn loạn **Gini Impurity**:
 
$$G(m) = 1 - \sum_{k \in \text{\{}0,1\text{\}}}^{}p_{m,k}^{2}$$
 
với $p_{m,k}$ là tỷ lệ quan sát thuộc lớp $k$ tại nút $m$. Quá trình dừng lại khi đạt độ sâu tối đa (max_depth=3) hoặc số mẫu tối thiểu ở lá (min_samples_leaf=3).
 
- **Random Forest:** Xây dựng $B$ cây quyết định độc lập (n_estimators=300 trong E0). Mỗi cây $b$ được huấn luyện trên một tập mẫu lấy lại có hoàn lại (*bootstrap sample*) từ tập huấn luyện, đồng thời tại mỗi nút chia chỉ xét ngẫu nhiên một tập con đặc trưng nhằm giảm tương quan giữa các cây. Xác suất dự đoán cuối cùng của rừng cây là trung bình cộng xác suất dự đoán từ toàn bộ $B$ cây:
 
$$\widehat{p_{\text{RF}}}(\mathbf{x}) = \frac{1}{B}\sum_{b = 1}^{B}{\widehat{p_{b}}(\mathbf{x})}$$
 
### 3.3 Cơ sở lý thuyết về Cross-Validation phân tầng và Nested CV
 
- **Stratified $K$-Fold Cross-Validation:** Chia tập dữ liệu $N = 101$ thành $K = 5$ phần bằng nhau sao cho tỷ lệ lớp Yes (~34.65%, tương đương ~7 mẫu/fold) được bảo toàn đồng đều ở mọi fold. Toàn bộ bộ biến đổi tiền xử lý (SimpleImputer, StandardScaler, OneHotEncoder) chỉ được fit trên 4 folds huấn luyện và transform trên 1 fold kiểm định để triệt tiêu rò rỉ dữ liệu.
 
- **Nested Cross-Validation (E1):** Khi thực hiện tìm kiếm siêu tham số (GridSearchCV), việc chọn siêu tham số và đánh giá hiệu năng trên cùng một vòng lặp CV sẽ tạo ra thiên lệch lạc quan (*optimistic bias*). Nested CV tách biệt hai vòng lặp: vòng ngoài (*outer loop*, 5 folds) chỉ dùng để ước lượng hiệu năng khái quát hóa khách quan, trong khi vòng trong (*inner loop*, StratifiedKFold(3)) thực hiện GridSearchCV tối ưu chỉ số F1(Yes) trên từng phần huấn luyện của vòng ngoài.
 
## 4. Thiết kế thực nghiệm
 
### 4.1 Luồng xử lý dữ liệu trong Pipeline
 
Dữ liệu đầu vào gồm 101 quan sát và 6 đặc trưng được xử lý khép kín theo sơ đồ chống rò rỉ (notebooks/03_pipeline_leakage_check.ipynb):
 
X (101 × 6) → ColumnTransformer (fit CHỈ trên train fold) →  
├── Cột số (Age): SimpleImputer(strategy="median") → StandardScaler (cho LR, SVM)  
└── Cột phân loại (5 biến): SimpleImputer(strategy="most_frequent") → OneHotEncoder(handle_unknown="ignore")  
→ Pipeline → Classifier
 
### 4.2 Chỉ số đánh giá
 
- **Chỉ số chính:** F1(Yes), cân bằng giữa Precision và Recall của lớp Yes.
 
- **Chỉ số đồng chính:** Recall(Yes), tức tỷ lệ ca Yes không bị bỏ sót.
 
- **Chỉ số phụ:** Accuracy, Precision(Yes), ROC-AUC, PR-AUC.
 
- Quy ước: nhãn dương là Yes = 1; zero_division=0; độ lệch chuẩn tính với ddof=1.
 
Accuracy chỉ mang tính tham khảo vì Dummy luôn đoán No vẫn đạt khoảng 65,35%.
 
### 4.3 Mười thí nghiệm
 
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
 
### 4.4 Quy tắc chống rò rỉ dữ liệu
 
- Toàn bộ bước impute, scale và encode nằm trong Pipeline + ColumnTransformer, chỉ fit trên train fold.
 
- Mọi mô hình (trừ E2) dùng cùng 5 fold: StratifiedKFold(shuffle=True, random_state=42).
 
- Tham số được chốt trước khi chạy, không thay đổi sau khi xem kết quả.
 
- Việc kiểm tra các mục C1–C10 trong notebooks/03_pipeline_leakage_check.ipynb được báo cáo là đạt trong experimental_results.md.
 
### 4.5 Hạn chế đã ghi nhận so với khuyến nghị của EDA
 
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
 
## 5. Tài liệu tham khảo
 
\[1\] Geasela, Y. M., Bernanda, D. Y., Andry, J. F., Jusuf, C. K., Winata, S., Lydia, & Everlin, S. (2024). *Analysis of Student Mental Health Dataset Using Mining Techniques*. Journal of Computer Science, 20(1), 121–128. https://thescipub.com/abstract/jcssp.2024.121.128
 
\[2\] Dodake, S., & Sudake, J. (2025). *Machine Learning-Based Analysis of Student Mental Health: From Clustering Profiles to Depression Risk Prediction*. International Journal of Engineering Development and Research, 13(4), 453–455. https://rjwave.org/ijedr/papers/IJEDR2504183.pdf
 
\[3\] Hasan, F., Khatun, R., Salman, M., Sayed, M. A., Chandra, A., Islam, M. S., & Kabir, M. P. (2024). *Predicting Student Mental Health Using Machine Learning Approaches*. Journal of Electrical Systems, 20(3), 9037–9046. https://journal.esrgroups.org/jes/article/download/8369/5634/15230
 
\[4\] Kakkerla, P. (2025). *Predicting Mental Health Issues in College Students Using Machine Learning* \[Preprint, chưa bình duyệt\]. Preprints.org. https://doi.org/10.20944/preprints202512.0023.v1
 
\[5\] Drira, M., Ben Hassine, S., Zhang, M., & Smith, S. (2024). *Machine Learning Methods in Student Mental Health Research: An Ethics-Centered Systematic Literature Review*. Applied Sciences, 14(24), 11738. https://doi.org/10.3390/app142411738
 
\[6\] Shariful07. (2020). *Student Mental Health* \[Data set\]. Kaggle. https://www.kaggle.com/datasets/shariful07/student-mental-health
 
\[7\] Pedregosa, F. và cs. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
 
\[8\] scikit-learn. Tài liệu *LogisticRegression* và *SVC*: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html ; https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC
 
\[9\] Nhóm nghiên cứu. report/EDA.md, report/experimental_results.md, notebooks/03_pipeline_leakage_check.ipynb.
 