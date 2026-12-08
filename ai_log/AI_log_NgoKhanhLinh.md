# Nhật ký sử dụng AI — Ngô Khánh Linh

**Workspace:** `Mental-Student-Health-` (repo `peony063120/Mental-Student-Health-`)  
**Đề tài:** Student Depression Self-report Prediction Using Classical Machine Learning

> **Ghi chú:** Nhật ký ghi lại quá trình sử dụng AI của **Thành viên 2 (Ngô Khánh Linh — 25023488)** phục vụ nhiệm vụ *Literature Review & Methodology* (`M2-09`), bao gồm đầy đủ 7 mục `AI-001` $\rightarrow$ `AI-007` theo đúng bố cục chuẩn của nhóm (`AI_log_NgoKhanhLinh.md`). Mọi số liệu, tên biến, tên file và cấu hình thực nghiệm đều được đối chiếu trực tiếp với repository thực tế của nhóm (`report/EDA.md`, `report/experimental_results.md`, `report/final_report.md`, `src/`, `notebooks/`), không suy diễn nhân quả trên dữ liệu khảo sát cắt ngang ($n = 101$).

---

**Phân công nhóm (TV) trong đề tài:**

| Mã | Thành viên | Vai trò | Sản phẩm chính trong repo |
| :--- | :--- | :--- | :--- |
| **TV1** | **Hoàng Phương Nhi** | Data Understanding & EDA | `dataset_info.md`, `src/preprocessing.py`, `report/EDA.md`, `notebooks/01/02/06`, `src/stats_analysis.py`, `src/report_figures.py`, `src/inference.py`, `src/run_all.py` |
| **TV2** | **Ngô Khánh Linh** | Literature Review & Methodology | `report/literature_review_methodology.md`, `report/theory_and_experimental_design.md` |
| **TV3** | **Nguyễn Ngọc Quỳnh** | ML & Evaluation | `src/config.py`, `src/pipelines.py`, `src/train.py`, `src/evaluation.py`, `report/experimental_results.md`, `notebooks/03/04/05`, `results/ml/` |

---

## AI-001 — Xác định từ khóa học thuật và sàng lọc 5 bài báo khoa học sát chủ đề

**Mã tương tác:** AI-001

**Thời gian:** 23/11/2026

**Công cụ AI:** Gemini (Web) — Gemini 3 Flash

**Mục đích:** Xây dựng bộ từ khóa tìm kiếm học thuật chuẩn xác trên Google Scholar / IEEE Xplore / MDPI để tìm kiếm, đọc và tổng hợp 5–10 bài báo khoa học liên quan đến dự đoán trầm cảm tự khai báo ở sinh viên trên dữ liệu khảo sát bảng cỡ nhỏ ($n = 101$).

**Thành viên phụ trách (TV):** TV2 — Ngô Khánh Linh (Literature Review & Methodology).

**Prompt đầy đủ:**

> Đóng vai trợ lý tra cứu tài liệu cho phần Literature Review của đồ án "Student Depression Self-report Prediction Using Classical Machine Learning".
> Bối cảnh: phân loại nhị phân trầm cảm tự khai báo ở sinh viên; dữ liệu khảo sát dạng bảng, n = 101 (mẫu nhỏ); dùng ML cổ điển (Logistic Regression, Random Forest, SVM, Decision Tree), có kiểm tra data leakage và cross-validation.
> Nhiệm vụ:
> 1. Đưa ra 6–8 tổ hợp từ khóa tiếng Anh chuẩn học thuật để tìm kiếm trên Google Scholar, IEEE, MDPI.
> 2. Gợi ý khung 6 tiêu chí cần trích xuất khi đọc các bài báo khoa học gốc.

**Phản hồi đầy đủ:**

* Đề xuất các tổ hợp từ khóa tiếng Anh kết hợp giữa bài toán (`"student depression"`, `"self-reported depression"`), loại dữ liệu (`"tabular survey data"`, `"CGPA"`), thuật toán cổ điển (`"logistic regression"`, `"random forest"`, `"support vector machine"`) và phương pháp luận (`"small sample size"`, `"data leakage"`, `"cross-validation"`).
* Hệ thống hóa khung 6 tiêu chí để trích xuất bài báo: *(1) Mục tiêu & biến dự đoán; (2) Quy mô & đặc trưng dữ liệu; (3) Xử lý mất cân bằng lớp; (4) Thuật toán sử dụng; (5) Thiết kế đánh giá & chỉ số; (6) Hạn chế phương pháp*.
* **Kiểm chứng & hành động của TV2:** Không dùng AI làm nguồn trích dẫn sơ cấp; tự sử dụng bộ từ khóa trên Google Scholar, MDPI và IJEDR để tải và đọc trực tiếp 5 nghiên cứu gốc: *Geasela et al. (2024)*, *Dodake & Sudake (2025)*, *Hasan et al. (2024)*, *Kakkerla (2025, Preprint)*, và *Drira et al. (2024)*.

---

## AI-002 — Phân tích, tổng hợp 5 nghiên cứu liên quan và xác định khoảng trống nghiên cứu

**Mã tương tác:** AI-002

**Thời gian:** 25/11/2026

**Công cụ AI:** Gemini (Web) — Gemini 3 Flash

**Mục đích:** Tóm tắt và phản biện phương pháp của 5 bài báo đã đọc (*Geasela et al., 2024*; *Dodake & Sudake, 2025*; *Hasan et al., 2024*; *Kakkerla, 2025*; *Drira et al., 2024*), đối chiếu với đặc điểm thực tế của bộ dữ liệu Kaggle *Student Mental Health* ($n = 101 \times 11$) để rút ra khoảng trống nghiên cứu (*Research Gaps*).

**Thành viên phụ trách (TV):** TV2 — Ngô Khánh Linh (Literature Review & Methodology).

**Prompt đầy đủ:**

> Dựa trên 5 nghiên cứu tôi đã tổng hợp cho phần Literature Review: Geasela et al. (2024), Dodake & Sudake (2025), Hasan et al. (2024), Kakkerla (2025, Preprint), và Drira et al. (2024).
> Hãy giúp tôi hệ thống hóa điểm mạnh, hạn chế phương pháp của từng công trình và đối chiếu với đặc điểm dữ liệu thực tế của nhóm (101 bản ghi, 6 biến nhân khẩu học & học tập nền tảng, loại bỏ biến đồng diễn Anxiety/Panic attack và Treatment) để xác định khoảng trống nghiên cứu.

**Phản hồi đầy đủ:**

* Phân tích cụ thể từng công trình: *Geasela et al. (2024)* khai phá trực tiếp tập dữ liệu khảo sát sinh viên nhưng thiên về mô tả tần suất; *Dodake & Sudake (2025)* kết hợp phân cụm và Random Forest với k-fold CV nhưng đưa trực tiếp lo âu và hoảng loạn vào đầu vào; *Hasan et al. (2024)* đối chiếu ML/DL kèm XAI; *Kakkerla (2025)* so sánh mô hình trên dữ liệu Kaggle mất cân bằng nhưng dựa nhiều vào Accuracy và thiếu kiểm soát rò rỉ; *Drira et al. (2024)* tổng quan hệ thống nhấn mạnh tính minh bạch, đạo đức và không thay thế chẩn đoán lâm sàng.
* **Kiểm chứng & hành động của TV2:** Phát hiện điểm mấu chốt cần phản biện trong các nghiên cứu trước: việc sử dụng `Do you have Anxiety?`, `Do you have Panic attack?` và `Did you seek any specialist for a treatment?` làm biến đầu vào gây **rò rỉ khái niệm (*proxy leakage*)**. TV2 chốt lập luận loại bỏ các biến này khỏi mô hình chính (chỉ đưa vào thí nghiệm đối chứng `S3`), đồng bộ hoàn toàn với `dataset_info.md` và `report/EDA.md` của TV1.

---

## AI-003 — Lập bảng so sánh phương pháp học máy cổ điển (Method Comparison)

**Mã tương tác:** AI-003

**Thời gian:** 25/11/2026

**Công cụ AI:** Gemini (Web) — Gemini 3 Flash

**Mục đích:** Xây dựng bảng so sánh chi tiết ưu điểm, hạn chế và điều kiện áp dụng giữa các thuật toán học máy cổ điển trên bài toán dữ liệu khảo sát dạng bảng cỡ nhỏ ($n = 101$) sau mã hóa One-Hot.

**Thành viên phụ trách (TV):** TV2 — Ngô Khánh Linh (Literature Review & Methodology).

**Prompt đầy đủ:**

> Hãy lập bảng so sánh phương pháp giữa Logistic Regression, Support Vector Machine (kernel RBF), Decision Tree và Random Forest dựa trên tài liệu đã khảo sát, xét trong bối cảnh dữ liệu khảo sát dạng bảng cỡ nhỏ (n = 101), mất cân bằng lớp nhẹ (65.35% No / 34.65% Yes) và nhiều biến phân loại sau One-Hot Encoding. Tập trung vào: cơ chế phân tách, xử lý phi tuyến, nguy cơ overfitting, yêu cầu chuẩn hóa dữ liệu và khả năng giải thích.

**Phản hồi đầy đủ:**

* Xây dựng bảng đối chiếu 4 thuật toán theo các trục tiêu chí kỹ thuật: bản chất mô hình tuyến tính/phi tuyến, khả năng chống quá khớp trên mẫu nhỏ, yêu cầu chuẩn hóa thang đo (`StandardScaler`) và mức độ diễn giải kết quả.
* **Kiểm chứng & hành động của TV2:**
  * **Loại bỏ đề xuất thừa:** AI gợi ý bổ sung mạng nơ-ron đa tầng (MLP / Deep Learning) để mở rộng so sánh; TV2 loại bỏ vì với $n = 101$ và ma trận thưa sau One-Hot Encoding, mô hình học sâu dễ quá khớp và kém minh bạch.
  * **Bổ sung chuẩn đối chiếu:** Chủ động thêm **`DummyClassifier(strategy="most_frequent")`** vào bảng so sánh để thiết lập ngưỡng sàn tối thiểu (*lower-bound baseline*, $\text{Accuracy} = 65.35\%$, $\text{F1(Yes)} = 0.000$), khớp 100% với bộ 5 mô hình của TV3 trong `report/experimental_results.md`.

---

## AI-004 — Phản biện lựa chọn mô hình trước các dị thường dữ liệu từ EDA

**Mã tương tác:** AI-004

**Thời gian:** 27/11/2026

**Công cụ AI:** Gemini (Web) — Gemini 3 Flash

**Mục đích:** Đánh giá tác động của hai đặc điểm dữ liệu rủi ro được phát hiện trong `report/EDA.md` (`What is your course?` có 48 nhãn phân mảnh; `Marital status = Yes` tách hoàn hảo nhãn 16/16 ca đều là `Yes`) lên việc lựa chọn mô hình và thiết kế thí nghiệm kiểm chứng.

**Thành viên phụ trách (TV):** TV2 — Ngô Khánh Linh (Literature Review & Methodology).

**Prompt đầy đủ:**

> Qua báo cáo EDA của TV1, bộ dữ liệu có 2 đặc điểm đáng chú ý: (1) cột What is your course? có tới 48 giá trị phân biệt sau làm sạch (trong đó 38 ngành chỉ xuất hiện 1 lần); (2) cột Marital status = Yes có 16/16 sinh viên đều mang nhãn Depression = Yes (Cramér's V = 0.60). Hãy phân tích từng mô hình (LR, SVM, DT, RF) sẽ phản ứng thế nào với 2 đặc điểm này và đề xuất các thí nghiệm độ nhạy (sensitivity analysis) cần thiết.

**Phản hồi đầy đủ:**

* Phân tích cơ chế cây quyết định (`Decision Tree` và `Random Forest`) sẽ ưu tiên chọn `Marital status` ngay ở nút gốc, dẫn đến dự đoán giống hệt nhau trên tập kiểm định và làm điểm CV phụ thuộc nặng vào một biến duy nhất.
* Chỉ ra rủi ro bùng nổ chiều thưa khi One-Hot Encoding 48 hạng mục của `Course` và thiên lệch đánh giá của *impurity importance* trên cây quyết định, từ đó gợi ý dùng *Permutation Importance* trên tập kiểm định.
* **Kiểm chứng & hành động của TV2:** Cụ thể hóa thành hệ thống thí nghiệm kiểm chứng bàn giao cho TV3: `S1a_drop_course` (loại bỏ `Course`), `S1b_course_min_freq5` (gộp tự động các ngành có tần suất $< 5$ trong từng train fold), `S2_class_weight_balanced` (bù trọng số lớp thiểu số), và yêu cầu phân tích sai số / ablation trên `Marital status`.

---

## AI-005 — Biên soạn Báo cáo Khảo sát & Lựa chọn phương pháp (`report/literature_review_methodology.md`)

**Mã tương tác:** AI-005

**Thời gian:** 03/12/2026

**Công cụ AI:** Gemini (Web) — Gemini 3 Flash

**Mục đích:** Tổng hợp và biên soạn hoàn chỉnh **Sản phẩm 1 (`report/literature_review_methodology.md`)** bằng tiếng Việt học thuật, đồng bộ chặt chẽ với số liệu của `EDA.md` (TV1) và `experimental_results.md` (TV3).

**Thành viên phụ trách (TV):** TV2 — Ngô Khánh Linh (Literature Review & Methodology).

**Prompt đầy đủ:**

> Dựa trên hai báo cáo EDA và Experimental Results của nhóm cùng 5 bài báo khoa học đã phân tích, hãy giúp tôi biên soạn hoàn chỉnh nội dung báo cáo `report/literature_review_methodology.md` theo đúng bố cục chuẩn:
> 1. Bài toán nghiên cứu và đặc điểm dữ liệu (n = 101, 6 đặc trưng chính, loại 4 biến gây rò rỉ).
> 2. Tổng quan và bảng so sánh 5 nghiên cứu liên quan + Khoảng trống nghiên cứu.
> 3. Phân tích, so sánh 5 thuật toán (Dummy, LR, DT, RF, SVM) và lý giải lựa chọn mô hình.
> 4. Quy trình thực nghiệm dự kiến (Pipeline chống rò rỉ, Stratified 5-Fold CV, Nested CV, Repeated CV, các thí nghiệm độ nhạy và danh mục tài liệu tham khảo).

**Phản hồi đầy đủ:**

* Tạo nội dung hoàn chỉnh cho [`report/literature_review_methodology.md`](report/literature_review_methodology.md) gồm đầy đủ bảng tổng hợp 5 nghiên cứu, khoảng trống nghiên cứu, ma trận so sánh 5 mô hình, lý giải lựa chọn mô hình tuyến tính chủ lực (`Logistic Regression`) bên cạnh mô hình phi tuyến/tổ hợp (`SVM RBF`, `Random Forest`, `Decision Tree`) và `Dummy` baseline, cùng danh mục trích dẫn chuẩn.
* **Kiểm chứng & hành động của TV2:** Rà soát toàn bộ câu chữ để loại bỏ hoàn toàn các diễn đạt mang hàm ý nhân quả (*"gây ra"*, *"tác động làm tăng"*), thay bằng ngôn ngữ liên hệ thống kê trong mẫu; kiểm tra đối chiếu từng con số từ `EDA.md` (tỷ lệ nhãn 65.35% / 34.65%, 1 NaN ở `Age` dòng 43, 48 giá trị `Course`, 16/16 `Marital status = Yes`).

---

## AI-006 — Xây dựng Cơ sở lý thuyết và Thiết kế thực nghiệm (`report/theory_and_experimental_design.md` — SP2)

**Mã tương tác:** AI-006

**Thời gian:** 03/12/2026 (+07:00)

**Công cụ AI:** Gemini (Web) — Gemini 3 Flash

**Mục đích:** Biên soạn báo cáo **SP2 (`report/theory_and_experimental_design.md` — nhiệm vụ M2-09)** trình bày hệ thống cơ sở lý thuyết toán học của các thuật toán, cơ chế chống rò rỉ dữ liệu trong `Pipeline`, `Stratified K-Fold`, `Nested CV`, cùng thiết kế thực nghiệm, bộ chỉ số đánh giá và quy tắc so sánh cặp mô hình.

**Thành viên phụ trách (TV):** TV2 — Ngô Khánh Linh (Literature Review & Methodology).

**Prompt đầy đủ:**

> Viết phần SP2: Cơ sở lý thuyết và Thiết kế thực nghiệm cho đề tài "Student Depression Self-report Prediction Using Classical Machine Learning" (bộ dữ liệu Kaggle Student Mental Health, n = 101) dưới dạng Markdown chuẩn để hiển thị trong VS Code, đồng bộ với báo cáo EDA và báo cáo kết quả thực nghiệm của nhóm:
> 1. Cơ sở lý thuyết: phát biểu bài toán phân loại nhị phân có giám sát; nguyên lý toán học của Dummy Classifier, Logistic Regression (Sigmoid, Log-Loss + điều chuẩn L2), SVM (nhân RBF + CalibratedClassifierCV), Decision Tree (Gini Impurity), Random Forest (Bagging); lý thuyết Stratified K-Fold và Nested CV.
> 2. Thiết kế thực nghiệm: lựa chọn 6 biến chính, sơ đồ Pipeline chống rò rỉ (ColumnTransformer fit chỉ trên train fold), hệ thống các kịch bản thực nghiệm, bộ chỉ số ưu tiên lớp thiểu số F1(Yes) và Recall(Yes), cùng quy tắc so sánh cặp mô hình.

**Phản hồi đầy đủ:**

* Biên soạn hoàn chỉnh [`report/theory_and_experimental_design.md`](report/theory_and_experimental_design.md) với định dạng công thức toán học LaTeX chuẩn xác, sơ đồ luồng `ColumnTransformer` $\rightarrow$ `Pipeline` và giải thích chi tiết tại sao 1 giá trị thiếu ở `Age` (dòng 43) và tham số `min_frequency` / `handle_unknown="ignore"` của `OneHotEncoder` phải đặt khép kín trong từng train fold.
* **Kiểm chứng & hành động của TV2:** Đối chiếu từng siêu tham số (`C=1.0`, `max_iter=1000`, `max_depth=3`, `min_samples_leaf=3`, `n_estimators=300`, `gamma='scale'`, `outer=5`, `inner=3`) với `src/config.py` và `src/train.py`; chốt quy tắc so sánh cặp hai điều kiện đồng thời (`mean_diff > std_diff` và thắng ở tối thiểu `4/5` folds) và lưu ý cỡ fold nhỏ ($\approx 20$ mẫu/fold, $\approx 7$ ca `Yes`).

---

## AI-007 — Đồng bộ báo cáo TV2 với các thí nghiệm mở rộng (`S4–S7`) và hoàn thiện Nhật ký sử dụng AI

**Mã tương tác:** AI-007

**Thời gian:** 07–08/12/2026

**Công cụ AI:** Gemini (Web) — Gemini 3 Flash

**Mục đích:** Cập nhật đồng bộ báo cáo của TV2 với các thí nghiệm bổ sung của nhóm (`S4_ordinal_year_cgpa`, `S5_course_normalized`, `S6_threshold_tuning`, `S7_ablation_marital`) và tổng hợp nhật ký sử dụng AI của TV2 theo đúng mẫu chuẩn của nhóm và yêu cầu Mục II của đề bài tập lớn.

**Thành viên phụ trách (TV):** TV2 — Ngô Khánh Linh (Literature Review & Methodology).

**Prompt đầy đủ:**

> Cập nhật đồng bộ nội dung báo cáo của Thành viên 2 với các thí nghiệm bổ sung và kết quả đối chiếu từ báo cáo tổng hợp của nhóm, đồng thời hoàn thiện bản Nhật ký sử dụng AI của TV2 theo đúng mẫu chuẩn Markdown của nhóm (ghi rõ mục đích, prompt, phản hồi, kiểm chứng và chỉnh sửa cho từng lượt tương tác).

**Phản hồi đầy đủ:**

* Rà soát tính nhất quán giữa `report/literature_review_methodology.md`, `report/theory_and_experimental_design.md` với `report/experimental_results.md` và `report/final_report.md` (đảm bảo thống nhất danh sách thí nghiệm cốt lõi `E0–E2` và các phân tích độ nhạy/ablation `S1–S7`).
* Biên soạn hoàn chỉnh bản nhật ký sử dụng AI (`AI_log_NgoKhanhLinh.md`) theo đúng cấu trúc thống nhất của nhóm.
