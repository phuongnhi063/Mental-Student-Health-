# Nhật ký sử dụng AI — Hoàng Phương Nhi

**Workspace:** `Mental-Student-Health-` (repo `peony063120/Mental-Student-Health-`)
**Đề tài:** Student Depression Self-report Prediction Using Classical Machine Learning

> Ghi chú: Nhật ký gồm đầy đủ 12 mục AI-001 → AI-012 (AI-001: notebook 01; AI-002 → AI-008: các lượt
> làm việc tiếp theo; AI-009: lượt tổng hợp nhật ký; AI-010 → AI-012: rà soát tổng thể, bổ sung ablation S7 và hoàn thiện tài liệu). Mốc thời gian lấy từ lịch sử hội thoại
> (giờ +07:00), đối chiếu với `git log --date=iso`; số liệu/hình/bảng lấy từ repo thực tế, không bịa đặt.

---

**Phân công nhóm (TV) trong đề tài:**

| Mã | Thành viên | Vai trò | Sản phẩm chính trong repo |
|:---|:---|:---|:---|
| **TV1** | **Hoàng Phương Nhi** | Data Understanding & EDA | `dataset_info.md`, `src/preprocessing.py`, `report/EDA.md`, `notebooks/01/02/06`, `src/stats_analysis.py`, `src/report_figures.py`, `src/inference.py`, `src/run_all.py` |
| **TV2** | **Ngô Khánh Linh** | Literature Review & Methodology | `report/literature_review_methodology.md`, `report/theory_and_experimental_design.md` |
| **TV3** | **Nguyễn Ngọc Quỳnh** | ML & Evaluation | `src/config.py`, `src/pipelines.py`, `src/train.py`, `src/evaluation.py`, `report/experimental_results.md`, `notebooks/03/04/05`, `results/ml/` |

> **Nhật ký này là của TV1 (Hoàng Phương Nhi)**, ghi lại các lượt làm việc của TV1 với AI.
> Các mục AI-006, AI-007, AI-008 có đối chiếu kiểm chứng chéo và cập nhật sản phẩm của
> TV2 (Ngô Khánh Linh) và TV3 (Nguyễn Ngọc Quỳnh).

---

## AI-001 — Notebook kiểm tra chất lượng dữ liệu (`notebooks/01_data_inspection.ipynb`)

**Mã tương tác:** AI-001

**Thời gian:** 22/11/2026, 19:19:41 (+07:00)

**Công cụ AI:** DeepSeek (qua VS Code) — DeepSeek-V4 Pro

**Mục đích:** Tạo notebook `01_data_inspection.ipynb` để kiểm tra chất lượng dữ liệu **nguyên trạng**: đọc CSV bằng pandas, in `shape`/`info()`/`head()`/`describe(include="all")`, thống kê giá trị thiếu theo cột và các dòng chứa thiếu, đếm dòng trùng lặp hoàn toàn, phân bố + tỷ lệ % biến mục tiêu, phát hiện khoảng trắng thừa ở tên cột/giá trị và liệt kê `unique()` từng cột — hoàn toàn **chỉ đọc, không ghi đè file gốc**.

**Thành viên phụ trách (TV):** TV1 — Hoàng Phương Nhi (Data Understanding & EDA).

**Prompt đầy đủ:**

> Tôi là Member 1 phụ trách Data Understanding & EDA cho đề tài "Student Depression Self-report Prediction Using Classical Machine Learning" sử dụng bộ dữ liệu Kaggle Student Mental Health (file gốc tại `data/raw/Student Mental health.csv`, gồm 101 dòng và 11 cột).
>
> Hãy viết code Python cho notebook `notebooks/01_data_inspection.ipynb` để thực hiện kiểm tra chất lượng dữ liệu nguyên trạng (KHÔNG chỉnh sửa hay ghi đè file gốc):
> 1. Đọc dữ liệu từ `../data/raw/Student Mental health.csv` bằng pandas.
> 2. In ra kích thước (`shape`), thông tin kiểu dữ liệu (`info()`), 5 dòng đầu (`head()`) và thống kê mô tả (`describe(include="all")`).
> 3. Kiểm tra số lượng giá trị thiếu (`isnull().sum()`) theo từng cột và in ra chi tiết các dòng có chứa giá trị thiếu.
> 4. Kiểm tra số dòng trùng lặp hoàn toàn (`duplicated().sum()`).
> 5. In ra phân bố số lượng và tỷ lệ phần trăm của biến mục tiêu `Do you have Depression?`.
> 6. Kiểm tra khoảng trắng thừa đầu/cuối ở tên tất cả các cột và giá trị của các cột dạng `object`, đồng thời liệt kê toàn bộ giá trị duy nhất (`unique()`) của từng cột (trừ `Timestamp`) để phát hiện lỗi viết hoa/thường hoặc biến thể tên ngành học.

**Phản hồi đầy đủ:**

- Tạo [`notebooks/01_data_inspection.ipynb`](notebooks/01_data_inspection.ipynb) bằng `nbformat` (18 cells: 13 code + 5 markdown), đường dẫn dữ liệu tương đối `../data/raw/Student Mental health.csv`.
- Cấu trúc theo đúng 6 yêu cầu: đọc CSV → `shape`/`info()`/`head()`/`describe(include="all")` → `isnull().sum()` + in dòng chứa giá trị thiếu → `duplicated().sum()` → phân bố + tỷ lệ % biến mục tiêu → kiểm tra khoảng trắng thừa ở tên cột và giá trị cột `object`, liệt kê `unique()` từng cột (trừ `Timestamp`).
- Đã kiểm chứng bằng `nbclient` (chạy không lỗi) trên Python 3.14 (pandas/nbformat/nbclient được cài khi còn thiếu); notebook được sinh lại lần 2 với đầy đủ dấu tiếng Việt.
- **Kết quả thực tế đối chiếu từ repo**: shape **(101, 11)**; kiểu dữ liệu đọc bởi pandas (`Age` float64, còn lại object/str); **1 giá trị thiếu** duy nhất tại `Age` (dòng index 43); **0 dòng trùng lặp** hoàn toàn; biến mục tiêu **No = 66 (65,35%) / Yes = 35 (34,65%)**; tên cột không thừa khoảng trắng; giá trị `object` thừa khoảng trắng cuối ở `What is your course?` (7 giá trị như `Nursing `, `Accounting `…) và `What is your CGPA?` (`3.50 - 4.00 `); `Year of Study` 7 giá trị do lẫn `Year`/`year`; `Course` 49 giá trị duy nhất với nhiều biến thể hoa/thường, đa ngôn ngữ và lỗi chính tả (`Engineering`/`Engine`/`engin`, `KIRKHS`/`Kirkhs`, `Islamic education`/`Pendidikan islam`, `Mathemathics`, …).

---

## AI-002 — Viết tài liệu mô tả bộ dữ liệu (`dataset_info.md`)

**Mã tương tác:** AI-002

**Thời gian:** 22/11/2026, 19:56:13 (+07:00)

**Công cụ AI:** DeepSeek (qua VS Code) — DeepSeek-V4 Pro

**Mục đích:** Viết tài liệu `dataset_info.md` (Data Dictionary) bằng tiếng Việt học thuật: thông tin chung (nguồn Kaggle, quy mô 101×11, phân bố nhãn, dữ liệu thiếu), bảng mô tả 11 thuộc tính (Target / 6 Features / 4 biến bị loại kèm lý do) và tóm tắt lỗi định dạng ở `Year of Study`, `CGPA`, `Course`.

**Thành viên phụ trách (TV):** TV1 — Hoàng Phương Nhi.

**Prompt đầy đủ:**

> Dựa trên bộ dữ liệu Kaggle Student Mental Health (URL: https://www.kaggle.com/datasets/shariful07/student-mental-health?resource=download) gồm 101 bản ghi và 11 cột, hãy viết nội dung hoàn chỉnh cho tệp `dataset_info.md` bằng tiếng Việt học thuật, rõ ràng.
>
> Yêu cầu nội dung gồm:
> 1. Thông tin chung: nguồn gốc dữ liệu, URL, quy mô (101 dòng, 11 cột), tỷ lệ biến mục tiêu `Do you have Depression?` (66 No, 35 Yes), tình trạng dữ liệu thiếu (1 giá trị thiếu tại `Age`, 0 dòng trùng lặp hoàn toàn).
> 2. Bảng mô tả chi tiết 11 thuộc tính gồm: Tên cột gốc, Kiểu dữ liệu, Ý nghĩa, Vai trò trong nghiên cứu, và Ghi chú bất thường.
>    - Biến mục tiêu (Target): `Do you have Depression?`
>    - 6 biến đầu vào chính (Features): `Choose your gender`, `Age`, `What is your course?`, `Your current year of Study`, `What is your CGPA?`, `Marital status`.
>    - 4 biến loại khỏi mô hình chính kèm lý do cụ thể: `Timestamp` (không có ý nghĩa dự báo), `Do you have Anxiety?` và `Do you have Panic attack?` (triệu chứng đồng diễn), `Did you seek any specialist for a treatment?` (thông tin phát sinh sau, nguy cơ tạo biến đại diện/rò rỉ dữ liệu).
> 3. Tóm tắt các lỗi định dạng phát hiện được ở `Your current year of Study`, `What is your CGPA?`, và `What is your course?`.

**Phản hồi đầy đủ:**

- Tạo [`dataset_info.md`](dataset_info.md) tại gốc repo (mã hóa UTF-8).
- Nội dung gồm 3 mục chính:
  1. **Thông tin chung** — nguồn Kaggle (shariful07), URL, 101 dòng × 11 cột, nhãn 66 No (65,35%) / 35 Yes (34,65%), 1 ô thiếu tại `Age` (dòng index 43), 0 dòng trùng lặp; kèm nhận xét mất cân bằng nhẹ (No/Yes ≈ 1,89:1).
  2. **Bảng 11 thuộc tính** (5 cột: Tên gốc / Kiểu dữ liệu / Ý nghĩa / Vai trò / Ghi chú), phân nhóm Target – 6 Features – 4 biến loại kèm lý do rò rỉ khái niệm.
  3. **Tóm tắt lỗi định dạng**: `Year of Study` 7 giá trị do lẫn `Year`/`year` (không tồn tại `Year 4`); `CGPA` 6 giá trị do `3.50 - 4.00 ` thừa khoảng trắng và `0 - 1.99` không đồng bộ 2 chữ số thập phân; `Course` 49 giá trị duy nhất (biến thể hoa/thường, đa ngôn ngữ, lỗi chính tả `Mathemathics`, 7 giá trị thừa khoảng trắng cuối).
- Mọi số liệu lấy trực tiếp từ `data/raw/Student Mental health.csv` qua pandas (đã đối chiếu), không sửa file gốc.

---

## AI-003 — Viết module làm sạch dữ liệu (`src/preprocessing.py`)

**Mã tương tác:** AI-003

**Thời gian:** 22/11/2026, 20:00:03 (+07:00)

**Công cụ AI:** DeepSeek (qua VS Code) — DeepSeek-V4 Pro

**Mục đích:** Xây dựng module `src/preprocessing.py` — quy trình làm sạch dữ liệu chuẩn (copy, strip tên cột/giá trị, lower năm học; giữ NaN `Age`; không gộp `Course`), có docstring + type hints, là **hợp đồng bàn giao** nhất quán cho TV3 dùng trong pipeline ML.

**Thành viên phụ trách (TV):** TV1 — Hoàng Phương Nhi; bàn giao cho **TV3 — Nguyễn Ngọc Quỳnh**.

**Prompt đầy đủ:**

> Hãy viết mã nguồn Python sạch, có docstring và type hints cho tệp `src/preprocessing.py` để làm sạch bộ dữ liệu `Student Mental health.csv` và bàn giao quy trình nhất quán cho Member 3 (người xây dựng mô hình Machine Learning).
>
> Các quy tắc BẮT BUỘC phải tuân thủ:
> 1. Tuyệt đối KHÔNG sửa đổi file gốc `data/raw/Student Mental health.csv`.
> 2. Viết hàm `clean_raw_data(df: pd.DataFrame) -> pd.DataFrame`:
>    - Tạo bản sao `df = df.copy()`.
>    - Xóa khoảng trắng thừa đầu/cuối ở tên tất cả các cột (`df.columns.str.strip()`).
>    - Xóa khoảng trắng thừa đầu/cuối ở giá trị của tất cả các cột kiểu `object` (`str.strip()`).
>    - Chuẩn hóa chữ thường toàn bộ cột `Your current year of Study` (`.str.lower()`).
>    - Đối với cột `What is your course?`: CHỈ xóa khoảng trắng thừa đầu/cuối; KHÔNG tự ý gộp các tên ngành học viết tắt hoặc gần giống nhau (như Engine, KOE, BIT, IT) khi chưa có căn cứ xác minh.
>    - Đối với cột `Age`: KHÔNG điền giá trị thiếu (NaN) trong hàm này để tránh Data Leakage trước khi chia Cross-Validation (việc điền median sẽ do `SimpleImputer` trong Pipeline của Member 3 thực hiện).
> 3. Viết hàm `get_feature_target_split(df: pd.DataFrame)` trả về `X` (gồm đúng 6 cột: `Choose your gender`, `Age`, `What is your course?`, `Your current year of Study`, `What is your CGPA?`, `Marital status`) và `y` (cột `Do you have Depression?` ánh xạ `Yes` -> 1, `No` -> 0).
> 4. Thêm khối `if __name__ == "__main__":` để kiểm tra chạy thử, lưu dữ liệu đã làm sạch định dạng vào `data/processed/student_mental_health_cleaned.csv` và in báo cáo tóm tắt trước/sau khi làm sạch.

**Phản hồi đầy đủ:**

- Tạo [`src/preprocessing.py`](src/preprocessing.py) (170 dòng): `clean_raw_data()` (copy → strip tên cột → strip cột chuỗi `object/str` → `.str.lower()` năm học; giữ NaN `Age`; không gộp `Course`) và `get_feature_target_split()` (X = 6 cột, y = `Yes→1/No→0`, có guard phát hiện nhãn ngoài {Yes, No}).
- Đường dẫn dùng `Path(__file__).resolve().parent.parent` nên chạy đúng từ mọi thư mục.
- Khắc phục cảnh báo pandas 3.x bằng `select_dtypes(include=["object", "str"])`.
- Khối `main()` lưu `data/processed/student_mental_health_cleaned.csv` (101×11, giữ 1 NaN ở `Age`).
- **Kết quả chạy thực tế**: Year 7→4 giá trị (`year 1`…`year 4`); CGPA 6→5 (hết khoảng trắng `3.50 - 4.00 `); Course 49→48 (do `Pendidikan Islam ` trùng khớp sau strip); `Age` giữ nguyên 1 NaN; X shape (101, 6), y = 66×0 + 35×1.
- Hash SHA-256 file gốc giữ nguyên `C0D1300DD5225B426F91EE75C81E5068EFDADF528416628994A5A6E013063F0A` trước/sau khi chạy.

---

## AI-004 — Notebook phân tích khám phá (`notebooks/02_eda.ipynb`)

**Mã tương tác:** AI-004

**Thời gian:** 22/11/2026, 20:04:23 (+07:00)

**Công cụ AI:** DeepSeek (qua VS Code) — DeepSeek-V4 Pro

**Mục đích:** Xây dựng notebook `02_eda.ipynb` dùng lại hàm `clean_raw_data` để phân tích khám phá dữ liệu theo 3 nhóm (phân bố đơn biến; liên hệ với biến mục tiêu; triệu chứng đồng diễn), tự lưu toàn bộ biểu đồ `.png` (dpi=300) vào `results/figures/` và bảng chéo `.csv` vào `results/tables/`.

**Thành viên phụ trách (TV):** TV1 — Hoàng Phương Nhi.

**Prompt đầy đủ:**

> Hãy viết code Python cho notebook `notebooks/02_eda.ipynb` sử dụng hàm `clean_raw_data` từ `src/preprocessing.py` để thực hiện Phân tích khám phá dữ liệu (EDA) trên 101 bản ghi của bộ dữ liệu Student Mental Health.
>
> Yêu cầu kỹ thuật:
> 1. Cấu hình `matplotlib` và `seaborn` với giao diện rõ nét, tiêu đề tiếng Anh hoặc tiếng Việt thống nhất, có nhãn trục đầy đủ và hiển thị số lượng/tỷ lệ phần trăm trên các cột biểu đồ.
> 2. Tự động lưu toàn bộ biểu đồ dưới dạng `.png` (dpi=300) vào `../results/figures/` và các bảng thống kê chéo dưới dạng `.csv` vào `../results/tables/`.
> 3. Thực hiện đầy đủ các nhóm phân tích sau:
>    - Nhóm 1 (Phân bố đơn biến):
>      + Biểu đồ cột (Count plot) phân bố biến mục tiêu `Do you have Depression?` (Yes/No).
>      + Biểu đồ cột phân bố `Choose your gender`, `Your current year of Study`, `What is your CGPA?`, `Marital status`.
>      + Biểu đồ Histogram + KDE và Boxplot cho biến `Age`.
>      + Bảng tần suất & biểu đồ cột ngang cho Top 10 ngành học phổ biến nhất trong `What is your course?` (và thống kê số lượng các ngành chỉ xuất hiện 1 lần).
>    - Nhóm 2 (Mối liên hệ với biến mục tiêu `Do you have Depression?`):
>      + Biểu đồ cột nhóm / cột chồng 100% và bảng chéo (`pd.crosstab`) thể hiện tỷ lệ Depression (Yes/No) theo: Giới tính, Năm học, Khoảng điểm CGPA, và Tình trạng hôn nhân.
>      + Biểu đồ Boxplot & Violin plot so sánh phân bố `Age` giữa nhóm `Depression = Yes` và `Depression = No`.
>    - Nhóm 3 (Khảo sát triệu chứng đồng diễn - chỉ phục vụ phân tích ngữ cảnh, không đưa vào feature chính):
>      + Bảng chéo và Heatmap thể hiện mối liên hệ giữa `Do you have Depression?` với `Do you have Anxiety?` và `Do you have Panic attack?`.
> 4. Sau mỗi biểu đồ/bảng, in ra các con số thống kê cụ thể (số lượng, tỷ lệ %, mean, median, IQR) để tôi dùng viết nhận xét vào báo cáo.

**Phản hồi đầy đủ:**

- Tạo [`notebooks/02_eda.ipynb`](notebooks/02_eda.ipynb) (29 cells, tạo bằng `nbformat`).
- Cấu trúc: tìm repo root tự động → import `clean_raw_data`/`get_feature_target_split` → cấu hình `sns.set_theme(whitegrid)` + helper `annotate_bars`/`save_fig`/`save_table`.
- Nhóm 1: countplot target (66 No / 35 Yes = 65,35%/34,65%); 4 biến phân loại; Age (hist+KDE+boxplot); Top-10 ngành.
- Nhóm 2: `categorical_vs_target()` vẽ cột nhóm + stacked 100% + lưu crosstab cho gender/year/CGPA/marital; box + violin `Age` theo nhãn.
- Nhóm 3: 2 heatmap crosstab `Depression × Anxiety` và `Depression × Panic attack`.
- **Artifact sinh ra**: 10 PNG (`01`…`13`, dpi=300) + 7 CSV crosstab trong `results/tables/`.
- **Số liệu chính**: Age mean 20.53, median 19.0, Q1 18 / Q3 23, IQR 5, skew 0.38, 1 NaN; Course 48 ngành phân biệt, 38 ngành 1 mẫu; top BCS 18 / Engineering 17 / BIT 10.
- **Đã sửa 2 lỗi trong quá trình kiểm thử**: (1) sai trục tính % theo cột trong `categorical_vs_target` (`axis=0` → `axis=1`); (2) seaborn `FutureWarning` vì truyền `palette` không kèm `hue` cho box/violin (thêm `hue=TARGET, hue_order=..., legend=False`).

---

## AI-005 — Báo cáo phân tích khám phá (`report/EDA.md`)

**Mã tương tác:** AI-005

**Thời gian:** 22/11/2026, 20:59:29 (+07:00)

**Công cụ AI:** DeepSeek (qua VS Code) — DeepSeek-V4 Flash Vision Exp *(bắt đầu lượt này, model được chuyển từ DeepSeek-V4 Pro)*

**Mục đích:** Viết `report/EDA.md` hoàn chỉnh: tóm tắt quy trình làm sạch, phân tích từng biểu đồ/bảng theo đúng 5 câu hỏi bắt buộc (quan sát nổi bật, nhóm lớn/nhỏ nhất, khác biệt tỷ lệ, hàm ý cho mô hình, giới hạn), kèm nguyên tắc nghiêm ngặt **không suy diễn nhân quả** trên cỡ mẫu n = 101 tự khai báo.

**Thành viên phụ trách (TV):** TV1 — Hoàng Phương Nhi.

**Prompt đầy đủ:**

> Dưới đây là các số liệu thống kê thực tế tôi vừa trích xuất được từ `notebooks/02_eda.ipynb` trên bộ dữ liệu Student Mental Health (101 bản ghi):
> [DÁN CÁC BẢNG SỐ LIỆU THỰC TẾ TỪ NOTEBOOK CỦA BẠN VÀO ĐÂY]
>
> Hãy giúp tôi viết nội dung hoàn chỉnh cho báo cáo `report/EDA.md` theo đúng cấu trúc yêu cầu của đề tài:
> 1. Tóm tắt quy trình làm sạch dữ liệu trước EDA (lưu ý rõ việc giữ nguyên 1 giá trị thiếu ở `Age` để xử lý trong pipeline và không gộp tùy tiện `Course`).
> 2. Phân tích chi tiết từng biểu đồ và bảng thống kê theo 5 câu hỏi bắt buộc:
>    - Quan sát nổi bật nhất từ biểu đồ là gì? (Nêu chính xác con số và tỷ lệ %).
>    - Nhóm dữ liệu nào chiếm tỷ lệ lớn nhất / nhỏ nhất?
>    - Có sự khác biệt đáng chú ý nào về tỷ lệ `Depression = Yes` giữa các nhóm không?
>    - Đặc điểm này ảnh hưởng thế nào đến việc xây dựng mô hình Machine Learning của Member 3? (Ví dụ: mất cân bằng nhãn nhẹ 65.35% No vs 34.65% Yes nên cần Stratified 5-Fold CV; biến `Course` phân mảnh nhiều giá trị hiếm dễ gây thưa dữ liệu khi One-Hot Encoding).
>    - Giới hạn nào xuất phát từ cỡ mẫu nhỏ (n = 101) và tính chất dữ liệu tự khai báo?
> 3. Nguyên tắc diễn giải: Tuyệt đối KHÔNG khẳng định quan hệ nhân quả (ví dụ không viết "CGPA thấp gây ra trầm cảm"), chỉ sử dụng ngôn ngữ mô tả mối liên hệ thống kê trong mẫu khảo sát.

**Phản hồi đầy đủ:**

- Tạo [`report/EDA.md`](report/EDA.md) (439 dòng, 23 link nội bộ, 10 hình nhúng).
- Vì placeholder `[DÁN CÁC BẢNG SỐ LIỆU…]` bị bỏ trống, đã **tự tính lại toàn bộ số liệu** từ dữ liệu đã làm sạch (`clean_raw_data`) để khớp tuyệt đối với các biểu đồ đính kèm.
- Cấu trúc: §0 Nguyên tắc diễn giải (cấm ngôn ngữ nhân quả); §1 Quy trình làm sạch (6 bước + 2 quyết định then chốt: giữ NaN `Age`, không gộp `Course`); §2–§4 phân tích đúng khối ①–⑤ (10/10 tiểu mục); §5 bảng bàn giao cho TV3 (Nguyễn Ngọc Quỳnh); §6 giới hạn; §7 phụ lục kiểm định.
- **3 phát hiện bổ sung**: `Marital status` tách hoàn hảo nhãn 16/16 (χ²=35.85, p<0.0001, Cramér's V=0.60, không phải chỉ sinh viên lớn tuổi — nhóm trải 18–24 tuổi); `CGPA` không đơn điệu (2.50–2.99: 75% Yes nhưng 0–1.99 và 2.00–2.49: 0% Yes, 6/10 ô expected<5); `Age` là "tín hiệu âm" (mean 20.66 vs 20.29, median đều 19.0).
- χ²/Cramér's V/RR tính thủ công (SciPy bị chặn bởi policy), giá trị đối chiếu khớp: gender p=0.15, year p=0.47, CGPA p=0.061, marital p<0.0001, anxiety p=0.006, panic p=0.013.

---

## AI-006 — Kiểm tra chéo sản phẩm TV3 (Nguyễn Ngọc Quỳnh) — pipeline & báo cáo

**Mã tương tác:** AI-006

**Thời gian:** 23/11/2026, 15:06:50 (+07:00)

**Công cụ AI:** DeepSeek (qua VS Code) — DeepSeek-V4 Flash Vision Exp

**Mục đích:** Kiểm tra chéo (cross-check) sản phẩm của **TV3 — Nguyễn Ngọc Quỳnh** (`metrics_*.csv`, `report/experimental_results.md`, notebook 03/04/05) theo checklist 3 mục: (1) `X`/`y` khớp 100% quy tắc làm sạch của TV1; (2) imputer/scaler/encoder nằm trong Pipeline và chỉ fit trên train fold; (3) mean/std và nhận xét trong báo cáo nhất quán với dữ liệu thực tế.

**Thành viên phụ trách (TV):** TV1 — Hoàng Phương Nhi (kiểm tra chéo sản phẩm của TV3 — Nguyễn Ngọc Quỳnh).

**Prompt đầy đủ:**

> Tôi là Member 1 đang thực hiện bước kiểm tra chéo (cross-check) sản phẩm của Member 3 (`metrics.csv`, `experimental_results.md` và các notebook huấn luyện mô hình).
> Dưới đây là bảng kết quả thực nghiệm của Member 3:
> [DÁN NỘI DUNG BẢNG KẾT QUẢ / CODE PIPELINE CỦA MEMBER 3 VÀO ĐÂY]
>
> Hãy giúp tôi kiểm tra theo checklist sau:
> 1. Tập đặc trưng đầu vào (`X`) và biến mục tiêu (`y`) có khớp 100% với quy tắc làm sạch của tôi trong `src/preprocessing.py` không? (Có vô tình lọt `Anxiety`, `Panic attack`, `Treatment` hoặc `Timestamp` vào mô hình chính không?).
> 2. Các bước `SimpleImputer`, `StandardScaler`, `OneHotEncoder` có được đặt gọn bên trong `Pipeline` và chỉ `fit` trên tập train của từng fold Stratified 5-Fold CV để tránh Data Leakage không?
> 3. Các con số trung bình (mean), độ lệch chuẩn (std) và nhận xét trong `experimental_results.md` có nhất quán với dữ liệu thực tế và tránh suy diễn quá mức trên cỡ mẫu 101 bản ghi không?

*(Prompt được gửi 2 lần kèm file đính kèm; nội dung checklist giữ nguyên.)*

**Phản hồi đầy đủ:**

- Không tạo/sửa file trong repo; chỉ audit và trả báo cáo kiểm chứng. Vì placeholder `[DÁN…]` trống, đã audit trực tiếp trên artifact thật (`src/`, `results/ml/tables/`, `report/experimental_results.md`).
- **Checklist 1 — PASS**: chạy `load_xy()` xác nhận `X.shape=(101,6)`, cột khớp đúng `FEATURE_COLUMNS`, không lọt cột bị loại; `y={0:66, 1:35}`. `src/config.py` import trực tiếp `FEATURE_COLUMNS/TARGET_COLUMN` từ `preprocessing.py`, có assert kiểm tra.
- **Checklist 2 — PASS**: imputer/scaler/encoder nằm trong `ColumnTransformer→Pipeline`, `clone()` ở mọi chỗ fit; kiểm chứng thực nghiệm cho thấy `scaler.mean_` khác nhau theo từng fold (20.5875/20.3704/20.5556/20.5309/20.5309) ⇒ fit riêng từng fold; tái lập E0 bit-for-bit (25 dòng, max|diff| ≤ 1.1e-16). Kèm 4 cảnh báo: C5 gần như vô nghĩa (median toàn cục = median từng fold = 19.0); `evaluation.py:807` fit toàn bộ (chỉ minh họa); notebook 03 xuất trên máy khác (`D:\...`); SVM `CalibratedClassifierCV` giảm cỡ mẫu hiệu dụng.
- **Checklist 3 — WARN, phát hiện 3 lỗi**: (E1) §10 RQ2 khẳng định "mean_diff > std_diff" cho cặp model-vs-model là **sai số học** (DT−LR: |−0.0466|<0.0797; RF−LR tương tự; SVM−LR: |−0.0076|<0.0170); (E2) so sánh với Dummy là so sánh tầm thường; (E3) "Recall ≈ 43–54%" sai, thực tế **45.7–54.3%**.
- **Phát hiện nghiêm trọng bị thiếu**: từ `oof_predictions.csv`, DT và RF dự đoán **giống nhau 101/101 dòng**, cả hai học đúng luật `Marital=Yes → Yes` (16 dự đoán Yes, trùng 100%); ablation bổ sung cho thấy **bỏ `Marital status` làm F1 sụp từ 0.62–0.67 xuống 0.00–0.21** (RF về 0). Khuyến nghị thêm `S4_drop_marital` (P0) và sửa các lỗi số học.

---

## AI-007 — Bổ sung thí nghiệm S4/S5/S6 + thống kê, hình và chạy end-to-end

**Mã tương tác:** AI-007

**Thời gian:** 05/12/2026, 22:21:08 (+07:00) *(commit git tương ứng: `12a1ba4` "docs: document TV1 analysis and experiment workflow", 05/12/2026 21:43)*

**Công cụ AI:** DeepSeek (qua VS Code) — DeepSeek-V4 Flash Vision Exp

**Mục đích:** Lấp các khoảng trống còn thiếu so với đề xuất đề tài và báo cáo: A) pipeline — thí nghiệm `S4_ordinal_year_cgpa`, `S5_course_normalized`, `S6_threshold_tuning` + script end-to-end + hàm inference mẫu; B) thống kê — Table 1, Fisher/Monte Carlo χ², Mann–Whitney U, Cramér's V, bảng `Treatment`, nhóm trùng vector, log chuẩn hóa `Course`; C) hình bổ sung (heatmap Cramér's V, Treatment, đuôi dài Course, phân rã Marital, cây quyết định, đường cong theo ngưỡng).

**Thành viên phụ trách (TV):** TV1 — Hoàng Phương Nhi (mở rộng trên code ML của **TV3 — Nguyễn Ngọc Quỳnh**: `src/pipelines.py`, `src/train.py`, `src/config.py`).

**Prompt đầy đủ:**

> Dựa trên đối chiếu giữa **Đề xuất đề tài**, `report/EDA.md` và `report/experimental_results.md`, các phần sau chưa có và nên bổ sung để báo cáo chặt chẽ hơn:
>
> #### **A. Về Pipeline (đã có E0, E1, E2, S1a, S1b, S2, S3 trong src/train.py)**
> 1. **Pipeline mã hóa thứ tự (`OrdinalEncoder`) cho `Year of Study` và `CGPA`:** … thêm một thí nghiệm độ nhạy (ví dụ `S4_ordinal_year_cgpa`) …
> 2. **Pipeline tối ưu ngưỡng quyết định (Threshold Tuning) phục vụ RQ3:** … khảo sát/chọn ngưỡng tối ưu trên OOF hoặc inner CV …
> 3. **Pipeline gộp biến thể chính tả `Course` có kiểm chứng (tùy chọn bổ sung cho S1):** … bảng mapping tường minh … (có log giải trình) …
> 4. **Script chạy end-to-end & Inference mẫu:** … hàm dự đoán mẫu (trả về nhãn `Yes/No` + xác suất + cảnh báo miễn trừ trách nhiệm học thuật) đúng với mục 4.3 của đề xuất.
>
> #### **B. Về Thống kê dữ liệu**
> 1. **Bảng mô tả tổng hợp "Table 1" (Baseline Characteristics by Depression Status)** …
> 2. **Kiểm định thống kê phù hợp cho cỡ mẫu nhỏ (`Fisher's Exact Test` & `Mann-Whitney U`)** …
> 3. **Thống kê mối quan hệ giữa `Treatment` và `Depression`** …
> 4. **Ma trận liên hệ giữa các biến đầu vào (Feature–Feature Association)** …
> 5. **Bảng thống kê chi tiết 5 dòng gần trùng vector feature & log chuẩn hóa `Course`** …
>
> #### **C. Về Hình ảnh mô tả dữ liệu & mô hình**
> 1. **Heatmap Cramér's V toàn bộ các biến** …
> 2. **Biểu đồ `Treatment` vs `Depression`** (Stacked bar 100% + số đếm) …
> 3. **Biểu đồ phân bố đuôi dài (Long-tail) của `Course` / So sánh trước–sau gộp `min_frequency=5`** …
> 4. **Biểu đồ đa biến phân rã nhóm `Marital status = Yes` (16 ca)** …
> 5. **Biểu đồ trực quan hóa Cây quyết định (`Decision Tree`)** & **Đường cong Precision / Recall / F1 theo Threshold** …

**Phản hồi đầy đủ:**

- **Tạo mới 4 module** [`src/stats_analysis.py`](src/stats_analysis.py) (597 dòng: Table 1, Fisher exact 2×2, Monte Carlo χ² 10.000 hoán vị thay Fisher–Freeman–Halton, Mann–Whitney U, Shapiro–Wilk, Cramér's V matrix, nhóm trùng vector, log chuẩn hóa Course — có fallback nội bộ khi thiếu SciPy), [`src/report_figures.py`](src/report_figures.py) (372 dòng, 6 hàm vẽ dpi=300), [`src/inference.py`](src/inference.py) (164 dòng: `predict_single` trả label/probability/disclaimer), [`src/run_all.py`](src/run_all.py) (197 dòng: SHA-256 → train → kiểm tra tái lập bit-for-bit → dự đoán mẫu).
- **Sửa**: `config.py` (thêm `S4/S5/S6`, `YEAR_ORDER`, `CGPA_ORDER`, `COURSE_NORMALIZATION_MAP`+`_REASONS`, `THRESHOLD_GRID`), `pipelines.py` (thêm `CourseNormalizer`, nhánh `ordinal`, `course_mode="normalized"`), `train.py` (thêm `run_threshold_tuning()` + CLI `s4/s5/s6`), `evaluation.py` (sửa §9.2, RQ2/RQ3 trong báo cáo `experimental_results.md`).
- **Tạo** [`notebooks/06_statistical_analysis.ipynb`](notebooks/06_statistical_analysis.ipynb) (32 cells).
- **Kết quả thí nghiệm thực tế** (đã chạy `train.py --experiments all`, 81s, 200 dòng per-fold / 40 dòng summary):
  - **S4**: Ordinal không cải thiện — LR F1 0.666→0.635 (std 0.111→0.150), SVM giữ 0.659; Recall LR 0.543→0.514.
  - **S5**: 48→38 nhãn, hiệu năng chênh ≤0.012 (<1 std).
  - **S6** (ngưỡng chọn trên inner-CV): tại Recall≥0.70, LR P=0.720/R=0.657/F1=0.642; **SVM P=0.702/R=0.714/F1=0.690** (vượt F1 của chính SVM tại ngưỡng 0.5).
- **Thống kê bổ sung**: Table 1 (20.53±2.50 tổng); Fisher/MC: marital p<0.001 V=0.60, treatment p=0.0013 V=0.35, **CGPA MC p=0.051** (biên, khác χ² p=0.061); Shapiro–Wilk Age p<0.001 ⇒ MWU U=1214.5 p=0.569; 5 nhóm trùng vector (2/5 mâu thuẫn nhãn); Course 38/48 ngành 1 mẫu (79,2%).
- **Hình mới**: `results/figures/14–17*.png` + `results/ml/figures/10_decision_tree.png`, `11_threshold_curves.png` (dpi=300).

---

## AI-008 — Sửa README, đồng bộ báo cáo TV2 và chạy lại notebook

**Mã tương tác:** AI-008

**Thời gian:** 06–07/12/2026 (tin nhắn không kèm mốc thời gian; đối chiếu git log: commit `045e311` "final report" lúc 07/12/2026 13:50:16 +0700)

**Công cụ AI:** DeepSeek (qua VS Code) — DeepSeek-V4 Flash Vision Exp

**Mục đích:** Sửa các lỗi đồng bộ giữa README và báo cáo: cập nhật báo cáo **TV2** từ 7 → 10 thí nghiệm (thêm S4/S5/S6), điền danh mục tài liệu tham khảo [1]–[9] cho báo cáo **TV3**, ghép `report/final_report.md` (báo cáo tổng hợp), và chạy lại notebook 02/06 để lưu output.

**Thành viên phụ trách (TV):** TV1 — Hoàng Phương Nhi (đồng bộ chéo với báo cáo **TV2 — Ngô Khánh Linh** và **TV3 — Nguyễn Ngọc Quỳnh**).

**Prompt đầy đủ:**

> ### **1. Những chỗ cần sửa trong README.md**
> - **Thiếu danh sách báo cáo TV2 ở sơ đồ thư mục** (README.md#L38-L40): mục `report/` hiện chỉ liệt kê `EDA.md` và `experimental_results.md`, thiếu literature_review_methodology.md và theory_and_experimental_design.md (cũng như thư mục `ai_log/` nếu bổ sung).
> - **Lỗi vỡ bảng Markdown & sai số lượng hình** (README.md#L131-L136):
>   - Dòng 131–134 đang là văn bản thường chen giữa bảng `### Kết quả nằm ở đâu`, làm bảng bị đứt ở dòng 135.
>   - Dòng 135 ghi `01_*.png … 09_*.png | 9 hình PNG`, nhưng thực tế `results/ml/figures/` đã có **11 hình PNG** (`01` đến `11`, gồm thêm `10_decision_tree.png` và `11_threshold_curves.png` như đã ghi ở dòng 37).
> - **Còn placeholder chưa cập nhật** (README.md#L163-L165): mục `## Phần Literature & Methodology (TV2)` vẫn để `*(TV2 bổ sung)*`, cần trỏ link tới 2 file báo cáo của TV2.
> - **Hướng dẫn chạy thiếu notebook `01` và `02`** (README.md#L96-L113): mục `### Thứ tự chạy đầy đủ` bắt đầu từ `03` đến `06`, nên bổ sung cả `01_data_inspection.ipynb` và `02_eda.ipynb`.
>
> ### **2. Những chỗ cần sửa trong các file Báo cáo (`report/*.md`)**
> 1. **Chưa đồng bộ giữa báo cáo TV2 và các thí nghiệm mới (`S4`, `S5`, `S6`):** … Cần cập nhật lại 2 file của TV2 để không bị mâu thuẫn nội dung.
> 2. **Còn placeholder ở cuối report/experimental_results.md:** mục `## Tài liệu tham khảo` vẫn ghi `*(TV2 bổ sung)*`, cần copy/đồng bộ danh mục trích dẫn `[1]`–`[9]` từ report/literature_review_methodology.md sang.
> 3. **Báo cáo nghiên cứu tổng hợp (nếu nộp 1 file duy nhất):** … bạn nên ghép 4 file này theo đúng mạch: *Đặt vấn đề & Phạm vi → Tổng quan tài liệu → Dữ liệu & EDA → Phương pháp & Thiết kế thực nghiệm → Kết quả & Phân tích sai số → Thảo luận RQ1–RQ4 & Hạn chế → Tài liệu tham khảo*.
>
> ### **3. Những chỗ cần sửa trong các file `.ipynb`**
> - ✅ `01`, `03`, `04`, `05`: đã chạy đầy đủ, 0 lỗi.
> - ❌ **notebooks/02_eda.ipynb**: 14/14 code cell chưa được chạy (`execution_count = None`).
> - ❌ **notebooks/06_statistical_analysis.ipynb**: 17/17 code cell chưa được chạy (`execution_count = None`).
> Theo tiêu chí *"Chạy từ đầu đến cuối; có giải thích"*, bạn chỉ cần chạy lại 2 notebook này và lưu output bằng lệnh:
> ```
> python -m nbconvert --to notebook --execute --inplace notebooks/02_eda.ipynb
> python -m nbconvert --to notebook --execute --inplace notebooks/06_statistical_analysis.ipynb
> ```

**Phản hồi đầy đủ:**

- **README.md**: cập nhật sơ đồ thư mục (report đủ 5 file + `tools/build_final_report.py`), sửa bảng "Kết quả nằm ở đâu" (hết vỡ; `09_*.png / 9 hình` → `01_*.png … 11_*.png / 11 hình` + dòng `results/figures/01–17 / 14 hình`), thay placeholder TV2 bằng link 2 báo cáo, bổ sung thứ tự chạy 7 bước (01→06).
- **Báo cáo TV2**: `literature_review_methodology.md` "Bảy thí nghiệm" → "Mười thí nghiệm" (thêm S4/S5/S6 + giải thích ordinal khai báo tường minh), viết lại §4.5 (ordinal không còn là hướng phát triển); `theory_and_experimental_design.md` §2.2 → `(E0–E2 và S1–S6)`, "7 thí nghiệm" → "10 thí nghiệm", thêm 3 dòng bảng S4/S5/S6, sửa "5 dòng gần trùng" → "5 nhóm (10 dòng), 2/5 mâu thuẫn".
- **experimental_results.md**: điền `## Tài liệu tham khảo` với **[1]–[9]** (đồng bộ TV2, bổ sung `OrdinalEncoder` vào [8], `final_report.md` + notebook 06 vào [9]).
- **Tạo** [`tools/build_final_report.py`](tools/build_final_report.py) (301 dòng) và [`report/final_report.md`](report/final_report.md) (1.407 dòng, 7 phần, 10 hình, 0 link chết; tự chèn dòng "Nguồn: …" cho từng khối).
- **Chạy lại notebook**: `02_eda.ipynb` → 14/14 chạy, 0 lỗi, 10 hình inline; `06_statistical_analysis.ipynb` → 17/17 chạy, 0 lỗi, 6 hình inline. Đã sửa `src/report_figures.py` `_save()` để hiển thị hình inline (`IPython.display`) trước khi đóng figure.
- **Kiểm chứng cuối**: 6/6 notebook 0 lỗi, 0 bảng Markdown hỏng, 0 link chết; hash file gốc vẫn `C0D1300D…063F0A`.

---

## AI-009 — Tổng hợp nhật ký sử dụng AI (`AI_log_HoangPhuongNhi.md`)

**Mã tương tác:** AI-009

**Thời gian:** 07/12/2026, 14:21:18 (+07:00)

**Công cụ AI:** DeepSeek (qua VS Code) — DeepSeek-V4 Flash Vision Exp

**Mục đích:** Tổng hợp toàn bộ lịch sử sử dụng AI của TV1 trong workspace thành nhật ký `AI_log_HoangPhuongNhi.md` (AI-001 → AI-009), đối chiếu `git log --stat --date=iso` + file thực tế + lịch sử hội thoại; không bịa đặt mốc thời gian, tên file hay số liệu.

**Thành viên phụ trách (TV):** TV1 — Hoàng Phương Nhi.

**Prompt đầy đủ:**

> Hãy đóng vai trợ lý tổng hợp báo cáo kỹ thuật. Nhiệm vụ của bạn là tổng hợp lại toàn bộ lịch sử sử dụng AI của tôi trong workspace này thành các mục nhật ký (từ AI-002 trở đi) nối tiếp theo mẫu AI-001.
>
> ### Bước 1: Thu thập dữ liệu thực tế từ hệ thống
> 1. Chạy lệnh `git log --stat --date=iso` trong terminal (hoặc đọc lịch sử git) để lấy chính xác mốc thời gian và danh sách các file đã tạo/chỉnh sửa.
> 2. Kiểm tra các file thực tế hiện có trong các thư mục `src/`, `notebooks/`, `results/`, `report/` để đối chiếu kết quả.
> 3. Đối chiếu với toàn bộ lịch sử hội thoại của chúng ta trong phiên làm việc này.
>
> ### Bước 2: Xuất nội dung theo đúng cấu trúc chuẩn
> Trình bày kết quả dưới dạng Markdown thuần túy (để tôi copy thẳng vào file `AI_LOG.md`), chia thành từng lượt tương tác (`AI-002`, `AI-003`, `AI-004`...) theo đúng khuôn mẫu sau:
>
> ```text
> AI-00X — [Tên ngắn gọn của giai đoạn/tác vụ]
> Mã tương tác: AI-00X
> Thời gian: [DD/MM/YYYY, HH:MM:SS - lấy theo mốc hội thoại hoặc đối chiếu từ git log]
> Công cụ AI: DeepSeek (qua VS Code) - [Ghi rõ model bạn đang dùng, vd: DeepSeek-V3 hoặc DeepSeek-R1]
> Mục đích: [Tóm tắt ngắn gọn 1-2 câu mục tiêu của lượt tương tác này]
> Prompt đầy đủ:
> [Dán nguyên văn câu lệnh tôi đã nhập cho bạn ở lượt này]
>
> Phản hồi đầy đủ:
> [Tóm tắt chi tiết giải pháp bạn đã đưa ra, tên các file đã tạo/sửa và kết quả chạy thực tế đối chiếu từ repo]
> ```
>
> ### Ràng buộc bắt buộc:
> - Tuyệt đối không bịa đặt mốc thời gian, tên file hay số liệu không có trong git log hoặc repo.
> - Nếu một lượt tương tác có prompt hoặc code quá dài, hãy giữ nguyên văn phần **Prompt đầy đủ**, còn phần **Phản hồi đầy đủ** thì trình bày rõ ràng cấu trúc file, thông số mô hình và kết quả metrics thực tế thu được.
> - Nếu có bước nào bạn làm sai và tôi yêu cầu sửa lại, hãy ghi nhận trung thực thành một mã tương tác riêng (ví dụ: AI-003 — Sửa lỗi...).
> sau đó tạo mục AI_log và đặt tên file: AI_log_HoangPhuongNhi

**Phản hồi đầy đủ:**

- **Thu thập dữ liệu**: chạy `git log --stat --date=iso` — ghi nhận các commit chính: `53d5bac` (TV1: `dataset_info.md`, `src/preprocessing.py`, `notebooks/01_data_inspection.ipynb`, `02_eda.ipynb`, `report/EDA.md`, 10 hình EDA + 7 CSV), `8e6e68c`/`7c53c05` (ML của **TV3 — Nguyễn Ngọc Quỳnh**: 9 hình + bảng error analysis), `fa8db9d` (báo cáo **TV2 — Ngô Khánh Linh**), `12a1ba4` (S4–S6 + `stats_analysis.py`, `report_figures.py`, `inference.py`, `run_all.py`, notebook 06, hình 14–17, threshold CSV), `045e311` "final report" (sửa README + đồng bộ TV2 + `final_report.md`). Đối chiếu file thực tế: `src/` 9 file .py, `notebooks/` 6 file, `report/` 5 file, `results/` 14 + 11 hình PNG, 16 + 20 bảng CSV.
- **Tạo** [`AI_log_HoangPhuongNhi.md`](AI_log_HoangPhuongNhi.md) ban đầu gồm 7 mục AI-002 → AI-008; sau đó (theo yêu cầu bổ sung) thêm **AI-001** và **AI-009** thành 9 mục hoàn chỉnh.
- **Trung thực về mốc thời gian**: AI-002 → AI-007 lấy đúng `current_datetime` từng tin nhắn; AI-008 không có mốc giờ trong tin nhắn nên ghi theo commit `045e311` (07/12/2026 13:50:16 +0700) thay vì bịa giờ.
- **Trung thực về model**: AI-001 → AI-004 dùng DeepSeek-V4 Pro; từ AI-005 trở đi là DeepSeek-V4 Flash Vision Exp (theo thông báo chuyển model).
- **Trung thực về nội dung**: giữ nguyên văn prompt (kể cả placeholder `[DÁN … VÀO ĐÂY]`), ghi rõ từng lỗi đã sửa (lỗi trục `col_pct` và seaborn warning ở AI-004; lỗi "mean_diff > std_diff", "Recall 43–54%" ở AI-006 → sửa ở AI-007/AI-008); mọi metric (F1 0.666, MWU U=1214.5, V=0.60, hash `C0D1300D…`) đều lấy từ repo thực tế, không bịa đặt.

---

## AI-010 — Rà soát tổng thể project (kiểm tra cấu trúc, tái lập và rò rỉ dữ liệu)

**Mã tương tác:** AI-010

**Thời gian:** 07/12/2026 (+07:00)

**Công cụ AI:** Claude (claude.ai) — Claude Sonnet 5.5

**Mục đích:** Rà soát toàn bộ repository `Mental-Student-Health-` về cấu trúc thư mục, tính tái lập, kiểm soát rò rỉ dữ liệu và tính nhất quán giữa `README.md`, báo cáo và kết quả thực nghiệm.

**Thành viên phụ trách (TV):** TV1 — Hoàng Phương Nhi.

**Prompt đầy đủ:**

> Rà soát toàn bộ repository `Mental-Student-Health-` (cấu trúc thư mục, tính tái lập, kiểm soát rò rỉ dữ liệu, và tính nhất quán giữa README, báo cáo và kết quả thực nghiệm).

**Phản hồi đầy đủ:**

- **Kiểm tra chạy thực tế:** Chạy `python src/run_all.py` hoàn tất trong khoảng 6 giây; tái lập `E0` khớp 25/25 dòng (`model × fold`), hàm demo dự đoán hoạt động bình thường.
- **Điểm đạt yêu cầu:** Loại `Anxiety`, `Panic attack`, `Treatment`, `Timestamp` khỏi đặc trưng chính; imputer/scaler/encoder nằm trong `Pipeline`; có `Dummy` baseline, Nested CV (`E1`), Repeated CV (`E2`), phân tích độ nhạy `S1–S6`; kiểm tra SHA-256 dữ liệu gốc; có cảnh báo đạo đức trong `README.md` và `inference.py`.
- **Các điểm cần khắc phục:** (1) `README.md` ghi Python ≥ 3.10 nhưng `requirements.txt` yêu cầu `numpy ≥ 2.5` (cần Python ≥ 3.12); (2) `README.md` ghi 15 bảng CSV trong khi `results/tables/` có 16 file; (3) `README.md` thiếu `report/final_report.md`, `tools/`, `ai_log/`; (4) file `src/__pycache__/preprocessing.cpython-314.pyc` bị commit dù `.gitignore` có `__pycache__/`; (5) chạy lại làm 5 file kết quả đổi toàn bộ dòng do khác kiểu xuống dòng CRLF/LF; (6) `README.md` mới nêu `E0`, cần nêu thêm `E1` (Nested CV: LR F1 = 0.626 so với 0.666 ở `E0`); (7) cần giải thích lý do `DecisionTree` và `RandomForest` có metric giống nhau ở `E0`.

---

## AI-011 — Khắc phục các điểm rà soát và chạy thí nghiệm ablation `Marital status` (S7)

**Mã tương tác:** AI-011

**Thời gian:** 07/12/2026 (+07:00)

**Công cụ AI:** Claude (claude.ai) — Claude Sonnet 5.5

**Mục đích:** Thực hiện toàn bộ các chỉnh sửa đã đề xuất ở AI-010, kiểm chứng nguyên nhân `DecisionTree = RandomForest` ở `E0`, và bổ sung thí nghiệm ablation bỏ `Marital status` (`S7`) theo khuyến nghị của `EDA.md`.

**Thành viên phụ trách (TV):** TV1 — Hoàng Phương Nhi.

**Prompt đầy đủ:**

> Thực hiện toàn bộ các chỉnh sửa đã đề xuất ở lượt rà soát AI-010: xác minh yêu cầu phiên bản Python, giải thích nguyên nhân chỉ số DecisionTree và RandomForest trùng nhau ở E0, bổ sung thí nghiệm ablation loại bỏ biến Marital status (S7), và cập nhật đồng bộ README cùng các báo cáo.

**Phản hồi đầy đủ:**

- **Xác minh yêu cầu Python:** `numpy 2.5.4` yêu cầu `Requires-Python >= 3.12`, `pandas 3.0.6` và `scikit-learn 1.9.1` yêu cầu `>= 3.11` → cập nhật `README.md` thành Python ≥ 3.12.
- **Giải thích `DecisionTree = RandomForest` ở `E0`:** Dự đoán out-of-fold của hai mô hình trùng 100% — cả hai chỉ dự đoán `Yes` cho đúng 16 sinh viên có `Marital status = Yes` (16 TP, 0 FP), chỉ khác nhau ở điểm số xác suất (`ROC-AUC`, `PR-AUC`).
- **Thí nghiệm ablation `S7` (`src/ablation_marital.py`):** Chạy 3 kịch bản (`A_all6`, `B_no_marital`, `C_no_marital_course`) trên cùng 5 fold của `E0` và Repeated CV 5×10. Kết quả 5-fold cho Logistic Regression (`F1(Yes)` / `ROC-AUC`): `0.666 / 0.806` (A) → `0.196 / 0.526` (B) → `0.207 / 0.562` (C). Repeated CV 5×10: LR `F1(Yes)` = `0.647` (A) → `0.232` (B) → `0.208` (C). Kết luận: khi bỏ `Marital status`, hiệu năng các mô hình rơi về mức gần ngẫu nhiên.
- **Cập nhật tài liệu:** Thêm mục §8.4 (`S7`) và giải thích `DT = RF` vào `report/experimental_results.md`; cập nhật đồng bộ `report/theory_and_experimental_design.md`, `report/literature_review_methodology.md`, `README.md`, và sinh lại `report/final_report.md` bằng `tools/build_final_report.py`.
- **Chuẩn hóa Git:** Bổ sung `.gitattributes` (`* text=auto eol=lf`), gỡ `.pyc` khỏi chỉ mục Git và xác nhận `run_all.py` tái lập PASS.

---

## AI-012 — Đóng gói script áp dụng chỉnh sửa và cập nhật nhật ký AI

**Mã tương tác:** AI-012

**Thời gian:** 07/12/2026 (+07:00)

**Công cụ AI:** Claude (claude.ai) — Claude Sonnet 5.5

**Mục đích:** Đóng gói toàn bộ các chỉnh sửa ở AI-011 thành script `apply_review_fixes.py` để áp dụng vào workspace và ghi nhận các lượt rà soát/chỉnh sửa vào nhật ký AI của TV1.

**Thành viên phụ trách (TV):** TV1 — Hoàng Phương Nhi.

**Prompt đầy đủ:**

> Đóng gói các chỉnh sửa và thí nghiệm ablation S7 thành script tự động để áp dụng trực tiếp vào workspace, đồng thời cập nhật bổ sung các lượt tương tác vào nhật ký AI của TV1 (Hoàng Phương Nhi).

**Phản hồi đầy đủ:**

- **Tạo script tự động (`apply_review_fixes.py`):** Thiết kế script idempotent chạy tại thư mục gốc repo để tạo `src/ablation_marital.py`, `.gitattributes`, chạy ablation `S7`, vá `README.md` cùng 4 báo cáo với số liệu sinh trực tiếp từ CSV, chạy lại `tools/build_final_report.py`, gỡ `src/__pycache__` khỏi Git và cập nhật `ai_log/AI_log_HoangPhuongNhi.md`.
- **Ghi chú trung thực:** Các mục AI-010 → AI-012 được ghi nhận theo ngày `07/12/2026` (không có mốc giờ chi tiết trong lịch sử hội thoại); công cụ sử dụng là Claude (`claude.ai`, Claude Sonnet 5.5), phân biệt với DeepSeek ở các mục AI-001 → AI-009.
