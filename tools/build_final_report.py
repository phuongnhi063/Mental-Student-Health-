"""Ghép 4 báo cáo trong report/ thành report/final_report.md.

Cách làm: tách mỗi tệp thành các khối theo tiêu đề cấp 2 (bỏ qua nội dung trong code
fence), hạ cấp tiêu đề một bậc rồi ghép theo mạch yêu cầu của báo cáo tổng hợp.

Chạy: python tools/build_final_report.py
"""

from __future__ import annotations

import re
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parent.parent / "report"
SRC_FILES = {
    "lit": REPORT_DIR / "literature_review_methodology.md",
    "theory": REPORT_DIR / "theory_and_experimental_design.md",
    "eda": REPORT_DIR / "EDA.md",
    "res": REPORT_DIR / "experimental_results.md",
}


def split_h2(text: str) -> list[tuple[str, str]]:
    """Tách theo tiêu đề cấp 2 (bỏ qua '## ' nằm trong code fence)."""
    blocks: list[tuple[str, list[str]]] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        if not in_fence and line.startswith("## "):
            blocks.append((line[3:].strip(), []))
            continue
        if blocks:
            blocks[-1][1].append(line)
    return [(h, "\n".join(b).strip()) for h, b in blocks]


def demote(text: str, levels: int = 1) -> str:
    """Hạ cấp các tiêu đề Markdown ngoài code fence."""
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if not in_fence and re.match(r"^#{1,6} ", line):
            line = "#" * levels + line
        out.append(line)
    return "\n".join(out)


def pick(src: str, headings: list[str], provenance: str | None = None) -> str:
    """Lấy các khối theo tiêu đề (khớp tiền tố), kèm dòng ghi nguồn."""
    blocks = split_h2(SRC_FILES[src].read_text(encoding="utf-8"))
    chosen: list[str] = []
    for wanted in headings:
        matches = [b for h, b in blocks if h.startswith(wanted)]
        if not matches:
            raise KeyError(f"Không tìm thấy khối '{wanted}' trong {src}")
        chosen.append(matches[0])
    body = "\n\n".join(chosen)
    if provenance:
        body = f"> *Nguồn: `{provenance}` — số mục được giữ nguyên như tệp gốc để bảo toàn tham chiếu chéo.*\n\n{body}"
    return body


def pick_except(src: str, exclude_prefixes: list[str], provenance: str | None = None) -> str:
    """Lấy mọi khối trừ các khối có tiêu đề thuộc danh sách loại trừ."""
    blocks = split_h2(SRC_FILES[src].read_text(encoding="utf-8"))
    chosen = [b for h, b in blocks if not any(h.startswith(e) for e in exclude_prefixes)]
    body = "\n\n".join(chosen)
    if provenance:
        body = f"> *Nguồn: `{provenance}` — số mục được giữ nguyên như tệp gốc.*\n\n{body}"
    return body


COVER = """\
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
"""

PART1 = """\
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
"""

PART2 = """\
## Phần 2 — Tổng quan tài liệu

Phần này tổng hợp các công trình liên quan, xác định khoảng trống nghiên cứu, so sánh các nhóm
thuật toán và trình bày cơ sở lý thuyết của những mô hình được lựa chọn.
"""

PART3 = """\
## Phần 3 — Dữ liệu & Phân tích khám phá (EDA)

Phần này mô tả quy trình làm sạch dữ liệu (chỉ chuẩn hóa định dạng, **không** điền giá trị thiếu,
**không** gộp nhóm tùy tiện) và ba nhóm phân tích khám phá: phân bố đơn biến, mối liên hệ với biến
mục tiêu, và khảo sát triệu chứng đồng diễn. Nguyên tắc diễn giải đã nêu ở §1.4 vẫn áp dụng.
"""

PART4 = """\
## Phần 4 — Phương pháp & Thiết kế thực nghiệm

Phần này trình bày lý do lựa chọn mô hình, kiến trúc pipeline chống rò rỉ dữ liệu, cơ sở lý thuyết
của từng thuật toán và hệ thống **10 kịch bản thực nghiệm** (E0–E2, S1a–S1b, S2–S6).
"""

PART5 = """\
## Phần 5 — Kết quả thực nghiệm & Phân tích sai số

Toàn bộ số liệu dưới đây được lấy trực tiếp từ file CSV do `src/train.py` sinh ra trong
`results/ml/tables/`; không có giá trị nào được điền tay hoặc ước lượng lại.
"""

PART6 = """\
## Phần 6 — Thảo luận RQ1–RQ4, Hạn chế & Tái lập
"""

PART7 = """\
## Phần 7 — Tài liệu tham khảo

\\[1\\] Geasela, Y. M., Bernanda, D. Y., Andry, J. F., Jusuf, C. K., Winata, S., Lydia, & Everlin, S. (2024). *Analysis of Student Mental Health Dataset Using Mining Techniques*. Journal of Computer Science, 20(1), 121–128. https://thescipub.com/abstract/jcssp.2024.121.128

\\[2\\] Dodake, S., & Sudake, J. (2025). *Machine Learning-Based Analysis of Student Mental Health: From Clustering Profiles to Depression Risk Prediction*. International Journal of Engineering Development and Research, 13(4), 453–455. https://rjwave.org/ijedr/papers/IJEDR2504183.pdf

\\[3\\] Hasan, F., Khatun, R., Salman, M., Sayed, M. A., Chandra, A., Islam, M. S., & Kabir, M. P. (2024). *Predicting Student Mental Health Using Machine Learning Approaches*. Journal of Electrical Systems, 20(3), 9037–9046. https://journal.esrgroups.org/jes/article/download/8369/5634/15230

\\[4\\] Kakkerla, P. (2025). *Predicting Mental Health Issues in College Students Using Machine Learning* \\[Preprint, chưa bình duyệt\\]. Preprints.org. https://doi.org/10.20944/preprints202512.0023.v1

\\[5\\] Drira, M., Ben Hassine, S., Zhang, M., & Smith, S. (2024). *Machine Learning Methods in Student Mental Health Research: An Ethics-Centered Systematic Literature Review*. Applied Sciences, 14(24), 11738. https://doi.org/10.3390/app142411738

\\[6\\] Shariful07. (2020). *Student Mental Health* \\[Data set\\]. Kaggle. https://www.kaggle.com/datasets/shariful07/student-mental-health

\\[7\\] Pedregosa, F. và cs. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

\\[8\\] scikit-learn. Tài liệu *LogisticRegression*, *SVC*, *OneHotEncoder*, *OrdinalEncoder*, *SimpleImputer* và *Pipeline*: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html ; https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC ; https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html ; https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OrdinalEncoder.html

\\[9\\] Nhóm nghiên cứu. `report/EDA.md`, `report/literature_review_methodology.md`, `report/theory_and_experimental_design.md`, `report/experimental_results.md`, `notebooks/03_pipeline_leakage_check.ipynb`, `notebooks/06_statistical_analysis.ipynb`.
"""


def main() -> None:
    parts: list[str] = [COVER, PART1]

    # §1.4 Nguyên tắc diễn giải (từ tài liệu tổng quan, đổi số mục "0." -> "1.4")
    principles = demote(
        pick("lit", ["0. Nguyên tắc diễn giải"], provenance="report/literature_review_methodology.md §0")
    )
    parts.append(
        principles.replace("### 0. Nguyên tắc diễn giải", "### 1.4. Nguyên tắc diễn giải", 1)
    )

    # Phần 2
    parts.append(PART2)
    parts.append(demote(pick(
        "lit",
        ["1. Tổng quan", "2. So sánh", "3. Cơ sở lý thuyết"],
        provenance="report/literature_review_methodology.md",
    )))

    # Phần 3 — EDA (bỏ §0 vì đã trình bày ở §1.4)
    parts.append(PART3)
    parts.append(demote(pick_except(
        "eda",
        ["0. Nguyên tắc diễn giải"],
        provenance="report/EDA.md",
    )))

    # Phần 4 — thiết kế (tài liệu phương pháp §4) + lý thuyết & thiết kế chi tiết
    parts.append(PART4)
    parts.append(demote(pick(
        "lit",
        ["4. Thiết kế thực nghiệm"],
        provenance="report/literature_review_methodology.md §4",
    )))
    parts.append(demote(pick_except(
        "theory",
        [],
        provenance="report/theory_and_experimental_design.md",
    )))

    # Phần 5
    parts.append(PART5)
    parts.append(demote(pick(
        "res",
        [
            "2. Dữ liệu và Tiền xử lý",
            "3. Thiết kế Thực nghiệm",
            "4. Giải thích Mô hình",
            "5. Kết quả Chính E0",
            "6. Nested CV",
            "7. Độ dao động",
            "8. Phân tích Phụ",
            "9. Phân tích Sai số",
            "13. Phụ lục",
            "14. Thống kê bổ sung",
        ],
        provenance="report/experimental_results.md",
    )))

    # Phần 6
    parts.append(PART6)
    parts.append(demote(pick(
        "res",
        [
            "10. Thảo luận theo Câu hỏi Nghiên cứu",
            "11. Hạn chế và Hướng Phát triển",
            "12. Tái lập",
        ],
        provenance="report/experimental_results.md",
    )))

    # Phần 7
    parts.append(PART7)

    body = "\n\n".join(p.strip() for p in parts if p.strip())
    body = re.sub(r"\n{4,}", "\n\n\n", body)
    out = REPORT_DIR / "final_report.md"
    out.write_text(body + "\n", encoding="utf-8")
    print(f"Written {out} ({len(body)} chars, {body.count(chr(10)) + 1} lines)")


if __name__ == "__main__":
    main()
