# -*- coding: utf-8 -*-
"""Hình bổ sung cho báo cáo EDA và báo cáo mô hình (TV1).

Toàn bộ hình: tiêu đề tiếng Việt, có nhãn trục, chú giải, ``dpi=300``.
Đường dẫn đích do hàm gọi quyết định (mặc định ``results/figures`` cho EDA và
``results/ml/figures`` cho hình mô hình).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams["axes.unicode_minus"] = False


def _setup_font() -> None:
    """Chọn font hỗ trợ tiếng Việt nếu có."""
    import matplotlib.font_manager as fm

    available = {f.name for f in fm.fontManager.ttflist}
    for font in ["Noto Sans", "Arial Unicode MS", "DejaVu Sans"]:
        if font in available:
            matplotlib.rcParams["font.family"] = font
            break


_setup_font()

TARGET_PALETTE = {"No": "#4C72B0", "Yes": "#C44E52"}


def _save(fig: plt.Figure, out_dir: Path, filename: str) -> Path:
    """Lưu hình PNG dpi=300 và hiển thị inline nếu đang chạy trong notebook."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    try:  # hiển thị inline khi chạy trong Jupyter
        from IPython.display import display

        display(fig)
    except Exception:  # pragma: no cover - môi trường không có IPython
        pass
    plt.close(fig)
    print(f"  [Hình] {path}")
    return path


# ---------------------------------------------------------------------------
# C1. Heatmap Cramér's V
# ---------------------------------------------------------------------------

def plot_cramers_v_heatmap(
    matrix: pd.DataFrame,
    out_dir: Path,
    filename: str = "14_cramers_v_heatmap.png",
) -> Path:
    """Heatmap Cramér's V giữa mọi cặp biến (Feature–Feature và Feature–Target)."""
    n = len(matrix.columns)
    fig, ax = plt.subplots(figsize=(max(8, 0.75 * n + 3), max(6, 0.6 * n + 2)))
    data = matrix.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(data)
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad("#e8e8e8")
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=1)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(matrix.index, fontsize=8)
    ax.set_title("Cramér's V — liên hệ giữa các biến (Feature–Feature và Feature–Target)")

    for i in range(n):
        for j in range(n):
            value = data[i, j]
            if np.isnan(value):
                continue
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if value > 0.55 else "black")

    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
    cbar.set_label("Cramér's V (0 = độc lập, 1 = liên hệ hoàn hảo)")
    fig.tight_layout()
    return _save(fig, out_dir, filename)


# ---------------------------------------------------------------------------
# C2. Treatment vs Depression
# ---------------------------------------------------------------------------

def plot_treatment_vs_depression(
    crosstab: pd.DataFrame,
    summary: dict,
    out_dir: Path,
    filename: str = "15_treatment_vs_depression.png",
) -> Path:
    """Cột nhóm (số đếm) + cột chồng 100% cho ``Treatment`` vs ``Depression``."""
    counts = pd.DataFrame({
        "No": crosstab["No_count"].to_numpy(),
        "Yes": crosstab["Yes_count"].to_numpy(),
    }, index=crosstab.index)
    pct = counts.div(counts.sum(axis=1), axis=0).mul(100)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    x = np.arange(len(counts))
    width = 0.38
    axes[0].bar(x - width / 2, counts["No"], width, label="Depression = No",
                color=TARGET_PALETTE["No"])
    axes[0].bar(x + width / 2, counts["Yes"], width, label="Depression = Yes",
                color=TARGET_PALETTE["Yes"])
    for i in range(len(counts)):
        axes[0].annotate(f"{counts['No'].iloc[i]}", (x[i] - width / 2, counts["No"].iloc[i]),
                         ha="center", va="bottom", fontsize=9)
        axes[0].annotate(f"{counts['Yes'].iloc[i]}", (x[i] + width / 2, counts["Yes"].iloc[i]),
                         ha="center", va="bottom", fontsize=9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"Treatment = {v}" for v in counts.index])
    axes[0].set_xlabel("Did you seek any specialist for a treatment?")
    axes[0].set_ylabel("Số lượng sinh viên")
    axes[0].set_title("Số đếm: Treatment × Depression")
    axes[0].legend()

    bottom = np.zeros(len(counts))
    for label, color in (("No", TARGET_PALETTE["No"]), ("Yes", TARGET_PALETTE["Yes"])):
        axes[1].bar(x, pct[label], bottom=bottom, label=f"Depression = {label}", color=color)
        for i in range(len(counts)):
            if pct[label].iloc[i] > 0:
                axes[1].annotate(f"{pct[label].iloc[i]:.1f}%",
                                 (x[i], bottom[i] + pct[label].iloc[i] / 2),
                                 ha="center", va="center", fontsize=9,
                                 color="white", fontweight="bold")
        bottom += pct[label].to_numpy()
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"Treatment = {v}" for v in counts.index])
    axes[1].set_ylim(0, 100)
    axes[1].set_xlabel("Did you seek any specialist for a treatment?")
    axes[1].set_ylabel("Tỷ lệ %")
    axes[1].set_title("Tỷ lệ % Depression theo Treatment (100%)")
    axes[1].legend(loc="lower right")

    fig.suptitle(
        f"Treatment là proxy mạnh của nhãn: {summary['n_yes_given_treated']}/"
        f"{summary['n_treated']} người điều trị đều có Depression "
        f"(Fisher p = {summary['fisher_p']:.4f}, Cramér's V = {summary['cramers_v']:.2f})",
        fontsize=10, y=1.02,
    )
    fig.tight_layout()
    return _save(fig, out_dir, filename)


# ---------------------------------------------------------------------------
# C3. Course long tail + min_frequency=5
# ---------------------------------------------------------------------------

def plot_course_long_tail(
    course_series: pd.Series,
    out_dir: Path,
    min_frequency: int = 5,
    filename: str = "16_course_long_tail.png",
) -> Path:
    """Hai biểu đồ: phân bố đuôi dài và so sánh số cột one-hot trước/sau gộp."""
    vc = course_series.value_counts()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # (a) Đuôi dài: mỗi ngành là một điểm
    ranks = np.arange(1, len(vc) + 1)
    axes[0].plot(ranks, vc.to_numpy(), marker="o", markersize=3.5, color="#4C72B0")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Hạng ngành (theo số sinh viên, giảm dần)")
    axes[0].set_ylabel("Số sinh viên (thang log)")
    axes[0].set_title(f"Phân bố đuôi dài của Course ({len(vc)} ngành phân biệt)")
    axes[0].axhline(min_frequency, color="#C44E52", linestyle="--", linewidth=1.2,
                    label=f"min_frequency = {min_frequency}")
    n_single = int((vc == 1).sum())
    axes[0].annotate(f"{n_single} ngành chỉ có 1 mẫu\n({100 * n_single / len(vc):.0f}% số ngành, "
                     f"{100 * n_single / vc.sum():.1f}% số sinh viên)",
                     xy=(len(vc) * 0.55, 1), fontsize=9, ha="left", va="bottom",
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999"))
    axes[0].legend()

    # (b) Số cột one-hot trước/sau gộp
    n_before = len(vc)
    frequent = vc[vc >= min_frequency].index
    n_after = len(frequent) + 1  # +1 cho nhóm "infrequent_sklearn"
    bars = axes[1].bar(["One-hot đầy đủ", f"min_frequency={min_frequency}"],
                       [n_before, n_after], color=["#C44E52", "#55A868"])
    for b, v in zip(bars, [n_before, n_after]):
        axes[1].annotate(f"{v} cột", (b.get_x() + b.get_width() / 2, v),
                         ha="center", va="bottom", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Số cột sau one-hot")
    axes[1].set_title("Giảm số chiều của Course (n = 101 quan sát)")
    axes[1].set_ylim(0, n_before * 1.2)
    axes[1].annotate(
        f"Giảm {n_before - n_after} cột\n({100 * (n_before - n_after) / n_before:.0f}%)",
        xy=(1, n_after), xytext=(1, n_after + (n_before - n_after) * 0.5),
        ha="center", fontsize=10, color="#333",
    )

    fig.suptitle("Course: đuôi dài và tác động lên số chiều one-hot", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save(fig, out_dir, filename)


# ---------------------------------------------------------------------------
# C4. Marital = Yes breakdown (16 ca)
# ---------------------------------------------------------------------------

def plot_marital_yes_breakdown(
    df: pd.DataFrame,
    target: str,
    marital_col: str = "Marital status",
    out_dir: Path = Path("results/figures"),
    filename: str = "17_marital_yes_breakdown.png",
) -> Path:
    """Phân rã 16 ca ``Marital = Yes`` theo tuổi, năm học và giới tính."""
    sub = df[df[marital_col].eq("Yes")]
    n_sub = len(sub)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # (a) Tuổi
    age_counts = sub["Age"].value_counts().sort_index()
    axes[0].bar(age_counts.index.astype(int).astype(str), age_counts.to_numpy(), color="#8172B3")
    for i, v in enumerate(age_counts.to_numpy()):
        axes[0].annotate(str(v), (i, v), ha="center", va="bottom", fontsize=9)
    axes[0].set_xlabel("Tuổi")
    axes[0].set_ylabel("Số ca")
    axes[0].set_title(f"Marital = Yes theo tuổi (n = {n_sub})")
    axes[0].annotate(
        f"Trải toàn dải {int(sub['Age'].min())}–{int(sub['Age'].max())} tuổi\n"
        "→ KHÔNG phải chỉ sinh viên lớn tuổi",
        xy=(0.02, 0.82), xycoords="axes fraction", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff8e1", ec="#c9a227"),
    )

    # (b) Năm học
    year_order = ["year 1", "year 2", "year 3", "year 4"]
    yc = sub["Your current year of Study"].value_counts().reindex(year_order).fillna(0)
    axes[1].bar(year_order, yc.to_numpy(), color="#64B5CD")
    for i, v in enumerate(yc.to_numpy()):
        axes[1].annotate(f"{int(v)}", (i, v), ha="center", va="bottom", fontsize=9)
    axes[1].set_xlabel("Năm học")
    axes[1].set_ylabel("Số ca")
    axes[1].set_title("Marital = Yes theo năm học")

    # (c) Giới tính
    gc = sub["Choose your gender"].value_counts().reindex(["Female", "Male"]).fillna(0)
    bars = axes[2].bar(["Female", "Male"], gc.to_numpy(), color=["#C44E52", "#4C72B0"])
    for b, v in zip(bars, gc.to_numpy()):
        axes[2].annotate(f"{int(v)} ({100 * v / n_sub:.0f}%)",
                         (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=9)
    axes[2].set_xlabel("Giới tính")
    axes[2].set_ylabel("Số ca")
    axes[2].set_title("Marital = Yes theo giới tính")
    axes[2].set_ylim(0, max(gc.max() * 1.25, 1))

    all_yes = bool((sub[target] == "Yes").all())
    fig.suptitle(
        f"16 ca Marital = Yes phân bố rải rác theo tuổi/năm học/giới tính — "
        f"{'toàn bộ' if all_yes else 'không toàn bộ'} có nhãn Depression = Yes",
        fontsize=10.5, y=1.03,
    )
    fig.tight_layout()
    return _save(fig, out_dir, filename)


# ---------------------------------------------------------------------------
# C5a. Decision tree
# ---------------------------------------------------------------------------

def plot_decision_tree(
    fitted_pipeline,
    out_dir: Path,
    filename: str = "10_decision_tree.png",
    max_depth: int | None = 3,
) -> Path:
    """Vẽ cây quyết định của pipeline đã fit (minh họa khả năng diễn giải)."""
    from sklearn.tree import plot_tree

    prep = fitted_pipeline.named_steps["prep"]
    clf = fitted_pipeline.named_steps["clf"]
    feature_names = list(prep.get_feature_names_out())

    fig, ax = plt.subplots(figsize=(20, 9))
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=["No", "Yes"],
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
        max_depth=max_depth,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Cây quyết định (DecisionTree, max_depth=3) — minh họa khả năng diễn giải")
    fig.tight_layout()
    return _save(fig, out_dir, filename)


# ---------------------------------------------------------------------------
# C5b. Precision / Recall / F1 theo ngưỡng
# ---------------------------------------------------------------------------

def threshold_metrics_table(
    y_true: np.ndarray,
    scores: np.ndarray,
    thresholds: np.ndarray,
    beta_f2: float = 2.0,
) -> pd.DataFrame:
    """Bảng Precision/Recall/F1/F2 theo từng ngưỡng."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    rows = []
    for t in thresholds:
        pred = (scores >= t).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        b2 = beta_f2 ** 2
        f2 = ((1 + b2) * precision * recall / (b2 * precision + recall)
              if (b2 * precision + recall) else 0.0)
        rows.append({
            "threshold": round(float(t), 3),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall,
            "f1": f1, "f2": f2,
        })
    return pd.DataFrame(rows)


def plot_threshold_curves(
    curves: dict[str, pd.DataFrame],
    out_dir: Path,
    filename: str = "11_threshold_curves.png",
    chosen_thresholds: dict[str, float] | None = None,
) -> Path:
    """Vẽ Precision/Recall/F1/F2 theo ngưỡng cho từng mô hình."""
    n_models = len(curves)
    fig, axes = plt.subplots(1, n_models, figsize=(6.2 * n_models, 4.8), squeeze=False)

    for ax, (model, table) in zip(axes[0], curves.items()):
        ax.plot(table["threshold"], table["precision"], label="Precision (Yes)",
                color="#4C72B0", linewidth=1.6)
        ax.plot(table["threshold"], table["recall"], label="Recall (Yes)",
                color="#C44E52", linewidth=1.6)
        ax.plot(table["threshold"], table["f1"], label="F1 (Yes)",
                color="#55A868", linewidth=1.6, linestyle="--")
        ax.plot(table["threshold"], table["f2"], label="F2 (Yes)",
                color="#8172B3", linewidth=1.6, linestyle=":")
        ax.axvline(0.5, color="#999", linestyle=":", linewidth=1.0)
        ax.annotate("0.5 (mặc định)", xy=(0.5, 1.02), fontsize=8, ha="center", color="#666")
        if chosen_thresholds and model in chosen_thresholds:
            t = chosen_thresholds[model]
            ax.axvline(t, color="#000", linestyle="-.", linewidth=1.2)
            ax.annotate(f"ngưỡng tối ưu F2 = {t:.2f}", xy=(t, 0.05), fontsize=8,
                        rotation=90, ha="right", va="bottom")
        ax.set_xlabel("Ngưỡng xác suất")
        ax.set_ylabel("Giá trị metric")
        ax.set_title(f"{model}")
        ax.set_ylim(-0.02, 1.08)
        ax.set_xlim(0, 1)
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3)

    fig.suptitle("Đánh đổi Precision–Recall theo ngưỡng quyết định (OOF, E0)", fontsize=11.5)
    fig.tight_layout()
    return _save(fig, out_dir, filename)
