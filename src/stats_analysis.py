# -*- coding: utf-8 -*-
"""Thống kê mô tả và kiểm định cho bộ Student Mental Health (TV1).

Module cung cấp các bảng/hình bổ sung mà ``notebooks/02_eda.ipynb`` chưa có:

- ``table1_baseline_characteristics``: bảng "Table 1" chuẩn bài báo khoa học
  (Mean ± SD, Median [IQR] cho ``Age``; n (%) cho biến phân loại), tách theo
  hai nhóm nhãn.
- ``assess_association``: chọn kiểm định phù hợp với cỡ mẫu nhỏ — Fisher's
  exact (2×2), Monte Carlo permutation của χ² (bảng r×c, thay cho
  Fisher–Freeman–Halton), kèm Cramér's V và chẩn đoán giả định χ².
- ``age_normality_and_test``: Shapiro–Wilk + Mann–Whitney U cho ``Age``.
- ``treatment_vs_depression``: bảng chéo chứng minh định lượng nguy cơ rò rỉ
  của ``Did you seek any specialist for a treatment?``.
- ``cramers_v_matrix``: ma trận liên hệ Feature–Feature và Feature–Target.
- ``near_duplicate_groups``: các nhóm dòng trùng vector feature (đo trần hiệu
  năng của dữ liệu).
- ``course_normalization_log``: log giải trình cho từ điển chuẩn hóa ``Course``.

Nguyên tắc: mọi giá trị p chỉ dùng để **mô tả mức độ tương thích với giả thuyết
độc lập trong mẫu**, không dùng để khẳng định quan hệ nhân quả.

Module ưu tiên SciPy; nếu SciPy không khả dụng trên máy chạy, tự động dùng
cài đặt nội bộ (hypergeometric exact, χ² survival function, normal approximation
cho Mann–Whitney) và ghi rõ phương pháp trong cột ``note``.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# SciPy tùy chọn
# ---------------------------------------------------------------------------
try:  # pragma: no cover - phụ thuộc môi trường
    from scipy import stats as _sp_stats

    HAS_SCIPY = True
except Exception:  # pragma: no cover
    _sp_stats = None
    HAS_SCIPY = False


# ---------------------------------------------------------------------------
# Hàm toán học dự phòng khi không có SciPy
# ---------------------------------------------------------------------------

def _reg_lower_gamma(a: float, x: float) -> float:
    """Hàm gamma bất toàn chuẩn hóa P(a, x) (Numerical Recipes)."""
    if x < 0 or a <= 0:
        raise ValueError("Tham số gamma không hợp lệ")
    if x == 0:
        return 0.0
    if x < a + 1.0:
        ap, total, delta = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1.0
            delta *= x / ap
            total += delta
            if abs(delta) < abs(total) * 1e-15:
                break
        return total * math.exp(-x + a * math.log(x) - math.lgamma(a))
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return 1.0 - math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_sf(stat: float, dof: int) -> float:
    """P(X >= stat) cho phân bố χ² với ``dof`` bậc tự do."""
    if HAS_SCIPY:
        return float(_sp_stats.chi2.sf(stat, dof))
    return float(max(0.0, min(1.0, 1.0 - _reg_lower_gamma(dof / 2.0, stat / 2.0))))


def _hypergeom_pmf(k: int, N: int, K: int, n: int) -> float:
    """P(X = k) cho phân bố siêu bội."""
    lo = max(0, n - (N - K))
    hi = min(n, K)
    if k < lo or k > hi:
        return 0.0
    return math.comb(K, k) * math.comb(N - K, n - k) / math.comb(N, n)


def fisher_exact_2x2(table: Sequence[Sequence[int]]) -> float:
    """Fisher's exact test hai phía cho bảng 2×2 (chính xác, không cần SciPy)."""
    a, b = int(table[0][0]), int(table[0][1])
    c, d = int(table[1][0]), int(table[1][1])
    N = a + b + c + d
    row1, col1 = a + b, a + c
    p_obs = _hypergeom_pmf(a, N, row1, col1)
    lo = max(0, col1 - (N - row1))
    hi = min(col1, row1)
    p_value = sum(
        p for p in (_hypergeom_pmf(k, N, row1, col1) for k in range(lo, hi + 1))
        if p <= p_obs * (1.0 + 1e-7)
    )
    return float(min(1.0, p_value))


def chi_square_stat(observed: np.ndarray) -> tuple[float, int, np.ndarray]:
    """Trả về (χ², dof, expected counts) cho bảng đếm."""
    obs = np.asarray(observed, dtype=float)
    n = obs.sum()
    expected = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / n
    stat = float(((obs - expected) ** 2 / expected).sum())
    dof = int((obs.shape[0] - 1) * (obs.shape[1] - 1))
    return stat, dof, expected


def chi_square_monte_carlo(
    observed: np.ndarray,
    n_perm: int = 10_000,
    random_state: int = 42,
) -> float:
    """p-value Monte Carlo cho χ² của bảng r×c (thay Fisher–Freeman–Halton).

    Hoán vị nhãn hàng của từng quan sát (giữ nguyên biên cột), rồi tính lại χ².
    Đây là kiểm định xấp xỉ chính xác, phù hợp khi cỡ mẫu nhỏ khiến giả định
    phân bố tiệm cận của χ² bị vi phạm.
    """
    obs = np.asarray(observed, dtype=float)
    stat_obs, _, _ = chi_square_stat(obs)
    rng = np.random.default_rng(random_state)
    rows, cols = obs.shape

    row_labels = np.repeat(np.arange(rows), obs.sum(axis=1).astype(int))
    col_labels = np.concatenate(
        [np.repeat(np.arange(cols), obs[r].astype(int)) for r in range(rows)]
    )

    count = 0
    for _ in range(n_perm):
        perm_rows = rng.permutation(row_labels)
        table = np.zeros((rows, cols), dtype=float)
        np.add.at(table, (perm_rows, col_labels), 1.0)
        stat_perm, _, _ = chi_square_stat(table)
        if stat_perm >= stat_obs - 1e-12:
            count += 1
    return float((count + 1) / (n_perm + 1))


def cramers_v(observed: np.ndarray, bias_correct: bool = False) -> float:
    """Cramér's V cho bảng đếm r×c."""
    obs = np.asarray(observed, dtype=float)
    n = obs.sum()
    if n == 0 or min(obs.shape) < 2:
        return float("nan")
    stat, _, _ = chi_square_stat(obs)
    phi2 = stat / n
    r, k = obs.shape
    if bias_correct:
        phi2 = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
        r = r - (r - 1) ** 2 / (n - 1)
        k = k - (k - 1) ** 2 / (n - 1)
        denom = min(r - 1, k - 1)
        return float(math.sqrt(phi2 / denom)) if denom > 0 else float("nan")
    return float(math.sqrt(phi2 / (min(obs.shape) - 1)))


def mannwhitney_u(x: np.ndarray, y: np.ndarray) -> dict:
    """Mann–Whitney U hai phía (SciPy nếu có, ngược lại xấp xỉ chuẩn)."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    y = np.asarray(pd.Series(y).dropna(), dtype=float)
    if HAS_SCIPY:
        res = _sp_stats.mannwhitneyu(x, y, alternative="two-sided")
        return {"U": float(res.statistic), "p_value": float(res.pvalue), "method": "scipy"}
    pooled = np.concatenate([x, y])
    ranks = pd.Series(pooled).rank().to_numpy()
    n1, n2 = len(x), len(y)
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2
    u = min(u1, n1 * n2 - u1)
    mu = n1 * n2 / 2
    _, counts = np.unique(pooled, return_counts=True)
    tie_term = (counts ** 3 - counts).sum() / (n1 + n2)
    sigma = math.sqrt(n1 * n2 / 12 * ((n1 + n2 + 1) - tie_term))
    if sigma == 0:
        return {"U": float(u), "p_value": float("nan"), "method": "normal-approx"}
    z = (abs(u - mu) - 0.5) / sigma
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return {"U": float(u), "p_value": float(min(1.0, p)), "method": "normal-approx"}


def normality_summary(values: np.ndarray) -> dict:
    """Shapiro–Wilk nếu có SciPy; ngược lại dùng Jarque–Bera (χ², 2 dof)."""
    v = np.asarray(pd.Series(values).dropna(), dtype=float)
    if len(v) < 3:
        return {"test": "n/a", "statistic": float("nan"), "p_value": float("nan")}
    if HAS_SCIPY:
        res = _sp_stats.shapiro(v)
        return {"test": "Shapiro-Wilk", "statistic": float(res.statistic), "p_value": float(res.pvalue)}
    n = len(v)
    mean, sd = v.mean(), v.std(ddof=1)
    if sd == 0:
        return {"test": "Jarque-Bera", "statistic": 0.0, "p_value": 1.0}
    skew = float(((v - mean) ** 3).mean() / sd**3)
    kurt = float(((v - mean) ** 4).mean() / sd**4 - 3.0)
    jb = n / 6 * (skew**2 + kurt**2 / 4)
    return {"test": "Jarque-Bera", "statistic": float(jb), "p_value": chi2_sf(jb, 2)}


# ---------------------------------------------------------------------------
# Table 1 — Baseline characteristics by Depression status
# ---------------------------------------------------------------------------

def table1_baseline_characteristics(
    df: pd.DataFrame,
    target: str,
    categorical_columns: Iterable[str],
    numeric_columns: Iterable[str] = ("Age",),
    order_map: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Bảng "Table 1" chuẩn bài báo: Mean ± SD / Median [IQR] / n (%).

    Args:
        df: DataFrame đã làm sạch (chứa cả nhãn).
        target: Tên cột nhãn nhị phân dạng chuỗi ``Yes``/``No``.
        categorical_columns: Các cột phân loại cần mô tả.
        numeric_columns: Các cột số cần mô tả (mặc định ``Age``).
        order_map: Thứ tự hiển thị cho từng cột phân loại.

    Returns:
        DataFrame với các cột: ``variable``, ``level``, ``overall``,
        ``no_group``, ``yes_group``, ``p_value``, ``test``.
    """
    order_map = order_map or {}
    no_mask = df[target].eq("No")
    yes_mask = df[target].eq("Yes")
    n_all, n_no, n_yes = len(df), int(no_mask.sum()), int(yes_mask.sum())

    rows: list[dict] = []

    for col in numeric_columns:
        s_all, s_no, s_yes = df[col], df.loc[no_mask, col], df.loc[yes_mask, col]
        mw = mannwhitney_u(s_no, s_yes)
        rows.append({
            "variable": col,
            "level": "Mean ± SD",
            "overall": f"{s_all.mean():.2f} ± {s_all.std(ddof=1):.2f}",
            "no_group": f"{s_no.mean():.2f} ± {s_no.std(ddof=1):.2f}",
            "yes_group": f"{s_yes.mean():.2f} ± {s_yes.std(ddof=1):.2f}",
            "p_value": mw["p_value"],
            "test": "Mann-Whitney U",
        })
        q1a, q3a = s_all.quantile([0.25, 0.75])
        q1n, q3n = s_no.quantile([0.25, 0.75])
        q1y, q3y = s_yes.quantile([0.25, 0.75])
        rows.append({
            "variable": col,
            "level": "Median [IQR]",
            "overall": f"{s_all.median():.1f} [{q1a:.1f}–{q3a:.1f}]",
            "no_group": f"{s_no.median():.1f} [{q1n:.1f}–{q3n:.1f}]",
            "yes_group": f"{s_yes.median():.1f} [{q1y:.1f}–{q3y:.1f}]",
            "p_value": float("nan"),
            "test": "",
        })

    for col in categorical_columns:
        levels = order_map.get(col) or sorted(df[col].dropna().unique())
        levels = [lv for lv in levels if (df[col] == lv).any()]
        ct = pd.crosstab(df[col], df[target]).reindex(index=levels, columns=["No", "Yes"]).fillna(0)
        p_value, test_name = _categorical_test(ct)
        for i, lv in enumerate(levels):
            n_o, n_n, n_y = int(ct.iloc[i].sum()), int(ct.loc[lv, "No"]), int(ct.loc[lv, "Yes"])
            rows.append({
                "variable": col if i == 0 else "",
                "level": str(lv),
                "overall": f"{n_o} ({100 * n_o / n_all:.1f}%)",
                "no_group": f"{n_n} ({100 * n_n / n_no:.1f}%)",
                "yes_group": f"{n_y} ({100 * n_y / n_yes:.1f}%)",
                "p_value": p_value if i == 0 else float("nan"),
                "test": test_name if i == 0 else "",
            })

    out = pd.DataFrame(rows)
    out.attrs["n_all"] = n_all
    out.attrs["n_no"] = n_no
    out.attrs["n_yes"] = n_yes
    return out


def _categorical_test(ct: pd.DataFrame) -> tuple[float, str]:
    """Chọn kiểm định: Fisher exact (2×2) hoặc Monte Carlo χ² (r×c)."""
    table = ct.to_numpy()
    if table.shape == (2, 2):
        return fisher_exact_2x2(table), "Fisher exact"
    return chi_square_monte_carlo(table), "Monte Carlo χ² (10,000 hoán vị)"


# ---------------------------------------------------------------------------
# Association diagnostics
# ---------------------------------------------------------------------------

def assess_association(
    df: pd.DataFrame,
    target: str,
    columns: Iterable[str],
    n_perm: int = 10_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Chẩn đoán liên hệ giữa từng cột phân loại và nhãn.

    Báo cáo χ², dof, Cramér's V, số ô có expected < 5, expected nhỏ nhất,
    p-value của kiểm định phù hợp (Fisher cho 2×2, Monte Carlo cho r×c) và
    cờ vi phạm giả định.
    """
    rows = []
    for col in columns:
        ct = pd.crosstab(df[col], df[target])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        stat, dof, expected = chi_square_stat(ct.to_numpy())
        n_cells_lt5 = int((expected < 5).sum())
        min_expected = float(expected.min())
        v = cramers_v(ct.to_numpy())
        chi2_p = chi2_sf(stat, dof)
        if ct.shape == (2, 2):
            p_adj = fisher_exact_2x2(ct.to_numpy())
            test = "Fisher exact"
        else:
            p_adj = chi_square_monte_carlo(ct.to_numpy(), n_perm=n_perm, random_state=random_state)
            test = "Monte Carlo χ²"
        violated = n_cells_lt5 > 0 or min_expected < 1.0
        rows.append({
            "variable": col,
            "n_levels": int(ct.shape[0]),
            "chi2": stat,
            "dof": dof,
            "p_chi2": chi2_p,
            "cramers_v": v,
            "n_cells_expected_lt5": n_cells_lt5,
            "min_expected": min_expected,
            "chi2_assumption_violated": bool(violated),
            "test_used": test,
            "p_value": p_adj,
        })
    return pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)


def age_normality_and_test(df: pd.DataFrame, target: str, age_col: str = "Age") -> pd.DataFrame:
    """Shapiro–Wilk từng nhóm + Mann–Whitney U cho ``Age``."""
    no_vals = df.loc[df[target].eq("No"), age_col]
    yes_vals = df.loc[df[target].eq("Yes"), age_col]
    rows = []
    for name, vals in (("No", no_vals), ("Yes", yes_vals), ("Overall", df[age_col])):
        norm = normality_summary(vals)
        rows.append({
            "group": name,
            "n": int(vals.notna().sum()),
            "mean": vals.mean(),
            "sd": vals.std(ddof=1),
            "median": vals.median(),
            "q1": vals.quantile(0.25),
            "q3": vals.quantile(0.75),
            "normality_test": norm["test"],
            "normality_W_or_JB": norm["statistic"],
            "normality_p": norm["p_value"],
        })
    mw = mannwhitney_u(no_vals, yes_vals)
    for row in rows:
        row["mwu_U"] = mw["U"] if row["group"] == "Overall" else float("nan")
        row["mwu_p"] = mw["p_value"] if row["group"] == "Overall" else float("nan")
        row["mwu_method"] = mw["method"] if row["group"] == "Overall" else ""
    return pd.DataFrame(rows)


def treatment_vs_depression(
    df: pd.DataFrame,
    target: str,
    treatment_col: str = "Did you seek any specialist for a treatment?",
) -> pd.DataFrame:
    """Bảng chéo và thống kê liên hệ giữa ``Treatment`` và nhãn.

    Dùng để định lượng nguy cơ **rò rỉ khái niệm** khi đưa biến này vào mô hình.
    """
    ct = pd.crosstab(df[treatment_col], df[target]).reindex(
        index=["No", "Yes"], columns=["No", "Yes"]
    ).fillna(0).astype(int)
    row_pct = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0).mul(100)
    col_pct = ct.div(ct.sum(axis=0).replace(0, np.nan), axis=1).mul(100)

    p_fisher = fisher_exact_2x2(ct.to_numpy())
    stat, dof, expected = chi_square_stat(ct.to_numpy())

    treated = df[treatment_col].eq("Yes")
    p_yes_given_treated = df.loc[treated, target].eq("Yes").mean()
    p_yes_given_untreated = df.loc[~treated, target].eq("Yes").mean()
    rr = p_yes_given_treated / p_yes_given_untreated if p_yes_given_untreated else float("nan")

    summary = {
        "n_treated": int(treated.sum()),
        "n_yes_given_treated": int(((treated) & df[target].eq("Yes")).sum()),
        "p_depression_given_treated": float(p_yes_given_treated),
        "p_depression_given_untreated": float(p_yes_given_untreated),
        "risk_ratio": float(rr),
        "fisher_p": float(p_fisher),
        "chi2": float(stat),
        "cramers_v": cramers_v(ct.to_numpy()),
        "min_expected": float(expected.min()),
    }
    out = ct.copy()
    out.columns = [f"{c}_count" for c in ct.columns]
    for c in ["No", "Yes"]:
        out[f"{c}_row_pct"] = row_pct[c].round(1)
    out.attrs["summary"] = summary
    out.attrs["col_pct"] = col_pct.round(1)
    return out


def cramers_v_matrix(
    df: pd.DataFrame,
    columns: Iterable[str],
    bias_correct: bool = False,
) -> pd.DataFrame:
    """Ma trận Cramér's V giữa mọi cặp biến phân loại.

    Hữu ích để phát hiện confounding giữa các feature (ví dụ ``Marital status``
    tập trung ở một nhóm tuổi/năm học nhất định).
    """
    cols = [c for c in columns if c in df.columns]
    mat = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols, dtype=float)
    for a, b in combinations(cols, 2):
        ct = pd.crosstab(df[a], df[b])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            value = float("nan")
        else:
            value = cramers_v(ct.to_numpy(), bias_correct=bias_correct)
        mat.loc[a, b] = value
        mat.loc[b, a] = value
    return mat


def age_association_with_categorical(
    df: pd.DataFrame,
    target: str,
    columns: Iterable[str],
    age_col: str = "Age",
) -> pd.DataFrame:
    """Kiểm tra ``Age`` có khác biệt giữa các mức của biến phân loại hay không.

    Dùng Kruskal–Wallis (SciPy) hoặc xấp xỉ χ² trên hạng khi không có SciPy,
    nhằm phát hiện confounding giữa tuổi và các feature khác.
    """
    rows = []
    for col in columns:
        groups = [g[age_col].dropna().to_numpy() for _, g in df.groupby(col) if g[age_col].notna().any()]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) < 2:
            continue
        if HAS_SCIPY:
            res = _sp_stats.kruskal(*groups)
            stat, p = float(res.statistic), float(res.pvalue)
            method = "Kruskal-Wallis"
        else:
            pooled = np.concatenate(groups)
            ranks = pd.Series(pooled).rank().to_numpy()
            n = len(pooled)
            start = 0
            h = 0.0
            for g in groups:
                r = ranks[start:start + len(g)]
                h += len(g) * r.mean() ** 2
                start += len(g)
            h = 12.0 / (n * (n + 1)) * h - 3 * (n + 1)
            stat, p = float(h), chi2_sf(float(h), len(groups) - 1)
            method = "Kruskal-Wallis (xấp xỉ)"
        rows.append({
            "variable": col,
            "n_groups": len(groups),
            "statistic": stat,
            "p_value": p,
            "test": method,
        })
    return pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Near-duplicate feature vectors
# ---------------------------------------------------------------------------

def near_duplicate_groups(
    X: pd.DataFrame,
    y: pd.Series,
    target_name: str = "Depression",
) -> pd.DataFrame:
    """Liệt kê các nhóm dòng có **vector feature trùng hoàn toàn**.

    Nhãn mâu thuẫn trong cùng một vector feature đặt **trần hiệu năng** cho mọi
    mô hình: không mô hình nào có thể phân biệt hai dòng giống hệt nhau.
    """
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    keys = list(X.columns)
    grouped = X.groupby(keys, dropna=False)
    rows = []
    gid = 0
    for key, idx in grouped.groups.items():
        if len(idx) < 2:
            continue
        labels = y.loc[idx].tolist()
        rows.append({
            "group_id": gid,
            "row_indices": ", ".join(str(int(i)) for i in sorted(idx)),
            "n_rows": len(idx),
            "labels": ", ".join(f"{target_name}={v}" for v in labels),
            "label_conflict": len(set(labels)) > 1,
            **{c: (key[i] if isinstance(key, tuple) else key) for i, c in enumerate(keys)},
        })
        gid += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Course normalization log
# ---------------------------------------------------------------------------

def course_normalization_log(
    course_series: pd.Series,
    mapping: dict[str, str],
    reasons: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Sinh log giải trình cho từng giá trị ``Course`` bị đổi tên.

    Args:
        course_series: Cột Course (đã strip).
        mapping: Từ điển raw → canonical.
        reasons: Giải trình theo giá trị canonical.

    Returns:
        DataFrame: ``raw_value``, ``normalized_value``, ``count``, ``changed``,
        ``reason``. Sắp theo số lượng giảm dần.
    """
    reasons = reasons or {}
    vc = course_series.value_counts(dropna=False)
    rows = []
    for raw, count in vc.items():
        normalized = mapping.get(raw, raw) if isinstance(raw, str) else raw
        rows.append({
            "raw_value": raw,
            "normalized_value": normalized,
            "count": int(count),
            "changed": normalized != raw,
            "reason": reasons.get(normalized, "") if normalized != raw else "",
        })
    out = pd.DataFrame(rows).sort_values(["changed", "count"], ascending=[False, False]).reset_index(drop=True)
    return out


def course_long_tail_summary(course_series: pd.Series) -> pd.DataFrame:
    """Bảng tóm tắt phân bố đuôi dài của ``Course``.

    Nhóm số lượng ngành theo số quan sát mỗi ngành — dùng để giải thích vì sao
    one-hot ``Course`` tạo ra ma trận cực thưa.
    """
    vc = course_series.value_counts()
    total = int(vc.sum())
    bins = [
        ("1 mẫu", 1, 1),
        ("2–4 mẫu", 2, 4),
        ("5–9 mẫu", 5, 9),
        ("10–19 mẫu", 10, 19),
        ("≥ 20 mẫu", 20, int(vc.max()) if len(vc) else 0),
    ]
    rows = []
    for label, lo, hi in bins:
        mask = (vc >= lo) & (vc <= hi)
        n_students = int(vc[mask].sum())
        rows.append({
            "bucket": label,
            "n_courses": int(mask.sum()),
            "n_students": n_students,
            "pct_courses": round(100 * mask.sum() / len(vc), 1) if len(vc) else 0.0,
            "pct_students": round(100 * n_students / total, 1) if total else 0.0,
        })
    return pd.DataFrame(rows)
