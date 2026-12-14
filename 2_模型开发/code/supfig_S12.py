"""S12 第 12 章补充图。在卷目录（2_模型开发/）下运行：
    python3 code/supfig_S12.py
或指定输出目录：
    SUPFIG_OUT=/path/to/out python3 supfig_S12.py
图中引用的数字在运行时打印，图注以打印结果为准。

S12-scale         无交互 logistic 模型在对数比值尺度与绝对风险尺度上的分层曲线（12.1.2 节）
S12-coding        定量交互作用、定性交互作用与巧妙编码参数的几何对应（12.2.2 节）
S12-inter-select  探索性交互项筛选在不同事件数下的误纳率与独立验证性能变化（12.2.3 节）
S12-spline-df     连续预测因子样条自由度增加时表观与验证性能的分离趋势（12.5.1 节前）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import chi2, norm, rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 通用工具：快速阻尼 Newton-Raphson logistic 拟合 & 限制性立方样条基函数
# ---------------------------------------------------------------------------
def fit_logit(X, y, max_iter=35, tol=1e-8, max_abs_beta=18.0):
    """标准极大似然二分类 logistic 回归（带回溯线搜索）。

    返回 (beta, cov, ll) 或拟合失败/分离时返回 None。
    """
    n, p = X.shape
    beta = np.zeros(p, dtype=float)
    p0 = np.clip(y.mean(), 1e-4, 1 - 1e-4)
    beta[0] = np.log(p0 / (1 - p0))

    def loglik(b):
        eta = X @ b
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)))

    ll = loglik(beta)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = expit(eta)
        w = mu * (1.0 - mu)
        if np.max(w) < 1e-12:
            return None
        grad = X.T @ (y - mu)
        H = (X * w[:, None]).T @ X
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(step)):
            return None

        # 回溯线搜索保证对数似然不降
        alpha = 1.0
        while alpha >= 1.0 / 64.0:
            cand = beta + alpha * step
            ll_new = loglik(cand)
            if np.isfinite(ll_new) and ll_new >= ll - 1e-10:
                beta = cand
                ll = ll_new
                break
            alpha *= 0.5
        else:
            return None

        if np.max(np.abs(alpha * step)) < tol:
            break
        if np.max(np.abs(beta)) > max_abs_beta:
            return None

    if not np.all(np.isfinite(beta)) or np.max(np.abs(beta)) > max_abs_beta:
        return None
    eta = np.clip(X @ beta, -30.0, 30.0)
    mu = expit(eta)
    w = mu * (1.0 - mu)
    H = (X * w[:, None]).T @ X
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) <= 0):
        return None
    return beta, cov, ll


def fast_auc(y, scores):
    """等价于 roc_auc_score 的快速 Mann-Whitney 实现（正确处理结值）。"""
    mask = y == 1
    n1 = int(np.sum(mask))
    n0 = len(y) - n1
    ranks = rankdata(scores)
    return float((np.sum(ranks[mask]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def calibration_slope(y, lp):
    """在验证集上以线性预测子为唯一协变量拟合 logistic 回归，返回校准斜率。"""
    X = np.column_stack([np.ones(len(lp)), lp])
    res = fit_logit(X, y, max_abs_beta=50.0)
    return float(res[0][1]) if res is not None else np.nan


# Harrell 推荐分位数（与 rms::rcs 一致）
RCS_QUANTS = {
    3: [0.10, 0.50, 0.90],
    4: [0.05, 0.35, 0.65, 0.95],
    5: [0.05, 0.275, 0.50, 0.725, 0.95],
    6: [0.05, 0.23, 0.41, 0.59, 0.77, 0.95],
}


def rcs_basis(x, knots):
    """限制性立方样条基矩阵（K 个结点对应 df = K - 1 列，两端线性）。"""
    x = np.asarray(x, dtype=float)
    t = np.asarray(knots, dtype=float)
    K = len(t)
    cols = [x]
    scale = (t[-1] - t[0]) ** 2
    denom = t[-1] - t[-2]
    for j in range(K - 2):
        term1 = np.maximum(x - t[j], 0.0) ** 3
        term2 = np.maximum(x - t[-2], 0.0) ** 3 * (t[-1] - t[j]) / denom
        term3 = np.maximum(x - t[-1], 0.0) ** 3 * (t[-2] - t[j]) / denom
        cols.append((term1 - term2 + term3) / scale)
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# 图 1：S12-scale  无交互 logistic 模型在 logit 尺度与绝对风险尺度上的分层曲线
# ---------------------------------------------------------------------------
def fig_scale():
    age = np.linspace(40.0, 85.0, 200)
    or_trt = 0.60
    b_trt = np.log(or_trt)  # -0.5108
    b_age = 0.085
    b0 = -2.20

    lp0 = b0 + b_age * (age - 65.0)
    lp1 = lp0 + b_trt
    p0 = expit(lp0)
    p1 = expit(lp1)

    pts = {}
    for a in (45, 65, 80):
        l0 = b0 + b_age * (a - 65.0)
        l1 = l0 + b_trt
        r0, r1 = float(expit(l0)), float(expit(l1))
        pts[a] = (l0, l1, r0, r1, r0 - r1)

    print(
        f"[S12-scale] 无交互模型（OR = {or_trt:.2f}，delta_logit = {b_trt:.3f}）："
        f"45 岁风险 {pts[45][2]*100:.1f}% vs {pts[45][3]*100:.1f}%（ARR {pts[45][4]*100:.1f} 个百分点）；"
        f"65 岁 {pts[65][2]*100:.1f}% vs {pts[65][3]*100:.1f}%（ARR {pts[65][4]*100:.1f} 个百分点）；"
        f"80 岁 {pts[80][2]*100:.1f}% vs {pts[80][3]*100:.1f}%（ARR {pts[80][4]*100:.1f} 个百分点）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.85))

    # 左面板：对数比值尺度
    ax = axes[0]
    ax.plot(age, lp0, color=sp.CONTRAST, lw=1.7, label="常规治疗（T = 0）")
    ax.plot(age, lp1, color=sp.FOCAL, lw=1.7, label="积极治疗（T = 1）")
    for a, x_txt, ha in ((45, 47.0, "left"), (80, 78.0, "right")):
        l0, l1 = pts[a][0], pts[a][1]
        ax.annotate(
            "", xy=(a, l1), xytext=(a, l0),
            arrowprops=dict(arrowstyle="<->", color=sp.INK2, lw=0.9, shrinkA=1, shrinkB=1),
        )
        ym = 0.5 * (l0 + l1)
        ax.text(
            x_txt, ym - (0.35 if a == 45 else -0.35),
            f"{a} 岁：差值 {b_trt:.2f}",
            ha=ha, va="center", fontsize=7.0, color=sp.INK2,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0),
        )
    ax.set_xlim(40, 85)
    ax.set_ylim(-5.2, 0.2)
    ax.set_xlabel("年龄（岁）")
    ax.set_ylabel("30 天死亡的对数比值（logit）")
    ax.set_title("对数比值尺度：两条线严格平行", loc="left")
    ax.legend(loc="upper left", fontsize=7.2)

    # 右面板：绝对风险尺度
    ax = axes[1]
    ax.plot(age, p0 * 100, color=sp.CONTRAST, lw=1.7, label="常规治疗（T = 0）")
    ax.plot(age, p1 * 100, color=sp.FOCAL, lw=1.7, label="积极治疗（T = 1）")
    ax.fill_between(age, p1 * 100, p0 * 100, color=sp.FOCAL, alpha=0.10)

    # 45 岁与 80 岁绝对风险差标注
    r0_45, r1_45, arr_45 = pts[45][2] * 100, pts[45][3] * 100, pts[45][4] * 100
    ax.plot([45, 45], [r1_45, r0_45], color=sp.INK2, lw=1.1)
    ax.annotate(
        f"45 岁：绝对风险差 {arr_45:.1f} 个百分点\n（{r0_45:.1f}% 降至 {r1_45:.1f}%）",
        xy=(45, 0.5 * (r0_45 + r1_45)), xytext=(43.0, 11.8),
        fontsize=6.7, color=sp.INK2, ha="left", va="bottom",
        arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.75, shrinkB=2),
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0),
    )

    r0_80, r1_80, arr_80 = pts[80][2] * 100, pts[80][3] * 100, pts[80][4] * 100
    ax.annotate(
        "", xy=(80, r1_80), xytext=(80, r0_80),
        arrowprops=dict(arrowstyle="<->", color=sp.INK2, lw=1.0, shrinkA=1, shrinkB=1),
    )
    ax.annotate(
        f"80 岁：绝对风险差 {arr_80:.1f} 个百分点\n（{r0_80:.1f}% 降至 {r1_80:.1f}%）",
        xy=(80, 0.5 * (r0_80 + r1_80)), xytext=(48.5, 29.0),
        fontsize=6.7, color=sp.INK2, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.75, shrinkB=3),
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0),
    )

    ax.set_xlim(40, 85)
    ax.set_ylim(0, 42)
    ax.set_xlabel("年龄（岁）")
    ax.set_ylabel("预测的 30 天死亡风险（%）")
    ax.set_title("绝对风险尺度：高危人群绝对获益更大", loc="left")
    ax.legend(loc="upper left", fontsize=7.2)

    fig.tight_layout(w_pad=1.6)
    sp.save(fig, OUT / "S12-scale")


# ---------------------------------------------------------------------------
# 图 2：S12-coding  定量交互作用、定性交互作用与巧妙编码参数的几何对应
# ---------------------------------------------------------------------------
def fig_coding():
    x = np.linspace(35.0, 85.0, 200)
    c_ref = 55.0

    # 左图：定量交互（同向不等斜率，x2=1 全程在 x2=0 上方）
    a0_q, g0_q, g1_q, d_q = -3.0, 0.055, 0.095, 1.00
    b12_q = g1_q - g0_q
    b2_q = d_q - c_ref * b12_q  # 标准编码在 x1=0 处的截距差
    y0_q = a0_q + g0_q * (x - c_ref)
    y1_q = a0_q + d_q + g1_q * (x - c_ref)

    # 右图：定性交互（在 55 岁处交叉，左侧反号表现为保护）
    a0_l, g0_l, g1_l, d_l = -3.0, 0.055, 0.135, 0.00
    b12_l = g1_l - g0_l
    y0_l = a0_l + g0_l * (x - c_ref)
    y1_l = a0_l + d_l + g1_l * (x - c_ref)

    print(
        f"[S12-coding] 定量交互：g0={g0_q:.3f}, g1={g1_q:.3f}（b12=+{b12_q:.3f}），"
        f"55 岁差 delta={d_q:.2f}（标准编码 0 岁差 b2={b2_q:.2f}），35/85 岁组差 {d_q - 20*b12_q:.2f}/{d_q + 30*b12_q:.2f}；"
        f"定性交互：55 岁交叉，35/85 岁组差 {-20*b12_l:.2f}/+{30*b12_l:.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05), sharey=True)

    # 左面板：定量交互 + 巧妙编码几何标注
    ax = axes[0]
    ax.plot(x, y0_q, color=sp.FOCAL, lw=1.7, label="无心动过速（$x_2 = 0$）")
    ax.plot(x, y1_q, color=sp.CONTRAST, lw=1.7, label="有心动过速（$x_2 = 1$）")
    ax.axvline(c_ref, color=sp.LIGHT, ls="--", lw=0.9, zorder=1)
    ax.text(c_ref + 0.8, -5.85, "基准 $x_1 = 55$", fontsize=6.8, color=sp.INK2, va="bottom")

    # 55 岁处的垂直差 delta
    ax.annotate(
        "", xy=(c_ref, a0_q + d_q), xytext=(c_ref, a0_q),
        arrowprops=dict(arrowstyle="<->", color=sp.GREEN, lw=1.1, shrinkA=1, shrinkB=1),
    )
    ax.annotate(
        f"$\\delta = {d_q:.2f}$\n（55 岁组间差）",
        xy=(c_ref, a0_q + 0.5 * d_q), xytext=(37.0, -1.35),
        fontsize=6.9, color=sp.GREEN, va="center", ha="left",
        arrowprops=dict(arrowstyle="->", color=sp.GREEN, lw=0.75, shrinkB=3),
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0),
    )

    # 斜率三角形：x2=1（上方橙线）与 x2=0（下方蓝线）
    xa, xb = 67.0, 81.0
    ya1, yb1 = a0_q + d_q + g1_q * (xa - c_ref), a0_q + d_q + g1_q * (xb - c_ref)
    ax.plot([xa, xa, xb], [ya1, yb1, yb1], color=sp.CONTRAST, lw=0.8, ls=":")
    ax.text(xa - 0.8, 0.5 * (ya1 + yb1) + 0.15, "斜率 $\\gamma_1$\n$= \\beta_1 + \\beta_{12}$",
            ha="right", va="center", fontsize=6.8, color=sp.CONTRAST)

    ya0, yb0 = a0_q + g0_q * (xa - c_ref), a0_q + g0_q * (xb - c_ref)
    ax.plot([xa, xb, xb], [ya0, ya0, yb0], color=sp.FOCAL, lw=0.8, ls=":")
    ax.text(0.5 * (xa + xb), ya0 - 0.25, "斜率 $\\gamma_0 = \\beta_1$",
            ha="center", va="top", fontsize=6.8, color=sp.FOCAL)

    ax.set_xlim(35, 85)
    ax.set_ylim(-6.1, 1.9)
    ax.set_xlabel("年龄 $x_1$（岁）")
    ax.set_ylabel("30 天死亡的对数比值（logit）")
    ax.set_title("定量交互作用（同向不等斜率）", loc="left")
    ax.legend(loc="upper left", fontsize=6.9)

    # 右面板：定性交互（区间内交叉变号）
    ax = axes[1]
    ax.plot(x, y0_l, color=sp.FOCAL, lw=1.7, label="无心动过速（$x_2 = 0$）")
    ax.plot(x, y1_l, color=sp.CONTRAST, lw=1.7, label="有心动过速（$x_2 = 1$）")
    ax.fill_between(x, y1_l, y0_l, where=(x <= c_ref), color=sp.FOCAL, alpha=0.10)
    ax.fill_between(x, y0_l, y1_l, where=(x >= c_ref), color=sp.CONTRAST, alpha=0.10)
    ax.axvline(c_ref, color=sp.LIGHT, ls="--", lw=0.9, zorder=1)
    ax.scatter([c_ref], [a0_l], color=sp.INK, s=22, zorder=4)

    ax.annotate(
        "交叉点（55 岁）\n效应在此变号",
        xy=(c_ref, a0_l), xytext=(59.5, -4.75),
        fontsize=6.9, color=sp.INK, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=sp.INK, lw=0.8, shrinkB=4),
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0),
    )
    ax.annotate(
        "$x_2 = 1$ 表现为保护\n（差值 < 0）",
        xy=(43.0, -4.15), xytext=(44.0, -1.65),
        ha="center", va="center", fontsize=6.8, color=sp.FOCAL,
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.75, shrinkB=2),
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0),
    )
    ax.text(
        73.5, 1.25, "$x_2 = 1$ 表现为危险\n（差值 > 0）",
        ha="center", va="top", fontsize=6.8, color=sp.CONTRAST,
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0),
    )

    ax.set_xlim(35, 85)
    ax.set_xlabel("年龄 $x_1$（岁）")
    ax.set_title("定性交互作用（区间内交叉变号）", loc="left")
    ax.legend(loc="upper left", fontsize=6.9)

    fig.tight_layout(w_pad=1.3)
    sp.save(fig, OUT / "S12-coding")


# ---------------------------------------------------------------------------
# 图 3：S12-inter-select  探索性交互项筛选在不同事件数下的误纳率与验证性能
# ---------------------------------------------------------------------------
def _make_inter_design(rng, n, b_int12=0.0):
    """生成 8 主效应 + 7 个与 X1 的候选交互数据（总体事件率约 15%）。"""
    x1 = rng.normal(0.0, 1.0, n)
    xb = rng.binomial(1, 0.35, size=(n, 7)).astype(float)
    X_main = np.column_stack([x1, xb])  # 8 列
    X_inter = x1[:, None] * xb          # 7 个候选交互项 X1 * X2 .. X1 * X8

    b_main = np.array([0.70, 0.65, 0.55, 0.45, 0.35, 0.30, 0.25, 0.20])
    # 调整截距使总体事件率约为 15%
    b0 = -2.92 if b_int12 == 0.0 else -2.98
    lp = b0 + X_main @ b_main + b_int12 * X_inter[:, 0]
    y = rng.binomial(1, expit(lp)).astype(float)
    return X_main, X_inter, y


def fig_inter_select(seed=202612, reps=300):
    rng = np.random.default_rng(seed)
    event_grid = [50, 100, 200, 400, 800]
    target_rate = 0.15

    # 先对单个样本验证自写 fit_logit 与 statsmodels.Logit 完全一致
    Xm_chk, Xi_chk, y_chk = _make_inter_design(rng, 600, b_int12=0.45)
    X_chk = np.column_stack([np.ones(len(y_chk)), Xm_chk, Xi_chk])
    b_fast, cov_fast, ll_fast = fit_logit(X_chk, y_chk)
    sm_res = sm.Logit(y_chk, X_chk).fit(disp=0)
    assert np.allclose(b_fast, sm_res.params, atol=1e-6), "fit_logit params mismatch"
    assert np.allclose(np.sqrt(np.diag(cov_fast)), sm_res.bse, atol=1e-6), "fit_logit SE mismatch"
    assert abs(ll_fast - sm_res.llf) < 1e-6, "fit_logit ll mismatch"
    lp_chk = X_chk @ b_fast
    assert abs(fast_auc(y_chk, lp_chk) - roc_auc_score(y_chk, lp_chk)) < 1e-10, "fast_auc mismatch"

    scenarios = [("null", 0.0), ("true", 0.45)]
    records = []

    for scen_name, b_int12 in scenarios:
        # 独立大验证集（N = 20,000）
        Xm_val, Xi_val, y_val = _make_inter_design(rng, 20000, b_int12=b_int12)
        X_val_main = np.column_stack([np.ones(len(y_val)), Xm_val])

        # 计算大样本下的真实理论增益（仅作参考线）
        fit_pop_m = fit_logit(X_val_main, y_val)
        c_pop_main = fast_auc(y_val, X_val_main @ fit_pop_m[0])
        if b_int12 != 0.0:
            X_val_true = np.column_stack([X_val_main, Xi_val[:, :1]])
            fit_pop_t = fit_logit(X_val_true, y_val)
            c_pop_true = fast_auc(y_val, X_val_true @ fit_pop_t[0])
            oracle_gain = c_pop_true - c_pop_main
        else:
            oracle_gain = 0.0

        for ev in event_grid:
            n_dev = int(round(ev / target_rate))
            done = 0
            while done < reps:
                Xm, Xi, y = _make_inter_design(rng, n_dev, b_int12=b_int12)
                if y.sum() < 15:
                    continue
                X0 = np.column_stack([np.ones(n_dev), Xm])
                Xfull = np.column_stack([X0, Xi])

                res0 = fit_logit(X0, y)
                res_full = fit_logit(Xfull, y)
                if res0 is None or res_full is None:
                    continue

                b0, _, ll0 = res0
                bf, covf, llf = res_full

                # 主效应模型验证 c
                c_main = fast_auc(y_val, X_val_main @ b0)

                # 7 df 似然比整体检验与单项 Wald p 值
                lr_stat = max(2.0 * (llf - ll0), 0.0)
                p_overall = float(chi2.sf(lr_stat, df=7))
                se_int = np.sqrt(np.diag(covf)[9:])
                z_int = bf[9:] / se_int
                p_indiv = 2.0 * norm.sf(np.abs(z_int))
                sig_idx = np.where(p_indiv < 0.05)[0]

                # 策略 1：逐项筛选（P < 0.05）
                if len(sig_idx) == 0:
                    c_indiv = c_main
                else:
                    X_sel = np.column_stack([X0, Xi[:, sig_idx]])
                    res_sel = fit_logit(X_sel, y)
                    if res_sel is None:
                        continue
                    X_val_sel = np.column_stack([X_val_main, Xi_val[:, sig_idx]])
                    c_indiv = fast_auc(y_val, X_val_sel @ res_sel[0])

                # 策略 2：整体检验把关（整体 P < 0.05 后再保留单项 P < 0.05）
                if p_overall < 0.05 and len(sig_idx) > 0:
                    c_gate = c_indiv
                    gate_any = 1
                    gate_true = int(0 in sig_idx)
                else:
                    c_gate = c_main
                    gate_any = 0
                    gate_true = 0

                records.append({
                    "scen": scen_name,
                    "events": ev,
                    "dc_indiv": c_indiv - c_main,
                    "dc_gate": c_gate - c_main,
                    "indiv_any": int(len(sig_idx) > 0),
                    "gate_any": gate_any,
                    "indiv_true": int(0 in sig_idx),
                    "gate_true": gate_true,
                    "oracle_gain": oracle_gain,
                })
                done += 1

    df = pd.DataFrame(records)
    summ = df.groupby(["scen", "events"]).mean(numeric_only=True).reset_index()

    s_null = summ[summ["scen"] == "null"].set_index("events")
    s_true = summ[summ["scen"] == "true"].set_index("events")
    print(
        f"[S12-inter-select] 无真实交互(E=50/100/200/400/800)：逐项筛选误纳率 "
        + "/".join(f"{s_null.loc[e,'indiv_any']:.0%}" for e in event_grid)
        + "，验证 dc "
        + "/".join(f"{s_null.loc[e,'dc_indiv']*1e3:+.2f}" for e in event_grid)
        + "e-3；整体把关误纳率 "
        + "/".join(f"{s_null.loc[e,'gate_any']:.0%}" for e in event_grid)
        + "，验证 dc "
        + "/".join(f"{s_null.loc[e,'dc_gate']*1e3:+.2f}" for e in event_grid)
        + "e-3"
    )
    print(
        f"[S12-inter-select] 1 个真实交互(b12=0.45, 理论上限 +{s_true.loc[50,'oracle_gain']*1e3:.2f}e-3；E=50/100/200/400/800)："
        f"逐项筛选验证 dc "
        + "/".join(f"{s_true.loc[e,'dc_indiv']*1e3:+.2f}" for e in event_grid)
        + "e-3；整体把关验证 dc "
        + "/".join(f"{s_true.loc[e,'dc_gate']*1e3:+.2f}" for e in event_grid)
        + "e-3；逐项真交互检出率 "
        + "/".join(f"{s_true.loc[e,'indiv_true']:.0%}" for e in event_grid)
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05), sharey=True)
    x_pos = np.arange(len(event_grid))

    # 左面板：无真实交互
    ax = axes[0]
    ax.axhline(0.0, color=sp.INK2, ls="--", lw=0.85, label="预设仅主效应模型（基准）")
    ax.plot(x_pos, s_null["dc_indiv"].values * 1e3, "-o", ms=4, color=sp.CONTRAST, lw=1.6,
            label="逐项筛选（P < 0.05）")
    ax.plot(x_pos, s_null["dc_gate"].values * 1e3, "-s", ms=3.8, color=sp.FOCAL, lw=1.6,
            label="整体检验把关后再筛选")

    # 标注 E=50 处的误纳率（均置于坐标框内空白区）
    ax.annotate(
        f"E = 50：误纳率 {s_null.loc[50,'indiv_any']:.0%}",
        xy=(0, s_null.loc[50, "dc_indiv"] * 1e3),
        xytext=(0.85, -4.35),
        fontsize=6.8, color=sp.CONTRAST, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.75, shrinkB=4),
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8),
    )
    ax.annotate(
        f"E = 50：误纳率 {s_null.loc[50,'gate_any']:.0%}",
        xy=(0, s_null.loc[50, "dc_gate"] * 1e3),
        xytext=(0.30, 0.72),
        fontsize=6.8, color=sp.FOCAL, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.75, shrinkB=4),
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8),
    )

    ax.set_xticks(x_pos, [str(e) for e in event_grid])
    ax.set_ylim(-5.3, 3.25)
    ax.set_xlabel("开发样本事件数")
    ax.set_ylabel("独立验证 c 统计量变化（单位：0.001）")
    ax.set_title("无真实交互：探索筛选仅损害预测", loc="left")
    ax.legend(loc="upper right", fontsize=6.6)

    # 右面板：存在 1 个真实交互
    ax = axes[1]
    oracle_m = s_true.loc[50, "oracle_gain"] * 1e3
    ax.axhline(0.0, color=sp.INK2, ls="--", lw=0.85)
    ax.axhline(oracle_m, color=sp.GREEN, ls=":", lw=1.2,
               label=f"预设真实交互上限（+{oracle_m:.1f}）")
    ax.plot(x_pos, s_true["dc_indiv"].values * 1e3, "-o", ms=4, color=sp.CONTRAST, lw=1.6,
            label="逐项筛选（P < 0.05）")
    ax.plot(x_pos, s_true["dc_gate"].values * 1e3, "-s", ms=3.8, color=sp.FOCAL, lw=1.6,
            label="整体检验把关后再筛选")

    ax.annotate(
        f"E = 50：检出率 {s_true.loc[50,'indiv_true']:.0%}\n仍低于主效应",
        xy=(0, s_true.loc[50, "dc_indiv"] * 1e3),
        xytext=(0.75, -4.35),
        fontsize=6.7, color=sp.CONTRAST, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.75, shrinkB=4),
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8),
    )

    ax.set_xticks(x_pos, [str(e) for e in event_grid])
    ax.set_xlabel("开发样本事件数")
    ax.set_title("存在 1 个真实交互：大样本才得净获益", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), fontsize=6.5)

    fig.tight_layout(w_pad=1.3)
    sp.save(fig, OUT / "S12-inter-select")


# ---------------------------------------------------------------------------
# 图 4：S12-spline-df  连续预测因子样条自由度增加时表观与验证性能的分离趋势
# ---------------------------------------------------------------------------
def _make_nonlinear_data(rng, n):
    """生成 3 个二分类 + 3 个连续预测因子的二分类结局（事件率约 30%）。

    3 个连续变量分别模拟：轻微单调非线性、中等非线性、纯线性（呼应 12.4 节案例结构）。
    """
    b = rng.binomial(1, 0.40, size=(n, 3)).astype(float)
    z = rng.normal(0.0, 1.0, size=(n, 3))

    f1 = 0.70 * np.log(np.exp(z[:, 0]) + 0.6)          # 轻微单调凹/凸非线性
    f2 = 0.85 * z[:, 1] - 0.30 * (z[:, 1] ** 2 - 1.0)  # 中等非线性弯曲
    f3 = 0.55 * z[:, 2]                                # 真实线性

    lp = -1.65 + 0.70 * b[:, 0] + 0.50 * b[:, 1] + 0.40 * b[:, 2] + f1 + f2 + f3
    y = rng.binomial(1, expit(lp)).astype(float)
    return b, z, y, lp


def _build_spline_X(b, z, knots_list):
    """根据给定结点列表（None 表示线性）构造含截距的设计矩阵。"""
    parts = [np.ones(len(b)), b]
    for j in range(z.shape[1]):
        if knots_list[j] is None:
            parts.append(z[:, j:j + 1])
        else:
            parts.append(rcs_basis(z[:, j], knots_list[j]))
    return np.column_stack(parts)


def fit_logit_qr(X_dev, y_dev, X_val, max_abs_lp=35.0):
    """对非截距列中心化并 QR 正交化后拟合 logistic 回归（避免高结点样条基共线性）。

    返回 (lp_dev, lp_val)，拟合失败或极端分离时返回 None。
    """
    n = len(y_dev)
    mu_x = X_dev[:, 1:].mean(axis=0)
    Xc = X_dev[:, 1:] - mu_x
    Q, R = np.linalg.qr(Xc, mode="reduced")
    if np.min(np.abs(np.diag(R))) < 1e-9:
        return None
    scale = np.sqrt(n)
    Z_dev = np.column_stack([np.ones(n), Q * scale])
    res = fit_logit(Z_dev, y_dev, max_abs_beta=40.0)
    if res is None:
        return None
    theta = res[0]
    lp_dev = Z_dev @ theta
    if np.max(np.abs(lp_dev)) > max_abs_lp:
        return None
    beta_slope = np.linalg.solve(R, theta[1:] * scale)
    lp_val = theta[0] + (X_val[:, 1:] - mu_x) @ beta_slope
    return lp_dev, lp_val


def fig_spline_df(seed=202699, reps=200):
    rng = np.random.default_rng(seed)
    df_grid = [1, 2, 3, 4, 5]  # 每个连续变量的自由度：1=线性，2..5 对应 3..6 结点 RCS
    n_grid = [250, 1200]

    # 独立验证总体（N = 20,000）
    b_val, z_val, y_val, lp_true_val = _make_nonlinear_data(rng, 20000)
    c_oracle = fast_auc(y_val, lp_true_val)
    ev_rate = y_val.mean()

    # 自检 QR 正交化拟合与 statsmodels.Logit 一致
    b_t, z_t, y_t, _ = _make_nonlinear_data(rng, 500)
    kt_t = [np.quantile(z_t[:, j], RCS_QUANTS[4]) for j in range(3)]
    X_t = _build_spline_X(b_t, z_t, kt_t)
    lp_qr, _ = fit_logit_qr(X_t, y_t, X_t)
    sm_t = sm.Logit(y_t, X_t).fit(disp=0)
    assert np.allclose(lp_qr, X_t @ sm_t.params, atol=1e-5), "fit_logit_qr mismatch"

    rows = []
    for n_dev in n_grid:
        done = 0
        while done < reps:
            b_dev, z_dev, y_dev, _ = _make_nonlinear_data(rng, n_dev)
            if y_dev.sum() < 20:
                continue
            sample_rows = []
            ok = True
            for d_each in df_grid:
                if d_each == 1:
                    knots_list = [None, None, None]
                else:
                    qs = RCS_QUANTS[d_each + 1]
                    knots_list = [np.quantile(z_dev[:, j], qs) for j in range(3)]
                    if any(np.any(np.diff(kt) <= 1e-6) for kt in knots_list):
                        ok = False
                        break
                X_dev = _build_spline_X(b_dev, z_dev, knots_list)
                X_val = _build_spline_X(b_val, z_val, knots_list)
                fit_res = fit_logit_qr(X_dev, y_dev, X_val)
                if fit_res is None:
                    ok = False
                    break
                lp_app, lp_val = fit_res
                c_app = fast_auc(y_dev, lp_app)
                c_val = fast_auc(y_val, lp_val)
                slope = calibration_slope(y_val, lp_val)
                if not np.isfinite(slope):
                    ok = False
                    break
                sample_rows.append((n_dev, d_each, 3 + 3 * d_each, c_app, c_val, slope))
            if ok:
                rows.extend(sample_rows)
                done += 1

    res = pd.DataFrame(rows, columns=["n", "df_each", "df_tot", "c_app", "c_val", "slope"])
    summ = res.groupby(["n", "df_each"]).agg(
        c_app=("c_app", "median"),
        c_val=("c_val", "median"),
        slope_med=("slope", "median"),
        slope_q25=("slope", lambda s: np.quantile(s, 0.25)),
        slope_q75=("slope", lambda s: np.quantile(s, 0.75)),
    ).reset_index()

    s250 = summ[summ["n"] == 250].set_index("df_each")
    s1200 = summ[summ["n"] == 1200].set_index("df_each")
    ev250, ev1200 = int(round(250 * ev_rate)), int(round(1200 * ev_rate))
    print(
        f"[S12-spline-df] 总体事件率 {ev_rate:.1%}（n=250 约 {ev250} 例事件，n=1200 约 {ev1200} 例事件），"
        f"理论最优 c = {c_oracle:.3f}；"
        f"n=250(df_each=1/2/3/4/5)：表观 c "
        + "/".join(f"{s250.loc[d,'c_app']:.3f}" for d in df_grid)
        + "，验证 c "
        + "/".join(f"{s250.loc[d,'c_val']:.3f}" for d in df_grid)
        + "，验证校准斜率 "
        + "/".join(f"{s250.loc[d,'slope_med']:.2f}" for d in df_grid)
        + "；n=1200(df_each=1/2/3/4/5)：表观 c "
        + "/".join(f"{s1200.loc[d,'c_app']:.3f}" for d in df_grid)
        + "，验证 c "
        + "/".join(f"{s1200.loc[d,'c_val']:.3f}" for d in df_grid)
        + "，校准斜率 "
        + "/".join(f"{s1200.loc[d,'slope_med']:.2f}" for d in df_grid)
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05))
    x_pos = np.arange(len(df_grid))
    x_labs = ["1\n(线性)", "2\n(3结点)", "3\n(4结点)", "4\n(5结点)", "5\n(6结点)"]

    # 左面板：表观 vs 独立验证 c 统计量
    ax = axes[0]
    ax.axhline(c_oracle, color=sp.INK2, ls=":", lw=0.9)
    ax.text(1.45, c_oracle + 0.0018, f"真实模型上限 {c_oracle:.3f}",
            ha="left", va="bottom", fontsize=6.6, color=sp.INK2)

    ax.plot(x_pos, s250["c_app"], "--o", ms=3.5, color=sp.CONTRAST, lw=1.3, label="n = 250 表观 c")
    ax.plot(x_pos, s250["c_val"], "-o", ms=3.8, color=sp.CONTRAST, lw=1.7, label="n = 250 验证 c")
    ax.fill_between(x_pos, s250["c_val"], s250["c_app"], color=sp.CONTRAST, alpha=0.10)

    ax.plot(x_pos, s1200["c_app"], "--s", ms=3.2, color=sp.FOCAL, lw=1.2, label="n = 1200 表观 c")
    ax.plot(x_pos, s1200["c_val"], "-s", ms=3.5, color=sp.FOCAL, lw=1.7, label="n = 1200 验证 c")

    # 标注小样本在 5 df 处的乐观度落差（文字放在橙虚线与蓝虚线之间空白区）
    gap5 = s250.loc[5, "c_app"] - s250.loc[5, "c_val"]
    ax.annotate(
        "", xy=(4, s250.loc[5, "c_val"]), xytext=(4, s250.loc[5, "c_app"]),
        arrowprops=dict(arrowstyle="<->", color=sp.CONTRAST, lw=0.9, shrinkA=2, shrinkB=2),
    )
    ax.text(3.85, 0.788,
            f"乐观度\n{gap5:.3f}", ha="right", va="center", fontsize=6.7, color=sp.CONTRAST,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))

    ax.set_xticks(x_pos, x_labs)
    ax.set_xlim(-0.3, 4.3)
    ax.set_ylim(0.725, 0.809)
    ax.set_xlabel("每个连续预测因子的样条自由度")
    ax.set_ylabel("c 统计量（200 次模拟中位数）")
    ax.set_title("区分度：表观上升而小样本验证回落", loc="left")
    ax.legend(loc="lower left", fontsize=6.3, ncol=2, columnspacing=0.9, handlelength=1.8)

    # 右面板：独立验证校准斜率
    ax = axes[1]
    ax.axhline(1.0, color=sp.INK2, ls="--", lw=0.85)
    for sub, colr, mk, off, lab in (
        (s250, sp.CONTRAST, "o", -0.08, f"较小样本（n = 250，约 {ev250} 例事件）"),
        (s1200, sp.FOCAL, "s", 0.08, f"较大样本（n = 1200，约 {ev1200} 例事件）"),
    ):
        med = sub["slope_med"].values
        yerr = [med - sub["slope_q25"].values, sub["slope_q75"].values - med]
        ax.errorbar(x_pos + off, med, yerr=yerr, fmt=f"-{mk}", ms=3.8, color=colr,
                    capsize=2.2, lw=1.5, elinewidth=0.9, label=lab)

    ax.set_xticks(x_pos, x_labs)
    ax.set_xlim(-0.35, 4.35)
    ax.set_ylim(0.55, 1.12)
    ax.set_xlabel("每个连续预测因子的样条自由度")
    ax.set_ylabel("独立验证校准斜率（中位数与 IQR）")
    ax.set_title("校准斜率：自由度越高过拟合越重", loc="left")
    ax.legend(loc="lower left", fontsize=6.5)

    fig.tight_layout(w_pad=1.5)
    sp.save(fig, OUT / "S12-spline-df")


if __name__ == "__main__":
    fig_scale()
    fig_coding()
    fig_inter_select()
    fig_spline_df()
