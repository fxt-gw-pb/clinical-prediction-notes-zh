"""S16 第 16 章补充图。在卷目录（3_评价验证与更新/）下运行：
    python3 code/supfig_S16.py
或指定输出目录：
    SUPFIG_OUT=/path/to/out python3 /path/to/supfig_S16.py

图中引用的数字在运行时打印，图注以打印结果为准。

S16-loss       期望损失直线交点与最优决策阈值的几何关系（解析计算；16.1.2 节）
S16-testharm   计入检测危害后的决策曲线与检测权衡人数（大样本模拟；16.1.4 节）
S16-dist-nb    预测风险分布与决策阈值位置对净获益增量的决定作用（大样本模拟；16.2 节）
S16-calib-dca  相同区分度、不同校准下四个模型的 ROC、校准曲线与决策曲线（大样本模拟；16.2.1 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def calc_nb(y, p_hat, thresholds):
    """计算给定阈值数组上的模型净获益（NB）与“全部治疗”净获益。"""
    y = np.asarray(y, dtype=float)
    p_hat = np.asarray(p_hat, dtype=float)
    n = len(y)
    prev = y.mean()
    nb_model = np.empty(len(thresholds))
    nb_all = np.empty(len(thresholds))
    for i, pt in enumerate(thresholds):
        w = pt / (1.0 - pt)
        pred_pos = p_hat >= pt
        tp = np.sum(pred_pos & (y == 1))
        fp = np.sum(pred_pos & (y == 0))
        nb_model[i] = (tp - w * fp) / n
        nb_all[i] = prev - (1.0 - prev) * w
    return nb_model, nb_all


def solve_intercept_for_mean(eta, target_mean):
    """给定线性预测子 eta，求截距偏移 c 使 mean(expit(c + eta)) == target_mean。"""
    return brentq(lambda c: float(np.mean(expit(c + eta)) - target_mean), -20.0, 20.0)


def simulate_calibrated_cohort(target_auc, target_prev, n=120_000, seed=1600):
    """生成指定事件率与 c 统计量的大样本模拟队列，并拟合精确校准的基准模型。"""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    u = rng.uniform(0.0, 1.0, n)

    def auc_err(sigma):
        eta = sigma * z
        mu = solve_intercept_for_mean(eta, target_prev)
        p = expit(mu + eta)
        y = (u < p).astype(int)
        return roc_auc_score(y, p) - target_auc

    sigma = brentq(auc_err, 0.05, 5.0, xtol=1e-4)
    mu = solve_intercept_for_mean(sigma * z, target_prev)
    p_gen = expit(mu + sigma * z)
    y = (u < p_gen).astype(int)

    # 对样本拟合 1 参数逻辑回归，确保基准模型在模拟样本上整体校准=0.00、校准斜率=1.00
    fit = sm.Logit(y, sm.add_constant(z)).fit(disp=0)
    eta = fit.params[0] + fit.params[1] * z
    p = expit(eta)
    return eta, p, y


# ---------------------------------------------------------------------------
# 图 1：S16-loss（16.1.2 节）
# ---------------------------------------------------------------------------
def fig_loss():
    c_tn, c_fp, c_tp, c_fn = 0.0, 3.0, 4.0, 11.0
    harm = c_fp - c_tn
    benefit = c_fn - c_tp
    pt = harm / (harm + benefit)
    loss_at_pt = c_fp + (c_tp - c_fp) * pt

    print(
        f"[S16-loss] cTN={c_tn:.0f}, cFP={c_fp:.0f}, cTP={c_tp:.0f}, cFN={c_fn:.0f}；"
        f"危害 H = {harm:.0f}，获益 B = {benefit:.0f}；"
        f"最优阈值 p_t = {pt:.1%}（比值 H/B = {harm/benefit:.3f}），交点期望损失 = {loss_at_pt:.2f}"
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(6.9, 3.05), gridspec_kw={"width_ratios": [0.95, 1.42]}
    )

    # 左图：决策树示意
    ax = axes[0]
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.axis("off")
    ax.set_title("两分支决策树与四类代价", loc="left")

    dec = mpatches.Rectangle((0.25, 4.65), 1.35, 1.3, fc="white", ec=sp.INK, lw=1.1, zorder=3)
    ax.add_patch(dec)
    ax.text(0.925, 5.3, "决策", ha="center", va="center", fontsize=7.5, fontweight="bold")

    c1 = mpatches.Circle((4.25, 7.55), 0.32, fc="white", ec=sp.FOCAL, lw=1.1, zorder=3)
    c2 = mpatches.Circle((4.25, 3.05), 0.32, fc="white", ec=sp.CONTRAST, lw=1.1, zorder=3)
    ax.add_patch(c1)
    ax.add_patch(c2)

    ax.plot([1.6, 3.93], [5.6, 7.55], color=sp.FOCAL, lw=1.35)
    ax.plot([1.6, 3.93], [5.0, 3.05], color=sp.CONTRAST, lw=1.35)
    ax.text(2.55, 6.9, "治疗", color=sp.FOCAL, fontsize=7.5, fontweight="bold", ha="center")
    ax.text(2.55, 3.4, "不治疗", color=sp.CONTRAST, fontsize=7.5, fontweight="bold", ha="center")

    branches = [
        ((4.57, 7.67), (7.15, 8.7), sp.FOCAL, "有结局 ($p$)", "cTP = 4"),
        ((4.57, 7.43), (7.15, 6.4), sp.FOCAL, "无结局 (1 - $p$)", "cFP = 3"),
        ((4.57, 3.17), (7.15, 4.2), sp.CONTRAST, "有结局 ($p$)", "cFN = 11"),
        ((4.57, 2.93), (7.15, 1.9), sp.CONTRAST, "无结局 (1 - $p$)", "cTN = 0"),
    ]
    for (x0, y0), (x1, y1), col, mid_txt, end_txt in branches:
        ax.plot([x0, x1], [y0, y1], color=col, lw=1.1)
        ax.scatter([x1], [y1], s=14, color=col, zorder=4)
        ym = 0.5 * (y0 + y1) + (0.45 if y1 > y0 else -0.50)
        ax.text(5.85, ym, mid_txt, fontsize=6.6, color=sp.INK2, ha="center", va="center")
        ax.text(x1 + 0.25, y1, end_txt, fontsize=7.2, color=sp.INK, ha="left", va="center", fontweight="bold")

    ax.text(
        0.25,
        0.60,
        "过度治疗危害 $H$ = cFP - cTN = 3\n正确治疗获益 $B$ = cFN - cTP = 7",
        fontsize=6.8,
        color=sp.INK,
        va="center",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F7F7F5", ec=sp.LIGHT, lw=0.7),
    )

    # 右图：期望损失直线与相似三角形
    ax = axes[1]
    p = np.linspace(0.0, 1.0, 200)
    l_treat = c_fp + (c_tp - c_fp) * p
    l_none = c_tn + (c_fn - c_tn) * p

    ax.fill_between(p[p <= pt], l_none[p <= pt], l_treat[p <= pt], color=sp.CONTRAST, alpha=0.14)
    ax.fill_between(p[p >= pt], l_treat[p >= pt], l_none[p >= pt], color=sp.FOCAL, alpha=0.12)

    ax.plot(p, l_treat, color=sp.FOCAL, lw=1.8, label="选择治疗：E[L] = 3 + $p$")
    ax.plot(p, l_none, color=sp.CONTRAST, lw=1.8, label="选择不治疗：E[L] = 11$p$")

    ax.scatter([0, 1], [c_fp, c_tp], s=22, color=sp.FOCAL, zorder=5)
    ax.scatter([0, 1], [c_tn, c_fn], s=22, color=sp.CONTRAST, zorder=5)
    ax.scatter([pt], [loss_at_pt], s=32, color=sp.INK, zorder=6)
    ax.plot([pt, pt], [0.0, loss_at_pt], color=sp.INK2, ls="--", lw=0.9)

    # 危害 H 标注置于 x=0 左侧空白处，避免与斜线交叉
    ax.annotate(
        "",
        xy=(0.0, c_fp),
        xytext=(0.0, c_tn),
        arrowprops=dict(arrowstyle="<->", color=sp.CONTRAST, lw=1.15, shrinkA=2, shrinkB=2),
    )
    ax.text(-0.025, 1.5, "危害 $H$ = 3\n(cFP - cTN)", fontsize=6.5, color=sp.CONTRAST, ha="right", va="center")

    # 获益 B 标注
    ax.annotate(
        "",
        xy=(1.0, c_fn),
        xytext=(1.0, c_tp),
        arrowprops=dict(arrowstyle="<->", color=sp.FOCAL, lw=1.15, shrinkA=2, shrinkB=2),
    )
    ax.text(0.97, 7.6, "获益 $B$ = 7\n(cFN - cTP)", fontsize=6.5, color=sp.FOCAL, ha="right", va="center")

    # 端点标签
    ax.text(0.015, c_fp + 0.45, "cFP", fontsize=6.5, color=sp.FOCAL, ha="left")
    ax.text(0.015, c_tn - 0.12, "cTN", fontsize=6.5, color=sp.CONTRAST, ha="left", va="top")
    ax.text(1.025, c_tp, "cTP", fontsize=6.5, color=sp.FOCAL, ha="left", va="center")
    ax.text(1.025, c_fn, "cFN", fontsize=6.5, color=sp.CONTRAST, ha="left", va="center")

    # 交点与决策区间
    ax.annotate(
        "交点即最优阈值\n$p_t$ = 30%",
        xy=(pt, loss_at_pt),
        xytext=(0.45, 1.4),
        fontsize=6.8,
        color=sp.INK,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.85),
    )
    ax.text(0.115, 2.22, "不治疗更优", fontsize=6.4, color=sp.CONTRAST, ha="center", fontweight="bold")
    ax.text(0.70, 4.55, "治疗更优", fontsize=6.8, color=sp.FOCAL, ha="center", fontweight="bold")
    ax.text(
        0.03,
        8.85,
        "相似三角形：$p_t$ / (1 - $p_t$) = $H$ / $B$",
        fontsize=6.7,
        color=sp.INK,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=sp.GRID, lw=0.7),
    )

    ax.set_xlim(-0.26, 1.13)
    ax.set_ylim(-0.7, 12.6)
    ax.set_xticks([0.0, 0.3, 0.6, 1.0])
    ax.set_xticklabels(["0%", "30%", "60%", "100%"])
    ax.set_xlabel("个体结局风险 $p$")
    ax.set_ylabel("期望损失")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=6.7)
    ax.set_title("期望损失直线交点决定最优阈值", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S16-loss")


# ---------------------------------------------------------------------------
# 图 2：S16-testharm（16.1.4 节）
# ---------------------------------------------------------------------------
def fig_testharm(seed=1602, n=120_000):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    z = rng.standard_normal(n)
    rho = 0.2
    x2 = rho * x1 + np.sqrt(1.0 - rho**2) * z

    # 设定基础模型 c ≈ 0.75、加入新检测后 c ≈ 0.80，总体事件率 20%
    b1, b2 = 0.96, 0.78
    eta_raw = b1 * x1 + b2 * x2
    a0 = solve_intercept_for_mean(eta_raw, 0.20)
    p_true = expit(a0 + eta_raw)
    y = rng.binomial(1, p_true)

    m_base = sm.Logit(y, sm.add_constant(x1)).fit(disp=0)
    m_ext = sm.Logit(y, sm.add_constant(np.column_stack([x1, x2]))).fit(disp=0)
    p_base = m_base.predict(sm.add_constant(x1))
    p_ext = m_ext.predict(sm.add_constant(np.column_stack([x1, x2])))

    c_base = roc_auc_score(y, p_base)
    c_ext = roc_auc_score(y, p_ext)

    grid = np.linspace(0.01, 0.68, 135)
    nb_base, nb_all = calc_nb(y, p_base, grid)
    nb_ext, _ = calc_nb(y, p_ext, grid)
    dnb = nb_ext - nb_base

    # 在 5%–66% 上考察检测权衡人数 1 / ΔNB
    mask_t = (grid >= 0.05) & (grid <= 0.66) & (dnb > 1e-4)
    g_t = grid[mask_t]
    tto = 1.0 / dnb[mask_t]

    h1, h2 = 0.010, 0.022  # 对应检测权衡上限 100 人 与 45 人
    lim1, lim2 = 1.0 / h1, 1.0 / h2

    win = g_t[tto <= lim1]
    win_lo, win_hi = (win[0], win[-1]) if len(win) else (np.nan, np.nan)
    i_best = int(np.argmin(tto))
    i_20 = int(np.argmin(np.abs(grid - 0.20)))

    print(
        f"[S16-testharm] N={n}，事件率 {y.mean():.1%}；基础模型 c={c_base:.3f}，加新检测 c={c_ext:.3f}；"
        f"p_t=20% 处 NB_base={nb_base[i_20]:.3f}，NB_ext={nb_ext[i_20]:.3f}，ΔNB={dnb[i_20]:.3f}（权衡 {1/dnb[i_20]:.0f} 人）；"
        f"最小权衡人数 {tto[i_best]:.0f} 人（p_t={g_t[i_best]:.0%}）；"
        f"危害 {h1:.3f}（上限 {lim1:.0f} 人）时有效阈值区间 {win_lo:.0%}–{win_hi:.0%}；"
        f"危害 {h2:.3f}（上限 {lim2:.0f} 人）时全区间低于基础模型（max ΔNB={dnb.max():.3f}）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.05))

    # 左图：计入检测危害后的决策曲线
    ax = axes[0]
    ax.plot(grid * 100, nb_all, color=sp.INK2, ls="--", lw=1.0, label="全部治疗")
    ax.axhline(0.0, color=sp.LIGHT, ls=":", lw=1.0, label="全部不治疗")
    ax.plot(grid * 100, nb_base, color=sp.GREEN, lw=1.55, label=f"基础模型 ($c$ = {c_base:.2f})")
    ax.plot(grid * 100, nb_ext, color=sp.FOCAL, lw=1.65, label=f"加新检测：无危害 ($c$ = {c_ext:.2f})")
    ax.plot(grid * 100, nb_ext - h1, color=sp.CONTRAST, lw=1.5, label=f"加新检测：危害 {h1:.3f}")
    ax.plot(grid * 100, nb_ext - h2, color=sp.PURPLE, lw=1.35, ls="-.", label=f"加新检测：危害 {h2:.3f}")

    ax.axvspan(win_lo * 100, win_hi * 100, color=sp.CONTRAST, alpha=0.08, zorder=0)
    ax.text(
        0.5 * (win_lo + win_hi) * 100 + 3.5,
        -0.026,
        f"危害 {h1:.3f} 净增益区\n（{win_lo:.0%}–{win_hi:.0%}）",
        fontsize=6.3,
        color=sp.CONTRAST,
        ha="center",
        va="bottom",
    )

    ax.set_xlim(0, 66)
    ax.set_ylim(-0.032, 0.215)
    ax.set_xlabel("决策阈值（%）")
    ax.set_ylabel("净获益（NB）")
    ax.legend(loc="upper right", fontsize=6.3)
    ax.set_title("扣除检测危害后的决策曲线", loc="left")

    # 右图：检测权衡人数 1 / ΔNB（呈现完整 U 形）
    ax = axes[1]
    ax.plot(g_t * 100, tto, color=sp.FOCAL, lw=1.7, label="检测权衡人数 (1 / ΔNB)")
    ax.axhline(lim1, color=sp.CONTRAST, ls="--", lw=1.1, label=f"危害 {h1:.3f} 对应上限：{lim1:.0f} 人")
    ax.axhline(lim2, color=sp.PURPLE, ls="-.", lw=1.1, label=f"危害 {h2:.3f} 对应上限：{lim2:.0f} 人")

    ax.fill_between(
        g_t * 100,
        tto,
        lim1,
        where=(tto <= lim1),
        color=sp.CONTRAST,
        alpha=0.14,
        interpolate=True,
    )
    ax.scatter([g_t[i_best] * 100], [tto[i_best]], s=28, color=sp.FOCAL, zorder=5)
    ax.annotate(
        f"最低点：约 {tto[i_best]:.0f} 人\n（$p_t$ = {g_t[i_best]:.0%} 附近）",
        xy=(g_t[i_best] * 100, tto[i_best]),
        xytext=(24.5, 148),
        fontsize=6.5,
        color=sp.FOCAL,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.85),
    )
    ax.text(
        42.0,
        84,
        "低于上限：值得加测",
        fontsize=6.2,
        color=sp.CONTRAST,
        ha="center",
        va="center",
    )

    ax.set_xlim(4, 66)
    ax.set_ylim(0, 270)
    ax.set_xlabel("决策阈值（%）")
    ax.set_ylabel("每获 1 例净真阳性所需检测人数")
    ax.legend(loc="upper right", fontsize=6.3)
    ax.set_title("检测权衡：两端阈值下代价骤升", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S16-testharm")


# ---------------------------------------------------------------------------
# 图 3：S16-dist-nb（16.2 节）
# ---------------------------------------------------------------------------
def fig_dist_nb(seed=1603, n=120_000):
    eta, p, y = simulate_calibrated_cohort(0.80, 0.20, n=n, seed=seed)
    c_val = roc_auc_score(y, p)
    prev = y.mean()

    grid = np.linspace(0.005, 0.70, 140)
    nb_mod, nb_all = calc_nb(y, p, grid)
    nb_default = np.maximum(nb_all, 0.0)
    dnb_default = nb_mod - nb_default

    pts = [0.05, 0.20, 0.55]
    pt_stats = {}
    for pt in pts:
        idx = int(np.argmin(np.abs(grid - pt)))
        frac_above = float(np.mean(p >= pt))
        pt_stats[pt] = (frac_above, nb_mod[idx], nb_default[idx], dnb_default[idx])

    i_peak = int(np.argmax(dnb_default))
    print(
        f"[S16-dist-nb] N={n}，事件率 {prev:.1%}，校准良好模型 c={c_val:.3f}；"
        f"ΔNB 峰值 {dnb_default[i_peak]:.3f} 出现在 p_t={grid[i_peak]:.1%}；"
        + "；".join(
            f"p_t={pt:.0%} 时预测≥阈值占比 {pt_stats[pt][0]:.1%}、模型NB={pt_stats[pt][1]:.3f}、ΔNB={pt_stats[pt][3]:.3f}"
            for pt in pts
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.05))

    # 左图：预测风险分布与三处决策阈值（错开高度，杜绝文字相碰）
    ax = axes[0]
    bins = np.linspace(0.0, 0.80, 41)
    weights = np.ones_like(p) * (100.0 / len(p))
    ax.hist(p * 100, bins=bins * 100, weights=weights, color=sp.FOCAL, alpha=0.35, edgecolor=sp.FOCAL, lw=0.45)

    cols = [sp.GREEN, sp.CONTRAST, sp.PURPLE]
    for pt, col in zip(pts, cols):
        ax.axvline(pt * 100, color=col, lw=1.4, ls="--")

    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.28)
    y_top = ax.get_ylim()[1]

    # 5% 紧凑两行置于 [5%, 19%] 内，20% 置于 [20%, 54%] 内，55% 置于右侧，均不跨越竖线
    ax.text(
        6.2,
        y_top * 0.96,
        f"$p_t$ = 5%\n{pt_stats[0.05][0]:.0%} 判阳性",
        fontsize=6.3,
        color=sp.GREEN,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
    )
    ax.text(
        21.6,
        y_top * 0.78,
        f"$p_t$ = 20%（事件率）\n{pt_stats[0.20][0]:.0%} 判阳性",
        fontsize=6.3,
        color=sp.CONTRAST,
        va="top",
        ha="left",
    )
    ax.text(
        56.6,
        y_top * 0.48,
        f"$p_t$ = 55%\n仅 {pt_stats[0.55][0]:.0%} 判阳性",
        fontsize=6.3,
        color=sp.PURPLE,
        va="top",
        ha="left",
    )

    ax.set_xlim(0, 80)
    ax.set_xlabel("模型预测风险（%）")
    ax.set_ylabel("患者占比（% / 2% 组距）")
    ax.set_title(f"预测风险分布（事件率 {prev:.0%}，$c$ = {c_val:.2f}）", loc="left")

    # 右图：模型 NB 与更优默认策略的差值 ΔNB
    ax = axes[1]
    ax.fill_between(grid * 100, nb_default, nb_mod, color=sp.FOCAL, alpha=0.16, label="相对默认策略的净获益增量 ΔNB")
    ax.plot(grid * 100, nb_mod, color=sp.FOCAL, lw=1.7, label="校准良好的模型 NB")
    ax.plot(grid * 100, nb_default, color=sp.INK2, ls="--", lw=1.2, label="更优默认策略（全治 / 全不治）")
    mask_neg = (grid >= prev) & (nb_all >= -0.025)
    ax.plot(grid[mask_neg] * 100, nb_all[mask_neg], color=sp.LIGHT, ls=":", lw=1.0)

    # p_t = 5%：间隙小，用粗竖段 + 指示箭头，避免双箭头重叠
    _, nb_m5, nb_d5, dnb5 = pt_stats[0.05]
    ax.plot([5.0, 5.0], [nb_d5, nb_m5], color=sp.GREEN, lw=2.6, solid_capstyle="butt", zorder=5)
    ax.annotate(
        f"ΔNB = {dnb5:.3f}",
        xy=(5.2, 0.5 * (nb_m5 + nb_d5)),
        xytext=(13.5, 0.178),
        fontsize=6.5,
        color=sp.GREEN,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=sp.GREEN, lw=0.85),
    )

    # p_t = 20%：峰值处双箭头 + 留白内标注
    _, nb_m20, nb_d20, dnb20 = pt_stats[0.20]
    ax.annotate(
        "",
        xy=(20.0, nb_m20),
        xytext=(20.0, nb_d20),
        arrowprops=dict(arrowstyle="<->", color=sp.CONTRAST, lw=1.4, shrinkA=0, shrinkB=0),
    )
    ax.text(
        21.8,
        0.028,
        f"峰值 ΔNB = {dnb20:.3f}",
        fontsize=6.5,
        color=sp.CONTRAST,
        va="center",
        fontweight="bold",
    )

    # p_t = 55%：右侧双箭头 + 右上方标注
    _, nb_m55, nb_d55, dnb55 = pt_stats[0.55]
    ax.annotate(
        "",
        xy=(55.0, nb_m55),
        xytext=(55.0, nb_d55),
        arrowprops=dict(arrowstyle="<->", color=sp.PURPLE, lw=1.3, shrinkA=0, shrinkB=0),
    )
    ax.annotate(
        f"ΔNB = {dnb55:.3f}",
        xy=(55.4, nb_m55),
        xytext=(52.0, 0.058),
        fontsize=6.5,
        color=sp.PURPLE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=sp.PURPLE, lw=0.85),
    )

    ax.set_xlim(0, 70)
    ax.set_ylim(-0.015, 0.228)
    ax.set_xlabel("决策阈值（%）")
    ax.set_ylabel("净获益（NB）")
    ax.legend(loc="upper right", fontsize=6.2)
    ax.set_title("阈值等于事件率时，净获益增量最大", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S16-dist-nb")


# ---------------------------------------------------------------------------
# 图 4：S16-calib-dca（16.2.1 节）
# ---------------------------------------------------------------------------
def calib_bins(y, p, n_bins=15):
    q = pd.qcut(p, n_bins, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True).mean()
    return g["p"].values, g["y"].values


def recalib_stats(y, p_hat):
    """计算整体校准截距（固定斜率为 1）与校准斜率。"""
    p_clip = np.clip(p_hat, 1e-6, 1.0 - 1e-6)
    lp = np.log(p_clip / (1.0 - p_clip))
    m_citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit()
    citl = float(m_citl.params[0])
    m_sl = sm.Logit(y, sm.add_constant(lp)).fit(disp=0)
    slope = float(m_sl.params[1])
    return citl, slope


def fig_calib_dca(seed=1604, n=120_000):
    # 事件率 20%、中等偏上区分度 c = 0.75，便于清晰展示各类校准不良跌破默认策略的区间
    eta, p1, y = simulate_calibrated_cohort(0.75, 0.20, n=n, seed=seed)
    prev = y.mean()

    # 四个模型均由 eta 严格单调递增变换得到 -> 排序完全一致 -> ROC 与 c 统计量完全相同
    p2 = expit(eta + 1.10)                           # 整体高估
    p3 = expit(eta - 1.10)                           # 整体低估
    eta4_raw = eta / 0.45                            # 过拟合（斜率 0.45），调整截距使平均预测风险 = 事件率
    c4 = solve_intercept_for_mean(eta4_raw, prev)
    p4 = expit(c4 + eta4_raw)

    models = [
        ("校准良好", p1, sp.FOCAL, "-", 1.75),
        ("整体高估 (+1.10)", p2, sp.CONTRAST, "-", 1.55),
        ("整体低估 (-1.10)", p3, sp.GREEN, "-", 1.55),
        ("过拟合 (斜率 0.45)", p4, sp.PURPLE, "--", 1.55),
    ]

    grid = np.linspace(0.01, 0.55, 109)
    _, nb_all = calc_nb(y, p1, grid)

    stats_str = []
    nbs = {}
    for name, ph, _, _, _ in models:
        c_val = roc_auc_score(y, ph)
        citl, slope = recalib_stats(y, ph)
        nb_m, _ = calc_nb(y, ph, grid)
        nbs[name] = nb_m
        worse_all = grid[(grid < prev) & (nb_m < nb_all - 5e-4)]
        worse_none = grid[(grid > prev) & (nb_m < -5e-4)]
        w_a = f"{worse_all[0]:.0%}–{worse_all[-1]:.0%}" if len(worse_all) else "无"
        w_n = f"{worse_none[0]:.0%}–{worse_none[-1]:.0%}" if len(worse_none) else "无"
        stats_str.append(
            f"{name}: c={c_val:.3f}, 均值={ph.mean():.1%}, 整体校准={citl:+.2f}, 斜率={slope:.2f}, "
            f"劣于全治={w_a}, 劣于全不治={w_n}"
        )
    print(f"[S16-calib-dca] N={n}，事件率 {prev:.1%} | " + " | ".join(stats_str))

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.95))

    # 面板 1：ROC 曲线
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=sp.LIGHT, ls="--", lw=0.9)
    for idx, (name, ph, col, ls, _) in enumerate(models):
        fpr, tpr, _ = roc_curve(y, ph)
        ax.plot(fpr, tpr, color=col, ls=ls, lw=3.2 - 0.55 * idx, alpha=0.88)
    c0 = roc_auc_score(y, p1)
    ax.text(
        0.54,
        0.22,
        f"四条曲线完全重合\n$c$ 统计量均为 {c0:.3f}",
        fontsize=6.6,
        color=sp.INK,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=sp.GRID, lw=0.7),
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("1 - 特异度（假阳性率）")
    ax.set_ylabel("灵敏度（真阳性率）")
    ax.set_title("ROC 曲线（无法识别校准不良）", loc="left")

    # 面板 2：校准曲线
    ax = axes[1]
    lim = 0.92
    ax.plot([0, lim], [0, lim], color=sp.INK2, ls="--", lw=0.9)
    for name, ph, col, ls, lw in models:
        px, py = calib_bins(y, ph, n_bins=15)
        ax.plot(px, py, color=col, ls=ls, lw=lw, marker="o", ms=2.1)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("预测风险")
    ax.set_ylabel("观测事件比例")
    ax.set_title("校准曲线（四种校准状态）", loc="left")

    # 面板 3：决策曲线
    ax = axes[2]
    ax.axhspan(-0.092, 0.0, color=sp.GRID, alpha=0.55, zorder=0)
    ax.plot(grid * 100, nb_all, color=sp.INK2, ls="--", lw=1.05, label="全部治疗")
    ax.axhline(0.0, color=sp.INK2, ls=":", lw=1.05, label="全部不治疗")
    for name, ph, col, ls, lw in models:
        ax.plot(grid * 100, nbs[name], color=col, ls=ls, lw=lw, label=name)
    ax.text(10.5, -0.048, "NB < 0\n劣于全部不治疗", fontsize=6.0, color=sp.INK2, ha="center", va="center")
    ax.set_xlim(0, 55)
    ax.set_ylim(-0.092, 0.215)
    ax.set_xlabel("决策阈值（%）")
    ax.set_ylabel("净获益（NB）")
    ax.set_title("决策曲线（校准不良可致负增益）", loc="left")

    handles, labels = axes[2].get_legend_handles_labels()
    order = [2, 3, 4, 5, 0, 1]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=3,
        fontsize=6.8,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 1.0])
    sp.save(fig, OUT / "S16-calib-dca")


if __name__ == "__main__":
    fig_loss()
    fig_testharm()
    fig_dist_nb()
    fig_calib_dca()
