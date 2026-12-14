"""N32 第 32 章统计图脚本（预测模型研究的系统综述与 meta 分析）。
在 work/ 或卷目录下运行：python3 supfig_N32.py
输出目录由环境变量 SUPFIG_OUT 指定（默认 figures/sup），同时保存 PDF 与 PNG。
图中引用的数字在运行时打印，图注以打印结果为准。

N32-euroscore-c     EuroSCORE II 23 项验证研究的 c 统计量随机效应森林图（含 95% 预测区间与 SE 恢复来源；公开数据 metamisc::EuroSCORE）
N32-euroscore-oe    EuroSCORE II 23 项验证研究的总 O:E 比随机效应森林图（含 95% 预测区间；公开数据 metamisc::EuroSCORE）
N32-ci-pi-k         置信区间与预测区间宽度随验证研究数 K 及异质性 tau 的变化（解析计算）
N32-metareg-casemix 病例构成（线性预测子标准差 / 人群平均年龄）与 c 统计量的 meta 回归气泡图（左：模拟数据；右：公开数据 metamisc::Framingham）
"""
import os
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import norm, t as student_t

# 兼容在 work/ 目录或卷目录下查找 sci_palette.py
_CANDIDATES = [
    Path("scripts"),
    Path(__file__).resolve().parent.parent / "scripts",
    (Path(__file__).resolve().parents[1] / "scripts"),
    (Path(__file__).resolve().parents[1] / "scripts"),
]
for _p in _CANDIDATES:
    if (_p / "sci_palette.py").is_file():
        sys.path.insert(0, str(_p))
        break

import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 公开汇总数据（取自 R 包 metamisc v0.4.0 内置 EuroSCORE 与 Framingham 数据集）
# ==============================================================================
# 字段：(Study, n, n_events, c_index, se_c, ci_lo, ci_hi, e_events)
EUROSCORE_DATA = [
    ("Nashef（开发拆分）", 5553, 232, 0.8095, np.nan, 0.782, 0.836, 222.00),
    ("Biancari", 1027, 28, 0.8670, np.nan, 0.798, 0.936, 46.00),
    ("Di Dedda", 1090, 41, 0.8100, np.nan, 0.740, 0.880, 34.00),
    ("Chalmers", 5576, 191, 0.7900, 0.010, np.nan, np.nan, 261.00),
    ("Grant", 23740, 746, 0.8080, 0.008, np.nan, np.nan, 809.59),
    ("Carneo", 3798, 215, 0.8500, 0.010, np.nan, np.nan, 171.00),
    ("Kunt", 428, 34, 0.7200, 0.051, np.nan, np.nan, 7.00),
    ("Kirmani", 15497, 547, 0.8180, 0.007, np.nan, np.nan, 387.00),
    ("Howell", 933, 90, 0.6700, np.nan, np.nan, np.nan, 105.00),
    ("Wang (1)", 11170, 226, 0.7200, 0.015, np.nan, np.nan, 290.00),
    ("Borde", 498, 8, 0.7200, np.nan, np.nan, np.nan, 10.00),
    ("Qadir", 2004, 76, 0.8400, np.nan, np.nan, np.nan, 74.00),
    ("Spiliopoulos", 216, 14, 0.7700, 0.067, np.nan, np.nan, 9.00),
    ("Wendt", 1066, 45, 0.7200, 0.034, np.nan, np.nan, 34.00),
    ("Laurent", 314, 18, 0.7700, 0.061, np.nan, np.nan, 7.00),
    ("Wang (2)", 818, 13, 0.6420, 0.071, np.nan, np.nan, 21.00),
    ("Nishida", 461, 33, 0.7697, np.nan, np.nan, np.nan, 34.00),
    ("Barilli (1)", 12201, 210, 0.8000, 0.015, np.nan, np.nan, 305.00),
    ("Barilli (2)", 1670, 125, 0.8200, 0.020, np.nan, np.nan, 104.00),
    ("Paparella", 6191, 300, 0.8300, 0.012, np.nan, np.nan, 272.00),
    ("Carosella", 250, 9, 0.7600, 0.056, np.nan, np.nan, 4.00),
    ("Borracci", 503, 21, 0.8560, 0.033, np.nan, np.nan, 16.00),
    ("Osnabrugge", 50588, 1071, 0.7700, 0.010, np.nan, np.nan, 1568.00),
]

# Framingham 男性外部验证公开汇总数据（17 项，剔除原开发研究 Wilson1998，取自 metamisc::Framingham）
# 字段：(AuthorYear, n, n_events, c_index, se_c, ci_lo, ci_hi, mean_age)
FRAMINGHAM_EXT = [
    ("Buitrago 2011", 201, 22, 0.630000, np.nan, 0.5200000, 0.7500000, 50.900),
    ("Comin 2007", 2447, 137, 0.679281, 0.023, 0.6325416, 0.7226817, 55.700),
    ("D'Agostino 2001a", 4705, 149, 0.750000, np.nan, np.nan, np.nan, 54.600),
    ("D'Agostino 2001b", 1428, 46, 0.670000, np.nan, np.nan, np.nan, 53.700),
    ("D'Agostino 2001c", 901, 182, 0.630000, np.nan, np.nan, np.nan, 57.600),
    ("D'Agostino 2001d", 2755, 77, 0.720000, np.nan, np.nan, np.nan, 61.900),
    ("D'Agostino 2001e", 8713, 107, 0.690000, np.nan, np.nan, np.nan, 54.100),
    ("D'Agostino 2001f", 1527, 46, 0.690000, np.nan, np.nan, np.nan, 55.400),
    ("D'Agostino 2001g", 956, 71, 0.630000, np.nan, np.nan, np.nan, 69.700),
    ("DeFilippis 2015", 1961, 164, 0.690000, 0.020, np.nan, np.nan, 61.500),
    ("Ferrario 2005", 6865, 312, 0.723000, np.nan, 0.6700000, 0.7790000, 50.800),
    ("Mainous 2007", 6239, np.nan, 0.691000, np.nan, 0.6700000, 0.7120000, 54.400),
    ("Rodondi 2012", 981, 205, 0.583000, 0.024, np.nan, np.nan, 73.613),
    ("Simmons 2008", 4513, 430, 0.710000, np.nan, 0.6900000, 0.7300000, 58.300),
    ("Suka 2001", 5611, 80, 0.710000, np.nan, np.nan, np.nan, 44.700),
    ("Vaidya 2007", 404, 81, 0.698000, 0.030, np.nan, np.nan, 45.200),
    ("Marrugat 2007", 2447, 98, 0.680000, 0.024, np.nan, np.nan, 55.700),
]


# ==============================================================================
# 统计核心：与 metamisc (v0.4.0) / metafor REML + HKSJ 严格一致
# ==============================================================================
def restore_logit_c(c, se_c, ci_lo, ci_hi, N, O):
    """按 metamisc::ccalc 优先级恢复 logit(c) 及 SE(logit(c))，返回 (theta, se, src)。"""
    z975 = norm.ppf(0.975)
    theta = float(logit(c))
    if np.isfinite(se_c):
        se = float(se_c / (c * (1.0 - c)))
        src = "SE"
    elif np.isfinite(ci_lo) and np.isfinite(ci_hi):
        se = float((logit(ci_hi) - logit(ci_lo)) / (2.0 * z975))
        src = "CI"
    else:
        n_ev = float(O)
        m_non = float(N - O)
        star = 0.5 * N - 1.0
        var_c = c * (1.0 - c) * (1.0 + star * (1.0 - c) / (2.0 - c) + star * c / (1.0 + c)) / (m_non * n_ev)
        se = float(np.sqrt(var_c) / (c * (1.0 - c)))
        src = "Newcombe"
    return theta, se, src


def rma_reml_hksj(yi, sei):
    """两阶段随机效应 meta 分析：REML 估计 tau^2 + HKSJ 95% CI + t_{K-2} 95% PI。"""
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(sei, dtype=float) ** 2
    k = len(yi)

    def neg_reml(tau2):
        w = 1.0 / (vi + tau2)
        sw = np.sum(w)
        mu = np.sum(w * yi) / sw
        return 0.5 * (np.sum(np.log(vi + tau2)) + np.log(sw) + np.sum(w * (yi - mu) ** 2))

    upper = max(2.0, 10.0 * float(np.var(yi, ddof=1)))
    res = minimize_scalar(neg_reml, bounds=(0.0, upper), method="bounded", options={"xatol": 1e-10})
    tau2 = float(res.x)
    if neg_reml(0.0) <= neg_reml(tau2) + 1e-12:
        tau2 = 0.0

    w = 1.0 / (vi + tau2)
    sw = np.sum(w)
    mu = float(np.sum(w * yi) / sw)
    se_wald = float(np.sqrt(1.0 / sw))

    # Hartung-Knapp-Sidik-Jonkman (metafor::rma test="knha")
    q_hk = float(np.sum(w * (yi - mu) ** 2) / (k - 1))
    se_hk = float(np.sqrt(q_hk / sw))
    t_ci = float(student_t.ppf(0.975, df=k - 1))
    ci_lo, ci_hi = mu - t_ci * se_hk, mu + t_ci * se_hk

    # 95% 预测区间（metamisc::valmeta 用 fit$se^2 即 se_hk^2 + tau2，配 t_{k-2}）
    t_pi = float(student_t.ppf(0.975, df=k - 2))
    pi_lo = mu - t_pi * np.sqrt(tau2 + se_hk ** 2)
    pi_hi = mu + t_pi * np.sqrt(tau2 + se_hk ** 2)

    # I^2 (Higgins & Thompson / metafor 定义)
    w0 = 1.0 / vi
    v_typ = (k - 1) * np.sum(w0) / (np.sum(w0) ** 2 - np.sum(w0 ** 2))
    i2 = 100.0 * tau2 / (tau2 + v_typ) if (tau2 + v_typ) > 0 else 0.0

    return {
        "k": k, "mu": mu, "tau2": tau2, "tau": np.sqrt(tau2), "i2": i2,
        "se_wald": se_wald, "se_hk": se_hk, "w": w / sw,
        "ci_lo": ci_lo, "ci_hi": ci_hi, "pi_lo": pi_lo, "pi_hi": pi_hi,
    }


def metareg_reml_hksj(yi, sei, xi):
    """单协变量 REML + HKSJ 随机效应 meta 回归。"""
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(sei, dtype=float) ** 2
    xi = np.asarray(xi, dtype=float)
    k = len(yi)
    X = np.column_stack([np.ones(k), xi])
    p = X.shape[1]

    def neg_reml(tau2):
        W = 1.0 / (vi + tau2)
        XtWX = X.T @ (W[:, None] * X)
        beta = np.linalg.solve(XtWX, X.T @ (W * yi))
        resid = yi - X @ beta
        sign, logdet = np.linalg.slogdet(XtWX)
        return 0.5 * (np.sum(np.log(vi + tau2)) + logdet + np.sum(W * resid ** 2))

    upper = max(2.0, 10.0 * float(np.var(yi, ddof=1)))
    res = minimize_scalar(neg_reml, bounds=(0.0, upper), method="bounded", options={"xatol": 1e-10})
    tau2 = float(res.x)
    if neg_reml(0.0) <= neg_reml(tau2) + 1e-12:
        tau2 = 0.0

    W = 1.0 / (vi + tau2)
    XtWX = X.T @ (W[:, None] * X)
    cov_wald = np.linalg.inv(XtWX)
    beta = cov_wald @ (X.T @ (W * yi))
    resid = yi - X @ beta
    q_hk = float(np.sum(W * resid ** 2) / (k - p))
    cov_hk = q_hk * cov_wald
    se_hk = np.sqrt(np.diag(cov_hk))
    t_val = beta[1] / se_hk[1]
    p_val = float(2.0 * student_t.sf(abs(t_val), df=k - p))

    # 零模型 tau2 用于 R^2
    tau2_null = rma_reml_hksj(yi, sei)["tau2"]
    r2 = max(0.0, 100.0 * (1.0 - tau2 / tau2_null)) if tau2_null > 0 else 0.0

    return {
        "k": k, "beta": beta, "se_hk": se_hk, "cov_hk": cov_hk,
        "tau2": tau2, "tau": np.sqrt(tau2), "t_val": float(t_val),
        "p_val": p_val, "df": k - p, "r2": r2, "w": W / np.sum(W),
    }


def logistic_theory_c(sd_lp, alpha=-1.9):
    """二分类 logistic 模型在 LP ~ N(alpha, sd_lp^2) 下的精确理论 c 统计量（基于模型参照值 mbc）。"""
    z = np.linspace(-6.0, 6.0, 401)
    dz = z[1] - z[0]
    w = norm.pdf(z) * dz
    p = expit(alpha + sd_lp * z)
    p_bar = np.sum(w * p)
    # P(LP_1 > LP_0 | Y_1=1, Y_0=0) = sum_{i>j} w_i p_i w_j (1-p_j) / (p_bar (1 - p_bar))
    f1 = w * p
    f0 = w * (1.0 - p)
    cdf0 = np.cumsum(f0) - 0.5 * f0  # 中点梯形法处理相等点
    return float(np.sum(f1 * cdf0) / (p_bar * (1.0 - p_bar)))


# ==============================================================================
# 图 1：N32-euroscore-c —— EuroSCORE II c 统计量森林图（含 95% 预测区间）
# ==============================================================================
def fig_euroscore_c():
    rows = []
    for name, n_tot, n_ev, c, se_c, cil, ciu, _ in EUROSCORE_DATA:
        th, se_th, src = restore_logit_c(c, se_c, cil, ciu, n_tot, n_ev)
        z975 = norm.ppf(0.975)
        c_lo = cil if np.isfinite(cil) else float(expit(th - z975 * se_th))
        c_hi = ciu if np.isfinite(ciu) else float(expit(th + z975 * se_th))
        rows.append((name, n_tot, n_ev, c, th, se_th, c_lo, c_hi, src))

    fit = rma_reml_hksj([r[4] for r in rows], [r[5] for r in rows])
    c_sum = float(expit(fit["mu"]))
    c_ci = (float(expit(fit["ci_lo"])), float(expit(fit["ci_hi"])))
    c_pi = (float(expit(fit["pi_lo"])), float(expit(fit["pi_hi"])))

    # 保持原开发研究置顶，其余 22 项按 c 统计量降序排列
    dev_row = [rows[0]]
    ext_rows = sorted(rows[1:], key=lambda r: r[3], reverse=True)
    ordered = dev_row + ext_rows
    weights_map = {rows[i][0]: fit["w"][i] for i in range(len(rows))}

    src_counts = {s: sum(1 for r in rows if r[8] == s) for s in ("SE", "CI", "Newcombe")}
    print(
        f"[N32-euroscore-c] K={fit['k']}，总患者数={sum(r[1] for r in rows)}，总事件数={sum(r[2] for r in rows)}；"
        f"单研究 c 范围 {min(r[3] for r in rows):.3f}--{max(r[3] for r in rows):.3f}；"
        f"SE 来源：直接报告 {src_counts['SE']} 项，95% CI 反推 {src_counts['CI']} 项，Newcombe 近似 {src_counts['Newcombe']} 项；"
        f"REML+HKSJ 汇总 c = {c_sum:.3f}（保留两位 {c_sum:.2f}），95% CI [{c_ci[0]:.3f}, {c_ci[1]:.3f}]，"
        f"95% PI [{c_pi[0]:.3f}, {c_pi[1]:.3f}]；logit 尺度 tau = {fit['tau']:.3f}，I^2 = {fit['i2']:.1f}%"
    )

    fig, ax = plt.subplots(figsize=(7.2, 6.1))
    k = len(ordered)
    y_studies = np.arange(k, 0, -1, dtype=float)
    y_sum = -0.55
    y_pi = -1.55

    col_map = {"SE": sp.FOCAL, "CI": sp.GREEN, "Newcombe": sp.CONTRAST}
    mk_map = {"SE": "s", "CI": "o", "Newcombe": "^"}

    # 垂直参考线与背景带
    ax.axvspan(c_pi[0], c_pi[1], color=sp.ORANGE, alpha=0.10, zorder=0)
    ax.axvline(0.5, color=sp.CONTEXT, ls=":", lw=0.8, zorder=1)
    ax.axvline(c_sum, color=sp.FOCAL, ls="--", lw=0.95, alpha=0.8, zorder=1)
    ax.axhline(k - 0.5, color=sp.GRID, ls="-", lw=0.7, zorder=1)
    ax.axhline(0.25, color=sp.INK2, ls="-", lw=0.8, zorder=1)

    for idx, r in enumerate(ordered):
        y = y_studies[idx]
        name, n_tot, n_ev, c, _, _, c_lo, c_hi, src = r
        col = col_map[src]
        w_pct = 100.0 * weights_map[name]
        ms = 3.2 + 4.8 * np.sqrt(w_pct / 6.0)
        ax.plot([c_lo, c_hi], [y, y], color=col, lw=1.05, alpha=0.85, zorder=2)
        ax.scatter([c], [y], s=ms ** 2, color=col, marker=mk_map[src], edgecolors="white", linewidths=0.4, zorder=3)
        # 右侧数值列
        ax.text(1.015, y, f"{c + 1e-9:.3f} ({c_lo:.2f}, {c_hi:.2f})", ha="left", va="center", fontsize=6.7, color=sp.INK)
        ax.text(1.245, y, f"{n_ev}/{n_tot}", ha="right", va="center", fontsize=6.5, color=sp.INK2)

    # 汇总菱形（95% CI）
    diamond_x = [c_ci[0], c_sum, c_ci[1], c_sum]
    diamond_y = [y_sum, y_sum + 0.34, y_sum, y_sum - 0.34]
    ax.add_patch(mpatches.Polygon(list(zip(diamond_x, diamond_y)), closed=True, facecolor=sp.FOCAL, edgecolor=sp.INK, lw=0.7, zorder=4))
    ax.text(1.015, y_sum, f"{c_sum:.2f} ({c_ci[0]:.2f}, {c_ci[1]:.2f})", ha="left", va="center", fontsize=7.0, fontweight="bold", color=sp.FOCAL)

    # 95% 预测区间横杠
    ax.plot([c_pi[0], c_pi[1]], [y_pi, y_pi], color=sp.CONTRAST, lw=2.1, solid_capstyle="butt", zorder=4)
    ax.plot([c_pi[0], c_pi[0]], [y_pi - 0.22, y_pi + 0.22], color=sp.CONTRAST, lw=1.5, zorder=4)
    ax.plot([c_pi[1], c_pi[1]], [y_pi - 0.22, y_pi + 0.22], color=sp.CONTRAST, lw=1.5, zorder=4)
    ax.text(1.015, y_pi, f"({c_pi[0]:.2f}, {c_pi[1]:.2f})", ha="left", va="center", fontsize=7.0, fontweight="bold", color=sp.CONTRAST)

    # 表头
    ax.text(0.47, k + 0.95, "研究", ha="right", va="bottom", fontsize=7.4, fontweight="bold", color=sp.INK)
    ax.text(1.015, k + 0.95, r"$c$ 统计量 (95% 区间)", ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=sp.INK)
    ax.text(1.245, k + 0.95, "事件/人数", ha="right", va="bottom", fontsize=7.4, fontweight="bold", color=sp.INK)

    # 坐标轴设置
    yticks = list(y_studies) + [y_sum, y_pi]
    ylabels = [r[0] for r in ordered] + [
        "随机效应汇总 (REML + HKSJ)",
        f"新场景 95% 预测区间 ($\\tau$={fit['tau']:.3f}, $I^2$={fit['i2']:.1f}%)",
    ]
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=6.8)
    ax.get_yticklabels()[-2].set_fontweight("bold")
    ax.get_yticklabels()[-2].set_color(sp.FOCAL)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(sp.CONTRAST)

    ax.set_xlim(0.48, 1.00)
    ax.set_ylim(y_pi - 0.85, k + 1.45)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel(r"$c$ 统计量（区分度）")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    # 图例放在底部空白下方或顶部
    handles = [
        plt.Line2D([], [], color=sp.FOCAL, marker="s", ls="none", ms=4.5, label="直接报告 SE（16 项）"),
        plt.Line2D([], [], color=sp.GREEN, marker="o", ls="none", ms=4.5, label="由 95% CI 反推（3 项）"),
        plt.Line2D([], [], color=sp.CONTRAST, marker="^", ls="none", ms=5.0, label="Newcombe 方法 4 近似（4 项）"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, 1.065), ncol=3, fontsize=6.7, columnspacing=1.0, handletextpad=0.35)

    fig.subplots_adjust(left=0.26, right=0.77, top=0.92, bottom=0.08)
    sp.save(fig, OUT / "N32-euroscore-c")


# ==============================================================================
# 图 2：N32-euroscore-oe —— EuroSCORE II 总 O:E 比森林图（含 95% 预测区间）
# ==============================================================================
def fig_euroscore_oe():
    rows = []
    z975 = norm.ppf(0.975)
    for name, n_tot, n_ev, _, _, _, _, e_ev in EUROSCORE_DATA:
        oe = n_ev / e_ev
        log_oe = float(np.log(oe))
        se_log = float(np.sqrt((1.0 - n_ev / n_tot) / n_ev))
        lo = float(np.exp(log_oe - z975 * se_log))
        hi = float(np.exp(log_oe + z975 * se_log))
        rows.append((name, n_tot, n_ev, e_ev, oe, log_oe, se_log, lo, hi))

    fit = rma_reml_hksj([r[5] for r in rows], [r[6] for r in rows])
    oe_sum = float(np.exp(fit["mu"]))
    oe_ci = (float(np.exp(fit["ci_lo"])), float(np.exp(fit["ci_hi"])))
    oe_pi = (float(np.exp(fit["pi_lo"])), float(np.exp(fit["pi_hi"])))

    dev_row = [rows[0]]
    ext_rows = sorted(rows[1:], key=lambda r: r[4], reverse=True)
    ordered = dev_row + ext_rows
    weights_map = {rows[i][0]: fit["w"][i] for i in range(len(rows))}

    n_over = sum(1 for r in rows if r[4] < 1.0)
    n_under = sum(1 for r in rows if r[4] > 1.0)
    print(
        f"[N32-euroscore-oe] K={fit['k']}，单研究 O:E 范围 {min(r[4] for r in rows):.2f}--{max(r[4] for r in rows):.2f} "
        f"（O:E < 1 即高估风险 {n_over} 项，O:E > 1 即低估风险 {n_under} 项）；"
        f"REML+HKSJ 汇总 O:E = {oe_sum:.2f}（{oe_sum:.3f}），95% CI [{oe_ci[0]:.2f}, {oe_ci[1]:.2f}]，"
        f"95% PI [{oe_pi[0]:.2f}, {oe_pi[1]:.2f}]；对数尺度 tau = {fit['tau']:.3f}，I^2 = {fit['i2']:.1f}%"
    )

    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    k = len(ordered)
    y_studies = np.arange(k, 0, -1, dtype=float)
    y_sum = -0.55
    y_pi = -1.55

    # 预测区间淡橙底带与参考线
    ax.axvspan(oe_pi[0], oe_pi[1], color=sp.ORANGE, alpha=0.10, zorder=0)
    ax.axvline(1.0, color=sp.INK2, ls="-", lw=0.95, zorder=1)
    ax.axvline(oe_sum, color=sp.FOCAL, ls="--", lw=0.95, alpha=0.85, zorder=1)
    ax.axhline(k - 0.5, color=sp.GRID, ls="-", lw=0.7, zorder=1)
    ax.axhline(0.25, color=sp.INK2, ls="-", lw=0.8, zorder=1)

    xmax_plot = 7.2
    for idx, r in enumerate(ordered):
        y = y_studies[idx]
        name, n_tot, n_ev, e_ev, oe, _, _, lo, hi = r
        w_pct = 100.0 * weights_map[name]
        ms = 3.2 + 4.8 * np.sqrt(w_pct / 5.0)
        col = sp.FOCAL if lo <= 1.0 <= hi else (sp.CONTRAST if oe > 1.0 else sp.GREEN)
        hi_clip = min(hi, xmax_plot)
        ax.plot([max(lo, 0.25), hi_clip], [y, y], color=col, lw=1.05, alpha=0.85, zorder=2)
        if hi > xmax_plot:
            ax.annotate("", xy=(xmax_plot + 0.15, y), xytext=(xmax_plot - 0.3, y),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.05), zorder=3)
        ax.scatter([oe], [y], s=ms ** 2, color=col, marker="s", edgecolors="white", linewidths=0.4, zorder=3)
        ax.text(8.1, y, f"{oe:.2f} ({lo:.2f}, {hi:.2f})", ha="left", va="center", fontsize=6.7, color=sp.INK)
        ax.text(44.0, y, f"{n_ev:.0f}/{e_ev:.0f}", ha="right", va="center", fontsize=6.5, color=sp.INK2)

    # 汇总菱形与预测区间
    diamond_x = [oe_ci[0], oe_sum, oe_ci[1], oe_sum]
    diamond_y = [y_sum, y_sum + 0.34, y_sum, y_sum - 0.34]
    ax.add_patch(mpatches.Polygon(list(zip(diamond_x, diamond_y)), closed=True, facecolor=sp.FOCAL, edgecolor=sp.INK, lw=0.7, zorder=4))
    ax.text(8.1, y_sum, f"{oe_sum:.2f} ({oe_ci[0]:.2f}, {oe_ci[1]:.2f})", ha="left", va="center", fontsize=7.0, fontweight="bold", color=sp.FOCAL)

    ax.plot([oe_pi[0], oe_pi[1]], [y_pi, y_pi], color=sp.CONTRAST, lw=2.1, solid_capstyle="butt", zorder=4)
    ax.plot([oe_pi[0], oe_pi[0]], [y_pi - 0.22, y_pi + 0.22], color=sp.CONTRAST, lw=1.5, zorder=4)
    ax.plot([oe_pi[1], oe_pi[1]], [y_pi - 0.22, y_pi + 0.22], color=sp.CONTRAST, lw=1.5, zorder=4)
    ax.text(8.1, y_pi, f"({oe_pi[0]:.2f}, {oe_pi[1]:.2f})", ha="left", va="center", fontsize=7.0, fontweight="bold", color=sp.CONTRAST)

    ax.set_xscale("log")
    ax.set_xlim(0.24, 7.6)
    ax.set_ylim(y_pi - 0.9, k + 1.55)
    ax.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0, 7.0])
    ax.set_xticklabels(["0.25", "0.5", "1.0", "2.0", "4.0", "7.0"])
    ax.minorticks_off()

    # 方向语义提示与列标题
    ax.text(0.54, k + 0.92, "← 模型高估死亡风险", ha="center", va="bottom", fontsize=6.7, color=sp.GREEN)
    ax.text(2.55, k + 0.92, "模型低估死亡风险 →", ha="center", va="bottom", fontsize=6.7, color=sp.CONTRAST)
    ax.text(8.1, k + 0.92, "O:E (95% 区间)", ha="left", va="bottom", fontsize=7.3, fontweight="bold", color=sp.INK)
    ax.text(44.0, k + 0.92, "观测/期望", ha="right", va="bottom", fontsize=7.3, fontweight="bold", color=sp.INK)

    yticks = list(y_studies) + [y_sum, y_pi]
    ylabels = [r[0] for r in ordered] + [
        "随机效应汇总 (REML + HKSJ)",
        f"新场景 95% 预测区间 ($\\tau$={fit['tau']:.3f}, $I^2$={fit['i2']:.1f}%)",
    ]
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=6.8)
    ax.get_yticklabels()[-2].set_fontweight("bold")
    ax.get_yticklabels()[-2].set_color(sp.FOCAL)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(sp.CONTRAST)

    ax.set_xlabel("总 O:E 比（对数刻度，1.0 表示平均无偏）")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    handles = [
        plt.Line2D([], [], color=sp.GREEN, marker="s", ls="none", ms=4.5, label="95% CI < 1（高估风险）"),
        plt.Line2D([], [], color=sp.FOCAL, marker="s", ls="none", ms=4.5, label="95% CI 跨越 1"),
        plt.Line2D([], [], color=sp.CONTRAST, marker="s", ls="none", ms=4.5, label="95% CI > 1（低估风险）"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 1.068), ncol=3, fontsize=6.6, columnspacing=0.9, handletextpad=0.35)

    fig.subplots_adjust(left=0.25, right=0.69, top=0.91, bottom=0.08)
    sp.save(fig, OUT / "N32-euroscore-oe")


# ==============================================================================
# 图 3：N32-ci-pi-k —— 置信区间与预测区间随验证研究数 K 变化（解析计算）
# ==============================================================================
def fig_ci_pi_k():
    mu_true = float(logit(0.79))
    s_i = 0.10  # 典型单研究 logit(c) 抽样标准误（约相当于 150--200 例事件）
    K_vals = np.arange(3, 51)
    taus = [0.12, 0.265]
    titles = [
        r"A. 中低异质性（$\tau = 0.12$）",
        r"B. 较高异质性（$\tau = 0.265$，参照 EuroSCORE II）",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), sharey=True)

    for ax, tau, title in zip(axes, taus, titles):
        se_mu = np.sqrt((tau ** 2 + s_i ** 2) / K_vals)
        t_ci = student_t.ppf(0.975, df=K_vals - 1)
        t_pi = student_t.ppf(0.975, df=K_vals - 2)

        ci_lo = expit(mu_true - t_ci * se_mu)
        ci_hi = expit(mu_true + t_ci * se_mu)
        pi_lo = expit(mu_true - t_pi * np.sqrt(tau ** 2 + se_mu ** 2))
        pi_hi = expit(mu_true + t_pi * np.sqrt(tau ** 2 + se_mu ** 2))
        asym_lo = float(expit(mu_true - 1.96 * tau))
        asym_hi = float(expit(mu_true + 1.96 * tau))

        # 关键点打印（K = 3, 5, 10, 23, 50）
        pts = {}
        for k_ref in (3, 5, 10, 23, 50):
            j = k_ref - 3
            pts[k_ref] = (ci_lo[j], ci_hi[j], pi_lo[j], pi_hi[j])
        print(
            f"[N32-ci-pi-k] tau={tau:.3f}（渐近 PI 界限 [{asym_lo:.3f}, {asym_hi:.3f}]，宽 {asym_hi - asym_lo:.3f}）："
            + "；".join(
                f"K={kr}: CI=[{v[0]:.3f},{v[1]:.3f}](宽{v[1]-v[0]:.3f}), PI=[{v[2]:.3f},{v[3]:.3f}](宽{v[3]-v[2]:.3f})"
                for kr, v in pts.items()
            )
        )

        ax.fill_between(K_vals, pi_lo, pi_hi, color=sp.CONTRAST, alpha=0.16, label="95% 预测区间 (PI)")
        ax.plot(K_vals, pi_lo, color=sp.CONTRAST, lw=1.35, ls="--")
        ax.plot(K_vals, pi_hi, color=sp.CONTRAST, lw=1.35, ls="--")

        ax.fill_between(K_vals, ci_lo, ci_hi, color=sp.FOCAL, alpha=0.35, label="95% 置信区间 (CI)")
        ax.plot(K_vals, ci_lo, color=sp.FOCAL, lw=1.2)
        ax.plot(K_vals, ci_hi, color=sp.FOCAL, lw=1.2)

        ax.axhline(0.79, color=sp.INK, lw=0.9, ls="-", alpha=0.8)
        ax.axhline(asym_lo, color=sp.INK2, lw=0.85, ls=":")
        ax.axhline(asym_hi, color=sp.INK2, lw=0.85, ls=":")

        # 标注渐近 PI 界限与 K=50 宽度
        ax.text(49.5, asym_hi + 0.015, f"渐近 PI 上限 {asym_hi:.2f}", ha="right", va="bottom", fontsize=6.4, color=sp.INK2)
        ax.text(49.5, asym_lo - 0.016, f"渐近 PI 下限 {asym_lo:.2f}", ha="right", va="top", fontsize=6.4, color=sp.INK2)

        # 在 K=3 处标出自由度极小导致的 PI 急剧膨胀
        if tau > 0.2:
            ax.annotate(
                f"$K=3$ 时 $t_1=12.7$\nPI 下限低至 {pts[3][2]:.3f}",
                xy=(3.15, 0.23), xytext=(10.5, 0.31),
                fontsize=6.4, color=sp.CONTRAST,
                arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.85),
                bbox=dict(fc="white", ec="none", alpha=0.92, pad=1.0),
            )
            ax.annotate(
                f"$K=50$：CI 宽 {pts[50][1]-pts[50][0]:.3f}\nPI 宽 {pts[50][3]-pts[50][2]:.3f}",
                xy=(48, 0.79), xytext=(22, 0.48),
                fontsize=6.4, color=sp.FOCAL,
                bbox=dict(fc="white", ec=sp.GRID, lw=0.6, pad=2.0),
            )
        else:
            ax.annotate(
                f"$K=50$：CI 宽 {pts[50][1]-pts[50][0]:.3f}\nPI 宽 {pts[50][3]-pts[50][2]:.3f}",
                xy=(48, 0.79), xytext=(22, 0.54),
                fontsize=6.4, color=sp.FOCAL,
                bbox=dict(fc="white", ec=sp.GRID, lw=0.6, pad=2.0),
            )

        ax.set_xlim(2, 51)
        ax.set_ylim(0.20, 1.01)
        ax.set_xticks([3, 10, 20, 30, 40, 50])
        ax.set_xlabel(r"纳入验证研究数 $K$")
        ax.set_title(title, loc="left")

    axes[0].set_ylabel(r"$c$ 统计量（真均值 $= 0.79$）")
    axes[0].legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    fig.tight_layout(w_pad=1.0)
    sp.save(fig, OUT / "N32-ci-pi-k")


# ==============================================================================
# 图 4：N32-metareg-casemix —— 病例构成与 c 统计量的 meta 回归气泡图（模拟 + 公开数据）
# ==============================================================================
def fig_metareg_casemix(seed=3207):
    rng = np.random.default_rng(seed)
    # --- 左面板：模拟 25 项外部验证研究，同一完美校准模型（真实斜率 b=1），仅 SD(LP) 不同 ---
    k_sim = 25
    sd_lp = np.linspace(0.50, 1.80, k_sim) + rng.normal(0.0, 0.04, size=k_sim)
    sd_lp = np.clip(sd_lp, 0.48, 1.85)
    n_sim = rng.integers(350, 3200, size=k_sim)
    # 设定真实 logistic 结局率约 15%（截距随 SD(LP) 固定 -1.9）
    c_obs = np.empty(k_sim)
    se_logit_obs = np.empty(k_sim)
    for i in range(k_sim):
        lp = rng.normal(0.0, sd_lp[i], size=n_sim[i])
        prob = expit(-1.9 + lp)
        y = rng.binomial(1, prob)
        # 精确 Mann-Whitney c 统计量
        lp1 = lp[y == 1]
        lp0 = lp[y == 0]
        # 高效秩次法计算 c
        order = np.argsort(lp)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(lp) + 1)
        n1, n0 = len(lp1), len(lp0)
        c_val = (np.sum(ranks[y == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0)
        c_obs[i] = c_val
        _, se_th, _ = restore_logit_c(c_val, np.nan, np.nan, np.nan, n_sim[i], n1)
        se_logit_obs[i] = se_th

    y_logit_sim = logit(c_obs)
    mr_sim = metareg_reml_hksj(y_logit_sim, se_logit_obs, sd_lp)
    mr_sim_null = rma_reml_hksj(y_logit_sim, se_logit_obs)

    x_grid_sim = np.linspace(0.45, 1.88, 200)
    Xg = np.column_stack([np.ones_like(x_grid_sim), x_grid_sim])
    pred_sim = Xg @ mr_sim["beta"]
    se_pred_sim = np.sqrt(np.einsum("ij,jk,ik->i", Xg, mr_sim["cov_hk"], Xg))
    t_sim = float(student_t.ppf(0.975, df=mr_sim["df"]))
    c_hat_sim = expit(pred_sim)
    c_lo_sim = expit(pred_sim - t_sim * se_pred_sim)
    c_hi_sim = expit(pred_sim + t_sim * se_pred_sim)
    c_theory = np.array([logistic_theory_c(s, alpha=-1.9) for s in x_grid_sim])

    print(
        f"[N32-metareg-casemix 左图模拟] K={k_sim}，无协变量 tau={mr_sim_null['tau']:.3f} (I^2={mr_sim_null['i2']:.1f}%)；"
        f"纳入 SD(LP) 后斜率={mr_sim['beta'][1]:.3f} (SE={mr_sim['se_hk'][1]:.3f}, P={mr_sim['p_val']:.2e})，"
        f"残余 tau={mr_sim['tau']:.3f}，解释异质性 R^2={mr_sim['r2']:.1f}%；"
        f"拟合 c 从 SD(LP)=0.50 处的 {expit(mr_sim['beta'][0] + mr_sim['beta'][1]*0.50):.2f} "
        f"升至 SD(LP)=1.80 处的 {expit(mr_sim['beta'][0] + mr_sim['beta'][1]*1.80):.2f}"
    )

    # --- 右面板：Framingham 17 项男性外部验证（metamisc::Framingham）---
    th_f, se_f, age_f, c_f = [], [], [], []
    for _, n_tot, n_ev, c, se_c, cil, ciu, age in FRAMINGHAM_EXT:
        th, se_th, _ = restore_logit_c(c, se_c, cil, ciu, n_tot, n_ev)
        th_f.append(th)
        se_f.append(se_th)
        age_f.append(age)
        c_f.append(c)
    th_f = np.array(th_f)
    se_f = np.array(se_f)
    age_f = np.array(age_f)
    c_f = np.array(c_f)

    mr_f = metareg_reml_hksj(th_f, se_f, age_f)
    mr_f_null = rma_reml_hksj(th_f, se_f)
    x_grid_f = np.linspace(43.0, 75.5, 200)
    Xgf = np.column_stack([np.ones_like(x_grid_f), x_grid_f])
    pred_f = Xgf @ mr_f["beta"]
    se_pred_f = np.sqrt(np.einsum("ij,jk,ik->i", Xgf, mr_f["cov_hk"], Xgf))
    t_f = float(student_t.ppf(0.975, df=mr_f["df"]))
    c_hat_f = expit(pred_f)
    c_lo_f = expit(pred_f - t_f * se_pred_f)
    c_hi_f = expit(pred_f + t_f * se_pred_f)

    print(
        f"[N32-metareg-casemix 右图Framingham] K={mr_f['k']}（剔除原开发研究），"
        f"平均年龄范围 {age_f.min():.1f}--{age_f.max():.1f} 岁；"
        f"无协变量 tau={mr_f_null['tau']:.3f} (I^2={mr_f_null['i2']:.1f}%)；"
        f"平均年龄斜率={mr_f['beta'][1]:.4f}/岁 (SE={mr_f['se_hk'][1]:.4f}, P={mr_f['p_val']:.4f})，"
        f"残余 tau={mr_f['tau']:.3f}，解释异质性 R^2={mr_f['r2']:.1f}%；"
        f"拟合 c 从 45 岁处的 {expit(mr_f['beta'][0] + mr_f['beta'][1]*45):.2f} "
        f"降至 74 岁处的 {expit(mr_f['beta'][0] + mr_f['beta'][1]*74):.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))

    # 左面板
    ax = axes[0]
    sizes_sim = 18.0 + 180.0 * (mr_sim["w"] / mr_sim["w"].max())
    ax.fill_between(x_grid_sim, c_lo_sim, c_hi_sim, color=sp.FOCAL, alpha=0.18, zorder=1)
    ax.plot(x_grid_sim, c_hat_sim, color=sp.FOCAL, lw=1.7, zorder=3, label="REML meta 回归 (95% CI)")
    ax.plot(x_grid_sim, c_theory, color=sp.CONTRAST, lw=1.35, ls="--", zorder=3, label="基于模型理论曲线 (mbc)")
    ax.scatter(sd_lp, c_obs, s=sizes_sim, color=sp.FOCAL, alpha=0.58, edgecolors=sp.INK, linewidths=0.5, zorder=4)
    ax.text(
        0.96, 0.06,
        f"logit($c$) 斜率 $= {mr_sim['beta'][1]:+.2f}$ ($P < 0.001$)\n"
        f"解释异质性 $R^2 = {mr_sim['r2']:.1f}\\%$\n"
        f"残余 $\\tau = {mr_sim['tau']:.3f}$（原 {mr_sim_null['tau']:.3f}）",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4, color=sp.INK,
        bbox=dict(fc="white", ec=sp.GRID, lw=0.6, pad=2.5),
    )
    ax.set_xlim(0.42, 1.90)
    ax.set_ylim(0.54, 0.92)
    ax.set_xlabel(r"线性预测子标准差 $\mathrm{SD}(\mathrm{LP})$")
    ax.set_ylabel(r"$c$ 统计量")
    ax.set_title("A. 模拟：相同模型在不同病例构成下", loc="left")
    ax.legend(loc="upper left", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

    # 右面板
    ax = axes[1]
    sizes_f = 18.0 + 180.0 * (mr_f["w"] / mr_f["w"].max())
    ax.fill_between(x_grid_f, c_lo_f, c_hi_f, color=sp.FOCAL, alpha=0.18, zorder=1)
    ax.plot(x_grid_f, c_hat_f, color=sp.FOCAL, lw=1.7, zorder=3, label="REML meta 回归 (95% CI)")
    ax.scatter(age_f, c_f, s=sizes_f, color=sp.CONTRAST, alpha=0.62, edgecolors=sp.INK, linewidths=0.5, zorder=4)

    # 标出高龄窄谱典型研究（放置于下方空白，图例置于左上空白，绝不重叠）
    idx_rod = int(np.argmax(age_f))
    ax.annotate(
        "Rodondi 2012\n(均龄 73.6, SD 2.9)",
        xy=(age_f[idx_rod], c_f[idx_rod]), xytext=(53.0, 0.558),
        fontsize=6.2, color=sp.INK,
        arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.8),
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=0.8),
    )
    ax.text(
        0.96, 0.94,
        f"logit($c$) 斜率 $= {mr_f['beta'][1]:+.4f}$ / 岁\n"
        f"$P = {mr_f['p_val']:.3f}$，$R^2 = {mr_f['r2']:.1f}\\%$\n"
        f"残余 $\\tau = {mr_f['tau']:.3f}$（原 {mr_f_null['tau']:.3f}）",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.4, color=sp.INK,
        bbox=dict(fc="white", ec=sp.GRID, lw=0.6, pad=2.5),
    )
    ax.set_xlim(42.5, 76.0)
    ax.set_ylim(0.54, 0.80)
    ax.set_xlabel("研究人群平均年龄（岁）")
    ax.set_ylabel(r"$c$ 统计量")
    ax.set_title("B. 实证：Framingham 男性外部验证", loc="left")
    ax.legend(loc="upper left", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "N32-metareg-casemix")


def main():
    fig_euroscore_c()
    fig_euroscore_oe()
    fig_ci_pi_k()
    fig_metareg_casemix()


if __name__ == "__main__":
    main()
