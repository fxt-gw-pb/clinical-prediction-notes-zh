"""N25 第 25 章《样本量：模型开发与外部验证》统计图脚本。
运行方式（在卷目录下）：
    MPLCONFIGDIR=/tmp/mpl python3 supfig_N25.py

输出目录：卷目录下 figures/sup/（同时保存矢量 PDF 与 170 dpi PNG 预览）。
图中引用的所有关键数字在运行时打印，图注与正文须与打印结果完全一致。

图清单：
  N25-dev-criteria      二分类模型开发四条准则所需样本量随候选参数个数的变化（解析计算）
  N25-implied-epv       满足开发准则时的隐含最小每参数事件数（EPP）等高线与主导准则分区（解析计算）
  N25-assurance-indiv   一般框架下的校准斜率保障度与个体预测风险不确定区间宽度（Fisher 单位信息矩阵分解与模拟）
  N25-extval-ci         外部验证四个核心性能指标的 95% 置信区间宽度随验证事件数的变化（解析计算）
  N25-lp-sd             线性预测子标准差（病例构成异质性）对校准斜率标准误与验证样本量的影响（解析计算）
"""
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import norm

# 加载本讲义卷四统一配色与字体模块（带自包含回退）
_PALETTE_DIR = (Path(__file__).resolve().parents[1] / "scripts")
if _PALETTE_DIR.is_dir():
    sys.path.insert(0, str(_PALETTE_DIR))
import sci_palette as sp  # noqa: E402

sp.apply(font_size=8.5)
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 辅助函数：二分类开发四准则与外部验证解析公式
# =============================================================================

def max_r2cs_bin(phi: float) -> float:
    """二分类结局 Cox-Snell R^2 的理论上界 max(R^2_CS)。"""
    lnL_null_per_n = phi * math.log(phi) + (1.0 - phi) * math.log(1.0 - phi)
    return 1.0 - math.exp(2.0 * lnL_null_per_n)


def dev_bin_four_criteria(phi: float, r2cs: float, P: float,
                          S_target: float = 0.90,
                          delta_risk: float = 0.05,
                          delta_r2: float = 0.05,
                          mape_target: float = 0.05):
    """返回二分类模型开发四条准则各自所需样本量 (n1_risk, n2_mape, n3_shrink, n4_r2diff, n_final)。"""
    # 准则 1：总体风险 95% CI 误差限 <= delta_risk
    n1 = math.ceil((1.96 / delta_risk) ** 2 * phi * (1.0 - phi))
    # 准则 2：平均绝对预测误差 MAPE <= mape_target（Riley 2020 BMJ / van Smeden 2019）
    n2 = math.ceil(
        math.exp(
            (-0.508 + 0.259 * math.log(phi) + 0.504 * math.log(P) - math.log(mape_target))
            / 0.544
        )
    )
    # 准则 3：均匀收缩因子 S >= S_target
    n3 = math.ceil(P / ((S_target - 1.0) * math.log(1.0 - r2cs / S_target)))
    # 准则 4：表观与校正 Nagelkerke R^2 差值 <= delta_r2
    rmax = max_r2cs_bin(phi)
    S4 = r2cs / (r2cs + delta_r2 * rmax)
    n4 = math.ceil(P / ((S4 - 1.0) * math.log(1.0 - r2cs / S4)))
    return n1, n2, n3, n4, max(n1, n2, n3, n4), S4, rmax


# 64 点 Gauss-Hermite 积分节点（用于正态 LP 下精确计算信息矩阵与灵敏度/特异度）
_GH_X, _GH_W = hermgauss(64)
_GH_Z = np.sqrt(2.0) * _GH_X
_GH_P = _GH_W / np.sqrt(np.pi)


def solve_lp_mean(phi: float, sigma: float) -> float:
    """给定 LP ~ N(mu, sigma^2)，求使 E[expit(LP)] = phi 的精确均值 mu。"""
    def obj(mu):
        return float(np.sum(_GH_P * expit(mu + sigma * _GH_Z)) - phi)
    return brentq(obj, -25.0, 25.0, xtol=1e-12)


def cslope_unit_info_normal(phi: float, sigma: float, alpha: float = 0.0, beta: float = 1.0):
    """正态线性预测子 LP ~ N(mu, sigma^2) 下校准模型单位信息矩阵分量与单位方差。"""
    mu = solve_lp_mean(phi, sigma)
    lp = mu + sigma * _GH_Z
    p = expit(alpha + beta * lp)
    w = p * (1.0 - p)
    I_a = float(np.sum(_GH_P * w))
    I_ab = float(np.sum(_GH_P * lp * w))
    I_b = float(np.sum(_GH_P * (lp ** 2) * w))
    det = I_a * I_b - I_ab ** 2
    var_beta_unit = I_a / det  # SE(beta)^2 = var_beta_unit / N
    return mu, I_a, I_ab, I_b, var_beta_unit


def cstat_from_normal_lp(phi: float, sigma: float, n_grid: int = 2000) -> float:
    """数值积分求 LP ~ N(mu, sigma^2) 且 Y|LP ~ Bern(expit(LP)) 时的理论 c 统计量。"""
    mu = solve_lp_mean(phi, sigma)
    z = np.linspace(-6.5, 6.5, n_grid)
    dz = z[1] - z[0]
    fz = norm.pdf(z)
    p = expit(mu + sigma * z)
    f_case = p * fz / phi
    f_ctrl = (1.0 - p) * fz / (1.0 - phi)
    F_ctrl = np.cumsum(f_ctrl) * dz
    # c = P(LP_1 > LP_0) = int f_case(z) F_ctrl(z) dz
    return float(np.sum(f_case * F_ctrl) * dz)


def se_cstat_newcombe(N: float, phi: float, C: float) -> float:
    """Newcombe (2006) / Riley (2021) 非参数 c 统计量标准误近似公式。"""
    num = C * (1.0 - C) * (
        1.0 + (N / 2.0 - 1.0) * (1.0 - C) / (2.0 - C) + (N / 2.0 - 1.0) * C / (1.0 + C)
    )
    den = (N ** 2) * phi * (1.0 - phi)
    return math.sqrt(num / den)


def sens_spec_normal_lp(phi: float, sigma: float, pt: float):
    """在完美校准的 LP ~ N(mu, sigma^2) 下求阈值 pt 处的理论灵敏度、特异度与标准化净获益。"""
    mu = solve_lp_mean(phi, sigma)
    z = np.linspace(-7.0, 7.0, 4000)
    dz = z[1] - z[0]
    fz = norm.pdf(z)
    p = expit(mu + sigma * z)
    pos = (p >= pt).astype(float)
    se = float(np.sum(pos * p * fz) * dz / phi)
    sp_val = float(np.sum((1.0 - pos) * (1.0 - p) * fz) * dz / (1.0 - phi))
    w = ((1.0 - phi) / phi) * (pt / (1.0 - pt))
    snb = se - w * (1.0 - sp_val)
    return se, sp_val, w, snb


def se_snb_marsh(N: float, phi: float, se: float, sp_val: float, pt: float) -> float:
    """Marsh et al. (2020) / Riley (2021) 标准化净获益标准误公式。"""
    w = ((1.0 - phi) / phi) * (pt / (1.0 - pt))
    v = (
        se * (1.0 - se) / phi
        + (w ** 2) * sp_val * (1.0 - sp_val) / (1.0 - phi)
        + (w ** 2) * ((1.0 - sp_val) ** 2) / (phi * (1.0 - phi))
    )
    return math.sqrt(v / N)


# =============================================================================
# 图 1：N25-dev-criteria（四条开发准则所需样本量随参数个数 P 变化）
# =============================================================================
def fig_dev_criteria():
    print("\n=== 图 1: N25-dev-criteria ===")
    phi = 0.174
    rmax = max_r2cs_bin(phi)
    P_vals = np.arange(2, 36)

    panels = [
        ("A. 保守预期性能（$R^2_{\\mathrm{Nag}} = 0.15$，$R^2_{\\mathrm{CS,adj}} = 0.090$）", 0.15 * rmax),
        ("B. 较强预期性能（$R^2_{\\mathrm{Nag}} = 0.48$，$R^2_{\\mathrm{CS,adj}} = 0.288$）", 0.288),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.15), constrained_layout=True)

    for idx, (ax, (title, r2cs)) in enumerate(zip(axes, panels)):
        n1s, n2s, n3s, n4s, nmaxs = [], [], [], [], []
        for P in P_vals:
            n1, n2, n3, n4, nf, S4, _ = dev_bin_four_criteria(phi, r2cs, float(P))
            n1s.append(n1)
            n2s.append(n2)
            n3s.append(n3)
            n4s.append(n4)
            nmaxs.append(nf)

        ax.plot(P_vals, nmaxs, color=sp.VERMILLION, ls="-", lw=4.8, alpha=0.25, zorder=1, label="最终最小样本量（取最大值）")
        ax.plot(P_vals, n1s, color=sp.CONTEXT, ls="--", lw=1.2, zorder=3, label="准则 1：总体风险精度（$\\delta=0.05$）")
        ax.plot(P_vals, n2s, color=sp.ORANGE, ls="-.", lw=1.5, zorder=3, label="准则 2：$\\mathrm{MAPE} \\leq 0.05$")
        ax.plot(P_vals, n3s, color=sp.BLUE, ls="-", lw=1.5, zorder=4, label="准则 3：均匀收缩（$S \\geq 0.90$）")
        ax.plot(P_vals, n4s, color=sp.GREEN, ls=":", lw=1.7, zorder=4, label="准则 4：Nagelkerke $R^2$ 乐观度 $\\leq 0.05$")

        # 标出算例 P = 24
        res24 = dev_bin_four_criteria(phi, r2cs, 24.0)
        ax.axvline(24, color=sp.LIGHT, ls="--", lw=0.8, zorder=1)
        ax.scatter([24], [res24[4]], color=sp.VERMILLION, s=26, zorder=5)

        if idx == 0:
            ax.annotate(
                f"$P=24$：$n_{{\\min}}={res24[4]}$\n（准则 3 主导）",
                xy=(24, res24[4]),
                xytext=(10.5, res24[4] + 420),
                fontsize=7.5,
                color=sp.INK,
                arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.7),
            )
            ax.set_ylim(0, 3600)
        else:
            ax.annotate(
                f"$P=24$：$n_2={res24[1]}$（MAPE）\n$n_4={res24[3]}$，$n_3={res24[2]}$，$n_1={res24[0]}$",
                xy=(24, res24[4]),
                xytext=(5.5, 1020),
                fontsize=7.5,
                color=sp.INK,
                arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.7),
            )
            ax.set_ylim(0, 1320)

        ax.set_title(title, loc="left", pad=6)
        ax.set_xlabel("候选预测因子参数个数 $P$")
        ax.set_ylabel("所需开发样本量 $n$")
        ax.set_xlim(2, 35)

        # 打印关键数值
        print(
            f"Panel {idx+1} (phi={phi}, r2cs={r2cs:.4f}, rmax={rmax:.4f}, S4={res24[5]:.4f}):"
        )
        for p_chk in [2, 5, 10, 24, 30]:
            c = dev_bin_four_criteria(phi, r2cs, float(p_chk))
            print(
                f"  P={p_chk:2d}: n1={c[0]:4d}, n2(MAPE)={c[1]:4d}, n3(S>=0.9)={c[2]:4d}, "
                f"n4(R2diff)={c[3]:4d}, n_min={c[4]:4d}, EPP={c[4]*phi/p_chk:.2f}"
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.14), fontsize=7.6)
    sp.save(fig, OUT / "N25-dev-criteria")


# =============================================================================
# 图 2：N25-implied-epv（隐含最小 EPP 等高线与主导准则分区）
# =============================================================================
def fig_implied_epv():
    print("\n=== 图 2: N25-implied-epv ===")
    P_fixed = 15.0
    phis = np.linspace(0.02, 0.50, 120)
    r2nags = np.linspace(0.10, 0.65, 120)
    PHI, R2N = np.meshgrid(phis, r2nags)
    EPP = np.zeros_like(PHI)
    BIND = np.zeros_like(PHI, dtype=int)  # 0:总体风险, 1:MAPE, 2:收缩S>=0.9, 3:Nagelkerke R2

    for i in range(PHI.shape[0]):
        for j in range(PHI.shape[1]):
            phi = float(PHI[i, j])
            r2nag = float(R2N[i, j])
            r2cs = r2nag * max_r2cs_bin(phi)
            n1, n2, n3, n4, nf, _, _ = dev_bin_four_criteria(phi, r2cs, P_fixed)
            EPP[i, j] = nf * phi / P_fixed
            BIND[i, j] = int(np.argmax([n1, n2, n3, n4]))

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.2), constrained_layout=True)

    # Panel A: EPP 等高线
    ax = axes[0]
    levels_fill = [0, 4, 6, 8, 10, 15, 20, 30, 45, 70]
    cf = ax.contourf(PHI, R2N, np.clip(EPP, 0, 70), levels=levels_fill, cmap="viridis", norm=BoundaryNorm(levels_fill, ncolors=256, extend="max"), extend="max", alpha=0.92)
    cs = ax.contour(PHI, R2N, EPP, levels=[5, 8, 15, 25, 40], colors="white", linewidths=0.75, alpha=0.9)
    ax.clabel(cs, fmt="%d", fontsize=7, inline=True)
    # 醒目标出 EPP = 10 与 EPP = 20
    cs10 = ax.contour(PHI, R2N, EPP, levels=[10], colors=[sp.VERMILLION], linewidths=1.8)
    ax.clabel(cs10, fmt="EPP=%d", fontsize=7.5, inline=True)
    cs20 = ax.contour(PHI, R2N, EPP, levels=[20], colors=[sp.ORANGE], linewidths=1.4, linestyles="--")
    ax.clabel(cs20, fmt="EPP=%d", fontsize=7.2, inline=True)
    cb = fig.colorbar(cf, ax=ax, shrink=0.92, pad=0.02)
    cb.set_label("隐含最小 EPP", fontsize=7.8)
    cb.ax.tick_params(labelsize=7.2)
    ax.set_title("A. 隐含最小 EPP 等高线（$P=15$）", loc="left", pad=6)
    ax.set_xlabel("预期结局比例 $\\phi$")
    ax.set_ylabel("预期 Nagelkerke $R^2$")

    # Panel B: 主导准则分区
    ax2 = axes[1]
    cmap_bind = ListedColormap([sp.LIGHT, sp.ORANGE, sp.BLUE, sp.GREEN])
    norm_bind = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_bind.N)
    ax2.pcolormesh(PHI, R2N, BIND, cmap=cmap_bind, norm=norm_bind, shading="auto", alpha=0.72)
    # 叠加 EPP = 10 轮廓线便于对照
    ax2.contour(PHI, R2N, EPP, levels=[10], colors=[sp.INK], linewidths=1.35, linestyles="--")
    ax2.text(0.24, 0.145, "准则 3 主导\n（$S \\geq 0.90$）", color="white", fontsize=8, fontweight="bold", ha="center")
    ax2.text(0.38, 0.34, "准则 2 主导\n（$\\mathrm{MAPE} \\leq 0.05$）", color=sp.INK, fontsize=8, fontweight="bold", ha="center")
    ax2.text(0.078, 0.55, "准则 4\n主导", color="white", fontsize=7.8, fontweight="bold", ha="center")
    ax2.annotate(
        "$\\mathrm{EPP}=10$ 边界",
        xy=(0.142, 0.205),
        xytext=(0.032, 0.35),
        fontsize=7.3,
        color="white",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="white", lw=0.9),
    )
    legend_patches = [
        Patch(facecolor=sp.BLUE, alpha=0.72, label="准则 3：均匀收缩 $S\\geq 0.90$"),
        Patch(facecolor=sp.ORANGE, alpha=0.72, label="准则 2：$\\mathrm{MAPE}\\leq 0.05$"),
        Patch(facecolor=sp.GREEN, alpha=0.72, label="准则 4：Nagelkerke $R^2$ 乐观度"),
    ]
    ax2.legend(handles=legend_patches, loc="upper right", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92)
    ax2.set_title("B. 决定最终样本量的主导准则分区（$P=15$）", loc="left", pad=6)
    ax2.set_xlabel("预期结局比例 $\\phi$")
    ax2.set_ylabel("预期 Nagelkerke $R^2$")

    # 打印典型网格点的隐含 EPP 与主导准则
    names = ["总体风险", "MAPE", "均匀收缩S>=0.9", "Nagelkerke_R2"]
    print(f"固定 P = {int(P_fixed)} 典型点：")
    for phi_v in [0.05, 0.15, 0.30, 0.50]:
        for r2n_v in [0.15, 0.30, 0.50]:
            r2cs_v = r2n_v * max_r2cs_bin(phi_v)
            n1, n2, n3, n4, nf, _, _ = dev_bin_four_criteria(phi_v, r2cs_v, P_fixed)
            b = names[int(np.argmax([n1, n2, n3, n4]))]
            print(
                f"  phi={phi_v:.2f}, R2_Nag={r2n_v:.2f} (R2_CS={r2cs_v:.3f}): "
                f"n_min={nf:4d}, E={nf*phi_v:5.1f}, EPP={nf*phi_v/P_fixed:5.2f}, 主导={b}"
            )
    print(f"全网格 EPP 范围: min={EPP.min():.2f}, max={EPP.max():.2f}")
    sp.save(fig, OUT / "N25-implied-epv")


# =============================================================================
# 图 3：N25-assurance-indiv（Riley 2026 一般框架：保障度曲线与个体预测不确定性）
# =============================================================================
def _fit_calib_slope_expected(lp_hat: np.ndarray, p_true: np.ndarray) -> float:
    """在超大目标人群上以期望对数似然极大化求精确校准斜率 beta_cal（等价于大样本 logistic 校准模型）。"""
    a, b = 0.0, 0.9
    for _ in range(12):
        eta = a + b * lp_hat
        q = expit(eta)
        w = np.clip(q * (1.0 - q), 1e-12, None)
        r = p_true - q
        g0 = float(np.mean(r))
        g1 = float(np.mean(r * lp_hat))
        h00 = float(np.mean(w))
        h01 = float(np.mean(w * lp_hat))
        h11 = float(np.mean(w * lp_hat * lp_hat))
        det = h00 * h11 - h01 * h01
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        a += da
        b += db
        if abs(da) < 1e-8 and abs(db) < 1e-8:
            break
    return b


def fig_assurance_indiv():
    print("\n=== 图 3: N25-assurance-indiv ===")
    rng = np.random.default_rng(20260425)
    P = 10
    phi_target = 0.20
    sigma_lp_true = 1.15

    # 参照模型：10 个独立标准正态预测因子，系数按递减权重构造，使 LP ~ N(b0, 1.15^2) 且总体风险 = 0.20
    raw_w = np.array([0.55, 0.48, 0.42, 0.36, 0.30, 0.25, 0.20, 0.16, 0.12, 0.08])
    beta_slope = raw_w / np.linalg.norm(raw_w) * sigma_lp_true
    b0 = solve_lp_mean(phi_target, sigma_lp_true)
    beta_true = np.concatenate([[b0], beta_slope])

    # 生成大型目标人群（N_T = 60,000）用于计算单位 Fisher 信息矩阵与目标人群评估
    N_T = 60000
    X_T = rng.standard_normal((N_T, P))
    X_T_des = np.column_stack([np.ones(N_T), X_T])
    lp_T = X_T_des @ beta_true
    p_T = expit(lp_T)
    phi_emp = float(np.mean(p_T))
    # 理论 Cox-Snell R^2 与 c 统计量
    ll_true_per_n = float(np.mean(p_T * np.log(p_T) + (1.0 - p_T) * np.log(1.0 - p_T)))
    ll_null_per_n = phi_emp * math.log(phi_emp) + (1.0 - phi_emp) * math.log(1.0 - phi_emp)
    r2cs_true = 1.0 - math.exp(-2.0 * (ll_true_per_n - ll_null_per_n))
    c_true = cstat_from_normal_lp(phi_target, sigma_lp_true)
    c_pms = dev_bin_four_criteria(phi_target, r2cs_true, float(P))
    n_pms_3crit = max(c_pms[0], c_pms[2], c_pms[3])
    n_pms_4crit = c_pms[4]

    # 单位 Fisher 信息矩阵 I = E[p(1-p) x x^T]（只需计算一次，与样本量 n 无关）
    w_T = p_T * (1.0 - p_T)
    I_unit = (X_T_des.T * w_T) @ X_T_des / N_T
    I_inv = np.linalg.inv(I_unit)
    L_chol = np.linalg.cholesky(I_inv)

    # 在代表性子人群（N_eval = 15,000）上评估每个模拟模型的校准斜率
    N_eval = 15000
    X_eval = X_T_des[:N_eval]
    p_eval = p_T[:N_eval]

    # 典型个体：从目标人群中取真实风险在 0.10、0.30、0.50 附近（±0.005）的个体各至多 300 名，区间宽度取中位数
    indiv_risks = [0.10, 0.30, 0.50]
    indiv_X = [X_T_des[np.flatnonzero(np.abs(p_T - pr) < 0.005)[:300]] for pr in indiv_risks]

    # 固定标准正态抽样 Z（共用随机数使曲线平滑）
    M = 1000
    Z_draws = rng.standard_normal((M, P + 1))
    delta_unit = Z_draws @ L_chol.T  # 每个样本量 n 只需除以 sqrt(n)

    n_grid = np.array([250, 350, 450, 560, 700, 900, 1200, 1600, 2200, 3000])
    mean_slope = []
    assur_10 = []   # P(0.90 <= slope <= 1.10)
    assur_15 = []   # P(0.85 <= slope <= 1.15)
    indiv_ciw = {pr: [] for pr in indiv_risks}

    for n in n_grid:
        betas = beta_true[None, :] + delta_unit / math.sqrt(n)
        slopes = np.empty(M)
        for m in range(M):
            lp_hat = X_eval @ betas[m]
            slopes[m] = _fit_calib_slope_expected(lp_hat, p_eval)
        mean_slope.append(float(np.mean(slopes)))
        assur_10.append(float(np.mean((slopes >= 0.90) & (slopes <= 1.10))))
        assur_15.append(float(np.mean((slopes >= 0.85) & (slopes <= 1.15))))

        for pr, x_mat in zip(indiv_risks, indiv_X):
            p_hats = expit(betas @ x_mat.T)
            q025, q975 = np.percentile(p_hats, [2.5, 97.5], axis=0)
            indiv_ciw[pr].append(float(np.median(q975 - q025)))

    print(
        f"参照模型: P={P}, phi={phi_emp:.3f}, sigma_LP={sigma_lp_true:.2f}, "
        f"c={c_true:.3f}, R2_CS={r2cs_true:.3f}, R2_Nag={r2cs_true/max_r2cs_bin(phi_target):.3f}"
    )
    print(
        f"四准则最小样本量: n1={c_pms[0]}, n2(MAPE)={c_pms[1]}, n3(S>=0.9)={c_pms[2]}, "
        f"n4(R2diff)={c_pms[3]} -> 三准则(pmsampsize)={n_pms_3crit}, 四准则={n_pms_4crit}"
    )
    for i, n in enumerate(n_grid):
        print(
            f"  n={n:4d} (E={n*phi_target:5.0f}): E[slope]={mean_slope[i]:.3f}, "
            f"P(0.9-1.1)={assur_10[i]:.2%}, P(0.85-1.15)={assur_15[i]:.2%}, "
            f"CIw(p=0.1/0.3/0.5)={indiv_ciw[0.10][i]:.3f}/{indiv_ciw[0.30][i]:.3f}/{indiv_ciw[0.50][i]:.3f}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.15), constrained_layout=True)

    # Panel A: 保障度曲线
    ax = axes[0]
    ax.plot(n_grid, np.array(assur_15) * 100, color=sp.BLUE, marker="o", ms=3.5, lw=1.6,
            label="$P(0.85 \\leq \\beta_{\\mathrm{cal}} \\leq 1.15)$")
    ax.plot(n_grid, np.array(assur_10) * 100, color=sp.VERMILLION, marker="s", ms=3.5, lw=1.6,
            label="$P(0.90 \\leq \\beta_{\\mathrm{cal}} \\leq 1.10)$")
    ax.axhline(80, color=sp.CONTEXT, ls="--", lw=0.9)
    ax.axhline(90, color=sp.INK2, ls=":", lw=0.9)
    ax.text(2950, 81.5, "80% 保障度", fontsize=7, color=sp.INK2, ha="right")
    ax.text(2950, 91.5, "90% 保障度", fontsize=7, color=sp.INK2, ha="right")
    ax.axvline(n_pms_3crit, color=sp.GREEN, ls="--", lw=1.2)
    ax.annotate(
        f"收缩准则 $n={n_pms_3crit}$\n均值斜率 $= 0.91$",
        xy=(n_pms_3crit, 28),
        xytext=(n_pms_3crit + 220, 14),
        fontsize=7.3,
        color=sp.GREEN,
        arrowprops=dict(arrowstyle="->", color=sp.GREEN, lw=0.8),
    )
    ax.set_ylim(0, 102)
    ax.set_xlim(200, 3050)
    ax.set_title("A. 校准斜率落入目标区间的保障度", loc="left", pad=6)
    ax.set_xlabel("开发样本量 $n$（$\\phi=0.20$，$P=10$）")
    ax.set_ylabel("保障度概率（%）")
    ax.legend(loc="lower right", fontsize=7.5)

    # Panel B: 个体预测风险 95% 不确定区间宽度
    ax2 = axes[1]
    colors_p = [sp.SKY, sp.BLUE, sp.VERMILLION]
    markers_p = ["^", "o", "s"]
    for pr, col, mk in zip(indiv_risks, colors_p, markers_p):
        ax2.plot(n_grid, indiv_ciw[pr], color=col, marker=mk, ms=3.5, lw=1.6,
                 label=f"个体真实风险 $p = {pr:.2f}$")
    ax2.axhline(0.10, color=sp.CONTEXT, ls="--", lw=0.9)
    ax2.text(2950, 0.108, "区间宽度 0.10", fontsize=7, color=sp.INK2, ha="right")
    ax2.axvline(n_pms_3crit, color=sp.GREEN, ls="--", lw=1.2)
    ax2.text(n_pms_3crit + 55, 0.49, f"收缩准则 $n={n_pms_3crit}$", fontsize=7.2, color=sp.GREEN)
    ax2.set_ylim(0, 0.56)
    ax2.set_xlim(200, 3050)
    ax2.set_title("B. 典型个体预测风险的 95% 不确定区间宽度", loc="left", pad=6)
    ax2.set_xlabel("开发样本量 $n$（$\\phi=0.20$，$P=10$）")
    ax2.set_ylabel("个体预测风险 95% 区间宽度")
    ax2.legend(loc="upper right", fontsize=7.5)

    sp.save(fig, OUT / "N25-assurance-indiv")


# =============================================================================
# 图 4：N25-extval-ci（外部验证四个指标 95% 置信区间宽度随事件数 E 变化）
# =============================================================================
def fig_extval_ci():
    print("\n=== 图 4: N25-extval-ci ===")
    E_vals = np.linspace(30, 600, 200)
    phis = [0.05, 0.15, 0.35]
    cols = [sp.BLUE, sp.VERMILLION, sp.GREEN]
    lss = ["-", "--", "-."]
    sigma_lp = 1.20
    pt = 0.15  # 决策阈值（与事件率 0.15 一致，便于三个事件率下对比）

    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.9), constrained_layout=True)

    for phi, col, ls in zip(phis, cols, lss):
        N_vals = E_vals / phi
        # 1. O/E 95% CI 宽度（OE = 1）
        se_lnoe = np.sqrt((1.0 - phi) / E_vals)
        w_oe = np.exp(1.96 * se_lnoe) - np.exp(-1.96 * se_lnoe)

        # 2. 校准斜率 95% CI 宽度
        _, _, _, _, var_b_unit = cslope_unit_info_normal(phi, sigma_lp)
        w_slope = 2.0 * 1.96 * np.sqrt(var_b_unit / N_vals)

        # 3. c 统计量 95% CI 宽度（理论 c 由同分布 LP 算出）
        c_val = cstat_from_normal_lp(phi, sigma_lp)
        w_c = np.array([2.0 * 1.96 * se_cstat_newcombe(float(N), phi, c_val) for N in N_vals])

        # 4. 标准化净获益 sNB (pt = 0.15)
        se_val, sp_val, _, snb_val = sens_spec_normal_lp(phi, sigma_lp, pt)
        w_snb = np.array([2.0 * 1.96 * se_snb_marsh(float(N), phi, se_val, sp_val, pt) for N in N_vals])

        lbl = f"$\\phi = {phi:.2f}$（理论 $c={c_val:.2f}$）"
        axes[0, 0].plot(E_vals, w_oe, color=col, ls=ls, lw=1.5, label=lbl)
        axes[0, 1].plot(E_vals, w_slope, color=col, ls=ls, lw=1.5, label=lbl)
        axes[1, 0].plot(E_vals, w_c, color=col, ls=ls, lw=1.5, label=lbl)
        axes[1, 1].plot(E_vals, w_snb, color=col, ls=ls, lw=1.5, label=lbl)

        # 打印 E = 100, 250, 500 处的宽度及达标所需事件数
        print(f"phi={phi:.2f} (sigma_LP={sigma_lp}, c={c_val:.3f}, Se={se_val:.3f}, Sp={sp_val:.3f}, sNB={snb_val:.3f}):")
        for E_chk in [100, 250, 500]:
            N_c = E_chk / phi
            wo = math.exp(1.96 * math.sqrt((1.0 - phi) / E_chk)) - math.exp(-1.96 * math.sqrt((1.0 - phi) / E_chk))
            ws = 2.0 * 1.96 * math.sqrt(var_b_unit / N_c)
            wc = 2.0 * 1.96 * se_cstat_newcombe(N_c, phi, c_val)
            wn = 2.0 * 1.96 * se_snb_marsh(N_c, phi, se_val, sp_val, pt)
            print(f"  E={E_chk:3d} (N={N_c:6.0f}): CIw_OE={wo:.3f}, CIw_slope={ws:.3f}, CIw_c={wc:.3f}, CIw_sNB={wn:.3f}")
        # 达到斜率 CI 宽 <= 0.20 和 <= 0.30 的事件数
        N_sl_02 = var_b_unit / ((0.20 / (2 * 1.96)) ** 2)
        N_sl_03 = var_b_unit / ((0.30 / (2 * 1.96)) ** 2)
        print(f"  斜率 CI<=0.20 需 N={math.ceil(N_sl_02)}, E={math.ceil(N_sl_02)*phi:.0f}; "
              f"CI<=0.30 需 N={math.ceil(N_sl_03)}, E={math.ceil(N_sl_03)*phi:.0f}")

    titles = [
        ("A. 观测-期望比（$O/E$）", "95% 置信区间宽度", 0.20, 0.82),
        ("B. 校准斜率（$\\beta$，$\\sigma_{\\mathrm{LP}}=1.2$）", "95% 置信区间宽度", 0.20, 1.12),
        ("C. $c$ 统计量", "95% 置信区间宽度", 0.10, 0.22),
        ("D. 标准化净获益（$p_t=0.15$）", "95% 置信区间宽度", 0.20, 0.52),
    ]
    for idx, (ax, (tt, yl, target, ymax)) in enumerate(zip(axes.flat, titles)):
        ax.axvline(100, color=sp.INK2, ls=":", lw=0.95)
        ax.axvline(250, color=sp.LIGHT, ls=":", lw=0.95)
        ax.axhline(target, color=sp.ORANGE, ls="--", lw=1.0)
        if idx == 1:
            ax.text(590, target - ymax * 0.105, f"目标宽度 {target:.2f}", fontsize=7, color=sp.ORANGE, ha="right")
        else:
            ax.text(590, target + ymax * 0.032, f"目标宽度 {target:.2f}", fontsize=7, color=sp.ORANGE, ha="right")
        ax.text(106, ymax * 0.90, "100 例事件", fontsize=6.9, color=sp.INK2)
        ax.text(256, ymax * 0.90, "250 例", fontsize=6.8, color=sp.CONTEXT)
        ax.set_title(tt, loc="left", pad=5)
        ax.set_xlabel("外部验证事件数 $E$")
        ax.set_ylabel(yl)
        ax.set_xlim(30, 600)
        ax.set_ylim(0, ymax)

    # Panel B 加注目标 0.30
    axes[0, 1].axhline(0.30, color=sp.CONTEXT, ls="--", lw=0.85)
    axes[0, 1].text(590, 0.335, "宽松目标 0.30", fontsize=6.9, color=sp.INK2, ha="right")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07), fontsize=7.8)
    sp.save(fig, OUT / "N25-extval-ci")


# =============================================================================
# 图 5：N25-lp-sd（线性预测子标准差对校准斜率标准误与验证样本量的影响）
# =============================================================================
def fig_lp_sd():
    print("\n=== 图 5: N25-lp-sd ===")
    sigmas = np.linspace(0.45, 2.40, 80)

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.15), constrained_layout=True)

    # Panel A: 固定 phi = 0.15, 不同验证事件数 E 下 SE(beta_hat) 随 sigma_LP 变化
    ax = axes[0]
    phi_a = 0.15
    var_units_a = np.array([cslope_unit_info_normal(phi_a, float(s))[4] for s in sigmas])
    for E_fix, col, ls in [(100, sp.VERMILLION, "-"), (200, sp.BLUE, "--"), (400, sp.GREEN, "-.")]:
        N_fix = E_fix / phi_a
        se_b = np.sqrt(var_units_a / N_fix)
        ax.plot(sigmas, se_b, color=col, ls=ls, lw=1.6, label=f"$E = {E_fix}$（$N = {int(round(N_fix))}$）")
    ax.axhline(0.20 / (2 * 1.96), color=sp.ORANGE, ls="--", lw=1.0)
    ax.axhline(0.30 / (2 * 1.96), color=sp.CONTEXT, ls=":", lw=1.0)
    ax.text(2.37, 0.056, "CI 宽 0.20（SE=0.051）", fontsize=6.8, color=sp.ORANGE, ha="right")
    ax.text(2.37, 0.082, "CI 宽 0.30（SE=0.077）", fontsize=6.8, color=sp.INK2, ha="right")
    ax.set_ylim(0, 0.32)
    ax.set_xlim(0.45, 2.40)
    ax.set_title("A. 校准斜率标准误随 $\\sigma_{\\mathrm{LP}}$ 的变化（$\\phi=0.15$）", loc="left", pad=6)
    ax.set_xlabel("验证人群线性预测子标准差 $\\sigma_{\\mathrm{LP}}$")
    ax.set_ylabel("校准斜率标准误 $\\mathrm{SE}(\\hat{\\beta})$")
    ax.legend(loc="upper right", fontsize=7.4)

    # Panel B: 达到目标 CI 宽 0.20 与 0.30 所需总样本量 N（对数坐标）
    ax2 = axes[1]
    se_02 = 0.20 / (2 * 1.96)
    se_03 = 0.30 / (2 * 1.96)
    for phi_b, col in [(0.10, sp.BLUE), (0.30, sp.VERMILLION)]:
        vu = np.array([cslope_unit_info_normal(phi_b, float(s))[4] for s in sigmas])
        N_02 = vu / (se_02 ** 2)
        N_03 = vu / (se_03 ** 2)
        ax2.plot(sigmas, N_02, color=col, ls="-", lw=1.6, label=f"$\\phi={phi_b:.2f}$，CI 宽 0.20")
        ax2.plot(sigmas, N_03, color=col, ls="--", lw=1.3, label=f"$\\phi={phi_b:.2f}$，CI 宽 0.30")
    ax2.set_yscale("log")
    ax2.set_xlim(0.45, 2.40)
    ax2.set_ylim(400, 80000)
    ax2.set_title("B. 校准斜率达标所需外部验证总样本量 $N$", loc="left", pad=6)
    ax2.set_xlabel("验证人群线性预测子标准差 $\\sigma_{\\mathrm{LP}}$")
    ax2.set_ylabel("所需验证总样本量 $N$（对数尺度）")
    ax2.legend(loc="upper right", fontsize=7.2)

    # 打印关键点数值
    print("代表性 sigma_LP 对应的理论 c、SE(beta_hat)（phi=0.15, E=100/200）及 CI 宽 0.20 所需 N/E：")
    for s_chk in [0.6, 1.0, 1.5, 2.0]:
        c_v = cstat_from_normal_lp(0.15, s_chk)
        vu15 = cslope_unit_info_normal(0.15, s_chk)[4]
        se100 = math.sqrt(vu15 / (100 / 0.15))
        se200 = math.sqrt(vu15 / (200 / 0.15))
        N15_02 = math.ceil(vu15 / (se_02 ** 2))
        vu10 = cslope_unit_info_normal(0.10, s_chk)[4]
        N10_02 = math.ceil(vu10 / (se_02 ** 2))
        vu30 = cslope_unit_info_normal(0.30, s_chk)[4]
        N30_02 = math.ceil(vu30 / (se_02 ** 2))
        print(
            f"  sigma={s_chk:.1f} (phi=0.15 时 c={c_v:.3f}): SE(E=100)={se100:.3f}, SE(E=200)={se200:.3f}; "
            f"CI<=0.20: phi=0.10 -> N={N10_02} (E={N10_02*0.10:.0f}), "
            f"phi=0.15 -> N={N15_02} (E={N15_02*0.15:.0f}), "
            f"phi=0.30 -> N={N30_02} (E={N30_02*0.30:.0f})"
        )

    sp.save(fig, OUT / "N25-lp-sd")


if __name__ == "__main__":
    t0 = time.time()
    fig_dev_criteria()
    fig_implied_epv()
    fig_assurance_indiv()
    fig_extval_ci()
    fig_lp_sd()
    print(f"\n全部 5 张统计图绘制完成，总耗时 {time.time() - t0:.2f} 秒。")
