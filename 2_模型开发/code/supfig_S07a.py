"""S07a 第 7 章（7.1–7.3 节）补充图。在卷目录（2_模型开发/）下运行：
    python3 code/supfig_S07a.py
或指定输出目录：
    SUPFIG_OUT=<输出目录> python3 <脚本路径>/supfig_S07a.py

图中引用的数字在运行时打印，图注以打印结果为准。全部 4 张统计图均由模拟或解析计算生成，不依赖原书外部数据文件。

S07a-cc-loss    完整病例保留率与每变量事件数随预测因子个数及缺失模式的变化（7.1.1 节）
S07a-r2-narrow  缺失比例与机制对完整病例回归斜率及解释变异 R^2 的影响（7.2.3 节）
S07a-impmethod  条件均值插补、随机回归插补与多重插补的插补值分布比较（7.3.3 节）
S07a-rubin      单一插补、堆叠数据集与多重插补的标准误估计及插补次数 M 的选择（7.3.3 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm, t as tdist

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def _cc_retain_prob(p, m, rho):
    """Exact complete-case retention probability under exchangeable Gaussian liability missingness."""
    if rho == 0.0:
        return (1.0 - m) ** p
    c = norm.ppf(1.0 - m)
    sr = np.sqrt(rho)
    s = np.sqrt(1.0 - rho)
    val, _ = quad(lambda u: (norm.cdf((c - sr * u) / s) ** p) * norm.pdf(u), -10.0, 10.0)
    return val


def fig_cc_loss():
    ps = np.arange(1, 16)
    n_total, n_events = 500, 100
    rho_cluster = 0.6
    rates = [(0.05, "5%", sp.FOCAL), (0.10, "10%", sp.CONTRAST), (0.20, "20%", sp.GREEN)]

    ret_ind = {m: np.array([_cc_retain_prob(p, m, 0.0) for p in ps]) for m, _, _ in rates}
    ret_clu = {m: np.array([_cc_retain_prob(p, m, rho_cluster) for p in ps]) for m, _, _ in rates}

    print(
        "[S07a-cc-loss] "
        f"单变量缺失 10%: p=5 时独立缺失保留 {ret_ind[0.10][4]:.1%}（EPV {n_events * ret_ind[0.10][4] / 5:.1f}），"
        f"成组缺失(rho=0.6)保留 {ret_clu[0.10][4]:.1%}（EPV {n_events * ret_clu[0.10][4] / 5:.1f}），"
        f"表 7.1 互斥缺失保留 50.0%（EPV 10.0）；"
        f"p=10 时独立缺失保留 {ret_ind[0.10][9]:.1%}（EPV {n_events * ret_ind[0.10][9] / 10:.1f}），"
        f"成组缺失保留 {ret_clu[0.10][9]:.1%}（EPV {n_events * ret_clu[0.10][9] / 10:.1f}）；"
        f"p=15 时独立缺失保留 {ret_ind[0.10][14]:.1%}；"
        f"单变量缺失 20%: p=5 独立保留 {ret_ind[0.20][4]:.1%}（EPV {n_events * ret_ind[0.20][4] / 5:.1f}），"
        f"p=10 独立保留 {ret_ind[0.20][9]:.1%}（EPV {n_events * ret_ind[0.20][9] / 10:.1f}）；"
        f"单变量缺失 5%: p=10 独立保留 {ret_ind[0.05][9]:.1%}（EPV {n_events * ret_ind[0.05][9] / 10:.1f}）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.05))

    # Left panel: retention rate (%)
    ax = axes[0]
    for m, lab, col in rates:
        ax.plot(ps, 100 * ret_ind[m], "-", color=col, lw=1.6, label=f"单变量缺失 {lab}")
        ax.plot(ps, 100 * ret_clu[m], "--", color=col, lw=1.2, alpha=0.9)
    ax.plot(5, 50.0, "D", ms=4.8, mfc="white", mec=sp.CONTRAST, mew=1.3, zorder=5)
    ax.annotate(
        "表 7.1\n（互斥缺失，50%）",
        xy=(5, 50.0),
        xytext=(8.2, 23.0),
        fontsize=6.5,
        color=sp.CONTRAST,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.75),
    )
    ax.set_xlim(1, 15.3)
    ax.set_ylim(0, 104)
    ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax.set_xlabel("预测因子个数 p")
    ax.set_ylabel("完整病例保留比例（%）")
    ax.set_title("完整病例保留比例", loc="left")
    leg1 = ax.legend(loc="lower left", fontsize=6.6, handlelength=1.8)
    ax.add_artist(leg1)
    h_ind = plt.Line2D([0], [0], color=sp.INK2, lw=1.5, ls="-", label="实线：各变量独立缺失")
    h_clu = plt.Line2D([0], [0], color=sp.INK2, lw=1.2, ls="--", label=r"虚线：成组缺失 ($\rho = 0.6$)")
    ax.legend(handles=[h_ind, h_clu], loc="upper right", fontsize=6.4, handlelength=1.8,
              bbox_to_anchor=(1.01, 1.01))

    # Right panel: effective EPV (n=500, 100 events)
    ax = axes[1]
    ps_r = ps[1:]
    epv_full = n_events / ps_r
    ax.plot(ps_r, epv_full, ":", color=sp.INK2, lw=1.2, label="无缺失 (100/p)")
    for m, lab, col in rates:
        ax.plot(ps_r, n_events * ret_ind[m][1:] / ps_r, "-", color=col, lw=1.6)
        if m == 0.10:
            ax.plot(ps_r, n_events * ret_clu[m][1:] / ps_r, "--", color=col, lw=1.2, alpha=0.9,
                    label="10% 成组缺失")
    ax.plot(5, 10.0, "D", ms=4.8, mfc="white", mec=sp.CONTRAST, mew=1.3, zorder=5)
    ax.axhline(10.0, color=sp.INK2, ls="-.", lw=0.85)
    ax.text(14.9, 10.8, "EPV = 10", ha="right", va="bottom", fontsize=6.8, color=sp.INK2)
    ax.annotate(
        "表 7.1\n(EPV = 10)",
        xy=(5, 10.0),
        xytext=(2.3, 4.3),
        fontsize=6.5,
        color=sp.CONTRAST,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.75),
    )
    ax.set_xlim(2, 15.3)
    ax.set_ylim(0, 38)
    ax.set_xticks([2, 4, 6, 8, 10, 12, 14])
    ax.set_xlabel("预测因子个数 p")
    ax.set_ylabel("完整病例有效 EPV")
    ax.set_title(f"有效每变量事件数（n = {n_total}，{n_events} 例事件）", loc="left")
    ax.legend(loc="upper right", fontsize=6.6, handlelength=2.0)

    fig.tight_layout()
    sp.save(fig, OUT / "S07a-cc-loss")


def _fit_ols_r2(x1, x2, y):
    X = np.column_stack([np.ones(len(y)), x1, x2])
    b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ b
    r2 = 1.0 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)
    return b, r2


def fig_r2_narrow(seed=702, n_pop=400_000):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n_pop)
    x2 = rng.standard_normal(n_pop)
    y = x1 + x2 + rng.standard_normal(n_pop)

    u_mcar = rng.random(n_pop)
    e_x = rng.normal(0.0, 0.8, n_pop)
    e_y = rng.normal(0.0, np.sqrt(3.0) * 0.8, n_pop)
    e_ym = rng.normal(0.0, 0.8, n_pop)

    ms = np.linspace(0.0, 0.80, 17)
    res = {k: {"b": [], "r2": [], "sd": []} for k in ("mcar", "marx", "mnarx", "mary", "mnary")}

    for m in ms:
        if m == 0.0:
            sels = {k: np.ones(n_pop, dtype=bool) for k in res}
        else:
            cx = np.sqrt(1.0 + 0.8**2) * norm.ppf(1.0 - m)
            cy = np.sqrt(3.0 * (1.0 + 0.8**2)) * norm.ppf(1.0 - m)
            cym = np.sqrt(3.0 + 0.8**2) * norm.ppf(1.0 - m)
            sels = {
                "mcar": u_mcar >= m,
                "marx": e_x < x2 + cx,
                "mnarx": e_x < x1 + cx,
                "mary": e_y > y - cy,
                "mnary": e_ym < y + cym,
            }
        for k, sel in sels.items():
            b, r2 = _fit_ols_r2(x1[sel], x2[sel], y[sel])
            res[k]["b"].append(0.5 * (b[1] + b[2]))
            res[k]["r2"].append(100.0 * r2)
            res[k]["sd"].append(np.std(x2[sel]) if k == "marx" else np.std(x1[sel]))

    for k in res:
        for f in ("b", "r2", "sd"):
            res[k][f] = np.array(res[k][f])

    i50 = int(np.argmin(np.abs(ms - 0.50)))
    i80 = int(np.argmin(np.abs(ms - 0.80)))
    print(
        "[S07a-r2-narrow] "
        f"无缺失: b={res['mcar']['b'][0]:.2f}, R2={res['mcar']['r2'][0]:.1f}%; "
        f"50% 缺失: MCAR b={res['mcar']['b'][i50]:.2f} R2={res['mcar']['r2'][i50]:.1f}%, "
        f"MAR(x2) b={res['marx']['b'][i50]:.2f} R2={res['marx']['r2'][i50]:.1f}% (SD(x2)={res['marx']['sd'][i50]:.2f}), "
        f"MNAR(x1) b={res['mnarx']['b'][i50]:.2f} R2={res['mnarx']['r2'][i50]:.1f}%, "
        f"MAR(y) b={res['mary']['b'][i50]:.2f} R2={res['mary']['r2'][i50]:.1f}%, "
        f"MNAR(y) b={res['mnary']['b'][i50]:.2f} R2={res['mnary']['r2'][i50]:.1f}%; "
        f"80% 缺失: MAR(x2) b={res['marx']['b'][i80]:.2f} R2={res['marx']['r2'][i80]:.1f}% (SD(x2)={res['marx']['sd'][i80]:.2f}), "
        f"MAR(y) b={res['mary']['b'][i80]:.2f} R2={res['mary']['r2'][i80]:.1f}%, "
        f"MNAR(y) b={res['mnary']['b'][i80]:.2f} R2={res['mnary']['r2'][i80]:.1f}%"
    )

    pct = 100.0 * ms
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 3.0))

    specs = [
        ("mcar", "x1 MCAR", sp.INK2, ":", 1.3),
        ("marx", "x1 依赖 x2 的 MAR（与 x1 MNAR 重合）", sp.FOCAL, "-", 1.7),
        ("mary", "x1 依赖 y 的 MAR", sp.CONTRAST, "-", 1.7),
        ("mnary", "y 依赖自身的 MNAR", sp.GREEN, "--", 1.6),
    ]

    # Left panel: full-model slopes
    ax = axes[0]
    ax.axvline(50, color=sp.LIGHT, lw=1.0, ls="--", zorder=1)
    for key, lab, col, ls, lw in specs:
        ax.plot(pct, res[key]["b"], ls=ls, color=col, lw=lw, label=lab, zorder=3)
        if key != "mcar":
            ax.plot(50, res[key]["b"][i50], "o", ms=4.2, color=col, zorder=4)
    ax.text(52.0, 1.028, "50% 缺失\n(表 7.6 设定)", fontsize=6.4, color=sp.INK2, va="bottom")
    ax.text(53.5, res["mary"]["b"][i50] + 0.024, f"{res['mary']['b'][i50]:.2f}", fontsize=6.8, color=sp.CONTRAST)
    ax.text(53.0, res["mnary"]["b"][i50] - 0.052, f"{res['mnary']['b'][i50]:.2f}", fontsize=6.8, color=sp.GREEN)
    ax.set_xlim(0, 82)
    ax.set_ylim(0.54, 1.13)
    ax.set_xticks([0, 20, 40, 50, 60, 80])
    ax.set_xlabel("缺失比例（%）")
    ax.set_ylabel("全模型斜率估计 b1（b2 相同）")
    ax.set_title("完整病例斜率：仅依赖自变量时无偏", loc="left")
    ax.legend(loc="lower left", fontsize=6.2, handlelength=2.0)

    # Right panel: R^2 (%)
    ax = axes[1]
    ax.axvline(50, color=sp.LIGHT, lw=1.0, ls="--", zorder=1)
    for key, lab, col, ls, lw in specs:
        ax.plot(pct, res[key]["r2"], ls=ls, color=col, lw=lw, zorder=3)
        if key != "mcar":
            ax.plot(50, res[key]["r2"][i50], "o", ms=4.2, color=col, zorder=4)
    ax.text(52.0, 68.0, "67%（无偏基线）", fontsize=6.4, color=sp.INK2, va="bottom")
    ax.text(52.5, res["marx"]["r2"][i50] + 1.3, f"{res['marx']['r2'][i50]:.0f}%（自变量变窄）",
            fontsize=6.5, color=sp.FOCAL, va="bottom")
    ax.text(53.0, res["mary"]["r2"][i50] + 1.4, f"{res['mary']['r2'][i50]:.0f}%",
            fontsize=6.8, color=sp.CONTRAST, va="bottom")
    ax.text(47.0, res["mnary"]["r2"][i50] - 3.6, f"{res['mnary']['r2'][i50]:.0f}%",
            fontsize=6.8, color=sp.GREEN, ha="right", va="top")
    ax.set_xlim(0, 82)
    ax.set_ylim(36, 73.5)
    ax.set_xticks([0, 20, 40, 50, 60, 80])
    ax.set_xlabel("缺失比例（%）")
    ax.set_ylabel(r"完整病例解释变异 $R^2$（%）")
    ax.set_title(r"完整病例 $R^2$：所有非 MCAR 机制均低估", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S07a-r2-narrow")


def fig_impmethod(seed=7255):
    rng = np.random.default_rng(seed)
    n, r_true, n_mis = 200, 0.6, 80
    x2 = rng.standard_normal(n)
    x1_true = r_true * x2 + np.sqrt(1.0 - r_true**2) * rng.standard_normal(n)
    mis_idx = rng.choice(n, n_mis, replace=False)
    mis = np.zeros(n, dtype=bool)
    mis[mis_idx] = True
    obs = ~mis
    n_obs = n - n_mis

    Z_obs = np.column_stack([np.ones(n_obs), x2[obs]])
    Z_mis = np.column_stack([np.ones(n_mis), x2[mis]])
    ZtZ_inv = np.linalg.inv(Z_obs.T @ Z_obs)
    g_hat = ZtZ_inv @ (Z_obs.T @ x1_true[obs])
    rss = np.sum((x1_true[obs] - Z_obs @ g_hat) ** 2)
    df_imp = n_obs - 2
    s_hat = np.sqrt(rss / df_imp)
    L_chol = np.linalg.cholesky(ZtZ_inv)

    # 1. Conditional mean imputation (CM)
    x1_cm = x1_true.copy()
    x1_cm[mis] = Z_mis @ g_hat

    # 2. Stochastic single regression imputation (SI)
    x1_si = x1_true.copy()
    x1_si[mis] = Z_mis @ g_hat + rng.normal(0.0, s_hat, n_mis)

    # 3. Proper Bayesian multiple imputation (MI, M=5)
    M_show = 5
    mi_draws = []
    mi_lines = []
    for _ in range(M_show):
        sig2 = rss / rng.chisquare(df_imp)
        g_draw = g_hat + np.sqrt(sig2) * (L_chol @ rng.standard_normal(2))
        x1_m = x1_true.copy()
        x1_m[mis] = Z_mis @ g_draw + np.sqrt(sig2) * rng.standard_normal(n_mis)
        mi_draws.append(x1_m)
        mi_lines.append(g_draw)

    hi_pos = int(np.argmin(np.abs(x2[mis_idx] - 1.5)))
    hi_i = mis_idx[hi_pos]

    sd_orig = np.std(x1_true, ddof=1)
    r_orig = np.corrcoef(x1_true, x2)[0, 1]
    sd_cm = np.std(x1_cm, ddof=1)
    r_cm = np.corrcoef(x1_cm, x2)[0, 1]
    sd_si = np.std(x1_si, ddof=1)
    r_si = np.corrcoef(x1_si, x2)[0, 1]
    sd_mi = float(np.mean([np.std(a, ddof=1) for a in mi_draws]))
    r_mi = float(np.mean([np.corrcoef(a, x2)[0, 1] for a in mi_draws]))
    hi_mi_vals = np.array([a[hi_i] for a in mi_draws])
    slopes_mi = np.array([g[1] for g in mi_lines])

    print(
        "[S07a-impmethod] "
        f"n={n}，缺失 {n_mis} 例（{n_mis / n:.0%}）；"
        f"原完整数据 SD(x1)={sd_orig:.2f}, r={r_orig:.2f}; "
        f"CM: SD(x1)={sd_cm:.2f}, r={r_cm:.2f}; "
        f"SI: SD(x1)={sd_si:.2f}, r={r_si:.2f}; "
        f"MI(M={M_show}): 平均 SD(x1)={sd_mi:.2f}, 平均 r={r_mi:.2f}, "
        f"5 条回归线斜率范围 {slopes_mi.min():.2f}-{slopes_mi.max():.2f}; "
        f"示例个体(x2={x2[hi_i]:.2f}) CM={x1_cm[hi_i]:.2f}, SI={x1_si[hi_i]:.2f}, "
        f"MI 5 次插补范围 {hi_mi_vals.min():.2f} 至 {hi_mi_vals.max():.2f}"
    )

    fig, axes = plt.subplots(1, 3, figsize=(6.85, 2.75), sharex=True, sharey=True)
    xgrid = np.linspace(-3.0, 3.0, 100)
    mi_cols = [sp.FOCAL, sp.CONTRAST, sp.GREEN, sp.ORANGE, sp.PURPLE]

    # Panel 1: CM
    ax = axes[0]
    ax.scatter(x2[obs], x1_true[obs], s=10, color=sp.LIGHT, alpha=0.85, edgecolors="none", label="观测值", zorder=2)
    ax.plot(xgrid, g_hat[0] + g_hat[1] * xgrid, color=sp.INK2, lw=1.2, ls="--", zorder=3)
    ax.scatter(x2[mis], x1_cm[mis], s=13, color=sp.CONTRAST, alpha=0.85, marker="^", edgecolors="none", label="插补值", zorder=4)
    ax.axvline(x2[hi_i], color=sp.GRID, lw=0.9, ls=":", zorder=1)
    ax.scatter([x2[hi_i]], [x1_cm[hi_i]], s=34, color=sp.CONTRAST, edgecolors=sp.INK, lw=0.8, marker="^", zorder=6)
    ax.text(0.04, 0.96, f"SD(x1) = {sd_cm:.2f}\nr = {r_cm:.2f}", transform=ax.transAxes,
            va="top", ha="left", fontsize=6.8, color=sp.INK,
            bbox=dict(fc="white", ec="none", alpha=0.84, pad=1.5))
    ax.set_title("条件均值插补（CM）", loc="left")
    ax.set_xlabel("x2")
    ax.set_ylabel("x1")
    ax.legend(loc="lower right", fontsize=6.4, handletextpad=0.3)

    # Panel 2: SI
    ax = axes[1]
    ax.scatter(x2[obs], x1_true[obs], s=10, color=sp.LIGHT, alpha=0.85, edgecolors="none", zorder=2)
    ax.plot(xgrid, g_hat[0] + g_hat[1] * xgrid, color=sp.INK2, lw=1.2, ls="--", zorder=3)
    ax.scatter(x2[mis], x1_si[mis], s=13, color=sp.FOCAL, alpha=0.80, marker="o", edgecolors="none", label="随机插补值", zorder=4)
    ax.axvline(x2[hi_i], color=sp.GRID, lw=0.9, ls=":", zorder=1)
    ax.scatter([x2[hi_i]], [x1_si[hi_i]], s=34, color=sp.FOCAL, edgecolors=sp.INK, lw=0.8, zorder=6)
    ax.text(0.04, 0.96, f"SD(x1) = {sd_si:.2f}\nr = {r_si:.2f}", transform=ax.transAxes,
            va="top", ha="left", fontsize=6.8, color=sp.INK,
            bbox=dict(fc="white", ec="none", alpha=0.84, pad=1.5))
    ax.set_title("随机回归插补（SI）", loc="left")
    ax.set_xlabel("x2")
    ax.legend(loc="lower right", fontsize=6.4, handletextpad=0.3)

    # Panel 3: MI (M=5)
    ax = axes[2]
    ax.scatter(x2[obs], x1_true[obs], s=10, color=sp.LIGHT, alpha=0.75, edgecolors="none", zorder=2)
    for k in range(M_show):
        gk = mi_lines[k]
        ax.plot(xgrid, gk[0] + gk[1] * xgrid, color=mi_cols[k], lw=0.95, alpha=0.8, zorder=3)
        ax.scatter(x2[mis], mi_draws[k][mis], s=6, color=mi_cols[k], alpha=0.22, edgecolors="none", zorder=3)
    ax.axvline(x2[hi_i], color=sp.INK2, lw=0.8, ls=":", zorder=2)
    for k in range(M_show):
        ax.scatter([x2[hi_i]], [mi_draws[k][hi_i]], s=28, color=mi_cols[k], edgecolors=sp.INK, lw=0.65, zorder=6)
    ax.text(0.04, 0.96, f"平均 SD(x1) = {sd_mi:.2f}\n平均 r = {r_mi:.2f}", transform=ax.transAxes,
            va="top", ha="left", fontsize=6.8, color=sp.INK,
            bbox=dict(fc="white", ec="none", alpha=0.84, pad=1.5))
    ax.text(x2[hi_i] - 0.14, -2.75, "同一患者\n5 次插补", ha="right", va="bottom", fontsize=6.3, color=sp.INK2)
    ax.set_title(f"多重插补（MI，M = {M_show}）", loc="left")
    ax.set_xlabel("x2")

    ax.set_xlim(-3.1, 3.1)
    ax.set_ylim(-3.1, 3.1)
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-2, 0, 2])

    fig.tight_layout()
    sp.save(fig, OUT / "S07a-impmethod")


def _ols_se(X, Y):
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ (X.T @ Y)
    resid = Y - X @ b
    s2 = np.sum(resid**2) / (len(Y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * XtX_inv))
    return b, se


def fig_rubin(seed=703, R=1000, n=200, M=20, m_rate=0.50, rho_x=0.5):
    rng = np.random.default_rng(seed)
    c = np.sqrt(1.0 + 0.8**2) * norm.ppf(1.0 - m_rate)
    methods = ["cc", "si", "st", "mi"]
    out = {f"{m}_{k}": [] for m in methods for k in ("b", "se", "cov")}
    fmi_list = []

    for _ in range(R):
        x2 = rng.standard_normal(n)
        x1 = rho_x * x2 + np.sqrt(1.0 - rho_x**2) * rng.standard_normal(n)
        y = 1.0 * x1 + 1.0 * x2 + rng.standard_normal(n)
        obs = rng.normal(0.0, 0.8, n) < x2 + c
        mis = ~obs
        n_obs, n_mis = int(obs.sum()), int(mis.sum())

        X_cc = np.column_stack([np.ones(n_obs), x1[obs], x2[obs]])
        b_cc, se_cc = _ols_se(X_cc, y[obs])
        tc = tdist.ppf(0.975, n_obs - 3)
        out["cc_b"].append(b_cc[1])
        out["cc_se"].append(se_cc[1])
        out["cc_cov"].append(abs(b_cc[1] - 1.0) <= tc * se_cc[1])

        Z_obs = np.column_stack([np.ones(n_obs), x2[obs], y[obs]])
        Z_mis = np.column_stack([np.ones(n_mis), x2[mis], y[mis]])
        ZtZ_inv = np.linalg.inv(Z_obs.T @ Z_obs)
        g_hat = ZtZ_inv @ (Z_obs.T @ x1[obs])
        rss_imp = np.sum((x1[obs] - Z_obs @ g_hat) ** 2)
        df_imp = n_obs - 3
        L_chol = np.linalg.cholesky(ZtZ_inv)

        bs = np.empty((M, 3))
        vs = np.empty((M, 3))
        X_st_list = []
        for k in range(M):
            sig2 = rss_imp / rng.chisquare(df_imp)
            g_draw = g_hat + np.sqrt(sig2) * (L_chol @ rng.standard_normal(3))
            x1_imp = x1.copy()
            x1_imp[mis] = Z_mis @ g_draw + np.sqrt(sig2) * rng.standard_normal(n_mis)
            X_full = np.column_stack([np.ones(n), x1_imp, x2])
            bk, sek = _ols_se(X_full, y)
            bs[k] = bk
            vs[k] = sek**2
            X_st_list.append(X_full)

        tn = tdist.ppf(0.975, n - 3)
        se_si = np.sqrt(vs[0, 1])
        out["si_b"].append(bs[0, 1])
        out["si_se"].append(se_si)
        out["si_cov"].append(abs(bs[0, 1] - 1.0) <= tn * se_si)

        X_st = np.vstack(X_st_list)
        y_st = np.tile(y, M)
        b_st, se_st = _ols_se(X_st, y_st)
        ts = tdist.ppf(0.975, len(y_st) - 3)
        out["st_b"].append(b_st[1])
        out["st_se"].append(se_st[1])
        out["st_cov"].append(abs(b_st[1] - 1.0) <= ts * se_st[1])

        b_mi = bs[:, 1].mean()
        W = vs[:, 1].mean()
        B = bs[:, 1].var(ddof=1)
        T = W + (1.0 + 1.0 / M) * B
        se_mi = np.sqrt(T)
        r_ratio = (1.0 + 1.0 / M) * B / W
        nu_old = (M - 1.0) * (1.0 + 1.0 / r_ratio) ** 2
        nu_com = n - 3
        nu_obs = ((nu_com + 1.0) / (nu_com + 3.0)) * nu_com * (1.0 - (1.0 + 1.0 / M) * B / T)
        nu_br = 1.0 / (1.0 / nu_old + 1.0 / nu_obs)
        tm = tdist.ppf(0.975, nu_br)
        out["mi_b"].append(b_mi)
        out["mi_se"].append(se_mi)
        out["mi_cov"].append(abs(b_mi - 1.0) <= tm * se_mi)
        fmi_list.append((1.0 + 1.0 / M) * B / T)

    summary = {}
    for m in methods:
        summary[m] = (
            float(np.mean(out[f"{m}_b"])),
            float(np.std(out[f"{m}_b"], ddof=1)),
            float(np.mean(out[f"{m}_se"])),
            float(np.mean(out[f"{m}_cov"])),
        )
    mean_fmi = float(np.mean(fmi_list))

    print(
        "[S07a-rubin] "
        f"n={n}, 50% MAR(x2), R={R}, M={M}, b1 平均 FMI={mean_fmi:.2f}; "
        + "；".join(
            f"{m.upper()} 均值 {summary[m][0]:.3f} / 真实SD {summary[m][1]:.3f} / "
            f"名义SE {summary[m][2]:.3f} / 95%CI覆盖率 {summary[m][3]:.1%}"
            for m in ("cc", "si", "st", "mi")
        )
        + f"；解析 M 选择: FMI=20% 时 M=5 蒙特卡洛误差占总SE {100*np.sqrt(0.2/5):.1f}%、"
        f"M=20 为 {100*np.sqrt(0.2/20):.1f}%；FMI=50% 时 M=5 为 {100*np.sqrt(0.5/5):.1f}%、"
        f"M=20 为 {100*np.sqrt(0.5/20):.1f}%、M=50 为 {100*np.sqrt(0.5/50):.1f}%"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.85, 3.1), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Left panel: true empirical SD vs nominal SE & 95% CI coverage
    ax = axes[0]
    order = [
        ("mi", f"多重插补\n(MI, M={M})"),
        ("cc", "完整病例\n(CC)"),
        ("si", "随机单一插补\n(SI, M=1)"),
        ("st", f"堆叠数据集\n(M={M})"),
    ]
    ys = np.arange(len(order))[::-1]
    for y_pos, (key, _) in zip(ys, order):
        _, emp_sd, nom_se, cov = summary[key]
        ax.plot([nom_se, emp_sd], [y_pos, y_pos], color=sp.LIGHT, lw=2.4, zorder=1)
        ax.scatter(
            [emp_sd], [y_pos], s=62, color=sp.FOCAL, zorder=3,
            label="真实抽样 SD" if y_pos == ys[0] else None,
        )
        ax.scatter(
            [nom_se], [y_pos], s=28, color=sp.CONTRAST, marker="D",
            edgecolors="white", linewidths=0.55, zorder=4,
            label="报告的名义 SE" if y_pos == ys[0] else None,
        )
        ax.text(0.128, y_pos, f"覆盖率 {cov:.1%}", va="center", ha="left", fontsize=6.8, color=sp.INK)

    ax.set_yticks(ys, [lab for _, lab in order])
    ax.set_xlim(0.0, 0.195)
    ax.set_ylim(-0.55, 4.05)
    ax.set_xticks([0.00, 0.04, 0.08, 0.12])
    ax.set_xlabel("回归系数 b1 的标准误 / 抽样标准差")
    ax.set_title(f"标准误准确度与 95% CI 覆盖率（{R} 次模拟）", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", ncol=2, fontsize=6.6, handletextpad=0.25, columnspacing=0.9,
              bbox_to_anchor=(0.0, 1.01))

    # Right panel: Monte Carlo error (% of total SE) vs M for FMI = 10%, 20%, 50%
    ax = axes[1]
    ms_grid = np.arange(1, 61)
    fmi_specs = [
        (0.10, "缺失信息比例 10%", sp.FOCAL),
        (0.20, "缺失信息比例 20%", sp.CONTRAST),
        (0.50, "缺失信息比例 50%", sp.GREEN),
    ]
    ax.plot([0, 60], [10.0, 10.0], color=sp.INK2, ls="--", lw=0.85, zorder=2)
    ax.text(60.8, 10.0, "10%", ha="left", va="center", fontsize=6.5, color=sp.INK2)
    for lam, lab, col in fmi_specs:
        mc_pct = 100.0 * np.sqrt(lam / ms_grid)
        ax.plot(ms_grid, mc_pct, color=col, lw=1.6, label=lab, zorder=3)
        m_star = int(round(100 * lam))
        ax.plot(m_star, 10.0, "o", ms=4.5, color=col, zorder=5)
    ax.annotate(
        "M = 10", xy=(10, 10.0), xytext=(8.5, 2.6),
        fontsize=6.4, color=sp.FOCAL, ha="center",
        arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.65),
    )
    ax.annotate(
        "M = 20", xy=(20, 10.0), xytext=(22.0, 2.6),
        fontsize=6.4, color=sp.CONTRAST, ha="center",
        arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.65),
    )
    ax.annotate(
        "M = 50", xy=(50, 10.0), xytext=(50.0, 18.5),
        fontsize=6.4, color=sp.GREEN, ha="center",
        arrowprops=dict(arrowstyle="-", color=sp.GREEN, lw=0.65),
    )

    ax.set_xlim(0, 66)
    ax.set_ylim(0, 76)
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60])
    ax.set_xlabel("插补次数 M")
    ax.set_ylabel("蒙特卡洛误差占总标准误比例（%）")
    ax.set_title("插补次数 M 与估计可重复性", loc="left")
    ax.legend(loc="upper right", fontsize=6.6)

    fig.tight_layout()
    sp.save(fig, OUT / "S07a-rubin")


if __name__ == "__main__":
    fig_cc_loss()
    fig_r2_narrow()
    fig_impmethod()
    fig_rubin()
