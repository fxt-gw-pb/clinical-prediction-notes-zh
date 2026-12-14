"""S08 第 8 章（8.1-8.6 节）补充图。在卷目录（2_模型开发/）下运行：
    SUPFIG_OUT=figures/sup python3 code/supfig_S08.py
图中引用的数字在运行时打印，图注以打印结果为准。

S08-missing-matrix  IMPACT 11 项研究中 16 个预测因子的可用率与系统性缺失分布（表 8.2；8.2.2 节）
S08-imp-outcome     多中心插补模型遗漏结局或研究变量对回归系数估计的影响（模拟；8.3.2 节）
S08-multilevel-imp  多中心系统性缺失下单层插补与多层随机效应插补的对比（模拟；8.3.4 节）
S08-cc-si-mi        IMPACT 7 预测因子模型在 CC、SI 与 MI 下的系数及简化评分对比（表 8.5；8.5 节）
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy.stats import t as tdist  # noqa: E402

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def fig_missing_matrix():
    """原书表 8.2（11 项研究 x 16 个预测因子，n = 8530）的可用率热图与样本量分布。"""
    study_n = np.array([1118, 1041, 409, 919, 1510, 350, 812, 604, 126, 822, 819])
    rows = [
        ("年龄 *", [100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100], "核心"),
        ("运动评分 *", [100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100], "核心"),
        ("瞳孔对光反应 *", [93, 95, 97, 0, 98, 100, 92, 100, 0, 96, 99], "核心"),
        ("低氧血症 *", [88, 89, 100, 93, 0, 0, 98, 100, 67, 99, 0], "继发损伤"),
        ("低血压 *", [97, 97, 0, 93, 0, 98, 99, 100, 83, 99, 100], "继发损伤"),
        ("CT 分级 *", [99, 99, 100, 99, 0, 0, 0, 0, 100, 98, 99], "CT 特征"),
        ("外伤性 SAH *", [97, 95, 99, 99, 100, 73, 0, 87, 100, 95, 100], "CT 特征"),
        ("硬膜外血肿", [98, 99, 0, 99, 100, 100, 95, 0, 100, 100, 100], "CT 特征"),
        ("基底池", [89, 87, 99, 99, 0, 0, 0, 86, 100, 0, 0], "CT 特征"),
        ("中线移位", [89, 88, 99, 99, 100, 0, 0, 89, 100, 0, 100], "CT 特征"),
        ("血糖", [96, 99, 0, 95, 96, 85, 0, 0, 98, 0, 0], "实验室"),
        ("血气 pH", [76, 82, 0, 68, 0, 0, 0, 90, 100, 0, 0], "实验室"),
        ("血钠", [98, 96, 0, 96, 96, 95, 0, 64, 98, 0, 0], "实验室"),
        ("血红蛋白", [99, 98, 0, 90, 30, 97, 0, 0, 93, 0, 0], "实验室"),
        ("血小板", [0, 0, 0, 90, 29, 0, 0, 40, 93, 0, 0], "实验室"),
        ("凝血酶原时间", [0, 0, 0, 0, 29, 0, 0, 48, 91, 0, 0], "实验室"),
    ]
    labels = [r[0] for r in rows]
    mat = np.array([r[1] for r in rows], dtype=float)
    n_total = int(study_n.sum())

    has_all7 = np.all(mat[:7, :] > 0, axis=0)
    cc_studies = [int(i + 1) for i in np.where(has_all7)[0]]
    n_in_3 = int(study_n[has_all7].sum())
    n_sys_lost = n_total - n_in_3
    n_cc = 2428  # 原书 8.4/8.5 节完整病例数
    n_spor_lost = n_in_3 - n_cc

    n_cells = mat.size
    n_sys_cells = int(np.sum(mat == 0))
    n_sys_cells_7 = int(np.sum(mat[:7, :] == 0))
    nonzero_vals = mat[mat > 0]
    pct_ge85 = float(np.mean(nonzero_vals >= 85))

    print(
        f"[S08-missing-matrix] 总样本 n={n_total}，16x11 共 {n_cells} 格中系统性缺失（0%）占 "
        f"{n_sys_cells} 格（{n_sys_cells / n_cells:.1%}）；有采集格中可用率 >=85% 占 {pct_ge85:.1%}；"
        f"7 个建模变量中系统性缺失 {n_sys_cells_7}/77 格；仅研究 {cc_studies} 采集全部 7 个变量"
        f"（合计 n={n_in_3}，占 {n_in_3 / n_total:.1%}），其余 8 项研究因系统性缺失整批损失 "
        f"{n_sys_lost} 例（{n_sys_lost / n_total:.1%}），叠加 3 项研究内偶发性缺失损失 "
        f"{n_spor_lost} 例（{n_spor_lost / n_total:.1%}），最终完整病例仅 {n_cc} 例（{n_cc / n_total:.1%}）",
        flush=True,
    )

    fig = plt.figure(figsize=(6.8, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 3.85], width_ratios=[11.0, 1.55],
                          hspace=0.14, wspace=0.04)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_dom = fig.add_subplot(gs[1, 1], sharey=ax_bot)
    ax_leg = fig.add_subplot(gs[0, 1])
    ax_leg.axis("off")

    x = np.arange(11)
    bar_colors = [sp.FOCAL if ok else sp.LIGHT for ok in has_all7]
    ax_top.bar(x, study_n, width=0.68, color=bar_colors, edgecolor="white", linewidth=0.5)
    for i, nv in enumerate(study_n):
        ax_top.text(i, nv + 38, str(nv), ha="center", va="bottom",
                    fontsize=6.6, color=sp.FOCAL if has_all7[i] else sp.INK2,
                    fontweight="bold" if has_all7[i] else "normal")
    ax_top.set_ylim(0, 1880)
    ax_top.set_ylabel("样本量 n")
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_top.grid(axis="x", visible=False)
    ax_top.set_title("IMPACT 11 项研究的样本量与预测因子可用率（总 n = 8530）", loc="left")

    p_cc = mpatches.Patch(color=sp.FOCAL, label="采集全部 7 个建模变量（3 项研究，n = 2981）")
    p_ex = mpatches.Patch(color=sp.LIGHT, label="存在建模变量整项缺失（8 项研究，n = 5549）")
    ax_top.legend(handles=[p_cc, p_ex], loc="upper right", fontsize=6.6, frameon=True,
                  facecolor="white", edgecolor="none", framealpha=0.88)

    cmap_avail = mcolors.LinearSegmentedColormap.from_list(
        "avail_blue", ["#EBF3FA", "#BDD7EE", "#6BAED6", "#2171B5", "#005A8D"]
    )
    norm_avail = mcolors.Normalize(vmin=20, vmax=100)

    for r in range(16):
        for c in range(11):
            v = mat[r, c]
            if v == 0:
                fc = sp.CONTRAST
                tc = "white"
                fw = "bold"
            else:
                fc = cmap_avail(norm_avail(v))
                tc = "white" if v >= 72 else sp.INK
                fw = "normal"
            rect = mpatches.Rectangle((c - 0.48, r - 0.46), 0.96, 0.92,
                                      facecolor=fc, edgecolor="white", linewidth=0.7)
            ax_bot.add_patch(rect)
            ax_bot.text(c, r, f"{int(v)}", ha="center", va="center",
                        fontsize=6.5, color=tc, fontweight=fw)

    for sep in (2.5, 4.5, 9.5):
        ax_bot.axhline(sep, color=sp.INK2, linewidth=0.75)

    ax_bot.set_xlim(-0.55, 10.55)
    ax_bot.set_ylim(15.55, -0.55)
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels([str(i + 1) for i in x])
    for i, tick in enumerate(ax_bot.get_xticklabels()):
        if has_all7[i]:
            tick.set_color(sp.FOCAL)
            tick.set_fontweight("bold")
    ax_bot.set_yticks(np.arange(16))
    ax_bot.set_yticklabels(labels, fontsize=7.2)
    ax_bot.set_xlabel("研究编号（* 标出 7 个建模预测因子；蓝字研究进入完整病例分析）")
    ax_bot.grid(False)
    for spine in ("top", "right", "left", "bottom"):
        ax_bot.spines[spine].set_visible(False)
    ax_bot.tick_params(length=0)

    ax_dom.set_xlim(0, 1)
    ax_dom.axis("off")
    domains = [
        (0, 2, "核心\n预测因子"),
        (3, 4, "继发性\n损伤"),
        (5, 9, "头颅 CT\n特征"),
        (10, 15, "实验室\n指标"),
    ]
    for r0, r1, text in domains:
        ax_dom.plot([0.06, 0.14, 0.14, 0.06], [r0 - 0.35, r0 - 0.35, r1 + 0.35, r1 + 0.35],
                    color=sp.INK2, lw=0.8)
        ax_dom.text(0.22, 0.5 * (r0 + r1), text, ha="left", va="center",
                    fontsize=6.8, color=sp.INK2)

    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)
    ax_leg.add_patch(mpatches.Rectangle((0.04, 0.68), 0.21, 0.19, facecolor=sp.CONTRAST, edgecolor="white"))
    ax_leg.text(0.30, 0.775, "0% 系统缺失", ha="left", va="center", fontsize=6.5, color=sp.CONTRAST, fontweight="bold")
    grad = np.linspace(25, 100, 60).reshape(1, -1)
    ax_leg.imshow(grad, aspect="auto", cmap=cmap_avail, norm=norm_avail, extent=[0.04, 0.94, 0.32, 0.48])
    ax_leg.text(0.04, 0.54, "可用率（%）", ha="left", va="bottom", fontsize=6.4, color=sp.INK2)
    ax_leg.text(0.04, 0.25, "30", ha="left", va="top", fontsize=6.2, color=sp.INK2)
    ax_leg.text(0.49, 0.25, "70", ha="center", va="top", fontsize=6.2, color=sp.INK2)
    ax_leg.text(0.94, 0.25, "100", ha="right", va="top", fontsize=6.2, color=sp.INK2)

    sp.save(fig, OUT / "S08-missing-matrix")


def fig_imp_outcome(seed=20260801, n_reps=100, M=10):
    """模拟多中心二分类结局：插补模型遗漏结局 Y 或研究/完整协变量对回归系数的影响。"""
    rng = np.random.default_rng(seed)
    K, nj = 10, 300
    N = K * nj
    study = np.repeat(np.arange(K), nj)
    S_dum = np.eye(K)[study][:, 1:]
    b1_true, b2_true = 0.50, 0.80
    miss_rates = [0.10, 0.20, 0.30, 0.40, 0.50]

    b2_res = {m: {r: [] for r in miss_rates} for m in ("full", "no_y", "no_syx")}
    at40 = {m: [] for m in ("cc", "full", "no_y", "no_syx")}

    for r in miss_rates:
        p_study = np.clip(r + np.linspace(-0.22, 0.22, K) * (r / 0.30), 0.02, 0.92)
        p_study = np.clip(p_study * (r / p_study.mean()), 0.02, 0.92)
        for _ in range(n_reps):
            sj = rng.normal(0.0, 0.7, K)
            s_i = sj[study]
            x1 = rng.normal(0.0, 1.0, N)
            x2 = 0.5 * s_i + 0.4 * x1 + rng.normal(0.0, 1.0, N)
            x3 = 0.45 * x2 + rng.normal(0.0, 1.0, N)
            lp = -0.3 + 0.5 * s_i + b1_true * x1 + b2_true * x2
            y = rng.binomial(1, 1.0 / (1.0 + np.exp(-lp)))

            mis = rng.random(N) < p_study[study]
            obs = ~mis
            X_base = np.column_stack([np.ones(N), S_dum, x1])

            if r == 0.40:
                X_cc = np.column_stack([X_base[obs], x2[obs]])
                p_cc = sm.Logit(y[obs], X_cc).fit(disp=0).params
                at40["cc"].append((p_cc[-2], p_cc[-1]))

            W_map = {
                "full": np.column_stack([np.ones(N), S_dum, x1, x3, y]),
                "no_y": np.column_stack([np.ones(N), S_dum, x1, x3]),
                "no_syx": np.column_stack([np.ones(N), x3]),
            }
            for mode, W in W_map.items():
                Wo, xo = W[obs], x2[obs]
                Wm = W[mis]
                no, q = Wo.shape
                XtXi = np.linalg.inv(Wo.T @ Wo)
                gh = XtXi @ (Wo.T @ xo)
                rss = float(np.sum((xo - Wo @ gh) ** 2))
                L = np.linalg.cholesky(XtXi)
                b1_list, b2_list = [], []
                for _m in range(M):
                    s2 = rss / rng.chisquare(no - q)
                    gs = gh + np.sqrt(s2) * (L @ rng.standard_normal(q))
                    x2_imp = x2.copy()
                    x2_imp[mis] = Wm @ gs + rng.normal(0.0, np.sqrt(s2), int(mis.sum()))
                    p_hat = sm.Logit(y, np.column_stack([X_base, x2_imp])).fit(disp=0).params
                    b1_list.append(p_hat[-2])
                    b2_list.append(p_hat[-1])
                b2_res[mode][r].append(float(np.mean(b2_list)))
                if r == 0.40:
                    at40[mode].append((float(np.mean(b1_list)), float(np.mean(b2_list))))

    parts = []
    for mode, lab in (("full", "完整插补"), ("no_y", "遗漏结局"), ("no_syx", "遗漏结局+研究+X1")):
        m10 = np.mean(b2_res[mode][0.10])
        m40 = np.mean(b2_res[mode][0.40])
        m50 = np.mean(b2_res[mode][0.50])
        parts.append(f"{lab} b2(10%/40%/50%)={m10:.3f}/{m40:.3f}/{m50:.3f}")
    arr_cc = np.array(at40["cc"])
    arr_full = np.array(at40["full"])
    arr_noy = np.array(at40["no_y"])
    arr_nosyx = np.array(at40["no_syx"])
    print(
        f"[S08-imp-outcome] 模拟 K={K}, N={N}, 重复 {n_reps} 次, M={M} (真值 b1={b1_true:.2f}, b2={b2_true:.2f}) | "
        + "；".join(parts)
        + f" | 40%缺失 b1(CC/完整/遗漏Y/遗漏全无缺失列)="
        f"{arr_cc[:,0].mean():.3f}/{arr_full[:,0].mean():.3f}/{arr_noy[:,0].mean():.3f}/{arr_nosyx[:,0].mean():.3f}"
        f"；40%缺失 b2 相对衰减: 遗漏Y {(1 - arr_noy[:,1].mean()/b2_true):.1%}, 遗漏全列 {(1 - arr_nosyx[:,1].mean()/b2_true):.1%}",
        flush=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05), gridspec_kw={"width_ratios": [1.12, 1.05]})

    ax = axes[0]
    pct = np.array(miss_rates) * 100
    styles = [
        ("full", "完整插补模型（含结局、研究与 X1）", sp.FOCAL, "o"),
        ("no_y", "遗漏结局 Y", sp.CONTRAST, "s"),
        ("no_syx", "同时遗漏结局、研究与 X1", sp.GREEN, "^"),
    ]
    for mode, lab, colr, mk in styles:
        means = np.array([np.mean(b2_res[mode][r]) for r in miss_rates])
        q25 = np.array([np.quantile(b2_res[mode][r], 0.25) for r in miss_rates])
        q75 = np.array([np.quantile(b2_res[mode][r], 0.75) for r in miss_rates])
        ax.plot(pct, means, f"-{mk}", color=colr, ms=4.2, lw=1.5, label=lab)
        ax.fill_between(pct, q25, q75, color=colr, alpha=0.14, lw=0)

    ax.axhline(b2_true, color=sp.INK2, ls="--", lw=0.9)
    ax.text(10.5, 0.855, "真实系数 = 0.80", ha="left", va="bottom",
            fontsize=6.8, color=sp.INK2)
    ax.set_xticks(pct)
    ax.set_xlim(7, 53)
    ax.set_ylim(0.28, 0.93)
    ax.set_xlabel("预测因子 X2 的缺失比例（%）")
    ax.set_ylabel("X2 的估计回归系数")
    ax.legend(loc="lower left", fontsize=6.4)
    ax.set_title("遗漏结局导致含缺失因子效应稀释", loc="left")

    ax = axes[1]
    order = [
        ("cc", "完整病例分析\n（CC）"),
        ("full", "完整插补模型\n（全列保留）"),
        ("no_y", "遗漏结局 Y"),
        ("no_syx", "遗漏结局、\n研究与 X1"),
    ]
    ys = np.arange(len(order))
    ax.axvline(b1_true, color=sp.CONTRAST, ls=":", lw=0.9, alpha=0.8)
    ax.axvline(b2_true, color=sp.FOCAL, ls="--", lw=0.9, alpha=0.8)
    ax.text(b1_true, -0.60, "X1 真值 0.50", ha="center", va="bottom", fontsize=6.4, color=sp.CONTRAST)
    ax.text(b2_true, -0.60, "X2 真值 0.80", ha="center", va="bottom", fontsize=6.4, color=sp.FOCAL)

    for idx, (mode, _) in enumerate(order):
        arr = np.array(at40[mode])
        for col_i, colr, mk, dy, lab in (
            (0, sp.CONTRAST, "D", -0.13, "完整因子 X1" if idx == 0 else None),
            (1, sp.FOCAL, "o", 0.13, "含缺失因子 X2" if idx == 0 else None),
        ):
            vals = arr[:, col_i]
            m_val = vals.mean()
            lo, hi = np.quantile(vals, [0.05, 0.95])
            ax.plot([lo, hi], [idx + dy, idx + dy], color=colr, lw=1.4, alpha=0.85)
            ax.plot(m_val, idx + dy, mk, color=colr, ms=4.5, label=lab)

    ax.set_yticks(ys, [lab for _, lab in order], fontsize=7.0)
    ax.set_ylim(3.62, -0.85)
    ax.set_xlim(0.32, 0.96)
    ax.set_xlabel("回归系数均值与 5%-95% 分位区间")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=6.4, frameon=True, facecolor="white", edgecolor="none")
    ax.set_title("缺失 40% 时对两类因子的连锁影响", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S08-imp-outcome")


def _cluster_suffstats(y, z, g, K_obs):
    """预计算各观测研究的充分统计量，加速随机截距 REML 与贝叶斯抽样。"""
    X = np.column_stack([np.ones(len(y)), z])
    XtX_tot = X.T @ X
    Xty_tot = X.T @ y
    yy_tot = float(y @ y)
    ns = np.empty(K_obs)
    sX = np.empty((K_obs, 2))
    sy = np.empty(K_obs)
    for k in range(K_obs):
        idx = g == k
        ns[k] = float(idx.sum())
        sX[k] = X[idx].sum(0)
        sy[k] = float(y[idx].sum())
    return XtX_tot, Xty_tot, yy_tot, ns, sX, sy


def _reml_posterior_grid(suff, n_obs, grid):
    """在一维 log(tau^2/sigma^2) 网格上一次性计算精确 REML 后验权重与 GLS 量。"""
    XtX_tot, Xty_tot, yy_tot, ns, sX, sy = suff
    df = n_obs - 2
    rhos = np.exp(grid)
    logp = np.empty(len(grid))
    cov_list = []
    bhat_list = []
    quad_list = np.empty(len(grid))

    for i, rho in enumerate(rhos):
        c = rho / (1.0 + ns * rho)
        XtViX = XtX_tot - (sX.T * c) @ sX
        XtViy = Xty_tot - sX.T @ (c * sy)
        yViy = yy_tot - float(np.sum(c * sy * sy))
        logdetV = float(np.sum(np.log(1.0 + ns * rho)))
        cov_b = np.linalg.inv(XtViX)
        b_hat = cov_b @ XtViy
        quad = max(yViy - float(b_hat @ XtViy), 1e-12)
        _, logdetX = np.linalg.slogdet(XtViX)
        neg_reml = 0.5 * (logdetV + logdetX + df * np.log(quad / df))
        logp[i] = -neg_reml + 0.5 * grid[i]
        cov_list.append(cov_b)
        bhat_list.append(b_hat)
        quad_list[i] = quad

    logp -= logp.max()
    w = np.exp(logp)
    w /= w.sum()
    return w, cov_list, bhat_list, quad_list


def _draw_multilevel_mi(y_obs, z_obs, g_obs, z_all, g_all, mis_mask, K_obs, K_tot, M, rng,
                        only_study=None):
    grid = np.linspace(-10.0, 4.0, 80)
    suff = _cluster_suffstats(y_obs, z_obs, g_obs, K_obs)
    w, cov_list, bhat_list, quad_list = _reml_posterior_grid(suff, len(y_obs), grid)
    ns, sX, sy = suff[3], suff[4], suff[5]
    df = len(y_obs) - 2
    chosen = rng.choice(len(grid), size=M, p=w)

    if only_study is not None:
        idx_s = g_all == only_study
        z_s = z_all[idx_s]
        n_s = len(z_s)
        means = np.empty(M)
        for m, gi in enumerate(chosen):
            rho = np.exp(grid[gi])
            s2 = quad_list[gi] / rng.chisquare(df)
            b_star = bhat_list[gi] + np.sqrt(s2) * (np.linalg.cholesky(cov_list[gi]) @ rng.standard_normal(2))
            u_new = rng.normal(0.0, np.sqrt(rho * s2))
            x_s = b_star[0] + b_star[1] * z_s + u_new + rng.normal(0.0, np.sqrt(s2), n_s)
            means[m] = float(x_s.mean())
        return means

    imps = np.empty((M, len(z_all)))
    n_mis = int(mis_mask.sum())
    g_mis = g_all[mis_mask]
    z_mis = z_all[mis_mask]
    for m, gi in enumerate(chosen):
        rho = np.exp(grid[gi])
        s2 = quad_list[gi] / rng.chisquare(df)
        tau2 = rho * s2
        b_star = bhat_list[gi] + np.sqrt(s2) * (np.linalg.cholesky(cov_list[gi]) @ rng.standard_normal(2))
        u = np.empty(K_tot)
        r_mean = (sy - sX @ b_star) / ns
        lam = tau2 / (tau2 + s2 / ns)
        u[:K_obs] = rng.normal(lam * r_mean, np.sqrt(lam * s2 / ns))
        u[K_obs:] = rng.normal(0.0, np.sqrt(tau2), K_tot - K_obs)
        x_imp = np.empty(len(z_all))
        x_imp[~mis_mask] = y_obs
        x_imp[mis_mask] = b_star[0] + b_star[1] * z_mis + u[g_mis] + rng.normal(0.0, np.sqrt(s2), n_mis)
        imps[m] = x_imp
    return imps


def _draw_single_level_mi(y_obs, z_obs, g_obs, z_all, g_all, mis_mask, K_obs, M, rng,
                          mode="fe", only_study=None):
    if mode == "fe":
        So = np.eye(K_obs)[g_obs][:, 1:]
        Wo = np.column_stack([np.ones(len(y_obs)), z_obs, So])
    else:
        Wo = np.column_stack([np.ones(len(y_obs)), z_obs])

    q = Wo.shape[1]
    XtXi = np.linalg.inv(Wo.T @ Wo)
    gh = XtXi @ (Wo.T @ y_obs)
    rss = float(np.sum((y_obs - Wo @ gh) ** 2))
    L = np.linalg.cholesky(XtXi)
    df = len(y_obs) - q

    if only_study is not None:
        idx_s = g_all == only_study
        z_s = z_all[idx_s]
        n_s = len(z_s)
        if mode == "fe":
            Ws = np.column_stack([np.ones(n_s), z_s, np.zeros((n_s, K_obs - 1))])
        else:
            Ws = np.column_stack([np.ones(n_s), z_s])
        means = np.empty(M)
        for m in range(M):
            s2 = rss / rng.chisquare(df)
            gs = gh + np.sqrt(s2) * (L @ rng.standard_normal(q))
            x_s = Ws @ gs + rng.normal(0.0, np.sqrt(s2), n_s)
            means[m] = float(x_s.mean())
        return means

    if mode == "fe":
        Sa = np.zeros((len(z_all), K_obs - 1))
        for k in range(1, K_obs):
            Sa[g_all == k, k - 1] = 1.0
        Wa = np.column_stack([np.ones(len(z_all)), z_all, Sa])
    else:
        Wa = np.column_stack([np.ones(len(z_all)), z_all])

    imps = np.empty((M, len(z_all)))
    W_mis = Wa[mis_mask]
    n_mis = int(mis_mask.sum())
    for m in range(M):
        s2 = rss / rng.chisquare(df)
        gs = gh + np.sqrt(s2) * (L @ rng.standard_normal(q))
        x_imp = np.empty(len(z_all))
        x_imp[~mis_mask] = y_obs
        x_imp[mis_mask] = W_mis @ gs + rng.normal(0.0, np.sqrt(s2), n_mis)
        imps[m] = x_imp
    return imps


def fig_multilevel_imp(seed=20260802, n_reps=300, M_cov=20):
    """模拟 11 项研究（7 项偶发缺失 10%，4 项整项系统缺失）下单层与多层随机效应插补对比。"""
    rng = np.random.default_rng(seed)
    K_obs, K_sys, nj = 7, 4, 250
    K_tot = K_obs + K_sys
    N = K_tot * nj
    g_all = np.repeat(np.arange(K_tot), nj)

    tau_demo = 0.8
    u_demo = np.array([0.65, -0.75, 0.25, -0.35, 0.95, -0.55, -0.15, -0.90, 0.70, -0.25, 0.85])
    z_demo = rng.normal(0.0, 1.0, N)
    x_demo = 5.0 + u_demo[g_all] + 0.5 * z_demo + rng.normal(0.0, 1.0, N)
    mis_demo = (g_all >= K_obs) | (rng.random(N) < 0.10)
    obs_demo = ~mis_demo

    imps_fe_demo = _draw_single_level_mi(
        x_demo[obs_demo], z_demo[obs_demo], g_all[obs_demo], z_demo, g_all, mis_demo, K_obs, 10, rng, "fe"
    )
    imps_ml_demo = _draw_multilevel_mi(
        x_demo[obs_demo], z_demo[obs_demo], g_all[obs_demo], z_demo, g_all, mis_demo, K_obs, K_tot, 10, rng
    )
    true_means = np.array([x_demo[g_all == k].mean() for k in range(K_tot)])
    fe_means = np.array([[imps_fe_demo[m, g_all == k].mean() for m in range(10)] for k in range(K_tot)])
    ml_means = np.array([[imps_ml_demo[m, g_all == k].mean() for m in range(10)] for k in range(K_tot)])

    sd_fe_sys = float(np.mean(fe_means[K_obs:].std(axis=1, ddof=1)))
    sd_ml_sys = float(np.mean(ml_means[K_obs:].std(axis=1, ddof=1)))

    taus = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    cov_res = {m: [] for m in ("pool", "fe", "ml")}
    crit = tdist.ppf(0.975, M_cov - 1)
    idx_s = g_all == K_obs

    for tau in taus:
        hits = {m: 0 for m in ("pool", "fe", "ml")}
        for _ in range(n_reps):
            u_true = rng.normal(0.0, tau, K_tot)
            z_all = rng.normal(0.0, 1.0, N)
            x_true = 5.0 + u_true[g_all] + 0.5 * z_all + rng.normal(0.0, 1.0, N)
            mis = (g_all >= K_obs) | (rng.random(N) < 0.10)
            obs = ~mis
            true_m = float(x_true[idx_s].mean())

            ms_ml = _draw_multilevel_mi(
                x_true[obs], z_all[obs], g_all[obs], z_all, g_all, mis, K_obs, K_tot, M_cov, rng,
                only_study=K_obs,
            )
            ms_fe = _draw_single_level_mi(
                x_true[obs], z_all[obs], g_all[obs], z_all, g_all, mis, K_obs, M_cov, rng,
                mode="fe", only_study=K_obs,
            )
            ms_pl = _draw_single_level_mi(
                x_true[obs], z_all[obs], g_all[obs], z_all, g_all, mis, K_obs, M_cov, rng,
                mode="pool", only_study=K_obs,
            )
            for name, ms in (("pool", ms_pl), ("fe", ms_fe), ("ml", ms_ml)):
                hw = crit * np.sqrt((1.0 + 1.0 / M_cov) * ms.var(ddof=1))
                if ms.mean() - hw <= true_m <= ms.mean() + hw:
                    hits[name] += 1
        for name in ("pool", "fe", "ml"):
            cov_res[name].append(100.0 * hits[name] / n_reps)

    print(
        f"[S08-multilevel-imp] 左图(tau={tau_demo}, M=10) 系统缺失研究 8-11 插补均值平均插补间 SD: "
        f"单层固定效应 {sd_fe_sys:.3f} vs 多层随机效应 {sd_ml_sys:.3f} | "
        f"右图({n_reps}次重复, M={M_cov}) 95% 区间覆盖率(tau=0/0.2/0.4/0.6/0.8/1.0): "
        f"多层 {'/'.join(f'{v:.1f}%' for v in cov_res['ml'])}, "
        f"单层固定效应 {'/'.join(f'{v:.1f}%' for v in cov_res['fe'])}, "
        f"单层合并 {'/'.join(f'{v:.1f}%' for v in cov_res['pool'])}",
        flush=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2), gridspec_kw={"width_ratios": [1.32, 1.0]})

    ax = axes[0]
    ax.axvspan(6.5, 10.65, color="#F3F2EE", zorder=0)
    ax.axvline(6.5, color=sp.INK2, ls="--", lw=0.8)

    xs = np.arange(K_tot)
    for k in range(K_tot):
        ax.plot([k - 0.18, k - 0.18], [fe_means[k].min(), fe_means[k].max()],
                color=sp.CONTRAST, lw=1.4, zorder=2)
        ax.scatter(np.full(10, k - 0.18), fe_means[k], s=7, color=sp.CONTRAST, alpha=0.65, zorder=3,
                   label="单层固定效应插补（M = 10）" if k == 0 else None)
        ax.plot([k + 0.18, k + 0.18], [ml_means[k].min(), ml_means[k].max()],
                color=sp.FOCAL, lw=1.4, zorder=2)
        ax.scatter(np.full(10, k + 0.18), ml_means[k], s=7, color=sp.FOCAL, alpha=0.65, zorder=3,
                   label="多层随机效应插补（M = 10）" if k == 0 else None)
    ax.scatter(xs, true_means, marker="D", s=20, color=sp.GREEN, edgecolor="white", linewidth=0.4,
               zorder=5, label="各研究真实均值")

    y_lo = min(float(ml_means.min()), float(true_means.min())) - 0.45
    y_hi = max(float(ml_means.max()), float(true_means.max())) + 0.85
    ax.text(3.0, y_hi - 0.12, "偶发性缺失 10%", ha="center", va="top", fontsize=6.6, color=sp.INK2)
    ax.text(8.55, y_hi - 0.12, "整项系统性缺失", ha="center", va="top", fontsize=6.6, color=sp.INK2, fontweight="bold")
    ax.set_xticks(xs, [str(i + 1) for i in xs])
    ax.set_xlim(-0.6, 10.65)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("研究编号")
    ax.set_ylabel("连续预测因子 X 的研究均值")
    ax.legend(loc="lower left", fontsize=6.1, frameon=True, facecolor="white", edgecolor="none")
    ax.set_title("10 次插补的各研究均值（tau = 0.8）", loc="left")

    ax = axes[1]
    ax.axhline(95.0, color=sp.INK2, ls=":", lw=0.9)
    ax.plot(taus, cov_res["ml"], "-o", color=sp.FOCAL, ms=4.2, lw=1.6, label="多层随机效应插补")
    ax.plot(taus, cov_res["fe"], "-s", color=sp.CONTRAST, ms=4.2, lw=1.5, label="单层固定效应插补")
    ax.plot(taus, cov_res["pool"], "--^", color=sp.INK2, ms=4.0, lw=1.3, label="单层合并插补（忽略研究）")
    ax.text(1.01, 100.5, "名义 95%", ha="right", va="bottom", fontsize=6.4, color=sp.INK2)
    ax.set_xticks(taus)
    ax.set_xlim(-0.04, 1.05)
    ax.set_ylim(0, 111)
    ax.set_xlabel("研究间随机截距标准差 tau")
    ax.set_ylabel("系统性缺失研究均值的 95% 覆盖率（%）")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.56), fontsize=6.3,
              frameon=True, facecolor="white", edgecolor="none")
    ax.set_title("系统性缺失研究的区间覆盖率", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S08-multilevel-imp")


def fig_cc_si_mi():
    """原书表 8.5 中 5 个含缺失预测因子在 CC、SI 与 MI 下的多变量系数及简化评分对比。"""
    items = [
        ("瞳孔：一侧无反应", 0.51, 0.46, 0.50, 5, 5, 5),
        ("瞳孔：双侧无反应", 0.94, 0.91, 0.98, 9, 9, 10),
        ("低氧血症", 0.49, 0.37, 0.29, 5, 4, 3),
        ("低血压", 0.68, 0.47, 0.50, 7, 5, 5),
        ("CT 分级：3-4 级", 0.77, 0.51, 0.50, 8, 5, 5),
        ("CT 分级：5-6 级", 0.67, 0.37, 0.37, 7, 4, 4),
        ("外伤性 SAH", 0.84, 0.62, 0.63, 8, 6, 6),
    ]
    df = pd.DataFrame(items, columns=["label", "cc_b", "si_b", "mi_b", "cc_s", "si_s", "mi_s"])
    df["diff_cc_mi_s"] = (df["cc_s"] - df["mi_s"]).abs()
    df["diff_si_mi_s"] = (df["si_s"] - df["mi_s"]).abs()
    max_si_mi_b = float((df["si_b"] - df["mi_b"]).abs().max())
    max_si_mi_s = int(df["diff_si_mi_s"].max())
    max_cc_mi_b = float((df["cc_b"] - df["mi_b"]).abs().max())
    max_cc_mi_s = int(df["diff_cc_mi_s"].max())

    print(
        f"[S08-cc-si-mi] 表 8.5 含缺失的 5 个预测因子（7 个条目）| "
        f"SI 与 MI 系数最大差 {max_si_mi_b:.2f}（低氧血症 0.37 vs 0.29），评分差 <= {max_si_mi_s} 分；"
        f"CC 与 MI 系数最大差 {max_cc_mi_b:.2f}（CT 分级 5-6 级 0.67 vs 0.37），"
        f"评分最大差 {max_cc_mi_s} 分（CT 分级 3-4 级 8 vs 5；CT 分级 5-6 级 7 vs 4）",
        flush=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.35), sharey=True,
                             gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.08})
    ys = np.arange(len(df))

    for ax in axes:
        for idx in (4, 5):
            ax.axhspan(idx - 0.44, idx + 0.44, color="#F3F2EE", zorder=0)

    ax = axes[0]
    for idx, row in df.iterrows():
        lo = min(row["cc_b"], row["si_b"], row["mi_b"])
        hi = max(row["cc_b"], row["si_b"], row["mi_b"])
        ax.plot([lo, hi], [idx, idx], color=sp.LIGHT, lw=1.6, zorder=1)
    ax.scatter(df["cc_b"], ys - 0.12, marker="^", s=34, color=sp.CONTRAST, zorder=4,
               label="完整病例 CC（n = 2428，3 项研究）")
    ax.scatter(df["si_b"], ys, marker="s", s=26, color=sp.GREEN, zorder=3,
               label="单一插补 SI（n = 8530，11 项研究）")
    ax.scatter(df["mi_b"], ys + 0.12, marker="o", s=30, color=sp.FOCAL, zorder=4,
               label="多重插补 MI（n = 8530，11 项研究）")

    ax.set_yticks(ys, df["label"], fontsize=7.4)
    ax.set_ylim(len(df) - 0.45, -0.55)
    ax.set_xlim(0.18, 1.08)
    ax.set_xlabel("多变量回归系数（对数比值比）")
    ax.grid(axis="y", visible=False)
    ax.set_title("多变量回归系数", loc="left")

    ax = axes[1]
    h = 0.24
    ax.barh(ys - h, df["cc_s"], height=h, color=sp.CONTRAST, edgecolor="white", lw=0.4, zorder=2)
    ax.barh(ys, df["si_s"], height=h, color=sp.GREEN, edgecolor="white", lw=0.4, zorder=2)
    ax.barh(ys + h, df["mi_s"], height=h, color=sp.FOCAL, edgecolor="white", lw=0.4, zorder=2)
    for idx, row in df.iterrows():
        ax.text(row["cc_s"] + 0.18, idx - h, str(int(row["cc_s"])), va="center", ha="left",
                fontsize=6.3, color=sp.CONTRAST, fontweight="bold" if idx in (4, 5) else "normal")
        ax.text(row["si_s"] + 0.18, idx, str(int(row["si_s"])), va="center", ha="left",
                fontsize=6.3, color=sp.GREEN)
        ax.text(row["mi_s"] + 0.18, idx + h, str(int(row["mi_s"])), va="center", ha="left",
                fontsize=6.3, color=sp.FOCAL, fontweight="bold" if idx in (4, 5) else "normal")
        if idx in (4, 5):
            ax.text(10.8, idx, "差 3 分", va="center", ha="center", fontsize=6.4,
                    color=sp.CONTRAST, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=sp.CONTRAST, lw=0.6))

    ax.set_xlim(0, 12.2)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("简化预后评分（系数乘 10 取整）")
    ax.grid(axis="y", visible=False)
    ax.set_title("简化预后评分（灰底为差值 > 2 分项）", loc="left")

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, fontsize=6.8,
               bbox_to_anchor=(0.55, 1.03), frameon=False, columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    sp.save(fig, OUT / "S08-cc-si-mi")


if __name__ == "__main__":
    fig_missing_matrix()
    fig_imp_outcome()
    fig_multilevel_imp()
    fig_cc_si_mi()
