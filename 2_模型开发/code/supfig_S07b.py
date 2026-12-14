"""S07b 第 7 章后半（7.4–7.7 节）补充图。
在卷目录（2_模型开发/）下运行：
    python3 code/supfig_S07b.py
可通过环境变量 SUPFIG_OUT 指定输出目录（默认 figures/sup）。
图中引用的数字在运行时打印，图注以打印结果为准。

S07b-nonlinear-imp  二次项预测模型中“先插补再变换”与“先变换再插补”的比较（7.4.2 节）
S07b-outcome-imp    插补模型纳入或遗漏结局 y 对条件均值插补与多重插补的影响（7.4.3 节）
S07b-logit-mech     二分类结局 logistic 模型在五种缺失机制下 CC 与 MI 的比较（7.5.2 节）
S07b-miss-ind       缺失指示变量法在完全随机缺失下对完整预测因子系数的偏倚（7.6.2 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def bayes_lin_imp(Z_obs, y_obs, Z_mis, rng):
    """正态线性插补模型的精确贝叶斯后验抽样（Jeffreys 先验）。"""
    n_obs, p = Z_obs.shape
    XtX_inv = np.linalg.inv(Z_obs.T @ Z_obs)
    beta_hat = XtX_inv @ (Z_obs.T @ y_obs)
    resid = y_obs - Z_obs @ beta_hat
    sigma2 = float(resid @ resid) / rng.chisquare(n_obs - p)
    L = np.linalg.cholesky(sigma2 * XtX_inv)
    beta_star = beta_hat + L @ rng.standard_normal(p)
    return Z_mis @ beta_star + rng.normal(0.0, np.sqrt(sigma2), size=Z_mis.shape[0])


def fit_logit_irls(X, y, max_iter=25, tol=1e-7):
    """用 Newton-Raphson / IRLS 拟合二分类 logistic 回归，返回系数、协方差矩阵与预测概率。"""
    p = X.shape[1]
    b = np.zeros(p)
    eye = 1e-9 * np.eye(p)
    for _ in range(max_iter):
        eta = np.clip(X @ b, -30.0, 30.0)
        mu = expit(eta)
        w = np.maximum(mu * (1.0 - mu), 1e-10)
        step = np.linalg.solve(X.T @ (X * w[:, None]) + eye, X.T @ (y - mu))
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    eta = np.clip(X @ b, -30.0, 30.0)
    mu = expit(eta)
    w = np.maximum(mu * (1.0 - mu), 1e-10)
    cov = np.linalg.inv(X.T @ (X * w[:, None]) + eye)
    return b, cov, mu


def bayes_logit_imp(Z_obs, x_obs, Z_mis, rng):
    """二分类变量的近似贝叶斯 logistic 插补抽样。"""
    b, cov, _ = fit_logit_irls(Z_obs, x_obs)
    L = np.linalg.cholesky(cov)
    b_star = b + L @ rng.standard_normal(Z_obs.shape[1])
    return (rng.random(Z_mis.shape[0]) < expit(Z_mis @ b_star)).astype(float)


def ols_fit_r2(X, y):
    """最小二乘拟合，返回系数向量与 R^2。"""
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    yhat = X @ b
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return b, 1.0 - ss_res / ss_tot


def fig_nonlinear_imp(seed=742, n=500, reps=200, M=20):
    """7.4.2 节：二次项模型中先插补再平方 vs 先平方再插补。"""
    rng = np.random.default_rng(seed)
    b_itt, b_tti, b_trunc = [], [], []
    demo = None

    for rep in range(reps):
        x = rng.normal(0.0, 1.0, n)
        y = 0.6 * x + 0.6 * (x ** 2) + rng.normal(0.0, 1.0, n)
        obs = rng.random(n) >= 0.40  # 40% MCAR
        Z_obs = np.column_stack([np.ones(obs.sum()), y[obs]])
        Z_mis = np.column_stack([np.ones((~obs).sum()), y[~obs]])
        Zx_obs = np.column_stack([np.ones(obs.sum()), y[obs], x[obs]])

        itt_m, tti_m, tr_m = [], [], []
        for m in range(M):
            # 1) 先插补再平方（仅对 x 做线性插补，随后平方）
            x_itt = x.copy()
            x_itt[~obs] = bayes_lin_imp(Z_obs, x[obs], Z_mis, rng)
            X1 = np.column_stack([np.ones(n), x_itt, x_itt ** 2])
            itt_m.append(np.linalg.lstsq(X1, y, rcond=None)[0])

            # 2) 先平方再插补（联合插补 x 与 z = x^2，分解为 x|y 与 z|y,x）
            x_tti = x.copy()
            z_tti = (x ** 2).copy()
            x_tti[~obs] = bayes_lin_imp(Z_obs, x[obs], Z_mis, rng)
            Zx_mis = np.column_stack([np.ones((~obs).sum()), y[~obs], x_tti[~obs]])
            z_tti[~obs] = bayes_lin_imp(Zx_obs, (x[obs]) ** 2, Zx_mis, rng)
            X2 = np.column_stack([np.ones(n), x_tti, z_tti])
            tti_m.append(np.linalg.lstsq(X2, y, rcond=None)[0])

            # 3) 若强行将负的 z 截断为 0
            z_tr = z_tti.copy()
            z_tr[~obs] = np.maximum(z_tr[~obs], 0.0)
            X3 = np.column_stack([np.ones(n), x_tti, z_tr])
            tr_m.append(np.linalg.lstsq(X3, y, rcond=None)[0])

            if rep == 0 and m == 0:
                demo = (x[obs], (x[obs]) ** 2, x_tti[~obs], z_tti[~obs])

        b_itt.append(np.mean(itt_m, axis=0))
        b_tti.append(np.mean(tti_m, axis=0))
        b_trunc.append(np.mean(tr_m, axis=0))

    b_itt = np.asarray(b_itt)
    b_tti = np.asarray(b_tti)
    b_trunc = np.asarray(b_trunc)
    m_itt, m_tti, m_tr = b_itt.mean(axis=0), b_tti.mean(axis=0), b_trunc.mean(axis=0)
    neg_pct = 100.0 * np.mean(demo[3] < 0.0)
    print(
        f"[S07b-nonlinear-imp] 真实 (b0,b1,b2)=(0.00, 0.60, 0.60); "
        f"先插补再平方均值 ({m_itt[0]:.2f}, {m_itt[1]:.2f}, {m_itt[2]:.2f}); "
        f"先平方再插补均值 ({m_tti[0]:.2f}, {m_tti[1]:.2f}, {m_tti[2]:.2f}); "
        f"强行截断 z>=0 均值 ({m_tr[0]:.2f}, {m_tr[1]:.2f}, {m_tr[2]:.2f}); "
        f"示例单次插补中 z<0 占比 {neg_pct:.1f}%"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.95))

    # 左图：单次先平方再插补中观测点与插补点的 (x, x^2) 分布
    ax = axes[0]
    xg = np.linspace(-2.5, 2.5, 200)
    ax.plot(xg, xg ** 2, color=sp.INK2, ls="--", lw=0.9, zorder=1, label=r"抛物线 $z = x^2$")
    ax.scatter(demo[0], demo[1], s=10, color=sp.LIGHT, edgecolor=sp.INK2, lw=0.3,
               alpha=0.85, zorder=2, label="观测点")
    ax.scatter(demo[2], demo[3], s=11, color=sp.FOCAL, alpha=0.65,
               zorder=3, label="插补点（先平方再插补）")
    ax.axhline(0.0, color=sp.GRID, lw=0.8, zorder=0)
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.2, 7.3)
    ax.set_xlabel(r"$x$（观测值或插补值）")
    ax.set_ylabel(r"二次项 $z$（观测的 $x^2$ 或插补值）")
    ax.legend(loc="upper center", fontsize=6.6, handletextpad=0.4)
    ax.set_title("插补点不必落在抛物线上", loc="left")

    # 右图：200 次重复的平均拟合曲线与 10%-90% 区间
    ax = axes[1]
    xg2 = np.linspace(-2.2, 2.2, 160)
    Xg = np.column_stack([np.ones_like(xg2), xg2, xg2 ** 2])
    y_true = 0.6 * xg2 + 0.6 * (xg2 ** 2)
    curves_itt = b_itt @ Xg.T
    curves_tti = b_tti @ Xg.T

    ax.fill_between(xg2, np.quantile(curves_tti, 0.1, axis=0), np.quantile(curves_tti, 0.9, axis=0),
                    color=sp.FOCAL, alpha=0.16, lw=0)
    ax.fill_between(xg2, np.quantile(curves_itt, 0.1, axis=0), np.quantile(curves_itt, 0.9, axis=0),
                    color=sp.CONTRAST, alpha=0.16, lw=0)
    ax.plot(xg2, curves_tti.mean(axis=0), color=sp.FOCAL, lw=1.8,
            label=f"先平方再插补（平均 $b_2$ = {m_tti[2]:.2f}）")
    ax.plot(xg2, curves_itt.mean(axis=0), color=sp.CONTRAST, lw=1.8,
            label=f"先插补再平方（平均 $b_2$ = {m_itt[2]:.2f}）")
    ax.plot(xg2, y_true, color=sp.INK2, ls="--", lw=1.2,
            label="真实关系（$b_2$ = 0.60）")
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-0.6, 4.6)
    ax.set_xlabel(r"预测因子 $x$")
    ax.set_ylabel(r"预测均值 $\hat{y}$")
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.8)
    ax.set_title("200 次模拟的平均拟合曲线", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S07b-nonlinear-imp")


def fig_outcome_imp(seed=743, n=500, reps=200, M=20):
    """7.4.3 节：插补模型是否纳入结局 y 对条件均值插补与多重插补的影响。"""
    rng = np.random.default_rng(seed)
    pmis_grid = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    keys = ["mi_y", "cm_noy", "mi_noy", "cm_y"]
    b1_mean = {k: [] for k in keys}
    r2_mean = {k: [] for k in keys}
    r2_true_list = []

    for pmis in pmis_grid:
        b1_rep = {k: [] for k in keys}
        r2_rep = {k: [] for k in keys}
        for _ in range(reps):
            x2 = rng.normal(0.0, 1.0, n)
            x1 = 0.5 * x2 + np.sqrt(1.0 - 0.25) * rng.normal(0.0, 1.0, n)
            y = 1.0 * x1 + 1.0 * x2 + rng.normal(0.0, 1.5, n)
            if pmis == pmis_grid[0]:
                _, r2f = ols_fit_r2(np.column_stack([np.ones(n), x1, x2]), y)
                r2_true_list.append(r2f)

            obs = rng.random(n) >= pmis
            Z0_o = np.column_stack([np.ones(obs.sum()), x2[obs]])
            Z0_m = np.column_stack([np.ones((~obs).sum()), x2[~obs]])
            Zy_o = np.column_stack([np.ones(obs.sum()), x2[obs], y[obs]])
            Zy_m = np.column_stack([np.ones((~obs).sum()), x2[~obs], y[~obs]])

            # 条件均值插补（不含 y / 含 y）
            for key, Zo, Zm in (("cm_noy", Z0_o, Z0_m), ("cm_y", Zy_o, Zy_m)):
                g = np.linalg.lstsq(Zo, x1[obs], rcond=None)[0]
                xi = x1.copy()
                xi[~obs] = Zm @ g
                b, r2 = ols_fit_r2(np.column_stack([np.ones(n), xi, x2]), y)
                b1_rep[key].append(b[1])
                r2_rep[key].append(r2)

            # 多重插补（不含 y / 含 y）
            for key, Zo, Zm in (("mi_noy", Z0_o, Z0_m), ("mi_y", Zy_o, Zy_m)):
                bs, rs = [], []
                for _ in range(M):
                    xi = x1.copy()
                    xi[~obs] = bayes_lin_imp(Zo, x1[obs], Zm, rng)
                    b, r2 = ols_fit_r2(np.column_stack([np.ones(n), xi, x2]), y)
                    bs.append(b[1])
                    rs.append(r2)
                b1_rep[key].append(np.mean(bs))
                r2_rep[key].append(np.mean(rs))

        for k in keys:
            b1_mean[k].append(float(np.mean(b1_rep[k])))
            r2_mean[k].append(100.0 * float(np.mean(r2_rep[k])))

    r2_true = 100.0 * float(np.mean(r2_true_list))
    i50 = pmis_grid.index(0.50)
    print(
        f"[S07b-outcome-imp] 真实 b1=1.00, 完整数据 R^2={r2_true:.1f}%; "
        f"50% MCAR 时 b1: MI(含y)={b1_mean['mi_y'][i50]:.2f}, CM(不含y)={b1_mean['cm_noy'][i50]:.2f}, "
        f"MI(不含y)={b1_mean['mi_noy'][i50]:.2f}, CM(含y)={b1_mean['cm_y'][i50]:.2f}; "
        f"50% MCAR 时 R^2: MI(含y)={r2_mean['mi_y'][i50]:.1f}%, CM(不含y)={r2_mean['cm_noy'][i50]:.1f}%, "
        f"MI(不含y)={r2_mean['mi_noy'][i50]:.1f}%, CM(含y)={r2_mean['cm_y'][i50]:.1f}%"
    )

    pct = [int(round(100 * p)) for p in pmis_grid]
    styles = [
        ("mi_y", "多重插补（含 $y$）", sp.FOCAL, "-", "o"),
        ("mi_noy", "多重插补（不含 $y$）", sp.CONTRAST, "-", "s"),
        ("cm_y", "条件均值插补（含 $y$）", sp.PURPLE, "--", "^"),
        ("cm_noy", "条件均值插补（不含 $y$）", sp.GREEN, "--", "D"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.95))

    ax = axes[0]
    ax.axhline(1.0, color=sp.INK2, ls=":", lw=0.9)
    for k, lab, col, ls, mk in styles:
        ax.plot(pct, b1_mean[k], color=col, ls=ls, marker=mk, ms=4, lw=1.6, label=lab)
    ax.set_xticks(pct, [f"{p}%" for p in pct])
    ax.set_ylim(0.25, 2.05)
    ax.set_xlabel(r"$x_1$ 的完全随机缺失比例")
    ax.set_ylabel(r"$x_1$ 的回归系数估计值 $\hat{b}_1$")
    ax.legend(loc="upper left", fontsize=6.5, handlelength=2.0)
    ax.set_title("系数：CM 含 $y$ 夸大，MI 缺 $y$ 稀释", loc="left")

    ax = axes[1]
    ax.axhline(r2_true, color=sp.INK2, ls=":", lw=0.9)
    for k, lab, col, ls, mk in styles:
        ax.plot(pct, r2_mean[k], color=col, ls=ls, marker=mk, ms=4, lw=1.6, label=lab)
    ax.text(60, r2_true + 1.1, f"完整数据 {r2_true:.0f}%", fontsize=6.6, color=sp.INK2, ha="right", va="bottom")
    ax.set_xticks(pct, [f"{p}%" for p in pct])
    ax.set_ylim(40, 74)
    ax.set_xlabel(r"$x_1$ 的完全随机缺失比例")
    ax.set_ylabel(r"模型表观 $R^2$（%）")
    ax.set_title(r"解释变异：仅 MI 含 $y$ 保持无偏", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S07b-outcome-imp")


def fig_logit_mech(seed=752, n=2500, reps=100, M=15):
    """7.5.2 节：二分类结局 logistic 模型在五种缺失机制下 CC 与 MI 的对比。"""
    rng = np.random.default_rng(seed)
    mechs_order = [
        ("MCAR", "MCAR\n（完全随机）"),
        ("MAR_x2", "MAR\n（依赖 $x_2$）"),
        ("MAR_y", "纯 MAR\n（仅依赖 $y$）"),
        ("MAR_x2y", "联合 MAR\n（依赖 $x_2$ 与 $y$）"),
        ("MNAR_x1", "MNAR\n（依赖 $x_1$ 自身）"),
    ]
    keys = [k for k, _ in mechs_order]
    cc_res = {k: [] for k in keys}
    mi_res = {k: [] for k in keys}
    full_res = []
    mis_rates = {k: [] for k in keys}

    for _ in range(reps):
        x2 = rng.normal(0.0, 1.0, n)
        x1 = 0.4 * x2 + np.sqrt(1.0 - 0.16) * rng.normal(0.0, 1.0, n)
        y = (rng.random(n) < expit(-1.5 + 0.9 * x1 + 0.9 * x2)).astype(float)
        Xf = np.column_stack([np.ones(n), x1, x2])
        bf, _, mf = fit_logit_irls(Xf, y)
        full_res.append(np.append(bf, roc_auc_score(y, mf)))

        obs_map = {
            "MCAR": rng.random(n) < 0.50,
            "MAR_x2": rng.random(n) < expit(2.2 * x2),
            "MAR_y": rng.random(n) < np.where(y == 1.0, 0.80, 0.35),
            "MAR_x2y": rng.random(n) < expit(1.8 * x2 + 2.2 * y - 0.8),
            "MNAR_x1": rng.random(n) < expit(2.2 * x1),
        }
        Zall = np.column_stack([np.ones(n), x2, x2 ** 2, y, x2 * y])
        for k in keys:
            obs = obs_map[k]
            mis_rates[k].append(1.0 - obs.mean())
            bc, _, mc = fit_logit_irls(Xf[obs], y[obs])
            cc_res[k].append(np.append(bc, roc_auc_score(y[obs], mc)))

            bms, cms = [], []
            for _ in range(M):
                xi = x1.copy()
                xi[~obs] = bayes_lin_imp(Zall[obs], x1[obs], Zall[~obs], rng)
                Xm = np.column_stack([np.ones(n), xi, x2])
                bm, _, mm = fit_logit_irls(Xm, y)
                bms.append(bm)
                cms.append(roc_auc_score(y, mm))
            c_arr = np.clip(cms, 1e-4, 1.0 - 1e-4)
            c_pool = float(expit(np.mean(np.log(c_arr / (1.0 - c_arr)))))
            mi_res[k].append(np.append(np.mean(bms, axis=0), c_pool))

    full_arr = np.asarray(full_res)
    fmed = np.median(full_arr, axis=0)
    parts = [f"完整数据中位数 b0={fmed[0]:.2f}, b1={fmed[1]:.2f}, b2={fmed[2]:.2f}, c={fmed[3]:.3f}"]
    for k in keys:
        ca = np.median(np.asarray(cc_res[k]), axis=0)
        ma = np.median(np.asarray(mi_res[k]), axis=0)
        parts.append(
            f"{k}(缺{100*np.mean(mis_rates[k]):.0f}%): "
            f"CC({ca[0]:.2f},{ca[1]:.2f},{ca[2]:.2f},{ca[3]:.3f}) "
            f"MI({ma[0]:.2f},{ma[1]:.2f},{ma[2]:.2f},{ma[3]:.3f})"
        )
    print("[S07b-logit-mech] " + " | ".join(parts))

    fig, axes = plt.subplots(1, 3, figsize=(6.8, 3.2), sharey=True)
    y_pos = np.arange(len(keys))
    specs = [
        (0, r"截距 $\hat{b}_0$（整体校准）", (-2.25, -0.35)),
        (2, r"完整变量斜率 $\hat{b}_2$", (0.15, 1.18)),
        (3, r"表观区分度 $c$ 统计量", (0.71, 0.845)),
    ]

    for ax, (idx, title, xlim) in zip(axes, specs):
        ax.axvline(
            fmed[idx], color=sp.INK2, ls="--", lw=0.9, zorder=1,
            label="完整数据中位数" if ax is axes[0] else None,
        )
        for j, k in enumerate(keys):
            for arr, col, mk, off, lab in (
                (np.asarray(cc_res[k])[:, idx], sp.CONTRAST, "s", -0.15, "完整病例（CC）"),
                (np.asarray(mi_res[k])[:, idx], sp.FOCAL, "o", 0.15, "多重插补（MI）"),
            ):
                q25, q50, q75 = np.quantile(arr, [0.25, 0.50, 0.75])
                ax.errorbar(
                    q50, j + off, xerr=[[q50 - q25], [q75 - q50]],
                    fmt=mk, ms=4.2, color=col, capsize=2.2, lw=1.1, zorder=3,
                    label=lab if (ax is axes[0] and j == 0) else None,
                )
        ax.set_xlim(*xlim)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)

    axes[0].set_yticks(y_pos, [lab for _, lab in mechs_order])
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper right", fontsize=6.4, handletextpad=0.35)
    axes[0].set_xlabel("截距估计值")
    axes[1].set_xlabel("回归系数估计值")
    axes[2].set_xlabel(r"$c$ 统计量")

    fig.tight_layout()
    sp.save(fig, OUT / "S07b-logit-mech")


def fig_miss_ind(seed=762, n=500, reps=200, M=15):
    """7.6.2 节：缺失指示变量法在完全随机缺失下对完整预测因子系数的偏倚。"""
    rng = np.random.default_rng(seed)

    def run_setting(alpha, pmis):
        b_cc, b_mi, b_ind, r_obs = [], [], [], []
        for _ in range(reps):
            x2 = rng.normal(0.0, 1.0, n)
            x1 = (rng.random(n) < expit(alpha * x2)).astype(float)
            r_obs.append(float(np.corrcoef(x1, x2)[0, 1]))
            y = 2.0 * x1 + 1.0 * x2 + rng.normal(0.0, 1.5, n)
            obs = rng.random(n) >= pmis

            # 完整病例分析
            Xcc = np.column_stack([np.ones(obs.sum()), x1[obs], x2[obs]])
            b_cc.append(np.linalg.lstsq(Xcc, y[obs], rcond=None)[0][2])

            # 缺失指示变量法（x1 分为不存在=0、存在=1、缺失三类）
            Xind = np.column_stack([np.ones(n), np.where(obs, x1, 0.0), (~obs).astype(float), x2])
            b_ind.append(np.linalg.lstsq(Xind, y, rcond=None)[0][3])

            # 多重插补（精确后验 logistic 插补模型 x1 ~ 1 + x2 + y）
            Zall = np.column_stack([np.ones(n), x2, y])
            bm = []
            for _ in range(M):
                xi = x1.copy()
                xi[~obs] = bayes_logit_imp(Zall[obs], x1[obs], Zall[~obs], rng)
                Xm = np.column_stack([np.ones(n), xi, x2])
                bm.append(np.linalg.lstsq(Xm, y, rcond=None)[0][2])
            b_mi.append(float(np.mean(bm)))

        return float(np.mean(r_obs)), np.asarray(b_cc), np.asarray(b_mi), np.asarray(b_ind)

    # 左图：固定 40% MCAR，改变 x1 与 x2 的相关性
    alphas = [0.0, 0.5, 1.1, 2.0, 3.8]
    rs, mean_cc, mean_mi, mean_ind = [], [], [], []
    iqr_cc, iqr_mi, iqr_ind = [], [], []
    for a in alphas:
        r_m, bcc, bmi, bind = run_setting(a, 0.40)
        rs.append(r_m)
        for arr, ml, ql in (
            (bcc, mean_cc, iqr_cc),
            (bmi, mean_mi, iqr_mi),
            (bind, mean_ind, iqr_ind),
        ):
            ml.append(float(np.median(arr)))
            ql.append(np.quantile(arr, [0.25, 0.75]))

    # 右图：固定相关性 alpha=2.5 (r ≈ 0.63)，改变缺失比例，看 RMSE
    pmis_grid = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    rmse_cc, rmse_mi, rmse_ind = [], [], []
    r_fixed = None
    for pm in pmis_grid:
        rf, bcc, bmi, bind = run_setting(2.5, pm)
        r_fixed = rf
        rmse_cc.append(float(np.sqrt(np.mean((bcc - 1.0) ** 2))))
        rmse_mi.append(float(np.sqrt(np.mean((bmi - 1.0) ** 2))))
        rmse_ind.append(float(np.sqrt(np.mean((bind - 1.0) ** 2))))

    print(
        f"[S07b-miss-ind] 真实 b2=1.00; 40% MCAR 下 r={rs[-1]:.2f} 时中位数: "
        f"缺失指示变量={mean_ind[-1]:.2f}, CC={mean_cc[-1]:.2f}, MI={mean_mi[-1]:.2f}; "
        f"r={r_fixed:.2f}、60% MCAR 时 RMSE: 缺失指示变量={rmse_ind[-1]:.3f}, "
        f"CC={rmse_cc[-1]:.3f}, MI={rmse_mi[-1]:.3f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))

    ax = axes[0]
    ax.axhline(1.0, color=sp.INK2, ls="--", lw=0.9)
    for vals, iqrs, lab, col, mk in (
        (mean_ind, iqr_ind, "缺失指示变量法", sp.CONTRAST, "^"),
        (mean_cc, iqr_cc, "完整病例（CC）", sp.GREEN, "s"),
        (mean_mi, iqr_mi, "多重插补（MI）", sp.FOCAL, "o"),
    ):
        q = np.asarray(iqrs)
        ax.fill_between(rs, q[:, 0], q[:, 1], color=col, alpha=0.14, lw=0)
        ax.plot(rs, vals, color=col, marker=mk, ms=4, lw=1.6, label=lab)
    ax.set_xlim(-0.03, rs[-1] + 0.04)
    ax.set_ylim(0.84, 1.54)
    ax.set_xlabel(r"$x_1$ 与 $x_2$ 的相关系数 $r$")
    ax.set_ylabel(r"完整变量 $x_2$ 的估计系数 $\hat{b}_2$")
    ax.legend(loc="upper left", fontsize=6.6)
    ax.set_title("40% 完全随机缺失下的系数偏倚", loc="left")

    ax = axes[1]
    pct = [int(round(100 * p)) for p in pmis_grid]
    ax.plot(pct, rmse_ind, color=sp.CONTRAST, marker="^", ms=4, lw=1.6, label="缺失指示变量法")
    ax.plot(pct, rmse_cc, color=sp.GREEN, marker="s", ms=4, lw=1.6, label="完整病例（CC）")
    ax.plot(pct, rmse_mi, color=sp.FOCAL, marker="o", ms=4, lw=1.6, label="多重插补（MI）")
    ax.set_xticks(pct, [f"{p}%" for p in pct])
    ax.set_ylim(0.0, 0.55)
    ax.set_xlabel(r"$x_1$ 的完全随机缺失比例")
    ax.set_ylabel(r"$\hat{b}_2$ 的均方根误差（RMSE）")
    ax.set_title(f"相关 $r$ = {r_fixed:.2f} 时的总估计误差", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S07b-miss-ind")


if __name__ == "__main__":
    fig_nonlinear_imp()
    fig_outcome_imp()
    fig_logit_mech()
    fig_miss_ind()
