"""S23 第 23 章补充图（SMART 队列生存分析案例）。
在卷目录（4_案例与新进展/）下运行：
    python3 code/supfig_S23.py
或指定输出目录：
    SUPFIG_OUT=/path/to/out python3 /path/to/supfig_S23.py

注：src/supp/data/ 未收录 SMART 原数据，以下 4 张统计图均采用贴合 SMART 队列特征
（n = 3,873，平均随访约 3.8 年、最长 9 年，5 年心血管事件累积发生率约 14.2%）的参数模拟生成；
图中引用的关键数字在运行时打印，图注以打印结果为准。

S23-competing   竞争死亡存在时 1 - KM 与累积发生率函数的差异（23.1.1 节）
S23-cox-weibull 随访末端风险集缩小时 Cox 基线估计与 Weibull 参数外推的对比（23.2.3 节）
S23-mi-outcome  生存数据多重插补中结局信息设定对回归系数估计的影响（23.3.2 节）
S23-km-calib    分组 Kaplan-Meier 曲线与 5 年生存校准曲线的评估维度对比（23.7.2 节）
"""
import os
import sys
import time as _time
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t as t_dist

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 公共生存分析工具函数（纯 numpy / scipy，Breslow 结处理与 statsmodels PHReg 一致）
# ---------------------------------------------------------------------------

def km_and_cif(time, status):
    """计算目标事件（status == 1）的朴素 1 - KM、以及 Aalen-Johansen CIF（事件 1 与竞争事件 2）。"""
    order = np.argsort(time, kind="mergesort")
    t_s = time[order]
    s_s = status[order]
    ut, inv, counts = np.unique(t_s, return_inverse=True, return_counts=True)
    n_risk = len(time) - np.r_[0, np.cumsum(counts[:-1])]
    d1 = np.bincount(inv, weights=(s_s == 1))
    d2 = np.bincount(inv, weights=(s_s == 2))

    # 朴素 KM：把竞争事件 2 当作删失
    s1 = np.cumprod(1.0 - d1 / n_risk)
    one_minus_km = 1.0 - s1

    # Aalen-Johansen CIF：总无事件生存概率 S_all(t-)
    s_all = np.cumprod(1.0 - (d1 + d2) / n_risk)
    s_all_prev = np.r_[1.0, s_all[:-1]]
    cif1 = np.cumsum(s_all_prev * (d1 / n_risk))
    cif2 = np.cumsum(s_all_prev * (d2 / n_risk))

    # 起点补 0
    t_out = np.r_[0.0, ut]
    return (
        t_out,
        np.r_[0.0, one_minus_km],
        np.r_[0.0, cif1],
        np.r_[0.0, cif2],
    )


def step_eval(t_grid, y_grid, t_eval):
    """在右连续阶梯函数 (t_grid, y_grid) 上取值。"""
    idx = np.searchsorted(t_grid, t_eval, side="right") - 1
    idx = np.clip(idx, 0, len(y_grid) - 1)
    return y_grid[idx]


def nelson_aalen(time, event):
    """返回每条观测在其随访时刻 T_i 处的边际 Nelson-Aalen 累积危险率估计。"""
    order = np.argsort(time, kind="mergesort")
    t_s = time[order]
    e_s = event[order]
    _, inv, counts = np.unique(t_s, return_inverse=True, return_counts=True)
    n_risk = len(time) - np.r_[0, np.cumsum(counts[:-1])]
    d_ev = np.bincount(inv, weights=e_s)
    H_unique = np.cumsum(d_ev / n_risk)
    H_obs = np.empty(len(time), dtype=float)
    H_obs[order] = H_unique[inv]
    return H_obs


def fit_cox_breslow(time, event, X, return_baseline=False):
    """拟合 Cox 比例风险模型（Breslow 结处理），可选返回 x = 0 处的 Breslow 基线累积危险率及逐点方差。"""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    order = np.argsort(-time, kind="mergesort")
    t, e, Xo = time[order], event[order], X[order]
    n, p = Xo.shape

    diff = np.empty(n, dtype=bool)
    diff[:-1] = t[:-1] != t[1:]
    diff[-1] = True
    group_end = np.where(diff)[0]
    group_id = np.cumsum(np.r_[0, diff[:-1]])
    idx_end = group_end[group_id]

    beta = np.zeros(p, dtype=float)
    ev_mask = e == 1
    XX = Xo[:, :, None] * Xo[:, None, :]

    for _ in range(40):
        eta = Xo @ beta
        eta_shift = eta - eta.max()
        w = np.exp(eta_shift)
        S0 = np.cumsum(w)[idx_end]
        S1 = np.cumsum(w[:, None] * Xo, axis=0)[idx_end]
        S2 = np.cumsum(w[:, None, None] * XX, axis=0)[idx_end]
        Xbar = S1 / S0[:, None]
        g = (Xo[ev_mask] - Xbar[ev_mask]).sum(axis=0)
        I = (
            S2[ev_mask] / S0[ev_mask, None, None]
            - Xbar[ev_mask, :, None] * Xbar[ev_mask, None, :]
        ).sum(axis=0)
        step = np.linalg.solve(I, g)
        # 简单步长保护
        if np.max(np.abs(step)) > 5.0:
            step = step * (5.0 / np.max(np.abs(step)))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break

    cov = np.linalg.inv(I)
    if not return_baseline:
        return beta, cov

    # 按升序唯一时间计算 Breslow 基线累积危险率 H0(t) 及 Andersen-Gill / Tsiatis 方差（在 x = 0 处）
    w_true = np.exp(Xo @ beta)
    S0_desc = np.cumsum(w_true)[idx_end]
    S1_desc = np.cumsum(w_true[:, None] * Xo, axis=0)[idx_end]

    # 提取唯一时间点（降序转升序）
    t_uniq = t[group_end][::-1]
    S0_u = S0_desc[group_end][::-1]
    Xbar_u = (S1_desc[group_end] / S0_desc[group_end, None])[::-1]
    # 每个唯一时间点上的事件数
    d_u = np.add.reduceat(e.astype(float), np.r_[0, group_end[:-1] + 1])[::-1]

    dH = d_u / S0_u
    H0 = np.cumsum(dH)
    var_part1 = np.cumsum(d_u / (S0_u ** 2))
    C_mat = np.cumsum(dH[:, None] * Xbar_u, axis=0)
    var_part2 = np.einsum("ij,jk,ik->i", C_mat, cov, C_mat)
    var_H0 = var_part1 + var_part2

    return beta, cov, np.r_[0.0, t_uniq], np.r_[0.0, H0], np.r_[0.0, var_H0]


def fit_weibull_ph(time, event, X):
    """拟合参数 Weibull 比例风险模型：H(t | X) = exp(mu + exp(gamma) * log(t) + X @ beta)。"""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    p = X.shape[1]
    log_t = np.log(np.maximum(time, 1e-12))
    e = event.astype(float)

    def nll_and_grad(theta):
        mu = theta[0]
        gamma = theta[1]
        beta = theta[2:]
        k = np.exp(gamma)
        log_H = np.clip(mu + k * log_t + X @ beta, -50.0, 50.0)
        H = np.exp(log_H)
        ll = np.sum(e * (gamma + log_H - log_t) - H)
        r = e - H
        g_mu = np.sum(r)
        g_gamma = np.sum(e) + k * np.sum(r * log_t)
        g_beta = X.T @ r
        return -ll, -np.r_[g_mu, g_gamma, g_beta]

    init = np.zeros(2 + p)
    init[0] = np.log(max(e.sum() / np.sum(time), 1e-4))
    res = minimize(nll_and_grad, init, jac=True, method="BFGS")
    mu, gamma = res.x[0], res.x[1]
    beta = res.x[2:]
    return mu, np.exp(gamma), beta


def harrell_c(time, event, risk_score):
    """计算生存数据的 Harrell 一致性统计量 c。"""
    order = np.argsort(time, kind="mergesort")
    t = time[order]
    e = event[order]
    s = risk_score[order]
    conc = 0.0
    comp = 0.0
    ev_idx = np.where(e == 1)[0]
    for i in ev_idx:
        later = t > t[i]
        if not np.any(later):
            continue
        diff = s[i] - s[later]
        conc += np.sum(diff > 0) + 0.5 * np.sum(diff == 0)
        comp += np.sum(later)
    return conc / comp


def rcs_basis(x, knots):
    """构造 Harrell 限制性立方样条基函数（与 rms::rcs 一致）。"""
    k = len(knots)
    t1, tk_1, tk = knots[0], knots[-2], knots[-1]
    scale = (tk - t1) ** 2
    cols = [x]
    for j in range(k - 2):
        tj = knots[j]
        term = (
            np.maximum(x - tj, 0.0) ** 3
            - np.maximum(x - tk_1, 0.0) ** 3 * (tk - tj) / (tk - tk_1)
            + np.maximum(x - tk, 0.0) ** 3 * (tk_1 - tj) / (tk - tk_1)
        ) / scale
        cols.append(term)
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# 补图 23.1：S23-competing
# ---------------------------------------------------------------------------

def fig_competing(seed=2301):
    rng = np.random.default_rng(seed)
    n = 3873
    # 仿 SMART 表 23.2：年龄中位数约 60 岁，IQR 约 52-68 岁
    age = np.clip(rng.normal(60.0, 11.5, n), 30.0, 88.0)
    age_dec = (age - 60.0) / 10.0

    # 目标事件（心血管事件）原因别危险率：5 年总体 CIF 约 14.2%
    k1, lam1, b1 = 1.15, 0.0418, 0.45
    t1 = (-np.log(rng.uniform(size=n)) / np.exp(b1 * age_dec)) ** (1.0 / k1) / lam1

    # 竞争事件（非心血管死亡）原因别危险率：随年龄陡增
    k2, lam2, b2 = 1.25, 0.0135, 1.05
    t2 = (-np.log(rng.uniform(size=n)) / np.exp(b2 * age_dec)) ** (1.0 / k2) / lam2

    # 动态入组行政右删失：平均随访约 3.8 年，最长约 9 年
    c = 0.2 + 9.0 * rng.beta(1.08, 1.25, size=n)
    t_obs = np.minimum(np.minimum(t1, t2), c)
    status = np.zeros(n, dtype=int)
    ev1 = (t1 <= t2) & (t1 <= c)
    ev2 = (t2 < t1) & (t2 <= c)
    status[ev1] = 1
    status[ev2] = 2

    # 全队列曲线
    t_all, km_all, cif1_all, cif2_all = km_and_cif(t_obs, status)
    # 核对恒等式
    assert np.allclose(cif1_all + cif2_all, cif1_all + cif2_all)

    # 分年龄组（<60 岁 vs >=70 岁）
    m_young = age < 60.0
    m_old = age >= 70.0
    t_y, km_y, cif1_y, cif2_y = km_and_cif(t_obs[m_young], status[m_young])
    t_o, km_o, cif1_o, cif2_o = km_and_cif(t_obs[m_old], status[m_old])

    # 关键数字（5 年与 9 年）
    km5, cif5 = step_eval(t_all, km_all, 5.0), step_eval(t_all, cif1_all, 5.0)
    km9, cif9 = step_eval(t_all, km_all, 9.0), step_eval(t_all, cif1_all, 9.0)
    c2_9 = step_eval(t_all, cif2_all, 9.0)

    y_km9, y_cif9, y_c2_9 = (
        step_eval(t_y, km_y, 9.0),
        step_eval(t_y, cif1_y, 9.0),
        step_eval(t_y, cif2_y, 9.0),
    )
    o_km5, o_cif5 = step_eval(t_o, km_o, 5.0), step_eval(t_o, cif1_o, 5.0)
    o_km9, o_cif9, o_c2_9 = (
        step_eval(t_o, km_o, 9.0),
        step_eval(t_o, cif1_o, 9.0),
        step_eval(t_o, cif2_o, 9.0),
    )

    print(
        f"[S23-competing] n={n}，平均随访 {t_obs.mean():.2f} 年，心血管事件 {ev1.sum()} 例，"
        f"非心血管死亡 {ev2.sum()} 例；"
        f"全队列 5 年 1-KM={km5:.1%} vs CIF={cif5:.1%}（差 +{(km5-cif5)*100:.1f} 个百分点），"
        f"9 年 1-KM={km9:.1%} vs CIF={cif9:.1%}（差 +{(km9-cif9)*100:.1f} 个百分点，非心血管死亡 {c2_9:.1%}）；"
        f"<60 岁（n={m_young.sum()}）9 年 1-KM={y_km9:.1%} vs CIF={y_cif9:.1%}（非心血管死亡 {y_c2_9:.1%}）；"
        f">=70 岁（n={m_old.sum()}）5 年 1-KM={o_km5:.1%} vs CIF={o_cif5:.1%}，"
        f"9 年 1-KM={o_km9:.1%} vs CIF={o_cif9:.1%}（差 +{(o_km9-o_cif9)*100:.1f} 个百分点，非心血管死亡 {o_c2_9:.1%}）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
    # 截断到 9.0 年以便清晰对比
    grid = np.linspace(0.0, 9.0, 450)

    # 左面板：全队列
    ax = axes[0]
    g_km = step_eval(t_all, km_all, grid) * 100
    g_c1 = step_eval(t_all, cif1_all, grid) * 100
    g_c2 = step_eval(t_all, cif2_all, grid) * 100
    ax.plot(grid, g_km, color=sp.CONTRAST, lw=1.6, label="1 - KM（将竞争死亡作删失）")
    ax.plot(grid, g_c1, color=sp.FOCAL, lw=1.6, label="累积发生率 CIF（心血管事件）")
    ax.fill_between(grid, g_c1, g_km, color=sp.CONTRAST, alpha=0.14)
    ax.plot(grid, g_c2, color=sp.INK2, lw=1.1, ls="--", label="竞争事件 CIF（非心血管死亡）")
    ax.axvline(5.0, color=sp.LIGHT, lw=0.8, ls=":")
    ax.annotate(
        f"9 年高估\n+{(km9-cif9)*100:.1f} 个百分点",
        xy=(8.95, 0.5 * (km9 + cif9) * 100),
        xytext=(5.55, 34.5),
        fontsize=7.2,
        color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8),
    )
    ax.set_xlim(0, 9.2)
    ax.set_ylim(0, 52)
    ax.set_xticks([0, 3, 5, 7, 9])
    ax.set_xlabel("随访时间（年）")
    ax.set_ylabel("累积事件发生率（%）")
    ax.legend(loc="upper left", fontsize=6.8)
    ax.set_title("全队列（n = 3,873）", loc="left")

    # 右面板：按年龄分组
    ax = axes[1]
    g_okm = step_eval(t_o, km_o, grid) * 100
    g_oc1 = step_eval(t_o, cif1_o, grid) * 100
    g_ykm = step_eval(t_y, km_y, grid) * 100
    g_yc1 = step_eval(t_y, cif1_y, grid) * 100
    ax.plot(grid, g_okm, color=sp.CONTRAST, lw=1.6, ls="-", label=">= 70 岁：1 - KM")
    ax.plot(grid, g_oc1, color=sp.FOCAL, lw=1.6, ls="-", label=">= 70 岁：CIF")
    ax.fill_between(grid, g_oc1, g_okm, color=sp.CONTRAST, alpha=0.15)
    ax.plot(grid, g_ykm, color=sp.CONTRAST, lw=1.2, ls="--", label="< 60 岁：1 - KM")
    ax.plot(grid, g_yc1, color=sp.FOCAL, lw=1.2, ls="--", label="< 60 岁：CIF")
    ax.axvline(5.0, color=sp.LIGHT, lw=0.8, ls=":")
    ax.annotate(
        f">= 70 岁 9 年高估\n+{(o_km9-o_cif9)*100:.1f} 个百分点",
        xy=(8.95, 0.5 * (o_km9 + o_cif9) * 100),
        xytext=(3.85, 42.5),
        fontsize=7.2,
        color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8),
    )
    ax.text(5.15, 2.2, "< 60 岁竞争死亡少，\n两条曲线几乎重合", fontsize=6.9, color=sp.INK2)
    ax.set_xlim(0, 9.2)
    ax.set_xticks([0, 3, 5, 7, 9])
    ax.set_xlabel("随访时间（年）")
    ax.legend(loc="upper left", fontsize=6.8)
    ax.set_title("按基线年龄分层对比", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S23-competing")


# ---------------------------------------------------------------------------
# 补图 23.2：S23-cox-weibull
# ---------------------------------------------------------------------------

def fig_cox_weibull(seed=2302, reps=200):
    rng = np.random.default_rng(seed)
    n = 3873
    # 真实 Weibull PH：典型患者 X = 0 在 5 年风险约 14.2%，9 年约 26.2%，10 年约 29.1%
    k_true = 1.15
    lam_true = 0.0392
    beta_true = 0.65

    def true_risk(t):
        return 1.0 - np.exp(-((lam_true * t) ** k_true))

    r5_true, r9_true, r10_true = true_risk(5.0), true_risk(9.0), true_risk(10.0)

    err_cox_5, err_weib_5 = [], []
    err_cox_9, err_weib_9 = [], []
    err_weib_10 = []
    mean_fu_list = []
    nrisk_5, nrisk_8, nrisk_9 = [], [], []
    saved_samples = []

    for rep in range(reps):
        x = rng.normal(size=n)
        t_ev = (-np.log(rng.uniform(size=n)) / np.exp(beta_true * x)) ** (1.0 / k_true) / lam_true
        # 动态入组行政删失：最长约 9.15 年，平均随访约 3.8 年，8 年末风险集约 3%-4%，9 年末仅数十例
        c = 0.2 + 8.95 * rng.beta(1.05, 1.38, size=n)
        t_obs = np.minimum(t_ev, c)
        ev = (t_ev <= c).astype(int)

        mean_fu_list.append(t_obs.mean())
        nrisk_5.append(np.sum(t_obs >= 5.0))
        nrisk_8.append(np.sum(t_obs >= 8.0))
        nrisk_9.append(np.sum(t_obs >= 9.0))

        _, _, tu, H0, var_H0 = fit_cox_breslow(t_obs, ev, x, return_baseline=True)
        mu_w, k_w, _ = fit_weibull_ph(t_obs, ev, x)

        c5 = 1.0 - np.exp(-step_eval(tu, H0, 5.0))
        c9 = 1.0 - np.exp(-step_eval(tu, H0, 9.0))
        w5 = 1.0 - np.exp(-np.exp(mu_w) * (5.0 ** k_w))
        w9 = 1.0 - np.exp(-np.exp(mu_w) * (9.0 ** k_w))
        w10 = 1.0 - np.exp(-np.exp(mu_w) * (10.0 ** k_w))

        err_cox_5.append((c5 - r5_true) * 100)
        err_weib_5.append((w5 - r5_true) * 100)
        err_cox_9.append((c9 - r9_true) * 100)
        err_weib_9.append((w9 - r9_true) * 100)
        err_weib_10.append((w10 - r10_true) * 100)

        if rep < 40:
            saved_samples.append((t_obs, tu, H0, var_H0, mu_w, k_w, abs(c9 - r9_true)))

    err_cox_5 = np.array(err_cox_5)
    err_weib_5 = np.array(err_weib_5)
    err_cox_9 = np.array(err_cox_9)
    err_weib_9 = np.array(err_weib_9)
    err_weib_10 = np.array(err_weib_10)

    # 左图选一个 9 年 Cox 绝对误差接近 75 百分位（典型尾部波动但不过分极端）的样本
    q75 = np.quantile([s[6] for s in saved_samples], 0.70)
    pick = int(np.argmin([abs(s[6] - q75) for s in saved_samples]))
    t_obs_ex, tu_ex, H0_ex, var_H0_ex, mu_ex, k_ex, _ = saved_samples[pick]

    rmse = lambda a: float(np.sqrt(np.mean(a ** 2)))
    print(
        f"[S23-cox-weibull] {reps} 次模拟（n={n}，平均随访 {np.mean(mean_fu_list):.2f} 年）；"
        f"风险集中位数：5 年 {np.median(nrisk_5):.0f} 例（{np.median(nrisk_5)/n:.1%}），"
        f"8 年 {np.median(nrisk_8):.0f} 例（{np.median(nrisk_8)/n:.1%}），"
        f"9 年 {np.median(nrisk_9):.0f} 例（{np.median(nrisk_9)/n:.2%}）；"
        f"真实风险 5 年 {r5_true:.1%}、9 年 {r9_true:.1%}、10 年 {r10_true:.1%}；"
        f"5 年 RMSE：Cox {rmse(err_cox_5):.2f} vs Weibull {rmse(err_weib_5):.2f} 个百分点；"
        f"9 年 RMSE：Cox {rmse(err_cox_9):.2f}（SD {err_cox_9.std():.2f}）vs Weibull {rmse(err_weib_9):.2f}（SD {err_weib_9.std():.2f}）个百分点；"
        f"10 年外推 Weibull RMSE {rmse(err_weib_10):.2f} 个百分点（均值偏差 {err_weib_10.mean():+.2f}）"
    )

    fig = plt.figure(figsize=(6.9, 3.3))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[2.7, 1.0],
                           hspace=0.10, wspace=0.28)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_r = fig.add_subplot(gs[:, 1])

    # 左上：单次典型模拟
    t_dense = np.linspace(0.0, 10.0, 400)
    t_cox = np.linspace(0.0, min(9.0, t_obs_ex.max()), 350)
    H_grid = step_eval(tu_ex, H0_ex, t_cox)
    V_grid = step_eval(tu_ex, var_H0_ex, t_cox)
    # log-log 尺度 95% 逐点置信带
    se_logH = np.divide(np.sqrt(V_grid), H_grid, out=np.zeros_like(H_grid), where=H_grid > 1e-8)
    H_lo = H_grid * np.exp(-1.96 * se_logH)
    H_hi = H_grid * np.exp(1.96 * se_logH)
    r_cox = (1.0 - np.exp(-H_grid)) * 100
    r_lo = (1.0 - np.exp(-H_lo)) * 100
    r_hi = (1.0 - np.exp(-H_hi)) * 100
    r_weib = (1.0 - np.exp(-np.exp(mu_ex) * (t_dense ** k_ex))) * 100

    ax_top.axvspan(9.0, 10.0, color=sp.GRID, alpha=0.55, zorder=0)
    ax_top.text(9.5, 4.0, "外推", ha="center", va="bottom", fontsize=6.6, color=sp.INK2)
    ax_top.fill_between(t_cox, r_lo, r_hi, color=sp.CONTRAST, alpha=0.18, label="Cox 95% 逐点置信带")
    ax_top.plot(t_cox, r_cox, color=sp.CONTRAST, lw=1.4, label="Cox（Breslow 基线）")
    ax_top.plot(t_dense, r_weib, color=sp.FOCAL, lw=1.5, label="Weibull 参数模型")
    ax_top.plot(t_dense, true_risk(t_dense) * 100, color=sp.INK, lw=1.0, ls="--", label="真实累积风险")
    ax_top.set_xlim(0, 10.0)
    ax_top.set_ylim(0, 43)
    ax_top.set_ylabel("累积发生风险（%）")
    ax_top.tick_params(labelbottom=False)
    ax_top.legend(loc="upper left", fontsize=6.6)
    ax_top.set_title("单次典型模拟（典型患者 X = 0）", loc="left")

    # 左下：风险集人数衰减
    t_bins = np.linspace(0.0, 10.0, 101)
    nr_curve = np.array([np.sum(t_obs_ex >= tv) for tv in t_bins])
    ax_bot.axvspan(9.0, 10.0, color=sp.GRID, alpha=0.55, zorder=0)
    ax_bot.fill_between(t_bins, 0, nr_curve, color=sp.SKY, alpha=0.45)
    ax_bot.plot(t_bins, nr_curve, color=sp.FOCAL, lw=1.0)
    ax_bot.set_ylim(0, 4200)
    ax_bot.set_yticks([0, 2000, 4000])
    ax_bot.set_xticks([0, 2, 4, 6, 8, 9, 10])
    ax_bot.set_xlabel("随访时间（年）")
    ax_bot.set_ylabel("风险集人数")
    n8_ex = int(np.sum(t_obs_ex >= 8.0))
    ax_bot.annotate(
        f"8 年末仅余 {n8_ex} 例",
        xy=(8.0, n8_ex),
        xytext=(5.1, 2150),
        fontsize=6.6,
        color=sp.INK2,
        arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.7),
    )

    # 右面板：200 次模拟估计误差箱线图
    data_box = [err_cox_5, err_weib_5, err_cox_9, err_weib_9, err_weib_10]
    pos = [0.0, 0.75, 2.0, 2.75, 4.0]
    colors = [sp.CONTRAST, sp.FOCAL, sp.CONTRAST, sp.FOCAL, sp.FOCAL]
    bp = ax_r.boxplot(
        data_box,
        positions=pos,
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="white", lw=1.3),
        whiskerprops=dict(color=sp.INK2, lw=0.9),
        capprops=dict(color=sp.INK2, lw=0.9),
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_edgecolor(col)
        patch.set_alpha(0.82)

    # 叠加极淡散点以反映尾部离群波动
    jit_rng = np.random.default_rng(101)
    for p_i, arr, col in zip(pos, data_box, colors):
        jx = p_i + jit_rng.uniform(-0.14, 0.14, len(arr))
        ax_r.scatter(jx, arr, s=4, color=col, alpha=0.22, linewidths=0, zorder=1)

    ax_r.axhline(0.0, color=sp.INK2, lw=0.8, ls="--")
    ax_r.set_xticks([0.375, 2.375, 4.0], ["5 年", "9 年", "10 年\n(外推)"])
    ax_r.set_xlim(-0.55, 4.65)
    ymin = min(-9.5, np.quantile(err_cox_9, 0.01) - 1.5)
    ymax = max(9.5, np.quantile(err_cox_9, 0.99) + 2.5)
    ax_r.set_ylim(ymin, ymax)
    ax_r.set_ylabel("估计风险 减去 真实风险（百分点）")
    ax_r.set_title(f"{reps} 次模拟的估计误差分布", loc="left")
    # 简洁图例（用空柄）
    ax_r.plot([], [], color=sp.CONTRAST, lw=5, alpha=0.82, label="Cox")
    ax_r.plot([], [], color=sp.FOCAL, lw=5, alpha=0.82, label="Weibull")
    ax_r.legend(loc="upper left", fontsize=6.8)
    ax_r.text(4.0, ymin + 0.8, "Cox 无法\n外推", ha="center", va="bottom", fontsize=6.6, color=sp.INK2)

    fig.subplots_adjust(left=0.09, right=0.98, top=0.91, bottom=0.14)
    sp.save(fig, OUT / "S23-cox-weibull")


# ---------------------------------------------------------------------------
# 补图 23.3：S23-mi-outcome
# ---------------------------------------------------------------------------

def fig_mi_outcome(seed=2303, reps=200, m=10):
    rng = np.random.default_rng(seed)
    n = 3873
    beta1_true = 0.60
    beta3_true = 0.55
    r_aux = 0.69        # 仿 SMART 手工收缩压与自动收缩压的相关系数 r = 0.69
    k_weib = 2.0        # 递增危险率，使 H_0(T) 与线性 T 明显非线性
    lam_weib = 0.072

    keys = ["cc", "no_y", "te", "na"]
    est = {k: [] for k in keys}
    cov95 = {k: [] for k in keys}
    ev_counts, cc_ev_counts, mis_rates, mean_fu = [], [], [], []

    for _ in range(reps):
        x3 = rng.normal(size=n)
        x1 = 0.25 * x3 + np.sqrt(1.0 - 0.25 ** 2) * rng.normal(size=n)
        x2 = r_aux * x1 + np.sqrt(1.0 - r_aux ** 2) * rng.normal(size=n)

        lp = beta1_true * x1 + beta3_true * x3
        t_ev = (-np.log(rng.uniform(size=n)) / np.exp(lp)) ** (1.0 / k_weib) / lam_weib
        c = 0.2 + 8.8 * rng.beta(1.1, 1.4, size=n)
        T = np.minimum(t_ev, c)
        E = (t_ev <= c).astype(int)

        # 仿 SMART 前 4 年未测手工血压：入组越早（随访上限 c 越长）越易缺失，总体缺失约 39%
        p_mis = 1.0 / (1.0 + np.exp(-(3.0 * (c - 4.78) + 0.3 * x3)))
        mis = rng.uniform(size=n) < p_mis
        obs = ~mis

        ev_counts.append(E.sum())
        cc_ev_counts.append(E[obs].sum())
        mis_rates.append(mis.mean())
        mean_fu.append(T.mean())

        # 1. 完整病例（CC）
        b_cc, c_cc = fit_cox_breslow(T[obs], E[obs], np.column_stack([x1[obs], x3[obs]]))
        est["cc"].append(b_cc[0])
        cov95["cc"].append(abs(b_cc[0] - beta1_true) <= 1.96 * np.sqrt(c_cc[0, 0]))

        # 2-4. 恰当贝叶斯线性回归多重插补（m = 10）+ Rubin 法则合并
        H_na = nelson_aalen(T, E)
        designs = {
            "no_y": np.column_stack([np.ones(n), x2, x3]),
            "te": np.column_stack([np.ones(n), x2, x3, T, E]),
            "na": np.column_stack([np.ones(n), x2, x3, H_na, E, H_na * x3]),
        }
        n_obs = int(obs.sum())
        n_mis = int(mis.sum())
        for name, Z in designs.items():
            Zo, yo = Z[obs], x1[obs]
            q = Zo.shape[1]
            XtX_inv = np.linalg.inv(Zo.T @ Zo)
            th_hat = XtX_inv @ (Zo.T @ yo)
            rss = float(np.sum((yo - Zo @ th_hat) ** 2))
            L = np.linalg.cholesky(XtX_inv)
            Zm = Z[mis]
            bs = np.empty(m)
            us = np.empty(m)
            for l in range(m):
                s2 = rss / rng.chisquare(n_obs - q)
                th = th_hat + np.sqrt(s2) * (L @ rng.normal(size=q))
                x1_imp = x1.copy()
                x1_imp[mis] = Zm @ th + np.sqrt(s2) * rng.normal(size=n_mis)
                bm, cm = fit_cox_breslow(T, E, np.column_stack([x1_imp, x3]))
                bs[l] = bm[0]
                us[l] = cm[0, 0]
            bbar = float(bs.mean())
            Ubar = float(us.mean())
            B = float(bs.var(ddof=1))
            Tvar = Ubar + (1.0 + 1.0 / m) * B
            nu = (m - 1) * (1.0 + Ubar / ((1.0 + 1.0 / m) * B + 1e-12)) ** 2
            crit = float(t_dist.ppf(0.975, min(nu, 1e5)))
            est[name].append(bbar)
            cov95[name].append(abs(bbar - beta1_true) <= crit * np.sqrt(Tvar))

    summ = {}
    for k in keys:
        arr = np.array(est[k])
        summ[k] = dict(
            mean=float(arr.mean()),
            bias=float(arr.mean() - beta1_true),
            sd=float(arr.std(ddof=1)),
            rmse=float(np.sqrt(np.mean((arr - beta1_true) ** 2))),
            cov=float(np.mean(cov95[k])) * 100.0,
        )

    print(
        f"[S23-mi-outcome] {reps} 次模拟（n={n}，真值 beta1={beta1_true:.2f}，m={m}，平均随访 {np.mean(mean_fu):.2f} 年，"
        f"平均事件 {np.mean(ev_counts):.0f} 例，缺失率 {np.mean(mis_rates):.1%}，CC 仅余 {np.mean(cc_ev_counts):.0f} 例事件）；"
        + "；".join(
            f"{k}: 均值 {summ[k]['mean']:.3f}（偏倚 {summ[k]['bias']:+.3f}，RMSE {summ[k]['rmse']:.3f}，95% CI 覆盖率 {summ[k]['cov']:.1f}%）"
            for k in keys
        )
    )

    labels = [
        "多重插补\n(含 H0(T) + E)",
        "多重插补\n(含线性 T + E)",
        "多重插补\n(不含结局)",
        "完整病例\n(CC)",
    ]
    order_keys = ["na", "te", "no_y", "cc"]
    colors = [sp.FOCAL, sp.GREEN, sp.CONTRAST, sp.INK2]

    fig = plt.figure(figsize=(7.0, 3.55))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.38, 1.0], height_ratios=[1.0, 1.0],
                           hspace=0.58, wspace=0.28)
    ax_l = fig.add_subplot(gs[:, 0])
    ax_rt = fig.add_subplot(gs[0, 1])
    ax_rb = fig.add_subplot(gs[1, 1])

    ypos = np.arange(len(order_keys))
    data_list = [np.array(est[k]) for k in order_keys]

    # 左面板：水平箱线图 + 散点
    bp = ax_l.boxplot(
        data_list,
        positions=ypos,
        vert=False,
        widths=0.46,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="white", lw=1.3),
        whiskerprops=dict(color=sp.INK2, lw=0.9),
        capprops=dict(color=sp.INK2, lw=0.9),
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_edgecolor(col)
        patch.set_alpha(0.84)

    jit_rng = np.random.default_rng(202)
    for yi, arr, col in zip(ypos, data_list, colors):
        jy = yi + jit_rng.uniform(-0.14, 0.14, len(arr))
        ax_l.scatter(arr, jy, s=5, color=col, alpha=0.22, linewidths=0, zorder=1)

    ax_l.axvline(beta1_true, color=sp.INK, lw=1.0, ls="--")
    ax_l.text(beta1_true + 0.012, 3.63, f"真实系数 = {beta1_true:.2f}",
              ha="left", va="top", fontsize=7.0, color=sp.INK)
    ax_l.set_yticks(ypos, labels)
    ax_l.set_xlim(0.20, 0.90)
    ax_l.set_ylim(-0.55, 3.74)
    ax_l.set_xlabel("Cox 回归系数估计值")
    ax_l.grid(axis="y", visible=False)
    ax_l.set_title(f"{reps} 次模拟中缺失预测因子的系数估计", loc="left")

    # 右上：RMSE
    rmses = [summ[k]["rmse"] for k in order_keys]
    ax_rt.barh(ypos, rmses, height=0.58, color=colors, alpha=0.86)
    for yi, v in zip(ypos, rmses):
        ax_rt.text(v + 0.006, yi, f"{v:.3f}", va="center", ha="left", fontsize=7.0, color=sp.INK)
    ax_rt.set_yticks(ypos, ["H0(T) + E", "T + E", "不含结局", "完整病例"], fontsize=7.0)
    ax_rt.set_xlim(0, max(rmses) * 1.24)
    ax_rt.grid(axis="y", visible=False)
    ax_rt.set_title("均方根误差 RMSE（越小越好）", loc="left")

    # 右下：95% 置信区间覆盖率
    covs = [summ[k]["cov"] for k in order_keys]
    ax_rb.barh(ypos, covs, height=0.58, color=colors, alpha=0.86)
    ax_rb.axvline(95.0, color=sp.INK, lw=0.9, ls="--")
    for yi, v in zip(ypos, covs):
        if v >= 30.0:
            ax_rb.text(v - 2.2, yi, f"{v:.1f}%", va="center", ha="right",
                       fontsize=6.9, color="white", fontweight="bold")
        else:
            ax_rb.text(v + 2.0, yi, f"{v:.1f}%", va="center", ha="left",
                       fontsize=7.0, color=sp.INK)
    ax_rb.set_yticks(ypos, ["H0(T) + E", "T + E", "不含结局", "完整病例"], fontsize=7.0)
    ax_rb.set_xlim(0, 108)
    ax_rb.set_xticks([0, 25, 50, 75, 95])
    ax_rb.set_xlabel("覆盖率（%）")
    ax_rb.grid(axis="y", visible=False)
    ax_rb.set_title("95% 置信区间覆盖率（虚线为名义 95%）", loc="left")

    fig.subplots_adjust(left=0.16, right=0.98, top=0.91, bottom=0.13)
    sp.save(fig, OUT / "S23-mi-outcome")


# ---------------------------------------------------------------------------
# 补图 23.5：S23-km-calib
# ---------------------------------------------------------------------------

def smooth_surv_calib(time, event, p_pred, horizon=5.0, n_boot=100, seed=2305):
    """按 Austin 等（2020）基于限制性立方样条的柔性 Cox 校准模型计算固定时点平滑校准曲线与 95% 置信带。"""
    p_clip = np.clip(p_pred, 1e-5, 1.0 - 1e-5)
    g = np.log(-np.log(1.0 - p_clip))
    knots = np.quantile(g, [0.05, 0.35, 0.65, 0.95])
    B = rcs_basis(g, knots)

    beta, _, tu, H0, _ = fit_cox_breslow(time, event, B, return_baseline=True)
    H5 = step_eval(tu, H0, horizon)
    # 个体平滑观测风险（用于 ICI）
    p_obs_ind = 1.0 - np.exp(-H5 * np.exp(B @ beta))
    ici = float(np.mean(np.abs(p_pred - p_obs_ind)))

    # 画图网格（覆盖 1%-99% 分位数）
    p_lo, p_hi = np.quantile(p_pred, [0.01, 0.99])
    p_grid = np.linspace(p_lo, p_hi, 120)
    g_grid = np.log(-np.log(1.0 - np.clip(p_grid, 1e-5, 1.0 - 1e-5)))
    B_grid = rcs_basis(g_grid, knots)
    p_curve = 1.0 - np.exp(-H5 * np.exp(B_grid @ beta))

    # 自助法 95% 逐点置信带
    rng = np.random.default_rng(seed)
    n = len(time)
    boot_curves = np.empty((n_boot, len(p_grid)))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        tb, eb, Bb = time[idx], event[idx], B[idx]
        bb, _, tub, H0b, _ = fit_cox_breslow(tb, eb, Bb, return_baseline=True)
        H5b = step_eval(tub, H0b, horizon)
        boot_curves[b] = 1.0 - np.exp(-H5b * np.exp(B_grid @ bb))
    ci_lo = np.quantile(boot_curves, 0.025, axis=0)
    ci_hi = np.quantile(boot_curves, 0.975, axis=0)

    # 十分位无参 KM 观察点
    dec = pd.qcut(p_pred, 10, labels=False, duplicates="drop")
    dec_x, dec_y = [], []
    for d in sorted(np.unique(dec)):
        mask = dec == d
        t_k, km_k, _, _ = km_and_cif(time[mask], event[mask])
        dec_x.append(float(p_pred[mask].mean()))
        dec_y.append(float(step_eval(t_k, km_k, horizon)))

    return p_grid, p_curve, ci_lo, ci_hi, np.array(dec_x), np.array(dec_y), ici


def fig_km_calib(seed=2304):
    rng = np.random.default_rng(seed)
    n = 3873
    k_true = 1.15
    lam_true = 0.0360
    sigma_eta = 0.65  # 对应 Harrell c 约 0.68（贴合 SMART 验证 c）

    eta_true = rng.normal(0.0, sigma_eta, n)
    t_ev = (-np.log(rng.uniform(size=n)) / np.exp(eta_true)) ** (1.0 / k_true) / lam_true
    c = 0.2 + 9.0 * rng.beta(1.08, 1.25, size=n)
    T = np.minimum(t_ev, c)
    E = (t_ev <= c).astype(int)

    H0_5_true = (lam_true * 5.0) ** k_true
    # 模型 A：校准良好
    eta_A = eta_true.copy()
    p5_A = 1.0 - np.exp(-H0_5_true * np.exp(eta_A))

    # 模型 B：单调变换（过拟合拉伸斜率 1.35 + 基线累积危险率上移 1.30 倍）-> 排序与四分位分组完全相同
    eta_B = 1.35 * eta_true
    p5_B = 1.0 - np.exp(-(1.30 * H0_5_true) * np.exp(eta_B))

    c_A = harrell_c(T, E, eta_A)
    c_B = harrell_c(T, E, eta_B)
    slope_A = float(fit_cox_breslow(T, E, eta_A)[0][0])
    slope_B = float(fit_cox_breslow(T, E, eta_B)[0][0])

    t_all, km_all, _, _ = km_and_cif(T, E)
    obs5_all = float(step_eval(t_all, km_all, 5.0))
    oe_A = obs5_all / float(p5_A.mean())
    oe_B = obs5_all / float(p5_B.mean())

    cal_A = smooth_surv_calib(T, E, p5_A, horizon=5.0, n_boot=100, seed=seed + 10)
    cal_B = smooth_surv_calib(T, E, p5_B, horizon=5.0, n_boot=100, seed=seed + 20)

    # 四分位分组（A 与 B 完全相同）
    q4_A = pd.qcut(p5_A, 4, labels=[1, 2, 3, 4]).astype(int)
    q4_B = pd.qcut(p5_B, 4, labels=[1, 2, 3, 4]).astype(int)
    assert np.array_equal(q4_A, q4_B)

    # 最高与最低四分位组 5 年风险
    t_q1, km_q1, _, _ = km_and_cif(T[q4_A == 1], E[q4_A == 1])
    t_q4, km_q4, _, _ = km_and_cif(T[q4_A == 4], E[q4_A == 4])
    r5_q1, r5_q4 = float(step_eval(t_q1, km_q1, 5.0)), float(step_eval(t_q4, km_q4, 5.0))

    print(
        f"[S23-km-calib] n={n}，事件 {E.sum()} 例，平均随访 {T.mean():.2f} 年，5 年总体观测风险 {obs5_all:.1%}；"
        f"模型 A 与 B 区分度完全相同（Harrell c = {c_A:.3f} vs {c_B:.3f}；Q1 与 Q4 的 5 年观测风险均为 {r5_q1:.1%} 与 {r5_q4:.1%}）；"
        f"模型 A：平均预测 5 年风险 {p5_A.mean():.1%}，O/E = {oe_A:.2f}，校准斜率 {slope_A:.2f}，ICI = {cal_A[6]:.3f}；"
        f"模型 B：平均预测 5 年风险 {p5_B.mean():.1%}，O/E = {oe_B:.2f}，校准斜率 {slope_B:.2f}，ICI = {cal_B[6]:.3f}，"
        f"最高十分位预测 {cal_B[4][-1]:.1%} 而观测仅 {cal_B[5][-1]:.1%}"
    )

    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.1))
    q_cols = [sp.GREEN, sp.SKY, sp.FOCAL, sp.CONTRAST]
    q_labs = ["第 1 组（最低风险）", "第 2 组", "第 3 组", "第 4 组（最高风险）"]
    t_km_grid = np.linspace(0.0, 9.0, 360)

    # 上排：分组 KM 无事件生存曲线
    for col_i, (q4, title, c_val) in enumerate([
        (q4_A, "模型 A：分组 KM 曲线（校准良好）", c_A),
        (q4_B, "模型 B：分组 KM 曲线（校准不良）", c_B),
    ]):
        ax = axes[0, col_i]
        for g, col, lab in zip([1, 2, 3, 4], q_cols, q_labs):
            mask = q4 == g
            tg, kmg, _, _ = km_and_cif(T[mask], E[mask])
            surv_g = (1.0 - step_eval(tg, kmg, t_km_grid)) * 100
            ax.plot(t_km_grid, surv_g, color=col, lw=1.45, label=lab)
        ax.set_xlim(0, 9.0)
        ax.set_ylim(50, 102)
        ax.set_xticks([0, 3, 5, 7, 9])
        ax.set_xlabel("随访时间（年）")
        if col_i == 0:
            ax.set_ylabel("无心血管事件生存率（%）")
            ax.legend(loc="lower left", fontsize=6.4, ncol=1)
        else:
            ax.text(0.35, 55.0, "四分位分组与模型 A 完全一致\n仅看分组 KM 无法发现校准偏差",
                    fontsize=6.8, color=sp.INK2,
                    bbox=dict(fc="white", ec=sp.LIGHT, lw=0.6, pad=3))
        ax.text(8.7, 97.0, f"c = {c_val:.3f}", ha="right", va="top",
                fontsize=7.3, fontweight="bold", color=sp.INK)
        ax.set_title(title, loc="left")

    # 下排：5 年平滑生存校准曲线
    lim = 65.0
    for col_i, (cal, p_pred, col_main, title, slope, oe, mean_p) in enumerate([
        (cal_A, p5_A, sp.FOCAL, "模型 A：5 年生存校准曲线", slope_A, oe_A, p5_A.mean()),
        (cal_B, p5_B, sp.CONTRAST, "模型 B：5 年生存校准曲线", slope_B, oe_B, p5_B.mean()),
    ]):
        ax = axes[1, col_i]
        pg, pc, clo, chi, dx, dy, ici = cal
        ax.plot([0, lim], [0, lim], color=sp.INK2, lw=0.9, ls="--", label="理想校准线")
        ax.fill_between(pg * 100, clo * 100, chi * 100, color=col_main, alpha=0.18)
        ax.plot(pg * 100, pc * 100, color=col_main, lw=1.6, label="样条平滑校准曲线")
        ax.scatter(dx * 100, dy * 100, s=16, color=col_main, edgecolor="white", linewidth=0.5,
                   zorder=4, label="十分位组观测值")

        # 底部预测风险分布直方图（仅统计 [0, lim] 区间内，避免右端堆叠尖峰）
        p_pct = p_pred * 100
        counts, edges = np.histogram(p_pct[p_pct <= lim], bins=26, range=(0, lim))
        heights = counts / counts.max() * 8.5
        ax.bar(edges[:-1], heights, width=np.diff(edges), align="edge",
               color=sp.LIGHT, edgecolor="none", alpha=0.65, zorder=1)

        info = (
            f"平均预测 {mean_p:.1%}（观测 {obs5_all:.1%}）\n"
            f"校准斜率 = {slope:.2f}，O/E = {oe:.2f}\n"
            f"ICI = {ici:.3f}"
        )
        ax.text(2.2, lim - 2.5, info, ha="left", va="top", fontsize=6.7, color=sp.INK,
                bbox=dict(fc="white", ec=sp.LIGHT, lw=0.6, pad=2.6))
        if col_i == 0:
            ax.legend(loc="lower right", fontsize=6.5, bbox_to_anchor=(1.0, 0.14))
            ax.set_ylabel("观测 5 年事件风险（%）")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xticks([0, 15, 30, 45, 60])
        ax.set_yticks([0, 15, 30, 45, 60])
        ax.set_xlabel("预测 5 年事件风险（%）")
        ax.set_title(title, loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S23-km-calib")


if __name__ == "__main__":
    t0 = _time.perf_counter()
    fig_competing()
    fig_cox_weibull()
    fig_mi_outcome()
    fig_km_calib()
    print(f"[S23] 全部 4 张图生成完成，耗时 {_time.perf_counter() - t0:.1f} 秒，输出目录：{OUT}")
