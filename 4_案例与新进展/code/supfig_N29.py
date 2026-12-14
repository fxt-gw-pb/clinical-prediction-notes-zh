"""N29 第 29 章《动态预测：重复测量、landmark 与联合模型》插图脚本。

运行方式（在 work/ 目录下或卷四目录下）：
    python3 supfig_N29.py
输出目录由环境变量 SUPFIG_OUT 指定（默认 figures/sup），同时保存 PDF 与 PNG。
图中引用的全部数字在运行时打印，图注与正文以打印结果为准。

N29-dynamic-curve     一名患者随访中预测生存曲线的动态更新（29.1 节；模拟联合模型）
N29-locf-vs-lmm       末次观测值结转（LOCF）与混合效应模型经验贝叶斯预测（BLUP）的对比（29.5 节；模拟）
N29-functional-forms  同当前值不同轨迹下三种关联函数形式对动态风险预测的影响（29.6 节；解析/数值积分）
N29-dynamic-eval      各界标时点上的时间依赖 AUC、Brier 分数与动态校准曲线对比（29.8 节；独立验证集模拟）
"""
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize
from scipy.special import expit

# 定位项目公用配色模块 sci_palette.py
for cand in [
    Path("scripts"),
    Path(__file__).resolve().parent / "scripts",
    (Path(__file__).resolve().parents[1] / "scripts"),
]:
    if (cand / "sci_palette.py").is_file():
        sys.path.insert(0, str(cand))
        break

import sci_palette as sp  # noqa: E402

sp.apply(font_size=8)
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 通用统计与生存工具函数
# =============================================================================
def fit_cox_breslow(T, delta, X):
    """标准 Cox 比例风险模型（Breslow 结处理）与基线累积危险率估计。"""
    T = np.asarray(T, dtype=float)
    delta = np.asarray(delta, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n, p = X.shape
    order = np.argsort(T, kind="mergesort")
    T_s, d_s, X_s = T[order], delta[order], X[order]

    def neg_pl_and_grad(beta):
        eta = np.clip(X_s @ beta, -25.0, 25.0)
        w = np.exp(eta)
        # 反向累加得到各时刻风险集权重和（对结取同一时刻总风险集）
        rev_w = np.cumsum(w[::-1])[::-1]
        rev_Xw = np.cumsum((X_s * w[:, None])[::-1], axis=0)[::-1]
        # 处理相同时间的结：风险集起点为同一时间的最左侧索引
        uniq_t, first_idx = np.unique(T_s, return_index=True)
        # 映射每个样本到同时间最左侧索引
        pos = np.searchsorted(uniq_t, T_s)
        rs_idx = first_idx[pos]
        S0 = rev_w[rs_idx]
        S1 = rev_Xw[rs_idx]
        ev = d_s == 1.0
        nll = -np.sum(eta[ev] - np.log(S0[ev]))
        grad = -np.sum(X_s[ev] - S1[ev] / S0[ev, None], axis=0)
        return float(nll), grad

    res = minimize(neg_pl_and_grad, np.zeros(p), jac=True, method="BFGS")
    beta = res.x

    # Breslow 基线累积危险率 H0(t)
    eta = np.clip(X_s @ beta, -25.0, 25.0)
    w = np.exp(eta)
    rev_w = np.cumsum(w[::-1])[::-1]
    uniq_t, first_idx = np.unique(T_s, return_index=True)
    # 每个唯一时间点的事件数
    ev_counts = np.add.reduceat(d_s, first_idx)
    ev_mask = ev_counts > 0
    t_ev = uniq_t[ev_mask]
    dH0 = ev_counts[ev_mask] / rev_w[first_idx[ev_mask]]
    H0_ev = np.cumsum(dH0)
    return beta, t_ev, H0_ev


def eval_step(t_grid, H_grid, t_eval):
    """在任意时刻评估阶梯函数 H0(t)。"""
    t_eval = np.asarray(t_eval, dtype=float)
    idx = np.searchsorted(t_grid, t_eval, side="right") - 1
    out = np.zeros_like(t_eval, dtype=float)
    valid = idx >= 0
    out[valid] = H_grid[idx[valid]]
    return out


def km_estimator(T, event):
    """Kaplan-Meier 生存函数（event=1 表示感兴趣事件；算删失分布时传 1-delta）。"""
    T = np.asarray(T, dtype=float)
    event = np.asarray(event, dtype=float)
    order = np.argsort(T, kind="mergesort")
    T_s, e_s = T[order], event[order]
    uniq_t, first_idx = np.unique(T_s, return_index=True)
    n_at_risk = len(T_s) - first_idx
    d_cnt = np.add.reduceat(e_s, first_idx)
    surv = np.cumprod(1.0 - d_cnt / np.maximum(n_at_risk, 1))
    return uniq_t, surv


def eval_km(t_grid, S_grid, t_eval, left_limit=False):
    """评估 KM 生存函数，left_limit=True 返回 S(t-)。"""
    t_eval = np.asarray(t_eval, dtype=float)
    side = "left" if left_limit else "right"
    idx = np.searchsorted(t_grid, t_eval, side=side) - 1
    out = np.ones_like(t_eval, dtype=float)
    valid = idx >= 0
    out[valid] = S_grid[idx[valid]]
    return np.clip(out, 1e-6, 1.0)


def ipcw_dynamic_auc_brier(T_val, d_val, risk_pred, s, w):
    """Blanche 等 (2015) 非参数 IPCW 动态 AUC(s, w) 与 Brier 分数 BS(s, w)。

    仅在时刻 s 仍处于风险集 {T_val > s} 的验证对象上计算。
    """
    at_risk = T_val > s
    T_r = T_val[at_risk]
    d_r = d_val[at_risk]
    r_r = np.asarray(risk_pred, dtype=float)[at_risk]
    n_r = len(T_r)
    h = s + w

    # 在条件风险集上估计删失分布 G_s(u) = P(C > u | C > s)（严格对删失指标 1 - d_r 拟合 KM）
    t_c, G_c = km_estimator(T_r, 1.0 - d_r)
    G_h = float(eval_km(t_c, G_c, np.array([h]), left_limit=False)[0])
    G_Ti_minus = eval_km(t_c, G_c, T_r, left_limit=True)

    is_case = (T_r <= h) & (d_r == 1)
    is_ctrl = T_r > h

    # IPCW 权重
    w_case = np.where(is_case, 1.0 / G_Ti_minus, 0.0)
    w_ctrl = np.where(is_ctrl, 1.0 / G_h, 0.0)
    W_i = w_case + w_ctrl

    # 动态 Brier 分数
    Y_ind = is_case.astype(float)
    bs = float(np.mean(W_i * (Y_ind - r_r) ** 2))

    # 基准 KM 零模型预测的 2 年风险与零模型 Brier 分数
    t_km, S_km = km_estimator(T_r, d_r)
    r_null = 1.0 - float(eval_km(t_km, S_km, np.array([h]), left_limit=False)[0])
    bs_null = float(np.mean(W_i * (Y_ind - r_null) ** 2))

    # 动态 IPCW AUC(s, w)
    case_idx = np.where(is_case)[0]
    ctrl_idx = np.where(is_ctrl)[0]
    wc = w_case[case_idx]
    wt = w_ctrl[ctrl_idx]
    rc = r_r[case_idx]
    rt = r_r[ctrl_idx]
    # 向量化两两比较
    diff = rc[:, None] - rt[None, :]
    comp = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
    num = float(np.sum((wc[:, None] * wt[None, :]) * comp))
    den = float(np.sum(wc) * np.sum(wt))
    auc = num / den if den > 0 else np.nan
    return auc, bs, bs_null, r_null, n_r, int(is_case.sum())


def fit_lmm_random_int_slope(times_list, y_list, w_arr):
    """快速极大似然拟合两参数随机效应线性混合模型：
    y_i(t) = beta0 + beta1*t + beta2*w_i + b_{i0} + b_{i1}*t + eps_i(t)
    返回 beta (3,), D (2,2), sigma2 (float)。
    """
    # 预先组装每个患者的 X_i, Z_i, y_i
    n = len(times_list)
    X_list = [np.column_stack([np.ones(len(t)), t, np.full(len(t), w_arr[i])]) for i, t in enumerate(times_list)]
    Z_list = [np.column_stack([np.ones(len(t)), t]) for t in times_list]

    def unpack(theta):
        # theta = [log_L00, L10, log_L11, log_sigma]
        L = np.array([[np.exp(theta[0]), 0.0], [theta[1], np.exp(theta[2])]])
        D = L @ L.T
        sig2 = np.exp(2.0 * theta[3])
        return D, sig2

    def profile_nll(theta):
        D, sig2 = unpack(theta)
        XtVinvX = np.zeros((3, 3))
        XtVinvy = np.zeros(3)
        logdet_sum = 0.0
        Vinv_list = []
        for i in range(n):
            Zi = Z_list[i]
            Xi = X_list[i]
            yi = y_list[i]
            m = len(yi)
            Vi = Zi @ D @ Zi.T + sig2 * np.eye(m)
            sign, ld = np.linalg.slogdet(Vi)
            if sign <= 0:
                return 1e12
            logdet_sum += ld
            Vinv = np.linalg.inv(Vi)
            Vinv_list.append(Vinv)
            XtVinvX += Xi.T @ Vinv @ Xi
            XtVinvy += Xi.T @ Vinv @ yi
        beta = np.linalg.solve(XtVinvX, XtVinvy)
        quad = 0.0
        for i in range(n):
            ri = y_list[i] - X_list[i] @ beta
            quad += float(ri @ Vinv_list[i] @ ri)
        return 0.5 * (logdet_sum + quad)

    init = np.array([np.log(0.7), 0.05, np.log(0.25), np.log(0.5)])
    res = minimize(profile_nll, init, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-3, "fatol": 1e-3})
    D, sig2 = unpack(res.x)
    # 重新计算 GLS beta
    XtVinvX = np.zeros((3, 3))
    XtVinvy = np.zeros(3)
    for i in range(n):
        Zi, Xi, yi = Z_list[i], X_list[i], y_list[i]
        Vi = Zi @ D @ Zi.T + sig2 * np.eye(len(yi))
        Vinv = np.linalg.inv(Vi)
        XtVinvX += Xi.T @ Vinv @ Xi
        XtVinvy += Xi.T @ Vinv @ yi
    beta = np.linalg.solve(XtVinvX, XtVinvy)
    return beta, D, sig2


def lmm_blup_subject(t_obs, y_obs, w_i, beta, D, sig2):
    """给定单个患者截至界标的历史观测，计算随机效应 BLUP 后验均值与后验协方差。"""
    if len(t_obs) == 0:
        return np.zeros(2), D.copy()
    Xi = np.column_stack([np.ones(len(t_obs)), t_obs, np.full(len(t_obs), w_i)])
    Zi = np.column_stack([np.ones(len(t_obs)), t_obs])
    Vi = Zi @ D @ Zi.T + sig2 * np.eye(len(t_obs))
    Vinv = np.linalg.inv(Vi)
    r = y_obs - Xi @ beta
    b_hat = D @ Zi.T @ Vinv @ r
    cov_post = D - D @ Zi.T @ Vinv @ Zi @ D
    return b_hat, cov_post


# =============================================================================
# 图 1：N29-dynamic-curve —— 一名患者随访中预测生存曲线的动态更新
# =============================================================================
def fig_dynamic_curve():
    """基于前列腺癌术后监测 log2(PSA+1) 的联合模型，展示同一名患者在 s=1, 3, 5 年动态更新。"""
    rng = np.random.default_rng(202601)

    # 设定联合模型参数（与临床前列腺癌术后 PSA 监测一致的量级）
    # 纵向子模型：m_i(t) = beta0 + beta1*t + b_{i0} + b_{i1}*t，y_i(t) = m_i(t) + eps
    beta0, beta1 = 0.60, 0.14
    D = np.array([[0.36, 0.04], [0.04, 0.055]])  # 随机截距 SD=0.60, 随机斜率 SD=0.235
    sig_eps = 0.28
    # 生存子模型（Weibull 基线 + 当前值 + 斜率）：
    # h_i(t) = rho * lam * t^(rho-1) * exp(alpha1 * m_i(t) + alpha2 * m_i'(t))
    lam_w, rho_w = 0.011, 1.30
    alpha1, alpha2 = 0.72, 0.85

    # 为一名代表性患者构造前 5 年随访观测：前 1 年平稳，2-5 年 PSA 加速抬头
    t_obs_all = np.array([0.0, 0.7, 1.4, 2.2, 2.9, 3.6, 4.3, 4.9])
    # 真实潜轨迹：先缓后陡的真实恶化轨迹（含个体高斜率）
    b_true = np.array([0.02, 0.44])
    m_true_fn = lambda t: (beta0 + b_true[0]) + (beta1 + b_true[1]) * t
    # 轻微测量噪声（固定，使 1 年看似平稳，3 年显露苗头，5 年明确升高）
    noise = np.array([-0.05, -0.22, 0.10, -0.06, 0.18, -0.08, 0.24, 0.12])
    y_obs_all = m_true_fn(t_obs_all) + noise

    # 静态基线预测（仅依赖 t=0 的 y0，对随机效应先验在 y(0) 与 T>s 条件下积分）
    # 为与教材对应，同时计算该基线水平在队列中的静态基线 Cox 边际生存函数 S_base(t | y0)
    gl_x, gl_w = leggauss(15)

    def cum_haz_batch(t_start, t_end, b0_arr, b1_arr):
        # Gauss-Legendre 积分 \int_{t_start}^{t_end} h(u | b) du
        mid = 0.5 * (t_start + t_end)
        half = 0.5 * (t_end - t_start)
        u = mid + half * gl_x[:, None]  # (15, M)
        h0_u = rho_w * lam_w * (np.maximum(u, 1e-8) ** (rho_w - 1.0))
        m_u = (beta0 + b0_arr[None, :]) + (beta1 + b1_arr[None, :]) * u
        mp_u = beta1 + b1_arr[None, :]
        h_u = h0_u * np.exp(np.clip(alpha1 * m_u + alpha2 * mp_u, -15.0, 15.0))
        return half * (gl_w @ h_u)

    # 生成一个大先验样本库用于高精度蒙特卡罗重要性抽样（计算 p(b | T>s, Y(s))）
    M_mc = 12000
    L_D = np.linalg.cholesky(D)
    b_prior = rng.standard_normal((M_mc, 2)) @ L_D.T

    def dynamic_predict_curves(t_obs, y_obs, s, u_grid):
        # 1) 结合纵向前瞻观测计算线性混合模型后验均值与协方差（精确高斯）
        if len(t_obs) > 0:
            Zi = np.column_stack([np.ones(len(t_obs)), t_obs])
            Vi = Zi @ D @ Zi.T + (sig_eps ** 2) * np.eye(len(t_obs))
            Vinv = np.linalg.inv(Vi)
            r = y_obs - (beta0 + beta1 * t_obs)
            mu_lmm = D @ Zi.T @ Vinv @ r
            cov_lmm = D - D @ Zi.T @ Vinv @ Zi @ D
        else:
            mu_lmm = np.zeros(2)
            cov_lmm = D.copy()
        # 从 LMM 后验抽样，再乘以存活至 s 的似然权重 S(s | b) 做自归一化重要性抽样
        L_post = np.linalg.cholesky(cov_lmm + 1e-10 * np.eye(2))
        b_samp = mu_lmm + (rng.standard_normal((M_mc, 2)) @ L_post.T)
        H_s = cum_haz_batch(0.0, s, b_samp[:, 0], b_samp[:, 1])
        log_w = -H_s
        log_w -= np.max(log_w)
        w_norm = np.exp(log_w)
        w_norm /= np.sum(w_norm)

        # 重抽样索引计算 95% 可信区间与后验均值
        idx = rng.choice(M_mc, size=4000, replace=True, p=w_norm)
        b_post = b_samp[idx]

        # 纵向潜轨迹在 [0, s] 的后验均值与 95% 带
        t_past = np.linspace(0.0, s, 60)
        m_past = (beta0 + b_post[:, 0:1]) + (beta1 + b_post[:, 1:2]) * t_past[None, :]
        m_mean = np.mean(m_past, axis=0)
        m_lo, m_hi = np.percentile(m_past, [2.5, 97.5], axis=0)

        # 未来条件生存概率 pi(u | s) = exp(-H(s, u | b))
        surv_mat = np.zeros((len(b_post), len(u_grid)))
        for k, u_val in enumerate(u_grid):
            if u_val <= s + 1e-12:
                surv_mat[:, k] = 1.0
            else:
                H_su = cum_haz_batch(s, u_val, b_post[:, 0], b_post[:, 1])
                surv_mat[:, k] = np.exp(-H_su)
        s_mean = np.mean(surv_mat, axis=0)
        s_lo, s_hi = np.percentile(surv_mat, [2.5, 97.5], axis=0)
        b_post_mean = np.mean(b_post, axis=0)
        return t_past, m_mean, m_lo, m_hi, s_mean, s_lo, s_hi, b_post_mean

    # 静态基线模型（仅使用 t=0 的首测值 y0）给出的边际条件生存曲线 S_static(u) / S_static(s)
    # 先用大先验对 y0 积分得到静态基线生存曲线 S_static(t)
    t_dense = np.linspace(0.0, 8.0, 81)
    y0 = y_obs_all[0]
    Z0 = np.array([[1.0, 0.0]])
    V0 = Z0 @ D @ Z0.T + sig_eps ** 2
    mu0 = (D @ Z0.T / V0[0, 0]).ravel() * (y0 - beta0)
    cov0 = D - (D @ Z0.T @ Z0 @ D) / V0[0, 0]
    b0_samp = mu0 + rng.standard_normal((8000, 2)) @ np.linalg.cholesky(cov0).T
    S_static_dense = np.array([np.mean(np.exp(-cum_haz_batch(0.0, tv, b0_samp[:, 0], b0_samp[:, 1]))) if tv > 0 else 1.0 for tv in t_dense])

    landmarks = [1.0, 3.0, 5.0]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.85), sharey=False)

    print("[N29-dynamic-curve] 同一代表性患者（前列腺癌术后监测 log2(PSA+1)）动态更新关键数字：")
    for idx_ax, s in enumerate(landmarks):
        ax = axes[idx_ax]
        mask = t_obs_all <= s + 1e-9
        t_obs = t_obs_all[mask]
        y_obs = y_obs_all[mask]
        u_grid = np.linspace(s, 8.0, 50)
        t_past, m_mean, m_lo, m_hi, s_mean, s_lo, s_hi, b_pm = dynamic_predict_curves(t_obs, y_obs, s, u_grid)

        # 静态基线模型在该界标上的条件生存概率
        S_at_s = float(np.interp(s, t_dense, S_static_dense))
        s_static = np.interp(u_grid, t_dense, S_static_dense) / S_at_s

        # 窗口 w = 2 年处（u = s + 2）的数值
        p2_dyn = float(np.interp(s + 2.0, u_grid, s_mean))
        p2_lo = float(np.interp(s + 2.0, u_grid, s_lo))
        p2_hi = float(np.interp(s + 2.0, u_grid, s_hi))
        p2_stat = float(np.interp(s + 2.0, u_grid, s_static))
        m_at_s = float(m_mean[-1])
        slope_at_s = float(beta1 + b_pm[1])
        print(
            f"  s={s:.1f} 年（观测 {len(t_obs)} 次，末次值 {y_obs[-1]:.2f}）："
            f"拟合潜水平 m(s)={m_at_s:.2f}，估计斜率={slope_at_s:+.2f}/年；"
            f"未来 2 年条件无复发生存率 动态={p2_dyn:.1%}（95% CrI {p2_lo:.1%}–{p2_hi:.1%}）"
            f" vs 静态基线条件={p2_stat:.1%}（差值 {p2_dyn - p2_stat:+.1%}）"
        )

        # 左半区浅灰底表示观测窗 [0, s]
        ax.axvspan(0.0, s, color="#F3F4F6", zorder=0)
        ax.axvline(s, color=sp.INK2, ls="--", lw=0.95, zorder=2)

        # 左轴：纵向标志物
        ax.fill_between(t_past, m_lo, m_hi, color=sp.FOCAL, alpha=0.16, zorder=2)
        l1, = ax.plot(t_past, m_mean, color=sp.FOCAL, lw=1.45, zorder=3, label="拟合潜轨迹")
        l0 = ax.scatter(t_obs, y_obs, s=16, color=sp.FOCAL, edgecolor="white", lw=0.4, zorder=4, label="观测值")
        ax.set_xlim(-0.2, 8.1)
        ax.set_ylim(-0.1, 4.3)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_xlabel("随访时间（年）")
        if idx_ax == 0:
            ax.set_ylabel(r"标志物 $\log_2(\mathrm{PSA}+1)$", color=sp.FOCAL)
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", colors=sp.FOCAL if idx_ax == 0 else sp.INK2)
        ax.grid(axis="x", visible=False)

        # 右轴：条件生存概率
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["left"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(sp.CONTRAST if idx_ax == 2 else sp.INK2)
        ax2.spines["right"].set_linewidth(0.6)
        ax2.grid(False)

        ax2.fill_between(u_grid, s_lo, s_hi, color=sp.CONTRAST, alpha=0.18, zorder=2)
        l2, = ax2.plot(u_grid, s_mean, color=sp.CONTRAST, lw=1.65, zorder=4, label="动态预测 (95% CrI)")
        l3, = ax2.plot(u_grid, s_static, color=sp.CONTEXT, ls="--", lw=1.2, zorder=3, label="静态基线条件预测")
        ax2.scatter([s + 2.0], [p2_dyn], s=18, color=sp.CONTRAST, zorder=5)
        ax2.set_ylim(0.0, 1.05)
        ax2.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        if idx_ax == 2:
            ax2.set_ylabel(r"条件无复发生存概率 $\pi(u \mid s)$", color=sp.CONTRAST)
            ax2.tick_params(axis="y", colors=sp.CONTRAST)
        else:
            ax2.set_yticklabels([])
            ax2.tick_params(axis="y", length=0)

        # 标注未来 2 年概率对比（Panel A 置左下空白区，Panel B/C 置左上浅灰空白区，完全避开曲线）
        if idx_ax == 0:
            bx, by, bva, sep = 0.18, 0.08, "bottom", "  "
        elif idx_ax == 1:
            bx, by, bva, sep = 0.03, 0.96, "top", "\n"
        else:
            bx, by, bva, sep = 0.04, 0.96, "top", "  "
        ax2.text(
            bx, by,
            f"未来 2 年无复发:\n动态 {p2_dyn:.0%}{sep}静态 {p2_stat:.0%}",
            transform=ax2.transAxes,
            fontsize=6.2, color=sp.INK, ha="left", va=bva,
            bbox=dict(fc="white", ec=sp.GRID, lw=0.6, alpha=0.94, pad=2.0),
        )
        panel_lbl = ["A", "B", "C"][idx_ax]
        ax.set_title(f"{panel_lbl}. 界标 $s = {s:.0f}$ 年（{len(t_obs)} 次测量）", loc="left", pad=6)

    # 统一顶部图例
    handles = [l0, l1, l2, l3]
    labels = ["纵向观测值", "拟合潜轨迹", "联合模型动态生存（95% 可信带）", "静态基线条件生存"]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, fontsize=6.8, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=0.9)
    sp.save(fig, OUT / "N29-dynamic-curve")


# =============================================================================
# 图 2：N29-locf-vs-lmm —— LOCF 与混合效应模型经验贝叶斯预测（BLUP）的对比
# =============================================================================
def fig_locf_vs_lmm():
    """对比 LOCF 结转与 LMM 经验贝叶斯预测在含噪稀疏纵向数据下的轨迹外推与 RMSE。"""
    rng = np.random.default_rng(202602)

    # 真实纵向生成过程：m_i(t) = beta0 + beta1*t + b_{i0} + b_{i1}*t，噪声 SD = 0.48
    beta_true = np.array([1.20, 0.32, 0.25])  # intercept, time, w_i
    D_true = np.array([[0.42, 0.045], [0.045, 0.048]])
    sig_eps = 0.48
    L_D = np.linalg.cholesky(D_true)

    def sim_long(n_subj):
        w = rng.normal(0.0, 1.0, n_subj)
        b = rng.standard_normal((n_subj, 2)) @ L_D.T
        t_list, y_list, m4_true, last_t = [], [], np.zeros(n_subj), np.zeros(n_subj)
        for i in range(n_subj):
            # 模拟不规则随访：在 [0, 4] 内按泊松过程或随机稀疏访视，确保至少 2 次观测，覆盖宽范围陈旧度
            # 刻意让末次访视分布在 [0.8, 3.9] 之间
            t_last_i = float(rng.uniform(0.6, 3.95))
            n_extra = int(rng.integers(2, 6))
            t_mid = np.sort(rng.uniform(0.15, t_last_i, size=n_extra - 1)) if n_extra > 1 else np.array([])
            t_i = np.concatenate([[0.0], t_mid, [t_last_i]])
            m_i = (beta_true[0] + b[i, 0]) + (beta_true[1] + b[i, 1]) * t_i + beta_true[2] * w[i]
            y_i = m_i + rng.normal(0.0, sig_eps, size=len(t_i))
            t_list.append(t_i)
            y_list.append(y_i)
            m4_true[i] = (beta_true[0] + b[i, 0]) + (beta_true[1] + b[i, 1]) * 4.0 + beta_true[2] * w[i]
            last_t[i] = t_last_i
        return w, b, t_list, y_list, m4_true, last_t

    w_tr, _, t_tr, y_tr, _, _ = sim_long(600)
    beta_hat, D_hat, sig2_hat = fit_lmm_random_int_slope(t_tr, y_tr, w_tr)

    w_te, b_te, t_te, y_te, m4_true, last_t = sim_long(1200)
    locf_pred = np.array([y[-1] for y in y_te])
    blup_pred = np.zeros(len(t_te))
    for i in range(len(t_te)):
        bh, _ = lmm_blup_subject(t_te[i], y_te[i], w_te[i], beta_hat, D_hat, sig2_hat)
        blup_pred[i] = (beta_hat[0] + bh[0]) + (beta_hat[1] + bh[1]) * 4.0 + beta_hat[2] * w_te[i]

    age_last = 4.0 - last_t
    bins = [0.0, 0.5, 1.5, 2.5, 3.5]
    bin_labels = ["0–0.5", "0.5–1.5", "1.5–2.5", "2.5–3.5"]
    rmse_locf, rmse_blup, bias_locf, bias_blup, cnts = [], [], [], [], []
    for k in range(len(bins) - 1):
        m = (age_last >= bins[k]) & (age_last < bins[k + 1])
        cnts.append(int(m.sum()))
        err_l = locf_pred[m] - m4_true[m]
        err_b = blup_pred[m] - m4_true[m]
        rmse_locf.append(float(np.sqrt(np.mean(err_l ** 2))))
        rmse_blup.append(float(np.sqrt(np.mean(err_b ** 2))))
        bias_locf.append(float(np.mean(err_l)))
        bias_blup.append(float(np.mean(err_b)))

    rmse_locf_all = float(np.sqrt(np.mean((locf_pred - m4_true) ** 2)))
    rmse_blup_all = float(np.sqrt(np.mean((blup_pred - m4_true) ** 2)))

    # 构造面板 A 的典型患者：5 次稀疏观测至 2.4 年，末次测量受负向随机误差偏低
    t_demo = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
    w_demo = 0.2
    b_demo = np.array([0.35, 0.20])
    m_demo_fn = lambda t: (beta_true[0] + b_demo[0]) + (beta_true[1] + b_demo[1]) * t + beta_true[2] * w_demo
    y_demo = m_demo_fn(t_demo) + np.array([0.32, -0.35, 0.28, 0.15, -0.46])
    bh_d, cov_d = lmm_blup_subject(t_demo, y_demo, w_demo, beta_hat, D_hat, sig2_hat)
    t_grid = np.linspace(0.0, 4.0, 100)
    m_true_grid = m_demo_fn(t_grid)
    m_blup_grid = (beta_hat[0] + bh_d[0]) + (beta_hat[1] + bh_d[1]) * t_grid + beta_hat[2] * w_demo
    Z_grid = np.column_stack([np.ones_like(t_grid), t_grid])
    se_grid = np.sqrt(np.sum((Z_grid @ cov_d) * Z_grid, axis=1))

    m_true_4 = float(m_demo_fn(4.0))
    val_locf_4 = float(y_demo[-1])
    val_blup_4 = float(m_blup_grid[-1])

    print(
        f"[N29-locf-vs-lmm] 典型患者（末次测量 t=2.4 年，界标 s=4.0 年）："
        f"真值 m(4)={m_true_4:.2f}，LOCF={val_locf_4:.2f}（误差 {val_locf_4 - m_true_4:+.2f}），"
        f"LMM-BLUP={val_blup_4:.2f}（误差 {val_blup_4 - m_true_4:+.2f}）"
    )
    print(
        f"[N29-locf-vs-lmm] 测试集 n=1200 总体 RMSE：LOCF={rmse_locf_all:.3f} vs LMM-BLUP={rmse_blup_all:.3f} "
        f"（降幅 {(1 - rmse_blup_all / rmse_locf_all):.1%}）"
    )
    for lbl, c, rl, rb, bl, bb in zip(bin_labels, cnts, rmse_locf, rmse_blup, bias_locf, bias_blup):
        print(f"  间隔 {lbl} 年 (n={c}): LOCF RMSE={rl:.3f} (偏倚 {bl:+.3f}), BLUP RMSE={rb:.3f} (偏倚 {bb:+.3f})")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Panel A
    ax = axes[0]
    ax.axvline(4.0, color=sp.INK2, ls="--", lw=0.95, zorder=1)
    ax.fill_between(t_grid, m_blup_grid - 1.96 * se_grid, m_blup_grid + 1.96 * se_grid, color=sp.FOCAL, alpha=0.14, zorder=1)
    ax.plot(t_grid, m_true_grid, color=sp.INK, ls="--", lw=1.35, zorder=3, label="真实潜轨迹 $m_i(t)$")
    ax.plot(t_grid, m_blup_grid, color=sp.FOCAL, lw=1.65, zorder=4, label="LMM 经验贝叶斯（BLUP）")
    # LOCF 阶梯线
    t_step = np.concatenate([t_demo, [4.0]])
    y_step = np.concatenate([y_demo, [y_demo[-1]]])
    ax.step(t_step, y_step, where="post", color=sp.CONTRAST, lw=1.45, ls="-.", zorder=3, label="LOCF 阶梯结转")
    ax.scatter(t_demo, y_demo, s=22, color=sp.INK2, edgecolor="white", lw=0.5, zorder=5, label="含噪观测值 $y_{ij}$")
    ax.scatter([4.0], [m_true_4], s=26, color=sp.INK, marker="D", zorder=6)
    ax.scatter([4.0], [val_blup_4], s=26, color=sp.FOCAL, zorder=6)
    ax.scatter([4.0], [val_locf_4], s=26, color=sp.CONTRAST, zorder=6)

    # 误差标注（置于上下空白区，避开所有曲线与观测点）
    ax.annotate(
        f"LOCF 低估 {abs(val_locf_4 - m_true_4):.2f}",
        xy=(4.0, val_locf_4),
        xytext=(2.95, 1.72),
        fontsize=6.5, color=sp.CONTRAST, ha="center",
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.85),
        bbox=dict(fc="white", ec="none", pad=1.0),
    )
    ax.annotate(
        f"BLUP 误差 {val_blup_4 - m_true_4:+.2f}",
        xy=(4.0, val_blup_4),
        xytext=(2.75, 4.18),
        fontsize=6.5, color=sp.FOCAL, ha="center",
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.85),
        bbox=dict(fc="white", ec="none", pad=1.0),
    )
    ax.text(3.92, 1.05, "界标 $s=4$", ha="right", va="bottom", fontsize=6.5, color=sp.INK2)
    ax.set_xlim(-0.15, 4.28)
    ax.set_ylim(0.9, 4.65)
    ax.set_xlabel("随访时间（年）")
    ax.set_ylabel("纵向生物标志物水平")
    ax.set_title("A. 单例患者的轨迹平滑与外推对比", loc="left")
    ax.legend(loc="upper left", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

    # Panel B
    ax = axes[1]
    x_pos = np.arange(len(bin_labels))
    width = 0.34
    b1 = ax.bar(x_pos - width / 2, rmse_locf, width=width, color=sp.CONTRAST, alpha=0.88, label=f"LOCF（总 RMSE = {rmse_locf_all:.2f}）")
    b2 = ax.bar(x_pos + width / 2, rmse_blup, width=width, color=sp.FOCAL, alpha=0.90, label=f"LMM-BLUP（总 RMSE = {rmse_blup_all:.2f}）")
    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5, color=sp.CONTRAST)
    for rect in b2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5, color=sp.FOCAL)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(bin_labels)
    ax.set_ylim(0, max(rmse_locf) * 1.24)
    ax.set_xlabel(r"末次测量距界标间隔 $s - t_{\mathrm{last}}$（年）")
    ax.set_ylabel(r"界标处真值 $m_i(4)$ 的估计 RMSE")
    ax.set_title(r"B. 独立测试集（$n = 1\,200$）按测量陈旧度分层", loc="left")
    ax.legend(loc="upper left", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    ax.grid(axis="x", visible=False)

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "N29-locf-vs-lmm")


# =============================================================================
# 图 3：N29-functional-forms —— 三种关联函数形式对同当前值不同轨迹患者的风险区分
# =============================================================================
def fig_functional_forms():
    """三位患者在界标 s=3 年处标志物真值完全相同（均为 2.0），但斜率与既往累积暴露迥异。"""
    s = 3.0
    w = 3.0
    u_grid = np.linspace(s, s + w, 200)
    t_all = np.linspace(0.0, s + w, 300)

    # 三条在 s=3 年交汇于 2.0 的潜轨迹：
    # A 平稳: m(t) = 2.0
    # B 快速上升: m(t) = 0.5 + 0.50*t -> m(3)=2.0, m'(t)=+0.50, area(0..3)=3.75
    # C 高位回落: m(t) = 3.2 - 0.40*t -> m(3)=2.0, m'(t)=-0.40, area(0..3)=7.80
    patients = [
        ("患者 A（平稳）", lambda t: np.full_like(t, 2.0, dtype=float), lambda t: np.zeros_like(t, dtype=float), lambda t: 2.0 * t, sp.GREEN),
        ("患者 B（快速上升）", lambda t: 0.5 + 0.50 * t, lambda t: np.full_like(t, 0.50, dtype=float), lambda t: 0.5 * t + 0.25 * t ** 2, sp.CONTRAST),
        ("患者 C（高位回落）", lambda t: 3.2 - 0.40 * t, lambda t: np.full_like(t, -0.40, dtype=float), lambda t: 3.2 * t - 0.20 * t ** 2, sp.FOCAL),
    ]

    # 基线危险率 h0(t) = 0.022 * t^0.2，使患者 A 在各模型下 3 年窗风险约 25%-30% 便于同尺度比较
    def h0(t):
        return 0.022 * (np.maximum(t, 1e-6) ** 0.20)

    # 四种模型在 s=3 处预测未来 3 年事件风险 1 - pi(6 | 3)：
    # 1) LOCF 界标（冻结 m(3)=2.0）
    # 2) JM 仅当前值: alpha1 = 0.65
    # 3) JM 当前值+斜率: alpha1 = 0.65, alpha2 = 1.50
    # 4) JM 累积面积: 0.25 * h0(t), alpha_area = 0.28
    models = [
        ("LOCF 界标\n（冻结现值）", lambda t, m, mp, ma: h0(t) * np.exp(0.65 * 2.0)),
        ("JM 仅当前值\n" + r"$\alpha_1 m(t)$", lambda t, m, mp, ma: h0(t) * np.exp(0.65 * m)),
        ("JM 当前值+斜率\n" + r"$\alpha_1 m(t)+\alpha_2 m'(t)$", lambda t, m, mp, ma: h0(t) * np.exp(0.65 * m + 1.50 * mp)),
        ("JM 累积面积\n" + r"$\alpha_3 \int_0^t m(u)\mathrm{d}u$", lambda t, m, mp, ma: 0.25 * h0(t) * np.exp(0.28 * ma)),
    ]

    risks = np.zeros((len(models), len(patients)))
    for mi, (mname, hfn) in enumerate(models):
        for pi, (pname, mfn, mpfn, mafn, col) in enumerate(patients):
            h_vals = hfn(u_grid, mfn(u_grid), mpfn(u_grid), mafn(u_grid))
            H_sw = float(np.trapezoid(h_vals, u_grid))
            risks[mi, pi] = 1.0 - np.exp(-H_sw)

    print("[N29-functional-forms] 三位患者（s=3 年当前值均为 2.0）未来 3 年事件风险 1 - pi(6 | 3)：")
    for mi, (mname, _) in enumerate(models):
        mclean = mname.replace("\n", " ")
        print(f"  {mclean}: A(平稳)={risks[mi,0]:.1%}, B(上升)={risks[mi,1]:.1%}, C(回落)={risks[mi,2]:.1%}")

    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.15), gridspec_kw={"width_ratios": [0.95, 1.25]})

    # Panel A: 三条轨迹
    ax = axes[0]
    ax.axvspan(0.0, s, color="#F3F4F6", zorder=0)
    ax.axvline(s, color=sp.INK2, ls="--", lw=0.95, zorder=2)
    t_pre = t_all[t_all <= s]
    t_post = t_all[t_all >= s]
    for pname, mfn, _, _, col in patients:
        ax.plot(t_pre, mfn(t_pre), color=col, lw=1.7, zorder=3, label=pname)
        ax.plot(t_post, mfn(t_post), color=col, lw=1.35, ls=":", zorder=3)
    ax.scatter([s], [2.0], s=32, color=sp.INK, zorder=5)
    ax.annotate(
        "界标 $s=3$ 年\n三者现值均为 2.0",
        xy=(3.0, 2.0), xytext=(3.65, 0.72),
        fontsize=6.4, color=sp.INK, ha="left",
        arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.85),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=1.8),
    )
    ax.text(1.5, 3.62, "已观测历史", ha="center", fontsize=6.6, color=sp.INK2)
    ax.text(4.5, 3.62, "未来外推窗", ha="center", fontsize=6.6, color=sp.INK2)
    ax.set_xlim(0, 6.0)
    ax.set_ylim(0.2, 3.85)
    ax.set_xlabel("随访时间（年）")
    ax.set_ylabel(r"潜轨迹水平 $m_i(t)$")
    ax.set_title("A. 同现值、异轨迹的三例患者", loc="left")

    # Panel B: 不同关联函数形式下的 3 年预测风险
    ax = axes[1]
    x = np.arange(len(models))
    wbar = 0.25
    offsets = [-wbar, 0.0, wbar]
    for pi, (pname, _, _, _, col) in enumerate(patients):
        vals = 100.0 * risks[:, pi]
        bars = ax.bar(x + offsets[pi], vals, width=wbar, color=col, alpha=0.88, label=pname)
        for rect in bars:
            hv = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, hv + 1.4, f"{hv:.0f}%", ha="center", va="bottom", fontsize=6.0, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in models], fontsize=6.5)
    ax.set_ylim(0, 86)
    ax.set_ylabel(r"预测 3 年事件风险 $1 - \pi_i(6 \mid 3)$（%）")
    ax.set_title("B. 关联结构决定哪类轨迹风险最高", loc="left")
    ax.grid(axis="x", visible=False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, fontsize=7.0, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=1.1)
    sp.save(fig, OUT / "N29-functional-forms")


# =============================================================================
# 图 4：N29-dynamic-eval —— 各界标时点的 IPCW AUC、Brier 与动态校准对比
# =============================================================================
def fig_dynamic_eval():
    """真实联合模型生成训练集与独立外部验证集，严格防泄漏拟合 4 类模型并评价动态性能。"""
    t0_clock = time.time()
    rng = np.random.default_rng(202604)

    # 真实数据生成参数（纵向随机截距+随机斜率 + Weibull 生存子模型）
    beta_true = np.array([1.00, 0.25, 0.30])  # beta0, beta1*t, beta2*w
    D_true = np.array([[0.55, 0.07], [0.07, 0.085]])
    sig_eps_true = 0.55
    lam_true, rho_true = 0.022, 1.35
    gamma_true = 0.35
    alpha_true = 0.85

    L_D_true = np.linalg.cholesky(D_true)
    gl_x, gl_w = leggauss(12)

    def sim_cohort(n_subj, seed_offset=0):
        r_loc = np.random.default_rng(202604 + seed_offset)
        w_cov = r_loc.normal(0.0, 1.0, n_subj)
        b_mat = r_loc.standard_normal((n_subj, 2)) @ L_D_true.T

        # 用精细网格（dt=0.05，0..9 年）反演精确生存时间 T*
        dt = 0.05
        t_fine = np.arange(0.0, 9.0 + dt, dt)
        t_mid = 0.5 * (t_fine[:-1] + t_fine[1:])
        h0_mid = rho_true * lam_true * (t_mid ** (rho_true - 1.0))  # (K,)

        # 分块向量化计算累积危险率
        m_mid = (beta_true[0] + b_mat[:, 0:1] + beta_true[2] * w_cov[:, None]) + (beta_true[1] + b_mat[:, 1:2]) * t_mid[None, :]
        h_mid = h0_mid[None, :] * np.exp(np.clip(gamma_true * w_cov[:, None] + alpha_true * m_mid, -15.0, 15.0))
        H_cum = np.concatenate([np.zeros((n_subj, 1)), np.cumsum(h_mid * dt, axis=1)], axis=1)
        E_exp = r_loc.exponential(1.0, size=n_subj)
        T_star = np.full(n_subj, 9.0)
        for i in range(n_subj):
            if E_exp[i] < H_cum[i, -1]:
                T_star[i] = float(np.interp(E_exp[i], H_cum[i], t_fine))

        # 独立右删失：均匀 U(2.5, 9.5) 与行政删失 8.0
        C_time = np.minimum(r_loc.uniform(2.5, 9.8, size=n_subj), 8.0)
        T_obs = np.minimum(T_star, C_time)
        delta = (T_star <= C_time).astype(float)

        # 生成不规则纵向测量（基线 t=0，随后约每 0.8 年 +/- 0.3 年，且只记录 < T_obs）
        times_list, y_list = [], []
        for i in range(n_subj):
            base_grid = np.arange(0.8, T_obs[i], 0.85)
            jitter = r_loc.uniform(-0.28, 0.28, size=len(base_grid))
            cand = np.sort(np.clip(base_grid + jitter, 0.08, T_obs[i] - 1e-4))
            # 20% 概率随机漏访，拉大陈旧度差异
            keep = r_loc.random(len(cand)) > 0.20
            ti = np.concatenate([[0.0], cand[keep]])
            mi = (beta_true[0] + b_mat[i, 0] + beta_true[2] * w_cov[i]) + (beta_true[1] + b_mat[i, 1]) * ti
            yi = mi + r_loc.normal(0.0, sig_eps_true, size=len(ti))
            times_list.append(ti)
            y_list.append(yi)
        return w_cov, T_obs, delta, times_list, y_list

    w_tr, T_tr, d_tr, t_tr, y_tr = sim_cohort(1200, seed_offset=10)
    w_val, T_val, d_val, t_val, y_val = sim_cohort(2500, seed_offset=99)

    print(
        f"[N29-dynamic-eval] 训练集 n={len(T_tr)}（事件 {int(d_tr.sum())}, {d_tr.mean():.1%}）；"
        f"独立验证集 n={len(T_val)}（事件 {int(d_val.sum())}, {d_val.mean():.1%}）"
    )

    # -------------------------------------------------------------------------
    # 模型 1：静态基线 Cox 模型（仅用 w_i 与基线首测 y_i(0)）
    # -------------------------------------------------------------------------
    y0_tr = np.array([y[0] for y in y_tr])
    y0_val = np.array([y[0] for y in y_val])
    X_stat_tr = np.column_stack([w_tr, y0_tr])
    X_stat_val = np.column_stack([w_val, y0_val])
    beta_stat, t_ev_stat, H0_stat = fit_cox_breslow(T_tr, d_tr, X_stat_tr)

    # -------------------------------------------------------------------------
    # 训练两阶段 LMM（用于模型 3：LM1.5，也为模型 4 JM 提供初值）
    # -------------------------------------------------------------------------
    beta_lmm, D_lmm, sig2_lmm = fit_lmm_random_int_slope(t_tr, y_tr, w_tr)

    # -------------------------------------------------------------------------
    # 模型 4：在训练集上用 2D Gauss-Hermite 数值积分极大化联合边际似然拟合联合模型
    # -------------------------------------------------------------------------
    gh_x, gh_w = hermgauss(7)
    gx1, gx2 = np.meshgrid(np.sqrt(2.0) * gh_x, np.sqrt(2.0) * gh_x, indexing="ij")
    gw2d = np.outer(gh_w, gh_w).ravel() / np.pi  # (49,)
    Z_nodes = np.column_stack([gx1.ravel(), gx2.ravel()])  # (49, 2)
    log_gw = np.log(gw2d)

    # 预先打包训练集纵向数据到定长矩阵（带掩码），便于完全向量化评估联合似然
    max_obs = max(len(t) for t in t_tr)
    n_tr = len(T_tr)
    T_mat = np.zeros((n_tr, max_obs))
    Y_mat = np.zeros((n_tr, max_obs))
    M_mat = np.zeros((n_tr, max_obs))
    for i in range(n_tr):
        k = len(t_tr[i])
        T_mat[i, :k] = t_tr[i]
        Y_mat[i, :k] = y_tr[i]
        M_mat[i, :k] = 1.0
    n_obs_tr = M_mat.sum(axis=1)

    # Gauss-Legendre 积分节点用于 \int_0^{T_i} h_i(u | b) du（8 点足够精确）
    gl8_x, gl8_w = leggauss(8)
    u_tr = 0.5 * T_tr[:, None] * (gl8_x[None, :] + 1.0)  # (n_tr, 8)
    wu_tr = 0.5 * T_tr[:, None] * gl8_w[None, :]  # (n_tr, 8)

    def jm_neg_loglik(params):
        b0, b1, b2, l00, l10, l11, log_sig, log_lam, log_rho, gam, alp = params
        L = np.array([[np.exp(l00), 0.0], [l10, np.exp(l11)]])
        sig2 = np.exp(2.0 * log_sig)
        lam = np.exp(log_lam)
        rho = np.exp(log_rho)
        # 49 个随机效应结点 (49, 2)
        b_nodes = Z_nodes @ L.T  # (49, 2)
        bn0 = b_nodes[:, 0]  # (49,)
        bn1 = b_nodes[:, 1]  # (49,)

        # 纵向条件对数似然: 对每个 i 与每个节点 q (n_tr, 49)
        base_res = (Y_mat - (b0 + b1 * T_mat + b2 * w_tr[:, None])) * M_mat  # (n_tr, max_obs)
        # sum_j (r_ij - bn0_q - bn1_q * t_ij)^2 = S_rr - 2*bn0*S_r - 2*bn1*S_rt + bn0^2*n_i + 2*bn0*bn1*S_t + bn1^2*S_tt
        S_rr = np.sum(base_res ** 2, axis=1)[:, None]
        S_r = np.sum(base_res, axis=1)[:, None]
        S_rt = np.sum(base_res * T_mat, axis=1)[:, None]
        S_t = np.sum(T_mat * M_mat, axis=1)[:, None]
        S_tt = np.sum((T_mat ** 2) * M_mat, axis=1)[:, None]
        rss = (
            S_rr
            - 2.0 * S_r * bn0[None, :]
            - 2.0 * S_rt * bn1[None, :]
            + n_obs_tr[:, None] * (bn0[None, :] ** 2)
            + 2.0 * S_t * (bn0 * bn1)[None, :]
            + S_tt * (bn1[None, :] ** 2)
        )
        ll_long = -0.5 * n_obs_tr[:, None] * np.log(2.0 * np.pi * sig2) - 0.5 * rss / sig2

        # 生存条件对数似然: log h(T_i)^delta_i - H(T_i)
        m_Ti = (b0 + b2 * w_tr[:, None]) + b1 * T_tr[:, None] + bn0[None, :] + bn1[None, :] * T_tr[:, None]
        log_h_Ti = np.log(rho * lam) + (rho - 1.0) * np.log(np.maximum(T_tr[:, None], 1e-8)) + gam * w_tr[:, None] + alp * m_Ti

        # H(T_i) 用 8 点 GL 求积: (n_tr, 8, 49) -> 拆成循环 8 个积分点省内存且超快
        H_Ti = np.zeros((n_tr, 49))
        for q_gl in range(8):
            uq = u_tr[:, q_gl : q_gl + 1]  # (n_tr, 1)
            h0q = rho * lam * (np.maximum(uq, 1e-8) ** (rho - 1.0))
            mq = (b0 + b2 * w_tr[:, None]) + b1 * uq + bn0[None, :] + bn1[None, :] * uq
            hq = h0q * np.exp(np.clip(gam * w_tr[:, None] + alp * mq, -20.0, 20.0))
            H_Ti += wu_tr[:, q_gl : q_gl + 1] * hq

        ll_surv = d_tr[:, None] * log_h_Ti - H_Ti
        log_joint = ll_long + ll_surv + log_gw[None, :]
        mx = np.max(log_joint, axis=1, keepdims=True)
        marg_ll = mx[:, 0] + np.log(np.sum(np.exp(log_joint - mx), axis=1))
        return -float(np.sum(marg_ll))

    L_init = np.linalg.cholesky(D_lmm)
    p0 = np.array([
        beta_lmm[0], beta_lmm[1], beta_lmm[2],
        np.log(L_init[0, 0]), L_init[1, 0], np.log(L_init[1, 1]),
        0.5 * np.log(sig2_lmm),
        np.log(0.025), np.log(1.3), 0.30, 0.75,
    ])
    res_jm = minimize(jm_neg_loglik, p0, method="BFGS", options={"maxiter": 80, "gtol": 1e-2})
    b0_jm, b1_jm, b2_jm, l00_j, l10_j, l11_j, lsig_j, llam_j, lrho_j, gam_jm, alp_jm = res_jm.x
    L_jm = np.array([[np.exp(l00_j), 0.0], [l10_j, np.exp(l11_j)]])
    D_jm = L_jm @ L_jm.T
    sig2_jm = float(np.exp(2.0 * lsig_j))
    lam_jm = float(np.exp(llam_j))
    rho_jm = float(np.exp(lrho_j))
    beta_jm = np.array([b0_jm, b1_jm, b2_jm])
    print(
        f"[N29-dynamic-eval] 联合模型 MLE 收敛（{time.time()-t0_clock:.1f}s）："
        f"beta=({b0_jm:.2f}, {b1_jm:.2f}, {b2_jm:.2f}), sigma={np.sqrt(sig2_jm):.2f}, "
        f"gamma={gam_jm:.2f}, alpha={alp_jm:.2f}（真值 alpha={alpha_true:.2f}）"
    )

    # -------------------------------------------------------------------------
    # 在 5 个界标时点 s 上评估 4 类模型在独立验证集上的 IPCW AUC 与 Brier
    # -------------------------------------------------------------------------
    landmarks = [0.5, 1.5, 2.5, 3.5, 4.5]
    w_win = 2.0
    res_auc = {k: [] for k in ("static", "locf", "blup", "jm")}
    res_bs = {k: [] for k in ("static", "locf", "blup", "jm", "null")}
    calib_store = {}

    def jm_predict_risk_at_s(t_obs_list, y_obs_list, w_arr, T_arr, s, w_h):
        """用 7x7 Gauss-Hermite 在 LMM 后验均值/方差中心自适应求积计算联合模型条件事件风险。"""
        n_s = len(w_arr)
        risks = np.full(n_s, np.nan)
        at_risk = np.where(T_arr > s)[0]
        # 预计算 8 点 GL 节点 on [0, s] 和 [s, s+w_h]
        u0s = 0.5 * s * (gl8_x + 1.0)
        w0s = 0.5 * s * gl8_w
        h0_0s = rho_jm * lam_jm * (np.maximum(u0s, 1e-8) ** (rho_jm - 1.0))

        usw = 0.5 * (2.0 * s + w_h) + 0.5 * w_h * gl8_x
        wsw = 0.5 * w_h * gl8_w
        h0_sw = rho_jm * lam_jm * (np.maximum(usw, 1e-8) ** (rho_jm - 1.0))

        for i in at_risk:
            ti = t_obs_list[i]
            yi = y_obs_list[i]
            mask = ti <= s + 1e-12
            ti_s, yi_s = ti[mask], yi[mask]
            # 以 LMM 后验分布为提案中心进行自适应 Gauss-Hermite 积分
            mu_b, cov_b = lmm_blup_subject(ti_s, yi_s, w_arr[i], beta_jm, D_jm, sig2_jm)
            L_p = np.linalg.cholesky(cov_b + 1e-10 * np.eye(2))
            b_pts = mu_b[None, :] + Z_nodes @ L_p.T  # (49, 2)
            # 计算存活至 s 的权重 S(s | b_pts) 与窗口条件生存 S(s+w | b)/S(s | b)
            m_0s = (beta_jm[0] + b_pts[:, 0:1] + beta_jm[2] * w_arr[i]) + (beta_jm[1] + b_pts[:, 1:2]) * u0s[None, :]
            H_0s = (h0_0s[None, :] * np.exp(np.clip(gam_jm * w_arr[i] + alp_jm * m_0s, -20.0, 20.0))) @ w0s

            m_sw = (beta_jm[0] + b_pts[:, 0:1] + beta_jm[2] * w_arr[i]) + (beta_jm[1] + b_pts[:, 1:2]) * usw[None, :]
            H_sw = (h0_sw[None, :] * np.exp(np.clip(gam_jm * w_arr[i] + alp_jm * m_sw, -20.0, 20.0))) @ wsw

            # 权重正比于 gw2d * exp(-H_0s)
            log_wt = log_gw - H_0s
            log_wt -= np.max(log_wt)
            wt = np.exp(log_wt)
            wt /= np.sum(wt)
            pi_surv = float(np.sum(wt * np.exp(-H_sw)))
            risks[i] = 1.0 - pi_surv
        return risks

    for s in landmarks:
        h = s + w_win

        # 1) 静态基线 Cox 条件预测
        H0_s_st = float(eval_step(t_ev_stat, H0_stat, s))
        H0_h_st = float(eval_step(t_ev_stat, H0_stat, h))
        lp_st = X_stat_val @ beta_stat
        r_stat = 1.0 - np.exp(-(H0_h_st - H0_s_st) * np.exp(lp_st))

        # 2) 朴素 LOCF 界标 Cox（训练集风险集 T_tr > s，行政删失于 s+w）
        ar_tr = T_tr > s
        T_lm_tr = np.minimum(T_tr[ar_tr], h) - s
        d_lm_tr = np.where(T_tr[ar_tr] <= h, d_tr[ar_tr], 0.0)
        locf_tr = np.array([y_tr[i][t_tr[i] <= s + 1e-12][-1] for i in np.where(ar_tr)[0]])
        X_locf_tr = np.column_stack([w_tr[ar_tr], locf_tr])
        b_locf, t_ev_locf, H0_locf = fit_cox_breslow(T_lm_tr, d_lm_tr, X_locf_tr)
        H0_w_locf = float(eval_step(t_ev_locf, H0_locf, w_win))

        locf_val = np.array([y_val[i][t_val[i] <= s + 1e-12][-1] for i in range(len(T_val))])
        r_locf = 1.0 - np.exp(-H0_w_locf * np.exp(np.column_stack([w_val, locf_val]) @ b_locf))

        # 3) 两阶段 LMM 界标 Cox（仅用截至 s 的观测算 BLUP 当前值与个体斜率）
        blup_val_tr, slope_tr = [], []
        for i in np.where(ar_tr)[0]:
            m_i = t_tr[i] <= s + 1e-12
            bh, _ = lmm_blup_subject(t_tr[i][m_i], y_tr[i][m_i], w_tr[i], beta_lmm, D_lmm, sig2_lmm)
            blup_val_tr.append((beta_lmm[0] + bh[0]) + (beta_lmm[1] + bh[1]) * s + beta_lmm[2] * w_tr[i])
            slope_tr.append(beta_lmm[1] + bh[1])
        X_blup_tr = np.column_stack([w_tr[ar_tr], blup_val_tr, slope_tr])
        b_blup, t_ev_blup, H0_blup = fit_cox_breslow(T_lm_tr, d_lm_tr, X_blup_tr)
        H0_w_blup = float(eval_step(t_ev_blup, H0_blup, w_win))

        blup_val_te, slope_te = np.zeros(len(T_val)), np.zeros(len(T_val))
        for i in range(len(T_val)):
            m_i = t_val[i] <= s + 1e-12
            bh, _ = lmm_blup_subject(t_val[i][m_i], y_val[i][m_i], w_val[i], beta_lmm, D_lmm, sig2_lmm)
            blup_val_te[i] = (beta_lmm[0] + bh[0]) + (beta_lmm[1] + bh[1]) * s + beta_lmm[2] * w_val[i]
            slope_te[i] = beta_lmm[1] + bh[1]
        r_blup = 1.0 - np.exp(-H0_w_blup * np.exp(np.column_stack([w_val, blup_val_te, slope_te]) @ b_blup))

        # 4) 联合模型动态预测
        r_jm = jm_predict_risk_at_s(t_val, y_val, w_val, T_val, s, w_win)

        # IPCW 评价
        for key, rpred in [("static", r_stat), ("locf", r_locf), ("blup", r_blup), ("jm", r_jm)]:
            auc_v, bs_v, bs_null_v, r_null_v, n_r, n_ev = ipcw_dynamic_auc_brier(T_val, d_val, rpred, s, w_win)
            res_auc[key].append(auc_v)
            res_bs[key].append(bs_v)
        res_bs["null"].append(bs_null_v)

        print(
            f"  s={s:.1f} 年 (风险集 n={n_r}, 2年事件 {n_ev}): "
            f"AUC 静态={res_auc['static'][-1]:.3f}, LOCF={res_auc['locf'][-1]:.3f}, "
            f"LMM界标={res_auc['blup'][-1]:.3f}, JM={res_auc['jm'][-1]:.3f} | "
            f"Brier 基准={bs_null_v:.4f}, 静态={res_bs['static'][-1]:.4f}, "
            f"LOCF={res_bs['locf'][-1]:.4f}, LMM界标={res_bs['blup'][-1]:.4f}, JM={res_bs['jm'][-1]:.4f}"
        )

        if abs(s - 3.5) < 1e-6:
            calib_store = {
                "at_risk": T_val > s,
                "T_r": T_val[T_val > s],
                "d_r": d_val[T_val > s],
                "r_stat": r_stat[T_val > s],
                "r_locf": r_locf[T_val > s],
                "r_jm": r_jm[T_val > s],
                "s": s,
                "w": w_win,
            }

    # -------------------------------------------------------------------------
    # 在 s = 3.5 年计算动态校准五等分组（KM 观测风险 + 95% CI）与 O/E、ICI
    # -------------------------------------------------------------------------
    def dynamic_calib_groups(T_r, d_r, r_pred, s_lm, w_h, n_bins=5):
        h = s_lm + w_h
        # 总体 KM 观测风险
        t_all_k, S_all_k = km_estimator(T_r, d_r)
        obs_all = 1.0 - float(eval_km(t_all_k, S_all_k, np.array([h]))[0])
        oe = obs_all / float(np.mean(r_pred))

        qs = np.quantile(r_pred, np.linspace(0, 1, n_bins + 1))
        qs[0] -= 1e-9
        qs[-1] += 1e-9
        px, py, se_y = [], [], []
        for k in range(n_bins):
            m = (r_pred > qs[k]) & (r_pred <= qs[k + 1])
            tk, Sk = km_estimator(T_r[m], d_r[m])
            S_h = float(eval_km(tk, Sk, np.array([h]))[0])
            # Greenwood 标准误
            ord_m = np.argsort(T_r[m])
            Tm, dm = T_r[m][ord_m], d_r[m][ord_m]
            ut, fi = np.unique(Tm, return_index=True)
            nr = len(Tm) - fi
            dc = np.add.reduceat(dm, fi)
            mask_h = ut <= h
            gw = float(np.sum(dc[mask_h] / np.maximum(nr[mask_h] * (nr[mask_h] - dc[mask_h]), 1.0)))
            se_h = S_h * np.sqrt(gw)
            px.append(float(np.mean(r_pred[m])))
            py.append(1.0 - S_h)
            se_y.append(se_h)
        ici_grp = float(np.mean(np.abs(np.array(py) - np.array(px))))
        return np.array(px), np.array(py), np.array(se_y), oe, ici_grp

    px_st, py_st, se_st, oe_st, ici_st = dynamic_calib_groups(calib_store["T_r"], calib_store["d_r"], calib_store["r_stat"], 3.5, 2.0)
    px_jm, py_jm, se_jm, oe_jm, ici_jm = dynamic_calib_groups(calib_store["T_r"], calib_store["d_r"], calib_store["r_jm"], 3.5, 2.0)
    px_lc, py_lc, se_lc, oe_lc, ici_lc = dynamic_calib_groups(calib_store["T_r"], calib_store["d_r"], calib_store["r_locf"], 3.5, 2.0)
    print(
        f"[N29-dynamic-eval] s=3.5 年 2年窗动态校准："
        f"静态基线 O/E={oe_st:.2f} (五分位均绝对差 {ici_st:.3f})；"
        f"LOCF 界标 O/E={oe_lc:.2f} (五分位均绝对差 {ici_lc:.3f})；"
        f"联合模型 O/E={oe_jm:.2f} (五分位均绝对差 {ici_jm:.3f})"
    )

    # 绘图：3 面板
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.95), gridspec_kw={"width_ratios": [1.05, 1.05, 1.0]})

    # Panel A: IPCW AUC(s, 2)
    ax = axes[0]
    ax.plot(landmarks, res_auc["jm"], color=sp.FOCAL, marker="o", ms=4.5, lw=1.7, label="联合模型（JM）")
    ax.plot(landmarks, res_auc["blup"], color=sp.GREEN, marker="s", ms=4.2, lw=1.5, ls="-.", label="LMM 两阶段界标")
    ax.plot(landmarks, res_auc["locf"], color=sp.CONTRAST, marker="^", ms=4.2, lw=1.45, ls="--", label="LOCF 界标")
    ax.plot(landmarks, res_auc["static"], color=sp.CONTEXT, marker="D", ms=3.8, lw=1.25, ls=":", label="静态基线 Cox")
    ax.set_xticks(landmarks)
    ax.set_ylim(0.63, 0.87)
    ax.set_xlabel("界标时刻 $s$（年）")
    ax.set_ylabel(r"时间依赖 $\mathrm{AUC}(s, 2)$")
    ax.set_title("A. 动态区分度（IPCW AUC）", loc="left")

    # Panel B: IPCW Brier(s, 2)
    ax = axes[1]
    ax.plot(landmarks, res_bs["null"], color=sp.LIGHT, lw=1.3, ls="-", label="Kaplan–Meier 零模型")
    ax.plot(landmarks, res_bs["static"], color=sp.CONTEXT, marker="D", ms=3.8, lw=1.25, ls=":")
    ax.plot(landmarks, res_bs["locf"], color=sp.CONTRAST, marker="^", ms=4.2, lw=1.45, ls="--")
    ax.plot(landmarks, res_bs["blup"], color=sp.GREEN, marker="s", ms=4.2, lw=1.5, ls="-.")
    ax.plot(landmarks, res_bs["jm"], color=sp.FOCAL, marker="o", ms=4.5, lw=1.7)
    ax.set_xticks(landmarks)
    ax.set_ylim(0.135, 0.252)
    ax.set_xlabel("界标时刻 $s$（年）")
    ax.set_ylabel(r"时间依赖 Brier 分数 $\mathrm{BS}(s, 2)$")
    ax.set_title("B. 动态预测误差（越低越好）", loc="left")

    # Panel C: s=3.5 年动态校准图
    ax = axes[2]
    max_p = max(float(np.max(px_jm)), float(np.max(py_jm)), float(np.max(py_st))) + 0.08
    max_p = min(0.95, max(0.75, max_p))
    ax.plot([0, max_p], [0, max_p], color=sp.CONTEXT, ls="--", lw=0.9, label="理想校准线")
    ax.errorbar(px_st, py_st, yerr=1.96 * se_st, fmt="D:", color=sp.CONTEXT, ms=3.8, lw=1.1, capsize=2.0, label="静态基线 Cox")
    ax.errorbar(px_lc + 0.008, py_lc, yerr=1.96 * se_lc, fmt="^--", color=sp.CONTRAST, ms=4.0, lw=1.2, capsize=2.0, label="LOCF 界标")
    ax.errorbar(px_jm, py_jm, yerr=1.96 * se_jm, fmt="o-", color=sp.FOCAL, ms=4.4, lw=1.55, capsize=2.0, label="联合模型（JM）")
    ax.set_xlim(0.0, max_p)
    ax.set_ylim(0.0, max_p)
    ax.set_xlabel("预测 2 年风险")
    ax.set_ylabel("观测 2 年风险（KM, 95% CI）")
    ax.set_title("C. 动态校准（$s = 3.5$ 年）", loc="left")
    ax.text(
        0.04, 0.95,
        f"JM: O/E={oe_jm:.2f}, 均差 {ici_jm:.3f}\n静态: O/E={oe_st:.2f}, 均差 {ici_st:.3f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.0, color=sp.INK,
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=2.0),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    # 补上零模型图例
    h_null, l_null = axes[1].get_legend_handles_labels()
    fig.legend(
        handles + h_null, labels + l_null,
        loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=5, fontsize=6.5, frameon=False,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=1.0)
    sp.save(fig, OUT / "N29-dynamic-eval")
    print(f"[N29-dynamic-eval] 完成，耗时 {time.time()-t0_clock:.1f}s")


if __name__ == "__main__":
    t_start = time.time()
    fig_dynamic_curve()
    fig_locf_vs_lmm()
    fig_functional_forms()
    fig_dynamic_eval()
    print(f"\n全部 4 张图已生成至 {OUT.resolve()}，总耗时 {time.time() - t_start:.1f}s。")
