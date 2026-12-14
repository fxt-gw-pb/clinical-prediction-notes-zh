"""S15a 第 15 章（15.1–15.2.14 节）补充图。
在卷目录（3_评价验证与更新/）下运行：python3 code/supfig_S15a.py
可通过环境变量 SUPFIG_OUT 指定输出目录（默认 figures/sup）。
图中引用的数字在运行时打印，图注以打印结果为准。

S15a-brier-surv     生存结局的时间依赖 Brier 分数曲线与 Kaplan-Meier 基准对比（模拟；15.1.4 节）
S15a-brier-decomp   Brier 分数的不确定性、区分增益与校准损失分解（模拟；15.1.5 节）
S15a-incidence-dep  相同 c 统计量下各性能指标随结局发生率的变化（解析积分；15.2.5 节）
S15a-predictiveness 加入常见与罕见标志物前后的预测度曲线对比（模拟；15.2.14 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import brentq, minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 工具函数：生存分析（Kaplan-Meier、Breslow Cox PH、IPCW Brier、Harrell c）
# ---------------------------------------------------------------------------

def km_estimator(time, event):
    """返回事件时刻数组及对应的 Kaplan-Meier 生存概率（右连续阶梯函数）。"""
    order = np.argsort(time)
    t = np.asarray(time, dtype=float)[order]
    e = np.asarray(event, dtype=int)[order]
    uniq = np.unique(t[e == 1])
    surv = np.ones(len(uniq))
    s = 1.0
    for k, u in enumerate(uniq):
        at_risk = np.sum(t >= u)
        d = np.sum((t == u) & (e == 1))
        s *= (1.0 - d / at_risk)
        surv[k] = s
    return uniq, surv


def eval_step(times, values, query, left=False):
    """在阶梯函数 (times, values) 上求值（t < times[0] 时取 1.0）。
    left=True 返回左极限 S(t-)，用于 IPCW 中的 G(T_i-)。
    """
    side = "left" if left else "right"
    idx = np.searchsorted(times, query, side=side) - 1
    out = np.ones_like(query, dtype=float)
    mask = idx >= 0
    out[mask] = values[idx[mask]]
    return out


def fit_cox_breslow(time, event, X):
    """用 Breslow 偏似然拟合 Cox 比例危险率模型，返回 beta 与基线累积危险率阶梯函数。"""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    X = np.asarray(X, dtype=float)
    order = np.argsort(t)
    t, e, X = t[order], e[order], X[order]
    p = X.shape[1]

    def neg_loglik_and_grad(beta):
        eta = np.clip(X @ beta, -30.0, 30.0)
        w = np.exp(eta)
        cum_w = np.cumsum(w[::-1])[::-1]
        cum_wx = np.cumsum((w[:, None] * X)[::-1], axis=0)[::-1]
        first_idx = np.searchsorted(t, t, side="left")
        ev_mask = e == 1
        r_idx = first_idx[ev_mask]
        denom = cum_w[r_idx]
        ll = np.sum(eta[ev_mask] - np.log(denom))
        grad = np.sum(X[ev_mask] - cum_wx[r_idx] / denom[:, None], axis=0)
        return -ll, -grad

    res = minimize(neg_loglik_and_grad, np.zeros(p), jac=True, method="BFGS")
    beta = res.x
    w = np.exp(np.clip(X @ beta, -30.0, 30.0))
    cum_w = np.cumsum(w[::-1])[::-1]
    uniq = np.unique(t[e == 1])
    h0 = np.zeros(len(uniq))
    for k, u in enumerate(uniq):
        d = np.sum((t == u) & (e == 1))
        idx = np.searchsorted(t, u, side="left")
        h0[k] = d / cum_w[idx]
    H0 = np.cumsum(h0)
    return beta, uniq, H0


def predict_cox_surv(beta, uniq, H0, X, t_grid):
    """预测每个个体在 t_grid 各时点的生存概率矩阵 (n, len(t_grid))。"""
    idx = np.searchsorted(uniq, t_grid, side="right") - 1
    H0_grid = np.where(idx >= 0, H0[np.maximum(idx, 0)], 0.0)
    hr = np.exp(np.clip(X @ beta, -30.0, 30.0))
    return np.exp(-np.outer(hr, H0_grid))


def ipcw_brier(time, event, surv_mat, t_grid):
    """Graf (1999) 逆概率删失加权（IPCW）时间依赖 Brier 分数。"""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    c_times, c_surv = km_estimator(t, 1 - e)
    g_tminus = np.maximum(eval_step(c_times, c_surv, t, left=True), 1e-6)
    g_grid = np.maximum(eval_step(c_times, c_surv, t_grid, left=False), 1e-6)
    bs = np.zeros(len(t_grid))
    for j, tj in enumerate(t_grid):
        s_hat = surv_mat[:, j]
        case1 = (t <= tj) & (e == 1)
        case2 = t > tj
        w1 = np.where(case1, 1.0 / g_tminus, 0.0)
        w2 = np.where(case2, 1.0 / g_grid[j], 0.0)
        bs[j] = np.mean(w1 * (0.0 - s_hat) ** 2 + w2 * (1.0 - s_hat) ** 2)
    return bs


def harrell_c(time, event, risk_score):
    """计算右删失生存数据的 Harrell c 统计量。"""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    r = np.asarray(risk_score, dtype=float)
    order = np.argsort(t)
    t, e, r = t[order], e[order], r[order]
    n = len(t)
    concordant = 0.0
    comparable = 0.0
    for i in range(n):
        if e[i] == 0:
            continue
        j_start = np.searchsorted(t, t[i], side="right")
        if j_start >= n:
            continue
        diff = r[i] - r[j_start:]
        comparable += len(diff)
        concordant += np.sum(diff > 0) + 0.5 * np.sum(diff == 0)
    return concordant / comparable


# ---------------------------------------------------------------------------
# 图 1：S15a-brier-surv（15.1.4 节）
# ---------------------------------------------------------------------------

def fig_brier_surv(seed=1501):
    rng = np.random.default_rng(seed)
    p_true, p_noise = 5, 35
    p_tot = p_true + p_noise
    beta_true = np.zeros(p_tot)
    beta_true[:p_true] = [0.60, -0.55, 0.45, -0.40, 0.35]
    gamma, lam = 1.25, 0.115

    def sim_surv(n):
        X = rng.normal(0.0, 1.0, size=(n, p_tot))
        eta = X @ beta_true
        u = rng.uniform(1e-12, 1.0, size=n)
        t_ev = ((-np.log(u)) / np.exp(eta)) ** (1.0 / gamma) / lam
        t_cens = rng.uniform(1.5, 10.5, size=n)
        t_obs = np.minimum(t_ev, t_cens)
        ev = (t_ev <= t_cens).astype(int)
        admin = t_obs > 5.5
        t_obs[admin] = 5.5
        ev[admin] = 0
        return X, t_obs, ev

    X_dev, t_dev, e_dev = sim_surv(240)
    X_val, t_val, e_val = sim_surv(4000)

    # 1. 无协变量 KM 基准（开发集拟合）
    km_t, km_s = km_estimator(t_dev, e_dev)
    t_grid = np.linspace(0.0, 5.0, 101)
    s_km_curve = eval_step(km_t, km_s, t_grid, left=False)
    S_km = np.tile(s_km_curve, (len(t_val), 1))

    # 2. 预设定 5 因子 Cox 模型
    b5, u5, H5 = fit_cox_breslow(t_dev, e_dev, X_dev[:, :p_true])
    S_5 = predict_cox_surv(b5, u5, H5, X_val[:, :p_true], t_grid)

    # 3. 含 35 个噪声因子的过拟合 Cox 模型（全部 40 变量未收缩）
    b40, u40, H40 = fit_cox_breslow(t_dev, e_dev, X_dev)
    S_40 = predict_cox_surv(b40, u40, H40, X_val, t_grid)

    bs_km = ipcw_brier(t_val, e_val, S_km, t_grid)
    bs_5 = ipcw_brier(t_val, e_val, S_5, t_grid)
    bs_40 = ipcw_brier(t_val, e_val, S_40, t_grid)

    ibs_km = np.trapezoid(bs_km, t_grid) / 5.0
    ibs_5 = np.trapezoid(bs_5, t_grid) / 5.0
    ibs_40 = np.trapezoid(bs_40, t_grid) / 5.0

    c_5 = harrell_c(t_val, e_val, X_val[:, :p_true] @ b5)
    c_40 = harrell_c(t_val, e_val, X_val @ b40)

    idx_1, idx_2, idx_5 = 20, 40, 100
    sb5_1 = 1.0 - bs_5[idx_1] / bs_km[idx_1]
    sb5_2 = 1.0 - bs_5[idx_2] / bs_km[idx_2]
    sb5_5 = 1.0 - bs_5[idx_5] / bs_km[idx_5]
    sb40_1 = 1.0 - bs_40[idx_1] / bs_km[idx_1]
    sb40_2 = 1.0 - bs_40[idx_2] / bs_km[idx_2]
    sb40_5 = 1.0 - bs_40[idx_5] / bs_km[idx_5]
    dev_ev = int(e_dev.sum())
    val_ev5 = int(((t_val <= 5.0) & (e_val == 1)).sum())
    val_cens5 = int(((t_val <= 5.0) & (e_val == 0)).sum())
    vt, vs = km_estimator(t_val, e_val)
    cum_inc5 = 1.0 - float(eval_step(vt, vs, np.array([5.0]))[0])

    print(
        f"[S15a-brier-surv] 开发集 n={len(t_dev)}（事件 {dev_ev}）；验证集 n={len(t_val)}"
        f"（5 年内事件 {val_ev5}、删失 {val_cens5}，KM 5 年累计发生率 {cum_inc5:.1%}）；"
        f"Harrell c：5 因子 {c_5:.3f}，40 因子过拟合 {c_40:.3f}；"
        f"1/2/5 年 Brier：KM {bs_km[idx_1]:.3f}/{bs_km[idx_2]:.3f}/{bs_km[idx_5]:.3f}，"
        f"5 因子 {bs_5[idx_1]:.3f}/{bs_5[idx_2]:.3f}/{bs_5[idx_5]:.3f}（尺度化 {sb5_1:.1%}/{sb5_2:.1%}/{sb5_5:.1%}），"
        f"40 因子 {bs_40[idx_1]:.3f}/{bs_40[idx_2]:.3f}/{bs_40[idx_5]:.3f}（尺度化 {sb40_1:.1%}/{sb40_2:.1%}/{sb40_5:.1%}）；"
        f"0-5 年积分 Brier：KM {ibs_km:.3f}，5 因子 {ibs_5:.3f}，40 因子 {ibs_40:.3f}"
    )

    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    ax.plot(t_grid, bs_km, color=sp.INK2, ls="--", lw=1.4, label="Kaplan-Meier 基准（无预测因子）")
    ax.plot(t_grid, bs_40, color=sp.CONTRAST, ls="-.", lw=1.6,
            label=f"过拟合 Cox 模型（5 真 + 35 噪声，c = {c_40:.2f}）")
    ax.plot(t_grid, bs_5, color=sp.FOCAL, ls="-", lw=1.8,
            label=f"预设定 Cox 模型（5 个真预测因子，c = {c_5:.2f}）")
    ax.fill_between(t_grid, bs_5, bs_km, color=sp.FOCAL, alpha=0.10, zorder=1)

    for idx, yr, dy in ((idx_1, 1, -0.020), (idx_2, 2, -0.022), (idx_5, 5, -0.024)):
        ax.plot(yr, bs_5[idx], "o", color=sp.FOCAL, ms=4, zorder=4)
        ax.plot(yr, bs_km[idx], "o", color=sp.INK2, ms=3.2, zorder=4)
        sb = 1.0 - bs_5[idx] / bs_km[idx]
        ha = "right" if yr == 5 else "center"
        x_txt = yr - 0.05 if yr == 5 else yr + 0.06
        ax.text(x_txt, bs_5[idx] + dy, f"尺度化 {sb:.1%}", color=sp.FOCAL, fontsize=7.0,
                ha=ha, va="top", bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))

    # 在右侧上方空白处标出“相对基准的误差缩减”，避免压到橙线或蓝线
    idx_arr = 80  # t = 4.0 年
    ax.annotate(
        "",
        xy=(4.0, bs_5[idx_arr]),
        xytext=(4.0, bs_km[idx_arr]),
        arrowprops=dict(arrowstyle="<->", color=sp.FOCAL, lw=0.95),
    )
    ax.annotate(
        "相对基准的误差缩减",
        xy=(4.0, 0.5 * (bs_5[idx_arr] + bs_km[idx_arr]) + 0.012),
        xytext=(3.85, bs_km[idx_arr] + 0.036),
        fontsize=7.0,
        color=sp.FOCAL,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.75, connectionstyle="arc3,rad=-0.12"),
    )

    ymax = max(bs_km.max(), bs_40.max()) * 1.24
    ax.set_xlim(0, 5.15)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("随访时间（年）")
    ax.set_ylabel("时间依赖 Brier 分数（IPCW 估计）")
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.legend(loc="upper left", fontsize=7.1)
    ax.set_title("外部验证集的时间依赖 Brier 分数曲线（n = 4000）", loc="left")
    fig.tight_layout()
    sp.save(fig, OUT / "S15a-brier-surv")


# ---------------------------------------------------------------------------
# 图 2：S15a-brier-decomp（15.1.5 节）
# ---------------------------------------------------------------------------

def murphy_decompose(y, p, n_bins=20):
    """用 K 个等频分箱近似 Murphy 分解：Brier ≈ UNC - RES + REL。"""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    ybar = y.mean()
    unc = ybar * (1.0 - ybar)
    brier_exact = np.mean((y - p) ** 2)
    q = pd.qcut(p, n_bins, duplicates="drop")
    df = pd.DataFrame({"y": y, "p": p, "q": q})
    g = df.groupby("q", observed=True).agg(n=("y", "size"), yk=("y", "mean"), pk=("p", "mean"))
    w = g["n"].values / len(y)
    res = float(np.sum(w * (g["yk"].values - ybar) ** 2))
    rel = float(np.sum(w * (g["pk"].values - g["yk"].values) ** 2))
    brier_bin = unc - res + rel
    brier_scaled = 1.0 - brier_exact / unc
    return {
        "unc": unc,
        "res": res,
        "rel": rel,
        "brier": brier_exact,
        "brier_bin": brier_bin,
        "brier_scaled": brier_scaled,
        "c": roc_auc_score(y, p),
    }


def fig_brier_decomp(seed=1502):
    rng = np.random.default_rng(seed)
    n = 20000
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    lin = 1.05 * x1 + 0.85 * x2
    a0 = brentq(lambda a: np.mean(expit(a + lin)) - 0.30, -5.0, 5.0)
    eta_true = a0 + lin
    p_true = expit(eta_true)
    y = rng.binomial(1, p_true)

    # 四个模型（前三个 c 统计量严格相等）
    p_good = p_true
    eta_over_raw = 1.85 * (eta_true - eta_true.mean())
    a3 = brentq(lambda a: np.mean(expit(a + eta_over_raw)) - y.mean(), -5.0, 5.0)
    p_over = expit(a3 + eta_over_raw)
    p_shift = expit(eta_true + 1.25)  # 严重截距高估：校准损失超过区分增益，Brier 差于基准
    m_weak = sm.Logit(y, sm.add_constant(x2)).fit(disp=0)
    p_weak = m_weak.predict(sm.add_constant(x2))

    specs = [
        ("校准良好，高区分度", p_good),
        ("斜率过拟合（预测过于极端）", p_over),
        ("整体校准偏移（截距高估）", p_shift),
        ("校准良好，低区分度", p_weak),
    ]
    rows = []
    for name, p in specs:
        d = murphy_decompose(y, p, n_bins=20)
        d["name"] = name
        rows.append(d)

    unc = rows[0]["unc"]
    max_diff = max(abs(r["brier"] - r["brier_bin"]) for r in rows)
    parts = [
        f"{r['name']}：Brier={r['brier']:.3f}（尺度化 {r['brier_scaled']:.1%}），"
        f"c={r['c']:.3f}，RES={r['res']:.3f}，REL={r['rel']:.3f}"
        for r in rows
    ]
    print(
        f"[S15a-brier-decomp] n={n}，事件率 {y.mean():.3f}，UNC={unc:.3f}（分箱分解最大余项 {max_diff:.4f}）；"
        + "；".join(parts)
    )

    fig, ax = plt.subplots(figsize=(6.6, 3.55))
    y_pos = np.arange(len(rows))[::-1]
    h = 0.25

    # 竖直参考虚线止于顶部文字下方，绝不压字
    ax.plot([unc, unc], [-0.55, len(rows) - 0.52], color=sp.INK2, ls="--", lw=1.0, zorder=1)
    ax.text(unc, len(rows) - 0.45, f"固有不确定性\nUNC = {unc:.3f}",
            ha="center", va="bottom", fontsize=7.2, color=sp.INK2)

    for idx, r in enumerate(rows):
        yc = y_pos[idx]
        pot = unc - r["res"]
        ax.barh(yc + h * 0.56, r["res"], left=pot, height=h,
                color=sp.GREEN, alpha=0.85, zorder=2,
                label="减去区分增益（RES，越长越好）" if idx == 0 else None)
        ax.barh(yc - h * 0.56, r["rel"], left=pot, height=h,
                color=sp.CONTRAST, alpha=0.88, zorder=2,
                label="加上校准损失（REL，越短越好）" if idx == 0 else None)
        ax.plot([pot, pot], [yc - h * 1.06, yc + h * 1.06], color=sp.INK2, lw=0.7, zorder=3)
        ax.scatter([r["brier"]], [yc], marker="D", s=34, color=sp.FOCAL, zorder=5,
                   label="最终 Brier 分数" if idx == 0 else None)

        sb_str = f"{r['brier_scaled']:.1%}" if r["brier_scaled"] >= 0 else f"-{abs(r['brier_scaled']):.1%}"
        ax.text(
            0.246, yc,
            f"Brier = {r['brier']:.3f}（尺度化 {sb_str}）\n"
            f"c = {r['c']:.3f}，RES = {r['res']:.3f}，REL = {r['rel']:.3f}",
            va="center", ha="left", fontsize=7.0, color=sp.INK,
        )

    ax.set_yticks(y_pos, [r["name"] for r in rows])
    ax.set_xlim(0.140, 0.365)
    ax.set_ylim(-0.6, len(rows) + 0.18)
    ax.set_xticks([0.15, 0.18, 0.21, 0.24])
    ax.set_xlabel("Brier 分数及其构成分量（Brier = UNC - RES + REL）")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.05, -0.34), ncol=3, fontsize=7.1)
    ax.set_title("相同验证集（事件率 30%）上四个模型的 Brier 分数分解", loc="left", pad=8)
    fig.tight_layout()
    sp.save(fig, OUT / "S15a-brier-decomp")


# ---------------------------------------------------------------------------
# 图 3：S15a-incidence-dep（15.2.5 节）
# ---------------------------------------------------------------------------

def solve_calibrated_model(target_pi, target_c, gh_x, gh_w):
    """在 L ~ N(mu, sigma^2)、P(Y=1|L)=expit(L) 下求唯一 (mu, sigma)，
    使总体事件率 = target_pi 且 c 统计量 = target_c。返回各项指标的精确积分值。
    """
    norm_w = gh_w / np.sqrt(np.pi)

    def mu_given_sigma(sigma):
        def f(mu):
            p = expit(mu + np.sqrt(2.0) * sigma * gh_x)
            return float(np.sum(norm_w * p) - target_pi)
        return brentq(f, -50.0, 50.0)

    def c_given_sigma(sigma):
        mu = mu_given_sigma(sigma)
        l_pts = mu + np.sqrt(2.0) * sigma * gh_x
        p = expit(l_pts)
        w1 = norm_w * p
        w1 /= np.sum(w1)
        w0 = norm_w * (1.0 - p)
        w0 /= np.sum(w0)
        cum_w0_strict = np.concatenate(([0.0], np.cumsum(w0)[:-1]))
        return float(np.sum(w1 * (cum_w0_strict + 0.5 * w0)))

    sigma = brentq(lambda s: c_given_sigma(s) - target_c, 0.05, 5.0)
    mu = mu_given_sigma(sigma)
    l_pts = mu + np.sqrt(2.0) * sigma * gh_x
    p = expit(l_pts)
    pi = float(np.sum(norm_w * p))
    brier_max = pi * (1.0 - pi)
    brier = float(np.sum(norm_w * p * (1.0 - p)))
    brier_scaled = 1.0 - brier / brier_max
    ep1 = float(np.sum(norm_w * p * p) / pi)
    ep0 = float(np.sum(norm_w * p * (1.0 - p)) / (1.0 - pi))
    yates = ep1 - ep0
    eps = 1e-15
    ll0 = pi * np.log(pi) + (1.0 - pi) * np.log(1.0 - pi)
    ll1 = float(np.sum(norm_w * (p * np.log(np.clip(p, eps, 1.0)) + (1.0 - p) * np.log(np.clip(1.0 - p, eps, 1.0)))))
    r2_nag = (1.0 - np.exp(2.0 * (ll0 - ll1))) / (1.0 - np.exp(2.0 * ll0))
    c_val = c_given_sigma(sigma)
    return dict(pi=pi, c=c_val, brier=brier, brier_max=brier_max,
                brier_scaled=brier_scaled, yates=yates, r2_nag=r2_nag)


def fig_incidence_dep():
    gh_x, gh_w = np.polynomial.hermite.hermgauss(80)
    pis = np.linspace(0.02, 0.50, 49)
    res = pd.DataFrame([solve_calibrated_model(pi, 0.80, gh_x, gh_w) for pi in pis])
    assert np.max(np.abs(res["brier_scaled"] - res["yates"])) < 1e-10

    def at(pi_val):
        return res.iloc[int(np.argmin(np.abs(res["pi"] - pi_val)))]

    r05, r10, r28, r45, r50 = at(0.05), at(0.10), at(0.28), at(0.45), at(0.50)
    print(
        f"[S15a-incidence-dep] 固定完美校准 c=0.800："
        f"发生率 5%/10%/28%/45%/50% 时，"
        f"Brier_max={r05.brier_max:.3f}/{r10.brier_max:.3f}/{r28.brier_max:.3f}/{r45.brier_max:.3f}/{r50.brier_max:.3f}，"
        f"原始 Brier={r05.brier:.3f}/{r10.brier:.3f}/{r28.brier:.3f}/{r45.brier:.3f}/{r50.brier:.3f}，"
        f"Nagelkerke R2={r05.r2_nag:.1%}/{r10.r2_nag:.1%}/{r28.r2_nag:.1%}/{r45.r2_nag:.1%}/{r50.r2_nag:.1%}，"
        f"Yates 斜率（=尺度化 Brier）={r05.yates:.3f}/{r10.yates:.3f}/{r28.yates:.3f}/{r45.yates:.3f}/{r50.yates:.3f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.95))
    x_pct = res["pi"] * 100.0

    # 左面板：原始 Brier 与 Brier_max
    ax = axes[0]
    ax.plot(x_pct, res["brier_max"], color=sp.INK2, ls="--", lw=1.4, label=r"无信息基准 $\mathrm{Brier}_{\max}$")
    ax.plot(x_pct, res["brier"], color=sp.FOCAL, lw=1.8, label="完美校准模型（c = 0.80）")
    ax.fill_between(x_pct, res["brier"], res["brier_max"], color=sp.FOCAL, alpha=0.10)
    for row, dx, dy, ha in ((r10, 2.0, -0.025, "left"), (r50, -2.0, -0.028, "right")):
        ax.plot(row.pi * 100, row.brier, "o", color=sp.FOCAL, ms=4)
        ax.text(row.pi * 100 + dx, row.brier + dy, f"{row.brier:.3f}",
                fontsize=7.2, color=sp.FOCAL, ha=ha)
    ax.set_xlim(0, 52)
    ax.set_ylim(0, 0.28)
    ax.set_xlabel("结局发生率（%）")
    ax.set_ylabel("Brier 分数")
    ax.legend(loc="upper left", fontsize=7.0)
    ax.set_title("原始 Brier 随发生率同步抬升", loc="left")

    # 右面板：c 统计量、Nagelkerke R^2、Yates 斜率（=尺度化 Brier）
    ax = axes[1]
    ax.plot(x_pct, res["c"], color=sp.INK2, ls="--", lw=1.4, label="c 统计量（恒为 0.80）")
    ax.plot(x_pct, res["r2_nag"], color=sp.FOCAL, lw=1.8, label=r"Nagelkerke $R^2$")
    ax.plot(x_pct, res["yates"], color=sp.CONTRAST, lw=1.8, label="Yates 区分斜率（= 尺度化 Brier）")
    for col, colr, row, dy in (
        ("r2_nag", sp.FOCAL, r05, 0.048),
        ("r2_nag", sp.FOCAL, r50, 0.048),
        ("yates", sp.CONTRAST, r05, -0.075),
        ("yates", sp.CONTRAST, r50, -0.075),
    ):
        val = row[col]
        ha = "left" if row.pi < 0.1 else "right"
        dx = 0.8 if row.pi < 0.1 else -0.8
        ax.plot(row.pi * 100, val, "o", color=colr, ms=3.8)
        ax.text(row.pi * 100 + dx, val + dy, f"{val:.3f}", fontsize=7.1, color=colr, ha=ha)

    ax.set_xlim(0, 52)
    ax.set_ylim(0, 0.96)
    ax.set_xlabel("结局发生率（%）")
    ax.set_ylabel("指标取值")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.61), fontsize=6.9)
    ax.set_title(r"c 恒定，但 $R^2$ 与区分斜率依赖发生率", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S15a-incidence-dep")


# ---------------------------------------------------------------------------
# 图 4：S15a-predictiveness（15.2.14 节）
# ---------------------------------------------------------------------------

def sim_marker_scenario(rng, n, prev_m, beta_m, target_inc=0.25, beta0=0.84):
    """生成基础预测因子 x0 与独立二分类标志物 m，拟合基础模型与扩展模型并计算指标。"""
    x0 = rng.normal(0.0, 1.0, size=n)
    m = rng.binomial(1, prev_m, size=n)
    lin = beta0 * x0 + beta_m * m
    a0 = brentq(lambda a: np.mean(expit(a + lin)) - target_inc, -10.0, 10.0)
    y = rng.binomial(1, expit(a0 + lin))

    fit0 = sm.Logit(y, sm.add_constant(x0)).fit(disp=0)
    fit1 = sm.Logit(y, sm.add_constant(np.column_stack([x0, m]))).fit(disp=0)
    p0 = fit0.predict(sm.add_constant(x0))
    p1 = fit1.predict(sm.add_constant(np.column_stack([x0, m])))

    c0 = roc_auc_score(y, p0)
    c1 = roc_auc_score(y, p1)
    yates0 = p0[y == 1].mean() - p0[y == 0].mean()
    yates1 = p1[y == 1].mean() - p1[y == 0].mean()

    ev = y == 1
    nev = y == 0
    nri_ev = np.mean(p1[ev] > p0[ev]) - np.mean(p1[ev] < p0[ev])
    nri_nev = np.mean(p1[nev] < p0[nev]) - np.mean(p1[nev] > p0[nev])
    return dict(y=y, p0=p0, p1=p1, c0=c0, c1=c1, dc=c1 - c0,
                yates0=yates0, yates1=yates1, nri_ev=nri_ev, nri_nev=nri_nev,
                nri_tot=nri_ev + nri_nev, inc=y.mean())


def fig_predictiveness(seed=1504):
    rng = np.random.default_rng(seed)
    n = 60000
    # 设定基础模型 AUC ≈ 0.70、总体事件率 25%；常见标志物阳性率 50% (OR = 4.0)
    # 罕见强标志物阳性率 8%，求解精确匹配相同 ΔAUC 的 OR，直观对比两种预测度曲线形态
    common = sim_marker_scenario(rng, n, prev_m=0.50, beta_m=np.log(4.0), target_inc=0.25, beta0=0.88)
    target_dc = common["dc"]

    def dc_diff(bm):
        r = sim_marker_scenario(np.random.default_rng(seed + 1), n, prev_m=0.08,
                                beta_m=bm, target_inc=0.25, beta0=0.88)
        return r["dc"] - target_dc

    bm_rare = brentq(dc_diff, np.log(4.0), np.log(30.0), xtol=1e-3)
    rare = sim_marker_scenario(np.random.default_rng(seed + 1), n, prev_m=0.08,
                               beta_m=bm_rare, target_inc=0.25, beta0=0.88)
    or_rare = float(np.exp(bm_rare))

    pt_lo, pt_hi = 0.15, 0.50
    q_grid = np.linspace(0.0, 1.0, 401)

    for r in (common, rare):
        r["lo0"] = float(np.mean(r["p0"] < pt_lo))
        r["lo1"] = float(np.mean(r["p1"] < pt_lo))
        r["hi0"] = float(np.mean(r["p0"] >= pt_hi))
        r["hi1"] = float(np.mean(r["p1"] >= pt_hi))

    print(
        f"[S15a-predictiveness] n={n}，总体事件率 {common['inc']:.1%}；"
        f"常见标志物（阳性率 50%，OR=4.0）：c {common['c0']:.3f}->{common['c1']:.3f}（+{common['dc']:.3f}），"
        f"Yates {common['yates0']:.3f}->{common['yates1']:.3f}，"
        f"事件组 NRI={common['nri_ev']:+.2f}，非事件组 NRI={common['nri_nev']:+.2f}，总 NRI={common['nri_tot']:+.2f}，"
        f"低危(<15%) {common['lo0']:.1%}->{common['lo1']:.1%}，高危(>=50%) {common['hi0']:.1%}->{common['hi1']:.1%}；"
        f"罕见标志物（阳性率 8%，OR={or_rare:.1f}）：c {rare['c0']:.3f}->{rare['c1']:.3f}（+{rare['dc']:.3f}），"
        f"Yates {rare['yates0']:.3f}->{rare['yates1']:.3f}，"
        f"事件组 NRI={rare['nri_ev']:+.2f}，非事件组 NRI={rare['nri_nev']:+.2f}，总 NRI={rare['nri_tot']:+.2f}，"
        f"低危(<15%) {rare['lo0']:.1%}->{rare['lo1']:.1%}，高危(>=50%) {rare['hi0']:.1%}->{rare['hi1']:.1%}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True)
    panels = [
        (axes[0], common, sp.FOCAL, "常见标志物（阳性率 50%，OR = 4.0）", "加入常见标志物"),
        (axes[1], rare, sp.CONTRAST, f"罕见强标志物（阳性率 8%，OR = {or_rare:.1f}）", "加入罕见标志物"),
    ]

    for idx_p, (ax, r, colr, title, lab1) in enumerate(panels):
        y0 = np.quantile(r["p0"], q_grid) * 100.0
        y1 = np.quantile(r["p1"], q_grid) * 100.0
        ax.axhline(r["inc"] * 100.0, color=sp.LIGHT, ls=":", lw=1.0, zorder=1)
        ax.axhline(pt_hi * 100.0, color=sp.INK2, ls=":", lw=0.85, zorder=1)
        ax.plot(q_grid * 100.0, y0, color=sp.INK2, ls="--", lw=1.4, label="基础模型")
        ax.plot(q_grid * 100.0, y1, color=colr, lw=1.8, label=lab1)
        ax.fill_between(q_grid * 100.0, y0, y1, color=colr, alpha=0.13)

        # 标出高危阈值 50% 处的横轴对应分位
        x_hi1 = (1.0 - r["hi1"]) * 100.0
        ax.plot([x_hi1, x_hi1], [0, pt_hi * 100.0], color=colr, ls=":", lw=0.8, alpha=0.8)
        ax.plot(x_hi1, pt_hi * 100.0, "o", color=colr, ms=3.5, zorder=4)

        ax.text(2.5, pt_hi * 100.0 + 1.8, "高危阈值 50%", fontsize=6.8, color=sp.INK2, va="bottom")
        ax.text(2.5, r["inc"] * 100.0 + 1.5, "总体事件率 25%", fontsize=6.6, color=sp.CONTEXT, va="bottom")

        # 右面板标出“高危尾部骤然拉升”特征（表述严谨，不混淆横轴分位与个体阴阳性）
        if idx_p == 1:
            ax.annotate(
                "高危尾部骤然拉升\n（阳性率仅 8%）",
                xy=(93.0, np.quantile(r["p1"], 0.93) * 100.0),
                xytext=(48.0, 64.0),
                fontsize=6.8, color=colr, ha="center",
                bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0),
                arrowprops=dict(arrowstyle="->", color=colr, lw=0.8),
            )

        info = (
            f"c：{r['c0']:.3f} -> {r['c1']:.3f} (+{r['dc']:.3f})\n"
            f"事件组 NRI = {r['nri_ev']:+.2f}，非事件组 = {r['nri_nev']:+.2f}\n"
            f"高危(>=50%)：{r['hi0']:.1%} -> {r['hi1']:.1%}"
        )
        ax.text(3.0, 96.5, info, fontsize=6.7, color=sp.INK, va="top", ha="left",
                bbox=dict(fc="white", ec=sp.GRID, lw=0.6, alpha=0.92, pad=3.0))

        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xlabel("按预测风险升序排列的患者百分位数（%）")
        ax.legend(loc="lower right", fontsize=7.0)
        ax.set_title(title, loc="left")

    axes[0].set_ylabel("预测结局风险（%）")
    fig.tight_layout()
    sp.save(fig, OUT / "S15a-predictiveness")


if __name__ == "__main__":
    fig_brier_surv()
    fig_brier_decomp()
    fig_incidence_dep()
    fig_predictiveness()
