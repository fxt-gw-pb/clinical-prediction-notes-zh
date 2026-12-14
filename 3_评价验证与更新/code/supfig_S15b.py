"""S15b 第 15 章（15.2.15-15.4 节）补充图。
在卷目录（3_评价验证与更新/）下运行：
    python3 code/supfig_S15b.py
可通过环境变量 SUPFIG_OUT 指定输出目录（默认 figures/sup）。
图中引用的数字在运行时打印，图注以打印结果为准。

S15b-recalib-ab  整体校准截距的条件估计、自由截距漂移与观测-期望比（15.3.3 节）
S15b-hl-power    Hosmer-Lemeshow 检验的效能不足与分组敏感性（15.3.4 节）
S15b-cal-levels  均值、弱、中等与强校准的逐级反例对比（15.3.5 节）
S15b-surv-calib  生存结局固定时点校准图与删失处理不当导致的偏倚（15.3.6 节）
S15b-cal-disc    外部验证中校准与区分度的三种分离与联动模式（15.3.9 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from matplotlib.gridspec import GridSpec
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import brentq, root
from scipy.special import expit, logit
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score
from statsmodels.duration.hazard_regression import PHReg

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 通用统计辅助函数
# ---------------------------------------------------------------------------
def _gh_expect(func, mu, sigma, n_pts=80):
    """用 Gauss-Hermite 求积计算 E[func(L)]，L ~ N(mu, sigma^2)。"""
    x, w = hermgauss(n_pts)
    z = np.sqrt(2.0) * x
    return float(np.sum(w * func(mu + sigma * z)) / np.sqrt(np.pi))


def _gh_exact_auc(mu, sigma, a=0.0, b=1.0, n_pts=80):
    """计算 L ~ N(mu, sigma^2)、P(Y=1|L)=expit(a+bL) 时的总体精确 c 统计量。"""
    if sigma == 0.0:
        return 0.5
    x, w = hermgauss(n_pts)
    w = w / np.sqrt(np.pi)
    L = mu + sigma * np.sqrt(2.0) * x
    p = expit(a + b * L)
    pbar = float(np.sum(w * p))
    W = np.outer(w * p, w * (1.0 - p))
    num = np.sum(np.tril(W, k=-1)) + 0.5 * np.sum(np.diag(W))
    return float(num / (pbar * (1.0 - pbar)))


def _solve_mu_for_rate(target_rate, sigma):
    """求解 mu 使 E[expit(L)] = target_rate，L ~ N(mu, sigma^2)。"""
    if sigma == 0.0:
        return float(logit(target_rate))
    return float(brentq(lambda m: _gh_expect(expit, m, sigma) - target_rate, -15.0, 15.0))


def rcs_basis(x, knots):
    """Harrell 定义的限制性立方样条基（不含截距），返回 (n, K-1) 矩阵。"""
    x = np.asarray(x, dtype=float)
    t = np.asarray(knots, dtype=float)
    K = len(t)
    scale = (t[-1] - t[0]) ** 2
    cols = [x]
    for j in range(K - 2):
        c1 = np.maximum(x - t[j], 0.0) ** 3
        c2 = np.maximum(x - t[-2], 0.0) ** 3 * (t[-1] - t[j]) / (t[-1] - t[-2])
        c3 = np.maximum(x - t[-1], 0.0) ** 3 * (t[-2] - t[j]) / (t[-1] - t[-2])
        cols.append((c1 - c2 + c3) / scale)
    return np.column_stack(cols)


def fit_recalib_fast(y, lp):
    """用牛顿法拟合 1 参数整体校准（a|b=1）与 2 参数再校准（a, b）并返回似然比。"""
    y = np.asarray(y, dtype=float)
    lp = np.asarray(lp, dtype=float)
    p0 = np.clip(expit(lp), 1e-15, 1.0 - 1e-15)
    ll0 = float(np.sum(y * np.log(p0) + (1.0 - y) * np.log(1.0 - p0)))

    # 1) 固定 b = 1，求 a|b=1
    a1 = 0.0
    for _ in range(15):
        p = expit(a1 + lp)
        g = float(np.sum(y - p))
        h = float(np.sum(p * (1.0 - p)))
        step = g / max(h, 1e-12)
        a1 += step
        if abs(step) < 1e-10:
            break
    p1 = np.clip(expit(a1 + lp), 1e-15, 1.0 - 1e-15)
    ll1 = float(np.sum(y * np.log(p1) + (1.0 - y) * np.log(1.0 - p1)))

    # 2) 自由 (a, b)
    beta = np.array([a1, 1.0], dtype=float)
    for _ in range(20):
        eta = beta[0] + beta[1] * lp
        p = expit(eta)
        w = p * (1.0 - p)
        g0 = float(np.sum(y - p))
        g1 = float(np.sum((y - p) * lp))
        h00 = float(np.sum(w))
        h01 = float(np.sum(w * lp))
        h11 = float(np.sum(w * lp * lp))
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-14:
            break
        d0 = (h11 * g0 - h01 * g1) / det
        d1 = (-h01 * g0 + h00 * g1) / det
        beta[0] += d0
        beta[1] += d1
        if max(abs(d0), abs(d1)) < 1e-10:
            break
    p2 = np.clip(expit(beta[0] + beta[1] * lp), 1e-15, 1.0 - 1e-15)
    ll2 = float(np.sum(y * np.log(p2) + (1.0 - y) * np.log(1.0 - p2)))

    lr_slope = max(2.0 * (ll2 - ll1), 0.0)
    lr_joint = max(2.0 * (ll2 - ll0), 0.0)
    return {
        "a_citl": a1,
        "a_free": float(beta[0]),
        "b": float(beta[1]),
        "p_slope": float(chi2.sf(lr_slope, 1)),
        "p_joint": float(chi2.sf(lr_joint, 2)),
    }


def hl_external_test(y, p_hat, g=10):
    """外部验证 Hosmer-Lemeshow 检验（等频分 g 组，外部验证自由度 df = g）。"""
    order = np.argsort(p_hat)
    groups = np.array_split(order, g)
    stat = 0.0
    for idx in groups:
        ng = len(idx)
        obs = float(np.sum(y[idx]))
        exp = float(np.sum(p_hat[idx]))
        pbar = np.clip(exp / ng, 1e-12, 1.0 - 1e-12)
        stat += (obs - exp) ** 2 / (ng * pbar * (1.0 - pbar))
    return float(stat), float(chi2.sf(stat, g))


def smooth_calib_rcs(y, p_hat, n_knots=4, q_range=(0.01, 0.99)):
    """以 logit(p_hat) 的限制性立方样条拟合平滑校准曲线及 95% 置信带。"""
    p_clip = np.clip(p_hat, 1e-5, 1.0 - 1e-5)
    lp = logit(p_clip)
    qs = np.linspace(0.05, 0.95, n_knots)
    knots = np.quantile(lp, qs)
    X = sm.add_constant(rcs_basis(lp, knots), has_constant="add")
    fit = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    lo, hi = np.quantile(p_clip, q_range)
    p_grid = np.linspace(lo, hi, 200)
    lp_grid = logit(p_grid)
    Xg = sm.add_constant(rcs_basis(lp_grid, knots), has_constant="add")
    eta = Xg @ fit.params
    se = np.sqrt(np.einsum("ij,jk,ik->i", Xg, fit.cov_params(), Xg))
    return p_grid, expit(eta), expit(eta - 1.96 * se), expit(eta + 1.96 * se)


def grouped_calib(y, p_hat, g=10):
    """按预测概率等频分 g 组，返回各组平均预测风险与观测比例。"""
    order = np.argsort(p_hat)
    groups = np.array_split(order, g)
    px = np.array([np.mean(p_hat[idx]) for idx in groups])
    py = np.array([np.mean(y[idx]) for idx in groups])
    return px, py


def km_risk_at_t(time, status, t_star):
    """Kaplan-Meier 在固定时点 t_star 的累积事件风险及 log(-log S) 95% CI。"""
    time = np.asarray(time, dtype=float)
    status = np.asarray(status, dtype=int)
    ev_times = np.unique(time[(status == 1) & (time <= t_star)])
    surv = 1.0
    gw = 0.0
    for tj in ev_times:
        n_risk = int(np.sum(time >= tj))
        d_j = int(np.sum((time == tj) & (status == 1)))
        if n_risk <= d_j:
            surv = 0.0
            break
        surv *= 1.0 - d_j / n_risk
        gw += d_j / (n_risk * (n_risk - d_j))
    risk = 1.0 - surv
    if surv <= 0.0 or surv >= 1.0 or gw <= 0.0:
        return risk, risk, risk
    se_ll = np.sqrt(gw) / abs(np.log(surv))
    s_lo = surv ** np.exp(1.96 * se_ll)
    s_hi = surv ** np.exp(-1.96 * se_ll)
    return risk, 1.0 - s_hi, 1.0 - s_lo


def surv_smooth_calib_cox_rcs(time, status, p_pred, t_star, n_knots=3, q_range=(0.02, 0.98)):
    """Austin et al. (2020) 方法：对 cloglog(p_pred) 用 RCS 拟合 Cox 模型得平滑生存校准曲线。"""
    p_clip = np.clip(p_pred, 1e-5, 1.0 - 1e-5)
    v = np.log(-np.log(1.0 - p_clip))
    knots = np.quantile(v, np.linspace(0.10, 0.90, n_knots))
    X = rcs_basis(v, knots)
    fit = PHReg(time, X, status=status).fit()
    beta = np.asarray(fit.params, dtype=float)
    eta = X @ beta
    ev_times = np.unique(time[(status == 1) & (time <= t_star)])
    h0 = 0.0
    exp_eta = np.exp(eta)
    for tj in ev_times:
        d_j = float(np.sum((time == tj) & (status == 1)))
        denom = float(np.sum(exp_eta[time >= tj]))
        h0 += d_j / denom
    lo, hi = np.quantile(p_clip, q_range)
    p_grid = np.linspace(lo, hi, 200)
    v_grid = np.log(-np.log(1.0 - p_grid))
    eta_grid = rcs_basis(v_grid, knots) @ beta
    obs_grid = 1.0 - np.exp(-h0 * np.exp(eta_grid))
    return p_grid, obs_grid


# ---------------------------------------------------------------------------
# 图 1：S15b-recalib-ab（15.3.3 节）
# ---------------------------------------------------------------------------
def fig_recalib_ab():
    sigma_l = 1.20
    mu_l = _solve_mu_for_rate(0.15, sigma_l)
    c_left = _gh_exact_auc(mu_l, sigma_l)
    b_overfit = 0.60
    a_free = float(
        brentq(lambda a: _gh_expect(lambda u: expit(a + b_overfit * u), mu_l, sigma_l) - 0.15, -10.0, 10.0)
    )
    l_cross = a_free / (1.0 - b_overfit)

    base_rate = 0.20
    sigmas = [0.0, 0.80, 1.60]
    a_grid = np.linspace(-1.15, 1.15, 241)
    curves = {}
    aucs = {}
    for sig in sigmas:
        mu_s = _solve_mu_for_rate(base_rate, sig)
        aucs[sig] = _gh_exact_auc(mu_s, sig)
        oes = np.array([_gh_expect(lambda u, aa=a: expit(aa + u), mu_s, sig) / base_rate for a in a_grid])
        curves[sig] = (oes, np.exp(a_grid))

    vals_15 = {sig: float(np.interp(1.50, curves[sig][0], curves[sig][1])) for sig in sigmas}
    vals_06 = {sig: float(np.interp(0.60, curves[sig][0], curves[sig][1])) for sig in sigmas}

    print(
        f"[S15b-recalib-ab] 左图: 平均风险 15%（L 均值 {mu_l:.2f}，SD {sigma_l:.2f}，c = {c_left:.3f}），"
        f"过拟合斜率 b = {b_overfit:.2f} 且整体无偏（a|b=1 = 0.00）时自由截距 a = {a_free:.2f}，交点 L = {l_cross:.2f}；"
        f"右图（预测均率 20%）: O/E = 1.50 时边际 OR = {vals_15[0.0]:.2f}，"
        f"c = {aucs[0.8]:.2f} 时 exp(a) = {vals_15[0.8]:.2f}，c = {aucs[1.6]:.2f} 时 exp(a) = {vals_15[1.6]:.2f}；"
        f"O/E = 0.60 时边际 OR = {vals_06[0.0]:.2f}，c = {aucs[0.8]:.2f} 时 {vals_06[0.8]:.2f}，"
        f"c = {aucs[1.6]:.2f} 时 {vals_06[1.6]:.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05))

    # --- 左面板 ---
    ax = axes[0]
    lg = np.linspace(-4.8, 0.8, 200)
    ax.plot(lg, lg, color=sp.INK2, ls="--", lw=1.1, label="理想校准（b = 1，a = 0）")
    ax.plot(lg, a_free + b_overfit * lg, color=sp.CONTRAST, lw=1.6,
            label=f"过拟合但均值无偏（b = {b_overfit:.2f}）")
    ax.axvline(0.0, color=sp.LIGHT, lw=0.9, ls=":")
    ax.axvline(mu_l, color=sp.FOCAL, lw=0.8, ls=":", alpha=0.8)

    # 底部叠加 L 的正态分布轮廓
    pdf = np.exp(-0.5 * ((lg - mu_l) / sigma_l) ** 2)
    y_base = -4.8
    ax.fill_between(lg, y_base, y_base + 0.78 * pdf, color=sp.FOCAL, alpha=0.18, lw=0)
    ax.plot(lg, y_base + 0.78 * pdf, color=sp.FOCAL, lw=0.8, alpha=0.65)
    ax.text(mu_l, y_base + 0.86, f"患者 L 分布（均值 {mu_l:.2f}）", ha="center", va="bottom",
            fontsize=6.4, color=sp.FOCAL)

    ax.scatter([l_cross], [l_cross], color=sp.FOCAL, s=22, zorder=4)
    ax.scatter([0.0, 0.0], [0.0, a_free], color=[sp.INK2, sp.CONTRAST], s=22, zorder=4)
    ax.annotate(
        "", xy=(0.0, a_free), xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="<->", color=sp.CONTRAST, lw=1.2, shrinkA=2, shrinkB=2),
    )
    ax.annotate(
        f"L = 0 处自由截距\na = {a_free:.2f}（非整体偏倚）",
        xy=(0.0, a_free * 0.50), xytext=(-2.60, -0.35),
        fontsize=6.6, color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8),
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0),
    )
    ax.annotate(
        "平均风险无偏\na|b=1 = 0.00",
        xy=(l_cross, l_cross), xytext=(-4.62, -1.75),
        fontsize=6.6, color=sp.FOCAL,
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.8),
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0),
    )
    ax.set_xlim(-4.8, 0.8)
    ax.set_ylim(-4.8, 1.2)
    ax.set_xlabel("原模型线性预测子 L")
    ax.set_ylabel("验证集真实对数比值")
    ax.legend(loc="upper left", fontsize=6.4)
    ax.set_title("斜率小于 1 导致自由截距漂移", loc="left")

    # --- 右面板 ---
    ax = axes[1]
    oe_ref = np.linspace(0.40, 1.95, 100)
    ax.plot(oe_ref, oe_ref, color=sp.INK2, ls="--", lw=1.0, label="相等参考线（exp(a) = O/E）")
    style_map = [
        (0.0, sp.GREEN, ":", "边际比值比（c = 0.50）"),
        (0.80, sp.FOCAL, "-", f"条件 exp(a|b=1)（c = {aucs[0.80]:.2f}）"),
        (1.60, sp.CONTRAST, "-", f"条件 exp(a|b=1)（c = {aucs[1.60]:.2f}）"),
    ]
    for sig, col, ls, lab in style_map:
        oes, exps = curves[sig]
        mask = (oes >= 0.40) & (oes <= 1.95)
        ax.plot(oes[mask], exps[mask], color=col, ls=ls, lw=1.5, label=lab)
    ax.axvline(1.0, color=sp.LIGHT, lw=0.8, ls=":")
    ax.axhline(1.0, color=sp.LIGHT, lw=0.8, ls=":")
    ax.scatter([1.0], [1.0], color=sp.INK2, s=18, zorder=4)

    # 放在左上图例正下方的大片空白区，彻底避免与图例和曲线冲突
    ax.scatter([1.50, 1.50], [1.50, vals_15[1.60]], color=[sp.INK2, sp.CONTRAST], s=20, zorder=4)
    ax.annotate(
        f"O/E = 1.50 时\nexp(a) = {vals_15[1.60]:.2f}",
        xy=(1.50, vals_15[1.60]), xytext=(0.62, 1.72),
        fontsize=6.6, color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8),
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0),
    )
    ax.scatter([0.60, 0.60], [0.60, vals_06[1.60]], color=[sp.INK2, sp.CONTRAST], s=20, zorder=4)
    ax.annotate(
        f"O/E = 0.60 时\nexp(a) = {vals_06[1.60]:.2f}",
        xy=(0.60, vals_06[1.60]), xytext=(0.82, 0.28),
        fontsize=6.6, color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8),
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0),
    )
    ax.set_xlim(0.40, 1.95)
    ax.set_ylim(0.10, 3.25)
    ax.set_xlabel("边际观测-期望比（O/E 比）")
    ax.set_ylabel("条件整体校准比值比 exp(a|b=1)")
    ax.legend(loc="upper left", fontsize=6.3)
    ax.set_title("条件 exp(a|b=1) 比 O/E 更远离 1", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S15b-recalib-ab")


# ---------------------------------------------------------------------------
# 图 2：S15b-hl-power（15.3.4 节）
# ---------------------------------------------------------------------------
def fig_hl_power(seed=1504, reps=800):
    rng = np.random.default_rng(seed)
    sigma_l = 1.15
    mu_l = _solve_mu_for_rate(0.20, sigma_l)
    b_true = 0.75
    a_true = float(
        brentq(lambda a: _gh_expect(lambda u: expit(a + b_true * u), mu_l, sigma_l) - 0.20, -10.0, 10.0)
    )
    c_val = _gh_exact_auc(mu_l, sigma_l, a=a_true, b=b_true)

    ns = [200, 400, 600, 1000, 1500, 2500]
    pw_slope, pw_joint, pw_hl = [], [], []
    for n in ns:
        hit_s = hit_j = hit_hl = 0
        for _ in range(reps):
            L = rng.normal(mu_l, sigma_l, n)
            y = rng.binomial(1, expit(a_true + b_true * L))
            res = fit_recalib_fast(y, L)
            _, p_hl = hl_external_test(y, expit(L), g=10)
            hit_s += int(res["p_slope"] < 0.05)
            hit_j += int(res["p_joint"] < 0.05)
            hit_hl += int(p_hl < 0.05)
        pw_slope.append(100.0 * hit_s / reps)
        pw_joint.append(100.0 * hit_j / reps)
        pw_hl.append(100.0 * hit_hl / reps)

    gs = np.arange(4, 21)
    chosen = None
    for s_try in range(1, 200):
        r2 = np.random.default_rng(15340 + s_try)
        Ls = r2.normal(mu_l, sigma_l, 600)
        ys = r2.binomial(1, expit(a_true + b_true * Ls))
        rc = fit_recalib_fast(ys, Ls)
        ps = np.array([hl_external_test(ys, expit(Ls), g=int(g))[1] for g in gs])
        n_sig = int(np.sum(ps < 0.05))
        if rc["p_joint"] < 0.015 and 5 <= n_sig <= 11 and ps.max() > 0.25:
            chosen = (s_try, ys, Ls, rc, ps)
            break
    assert chosen is not None, "未找到满足条件的典型样本"
    _, ys, Ls, rc, ps_hl = chosen
    n_sig = int(np.sum(ps_hl < 0.05))
    p_hl_10 = float(ps_hl[gs == 10][0])

    print(
        f"[S15b-hl-power] 过拟合 b = {b_true:.2f}（总体事件率 20%，验证 c = {c_val:.3f}，每点 {reps} 次模拟）: "
        f"n = 400 时效能 斜率 {pw_slope[1]:.1f}% / Cox 2df {pw_joint[1]:.1f}% / HL-10组 {pw_hl[1]:.1f}%；"
        f"n = 1000 时 斜率 {pw_slope[3]:.1f}% / Cox 2df {pw_joint[3]:.1f}% / HL-10组 {pw_hl[3]:.1f}%；"
        f"右图代表样本（n = 600，事件 {int(ys.sum())} 例，估计斜率 {rc['b']:.2f}，Cox 2df P = {rc['p_joint']:.4f}）: "
        f"g = 4-20 时 HL P 值范围 {ps_hl.min():.3f}-{ps_hl.max():.3f}（10 组 P = {p_hl_10:.3f}），"
        f"{len(gs)} 种分组中仅 {n_sig} 种 P < 0.05"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))

    # --- 左面板 ---
    ax = axes[0]
    x = np.arange(len(ns))
    ax.plot(x, pw_slope, "-o", ms=4, color=sp.FOCAL, lw=1.6, label="校准斜率检验（1 自由度）")
    ax.plot(x, pw_joint, "-s", ms=3.8, color=sp.GREEN, lw=1.5, label="Cox 再校准检验（2 自由度）")
    ax.plot(x, pw_hl, "-^", ms=4.2, color=sp.CONTRAST, lw=1.6, label="Hosmer-Lemeshow 检验（10 组）")
    ax.axhline(80.0, color=sp.INK2, ls="--", lw=0.85)
    ax.text(0.05, 82.0, "80% 效能线", fontsize=6.7, color=sp.INK2)
    ax.set_xticks(x, [f"{n}\n({int(round(0.20 * n))}例)" for n in ns])
    ax.set_ylim(0, 105)
    ax.set_xlabel("外部验证样本量（括号内为期望事件数）")
    ax.set_ylabel("检出校准不良的效能（%）")
    ax.legend(loc="lower right", fontsize=6.5)
    ax.set_title("自由度分散导致 HL 检验效能偏低", loc="left")

    # --- 右面板 ---
    ax = axes[1]
    ax.plot(gs, ps_hl, "-", color=sp.CONTRAST, lw=1.2, alpha=0.85, zorder=2)
    sig_mask = ps_hl < 0.05
    ax.scatter(gs[sig_mask], ps_hl[sig_mask], s=26, color=sp.CONTRAST, zorder=3, label="HL 检验 P < 0.05")
    ax.scatter(gs[~sig_mask], ps_hl[~sig_mask], s=26, facecolors="white", edgecolors=sp.CONTRAST,
               linewidths=1.2, zorder=3, label="HL 检验 P >= 0.05")
    ax.axhline(0.05, color=sp.INK2, ls="--", lw=0.9)
    # 放在 P=0.05 虚线正下方、右侧（g=17..20 之间点均高于 0.06，下方空白）
    ax.text(20.3, 0.044, "P = 0.05", ha="right", va="top", fontsize=6.6, color=sp.INK2)
    ax.axhline(rc["p_joint"], color=sp.FOCAL, ls="-.", lw=1.1,
               label=f"Cox 再校准检验（P = {rc['p_joint']:.3f}）")
    ax.annotate(
        f"10 组\nP = {p_hl_10:.2f}",
        xy=(10, p_hl_10), xytext=(11.5, p_hl_10 - 0.008),
        fontsize=6.7, color=sp.INK, va="center",
        arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.8),
    )
    ax.set_xticks(range(4, 21, 2))
    ax.set_xlim(3.4, 20.6)
    ax.set_ylim(-0.015, max(0.45, ps_hl.max() + 0.06))
    ax.set_xlabel("Hosmer-Lemeshow 分组数 g")
    ax.set_ylabel("检验 P 值")
    ax.legend(loc="upper right", fontsize=6.4)
    ax.set_title("同一验证集（n = 600）换分组数结论翻转", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S15b-hl-power")


# ---------------------------------------------------------------------------
# 图 3：S15b-cal-levels（15.3.5 节）
# ---------------------------------------------------------------------------
def fig_cal_levels(seed=15350, n=10000):
    rng = np.random.default_rng(seed)

    # (a) 均值校准成立，弱校准失败：a|b=1 = 0，b = 0.55（低危低估、高危高估）
    sig_a = 1.35
    mu_a = _solve_mu_for_rate(0.28, sig_a)
    b_a = 0.55
    a_a = float(brentq(lambda a: _gh_expect(lambda u: expit(a + b_a * u), mu_a, sig_a) - 0.28, -10.0, 10.0))
    La = rng.normal(mu_a, sig_a, n)
    pa = expit(La)
    ya = rng.binomial(1, expit(a_a + b_a * La))
    ra = fit_recalib_fast(ya, La)

    # (b) 弱校准成立（a|b=1 = 0, b = 1），中等校准失败（遗漏连续预测因子二次项）
    sig_b = 1.25
    mu_b = _solve_mu_for_rate(0.32, sig_b)
    gamma_quad = -0.48
    target_e0 = _gh_expect(expit, mu_b, sig_b)
    target_e1 = _gh_expect(lambda u: u * expit(u), mu_b, sig_b)

    def _moment_eq(params):
        c0, c1 = params
        e0 = _gh_expect(lambda u: expit(c0 + c1 * (u - mu_b) + gamma_quad * (u - mu_b) ** 2), mu_b, sig_b)
        e1 = _gh_expect(lambda u: u * expit(c0 + c1 * (u - mu_b) + gamma_quad * (u - mu_b) ** 2), mu_b, sig_b)
        return [e0 - target_e0, e1 - target_e1]

    sol_b = root(_moment_eq, [mu_b, 1.0])
    assert sol_b.success
    c0_b, c1_b = sol_b.x
    Lb = rng.normal(mu_b, sig_b, n)
    pb = expit(Lb)
    yb = rng.binomial(1, expit(c0_b + c1_b * (Lb - mu_b) + gamma_quad * (Lb - mu_b) ** 2))
    rb = fit_recalib_fast(yb, Lb)

    # (c) 与 (d) 共用同一批数据生成分布（遗漏 Z vs 纳入 Z），对照最直接
    zc = rng.binomial(1, 0.5, n)
    xc = rng.normal(-0.85, 1.35, n)
    delta = 0.85
    p_true_cd = expit(xc + delta * (2 * zc - 1))
    yc = rng.binomial(1, p_true_cd)
    pc_marg = 0.5 * expit(xc + delta) + 0.5 * expit(xc - delta)
    rc = fit_recalib_fast(yc, logit(np.clip(pc_marg, 1e-5, 1.0 - 1e-5)))
    rd = fit_recalib_fast(yc, logit(np.clip(p_true_cd, 1e-5, 1.0 - 1e-5)))

    def ici(y, p):
        pg, yg, _, _ = smooth_calib_rcs(y, p, n_knots=4, q_range=(0.005, 0.995))
        obs_i = np.interp(p, pg, yg)
        return float(np.mean(np.abs(obs_i - p)))

    ici_a, ici_b, ici_c, ici_d = ici(ya, pa), ici(yb, pb), ici(yc, pc_marg), ici(yc, p_true_cd)
    sub_c1 = float(yc[zc == 1].mean() - pc_marg[zc == 1].mean())
    sub_c0 = float(yc[zc == 0].mean() - pc_marg[zc == 0].mean())
    sub_d1 = float(yc[zc == 1].mean() - p_true_cd[zc == 1].mean())
    sub_d0 = float(yc[zc == 0].mean() - p_true_cd[zc == 0].mean())

    print(
        f"[S15b-cal-levels] n = {n}/格 | "
        f"(a) 均值成/弱败: 预测 {pa.mean():.3f} 观测 {ya.mean():.3f}, a|b=1={ra['a_citl']:+.2f}, b={ra['b']:.2f}, ICI={ici_a:.3f} | "
        f"(b) 弱成/中败: a|b=1={rb['a_citl']:+.2f}, b={rb['b']:.2f}, ICI={ici_b:.3f} | "
        f"(c) 中成/强败: 总体 a|b=1={rc['a_citl']:+.2f}, b={rc['b']:.2f}, ICI={ici_c:.3f}, "
        f"亚组A(Z=1)偏移 {sub_c1:+.3f}, 亚组B(Z=0)偏移 {sub_c0:+.3f} | "
        f"(d) 强成: 总体 a|b=1={rd['a_citl']:+.2f}, b={rd['b']:.2f}, ICI={ici_d:.3f}, "
        f"亚组偏移 {sub_d1:+.3f} / {sub_d0:+.3f}"
    )

    fig, axes = plt.subplots(2, 2, figsize=(6.8, 6.0), sharex=True, sharey=True)
    lim = 0.88
    box_kw = dict(fc="white", ec=sp.LIGHT, lw=0.6, pad=2.2, alpha=0.95)

    # (a)
    ax = axes[0, 0]
    ax.plot([0, lim], [0, lim], color=sp.INK2, ls="--", lw=0.9)
    pg, yg, lo, hi = smooth_calib_rcs(ya, pa)
    px, py = grouped_calib(ya, pa, g=10)
    ax.fill_between(pg, lo, hi, color=sp.FOCAL, alpha=0.18, lw=0)
    ax.plot(pg, yg, color=sp.FOCAL, lw=1.7, label="平滑校准曲线（95% CI）")
    ax.scatter(px, py, s=15, color=sp.INK2, alpha=0.75, zorder=3, label="十分位分组观测率")
    ax.text(0.025, 0.85,
            f"通过：均值校准（预测 {pa.mean():.1%}，观测 {ya.mean():.1%}）\n"
            f"未通过：弱校准（a|b=1 = {ra['a_citl']:+.2f}，b = {ra['b']:.2f}）",
            va="top", ha="left", fontsize=6.4, bbox=box_kw)
    ax.legend(loc="lower right", fontsize=6.4)
    ax.set_title("(a) 均值校准成立，弱校准失败", loc="left")

    # (b)
    ax = axes[0, 1]
    ax.plot([0, lim], [0, lim], color=sp.INK2, ls="--", lw=0.9)
    pg, yg, lo, hi = smooth_calib_rcs(yb, pb)
    px, py = grouped_calib(yb, pb, g=10)
    ax.fill_between(pg, lo, hi, color=sp.FOCAL, alpha=0.18, lw=0)
    ax.plot(pg, yg, color=sp.FOCAL, lw=1.7, label="平滑校准曲线（95% CI）")
    ax.scatter(px, py, s=15, color=sp.INK2, alpha=0.75, zorder=3, label="十分位分组观测率")
    ax.text(0.025, 0.85,
            f"通过：弱校准（a|b=1 = {rb['a_citl']:+.2f}，b = {rb['b']:.2f}）\n"
            f"未通过：中等校准（遗漏二次项，ICI = {ici_b:.3f}）",
            va="top", ha="left", fontsize=6.4, bbox=box_kw)
    ax.legend(loc="lower right", fontsize=6.4)
    ax.set_title("(b) 弱校准成立，中等校准失败", loc="left")

    # (c) 紧凑文字框避免触碰高危亚组曲线
    ax = axes[1, 0]
    ax.plot([0, lim], [0, lim], color=sp.INK2, ls="--", lw=0.9)
    pg, yg, lo, hi = smooth_calib_rcs(yc, pc_marg)
    ax.fill_between(pg, lo, hi, color=sp.FOCAL, alpha=0.15, lw=0)
    ax.plot(pg, yg, color=sp.FOCAL, lw=1.8, label="合并总体")
    for zval, col, lab in ((1, sp.CONTRAST, "高危亚组（Z = 1）"), (0, sp.GREEN, "低危亚组（Z = 0）")):
        m = zc == zval
        pgs, ygs, los, his = smooth_calib_rcs(yc[m], pc_marg[m], q_range=(0.02, 0.98))
        ax.fill_between(pgs, los, his, color=col, alpha=0.14, lw=0)
        ax.plot(pgs, ygs, color=col, lw=1.4, ls="-.", label=lab)
    ax.text(0.025, 0.85,
            f"通过：中等校准\n总体 a|b=1 = {rc['a_citl']:+.2f}，b = {rc['b']:.2f}\n未通过：强校准（亚组抵消）",
            va="top", ha="left", fontsize=6.4, bbox=box_kw)
    ax.legend(loc="lower right", fontsize=6.4)
    ax.set_title("(c) 中等校准成立，强校准失败", loc="left")

    # (d)
    ax = axes[1, 1]
    ax.plot([0, lim], [0, lim], color=sp.INK2, ls="--", lw=0.9)
    pg, yg, lo, hi = smooth_calib_rcs(yc, p_true_cd)
    ax.fill_between(pg, lo, hi, color=sp.FOCAL, alpha=0.15, lw=0)
    ax.plot(pg, yg, color=sp.FOCAL, lw=1.8, label="合并总体")
    for zval, col, lab in ((1, sp.CONTRAST, "高危亚组（Z = 1）"), (0, sp.GREEN, "低危亚组（Z = 0）")):
        m = zc == zval
        pgs, ygs, los, his = smooth_calib_rcs(yc[m], p_true_cd[m], q_range=(0.02, 0.98))
        ax.fill_between(pgs, los, his, color=col, alpha=0.14, lw=0)
        ax.plot(pgs, ygs, color=col, lw=1.4, ls="-.", label=lab)
    ax.text(0.025, 0.85,
            f"通过：强校准（总体与亚组均吻合）\n"
            f"总体 a|b=1 = {rd['a_citl']:+.2f}，b = {rd['b']:.2f}，ICI = {ici_d:.3f}",
            va="top", ha="left", fontsize=6.4, bbox=box_kw)
    ax.legend(loc="lower right", fontsize=6.4)
    ax.set_title("(d) 强校准成立（纳入全部关键亚组）", loc="left")

    for r in range(2):
        for c in range(2):
            axes[r, c].set_xlim(0, lim)
            axes[r, c].set_ylim(0, lim)
            if r == 1:
                axes[r, c].set_xlabel("预测风险")
            if c == 0:
                axes[r, c].set_ylabel("观测事件概率")

    fig.tight_layout()
    sp.save(fig, OUT / "S15b-cal-levels")


# ---------------------------------------------------------------------------
# 图 4：S15b-surv-calib（15.3.6 节）
# ---------------------------------------------------------------------------
def fig_surv_calib(seed=15361, n=2500):
    rng = np.random.default_rng(seed)
    t_star = 5.0
    kappa = 1.30
    sigma_eta = 0.90
    eta_true = rng.normal(0.0, sigma_eta, n)

    # 选 Weibull 尺度参数 lam 使 5 年总体累积事件率约 35%
    lam = float(
        brentq(
            lambda l: _gh_expect(lambda e: 1.0 - np.exp(-((l * t_star) ** kappa) * np.exp(e)), 0.0, sigma_eta) - 0.35,
            1e-4, 2.0,
        )
    )
    h0_5 = (lam * t_star) ** kappa

    # 独立右删失：约 35% 病例在 5 年前右删失
    u = rng.uniform(1e-12, 1.0 - 1e-12, n)
    t_event = ((-np.log(u)) / np.exp(eta_true)) ** (1.0 / kappa) / lam
    t_cens = rng.uniform(1.2, 9.6, n)
    time = np.minimum(np.minimum(t_event, t_cens), t_star + 1.0)
    status = ((t_event <= t_cens) & (t_event <= t_star + 1.0)).astype(int)

    time_5 = np.minimum(time, t_star)
    status_5 = ((status == 1) & (time <= t_star)).astype(int)
    cens_before_5 = int(np.sum((status == 0) & (time < t_star)))
    events_by_5 = int(np.sum(status_5))

    # 模型 1：良好校准模型
    p_good = 1.0 - np.exp(-h0_5 * np.exp(eta_true))
    H_good_obs = ((lam * time_5) ** kappa) * np.exp(eta_true)

    # 模型 2：过拟合模型（系数被夸大 1/0.60 倍），调基线尺度使整体平均 5 年预测率与真实相近，专注展示斜率过拟合
    b_target = 0.60
    eta_bad = eta_true / b_target
    h0_bad_scale = float(
        brentq(
            lambda s: _gh_expect(lambda e: 1.0 - np.exp(-(s * h0_5) * np.exp(e / b_target)), 0.0, sigma_eta) - 0.35,
            1e-3, 5.0,
        )
    )
    p_bad = 1.0 - np.exp(-(h0_bad_scale * h0_5) * np.exp(eta_bad))
    H_bad_obs = h0_bad_scale * ((lam * time_5) ** kappa) * np.exp(eta_bad)

    def surv_cal_metrics(H_exp, lp_mod):
        pois = sm.GLM(status_5, np.ones((n, 1)), family=sm.families.Poisson(),
                      offset=np.log(np.clip(H_exp, 1e-12, None))).fit()
        oe = float(np.exp(pois.params[0]))
        cox_b = float(PHReg(time_5, lp_mod[:, None], status=status_5).fit().params[0])
        return oe, cox_b

    oe_good, b_good = surv_cal_metrics(H_good_obs, eta_true)
    oe_bad, b_bad = surv_cal_metrics(H_bad_obs, eta_bad)

    def km_groups(p_mod, g=5):
        order = np.argsort(p_mod)
        groups = np.array_split(order, g)
        px, py, plo, phi = [], [], [], []
        for idx in groups:
            px.append(float(np.mean(p_mod[idx])))
            r, lo, hi = km_risk_at_t(time[idx], status[idx], t_star)
            py.append(r)
            plo.append(lo)
            phi.append(hi)
        return np.array(px), np.array(py), np.array(plo), np.array(phi)

    gx1, gy1, glo1, ghi1 = km_groups(p_good, g=5)
    gx2, gy2, glo2, ghi2 = km_groups(p_bad, g=5)
    sg_x1, sg_y1 = surv_smooth_calib_cox_rcs(time, status, p_good, t_star)
    sg_x2, sg_y2 = surv_smooth_calib_cox_rcs(time, status, p_bad, t_star)

    # 右图：同一良好校准模型上对比正确 KM 法 vs 两种常见错误删失处理
    y_as_no = status_5.copy()
    ex_no, ey_no = grouped_calib(y_as_no, p_good, g=5)
    s_no_x, s_no_y, _, _ = smooth_calib_rcs(y_as_no, p_good, n_knots=3, q_range=(0.02, 0.98))

    known_mask = (status_5 == 1) | (time >= t_star)
    y_drop = status_5[known_mask]
    p_drop = p_good[known_mask]
    ex_dr, ey_dr = grouped_calib(y_drop, p_drop, g=5)
    s_dr_x, s_dr_y, _, _ = smooth_calib_rcs(y_drop, p_drop, n_knots=3, q_range=(0.02, 0.98))

    km_all, _, _ = km_risk_at_t(time, status, t_star)
    print(
        f"[S15b-surv-calib] n = {n}，5 年内事件 {events_by_5} 例，5 年前删失 {cens_before_5} 例（{cens_before_5/n:.1%}），"
        f"KM 总体 5 年风险 {km_all:.1%}（良好模型均预测 {p_good.mean():.1%}）| "
        f"良好模型 O/E = {oe_good:.2f}，斜率 b = {b_good:.2f}；"
        f"过拟合模型 O/E = {oe_bad:.2f}，斜率 b = {b_bad:.2f} | "
        f"右图总体观测率: KM 正确 {km_all:.1%}，删失当无事件 {y_as_no.mean():.1%}，剔除删失 {y_drop.mean():.1%}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.1), sharex=True, sharey=True)
    lim = 0.90

    # --- 左面板 ---
    ax = axes[0]
    ax.plot([0, lim], [0, lim], color=sp.INK2, ls="--", lw=0.9)
    ax.plot(sg_x1, sg_y1, color=sp.FOCAL, lw=1.6,
            label=f"良好校准模型（O/E = {oe_good:.2f}，b = {b_good:.2f}）")
    ax.errorbar(gx1, gy1, yerr=[gy1 - glo1, ghi1 - gy1], fmt="o", ms=3.8,
                color=sp.FOCAL, capsize=2.2, lw=1.0, zorder=3)
    ax.plot(sg_x2, sg_y2, color=sp.CONTRAST, lw=1.6,
            label=f"过拟合模型（O/E = {oe_bad:.2f}，b = {b_bad:.2f}）")
    ax.errorbar(gx2, gy2, yerr=[gy2 - glo2, ghi2 - gy2], fmt="s", ms=3.6,
                color=sp.CONTRAST, capsize=2.2, lw=1.0, zorder=3)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("模型预测 5 年事件概率")
    ax.set_ylabel("5 年观测累积事件风险（KM / 样条）")
    ax.legend(loc="upper left", fontsize=6.4)
    ax.set_title("5 年固定时点外部校准图", loc="left")

    # --- 右面板 ---
    ax = axes[1]
    ax.plot([0, lim], [0, lim], color=sp.INK2, ls="--", lw=0.9)
    ax.plot(sg_x1, sg_y1, color=sp.FOCAL, lw=1.7,
            label=f"KM / 样条校正删失（正确，均率 {km_all:.1%}）")
    ax.scatter(gx1, gy1, s=18, color=sp.FOCAL, zorder=3)
    ax.plot(s_no_x, s_no_y, color=sp.CONTRAST, lw=1.5, ls="-.",
            label=f"删失误作无事件（均率 {y_as_no.mean():.1%}）")
    ax.scatter(ex_no, ey_no, s=18, marker="^", color=sp.CONTRAST, zorder=3)
    ax.plot(s_dr_x, s_dr_y, color=sp.GREEN, lw=1.5, ls=":",
            label=f"直接剔除删失病例（均率 {y_drop.mean():.1%}）")
    ax.scatter(ex_dr, ey_dr, s=18, marker="s", color=sp.GREEN, zorder=3)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("模型预测 5 年事件概率（同一良好模型）")
    ax.legend(loc="upper left", fontsize=6.2)
    ax.set_title("错误处置右删失制造假性校准不良", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S15b-surv-calib")


# ---------------------------------------------------------------------------
# 图 5：S15b-cal-disc（15.3.9 节）
# ---------------------------------------------------------------------------
def fig_cal_disc(seed=15390, n=6000):
    rng = np.random.default_rng(seed)
    mu_dev, sig_dev = -1.30, 1.30
    c_dev = _gh_exact_auc(mu_dev, sig_dev)
    rate_dev = _gh_expect(expit, mu_dev, sig_dev)

    # 场景 1：窄病例构成（SD 缩至 0.50，真实模型完全不变）
    L1 = rng.normal(mu_dev, 0.50, n)
    p1 = expit(L1)
    y1 = rng.binomial(1, p1)

    # 场景 2：过拟合 / 效应衰减（病例构成同开发集，真实斜率 b = 0.55，均值无偏）
    L2 = rng.normal(mu_dev, sig_dev, n)
    p2 = expit(L2)
    a2 = float(brentq(lambda a: _gh_expect(lambda u: expit(a + 0.55 * u), mu_dev, sig_dev) - rate_dev, -10.0, 10.0))
    y2 = rng.binomial(1, expit(a2 + 0.55 * L2))

    # 场景 3：基线发生率升高（病例构成同开发集，真实对数比值整体 +1.10）
    L3 = rng.normal(mu_dev, sig_dev, n)
    p3 = expit(L3)
    y3 = rng.binomial(1, expit(1.10 + L3))

    panels = [
        ("(a) 病例构成变窄", L1, p1, y1),
        ("(b) 效应衰减 / 过拟合", L2, p2, y2),
        ("(c) 基线发生率升高", L3, p3, y3),
    ]

    metrics = []
    for title, L, p, y in panels:
        r = fit_recalib_fast(y, L)
        c_v = float(roc_auc_score(y, p))
        metrics.append((title, r, c_v, float(p.mean()), float(y.mean())))

    summary = " | ".join(
        f"{t}: c={cv:.3f}, a|b=1={r['a_citl']:+.2f}, b={r['b']:.2f}, 预测{pm:.1%}/观测{ym:.1%}"
        for t, r, cv, pm, ym in metrics
    )
    print(f"[S15b-cal-disc] 开发基准 c = {c_dev:.3f}（事件率 {rate_dev:.1%}），每场景 n = {n} | {summary}")

    fig = plt.figure(figsize=(7.2, 3.25))
    gs = GridSpec(2, 3, height_ratios=[3.6, 1.05], hspace=0.06, wspace=0.22, figure=fig)
    bins = np.linspace(0.0, 0.90, 26)

    for j, ((title, L, p, y), (_, r, cv, _, _)) in enumerate(zip(panels, metrics)):
        ax_top = fig.add_subplot(gs[0, j])
        ax_bot = fig.add_subplot(gs[1, j], sharex=ax_top)

        ax_top.plot([0, 0.90], [0, 0.90], color=sp.INK2, ls="--", lw=0.85)
        pg, yg, lo, hi = smooth_calib_rcs(y, p, n_knots=4, q_range=(0.01, 0.99))
        px, py = grouped_calib(y, p, g=10)
        ax_top.fill_between(pg, lo, hi, color=sp.FOCAL, alpha=0.18, lw=0)
        ax_top.plot(pg, yg, color=sp.FOCAL, lw=1.6)
        ax_top.scatter(px, py, s=13, color=sp.INK2, alpha=0.75, zorder=3)
        # 统一放右下角，三格均处于完全空白区域，彻底避免与曲线重叠
        ax_top.text(
            0.87, 0.04,
            f"c = {cv:.2f}（开发 {c_dev:.2f}）\na|b=1 = {r['a_citl']:+.2f}\nb = {r['b']:.2f}",
            va="bottom", ha="right", fontsize=6.5,
            bbox=dict(fc="white", ec=sp.LIGHT, lw=0.6, pad=2.0, alpha=0.95),
        )
        ax_top.set_xlim(0.0, 0.90)
        ax_top.set_ylim(0.0, 0.92)
        ax_top.set_title(title, loc="left")
        plt.setp(ax_top.get_xticklabels(), visible=False)
        if j == 0:
            ax_top.set_ylabel("观测事件概率")

        h1, _ = np.histogram(p[y == 1], bins=bins)
        h0, _ = np.histogram(p[y == 0], bins=bins)
        h_max = max(h1.max(), h0.max(), 1)
        widths = np.diff(bins) * 0.86
        centers = 0.5 * (bins[:-1] + bins[1:])
        ax_bot.bar(centers, h1 / h_max, width=widths, color=sp.CONTRAST, alpha=0.85)
        ax_bot.bar(centers, -h0 / h_max, width=widths, color=sp.LIGHT, edgecolor=sp.INK2, lw=0.35)
        ax_bot.axhline(0.0, color=sp.INK2, lw=0.65)
        ax_bot.set_ylim(-1.15, 1.15)
        ax_bot.set_yticks([])
        ax_bot.grid(False)
        ax_bot.spines["left"].set_visible(False)
        ax_bot.set_xlabel("预测风险")
        if j == 0:
            ax_bot.text(0.88, 0.62, "事件", ha="right", va="center", fontsize=6.3, color=sp.CONTRAST)
            ax_bot.text(0.88, -0.62, "非事件", ha="right", va="center", fontsize=6.3, color=sp.INK2)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.14)
    sp.save(fig, OUT / "S15b-cal-disc")


if __name__ == "__main__":
    fig_recalib_ab()
    fig_hl_power()
    fig_cal_levels()
    fig_surv_calib()
    fig_cal_disc()
