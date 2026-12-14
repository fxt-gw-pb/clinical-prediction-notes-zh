"""S20b 第 20 章（20.7–20.9 节）补充图。
在卷目录（3_评价验证与更新/）下运行：
    python3 code/supfig_S20b.py
或指定输出目录：
    SUPFIG_OUT=/path/to/out python3 /path/to/supfig_S20b.py

图中引用的数字在运行时打印，图注以打印结果为准。

S20b-cll-recal     互补对数–对数尺度与生存概率尺度下的按时间点再校准（原书表 20.6；20.7.3 节）
S20b-surv-update   生存模型四种更新方法在连续随访时间上的曲线与不确定性对比（模拟；20.7.4 节）
S20b-seq-test      持续更新中的重复检验假阳性膨胀与不同更新层级的样本外误差（模拟；20.8.1 节）
S20b-forgetting    时间漂移下的动态更新追踪效果与遗忘因子的偏倚–方差权衡（模拟；20.8.3 节）
S20b-shrink-update 向再校准值收缩对区分度的改善与启发式收缩因子的隐含 P 值权重（模拟 + 解析；20.9 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2, rankdata
from statsmodels.duration.hazard_regression import PHReg

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. S20b-cll-recal（20.7.3 节：表 20.6 的互补对数–对数变换与概率尺度再校准）
# ---------------------------------------------------------------------------
def fig_cll_recal():
    # 原书表 20.6（荷兰非 Hodgkin 淋巴瘤队列 n = 426，IPI 1–4）
    ipi = np.array([1, 2, 3, 4])
    orig_2y = np.array([0.84, 0.66, 0.54, 0.34])
    km_2y = np.array([0.78, 0.54, 0.39, 0.24])
    orig_5y = np.array([0.73, 0.51, 0.43, 0.26])
    km_5y = np.array([0.61, 0.35, 0.15, 0.10])
    a2, a5 = 0.37, 0.56  # 原书 20.7.3 节报告的截距（beta = 1）

    def cll(s):
        return np.log(-np.log(s))

    rec_2y = orig_2y ** np.exp(a2)
    rec_5y = orig_5y ** np.exp(a5)
    diff_2y = cll(km_2y) - cll(orig_2y)
    diff_5y = cll(km_5y) - cll(orig_5y)

    print(
        f"[S20b-cll-recal] 2 年 alpha={a2:.2f}（累积危险率倍率 {np.exp(a2):.2f}），各组差值 "
        f"{', '.join(f'{d:.2f}' for d in diff_2y)}，再校准预测 "
        f"{'/'.join(f'{100 * v:.0f}%' for v in rec_2y)}；"
        f"5 年 alpha={a5:.2f}（倍率 {np.exp(a5):.2f}），各组差值 "
        f"{', '.join(f'{d:.2f}' for d in diff_5y)}，再校准预测 "
        f"{'/'.join(f'{100 * v:.0f}%' for v in rec_5y)}（IPI 3 由 KM 15% 修正为 {100 * rec_5y[2]:.0f}%）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05))

    # 左图：互补对数-对数尺度
    ax = axes[0]
    grid_x = np.linspace(-1.95, 0.45, 200)
    ax.plot(grid_x, grid_x, color=sp.INK2, ls="--", lw=0.9, label="无偏移（y = x）")
    ax.plot(grid_x, grid_x + a2, color=sp.FOCAL, lw=1.4, label=f"2 年再校准（α = {a2:.2f}）")
    ax.plot(grid_x, grid_x + a5, color=sp.CONTRAST, lw=1.4, label=f"5 年再校准（α = {a5:.2f}）")

    x2, y2 = cll(orig_2y), cll(km_2y)
    x5, y5 = cll(orig_5y), cll(km_5y)
    ax.scatter(x2, y2, s=28, color=sp.FOCAL, zorder=4)
    ax.scatter(x5, y5, s=28, marker="s", color=sp.CONTRAST, zorder=4)

    off2 = [(-0.02, -0.20), (0.09, -0.17), (0.09, -0.17), (0.04, -0.20)]
    off5 = [(-0.08, 0.16), (-0.18, 0.16), (-0.28, 0.14), (-0.20, 0.14)]
    for g, (dx, dy) in zip(range(4), off2):
        ax.text(x2[g] + dx, y2[g] + dy, f"IPI {ipi[g]}", fontsize=6.6, color=sp.FOCAL, ha="center")
    for g, (dx, dy) in zip(range(4), off5):
        ax.text(x5[g] + dx, y5[g] + dy, f"IPI {ipi[g]}", fontsize=6.6, color=sp.CONTRAST, ha="center")

    # 在空旷区间示意垂直平移量 +0.37（标签放对角线下方纯空白处）
    xv = -1.35
    ax.annotate("", xy=(xv, xv + a2), xytext=(xv, xv),
                arrowprops=dict(arrowstyle="<->", color=sp.FOCAL, lw=0.9))
    ax.annotate("+0.37", xy=(xv + 0.01, xv + a2 * 0.45), xytext=(-1.05, -1.56),
                fontsize=6.6, color=sp.FOCAL, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.6, ls=":"))

    ax.set_xlim(-1.95, 0.45)
    ax.set_ylim(-1.95, 1.15)
    ax.set_xlabel(r"原模型预测 $\log(-\log S_{\mathrm{model}})$")
    ax.set_ylabel(r"验证队列观测 $\log(-\log S_{\mathrm{obs}})$")
    ax.legend(loc="upper left", fontsize=6.8)
    ax.set_title("互补对数-对数尺度：固定斜率平行平移", loc="left")

    # 右图：映射回生存概率尺度
    ax = axes[1]
    s_grid = np.linspace(0.01, 0.99, 300)
    ax.plot([0, 1], [0, 1], color=sp.INK2, ls="--", lw=0.9, label="不更新（45° 线）")
    ax.plot(s_grid, s_grid ** np.exp(a2), color=sp.FOCAL, lw=1.4, label=f"2 年：$S^{{{np.exp(a2):.2f}}}$")
    ax.plot(s_grid, s_grid ** np.exp(a5), color=sp.CONTRAST, lw=1.4, label=f"5 年：$S^{{{np.exp(a5):.2f}}}$")
    ax.scatter(orig_2y, km_2y, s=28, color=sp.FOCAL, zorder=4)
    ax.scatter(orig_5y, km_5y, s=28, marker="s", color=sp.CONTRAST, zorder=4)

    ax.plot([orig_5y[2], orig_5y[2]], [km_5y[2], rec_5y[2]], color=sp.CONTRAST, ls=":", lw=1.1, zorder=3)
    ax.scatter([orig_5y[2]], [rec_5y[2]], s=28, facecolors="white", edgecolors=sp.CONTRAST, lw=1.2, zorder=5)
    ax.annotate(
        "5 年 IPI 3\nKM 15% 修正为 23%",
        xy=(orig_5y[2] + 0.012, km_5y[2]),
        xytext=(0.56, 0.12),
        fontsize=6.6,
        color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8),
    )

    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel(r"原模型预测生存概率 $S_{\mathrm{model}}$")
    ax.set_ylabel(r"验证队列观测 / 再校准生存概率 $S$")
    ax.legend(loc="upper left", fontsize=6.8)
    ax.set_title("生存概率尺度：非线性幂变换", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S20b-cll-recal")


# ---------------------------------------------------------------------------
# 2. S20b-surv-update（20.7.4 节：四种生存更新方法在连续随访上的曲线与置信带）
# ---------------------------------------------------------------------------
def _km_curve(times, events):
    """Kaplan-Meier 生存曲线与 log(-log S) 变换后的 95% 置信区间。"""
    order = np.argsort(times)
    t = times[order]
    e = events[order]
    uniq = np.unique(t[e == 1])
    t_out, s_out, lo_out, hi_out = [0.0], [1.0], [1.0], [1.0]
    s_cur, gw_sum = 1.0, 0.0
    for tk in uniq:
        n_risk = np.sum(t >= tk)
        d_k = np.sum((t == tk) & (e == 1))
        if n_risk <= 0:
            continue
        s_cur *= 1.0 - d_k / n_risk
        if n_risk > d_k:
            gw_sum += d_k / (n_risk * (n_risk - d_k))
        s_clamped = np.clip(s_cur, 1e-9, 1.0 - 1e-9)
        se_cll = np.sqrt(gw_sum) / abs(np.log(s_clamped))
        theta = np.log(-np.log(s_clamped))
        lo = np.exp(-np.exp(theta + 1.96 * se_cll))
        hi = np.exp(-np.exp(theta - 1.96 * se_cll))
        t_out.append(tk)
        s_out.append(s_cur)
        lo_out.append(lo)
        hi_out.append(hi)
    t_max = float(np.max(times))
    if t_out[-1] < t_max:
        t_out.append(t_max)
        s_out.append(s_out[-1])
        lo_out.append(lo_out[-1])
        hi_out.append(hi_out[-1])
    return np.array(t_out), np.array(s_out), np.array(lo_out), np.array(hi_out)


def _eval_step(t_step, y_step, t_query):
    idx = np.searchsorted(t_step, t_query, side="right") - 1
    idx = np.clip(idx, 0, len(y_step) - 1)
    return y_step[idx]


def _fit_weibull_ph(times, events, x):
    """Weibull 比例风险 MLE: log H(t|x) = th0 + exp(eta)*log(t) + beta*x。"""
    lt = np.log(np.maximum(times, 1e-9))

    def nll_and_grad(par):
        th0, eta, beta = par
        gam = np.exp(eta)
        u = th0 + gam * lt + beta * x
        H = np.exp(np.clip(u, -30, 30))
        ll = np.sum(events * (th0 + eta + (gam - 1.0) * lt + beta * x) - H)
        g_th0 = np.sum(events - H)
        g_eta = np.sum(events * (1.0 + gam * lt) - H * gam * lt)
        g_beta = np.sum((events - H) * x)
        return -ll, -np.array([g_th0, g_eta, g_beta])

    res = minimize(nll_and_grad, np.array([-0.5, -0.4, 1.0]), jac=True, method="BFGS")
    th0, eta, beta = res.x
    gam = np.exp(eta)
    u = th0 + gam * lt + beta * x
    H = np.exp(np.clip(u, -30, 30))
    h00 = np.sum(H)
    h01 = np.sum(H * gam * lt)
    h02 = np.sum(H * x)
    h11 = np.sum(H * (gam * lt) ** 2 + (H - events) * gam * lt)
    h12 = np.sum(H * gam * lt * x)
    h22 = np.sum(H * x ** 2)
    info = np.array([[h00, h01, h02], [h01, h11, h12], [h02, h12, h22]])
    cov = np.linalg.inv(info)
    return res.x, cov


def _weibull_pred_ci(par, cov, t_grid, x_val):
    th0, eta, beta = par
    gam = np.exp(eta)
    lt = np.log(np.maximum(t_grid, 1e-9))
    u = th0 + gam * lt + beta * x_val
    J = np.column_stack([np.ones_like(lt), gam * lt, np.full_like(lt, x_val)])
    var_u = np.einsum("ij,jk,ik->i", J, cov, J)
    se_u = np.sqrt(np.maximum(var_u, 0.0))
    s = np.exp(-np.exp(u))
    lo = np.exp(-np.exp(u + 1.96 * se_u))
    hi = np.exp(-np.exp(u - 1.96 * se_u))
    s = np.where(t_grid <= 0, 1.0, s)
    lo = np.where(t_grid <= 0, 1.0, lo)
    hi = np.where(t_grid <= 0, 1.0, hi)
    return s, lo, hi


def _breslow_cumhaz(times, events, lp):
    order = np.argsort(times)
    t, e, w = times[order], events[order], np.exp(lp[order])
    uniq = np.unique(t[e == 1])
    t_out, h_out = [0.0], [0.0]
    cum = 0.0
    for tk in uniq:
        d_k = np.sum((t == tk) & (e == 1))
        denom = np.sum(w[t >= tk])
        cum += d_k / denom
        t_out.append(tk)
        h_out.append(cum)
    t_max = float(np.max(times))
    if t_out[-1] < t_max:
        t_out.append(t_max)
        h_out.append(cum)
    return np.array(t_out), np.array(h_out)


def fig_surv_update(seed=2075):
    rng = np.random.default_rng(seed)
    probs = np.array([0.35, 0.25, 0.20, 0.20])
    pi_true_dev = np.array([-0.90, -0.10, 0.35, 0.85])
    lam_dev, gam_dev = 0.34, 0.65

    def sim_weibull(n, lam, gam, pi_vals, cens_rate, max_t=5.0):
        g = rng.choice(4, size=n, p=probs)
        u = rng.uniform(1e-9, 1.0, size=n)
        rate = lam * np.exp(pi_vals[g])
        t_event = (-np.log(u) / rate) ** (1.0 / gam)
        t_cens = np.minimum(rng.exponential(1.0 / cens_rate, size=n), max_t)
        t_obs = np.minimum(t_event, t_cens)
        ev = (t_event <= t_cens).astype(int)
        return g, t_obs, ev

    # 开发队列 n = 2000，拟合 Weibull 原模型（用解析梯度确保高精度收敛）
    g_dev, t_dev, e_dev = sim_weibull(2000, lam_dev, gam_dev, pi_true_dev, cens_rate=0.025)
    X_dev = np.column_stack([(g_dev == k).astype(float) for k in range(1, 4)])
    lt_dev = np.log(np.maximum(t_dev, 1e-9))

    def nll_grad_dev(par):
        th0, eta, b = par[0], par[1], par[2:]
        gam = np.exp(eta)
        lp = X_dev @ b
        u = th0 + gam * lt_dev + lp
        H = np.exp(np.clip(u, -30, 30))
        ll = np.sum(e_dev * (th0 + eta + (gam - 1.0) * lt_dev + lp) - H)
        g0 = np.sum(e_dev - H)
        g1 = np.sum(e_dev * (1.0 + gam * lt_dev) - H * gam * lt_dev)
        gb = X_dev.T @ (e_dev - H)
        return -ll, -np.concatenate([[g0, g1], gb])

    res_dev = minimize(nll_grad_dev, np.array([-1.8, -0.4, 0.8, 1.2, 1.7]), jac=True, method="BFGS")
    th0_dev, eta_dev = res_dev.x[0], res_dev.x[1]
    gam_dev_hat = np.exp(eta_dev)
    b_dev = np.concatenate([[0.0], res_dev.x[2:]])
    pi_mean = float(np.sum(probs * b_dev))
    pi_orig_grp = b_dev - pi_mean
    th0_dev_c = th0_dev + pi_mean

    # 本地更新样本 n = 400：基线累积危险率升高 1.5 倍，真实校准斜率 0.90，总删失率约 28%
    lam_new = 1.5 * lam_dev
    gam_new = gam_dev
    pi_true_new = 0.90 * pi_true_dev
    g_val, t_val, e_val = sim_weibull(400, lam_new, gam_new, pi_true_new, cens_rate=0.03)
    pi_val = pi_orig_grp[g_val]

    # 方法 3a：Cox 回归再校准
    cox_res = PHReg(t_val, pi_val[:, None], status=e_val).fit()
    b_cox = float(cox_res.params[0])
    se_cox = float(cox_res.bse[0])
    t_cox, H0_cox = _breslow_cumhaz(t_val, e_val, b_cox * pi_val)

    # 方法 3b：Weibull 双参数再校准
    w_par, w_cov = _fit_weibull_ph(t_val, e_val, pi_val)
    b_weib = float(w_par[2])
    se_weib = float(np.sqrt(w_cov[2, 2]))

    # 方法–：分组 KM；方法 2：按时间点再校准（2 年与 5 年，固定 beta = 1）
    km_by_grp = [_km_curve(t_val[g_val == k], e_val[g_val == k]) for k in range(4)]

    def orig_surv(t_arr, grp_idx):
        H = np.exp(th0_dev_c + pi_orig_grp[grp_idx]) * (np.maximum(t_arr, 0.0) ** gam_dev_hat)
        return np.exp(-H)

    def true_surv(t_arr, grp_idx):
        H = lam_new * np.exp(pi_true_new[grp_idx]) * (np.maximum(t_arr, 0.0) ** gam_new)
        return np.exp(-H)

    alpha_tp = {}
    for tp in (2.0, 5.0):
        diffs, wts = [], []
        for k in range(4):
            skm = float(_eval_step(km_by_grp[k][0], km_by_grp[k][1], tp))
            sorig = float(orig_surv(tp, k))
            if 0.01 < skm < 0.99:
                diffs.append(np.log(-np.log(skm)) - np.log(-np.log(sorig)))
                wts.append(np.sum(g_val == k))
        alpha_tp[tp] = float(np.average(diffs, weights=wts))

    t_grid = np.linspace(0.0, 5.0, 250)
    cens_pct = 100.0 * (1.0 - e_val.mean())
    stats_str = []
    for grp_idx, gname in ((1, "中危组(组2)"), (3, "高危组(组4)")):
        tk, sk, lok, hik = km_by_grp[grp_idx]
        s_km5 = float(_eval_step(tk, sk, 5.0))
        w_km5 = float(_eval_step(tk, hik, 5.0) - _eval_step(tk, lok, 5.0))
        sw, low, hiw = _weibull_pred_ci(w_par, w_cov, np.array([5.0]), pi_orig_grp[grp_idx])
        s_cox5 = float(np.exp(-_eval_step(t_cox, H0_cox, 5.0) * np.exp(b_cox * pi_orig_grp[grp_idx])))
        s_tr5 = float(true_surv(5.0, grp_idx))
        s_or5 = float(orig_surv(5.0, grp_idx))
        stats_str.append(
            f"{gname} 5 年生存：真实 {s_tr5:.1%}，原模型 {s_or5:.1%}，KM {s_km5:.1%}（95% CI 宽 {w_km5:.1%}），"
            f"Cox {s_cox5:.1%}，Weibull {sw[0]:.1%}（95% CI 宽 {hiw[0] - low[0]:.1%}）"
        )
    print(
        f"[S20b-surv-update] 验证集 n=400，事件 {int(e_val.sum())} 例（删失 {cens_pct:.1f}%）；"
        f"Cox 斜率 {b_cox:.2f} (SE {se_cox:.2f})，Weibull 斜率 {b_weib:.2f} (SE {se_weib:.2f})；"
        + "；".join(stats_str)
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3), sharey=True)
    for ax, (grp_idx, title) in zip(axes, ((1, "中危组（组 2）"), (3, "高危组（组 4）"))):
        tk, sk, lok, hik = km_by_grp[grp_idx]
        s_true = true_surv(t_grid, grp_idx)
        s_orig = orig_surv(t_grid, grp_idx)
        s_cox = np.exp(-H0_cox * np.exp(b_cox * pi_orig_grp[grp_idx]))
        s_weib, lo_w, hi_w = _weibull_pred_ci(w_par, w_cov, t_grid, pi_orig_grp[grp_idx])
        s_tp = [float(orig_surv(tp, grp_idx) ** np.exp(alpha_tp[tp])) for tp in (2.0, 5.0)]

        ax.fill_between(tk, lok, hik, step="post", color=sp.CONTRAST, alpha=0.14, lw=0)
        ax.fill_between(t_grid, lo_w, hi_w, color=sp.GREEN, alpha=0.22, lw=0)
        ax.plot(t_grid, s_orig, color=sp.INK2, ls="-.", lw=1.1, label="原模型（未更新）")
        ax.plot(t_grid, s_true, color=sp.INK, ls="--", lw=1.3, label="新场景真实曲线")
        ax.step(tk, sk, where="post", color=sp.CONTRAST, lw=1.2, label="分组 KM（含 95% CI 带）")
        ax.step(t_cox, s_cox, where="post", color=sp.FOCAL, lw=1.3, label="Cox 回归再校准（方法 3a）")
        ax.plot(t_grid, s_weib, color=sp.GREEN, lw=1.5, label="Weibull 再校准（方法 3b，含 95% CI 带）")
        ax.scatter([2.0, 5.0], s_tp, s=34, marker="D", color=sp.PURPLE, edgecolors="white", lw=0.6,
                   zorder=6, label="按时间点再校准（方法 2，仅 2/5 年）")

        n_g = int(np.sum(g_val == grp_idx))
        e_g = int(np.sum((g_val == grp_idx) & (e_val == 1)))
        ax.set_title(f"{title}（n = {n_g}，事件 {e_g} 例）", loc="left")
        ax.set_xlabel("随访时间（年）")
        ax.set_xlim(0, 5.15)
        ax.set_ylim(0, 1.03)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))

    axes[0].set_ylabel("生存概率")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08),
               ncol=3, fontsize=6.7, columnspacing=1.0, handlelength=1.8)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    sp.save(fig, OUT / "S20b-surv-update")


# ---------------------------------------------------------------------------
# 3. S20b-seq-test（20.8.1 节：重复检验假阳性膨胀 + 过早复杂更新的样本外误差）
# ---------------------------------------------------------------------------
def _fit_logit_newton(X, y, offset=None, max_iter=15, ridge=1e-6):
    n, p = X.shape
    beta = np.zeros(p)
    off = np.zeros(n) if offset is None else offset
    eye = np.eye(p) * ridge
    for _ in range(max_iter):
        eta = np.clip(off + X @ beta, -25, 25)
        mu = expit(eta)
        w = np.maximum(mu * (1.0 - mu), 1e-8)
        grad = X.T @ (y - mu) - ridge * beta
        H = (X.T * w) @ X + eye
        step = np.linalg.solve(H, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-7:
            break
    eta = np.clip(off + X @ beta, -25, 25)
    mu = np.clip(expit(eta), 1e-12, 1.0 - 1e-12)
    ll = float(np.sum(y * np.log(mu) + (1.0 - y) * np.log(1.0 - mu)))
    return beta, ll


def _batch_intercept_lrt_pvals(y_mat, lp_mat, checkpoints):
    R = y_mat.shape[0]
    pvals = np.empty((R, len(checkpoints)))
    for j, n in enumerate(checkpoints):
        y = y_mat[:, :n]
        lp = lp_mat[:, :n]
        p0 = np.clip(expit(lp), 1e-12, 1.0 - 1e-12)
        ll0 = np.sum(y * np.log(p0) + (1.0 - y) * np.log(1.0 - p0), axis=1)
        a = np.zeros(R)
        for _ in range(6):
            p = expit(lp + a[:, None])
            g = np.sum(y - p, axis=1)
            h = np.sum(p * (1.0 - p), axis=1) + 1e-8
            a += g / h
        p1 = np.clip(expit(lp + a[:, None]), 1e-12, 1.0 - 1e-12)
        ll1 = np.sum(y * np.log(p1) + (1.0 - y) * np.log(1.0 - p1), axis=1)
        stat = np.maximum(2.0 * (ll1 - ll0), 0.0)
        pvals[:, j] = chi2.sf(stat, df=1)
    return pvals


def fig_seq_test(seed=2081):
    rng = np.random.default_rng(seed)
    beta_orig = np.array([0.75, 0.60, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25])
    alpha_orig = -2.75

    # 左图：原模型完全有效时的重复检验累积假阳性率（R = 1000 条流）
    R_null, N_max = 1000, 2000
    sd_lp = float(np.sqrt(np.sum(beta_orig ** 2)))
    lp_null = rng.normal(alpha_orig, sd_lp, size=(R_null, N_max))
    y_null = rng.binomial(1, expit(lp_null))

    chk_50 = np.arange(100, N_max + 1, 50)
    chk_250 = np.arange(250, N_max + 1, 250)
    pv_50 = _batch_intercept_lrt_pvals(y_null, lp_null, chk_50)
    pv_250 = _batch_intercept_lrt_pvals(y_null, lp_null, chk_250)

    fpr_aic_50 = np.mean(np.minimum.accumulate(pv_50, axis=1) < 0.1573, axis=0)
    fpr_05_50 = np.mean(np.minimum.accumulate(pv_50, axis=1) < 0.05, axis=0)
    fpr_05_250 = np.mean(np.minimum.accumulate(pv_250, axis=1) < 0.05, axis=0)

    # 右图：中度截距偏移 + 适度系数差异，使交叉点自然落在 n ≈ 600–700
    delta_alpha = -0.50
    delta_beta = np.array([0.24, -0.26, 0.18, -0.20, 0.0, 0.0, 0.0, 0.0])
    alpha_new = alpha_orig + delta_alpha
    beta_new = beta_orig + delta_beta

    n_test = 25000
    X_te = rng.normal(0.0, 1.0, size=(n_test, 8))
    p_te_true = expit(alpha_new + X_te @ beta_new)
    lp1_te = alpha_orig + X_te @ beta_orig

    def excess_logloss(lp_pred):
        p = np.clip(expit(lp_pred), 1e-12, 1.0 - 1e-12)
        pt = np.clip(p_te_true, 1e-12, 1.0 - 1e-12)
        ce = -(pt * np.log(p) + (1.0 - pt) * np.log(1.0 - p))
        h = -(pt * np.log(pt) + (1.0 - pt) * np.log(1.0 - pt))
        return 100.0 * float(np.mean(ce - h))

    ll_m1 = excess_logloss(lp1_te)
    ns = np.array([200, 350, 500, 750, 1000, 1400, 2000])
    reps = 150
    res = {k: np.zeros((reps, len(ns))) for k in ("m2", "m5", "m5s")}

    for r in range(reps):
        X_full = rng.normal(0.0, 1.0, size=(ns[-1], 8))
        y_full = rng.binomial(1, expit(alpha_new + X_full @ beta_new))
        lp1_full = alpha_orig + X_full @ beta_orig
        for j, n in enumerate(ns):
            X, y, lp1 = X_full[:n], y_full[:n], lp1_full[:n]
            ones = np.ones((n, 1))
            a2_hat, _ = _fit_logit_newton(ones, y, offset=lp1)
            res["m2"][r, j] = excess_logloss(a2_hat[0] + lp1_te)

            b3, ll3 = _fit_logit_newton(np.column_stack([ones, lp1]), y)
            b5, ll5 = _fit_logit_newton(np.column_stack([ones, X]), y, ridge=1e-4)
            res["m5"][r, j] = excess_logloss(b5[0] + X_te @ b5[1:])

            dchi2 = max(2.0 * (ll5 - ll3), 0.0)
            s_heur = max(0.0, (dchi2 - 7.0) / dchi2) if dchi2 > 0 else 0.0
            b_shr = s_heur * b5[1:] + (1.0 - s_heur) * b3[1] * beta_orig
            a_shr, _ = _fit_logit_newton(ones, y, offset=X @ b_shr)
            res["m5s"][r, j] = excess_logloss(a_shr[0] + X_te @ b_shr)

    m2_med = np.median(res["m2"], axis=0)
    m5_med = np.median(res["m5"], axis=0)
    m5s_med = np.median(res["m5s"], axis=0)
    ev_rate_new = float(p_te_true.mean())

    print(
        f"[S20b-seq-test] 重复检验（n=100..2000，原模型无偏移，R={R_null}）："
        f"每 50 例检一次 P<0.05 累积假阳性率 {fpr_05_50[-1]:.1%}（单次 5.0%），"
        f"AIC (P<0.157) 达 {fpr_aic_50[-1]:.1%}（单次 15.7%）；每 250 例检一次 P<0.05 为 {fpr_05_250[-1]:.1%}。"
        f"偏移情境（事件率 {ev_rate_new:.1%}，超额对数损失×100 中位数）：不更新 {ll_m1:.2f}；"
        f"n=200 时 方法 2={m2_med[0]:.2f}、方法 5={m5_med[0]:.2f}、方法 5s={m5s_med[0]:.2f}；"
        f"n=500 时 方法 2={m2_med[2]:.2f}、方法 5={m5_med[2]:.2f}、方法 5s={m5s_med[2]:.2f}；"
        f"n=1000 时 方法 2={m2_med[4]:.2f}、方法 5={m5_med[4]:.2f}、方法 5s={m5s_med[4]:.2f}；"
        f"n=2000 时 方法 2={m2_med[-1]:.2f}、方法 5={m5_med[-1]:.2f}、方法 5s={m5s_med[-1]:.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05))

    ax = axes[0]
    ax.plot(chk_50, 100 * fpr_aic_50, color=sp.CONTRAST, lw=1.5, label="每 50 例检验，P < 0.157（AIC）")
    ax.plot(chk_50, 100 * fpr_05_50, color=sp.FOCAL, lw=1.5, label="每 50 例检验，P < 0.05")
    ax.plot(chk_250, 100 * fpr_05_250, color=sp.GREEN, lw=1.4, marker="o", ms=3.0, label="每 250 例检验，P < 0.05")
    ax.axhline(15.7, color=sp.CONTRAST, ls=":", lw=0.8)
    ax.axhline(5.0, color=sp.INK2, ls="--", lw=0.8)
    ax.text(1050, 17.2, "单次 15.7%", fontsize=6.5, color=sp.CONTRAST, ha="center")
    ax.text(1980, 6.6, "单次 5.0%", fontsize=6.5, color=sp.INK2, ha="right")
    ax.set_xlim(50, 2050)
    ax.set_ylim(0, 72)
    ax.set_xlabel("累积样本量 n")
    ax.set_ylabel("累积假阳性触发更新比例（%）")
    ax.legend(loc="upper left", fontsize=6.6)
    ax.set_title("原模型无偏移：重复检验推高假阳性", loc="left")

    ax = axes[1]
    ax.axhline(ll_m1, color=sp.INK2, ls="--", lw=1.0, label="方法 1：不更新")
    ax.plot(ns, m2_med, "-o", ms=3.2, color=sp.GREEN, lw=1.4, label="方法 2：仅更新截距")
    ax.plot(ns, m5_med, "-s", ms=3.2, color=sp.CONTRAST, lw=1.4, label="方法 5：全部重估")
    ax.plot(ns, m5s_med, "-^", ms=3.5, color=sp.FOCAL, lw=1.5, label="方法 5s：向再校准值收缩")

    ax.annotate(
        "小样本过早全部重估\n误差反超不更新",
        xy=(ns[0] + 25, m5_med[0]),
        xytext=(430, m5_med[0] - 0.55),
        fontsize=6.5,
        color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8),
    )
    ax.set_xlim(120, 2080)
    ax.set_ylim(0, max(m5_med[0], ll_m1) * 1.18)
    ax.set_xlabel("累积本地样本量 n")
    ax.set_ylabel("样本外超额对数损失（×100，越小越好）")
    ax.legend(loc="upper right", fontsize=6.6)
    ax.set_title("存在真实偏移：样本量决定适宜更新层级", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S20b-seq-test")


# ---------------------------------------------------------------------------
# 4. S20b-forgetting（20.8.3 节：时间漂移下的动态更新与遗忘因子偏倚–方差权衡）
# ---------------------------------------------------------------------------
def _ekf_intercept_path(y_months, lp_months, lam, tau0=0.5):
    R, T, _ = y_months.shape
    a_hist = np.zeros((R, T))
    a_cur = np.zeros(R)
    prec = np.full(R, 1.0 / (tau0 ** 2))
    for t in range(T):
        lp = lp_months[:, t, :]
        y = y_months[:, t, :]
        p = expit(lp + a_cur[:, None])
        score = np.sum(y - p, axis=1)
        info = np.sum(p * (1.0 - p), axis=1)
        prec = lam * prec + info
        a_cur = a_cur + score / np.maximum(prec, 1e-8)
        a_hist[:, t] = a_cur
    return a_hist


def _rolling_window_path(y_months, lp_months, win=6, ridge=0.25):
    T = y_months.shape[0]
    out = np.zeros(T)
    for t in range(T):
        t0 = max(0, t - win + 1)
        y = y_months[t0:t + 1].ravel()
        lp = lp_months[t0:t + 1].ravel()
        a = 0.0
        for _ in range(8):
            p = expit(lp + a)
            g = np.sum(y - p) - ridge * a
            h = np.sum(p * (1.0 - p)) + ridge
            a += g / h
        out[t] = a
    return out


def fig_forgetting(seed=2083):
    rng = np.random.default_rng(seed)
    T, m = 60, 50
    months = np.arange(1, T + 1)
    raw_s = expit((months - 30.0) / 8.0)
    alpha_true = -0.80 * (raw_s - raw_s[0]) / (raw_s[-1] - raw_s[0])

    R = 300
    lp_all = rng.normal(-2.3, 1.0, size=(R, T, m))
    p_true_all = expit(lp_all + alpha_true[None, :, None])
    y_all = rng.binomial(1, p_true_all)

    lams = np.concatenate([np.linspace(0.65, 0.90, 11), np.linspace(0.91, 1.00, 19)])
    lams = np.unique(np.round(lams, 4))
    mse_arr, bias2_arr, var_arr = [], [], []
    burn = 12
    for lam in lams:
        ah = _ekf_intercept_path(y_all, lp_all, lam=lam, tau0=0.5)[:, burn:]
        err_mean = np.mean(ah, axis=0) - alpha_true[burn:]
        b2 = float(np.mean(err_mean ** 2))
        vr = float(np.mean(np.var(ah, axis=0, ddof=1)))
        bias2_arr.append(b2)
        var_arr.append(vr)
        mse_arr.append(b2 + vr)

    mse_arr = np.array(mse_arr)
    bias2_arr = np.array(bias2_arr)
    var_arr = np.array(var_arr)
    idx_opt = int(np.argmin(mse_arr))
    lam_opt = float(lams[idx_opt])
    hl_opt = float(np.log(0.5) / np.log(lam_opt))

    ah_opt_all = _ekf_intercept_path(y_all, lp_all, lam=lam_opt, tau0=0.5)
    ah_cum_all = _ekf_intercept_path(y_all, lp_all, lam=1.00, tau0=0.5)
    stream_mse = np.mean((ah_opt_all[:, burn:] - alpha_true[None, burn:]) ** 2, axis=1)
    rep_i = int(np.argmin(np.abs(stream_mse - np.median(stream_mse))))
    path_ekf = ah_opt_all[rep_i]
    path_cum = ah_cum_all[rep_i]
    path_roll = _rolling_window_path(y_all[rep_i], lp_all[rep_i], win=6, ridge=0.25)

    roll_mse_list = []
    for r in range(150):
        pr = _rolling_window_path(y_all[r], lp_all[r], win=6, ridge=0.25)
        roll_mse_list.append(np.mean((pr[burn:] - alpha_true[burn:]) ** 2))
    mse_roll = float(np.mean(roll_mse_list))
    mse_static = float(np.mean(alpha_true[burn:] ** 2))

    rate_start = float(p_true_all[:, 0, :].mean())
    rate_end = float(p_true_all[:, -1, :].mean())
    print(
        f"[S20b-forgetting] 5 年（60 月×50 例）事件率由 {rate_start:.1%} 降至 {rate_end:.1%}；"
        f"第 2–5 年截距估计 MSE（×100）：静态原模型 {100 * mse_static:.1f}，"
        f"等权累积(λ=1) {100 * mse_arr[-1]:.2f}（偏倚² {100 * bias2_arr[-1]:.2f}，方差 {100 * var_arr[-1]:.2f}），"
        f"近 6 月朴素重拟合 {100 * mse_roll:.2f}，"
        f"最优遗忘因子 λ={lam_opt:.2f}（半衰期 {hl_opt:.1f} 月）MSE {100 * mse_arr[idx_opt]:.2f}"
        f"（偏倚² {100 * bias2_arr[idx_opt]:.2f}，方差 {100 * var_arr[idx_opt]:.2f}）；"
        f"λ=0.65 时 MSE {100 * mse_arr[0]:.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05))

    # 左图：追踪轨迹（图例放在右上空旷区，绝不压数据）
    ax = axes[0]
    ax.axhline(0.0, color=sp.LIGHT, ls=":", lw=1.1, label="静态原模型（不更新）")
    ax.plot(months, path_roll, color=sp.CONTRAST, lw=1.05, alpha=0.85, label="朴素近期重拟合（近 6 月）")
    ax.plot(months, path_cum, color=sp.PURPLE, lw=1.35, label="等权累积更新（λ = 1.00）")
    ax.plot(months, path_ekf, color=sp.FOCAL, lw=1.5, label=f"扩展 Kalman 滤波（λ = {lam_opt:.2f}）")
    ax.plot(months, alpha_true, color=sp.INK, ls="--", lw=1.35, label="真实截距偏移")
    ax.set_xlim(1, 60)
    ax.set_ylim(-1.18, 0.72)
    ax.set_xlabel("运行时间（月）")
    ax.set_ylabel("截距偏移估计值 α(t)")
    ax.legend(loc="upper right", fontsize=6.4)
    ax.set_title("单次部署轨迹：追踪时间漂移", loc="left")

    # 右图：偏倚-方差分解
    ax = axes[1]
    ax.plot(lams, 100 * mse_arr, color=sp.FOCAL, lw=1.7, label="总均方误差（MSE）")
    ax.plot(lams, 100 * bias2_arr, color=sp.CONTRAST, ls="--", lw=1.3, label="滞后偏倚平方")
    ax.plot(lams, 100 * var_arr, color=sp.GREEN, ls=":", lw=1.4, label="估计方差")
    ax.plot(lam_opt, 100 * mse_arr[idx_opt], "o", color=sp.FOCAL, ms=5, zorder=5)
    ax.annotate(
        f"最优 λ = {lam_opt:.2f}\n（半衰期约 {hl_opt:.1f} 月）",
        xy=(lam_opt, 100 * mse_arr[idx_opt]),
        xytext=(0.75, 100 * mse_arr[idx_opt] + 4.2),
        fontsize=6.6,
        color=sp.FOCAL,
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.8),
    )
    ax.set_xlim(0.64, 1.01)
    ax.set_ylim(0, max(100 * mse_arr) * 1.12)
    ax.set_xlabel("月遗忘因子 λ（越大记忆越长）")
    ax.set_ylabel("第 2–5 年截距估计误差（×100）")
    ax.legend(loc="upper center", fontsize=6.6)
    ax.set_title("遗忘因子的偏倚-方差权衡（300 次模拟）", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S20b-forgetting")


# ---------------------------------------------------------------------------
# 5. S20b-shrink-update（20.9 节：向再校准值收缩改善 c 统计量 + 启发式收缩的隐含 P 值权重）
# ---------------------------------------------------------------------------
def _fast_auc(y_pos_mask, n_pos, n_neg, scores):
    ranks = rankdata(scores)
    return float((np.sum(ranks[y_pos_mask]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fig_shrink_update(seed=2090):
    rng = np.random.default_rng(seed)
    beta_orig = np.array([0.75, 0.65, 0.55, 0.45, 0.40, 0.35, 0.30, 0.25])
    alpha_orig = -2.65
    # 适度真实系数偏移 + 中小本地更新样本（n_val=350，约 35 例事件），使再校准与全部重估两端 c 接近，拱形峰值清晰突出
    beta_new = beta_orig + np.array([0.30, -0.36, 0.22, -0.26, 0.0, 0.0, 0.0, 0.0])
    alpha_new = -2.75

    n_test = 15000
    X_te = rng.normal(0.0, 1.0, size=(n_test, 8))
    y_te = rng.binomial(1, expit(alpha_new + X_te @ beta_new))
    pos_mask = y_te == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = n_test - n_pos

    c_oracle = _fast_auc(pos_mask, n_pos, n_neg, X_te @ beta_new)
    c_orig = _fast_auc(pos_mask, n_pos, n_neg, X_te @ beta_orig)

    s_grid = np.linspace(0.0, 1.0, 21)
    reps, n_val = 150, 350
    c_recal_mat = np.zeros((reps, len(s_grid)))
    c_zero_arr = np.zeros(reps)
    s_heur_arr = np.zeros(reps)
    c_heur_arr = np.zeros(reps)

    for r in range(reps):
        X = rng.normal(0.0, 1.0, size=(n_val, 8))
        y = rng.binomial(1, expit(alpha_new + X @ beta_new))
        lp1 = alpha_orig + X @ beta_orig
        ones = np.ones((n_val, 1))
        b3, ll3 = _fit_logit_newton(np.column_stack([ones, lp1]), y)
        b5, ll5 = _fit_logit_newton(np.column_stack([ones, X]), y, ridge=1e-4)

        b_recal = b3[1] * beta_orig
        b_refit = b5[1:]
        sc_recal = X_te @ b_recal
        sc_refit = X_te @ b_refit
        c_zero_arr[r] = _fast_auc(pos_mask, n_pos, n_neg, sc_refit)
        for j, s in enumerate(s_grid):
            c_recal_mat[r, j] = _fast_auc(pos_mask, n_pos, n_neg, s * sc_refit + (1.0 - s) * sc_recal)

        dchi2 = max(2.0 * (ll5 - ll3), 0.0)
        sh = max(0.0, (dchi2 - 7.0) / dchi2) if dchi2 > 0 else 0.0
        s_heur_arr[r] = sh
        c_heur_arr[r] = _fast_auc(pos_mask, n_pos, n_neg, sh * sc_refit + (1.0 - sh) * sc_recal)

    c_curve = c_recal_mat.mean(axis=0)
    c_zero_mean = float(c_zero_arr.mean())
    j_best = int(np.argmax(c_curve))
    s_best, c_best = float(s_grid[j_best]), float(c_curve[j_best])
    s_heur_mean = float(s_heur_arr.mean())
    c_heur_mean = float(c_heur_arr.mean())

    p_grid = np.geomspace(1e-4, 0.99, 500)
    dfs = [1, 4, 8, 15]
    p_cut = {df: float(chi2.sf(df, df=df)) for df in dfs}
    s_at_05 = {df: float(max(0.0, (chi2.isf(0.05, df) - df) / chi2.isf(0.05, df))) for df in dfs}

    print(
        f"[S20b-shrink-update] 模拟(n_val={n_val}，{reps}次平均)：原/再校准 c={c_orig:.3f}，"
        f"全部重估/向零收缩 c={c_zero_mean:.3f}，向再校准值收缩峰值 c={c_best:.3f}(s={s_best:.2f})，"
        f"启发式收缩平均 s={s_heur_mean:.2f}、c={c_heur_mean:.3f}（真实模型上限 {c_oracle:.3f}）；"
        f"启发式截断 P 值（s=0）：df=1 为 {p_cut[1]:.3f}，df=4 为 {p_cut[4]:.3f}，"
        f"df=8 为 {p_cut[8]:.3f}（P=0.05 时 s={s_at_05[8]:.2f}），df=15 为 {p_cut[15]:.3f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05))

    ax = axes[0]
    ax.plot(s_grid, c_curve, color=sp.FOCAL, lw=1.7, label="向再校准值收缩")
    ax.plot([0.02, 1.0], [c_zero_mean, c_zero_mean], color=sp.CONTRAST, ls="--", lw=1.4,
            label="向零均匀收缩（s > 0 恒定）")
    ax.axhline(c_oracle, color=sp.INK2, ls=":", lw=0.9, label=f"新场景真实模型（{c_oracle:.3f}）")
    ax.plot(s_heur_mean, c_heur_mean, "D", color=sp.GREEN, ms=5.5, zorder=5,
            label=f"启发式收缩均值（s = {s_heur_mean:.2f}）")
    ax.annotate(
        f"峰值 c = {c_best:.3f}\n（同时优于两端）",
        xy=(s_best, c_best),
        xytext=(min(s_best + 0.14, 0.72), c_best + 0.0045),
        fontsize=6.6,
        color=sp.FOCAL,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.8),
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(min(c_orig, c_zero_mean) - 0.015, c_oracle + 0.006)
    ax.set_xlabel("赋予本地重估系数的权重 s（0 = 再校准，1 = 全部重估）")
    ax.set_ylabel("样本外 c 统计量")
    ax.legend(loc="lower right", fontsize=6.4)
    ax.set_title("向再校准值收缩可改善区分度", loc="left")

    ax = axes[1]
    ax.step([1e-4, 0.05, 0.05, 1.0], [1.0, 1.0, 0.0, 0.0], where="post",
            color=sp.LIGHT, lw=1.6, ls="--", label="硬阈值检验（P < 0.05）")
    styles = [(1, sp.GREEN, 1.3), (4, sp.ORANGE, 1.3), (8, sp.FOCAL, 1.8), (15, sp.PURPLE, 1.3)]
    for df, colr, lw in styles:
        q = chi2.isf(p_grid, df=df)
        s_vals = np.maximum(0.0, (q - df) / q)
        ax.plot(p_grid, s_vals, color=colr, lw=lw, label=f"df = {df}（截断 P = {p_cut[df]:.2f}）")

    ax.plot(p_cut[8], 0.0, "o", color=sp.FOCAL, ms=4.5, zorder=5)
    ax.annotate(
        r"df = 8：$\chi^2 = 8$" + f"\n（P = {p_cut[8]:.3f}）",
        xy=(p_cut[8], 0.02),
        xytext=(0.11, 0.72),
        fontsize=6.5,
        color=sp.FOCAL,
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.8),
    )
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1.0)
    ax.set_ylim(-0.04, 1.08)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 0.05, 0.157, 0.5, 1.0])
    ax.set_xticklabels(["0.0001", "0.001", "0.01", "0.05", "0.157", "0.5", "1"], fontsize=6.6)
    ax.set_xlabel("似然比检验 P 值（对数刻度）")
    ax.set_ylabel("启发式收缩权重 s")
    ax.legend(loc="lower left", fontsize=6.3)
    ax.set_title("启发式收缩因子随 P 值平滑过渡", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S20b-shrink-update")


if __name__ == "__main__":
    fig_cll_recal()
    fig_surv_update()
    fig_seq_test()
    fig_forgetting()
    fig_shrink_update()
