"""N31 第 31 章《算法公平性与健康公平》统计图脚本。
运行方式（在卷目录下）：
    MPLCONFIGDIR=/tmp/mpl python3 supfig_N31.py
输出目录由环境变量 SUPFIG_OUT 指定（默认 figures/sup），同时保存 PDF 与 PNG。
图中引用的全部数值在运行时打印，正文与图注以打印结果为准。

N31-proxy-label         代理标签造成的同分不同病情与高危入选偏移（模拟，对应 Obermeyer 2019 机制）
N31-impossibility       两组患病率不同且均完全校准时的误差率差异与权衡（精确数值积分）
N31-subgroup-dca        亚组净获益决策曲线与资源约束下的 Pareto 前沿（模拟，对应 Benitez-Aurioles 2026）
N31-subgroup-samplesize 亚组样本量与 O/E 置信区间宽度及校准曲线稳定性（解析 + 模拟，对应 Riley 2021/2024）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import norm

# 优先加载卷目录 scripts/sci_palette.py
for cand in [
    Path("scripts"),
    (Path(__file__).resolve().parents[1] / "scripts"),
    (Path(__file__).resolve().parents[1] / "scripts"),
]:
    if (cand / "sci_palette.py").is_file():
        sys.path.insert(0, str(cand))
        break

import sci_palette as sp  # noqa: E402

sp.apply(font_size=8)
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def fig_proxy_label(seed=3101):
    """N31-proxy-label：代理标签（费用）与真实健康需求标签在高危排序与亚组入选上的差异。"""
    rng = np.random.default_rng(seed)
    n = 60000
    # 弱势群体 B 占 12%，优势群体 A 占 88%（参照 Obermeyer 2019 样本构成）
    grp_b = rng.binomial(1, 0.12, size=n)

    # 潜在真实病情严重度 S（弱势组更重）与持久的就医利用倾向 U（弱势组就医受限，费用更低）
    s_true = rng.normal(0.0, 1.0, size=n) + 0.50 * grp_b
    u_access = rng.normal(0.0, 0.70, size=n) - 0.80 * grp_b

    # 上一年（t-1）理赔与电子病历特征（不含群体变量 grp_b）
    x_diag = s_true + rng.normal(0.0, 0.55, size=n)            # 既往慢病诊断记录
    x_biom = s_true + rng.normal(0.0, 0.60, size=n)            # 既往检验与生命体征异常
    x_prev_cost = 8.20 + 0.60 * s_true + 0.90 * u_access + rng.normal(0.0, 0.35, size=n)  # 既往对数医疗费用

    # 下一年（t）真实结局：活跃慢病数 H（与 U 无关）与年度医疗费用 C（同时受 S 与 U 驱动）
    lam_h = np.exp(-0.05 + 0.62 * s_true)
    h_next = rng.poisson(lam_h)
    log_c_next = 8.25 + 0.60 * s_true + 0.85 * u_access + rng.normal(0.0, 0.40, size=n)
    c_next = np.exp(log_c_next)

    # 2/3 训练，1/3 留出评估（两模型使用完全相同的特征集，均不含群体变量 grp_b）
    idx_tr = np.arange(0, 40000)
    idx_te = np.arange(40000, n)
    X_all = np.column_stack([np.ones(n), x_diag, x_biom, x_prev_cost])

    # 模型 1：费用代理标签模型（预测 log_c_next）
    beta_cost = np.linalg.lstsq(X_all[idx_tr], log_c_next[idx_tr], rcond=None)[0]
    score_cost = X_all[idx_te] @ beta_cost

    # 模型 2：健康需求标签模型（预测 log(1 + h_next)）
    beta_health = np.linalg.lstsq(X_all[idx_tr], np.log1p(h_next[idx_tr]), rcond=None)[0]
    score_health = X_all[idx_te] @ beta_health

    g_te = grp_b[idx_te]
    h_te = h_next[idx_te]
    c_te = c_next[idx_te]

    pct_cost = 100.0 * (np.argsort(np.argsort(score_cost)) + 0.5) / len(score_cost)
    pct_health = 100.0 * (np.argsort(np.argsort(score_health)) + 0.5) / len(score_health)
    pct_ideal = 100.0 * (np.argsort(np.argsort(lam_h[idx_te])) + 0.5) / len(g_te)

    # 按费用代理风险百分位分段计算平均慢病数与 95% CI
    edges = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 97, 100], dtype=float)
    mids = 0.5 * (edges[:-1] + edges[1:])
    h_a, h_b, se_a, se_b = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        ma = (pct_cost >= lo) & (pct_cost < hi) & (g_te == 0)
        mb = (pct_cost >= lo) & (pct_cost < hi) & (g_te == 1)
        h_a.append(h_te[ma].mean())
        h_b.append(h_te[mb].mean())
        se_a.append(h_te[ma].std(ddof=1) / np.sqrt(ma.sum()))
        se_b.append(h_te[mb].std(ddof=1) / np.sqrt(mb.sum()))
    h_a, h_b, se_a, se_b = map(np.array, (h_a, h_b, se_a, se_b))

    top3_cost = pct_cost >= 97.0
    top3_health = pct_health >= 97.0
    h_a_97 = float(h_te[top3_cost & (g_te == 0)].mean())
    h_b_97 = float(h_te[top3_cost & (g_te == 1)].mean())
    c_a_97 = float(c_te[top3_cost & (g_te == 0)].mean())
    c_b_97 = float(c_te[top3_cost & (g_te == 1)].mean())
    mid_mask = (pct_cost >= 45.0) & (pct_cost < 55.0)
    c_a_50 = float(c_te[mid_mask & (g_te == 0)].mean())
    c_b_50 = float(c_te[mid_mask & (g_te == 1)].mean())

    share_b_cost_97 = float(g_te[top3_cost].mean())
    share_b_health_97 = float(g_te[top3_health].mean())
    share_b_cost_55 = float(g_te[pct_cost >= 55.0].mean())
    share_b_health_55 = float(g_te[pct_health >= 55.0].mean())

    th_grid = np.array([50, 55, 65, 75, 85, 90, 95, 97], dtype=float)
    frac_cost_curve = [100.0 * g_te[pct_cost >= th].mean() for th in th_grid]
    frac_health_curve = [100.0 * g_te[pct_health >= th].mean() for th in th_grid]
    frac_ideal_curve = [100.0 * g_te[pct_ideal >= th].mean() for th in th_grid]
    share_b_ideal_97 = frac_ideal_curve[-1] / 100.0

    print(
        f"[N31-proxy-label] 留出集 n={len(g_te)}（弱势组 B 占 {100*g_te.mean():.1f}%）；"
        f"中位风险区间(45-55%)均值费用 A={c_a_50:.0f}, B={c_b_50:.0f}；"
        f"费用模型 >=97 百分位：均值费用 A={c_a_97:.0f}, B={c_b_97:.0f}，"
        f"均值慢病数 B={h_b_97:.2f} vs A={h_a_97:.2f}（高出 {100*(h_b_97/h_a_97 - 1):.1f}%）；"
        f">=97 百分位弱势组占比：费用代理模型 {100*share_b_cost_97:.1f}%，"
        f"健康标签模型 {100*share_b_health_97:.1f}%，理想无偏基准 {100*share_b_ideal_97:.1f}%；"
        f">=55 百分位弱势组占比：费用模型 {100*share_b_cost_55:.1f}% vs 健康标签模型 {100*share_b_health_55:.1f}%"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.25), gridspec_kw={"width_ratios": [1.06, 1.0]})

    # 左图：费用代理风险分位 vs 实际活跃慢病数（同分不同病情）
    ax = axes[0]
    ymax_a = max(h_b[-1] + 1.96 * se_b[-1], 5.0) * 1.15
    ax.fill_between(mids, h_b - 1.96 * se_b, h_b + 1.96 * se_b, color=sp.CONTRAST, alpha=0.18)
    ax.fill_between(mids, h_a - 1.96 * se_a, h_a + 1.96 * se_a, color=sp.FOCAL, alpha=0.18)
    ax.plot(mids, h_b, "-o", ms=3.4, color=sp.CONTRAST, lw=1.6, label="弱势群体 B（就医受限）")
    ax.plot(mids, h_a, "-s", ms=3.1, color=sp.FOCAL, lw=1.5, label="优势群体 A")
    ax.axvline(55, color=sp.CONTEXT, ls="--", lw=0.9)
    ax.axvline(97, color=sp.INK, ls=":", lw=1.1)
    ax.text(56.8, ymax_a * 0.94, "55% 筛查线", ha="left", va="top", fontsize=6.3, color=sp.INK2)
    ax.text(95.2, ymax_a * 0.94, "97% 自动纳入", ha="right", va="top", fontsize=6.3, color=sp.INK)

    ax.annotate(
        f"第 97 百分位以上：\nB 组 {h_b_97:.2f} 种 vs A 组 {h_a_97:.2f} 种\n（病情高出 {100*(h_b_97/h_a_97-1):.0f}%）",
        xy=(98.5, h_b[-1]), xytext=(16, ymax_a * 0.56),
        fontsize=6.4, color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.85, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=2.0),
    )
    ax.set_xlim(0, 102)
    ax.set_ylim(0, ymax_a)
    ax.set_xlabel("费用代理模型预测风险百分位（%）")
    ax.set_ylabel("次年平均活跃慢病数（种）")
    ax.set_title("A. 费用代理排序下的“同分不同病情”", loc="left")
    ax.legend(loc="upper left", fontsize=6.4)

    # 右图：不同风险切点以上的高危队列中，弱势群体 B 占比对比
    ax = axes[1]
    ymax_b = max(frac_ideal_curve[-1], frac_health_curve[-1]) * 1.24
    ax.axhline(100 * g_te.mean(), color=sp.CONTEXT, ls=":", lw=0.95, label=f"总人群占比 ({100*g_te.mean():.1f}%)")
    ax.plot(th_grid, frac_cost_curve, "-s", ms=3.6, color=sp.FOCAL, lw=1.5, label="费用代理标签模型")
    ax.plot(th_grid, frac_health_curve, "-o", ms=3.6, color=sp.CONTRAST, lw=1.6, label="改用健康需求标签")
    ax.plot(th_grid, frac_ideal_curve, "--^", ms=3.4, color=sp.GREEN, lw=1.4, label="理想无偏病情基准")
    ax.axvline(97, color=sp.INK, ls=":", lw=0.9)

    ax.annotate(
        f"97% 切点入选占比：\n{100*share_b_cost_97:.1f}% → {100*share_b_health_97:.1f}%",
        xy=(97, 100 * share_b_health_97), xytext=(56, ymax_b * 0.53),
        fontsize=6.5, color=sp.CONTRAST, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.9, connectionstyle="arc3,rad=-0.08"),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=2.0),
    )
    ax.set_xlim(48, 100.5)
    ax.set_ylim(6, ymax_b)
    ax.set_xlabel("高危管理入选风险百分位切点（%）")
    ax.set_ylabel("入选高危队列中弱势群体 B 占比（%）")
    ax.set_title("B. 更换结局标签对弱势群体入选比例的影响", loc="left")
    ax.legend(loc="upper left", fontsize=6.3)

    fig.tight_layout(w_pad=1.4)
    sp.save(fig, OUT / "N31-proxy-label")


def _solve_calibrated_normal_lp(target_prev, target_c):
    """求线性预测子 L ~ N(mu, sigma^2)，使完全校准时 E[expit(L)] = target_prev 且精确 c 统计量 = target_c。"""
    z, w = np.polynomial.hermite.hermgauss(80)
    z = z * np.sqrt(2.0)
    w = w / np.sqrt(np.pi)

    def mu_for_sigma(sigma):
        return brentq(lambda mu: float(np.sum(w * expit(mu + sigma * z)) - target_prev), -15.0, 15.0)

    def c_for_sigma(sigma):
        mu = mu_for_sigma(sigma)
        p = expit(mu + sigma * z)
        w1 = w * p / target_prev
        w0 = w * (1.0 - p) / (1.0 - target_prev)
        cdf0 = np.cumsum(w0) - 0.5 * w0
        return float(np.sum(w1 * cdf0))

    sigma = brentq(lambda s: c_for_sigma(s) - target_c, 0.05, 6.0)
    mu = mu_for_sigma(sigma)
    return mu, sigma, z, w


def fig_impossibility():
    """N31-impossibility：两组患病率不同且均完全校准、区分度相同时的灵敏度与假阳性率。"""
    prev_a, prev_b, target_c = 0.10, 0.30, 0.80
    mu_a, sig_a, _, _ = _solve_calibrated_normal_lp(prev_a, target_c)
    mu_b, sig_b, _, _ = _solve_calibrated_normal_lp(prev_b, target_c)

    u = np.linspace(-8.0, 8.0, 4001)
    du = u[1] - u[0]
    phi_u = norm.pdf(u)

    def metrics_at(pt, mu, sig, prev):
        lp_grid = mu + sig * u
        p_grid = expit(lp_grid)
        pos = p_grid >= pt
        tp = float(np.sum(phi_u[pos] * p_grid[pos]) * du)
        fp = float(np.sum(phi_u[pos] * (1.0 - p_grid[pos])) * du)
        tpr = tp / prev
        fpr = fp / (1.0 - prev)
        ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        return tpr, fpr, ppv

    pt_focus = 0.20
    tpr_a20, fpr_a20, ppv_a20 = metrics_at(pt_focus, mu_a, sig_a, prev_a)
    tpr_b20, fpr_b20, ppv_b20 = metrics_at(pt_focus, mu_b, sig_b, prev_b)

    pt_grid = np.linspace(0.05, 0.50, 91)
    tpr_a, fpr_a, ppv_a = [], [], []
    tpr_b, fpr_b, ppv_b = [], [], []
    for pt in pt_grid:
        ta, fa, va = metrics_at(pt, mu_a, sig_a, prev_a)
        tb, fb, vb = metrics_at(pt, mu_b, sig_b, prev_b)
        tpr_a.append(ta); fpr_a.append(fa); ppv_a.append(va)
        tpr_b.append(tb); fpr_b.append(fb); ppv_b.append(vb)
    tpr_a, fpr_a, ppv_a = map(np.array, (tpr_a, fpr_a, ppv_a))
    tpr_b, fpr_b, ppv_b = map(np.array, (tpr_b, fpr_b, ppv_b))

    print(
        f"[N31-impossibility] 均完美校准且 c={target_c:.2f}："
        f"组 A(prev=10%): mu={mu_a:.3f}, sigma={sig_a:.3f}；组 B(prev=30%): mu={mu_b:.3f}, sigma={sig_b:.3f}；"
        f"共同阈值 pt=20%：组 A TPR={100*tpr_a20:.1f}%, FPR={100*fpr_a20:.1f}%, FNR={100*(1-tpr_a20):.1f}%, PPV={100*ppv_a20:.1f}%；"
        f"组 B TPR={100*tpr_b20:.1f}%, FPR={100*fpr_b20:.1f}%, FNR={100*(1-tpr_b20):.1f}%, PPV={100*ppv_b20:.1f}%；"
        f"FPR 比值(B/A)={fpr_b20/fpr_a20:.2f} 倍"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.25), gridspec_kw={"width_ratios": [1.0, 1.08]})

    # 左图：两组完全校准模型的预测风险密度分布与共同阈值 pt=20%
    ax = axes[0]
    p_x = np.linspace(0.006, 0.85, 500)
    lp_x = logit(p_x)
    jac = 1.0 / (p_x * (1.0 - p_x))
    dens_a = norm.pdf(lp_x, mu_a, sig_a) * jac / 100  # 横轴为百分数
    dens_b = norm.pdf(lp_x, mu_b, sig_b) * jac / 100

    ax.plot(100 * p_x, dens_a, color=sp.FOCAL, lw=1.6, label=r"低患病率组 A（$\pi_A=10\%$，$c=0.80$）")
    ax.plot(100 * p_x, dens_b, color=sp.CONTRAST, lw=1.6, label=r"高患病率组 B（$\pi_B=30\%$，$c=0.80$）")
    mask_hi = p_x >= pt_focus
    ax.fill_between(100 * p_x[mask_hi], 0, dens_a[mask_hi], color=sp.FOCAL, alpha=0.16)
    ax.fill_between(100 * p_x[mask_hi], 0, dens_b[mask_hi], color=sp.CONTRAST, alpha=0.16)
    ax.axvline(100 * pt_focus, color=sp.INK, ls="--", lw=1.0)
    ax.text(100 * pt_focus + 1.5, 0.75 * float(dens_a.max()), r"共同阈值 $p_t=20\%$", fontsize=6.5, color=sp.INK, va="top")

    ax.text(
        0.97, 0.43,
        f"在 $p_t = 20\\%$ 处（均完全校准）：\n"
        f"组 A：灵敏度 {100*tpr_a20:.1f}%，FPR {100*fpr_a20:.1f}%\n"
        f"组 B：灵敏度 {100*tpr_b20:.1f}%，FPR {100*fpr_b20:.1f}%",
        transform=ax.transAxes, ha="right", va="center", fontsize=6.3, color=sp.INK,
        bbox=dict(fc="white", ec=sp.GRID, lw=0.6, pad=2.5),
    )
    ax.set_xlim(0, 82)
    ax.set_ylim(0, 1.12 * float(dens_a.max()))
    ax.set_xlabel(r"模型预测风险 $\hat{p}$（%）")
    ax.set_ylabel("概率密度")
    ax.set_title("A. 两组完全校准的风险分布右移", loc="left")
    ax.legend(loc="upper right", fontsize=6.2)

    # 右图：各决策阈值下的灵敏度（TPR）与假阳性率（FPR）分离
    ax = axes[1]
    ax.plot(100 * pt_grid, 100 * tpr_b, color=sp.CONTRAST, lw=1.7, ls="-", label="组 B 灵敏度（TPR）")
    ax.plot(100 * pt_grid, 100 * tpr_a, color=sp.FOCAL, lw=1.6, ls="-", label="组 A 灵敏度（TPR）")
    ax.plot(100 * pt_grid, 100 * fpr_b, color=sp.CONTRAST, lw=1.5, ls="--", label="组 B 假阳性率（FPR）")
    ax.plot(100 * pt_grid, 100 * fpr_a, color=sp.FOCAL, lw=1.4, ls="--", label="组 A 假阳性率（FPR）")
    ax.axvline(100 * pt_focus, color=sp.INK2, ls=":", lw=0.9)

    ax.scatter([20, 20], [100 * tpr_b20, 100 * tpr_a20], s=22, color=[sp.CONTRAST, sp.FOCAL], zorder=5)
    ax.scatter([20, 20], [100 * fpr_b20, 100 * fpr_a20], s=22, marker="D", color=[sp.CONTRAST, sp.FOCAL], zorder=5)

    ax.annotate(
        "", xy=(20, 100 * fpr_b20), xytext=(20, 100 * fpr_a20),
        arrowprops=dict(arrowstyle="<->", color=sp.INK, lw=0.9),
    )
    ax.annotate(
        f"FPR 达 {fpr_b20/fpr_a20:.1f} 倍\n({100*fpr_b20:.1f}% vs {100*fpr_a20:.1f}%)",
        xy=(20, 26.5), xytext=(28.5, 42.0),
        fontsize=6.3, color=sp.INK, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.75, connectionstyle="arc3,rad=0.10"),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=1.8),
    )

    ax.set_xlim(5, 50)
    ax.set_ylim(0, 102)
    ax.set_xlabel(r"决策阈值 $p_t$（%）")
    ax.set_ylabel("比例（%）")
    ax.set_title("B. 校准一致时高患病率组必然 FPR 更高、FNR 更低", loc="left")
    ax.legend(loc="upper right", fontsize=6.1)

    fig.tight_layout(w_pad=1.3)
    sp.save(fig, OUT / "N31-impossibility")


def fig_subgroup_dca(seed=3103):
    """N31-subgroup-dca：亚组净获益决策曲线与资源约束下的 Pareto 前沿。"""
    rng = np.random.default_rng(seed)
    n_dev, n_val = 80000, 100000

    def sim_cohort(n):
        g = rng.binomial(1, 0.20, size=n)
        x1 = rng.normal(0.0, 1.0, size=n)
        x2 = rng.normal(0.0, 1.0, size=n)
        lp_true = -4.10 + 1.00 * x1 + 0.70 * x2 + 1.45 * g
        y = rng.binomial(1, expit(lp_true))
        return g, x1, x2, y

    g_tr, x1_tr, x2_tr, y_tr = sim_cohort(n_dev)
    g_va, x1_va, x2_va, y_va = sim_cohort(n_val)

    m_with = sm.Logit(y_tr, np.column_stack([np.ones(n_dev), x1_tr, x2_tr, g_tr])).fit(disp=0)
    m_nosa = sm.Logit(y_tr, np.column_stack([np.ones(n_dev), x1_tr, x2_tr])).fit(disp=0)

    p_with = m_with.predict(np.column_stack([np.ones(n_val), x1_va, x2_va, g_va]))
    p_nosa = m_nosa.predict(np.column_stack([np.ones(n_val), x1_va, x2_va]))

    lam = 0.60
    pt_star = 0.15
    mask_a = g_va == 0
    mask_b = g_va == 1
    prev_a = float(y_va[mask_a].mean())
    prev_b = float(y_va[mask_b].mean())
    prev_all = float(y_va.mean())

    def calc_snb(y, p, pt, lam_val=lam):
        n_loc = len(y)
        prev = y.mean()
        pred = p >= pt
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        nb = (tp - (pt / (1.0 - pt)) * fp) / n_loc
        return 10000.0 * (1.0 - prev + lam_val * nb)

    pt_grid = np.linspace(0.05, 0.35, 61)
    snb_a_with = np.array([calc_snb(y_va[mask_a], p_with[mask_a], t) for t in pt_grid])
    snb_a_nosa = np.array([calc_snb(y_va[mask_a], p_nosa[mask_a], t) for t in pt_grid])
    snb_b_with = np.array([calc_snb(y_va[mask_b], p_with[mask_b], t) for t in pt_grid])
    snb_b_nosa = np.array([calc_snb(y_va[mask_b], p_nosa[mask_b], t) for t in pt_grid])

    base_a = 10000.0 * (1.0 - prev_a)
    base_b = 10000.0 * (1.0 - prev_b)
    snb_a_w15 = calc_snb(y_va[mask_a], p_with[mask_a], pt_star)
    snb_a_n15 = calc_snb(y_va[mask_a], p_nosa[mask_a], pt_star)
    snb_b_w15 = calc_snb(y_va[mask_b], p_with[mask_b], pt_star)
    snb_b_n15 = calc_snb(y_va[mask_b], p_nosa[mask_b], pt_star)
    cov_unconstrained = float((p_with >= pt_star).mean())

    def pareto_under_cap(cap):
        w_a = mask_a.mean()
        w_b = mask_b.mean()
        p_a_sorted = np.sort(p_with[mask_a])[::-1]
        p_b_arr = p_with[mask_b]
        y_a_arr = y_va[mask_a]
        y_b_arr = y_va[mask_b]

        pts_overall, pts_b, tb_list, ta_list = [], [], [], []
        tb_candidates = np.linspace(pt_star, 0.55, 220)
        w_star = pt_star / (1.0 - pt_star)
        for tb in tb_candidates:
            cov_b = float((p_b_arr >= tb).mean())
            rem_cov_a = (cap - w_b * cov_b) / w_a
            if rem_cov_a < 0.0 or rem_cov_a > 1.0:
                continue
            k_a = int(round(rem_cov_a * len(p_a_sorted)))
            ta = 1.01 if k_a <= 0 else (0.0 if k_a >= len(p_a_sorted) else float(p_a_sorted[k_a - 1]))
            pred_a = p_with[mask_a] >= ta
            pred_b = p_b_arr >= tb
            nb_a = (np.sum(pred_a & (y_a_arr == 1)) - w_star * np.sum(pred_a & (y_a_arr == 0))) / len(y_a_arr)
            nb_b = (np.sum(pred_b & (y_b_arr == 1)) - w_star * np.sum(pred_b & (y_b_arr == 0))) / len(y_b_arr)
            sb_a = 10000.0 * (1.0 - prev_a + lam * nb_a)
            sb_b = 10000.0 * (1.0 - prev_b + lam * nb_b)
            pts_overall.append(w_a * sb_a + w_b * sb_b)
            pts_b.append(sb_b)
            tb_list.append(tb)
            ta_list.append(ta)

        pts_overall = np.array(pts_overall)
        pts_b = np.array(pts_b)
        tb_list = np.array(tb_list)
        ta_list = np.array(ta_list)
        order = np.argsort(-pts_b)
        p_idx = []
        best_ov = -np.inf
        for i in order:
            if pts_overall[i] > best_ov + 1e-9:
                p_idx.append(i)
                best_ov = pts_overall[i]
        p_idx = np.array(p_idx)
        return pts_overall[p_idx], pts_b[p_idx], tb_list[p_idx], ta_list[p_idx]

    ov_3, sb_3, tb_3, ta_3 = pareto_under_cap(0.03)
    ov_5, sb_5, tb_5, ta_5 = pareto_under_cap(0.05)

    i_util_3, i_eq_3 = int(np.argmax(ov_3)), int(np.argmax(sb_3))
    i_util_5, i_eq_5 = int(np.argmax(ov_5)), int(np.argmax(sb_5))
    ov_un = mask_a.mean() * snb_a_w15 + mask_b.mean() * snb_b_w15

    print(
        f"[N31-subgroup-dca] 验证集 n={n_val}：事件率 A={100*prev_a:.2f}%, B={100*prev_b:.2f}%, 总={100*prev_all:.2f}%；"
        f"不治疗基线 sNB(每万人)：A={base_a:.1f}, B={base_b:.1f}（初始差距 {base_a-base_b:.1f}）；"
        f"pt*=15%, lambda=0.60：含敏感属性模型 sNB_A={snb_a_w15:.1f}, sNB_B={snb_b_w15:.1f}（差距缩至 {snb_a_w15-snb_b_w15:.1f}，缩小 {(base_a-base_b)-(snb_a_w15-snb_b_w15):.1f}）；"
        f"不含敏感属性模型 sNB_A={snb_a_n15:.1f}, sNB_B={snb_b_n15:.1f}（B 组损失 {snb_b_w15-snb_b_n15:.1f}）；"
        f"无约束最优：总={ov_un:.1f}, B={snb_b_w15:.1f}，干预覆盖率={100*cov_unconstrained:.1f}%；"
        f"3% 容量前沿：效率最优(总 {ov_3[i_util_3]:.1f}, B {sb_3[i_util_3]:.1f}, tb={100*tb_3[i_util_3]:.1f}%, ta={100*ta_3[i_util_3]:.1f}%) "
        f"vs 公平优先(总 {ov_3[i_eq_3]:.1f}, B {sb_3[i_eq_3]:.1f}, tb={100*tb_3[i_eq_3]:.1f}%, ta={100*ta_3[i_eq_3]:.1f}%)，"
        f"总 sNB 仅降 {ov_3[i_util_3]-ov_3[i_eq_3]:.1f}，B 组提升 {sb_3[i_eq_3]-sb_3[i_util_3]:.1f}；"
        f"5% 容量前沿：效率最优(总 {ov_5[i_util_5]:.1f}, B {sb_5[i_util_5]:.1f}) vs 公平优先(总 {ov_5[i_eq_5]:.1f}, B {sb_5[i_eq_5]:.1f})，"
        f"总 sNB 降 {ov_5[i_util_5]-ov_5[i_eq_5]:.1f}，B 组提升 {sb_5[i_eq_5]-sb_5[i_util_5]:.1f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35), gridspec_kw={"width_ratios": [1.06, 1.0]})

    # 左图：亚组净获益（sNB）决策曲线
    ax = axes[0]
    ax.axhline(base_a, color=sp.FOCAL, ls=":", lw=0.95, alpha=0.8)
    ax.axhline(base_b, color=sp.CONTRAST, ls=":", lw=0.95, alpha=0.8)
    ax.plot(100 * pt_grid, snb_a_with, color=sp.FOCAL, lw=1.6, ls="-", label="优势组 A：含敏感属性")
    ax.plot(100 * pt_grid, snb_a_nosa, color=sp.FOCAL, lw=1.2, ls="--", alpha=0.85, label="优势组 A：不含敏感属性")
    ax.plot(100 * pt_grid, snb_b_with, color=sp.CONTRAST, lw=1.7, ls="-", label="弱势组 B：含敏感属性")
    ax.plot(100 * pt_grid, snb_b_nosa, color=sp.CONTRAST, lw=1.3, ls="--", alpha=0.85, label="弱势组 B：不含敏感属性")
    ax.axvline(100 * pt_star, color=sp.INK2, ls="-.", lw=0.85)
    ax.text(100 * pt_star + 0.6, 9840, r"$p_t^*=15\%$", fontsize=6.4, color=sp.INK2, va="top")

    ax.scatter([15, 15], [snb_b_w15, snb_b_n15], s=22, color=sp.CONTRAST, zorder=5)
    ax.annotate(
        f"省略敏感属性使\nB 组少获益 {snb_b_w15-snb_b_n15:.0f}/万人",
        xy=(15, snb_b_n15), xytext=(19.8, 9160),
        fontsize=6.2, color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.85),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=1.8),
    )
    ax.text(34.3, base_a - 20, f"A 不治疗 ({base_a:.0f})", ha="right", va="top", fontsize=6.0, color=sp.FOCAL)
    ax.text(34.3, base_b - 12, f"B 不治疗 ({base_b:.0f})", ha="right", va="top", fontsize=6.0, color=sp.CONTRAST)

    ax.set_xlim(5, 35)
    ax.set_ylim(8890, 9875)
    ax.set_xlabel(r"决策阈值 $p_t$（%）")
    ax.set_ylabel("亚组净获益 sNB（每万人真阴性当量）")
    ax.set_title("A. 亚组净获益决策曲线（点线为不治疗）", loc="left")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.58), fontsize=6.0, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

    # 右图：资源容量受限（3% 与 5%）下的 Pareto 前沿
    ax = axes[1]
    ax.plot(ov_5, sb_5, "-", color=sp.FOCAL, lw=1.7, label="干预容量上限 5%")
    ax.plot(ov_3, sb_3, "-", color=sp.CONTRAST, lw=1.7, label="干预容量上限 3%")
    ax.scatter([ov_5[i_util_5]], [sb_5[i_util_5]], s=34, marker="o", color=sp.FOCAL, zorder=5)
    ax.scatter([ov_5[i_eq_5]], [sb_5[i_eq_5]], s=38, marker="s", color=sp.FOCAL, edgecolors=sp.INK, lw=0.6, zorder=6)
    ax.scatter([ov_3[i_util_3]], [sb_3[i_util_3]], s=34, marker="o", color=sp.CONTRAST, zorder=5)
    ax.scatter([ov_3[i_eq_3]], [sb_3[i_eq_3]], s=38, marker="s", color=sp.CONTRAST, edgecolors=sp.INK, lw=0.6, zorder=6)
    ax.scatter([ov_un], [snb_b_w15], s=54, marker="*", color=sp.GREEN, zorder=7, label="无容量约束最优")

    ax.annotate(
        f"3% 效率最优\n(总 {ov_3[i_util_3]:.1f}, B {sb_3[i_util_3]:.1f})",
        xy=(ov_3[i_util_3], sb_3[i_util_3]), xytext=(9595.3, 9137.5),
        fontsize=6.1, color=sp.CONTRAST, va="center",
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8, connectionstyle="arc3,rad=0.10"),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.4, pad=1.5),
    )
    ax.annotate(
        f"3% 公平优先\n(总 {ov_3[i_eq_3]:.1f}, B {sb_3[i_eq_3]:.1f})",
        xy=(ov_3[i_eq_3], sb_3[i_eq_3]), xytext=(9592.4, 9150.2),
        fontsize=6.1, color=sp.CONTRAST, va="center",
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.4, pad=1.5),
    )
    ax.annotate(
        f"无约束最优\n(总 {ov_un:.1f}, B {snb_b_w15:.1f})",
        xy=(ov_un, snb_b_w15), xytext=(9593.0, 9156.8),
        fontsize=6.1, color=sp.GREEN, va="center",
        arrowprops=dict(arrowstyle="->", color=sp.GREEN, lw=0.8, connectionstyle="arc3,rad=-0.06"),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.4, pad=1.5),
    )
    ax.set_xlim(9591.3, 9601.5)
    ax.set_ylim(9126.5, 9159.0)
    ax.set_xlabel("总人群加权净获益（每万人真阴性当量）")
    ax.set_ylabel("弱势亚组 B 净获益（每万人真阴性当量）")
    ax.set_title("B. 稀缺资源约束下的效率与公平 Pareto 前沿", loc="left")
    ax.legend(loc="lower right", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    fig.tight_layout(w_pad=1.6)
    sp.save(fig, OUT / "N31-subgroup-dca")


def _fit_ridge_logit(X, y, l2=1e-3):
    """带微小 L2 惩罚的 logistic 回归，保证小样本二次校准曲线稳定收敛且无告警。"""
    p = X.shape[1]
    pen_mask = np.ones(p)
    pen_mask[0] = 0.0  # 不惩罚截距

    def obj_and_grad(w):
        z = np.clip(X @ w, -30.0, 30.0)
        pr = expit(z)
        nll = np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * l2 * np.sum(pen_mask * w ** 2)
        grad = X.T @ (pr - y) + l2 * pen_mask * w
        return nll, grad

    res = minimize(obj_and_grad, np.zeros(p), jac=True, method="BFGS")
    return res.x


def fig_subgroup_samplesize(seed=3104):
    """N31-subgroup-samplesize：亚组样本量对 O/E 区间宽度及平滑校准曲线稳定性的影响。"""
    n_grid = np.linspace(100, 4000, 300)
    prevs = [(0.05, sp.CONTRAST, r"$\pi_g = 5\%$"), (0.10, sp.FOCAL, r"$\pi_g = 10\%$"), (0.20, sp.GREEN, r"$\pi_g = 20\%$")]

    def oe_ci_width(n, pi):
        se = np.sqrt((1.0 - pi) / (n * pi))
        return np.exp(1.96 * se) - np.exp(-1.96 * se)

    w_n300_p10 = float(oe_ci_width(300, 0.10))
    se_n300_p10 = np.sqrt(0.9 / 30.0)
    ci_lo_300, ci_hi_300 = float(np.exp(-1.96 * se_n300_p10)), float(np.exp(1.96 * se_n300_p10))

    n_for_w02_p10 = int(np.ceil(brentq(lambda x: oe_ci_width(x, 0.10) - 0.20, 100, 50000)))
    n_for_w04_p10 = int(np.ceil(brentq(lambda x: oe_ci_width(x, 0.10) - 0.40, 100, 50000)))
    n_for_w02_p20 = int(np.ceil(brentq(lambda x: oe_ci_width(x, 0.20) - 0.20, 100, 50000)))
    n_for_w02_p05 = int(np.ceil(brentq(lambda x: oe_ci_width(x, 0.05) - 0.20, 100, 50000)))

    rng = np.random.default_rng(seed)
    mu_cal, sig_cal, _, _ = _solve_calibrated_normal_lp(0.15, 0.78)
    p_eval = np.linspace(0.02, 0.65, 120)
    lp_eval = logit(p_eval)
    X_ev = np.column_stack([np.ones(len(lp_eval)), lp_eval, (lp_eval - mu_cal) ** 2])

    def sim_cal_curves(n_sub, n_rep=40):
        curves, slopes = [], []
        for _ in range(n_rep):
            lp = rng.normal(mu_cal, sig_cal, size=n_sub)
            p = expit(lp)
            y = rng.binomial(1, p)
            w_lin = _fit_ridge_logit(np.column_stack([np.ones(n_sub), lp]), y, l2=1e-6)
            slopes.append(float(w_lin[1]))
            X_poly = np.column_stack([np.ones(n_sub), lp, (lp - mu_cal) ** 2])
            w_poly = _fit_ridge_logit(X_poly, y, l2=2e-2)
            curves.append(expit(X_ev @ w_poly))
        return np.array(curves), np.array(slopes)

    curves_200, slopes_200 = sim_cal_curves(200, n_rep=40)
    curves_1500, slopes_1500 = sim_cal_curves(1500, n_rep=40)

    idx_p20 = int(np.argmin(np.abs(p_eval - 0.20)))
    idx_p40 = int(np.argmin(np.abs(p_eval - 0.40)))
    span200_p20 = np.percentile(curves_200[:, idx_p20], [5, 95])
    span1500_p20 = np.percentile(curves_1500[:, idx_p20], [5, 95])
    span200_p40 = np.percentile(curves_200[:, idx_p40], [5, 95])
    span1500_p40 = np.percentile(curves_1500[:, idx_p40], [5, 95])

    print(
        f"[N31-subgroup-samplesize] O/E 精确 95% CI 宽度(真 O/E=1)："
        f"pi=10%, N=300(30 事件) -> 宽度 {w_n300_p10:.2f} (CI {ci_lo_300:.2f}-{ci_hi_300:.2f})；"
        f"达标宽度 0.20 需样本量：pi=20% -> {n_for_w02_p20}，pi=10% -> {n_for_w02_p10}，pi=5% -> {n_for_w02_p05}；"
        f"pi=10% 宽度 0.40 需 {n_for_w04_p10}；"
        f"模拟校准曲线(真完美校准, pi=15%, c=0.78, 40 次)："
        f"n=200(均 30 事件)斜率 5-95%={np.percentile(slopes_200, 5):.2f}-{np.percentile(slopes_200, 95):.2f}，"
        f"在 p=0.20 处曲线 5-95%={100*span200_p20[0]:.1f}%-{100*span200_p20[1]:.1f}%（宽 {100*(span200_p20[1]-span200_p20[0]):.1f} 个百分点），"
        f"在 p=0.40 处={100*span200_p40[0]:.1f}%-{100*span200_p40[1]:.1f}%（宽 {100*(span200_p40[1]-span200_p40[0]):.1f} 个百分点）；"
        f"n=1500(均 225 事件)斜率 5-95%={np.percentile(slopes_1500, 5):.2f}-{np.percentile(slopes_1500, 95):.2f}，"
        f"在 p=0.20 处={100*span1500_p20[0]:.1f}%-{100*span1500_p20[1]:.1f}%（宽 {100*(span1500_p20[1]-span1500_p20[0]):.1f} 个百分点），"
        f"在 p=0.40 处={100*span1500_p40[0]:.1f}%-{100*span1500_p40[1]:.1f}%（宽 {100*(span1500_p40[1]-span1500_p40[0]):.1f} 个百分点）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.25), gridspec_kw={"width_ratios": [1.06, 1.0]})

    # 左图：O/E 95% CI 宽度 vs 亚组样本量
    ax = axes[0]
    for pi, col, lab in prevs:
        ax.plot(n_grid, oe_ci_width(n_grid, pi), color=col, lw=1.6, label=lab)
    ax.axhline(0.20, color=sp.INK2, ls="--", lw=0.9)
    ax.axhline(0.40, color=sp.CONTEXT, ls=":", lw=0.9)
    ax.text(60, 0.185, "目标宽度 0.20", ha="left", va="top", fontsize=6.1, color=sp.INK2)
    ax.text(3980, 0.42, "宽松宽度 0.40", ha="right", va="bottom", fontsize=6.2, color=sp.CONTEXT)

    ax.scatter([300, n_for_w02_p10], [w_n300_p10, 0.20], s=26, color=sp.FOCAL, zorder=5)
    ax.annotate(
        f"$N_g=300$（30 事件）\nCI 宽 {w_n300_p10:.2f}（{ci_lo_300:.2f}–{ci_hi_300:.2f}）",
        xy=(300, w_n300_p10), xytext=(860, 0.96),
        fontsize=6.3, color=sp.FOCAL,
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.85),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=1.8),
    )
    ax.annotate(
        f"$N_g={n_for_w02_p10}$",
        xy=(n_for_w02_p10, 0.20), xytext=(n_for_w02_p10 - 540, 0.04),
        fontsize=6.3, color=sp.FOCAL,
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.8),
    )
    ax.set_xlim(0, 4100)
    ax.set_ylim(0, 1.45)
    ax.set_xlabel(r"亚组验证样本量 $N_g$")
    ax.set_ylabel(r"$O/E$ 比 95% 置信区间宽度（真值 $O/E = 1$）")
    ax.set_title(r"A. 不同亚组事件率下 $O/E$ 估计精密度", loc="left")
    ax.legend(loc="upper right", fontsize=6.5)

    # 右图：n=200 vs n=1500 模拟校准曲线叠加
    ax = axes[1]
    for i, c_row in enumerate(curves_200):
        ax.plot(100 * p_eval, 100 * c_row, color=sp.CONTRAST, lw=0.68, alpha=0.36,
                label=r"$N_g = 200$（均 30 事件，40 次）" if i == 0 else None)
    for i, c_row in enumerate(curves_1500):
        ax.plot(100 * p_eval, 100 * c_row, color=sp.FOCAL, lw=0.78, alpha=0.48,
                label=r"$N_g = 1{,}500$（均 225 事件，40 次）" if i == 0 else None)
    ax.plot([0, 68], [0, 68], color=sp.INK, ls="--", lw=1.25, label="理想校准线（45°）", zorder=10)

    ax.text(
        0.97, 0.06,
        f"在 $\\hat{{p}}=40\\%$ 处 5%–95% 摆动：\n"
        f"$N_g=200$：{100*span200_p40[0]:.0f}%–{100*span200_p40[1]:.0f}%\n"
        f"$N_g=1{{,}}500$：{100*span1500_p40[0]:.0f}%–{100*span1500_p40[1]:.0f}%",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.2, color=sp.INK,
        bbox=dict(fc="white", ec=sp.GRID, lw=0.6, pad=2.2),
    )
    ax.set_xlim(0, 66)
    ax.set_ylim(0, 68)
    ax.set_xlabel(r"模型预测风险 $\hat{p}$（%）")
    ax.set_ylabel("亚组平滑观测事件率（%）")
    ax.set_title("B. 完美校准模型在大小亚组中的抽样摆动", loc="left")
    ax.legend(loc="upper left", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    fig.tight_layout(w_pad=1.3)
    sp.save(fig, OUT / "N31-subgroup-samplesize")


def main():
    fig_proxy_label()
    fig_impossibility()
    fig_subgroup_dca()
    fig_subgroup_samplesize()
    print(f"全部图表已保存至 {OUT.resolve()}")


if __name__ == "__main__":
    main()
