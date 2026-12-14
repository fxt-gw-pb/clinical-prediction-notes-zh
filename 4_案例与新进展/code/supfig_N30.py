"""N30 第 30 章《从模型到临床：呈现、影响研究、实施与监测》统计图脚本。
运行：python3 supfig_N30.py
输出目录由环境变量 SUPFIG_OUT 指定（默认 figures/sup），同时保存 PDF 与 PNG。
图中引用的数字在运行时打印，正文与图注以打印结果为准。

N30-present            同一患者与人群在完整方程、评分表、图形化评分图与图标阵列中的呈现对比（30.2 节；Bonnett 2019 PBC 方程）
N30-drift-monitor      上线后模拟校准漂移下的区分度、O/E 比与动态校准曲线监测（30.6 节；模拟数据）
N30-window-tradeoff    固定滑窗长度与自适应窗的误报率-检出延迟权衡（30.6 节；蒙特卡罗模拟）
N30-update-strategies  不更新、定期更新、监测触发更新与持续更新在两类漂移下的对比（30.7 节；蒙特卡罗模拟）
"""
import os
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit, logit
from scipy.stats import chi2

for cand in [
    Path("scripts"),
    Path("../scripts"),
    (Path(__file__).resolve().parents[1] / "scripts"),
]:
    if (cand / "sci_palette.py").is_file():
        sys.path.insert(0, str(cand))
        break

import sci_palette as sp  # noqa: E402

sp.apply(font_size=8)
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 通用轻量统计函数
# ---------------------------------------------------------------------------
def fast_auc(y, p):
    """基于秩次的 c 统计量（AUC）。"""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=float)
    p_sorted = p[order]
    n = len(p)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and p_sorted[j + 1] == p_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    sum_r1 = ranks[y == 1].sum()
    return float((sum_r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fit_logit_recal(y, lp, weights=None, prior_prec=(0.0, 0.0)):
    """logistic 再校准：logit(P(Y=1)) = a + b * lp（可选样本权重与向 (0,1) 收缩的二次先验精度）。"""
    theta = np.array([0.0, 1.0], dtype=float)
    prior_mean = np.array([0.0, 1.0], dtype=float)
    P_prior = np.diag(prior_prec)
    X = np.column_stack([np.ones_like(lp), lp])
    w_obs = np.ones_like(lp, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    for _ in range(20):
        eta = np.clip(X @ theta, -18.0, 18.0)
        p = expit(eta)
        w = w_obs * np.maximum(p * (1.0 - p), 1e-8)
        grad = X.T @ (w_obs * (y - p)) - P_prior @ (theta - prior_mean)
        H = (X.T * w) @ X + P_prior + np.diag([1e-7, 1e-7])
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        theta += step
        if np.max(np.abs(step)) < 1e-6:
            break
    eta = np.clip(X @ theta, -18.0, 18.0)
    p = expit(eta)
    p0 = expit(np.clip(lp, -18.0, 18.0))
    eps = 1e-12
    ll1 = float(np.sum(w_obs * (y * np.log(np.clip(p, eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - p, eps, 1 - eps)))))
    ll0 = float(np.sum(w_obs * (y * np.log(np.clip(p0, eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - p0, eps, 1 - eps)))))
    lrt = max(0.0, 2.0 * (ll1 - ll0))
    return float(theta[0]), float(theta[1]), lrt


def local_logistic_cal_curve(y, p_hat, grid, bw=0.95):
    """局部线性 logistic 平滑校准曲线（消除 Nadaraya-Watson 尾部边界偏倚）。"""
    lp = logit(np.clip(p_hat, 1e-4, 1.0 - 1e-4))
    lp_grid = logit(np.clip(grid, 1e-4, 1.0 - 1e-4))
    obs = np.empty_like(grid, dtype=float)
    for k, g in enumerate(lp_grid):
        d = lp - g
        w = np.exp(-0.5 * (d / bw) ** 2)
        # 在局部点 g 拟合加权局部线性 logistic：eta(d) = c0 + c1 * d，则 g 处预测概率为 expit(c0)
        th = np.array([g, 1.0], dtype=float)
        Z = np.column_stack([np.ones_like(d), d])
        for _ in range(10):
            p = expit(np.clip(Z @ th, -15.0, 15.0))
            ww = w * np.maximum(p * (1.0 - p), 1e-7)
            grad = Z.T @ (w * (y - p))
            H = (Z.T * ww) @ Z + np.diag([1e-5, 1e-3])
            step = np.linalg.solve(H, grad)
            th += step
            if np.max(np.abs(step)) < 1e-5:
                break
        obs[k] = float(expit(th[0]))
    return grid, obs


def compute_ici(y, p_hat, bw=0.95):
    """基于局部线性 logistic 校准曲线的积分校准指数 ICI。"""
    q = np.linspace(0.02, 0.98, 25)
    knots = np.unique(np.quantile(p_hat, q))
    _, obs_k = local_logistic_cal_curve(y, p_hat, grid=knots, bw=bw)
    obs_hat = np.interp(p_hat, knots, obs_k)
    return float(np.mean(np.abs(obs_hat - p_hat)))


# ---------------------------------------------------------------------------
# 图 1（统计图）：N30-present
# ---------------------------------------------------------------------------
def pbc_full_risk(age, cirr, alb, chol, placebo):
    """Bonnett (2019) Box 2 原发性胆汁性肝硬化（PBC）Cox 完整方程。"""
    lp = (
        0.02 * (age - 54.8)
        + 1.06 * (cirr - 0.285)
        - 0.06 * (alb - 34.4)
        + 1.59 * (chol - 0.179)
        + 0.31 * placebo
    )
    r1 = 1.0 - 0.930 ** np.exp(lp)
    r3 = 1.0 - 0.759 ** np.exp(lp)
    return lp, r1, r3


def pbc_score_risk(age, cirr, alb, chol, placebo):
    """Bonnett (2019) Table 3a & Table 3b 评分表查表风险。"""
    age = np.asarray(age)
    ap = np.where(age < 35, -2, np.where(age < 55, -1, np.where(age < 65, 0, 1)))
    cp = np.where(np.asarray(cirr) == 1, 3, 0)
    alb = np.asarray(alb)
    alp = np.where(
        alb < 25.0, 2,
        np.where(alb < 30.0, 1,
        np.where(alb < 35.0, 0,
        np.where(alb < 40.0, -1,
        np.where(alb < 45.0, -2,
        np.where(alb < 50.0, -3, -4)))))
    )
    chp = np.where(np.asarray(chol) == 1, 5, 0)
    tp = np.where(np.asarray(placebo) == 1, 1, 0)
    pts = np.clip(ap + cp + alp + chp + tp, -6, 12)

    tbl_r1 = {
        -6: 0.008, -5: 0.011, -4: 0.014, -3: 0.020, -2: 0.027, -1: 0.036,
        0: 0.049, 1: 0.067, 2: 0.090, 3: 0.121, 4: 0.161, 5: 0.213,
        6: 0.280, 7: 0.361, 8: 0.458, 9: 0.566, 10: 0.681, 11: 0.790, 12: 0.881,
    }
    tbl_r3 = {
        -6: 0.029, -5: 0.040, -4: 0.054, -3: 0.073, -2: 0.098, -1: 0.131,
        0: 0.175, 1: 0.231, 2: 0.301, 3: 0.387, 4: 0.487, 5: 0.598,
        6: 0.712, 7: 0.818, 8: 0.902, 9: 0.958, 10: 0.987, 11: 0.997, 12: 1.000,
    }
    r1 = np.vectorize(tbl_r1.get)(pts)
    r3 = np.vectorize(tbl_r3.get)(pts)
    return pts, r1, r3


def fig_present(seed=3001):
    """N30-present：同一 PBC 风险模型在不同呈现形式下的输出差异与图标阵列沟通示例。"""
    rng = np.random.default_rng(seed)

    cases = [
        ("低危患者\n40岁/白蛋白42", 40.0, 0, 42.0, 0, 0),
        ("中危患者\n55岁/肝硬化", 55.0, 1, 34.4, 0, 0),
        ("高危患者\n55岁/硬化+淤积", 55.0, 1, 34.4, 1, 0),
    ]
    full_1y, score_1y, pts_list, chart_band = [], [], [], []
    for lbl, age, cirr, alb, chol, pla in cases:
        _, r1, _ = pbc_full_risk(age, cirr, alb, chol, pla)
        pts, sr1, _ = pbc_score_risk(age, cirr, alb, chol, pla)
        full_1y.append(float(r1))
        score_1y.append(float(sr1))
        pts_list.append(int(pts))
        if sr1 < 0.10:
            chart_band.append((0.0, 0.10, "0%–10%"))
        elif sr1 < 0.20:
            chart_band.append((0.10, 0.20, "10%–20%"))
        elif sr1 < 0.30:
            chart_band.append((0.20, 0.30, "20%–30%"))
        else:
            chart_band.append((0.30, 0.65, ">30%"))

    _, r1_aza, r3_aza = pbc_full_risk(55.0, 1, 34.4, 1, 0)
    _, r1_pla, r3_pla = pbc_full_risk(55.0, 1, 34.4, 1, 1)
    arr_1y = float(r1_pla - r1_aza)
    rrr_1y = float((r1_pla - r1_aza) / r1_pla)

    n_sim = 500
    age_s = np.clip(rng.normal(54.8, 10.6, n_sim), 25.0, 78.0)
    alb_s = np.clip(rng.normal(34.4, 5.9, n_sim), 20.0, 56.5)
    cirr_s = rng.binomial(1, 0.285, n_sim)
    chol_s = rng.binomial(1, 0.179, n_sim)
    pla_s = rng.binomial(1, 0.473, n_sim)
    _, rf1, _ = pbc_full_risk(age_s, cirr_s, alb_s, chol_s, pla_s)
    _, rs1, _ = pbc_score_risk(age_s, cirr_s, alb_s, chol_s, pla_s)
    abs_err = np.abs(rs1 - rf1)
    mae = float(np.mean(abs_err))
    max_err = float(np.max(abs_err))
    p95_err = float(np.percentile(abs_err, 95))

    print(
        f"[N30-present] 3 位代表患者 1 年死亡风险（完整方程 vs 评分表）："
        f"低危 {full_1y[0]:.1%} vs {score_1y[0]:.1%} ({pts_list[0]}分)；"
        f"中危 {full_1y[1]:.1%} vs {score_1y[1]:.1%} ({pts_list[1]}分)；"
        f"高危 {full_1y[2]:.1%} vs {score_1y[2]:.1%} ({pts_list[2]}分)；"
        f"高危患者安慰剂 vs 硫唑嘌呤 1 年风险：{r1_pla:.1%} vs {r1_aza:.1%}（ARR={arr_1y:.1%}，RRR={rrr_1y:.1%}，3 年 {r3_pla:.1%} vs {r3_aza:.1%}）；"
        f"500 例模拟患者评分表相对完整方程 1 年风险 MAE={mae:.1%}，P95误差={p95_err:.1%}，最大绝对误差={max_err:.1%}"
    )

    fig, axes = plt.subplots(1, 3, figsize=(7.45, 3.15), gridspec_kw={"width_ratios": [1.15, 1.15, 1.05]})

    ax = axes[0]
    x = np.arange(3)
    w = 0.28
    for i, (lo, hi, btxt) in enumerate(chart_band):
        ax.bar(x[i] + w, hi - lo, bottom=lo, width=w * 0.92, color=sp.ORANGE, alpha=0.25,
               edgecolor=sp.ORANGE, lw=0.8, hatch="///", label="图形化评分图区间" if i == 0 else None)
    ax.bar(x - w, full_1y, width=w * 0.92, color=sp.FOCAL, label="完整方程 / 网页计算器")
    ax.bar(x, score_1y, width=w * 0.92, color=sp.GREEN, label="评分表（取整）")

    for i in range(3):
        ax.text(x[i] - w, full_1y[i] + 0.015, f"{full_1y[i]:.0%}", ha="center", va="bottom", fontsize=6.4, color=sp.FOCAL, fontweight="bold")
        ax.text(x[i], score_1y[i] + 0.015, f"{score_1y[i]:.0%}", ha="center", va="bottom", fontsize=6.4, color=sp.GREEN, fontweight="bold")
        ax.text(x[i] + w, chart_band[i][1] + 0.015, chart_band[i][2], ha="center", va="bottom", fontsize=5.8, color="#A86000")

    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cases], fontsize=6.4)
    ax.set_ylim(0, 0.76)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_yticklabels(["0%", "20%", "40%", "60%"])
    ax.set_ylabel("预测 1 年死亡风险")
    ax.set_title("A. 三类呈现形式的输出对比", loc="left")
    ax.legend(loc="upper left", fontsize=6.0)

    ax = axes[1]
    ax.plot([0, 0.9], [0, 0.9], color=sp.INK2, ls="--", lw=0.9)
    ax.scatter(rf1, rs1, s=11, color=sp.FOCAL, alpha=0.52, edgecolors="none")
    ax.set_xlim(0, 0.88)
    ax.set_ylim(0, 0.88)
    ticks = [0, 0.2, 0.4, 0.6, 0.8]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(v*100)}%" for v in ticks])
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{int(v*100)}%" for v in ticks])
    ax.set_xlabel("完整方程预测 1 年死亡风险")
    ax.set_ylabel("评分表查表 1 年死亡风险")
    ax.set_title("B. 连续变量分段取整的近似误差", loc="left")
    ax.text(
        0.04, 0.95,
        f"500 例模拟患者\n平均绝对误差 = {mae:.1%}\n95% 分位误差 = {p95_err:.1%}\n最大绝对误差 = {max_err:.1%}",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.3, color=sp.INK,
        bbox=dict(fc="white", ec=sp.GRID, lw=0.6, pad=2.5),
    )

    ax = axes[2]
    n_death_aza = int(round(r1_aza * 100))   # 44
    n_death_pla = int(round(r1_pla * 100))   # 54
    n_saved = n_death_pla - n_death_aza      # 10
    for idx in range(100):
        row = idx // 10
        col = idx % 10
        if idx < n_death_aza:
            c = sp.CONTRAST
        elif idx < n_death_pla:
            c = sp.GREEN
        else:
            c = "#D8D6D0"
        rect = mpatches.FancyBboxPatch(
            (col + 0.12, 9 - row + 0.12), 0.72, 0.72,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor=c, edgecolor="white", linewidth=0.5,
        )
        ax.add_patch(rect)
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(-2.5, 10.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("C. 图标阵列沟通（每 100 名高危患者）", loc="left", pad=4)

    leg_items = [
        (sp.CONTRAST, f"治疗后仍死亡：{n_death_aza} 人（43.6%）"),
        (sp.GREEN, f"治疗避免死亡：{n_saved} 人（54.3%→43.6%）"),
        ("#D8D6D0", f"未治疗也存活：{100 - n_death_pla} 人（45.7%）"),
    ]
    for k, (col, txt) in enumerate(leg_items):
        yy = -0.62 - k * 0.72
        ax.add_patch(mpatches.Rectangle((0.0, yy - 0.22), 0.55, 0.46, facecolor=col, edgecolor="none"))
        ax.text(0.82, yy, txt, ha="left", va="center", fontsize=6.0, color=sp.INK)

    fig.tight_layout(w_pad=1.0)
    sp.save(fig, OUT / "N30-present")


# ---------------------------------------------------------------------------
# 图 2（统计图）：N30-drift-monitor
# ---------------------------------------------------------------------------
def fig_drift_monitor(seed=3002):
    """N30-drift-monitor：上线后校准漂移情景下区分度稳定但 O/E 与校准曲线恶化的监测对比。"""
    rng = np.random.default_rng(seed)
    n_months = 48
    m_per = 150
    drift_start = 18

    beta0 = -2.0
    beta = np.array([0.85, 0.70, 0.55, -0.45])

    months_arr, lp_all, p_all, y_all = [], [], [], []
    for t in range(1, n_months + 1):
        shift_x1 = 0.0 if t <= drift_start else 0.35 * min(1.0, (t - drift_start) / 24.0)
        X = rng.normal(0.0, 1.0, size=(m_per, 4))
        X[:, 0] += shift_x1
        lp_pred = beta0 + X @ beta
        p_pred = expit(lp_pred)

        if t <= drift_start:
            a_true, b_true = 0.0, 1.0
        else:
            frac = min(1.0, (t - drift_start) / 24.0)
            a_true = -0.82 * frac
            b_true = 1.0 - 0.14 * frac
        p_true = expit(a_true + b_true * lp_pred)
        y = rng.binomial(1, p_true)

        months_arr.append(np.full(m_per, t, dtype=int))
        lp_all.append(lp_pred)
        p_all.append(p_pred)
        y_all.append(y)

    months_all = np.concatenate(months_arr)
    lp_all = np.concatenate(lp_all)
    p_all = np.concatenate(p_all)
    y_all = np.concatenate(y_all)

    t_eval = np.arange(6, n_months + 1)
    auc_roll, oe_roll, oe_lo, oe_hi, pval_roll = [], [], [], [], []
    for t in t_eval:
        mask = (months_all >= t - 5) & (months_all <= t)
        yw, pw, lpw = y_all[mask], p_all[mask], lp_all[mask]
        auc_roll.append(fast_auc(yw, pw))
        O, E = float(yw.sum()), float(pw.sum())
        oe = O / E
        se_log = 1.0 / np.sqrt(max(O, 1.0))
        oe_roll.append(oe)
        oe_lo.append(oe * np.exp(-1.96 * se_log))
        oe_hi.append(oe * np.exp(1.96 * se_log))
        _, _, lrt = fit_logit_recal(yw, lpw)
        pval_roll.append(float(chi2.sf(lrt, df=2)))

    auc_roll = np.array(auc_roll)
    oe_roll = np.array(oe_roll)
    pval_roll = np.array(pval_roll)
    det_idx = np.where((t_eval > drift_start) & (pval_roll < 0.01))[0]
    t_detect = int(t_eval[det_idx[0]]) if len(det_idx) > 0 else -1

    m_early = months_all <= 18
    m_late = months_all >= 37
    grid_p = np.linspace(0.02, 0.55, 55)
    _, obs_early = local_logistic_cal_curve(y_all[m_early], p_all[m_early], grid=grid_p, bw=1.0)
    _, obs_late = local_logistic_cal_curve(y_all[m_late], p_all[m_late], grid=grid_p, bw=1.0)

    # 在线 Adam 随机梯度下降（对应 Davis 2020 动态校准曲线思路，对中心化线性预测子更新 a_t, b_t）
    lp_center = -1.8
    th = np.array([0.0, 1.0], dtype=float)  # logit(p_obs) = th[0] + th[1] * (lp - lp_center) + lp_center
    m_adam = np.zeros(2)
    v_adam = np.zeros(2)
    lr, beta1, beta2, eps_a = 0.008, 0.9, 0.99, 1e-8
    for step_i in range(len(y_all)):
        zc = lp_all[step_i] - lp_center
        eta = th[0] + th[1] * zc + lp_center
        pred_i = expit(np.clip(eta, -15.0, 15.0))
        g = np.array([pred_i - y_all[step_i], (pred_i - y_all[step_i]) * zc])  # 负对数似然梯度
        m_adam = beta1 * m_adam + (1.0 - beta1) * g
        v_adam = beta2 * v_adam + (1.0 - beta2) * (g ** 2)
        m_hat = m_adam / (1.0 - beta1 ** (step_i + 1))
        v_hat = v_adam / (1.0 - beta2 ** (step_i + 1))
        th -= lr * m_hat / (np.sqrt(v_hat) + eps_a)
    a_dyn = float(th[0] + (1.0 - th[1]) * lp_center)
    b_dyn = float(th[1])
    dyn_late = expit(a_dyn + b_dyn * logit(grid_p))

    auc_early = fast_auc(y_all[m_early], p_all[m_early])
    auc_late = fast_auc(y_all[m_late], p_all[m_late])
    oe_early = float(y_all[m_early].sum() / p_all[m_early].sum())
    oe_late = float(y_all[m_late].sum() / p_all[m_late].sum())
    ici_early = compute_ici(y_all[m_early], p_all[m_early], bw=1.0)
    ici_late = compute_ici(y_all[m_late], p_all[m_late], bw=1.0)
    rate_early = float(y_all[m_early].mean())
    rate_late = float(y_all[m_late].mean())
    pred_late_mean = float(p_all[m_late].mean())
    obs_at_30 = float(np.interp(0.30, grid_p, obs_late))

    print(
        f"[N30-drift-monitor] 总样本 {len(y_all)}（48 月×150 例），第 {drift_start + 1} 月起漂移；"
        f"早期(1-18月)：事件率 {rate_early:.1%}，AUC={auc_early:.3f}，O/E={oe_early:.2f}，ICI={ici_early:.3f}；"
        f"后期(37-48月)：事件率 {rate_late:.1%}，平均预测风险 {pred_late_mean:.1%}，"
        f"AUC={auc_late:.3f}，O/E={oe_late:.2f}，ICI={ici_late:.3f}（预测 30% 处实测 {obs_at_30:.1%}）；"
        f"6 月滚窗校准检验(P<0.01)于第 {t_detect} 月检出漂移（延迟 {t_detect - drift_start} 月，当月 O/E={float(oe_roll[t_eval == t_detect][0]):.2f}）；"
        f"期末在线 Adam-SGD 动态校准参数 a={a_dyn:.2f}, b={b_dyn:.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.2), gridspec_kw={"width_ratios": [1.18, 1.0]})

    ax = axes[0]
    ax.axvspan(drift_start, n_months, color="#FFF3E6", alpha=0.55, zorder=0)
    ax.axhline(1.0, color=sp.CONTEXT, ls=":", lw=0.9, zorder=1)
    ax.axvline(drift_start, color=sp.INK2, ls="--", lw=0.9, zorder=2)
    ax.fill_between(t_eval, oe_lo, oe_hi, color=sp.CONTRAST, alpha=0.14, zorder=2)
    ax.plot(t_eval, oe_roll, color=sp.CONTRAST, lw=1.65, label=r"观测-期望比 $O/E$（含 95% CI）", zorder=4)
    ax.plot(t_eval, auc_roll, color=sp.FOCAL, lw=1.65, label=r"$c$ 统计量（AUC）", zorder=4)

    if t_detect > 0:
        oe_at_det = float(oe_roll[t_eval == t_detect][0])
        ax.scatter([t_detect], [oe_at_det], s=34, color=sp.CONTRAST, edgecolors=sp.INK, lw=0.8, zorder=5)
        ax.annotate(
            f"第 {t_detect} 月触发漂移警报\n（$P < 0.01$，$O/E = {oe_at_det:.2f}$）",
            xy=(t_detect, oe_at_det), xytext=(t_detect + 3.0, 0.47),
            fontsize=6.3, color=sp.CONTRAST,
            arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.85),
            bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=2.0),
            zorder=6,
        )

    ax.text(drift_start - 0.8, 1.21, "第 18 月末\n漂移开始", ha="right", va="top", fontsize=6.2, color=sp.INK2)
    ax.text(47.2, auc_roll[-1] + 0.045, f"AUC 仍≈{auc_late:.2f}", ha="right", va="bottom", fontsize=6.4, color=sp.FOCAL, fontweight="bold")
    ax.set_xlim(5, 48.5)
    ax.set_ylim(0.38, 1.25)
    ax.set_xlabel("部署后时间（月，6 个月滚动窗口）")
    ax.set_ylabel("指标取值")
    ax.set_title("A. 区分度稳定但校准（$O/E$ 比）持续滑坡", loc="left")
    ax.legend(loc="lower left", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    ax = axes[1]
    ax.plot([0, 0.56], [0, 0.56], color=sp.CONTEXT, ls=":", lw=1.0, label="理想校准线")
    ax.plot(grid_p, obs_early, color=sp.FOCAL, lw=1.65, label=f"部署初期（1–18 月，ICI={ici_early:.3f}）")
    ax.plot(grid_p, obs_late, color=sp.CONTRAST, lw=1.65, label=f"漂移后期（37–48 月，ICI={ici_late:.3f}）")
    ax.plot(grid_p, dyn_late, color=sp.GREEN, ls="--", lw=1.55, label="在线 SGD 动态校准曲线（第 48 月）")
    ax.annotate(
        f"高估风险区\n（预测 30%，实测 {obs_at_30:.0%}）",
        xy=(0.30, obs_at_30),
        xytext=(0.24, 0.05),
        fontsize=6.2, color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.85),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=1.8),
    )
    ax.set_xlim(0, 0.56)
    ax.set_ylim(0, 0.56)
    ticks = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(v*100)}%" for v in ticks])
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{int(v*100)}%" for v in ticks])
    ax.set_xlabel("模型预测事件概率")
    ax.set_ylabel("实际观测事件概率")
    ax.set_title("B. 静态模型校准漂移与在线动态追踪", loc="left")
    ax.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    fig.tight_layout(w_pad=1.1)
    sp.save(fig, OUT / "N30-drift-monitor")


# ---------------------------------------------------------------------------
# 图 3（统计图）：N30-window-tradeoff
# ---------------------------------------------------------------------------
def fig_window_tradeoff(seed=3003):
    """N30-window-tradeoff：固定检测窗长与自适应窗的误报率-检出延迟权衡（蒙特卡罗模拟）。"""
    rng = np.random.default_rng(seed)
    n_rep = 1000
    m_per = 150
    t_burn = 17           # 预热期：使各窗长在稳定期都做 24 次月度检验
    t_stable = t_burn + 24
    t_post = 24
    t_total = t_stable + t_post
    delta_a = -0.45

    S_err = np.zeros((n_rep, t_total))
    S_var = np.zeros((n_rep, t_total))
    for r in range(n_rep):
        lp = rng.normal(-2.0, 1.0, size=(t_total, m_per))
        p0 = expit(lp)
        p_true = p0.copy()
        p_true[t_stable:] = expit(lp[t_stable:] + delta_a)
        y = rng.binomial(1, p_true)
        S_err[r] = (y - p0).sum(axis=1)
        S_var[r] = (p0 * (1.0 - p0)).sum(axis=1)

    def eval_fixed_window(W, z_crit):
        cs_e = np.concatenate([np.zeros((n_rep, 1)), np.cumsum(S_err, axis=1)], axis=1)
        cs_v = np.concatenate([np.zeros((n_rep, 1)), np.cumsum(S_var, axis=1)], axis=1)
        fa = np.zeros(n_rep, dtype=bool)
        delay = np.full(n_rep, float(t_post))
        for t in range(t_burn + 1, t_stable + 1):
            z = np.abs(cs_e[:, t] - cs_e[:, t - W]) / np.sqrt(cs_v[:, t] - cs_v[:, t - W])
            fa |= (z > z_crit)
        detected = np.zeros(n_rep, dtype=bool)
        for k in range(1, t_post + 1):
            t = t_stable + k
            z = np.abs(cs_e[:, t] - cs_e[:, t - W]) / np.sqrt(cs_v[:, t] - cs_v[:, t - W])
            hit = (~detected) & (z > z_crit)
            delay[hit] = float(k)
            detected |= hit
        return float(fa.mean() * 100.0), float(delay.mean()), float(detected.mean() * 100.0)

    def eval_adaptive_window(z_crit, candidate_ws=(2, 4, 8, 12)):
        cs_e = np.concatenate([np.zeros((n_rep, 1)), np.cumsum(S_err, axis=1)], axis=1)
        cs_v = np.concatenate([np.zeros((n_rep, 1)), np.cumsum(S_var, axis=1)], axis=1)
        fa = np.zeros(n_rep, dtype=bool)
        delay = np.full(n_rep, float(t_post))
        min_w = min(candidate_ws)
        for t in range(t_burn + 1, t_stable + 1):
            z_max = np.zeros(n_rep)
            for w in candidate_ws:
                if t >= w:
                    zw = np.abs(cs_e[:, t] - cs_e[:, t - w]) / np.sqrt(cs_v[:, t] - cs_v[:, t - w])
                    z_max = np.maximum(z_max, zw)
            fa |= (z_max > z_crit)
        detected = np.zeros(n_rep, dtype=bool)
        for k in range(1, t_post + 1):
            t = t_stable + k
            z_max = np.zeros(n_rep)
            for w in candidate_ws:
                if t >= w:
                    zw = np.abs(cs_e[:, t] - cs_e[:, t - w]) / np.sqrt(cs_v[:, t] - cs_v[:, t - w])
                    z_max = np.maximum(z_max, zw)
            hit = (~detected) & (z_max > z_crit)
            delay[hit] = float(k)
            detected |= hit
        return float(fa.mean() * 100.0), float(delay.mean()), float(detected.mean() * 100.0)

    ws_grid = [2, 3, 4, 6, 9, 12, 15, 18]
    fa_w, del_w = [], []
    for w in ws_grid:
        f, d, _ = eval_fixed_window(w, 2.576)
        fa_w.append(f)
        del_w.append(d)

    z_grid = np.linspace(1.96, 3.60, 18)
    curves = {}
    for w in [3, 6, 12]:
        pts = [eval_fixed_window(w, z)[:2] for z in z_grid]
        curves[w] = (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
    ad_pts = [eval_adaptive_window(z, (2, 4, 8, 12))[:2] for z in np.linspace(2.35, 3.85, 18)]
    ad_fa = np.array([p[0] for p in ad_pts])
    ad_del = np.array([p[1] for p in ad_pts])

    def delay_at_fa(fa_arr, del_arr, target=10.0):
        idx = np.argsort(fa_arr)
        return float(np.interp(target, fa_arr[idx], del_arr[idx]))

    d3_10 = delay_at_fa(*curves[3], 10.0)
    d6_10 = delay_at_fa(*curves[6], 10.0)
    d12_10 = delay_at_fa(*curves[12], 10.0)
    dad_10 = delay_at_fa(ad_fa, ad_del, 10.0)

    print(
        f"[N30-window-tradeoff] 1000 次重复（150 例/月，漂移 Δa={delta_a}）；"
        f"固定检验阈值 P<0.01 (z=2.58)：W=2 月误报 {fa_w[0]:.1f}%/延迟 {del_w[0]:.1f} 月，"
        f"W=3 月误报 {fa_w[1]:.1f}%/延迟 {del_w[1]:.1f} 月，W=4 月误报 {fa_w[2]:.1f}%/延迟 {del_w[2]:.1f} 月，"
        f"W=6 月误报 {fa_w[3]:.1f}%/延迟 {del_w[3]:.1f} 月，"
        f"W=12 月误报 {fa_w[5]:.1f}%/延迟 {del_w[5]:.1f} 月，"
        f"W=18 月误报 {fa_w[-1]:.1f}%/延迟 {del_w[-1]:.1f} 月；"
        f"固定 2 年累积误报率 10% 时的平均检出延迟：W=3 月 {d3_10:.1f} 月，W=6 月 {d6_10:.1f} 月，"
        f"W=12 月 {d12_10:.1f} 月，自适应多尺度窗 {dad_10:.1f} 月"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.15), gridspec_kw={"width_ratios": [1.05, 1.1]})

    ax1 = axes[0]
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(sp.CONTRAST)
    ax2.spines["right"].set_linewidth(0.6)
    ax2.tick_params(axis="y", colors=sp.CONTRAST)
    ax2.grid(False)

    l1, = ax1.plot(ws_grid, fa_w, "o-", color=sp.FOCAL, lw=1.6, ms=4.2, label="2 年累积误报率（左轴）")
    l2, = ax2.plot(ws_grid, del_w, "s--", color=sp.CONTRAST, lw=1.6, ms=4.2, label="漂移后平均检出延迟（右轴）")

    ax1.set_xticks(ws_grid)
    ax1.set_xlabel("固定检测窗口长度 $W$（月）")
    ax1.set_ylabel("无漂移期 2 年累积误报率（%）", color=sp.FOCAL)
    ax1.tick_params(axis="y", colors=sp.FOCAL)
    ax2.set_ylabel("漂移后平均检出延迟（月）", color=sp.CONTRAST)
    ax1.set_ylim(0, max(fa_w) * 1.25)
    ax2.set_ylim(1.5, max(del_w) * 1.22)
    ax1.set_title(r"A. 固定检验阈值（$P < 0.01$）下的窗长效应", loc="left")
    ax1.legend(handles=[l1, l2], loc="upper center", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

    ax = axes[1]
    ax.plot(curves[3][0], curves[3][1], "o-", color=sp.ORANGE, lw=1.35, ms=3.2, label="固定短窗（3 月）")
    ax.plot(curves[6][0], curves[6][1], "s-", color=sp.FOCAL, lw=1.45, ms=3.2, label="固定中窗（6 月）")
    ax.plot(curves[12][0], curves[12][1], "^-", color=sp.PURPLE, lw=1.35, ms=3.5, label="固定长窗（12 月）")
    ax.plot(ad_fa, ad_del, "D-", color=sp.GREEN, lw=1.8, ms=3.8, label="自适应多尺度窗（2/4/8/12 月）")

    ax.axvline(10.0, color=sp.CONTEXT, ls=":", lw=0.9)
    ax.scatter([10.0], [dad_10], s=42, color=sp.GREEN, edgecolors=sp.INK, lw=0.8, zorder=6)
    ax.annotate(
        f"10% 误报率处：\n自适应窗延迟 {dad_10:.1f} 月\n短窗（3 月）{d3_10:.1f} 月\n长窗（12 月）{d12_10:.1f} 月",
        xy=(10.0, dad_10), xytext=(22.5, 5.75),
        fontsize=6.1, color=sp.INK,
        arrowprops=dict(arrowstyle="->", color=sp.GREEN, lw=0.85),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=2.2),
    )

    ax.set_xlim(0, 50)
    ax.set_ylim(2.2, 10.6)
    ax.set_xlabel("无漂移期 2 年累积误报率（%，越低越好）")
    ax.set_ylabel("漂移后平均检出延迟（月，越短越好）")
    ax.set_title("B. 固定窗与自适应窗的权衡前沿", loc="left")
    ax.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.95, edgecolor=sp.GRID)

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "N30-window-tradeoff")


# ---------------------------------------------------------------------------
# 图 4（统计图）：N30-update-strategies
# ---------------------------------------------------------------------------
def simulate_updating_scenario(scenario, n_rep=80, seed=3004):
    """在渐进漂移或突发阶跃漂移下比较 4 种更新策略的月度真实校准绝对误差。"""
    rng = np.random.default_rng(seed)
    T = 60
    m = 150
    eval_lp = np.linspace(-3.5, 0.5, 80)
    w_grid = np.exp(-0.5 * ((eval_lp + 2.0) / 1.0) ** 2)
    w_grid /= w_grid.sum()

    names = ["static", "periodic", "triggered", "continuous"]
    mae_mat = {k: np.zeros((n_rep, T)) for k in names}
    n_upd = {k: np.zeros(n_rep) for k in names}

    for r in range(n_rep):
        st = {k: [0.0, 1.0] for k in names}
        lam = 0.86
        hist_lp, hist_y = [], []
        last_trig = 0

        for t in range(1, T + 1):
            if scenario == "gradual":
                a_true = -0.90 * ((t - 1) / (T - 1))
                b_true = 1.0 - 0.10 * ((t - 1) / (T - 1))
            else:
                if t <= 24:
                    a_true, b_true = 0.0, 1.0
                else:
                    a_true, b_true = -0.68, 0.82

            p_true_g = expit(a_true + b_true * eval_lp)
            for k in names:
                p_hat_g = expit(st[k][0] + st[k][1] * eval_lp)
                mae_mat[k][r, t - 1] = float(np.sum(w_grid * np.abs(p_hat_g - p_true_g)))

            lp_m = rng.normal(-2.0, 1.0, size=m)
            y_m = rng.binomial(1, expit(a_true + b_true * lp_m))
            hist_lp.append(lp_m)
            hist_y.append(y_m)

            # 策略 2：每 12 个月定期再校准（向原模型施加轻微收缩防极端波动）
            if t % 12 == 0 and t < T:
                lp_w = np.concatenate(hist_lp[-12:])
                y_w = np.concatenate(hist_y[-12:])
                a_new, b_new, _ = fit_logit_recal(y_w, lp_w, prior_prec=(0.5, 4.0))
                st["periodic"] = [a_new, b_new]
                n_upd["periodic"][r] += 1

            # 策略 3：监测触发更新（每月末检验近 6 个月当前参数下再校准 LRT，P < 0.01 且间隔 >= 4 月）
            if t >= 6 and (t - last_trig) >= 4:
                lp_w = np.concatenate(hist_lp[-6:])
                y_w = np.concatenate(hist_y[-6:])
                lp_curr = st["triggered"][0] + st["triggered"][1] * lp_w
                _, _, lrt = fit_logit_recal(y_w, lp_curr)
                if chi2.sf(lrt, df=2) < 0.01:
                    a_new, b_new, _ = fit_logit_recal(y_w, lp_w, prior_prec=(0.5, 4.0))
                    st["triggered"] = [a_new, b_new]
                    last_trig = t
                    n_upd["triggered"][r] += 1

            # 策略 4：带先验收缩与遗忘因子（lam=0.86）的持续动态更新（每月更新，类似贝叶斯动态/扩展 Kalman 滤波）
            k_back = min(t, 24)
            lp_c = np.concatenate(hist_lp[-k_back:])
            y_c = np.concatenate(hist_y[-k_back:])
            w_c = np.concatenate([np.full(m, lam ** (k_back - 1 - j)) for j in range(k_back)])
            # 向原模型 (0, 1) 的弱贝叶斯先验随历史累积按 lam^t 遗忘，避免部署最初几月小样本过度更新
            prior_decay = max(0.25, 18.0 * (lam ** t))
            a_c, b_c, _ = fit_logit_recal(y_c, lp_c, weights=w_c, prior_prec=(prior_decay, prior_decay * 2.5))
            st["continuous"] = [a_c, b_c]
            n_upd["continuous"][r] += 1

    mean_mae = {k: mae_mat[k].mean(axis=0) * 100.0 for k in names}
    mean_upd = {k: float(n_upd[k].mean()) for k in names}
    return mean_mae, mean_upd


def fig_update_strategies():
    """N30-update-strategies：四类更新治理策略在渐进漂移与突发漂移下的校准误差对比。"""
    g_mae, g_upd = simulate_updating_scenario("gradual", n_rep=80, seed=3004)
    a_mae, a_upd = simulate_updating_scenario("abrupt", n_rep=80, seed=3005)
    months = np.arange(1, 61)

    print(
        f"[N30-update-strategies] 渐进漂移(第13-60月平均绝对校准误差，百分点)："
        f"不更新 {g_mae['static'][12:].mean():.2f}，"
        f"年度定期更新 {g_mae['periodic'][12:].mean():.2f}（更新 {g_upd['periodic']:.1f} 次），"
        f"监测触发更新 {g_mae['triggered'][12:].mean():.2f}（平均 {g_upd['triggered']:.1f} 次），"
        f"持续动态更新 {g_mae['continuous'][12:].mean():.2f}"
    )
    print(
        f"[N30-update-strategies] 突发漂移(第25-60月平均绝对校准误差，百分点)："
        f"不更新 {a_mae['static'][24:].mean():.2f}，"
        f"年度定期更新 {a_mae['periodic'][24:].mean():.2f}（第25-36月峰值 {a_mae['periodic'][24:36].max():.2f}，更新 {a_upd['periodic']:.1f} 次），"
        f"监测触发更新 {a_mae['triggered'][24:].mean():.2f}（平均 {a_upd['triggered']:.1f} 次），"
        f"持续动态更新 {a_mae['continuous'][24:].mean():.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.15), sharey=True)
    styles = [
        ("static", "不更新（静态模型）", sp.CONTEXT, ":", 1.35),
        ("periodic", "定期更新（每年 1 次）", sp.ORANGE, "-", 1.45),
        ("triggered", "监测触发更新（近 6 月窗）", sp.GREEN, "-", 1.55),
        ("continuous", r"持续动态更新（遗忘因子 $\lambda=0.86$）", sp.FOCAL, "-", 1.65),
    ]

    for ax, res, title, abrupt in [
        (axes[0], g_mae, "A. 渐进漂移（诊疗持续改善）", False),
        (axes[1], a_mae, "B. 突发漂移（第 25 月路径/检测变更）", True),
    ]:
        if abrupt:
            ax.axvline(25, color=sp.CONTRAST, ls="--", lw=0.95, zorder=1)
            ax.text(25.8, 7.25, "突发漂移起点", fontsize=6.2, color=sp.CONTRAST, ha="left", va="top")
        for key, lbl, col, ls, lw in styles:
            ax.plot(months, res[key], color=col, ls=ls, lw=lw, label=lbl, zorder=3)
        ax.set_xlim(1, 60)
        ax.set_ylim(0, 7.6)
        ax.set_xticks([1, 12, 24, 36, 48, 60])
        ax.set_xlabel("部署后时间（月）")
        ax.set_title(title, loc="left")

    axes[0].set_ylabel("真实平均绝对校准误差（百分点）")
    axes[0].legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    axes[1].annotate(
        "定期更新在下次\n年度更新前滞后",
        xy=(31, float(a_mae["periodic"][30])),
        xytext=(38.5, 2.95),
        fontsize=6.1, color="#A86000",
        arrowprops=dict(arrowstyle="->", color=sp.ORANGE, lw=0.85),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=1.8),
    )

    fig.tight_layout(w_pad=0.9)
    sp.save(fig, OUT / "N30-update-strategies")


def main():
    fig_present()
    fig_drift_monitor()
    fig_window_tradeoff()
    fig_update_strategies()


if __name__ == "__main__":
    main()
