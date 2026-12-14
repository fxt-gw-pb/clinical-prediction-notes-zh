"""S04a 第 4 章（4.1–4.3 节）补充图。在卷目录（1_预测模型基础/）下运行：
    python3 code/supfig_S04a.py
可通过环境变量 SUPFIG_OUT 指定输出目录（默认 figures/sup）。
图中引用的数字在运行时打印，图注以打印结果为准。

S04a-smearing       对数变换回归的逆变换偏倚与涂抹估计量（模拟；4.1.4 节）
S04a-bayes-logit    贝叶斯法则在概率尺度与 logit 尺度上的表现（解析计算；4.2.4 节）
S04a-naive-bayes    预测因子正相关时朴素贝叶斯的预测极端化与再校准（模拟；4.2.6 节）
S04a-tree-vs-logit  logistic 回归与分类树的二维预测风险曲面对比（模拟；4.2.12 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def fig_smearing(seed=401):
    """4.1.4 节：对数变换回归直接取指数的均值低估、对数正态校正与 Duan 涂抹估计量。"""
    rng = np.random.default_rng(seed)
    n = 4000
    x = rng.normal(0.0, 1.0, n)
    # 对称厚尾对数误差：80% N(0, 0.35^2) + 20% N(0, 1.25^2)，均值与中位数严格为 0，但非正态
    w1, s1, s2 = 0.80, 0.35, 1.25
    is_heavy = rng.random(n) >= w1
    eps = np.where(is_heavy, rng.normal(0.0, s2, n), rng.normal(0.0, s1, n))
    b0, b1 = 1.10, 0.45  # 住院费用（千元），x=0 时中位费用 exp(1.10)=3.00 千元
    log_cost = b0 + b1 * x + eps
    cost = np.exp(log_cost)

    # 理论值
    true_factor = w1 * np.exp(0.5 * s1**2) + (1.0 - w1) * np.exp(0.5 * s2**2)

    # 在对数尺度拟合普通最小二乘回归
    X = sm.add_constant(x)
    ols = sm.OLS(log_cost, X).fit()
    a_hat, b_hat = ols.params
    resid = ols.resid
    s2_hat = np.sum(resid**2) / (n - 2)
    factor_ln = np.exp(0.5 * s2_hat)
    factor_duan = np.mean(np.exp(resid))

    # 在 x = 0 和 x = 1.5 处的条件均值比较
    true_m0 = np.exp(b0) * true_factor
    naive_m0 = np.exp(a_hat)
    ln_m0 = np.exp(a_hat) * factor_ln
    duan_m0 = np.exp(a_hat) * factor_duan
    rel_naive = (naive_m0 / true_m0 - 1.0) * 100
    rel_ln = (ln_m0 / true_m0 - 1.0) * 100
    rel_duan = (duan_m0 / true_m0 - 1.0) * 100

    # 总体均值与中位数（左图）
    overall_med = np.median(cost)
    overall_mean = np.mean(cost)
    p97 = np.quantile(cost, 0.97)

    print(
        f"[S04a-smearing] n={n}；总体中位费用 {overall_med:.2f} 千元，总体平均费用 {overall_mean:.2f} 千元；"
        f"理论膨胀因子 {true_factor:.3f}，对数正态因子 {factor_ln:.3f}，Duan 涂抹因子 {factor_duan:.3f}；"
        f"x=0 时真实条件均值 {true_m0:.2f}，直接 exp {naive_m0:.2f}（{rel_naive:+.1f}%），"
        f"对数正态 {ln_m0:.2f}（{rel_ln:+.1f}%），涂抹估计 {duan_m0:.2f}（{rel_duan:+.1f}%）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.85), gridspec_kw={"width_ratios": [0.95, 1.15]})

    # 左图：右偏费用分布
    ax = axes[0]
    disp_max = 18.0
    shown = cost[cost <= disp_max]
    counts, _, _ = ax.hist(shown, bins=32, color=sp.FOCAL, alpha=0.72, edgecolor="white", linewidth=0.5)
    ymax = counts.max()
    ax.set_ylim(0, ymax * 1.20)
    ax.axvline(overall_med, color=sp.CONTRAST, lw=1.4, ls="--", ymax=0.87)
    ax.axvline(overall_mean, color=sp.INK, lw=1.4, ls="-", ymax=0.87)
    ax.text(0.30, ymax * 1.06, f"中位数 {overall_med:.2f}",
            ha="left", va="bottom", color=sp.CONTRAST, fontsize=7.0)
    ax.text(overall_mean + 0.25, ymax * 1.06, f"均数 {overall_mean:.2f}",
            ha="left", va="bottom", color=sp.INK, fontsize=7.0)
    pct_tail = np.mean(cost > disp_max) * 100
    ax.text(0.97, 0.48, f"另有 {pct_tail:.1f}% 病例\n费用 > {disp_max:.0f} 千元",
            transform=ax.transAxes, ha="right", va="center", fontsize=6.8, color=sp.INK2)
    ax.set_xlim(0, disp_max)
    ax.set_xlabel("住院费用（千元）")
    ax.set_ylabel("病例数")
    ax.set_title("原始费用呈明显右偏", loc="left")

    # 右图：不同逆变换方法估计的条件均值
    ax = axes[1]
    xg = np.linspace(-2.0, 2.0, 200)
    yg_hat = a_hat + b_hat * xg
    # 8 个等频分组的观测均值
    df_tmp = pd.DataFrame({"x": x, "cost": cost})
    df_tmp["bin"] = pd.qcut(df_tmp["x"], 8)
    grp = df_tmp.groupby("bin", observed=True).agg(xm=("x", "mean"), cm=("cost", "mean"))

    ax.scatter(grp["xm"], grp["cm"], s=24, color=sp.INK2, zorder=4, label="观测分组均值")
    ax.plot(xg, np.exp(yg_hat) * factor_duan, color=sp.FOCAL, lw=1.8,
            label=f"Duan 涂抹估计（因子 {factor_duan:.2f}）", zorder=3)
    ax.plot(xg, np.exp(yg_hat) * factor_ln, color=sp.GREEN, lw=1.4, ls="-.",
            label=f"对数正态校正（因子 {factor_ln:.2f}）", zorder=2)
    ax.plot(xg, np.exp(yg_hat), color=sp.CONTRAST, lw=1.6, ls="--",
            label="直接取指数 exp(拟合值)", zorder=2)

    ax.set_xlim(-2.05, 2.05)
    ax.set_ylim(0, 12.2)
    ax.set_xlabel("病情严重度评分 x")
    ax.set_ylabel("预测条件平均费用（千元）")
    ax.legend(loc="upper left", fontsize=6.8, handlelength=2.2)
    ax.set_title("不同逆变换方法估计的条件均值", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S04a-smearing")


def fig_bayes_logit():
    """4.2.4 节：贝叶斯法则在概率尺度（弯曲）与 logit 尺度（平行平移）上的对照。"""
    se, sp_val = 0.80, 0.90
    lr_pos = se / (1.0 - sp_val)          # 8.0
    lr_neg = (1.0 - se) / sp_val          # 0.2222...
    or_val = lr_pos / lr_neg              # 36.0
    w_pos = np.log(lr_pos)                # +2.0794
    w_neg = np.log(lr_neg)                # -1.5041
    log_or = np.log(or_val)               # 3.5835

    # 两个代表性验前概率
    p1, p2 = 0.10, 0.50
    post_pos = lambda p: expit(logit(p) + w_pos)
    post_neg = lambda p: expit(logit(p) + w_neg)

    print(
        f"[S04a-bayes-logit] Se={se:.0%}，Sp={sp_val:.0%}；LR(+)={lr_pos:.2f}，LR(-)={lr_neg:.3f}，"
        f"OR={or_val:.1f}；log LR(+)={w_pos:+.2f}，log LR(-)={w_neg:+.2f}，log OR={log_or:.2f}；"
        f"先验 10% -> 阳性 {post_pos(p1):.1%}、阴性 {post_neg(p1):.1%}；"
        f"先验 50% -> 阳性 {post_pos(p2):.1%}、阴性 {post_neg(p2):.1%}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.15))

    # 左图：概率尺度
    ax = axes[0]
    p_grid = np.linspace(0.005, 0.995, 400)
    l0, = ax.plot([0, 1], [0, 1], color=sp.INK2, ls="--", lw=0.9, label="无试验信息（先验 = 后验）")
    l1, = ax.plot(p_grid, post_pos(p_grid), color=sp.CONTRAST, lw=1.7, label=f"试验阳性（LR(+) = {lr_pos:.1f}）")
    l2, = ax.plot(p_grid, post_neg(p_grid), color=sp.FOCAL, lw=1.7, label=f"试验阴性（LR(-) = {lr_neg:.2f}）")

    # 标注先验 10% 与 50% 的更新点
    for p0 in (0.10, 0.50):
        yp, yn = post_pos(p0), post_neg(p0)
        ax.scatter([p0, p0], [yp, yn], s=22, color=[sp.CONTRAST, sp.FOCAL], zorder=4)
        ax.plot([p0, p0], [yn, yp], color=sp.LIGHT, lw=0.9, ls=":", zorder=1)
    ax.annotate(f"10% -> {post_pos(0.10):.1%}", (0.10, post_pos(0.10)), (0.20, 0.58),
                fontsize=6.8, color=sp.CONTRAST,
                arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.7))
    ax.annotate(f"50% -> {post_pos(0.50):.1%}", (0.50, post_pos(0.50)), (0.13, 0.89),
                fontsize=6.8, color=sp.CONTRAST,
                arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.7))
    ax.annotate(f"10% -> {post_neg(0.10):.1%}", (0.10, post_neg(0.10)), (0.25, 0.19),
                fontsize=6.8, color=sp.FOCAL,
                arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.7))
    ax.annotate(f"50% -> {post_neg(0.50):.1%}", (0.50, post_neg(0.50)), (0.59, 0.12),
                fontsize=6.8, color=sp.FOCAL,
                arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.7))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("先验患病概率 p(D)")
    ax.set_ylabel("后验患病概率 p(D | x)")
    ax.set_title("概率尺度：增幅随先验概率弯曲变化", loc="left")

    # 右图：logit 尺度
    ax = axes[1]
    l_grid = np.linspace(-3.5, 3.5, 200)
    ax.plot(l_grid, l_grid, color=sp.INK2, ls="--", lw=0.9)
    ax.plot(l_grid, l_grid + w_pos, color=sp.CONTRAST, lw=1.7)
    ax.plot(l_grid, l_grid + w_neg, color=sp.FOCAL, lw=1.7)

    # 在 x = -1.6 处标出正向证据权重，标注放在左上方空白区
    x_pos = -1.6
    ax.annotate("", xy=(x_pos, x_pos + w_pos), xytext=(x_pos, x_pos),
                arrowprops=dict(arrowstyle="<->", color=sp.CONTRAST, lw=1.05))
    ax.annotate(f"+{w_pos:.2f} (log LR+)", xy=(x_pos, x_pos + 0.55 * w_pos),
                xytext=(-3.35, 2.35), ha="left", va="center", fontsize=6.8, color=sp.CONTRAST,
                arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.7, connectionstyle="arc3,rad=0.12"))

    # 在 x = -0.7 处标出负向证据权重，标注放在下方空白区左侧
    x_neg = -0.7
    ax.annotate("", xy=(x_neg, x_neg + w_neg), xytext=(x_neg, x_neg),
                arrowprops=dict(arrowstyle="<->", color=sp.FOCAL, lw=1.05))
    ax.annotate(f"{w_neg:.2f} (log LR-)", xy=(x_neg, x_neg + 0.55 * w_neg),
                xytext=(-0.45, -3.25), ha="left", va="center", fontsize=6.8, color=sp.FOCAL,
                arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.7, connectionstyle="arc3,rad=0.10"))

    # 在 x = 1.9 处标出两平行线垂直间距 = log OR，引线偏右避开蓝标
    x_or = 1.9
    ax.annotate("", xy=(x_or, x_or + w_pos), xytext=(x_or, x_or + w_neg),
                arrowprops=dict(arrowstyle="<->", color=sp.GREEN, lw=1.15))
    ax.annotate(f"两线间距 = log OR = {log_or:.2f}", xy=(x_or, x_or + 0.35 * w_pos),
                xytext=(1.45, -4.55), ha="center", va="center", fontsize=6.8, color=sp.GREEN,
                arrowprops=dict(arrowstyle="-", color=sp.GREEN, lw=0.7, connectionstyle="arc3,rad=0.22"))

    ax.set_xlim(-3.5, 3.5)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_ylim(-5.2, 5.8)
    ax.set_xlabel("先验对数比值 logit(D)")
    ax.set_ylabel("后验对数比值 logit(D | x)")
    ax.set_title("logit 尺度：恒定平移（证据权重）", loc="left")

    fig.legend([l0, l1, l2],
               ["无试验信息（先验 = 后验）", f"试验阳性（LR(+) = {lr_pos:.1f}）", f"试验阴性（LR(-) = {lr_neg:.2f}）"],
               loc="upper center", ncol=3, fontsize=7.0, bbox_to_anchor=(0.52, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    sp.save(fig, OUT / "S04a-bayes-logit")


def calib_deciles(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True).mean()
    return g["p"].values, g["y"].values


def fig_naive_bayes(seed=402):
    """4.2.6 节：正相关预测因子下朴素贝叶斯的过度极端预测与单斜率再校准。"""
    rng = np.random.default_rng(seed)
    p_dim = 6
    rho = 0.50
    cov = np.full((p_dim, p_dim), rho)
    np.fill_diagonal(cov, 1.0)
    beta_true = np.array([0.45, 0.40, 0.35, 0.30, 0.25, 0.20])
    alpha_true = -0.85

    n_dev, n_val = 2000, 10000
    X_dev = rng.multivariate_normal(np.zeros(p_dim), cov, size=n_dev)
    y_dev = rng.binomial(1, expit(alpha_true + X_dev @ beta_true))
    X_val = rng.multivariate_normal(np.zeros(p_dim), cov, size=n_val)
    y_val = rng.binomial(1, expit(alpha_true + X_val @ beta_true))

    # 1. 多变量 logistic 回归
    fit_mv = sm.Logit(y_dev, sm.add_constant(X_dev)).fit(disp=0)
    lp_mv_val = sm.add_constant(X_val) @ fit_mv.params
    p_mv_val = expit(lp_mv_val)

    # 2. 朴素贝叶斯：逐个变量拟合单变量 logistic，累加证据权重
    a0 = logit(y_dev.mean())
    lp_nb_dev = np.full(n_dev, a0)
    lp_nb_val = np.full(n_val, a0)
    for j in range(p_dim):
        uj = sm.Logit(y_dev, sm.add_constant(X_dev[:, j])).fit(disp=0)
        lp_nb_dev += (uj.params[0] - a0) + uj.params[1] * X_dev[:, j]
        lp_nb_val += (uj.params[0] - a0) + uj.params[1] * X_val[:, j]
    p_nb_val = expit(lp_nb_val)

    # 3. 用单斜率在开发集再校准朴素贝叶斯：logit(y) = a_cal + b_cal * lp_u
    fit_recal = sm.Logit(y_dev, sm.add_constant(lp_nb_dev)).fit(disp=0)
    a_cal, b_cal = fit_recal.params
    lp_rc_val = a_cal + b_cal * lp_nb_val
    p_rc_val = expit(lp_rc_val)

    # 验证集评价指标
    c_mv = roc_auc_score(y_val, lp_mv_val)
    c_nb = roc_auc_score(y_val, lp_nb_val)
    slope_nb_val = sm.Logit(y_val, sm.add_constant(lp_nb_val)).fit(disp=0).params[1]
    slope_rc_val = sm.Logit(y_val, sm.add_constant(lp_rc_val)).fit(disp=0).params[1]
    slope_mv_val = sm.Logit(y_val, sm.add_constant(lp_mv_val)).fit(disp=0).params[1]
    brier_mv = brier_score_loss(y_val, p_mv_val)
    brier_nb = brier_score_loss(y_val, p_nb_val)
    brier_rc = brier_score_loss(y_val, p_rc_val)

    px_nb, py_nb = calib_deciles(y_val, p_nb_val)
    px_rc, py_rc = calib_deciles(y_val, p_rc_val)
    px_mv, py_mv = calib_deciles(y_val, p_mv_val)

    print(
        f"[S04a-naive-bayes] 6 个预测因子两两相关 rho={rho:.2f}，开发集 n={n_dev}（事件率 {y_dev.mean():.1%}），"
        f"验证集 n={n_val}（事件率 {y_val.mean():.1%}）；开发集再校准斜率 b_cal={b_cal:.2f}；"
        f"验证集 c: 多变量 {c_mv:.3f} vs 朴素贝叶斯 {c_nb:.3f}；"
        f"验证集校准斜率: 未校准 NB {slope_nb_val:.2f}，再校准 NB {slope_rc_val:.2f}，多变量 {slope_mv_val:.2f}；"
        f"Brier 分数: 未校准 NB {brier_nb:.3f}，再校准 NB {brier_rc:.3f}，多变量 {brier_mv:.3f}；"
        f"最高十分位组 未校准 NB 预测 {px_nb[-1]:.1%} vs 观测 {py_nb[-1]:.1%}；"
        f"最低十分位组 未校准 NB 预测 {px_nb[0]:.1%} vs 观测 {py_nb[0]:.1%}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.95))

    # 左图：验证集预测概率散点对比（抽 500 例避免重叠成色块）
    ax = axes[0]
    idx = rng.choice(n_val, 500, replace=False)
    ax.plot([0, 1], [0, 1], color=sp.INK2, ls="--", lw=0.9, zorder=1)
    ax.scatter(p_mv_val[idx], p_nb_val[idx], s=10, color=sp.CONTRAST, alpha=0.45,
               edgecolors="none", label="未校准朴素贝叶斯", zorder=2)
    ax.scatter(p_mv_val[idx], p_rc_val[idx], s=10, color=sp.FOCAL, alpha=0.45,
               edgecolors="none", label=f"单斜率再校准（斜率 {b_cal:.2f}）", zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("多变量 logistic 回归预测概率")
    ax.set_ylabel("朴素贝叶斯预测概率")
    ax.legend(loc="lower right", fontsize=6.7, markerscale=1.4)
    ax.set_title("预测概率向 0 和 1 极端拉扯", loc="left")

    # 右图：验证集十分位校准曲线
    ax = axes[1]
    ax.plot([0, 1], [0, 1], color=sp.INK2, ls="--", lw=0.9)
    ax.plot(px_nb, py_nb, "-o", ms=3.5, color=sp.CONTRAST, lw=1.5,
            label=f"未校准朴素贝叶斯（斜率 {slope_nb_val:.2f}）")
    ax.plot(px_rc, py_rc, "-s", ms=3.2, color=sp.FOCAL, lw=1.5,
            label=f"单斜率再校准（斜率 {slope_rc_val:.2f}）")
    ax.plot(px_mv, py_mv, "--", color=sp.GREEN, lw=1.3,
            label=f"多变量 logistic（斜率 {slope_mv_val:.2f}）")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("预测概率（十分位组平均）")
    ax.set_ylabel("观测事件比例")
    ax.legend(loc="upper left", fontsize=6.6)
    ax.set_title("单斜率再校准大幅修复校准不良", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S04a-naive-bayes")


def select_pruned_tree(X_dev, y_dev, seed=403):
    """按 5 折交叉验证对数损失（或 Brier）选择代价复杂度剪枝后的 CART 树。"""
    base = DecisionTreeClassifier(min_samples_leaf=30, max_depth=4, random_state=seed)
    path = base.cost_complexity_pruning_path(X_dev, y_dev)
    alphas = np.unique(path.ccp_alphas)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    best_alpha, best_brier = 0.0, np.inf
    for alpha in alphas:
        scores = []
        for tr, va in skf.split(X_dev, y_dev):
            clf = DecisionTreeClassifier(
                min_samples_leaf=30, max_depth=4, ccp_alpha=float(alpha), random_state=seed
            )
            clf.fit(X_dev[tr], y_dev[tr])
            p_va = clf.predict_proba(X_dev[va])[:, 1]
            scores.append(brier_score_loss(y_dev[va], p_va))
        mean_sc = float(np.mean(scores))
        if mean_sc < best_brier - 1e-6:
            best_brier = mean_sc
            best_alpha = float(alpha)
    tree = DecisionTreeClassifier(
        min_samples_leaf=30, max_depth=4, ccp_alpha=best_alpha, random_state=seed
    )
    tree.fit(X_dev, y_dev)
    return tree, best_alpha


def leaf_regions(tree, x1_bounds, x2_bounds):
    """递归提取决策树各终端结点在二维平面上的矩形边界与预测概率。"""
    t = tree.tree_
    regions = []

    def recurse(node_id, b1, b2):
        if t.children_left[node_id] == t.children_right[node_id]:
            counts = t.value[node_id][0]
            prob = counts[1] / counts.sum()
            n_node = int(t.n_node_samples[node_id])
            regions.append((b1[0], b1[1], b2[0], b2[1], prob, n_node))
            return
        feat = t.feature[node_id]
        thr = t.threshold[node_id]
        if feat == 0:
            recurse(t.children_left[node_id], (b1[0], min(b1[1], thr)), b2)
            recurse(t.children_right[node_id], (max(b1[0], thr), b1[1]), b2)
        else:
            recurse(t.children_left[node_id], b1, (b2[0], min(b2[1], thr)))
            recurse(t.children_right[node_id], b1, (max(b2[0], thr), b2[1]))

    recurse(0, x1_bounds, x2_bounds)
    return regions


def fig_tree_vs_logit(seed=403):
    """4.2.12 节：同一二维连续预测因子空间中 logistic 回归与 CART 分类树的预测曲面对比。"""
    rng = np.random.default_rng(seed)
    n_dev, n_val = 600, 10000
    # 两个连续临床指标：年龄（岁）与收缩压（mmHg），轻度正相关 rho=0.25
    mean_v = np.array([60.0, 140.0])
    cov_v = np.array([[10.0**2, 0.25 * 10.0 * 20.0], [0.25 * 10.0 * 20.0, 20.0**2]])

    def sample_data(n):
        X = rng.multivariate_normal(mean_v, cov_v, size=n)
        X[:, 0] = np.clip(X[:, 0], 40.0, 80.0)
        X[:, 1] = np.clip(X[:, 1], 105.0, 185.0)
        lp = -0.80 + 0.90 * (X[:, 0] - 60.0) / 10.0 + 0.75 * (X[:, 1] - 140.0) / 20.0
        y = rng.binomial(1, expit(lp))
        return X, y

    X_dev, y_dev = sample_data(n_dev)
    X_val, y_val = sample_data(n_val)

    # 拟合主效应 logistic 回归与剪枝 CART 分类树
    fit_lr = sm.Logit(y_dev, sm.add_constant(X_dev)).fit(disp=0)
    tree, alpha_opt = select_pruned_tree(X_dev, y_dev, seed=seed)

    p_lr_dev = expit(sm.add_constant(X_dev) @ fit_lr.params)
    p_lr_val = expit(sm.add_constant(X_val) @ fit_lr.params)
    p_tr_dev = tree.predict_proba(X_dev)[:, 1]
    p_tr_val = tree.predict_proba(X_val)[:, 1]

    c_lr_dev, c_lr_val = roc_auc_score(y_dev, p_lr_dev), roc_auc_score(y_val, p_lr_val)
    c_tr_dev, c_tr_val = roc_auc_score(y_dev, p_tr_dev), roc_auc_score(y_val, p_tr_val)
    br_lr_val = brier_score_loss(y_val, p_lr_val)
    br_tr_val = brier_score_loss(y_val, p_tr_val)
    n_leaves = tree.get_n_leaves()

    # 提取矩形区域，并找出相邻切点处最大概率跳变示例
    x1_lim, x2_lim = (40.0, 80.0), (105.0, 185.0)
    regions = leaf_regions(tree, x1_lim, x2_lim)
    root_feat = tree.tree_.feature[0]
    root_thr = tree.tree_.threshold[0]
    # 沿中位另一变量考察根节点切点两侧 +/- 0.5 单位的预测跳变
    if root_feat == 0:
        pt_lo = np.array([[root_thr - 0.5, 140.0]])
        pt_hi = np.array([[root_thr + 0.5, 140.0]])
        var_name, unit = "年龄", "岁"
    else:
        pt_lo = np.array([[60.0, root_thr - 0.5]])
        pt_hi = np.array([[60.0, root_thr + 0.5]])
        var_name, unit = "收缩压", "mmHg"
    jump_tr_lo = tree.predict_proba(pt_lo)[0, 1]
    jump_tr_hi = tree.predict_proba(pt_hi)[0, 1]
    jump_lr_lo = expit(np.array([1.0, pt_lo[0, 0], pt_lo[0, 1]]) @ fit_lr.params)
    jump_lr_hi = expit(np.array([1.0, pt_hi[0, 0], pt_hi[0, 1]]) @ fit_lr.params)

    print(
        f"[S04a-tree-vs-logit] 开发集 n={n_dev}（事件 {int(y_dev.sum())} 例，{y_dev.mean():.1%}），"
        f"验证集 n={n_val}；CART 剪枝后 {n_leaves} 个终端结点（ccp_alpha={alpha_opt:.4f}）；"
        f"logistic 开发 c={c_lr_dev:.3f}、验证 c={c_lr_val:.3f}、验证 Brier={br_lr_val:.3f}；"
        f"CART 开发 c={c_tr_dev:.3f}、验证 c={c_tr_val:.3f}、验证 Brier={br_tr_val:.3f}；"
        f"根切点 {var_name}={root_thr:.1f} {unit} 两侧（+/-0.5）CART 从 {jump_tr_lo:.1%} 跳至 {jump_tr_hi:.1%}，"
        f"logistic 仅从 {jump_lr_lo:.1%} 变至 {jump_lr_hi:.1%}"
    )

    # 二维网格预测
    g1 = np.linspace(x1_lim[0], x1_lim[1], 240)
    g2 = np.linspace(x2_lim[0], x2_lim[1], 240)
    G1, G2 = np.meshgrid(g1, g2)
    grid_X = np.column_stack([G1.ravel(), G2.ravel()])
    Z_lr = expit(sm.add_constant(grid_X) @ fit_lr.params).reshape(G1.shape)
    Z_tr = tree.predict_proba(grid_X)[:, 1].reshape(G1.shape)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05), sharey=True)
    cmap = plt.get_cmap("viridis_r")  # 浅黄=低风险，深紫蓝=高风险

    # 左图：logistic 回归平滑曲面
    ax = axes[0]
    im = ax.imshow(Z_lr, origin="lower", extent=[x1_lim[0], x1_lim[1], x2_lim[0], x2_lim[1]],
                   aspect="auto", cmap=cmap, vmin=0.0, vmax=0.90)
    cs_lo = ax.contour(G1, G2, Z_lr, levels=[0.10, 0.30], colors=sp.INK, linewidths=0.85, linestyles="-")
    ax.clabel(cs_lo, fmt=lambda v: f"{v:.0%}", fontsize=7.0, inline=True, inline_spacing=3,
              manual=[(49.5, 136.0), (57.5, 147.0)])
    cs_hi = ax.contour(G1, G2, Z_lr, levels=[0.50, 0.70], colors="white", linewidths=0.95, linestyles="-")
    ax.clabel(cs_hi, fmt=lambda v: f"{v:.0%}", fontsize=7.0, inline=True, inline_spacing=3,
              manual=[(64.0, 154.0), (71.5, 156.0)])
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.set_xlabel("年龄（岁）")
    ax.set_ylabel("收缩压（mmHg）")
    ax.set_title(f"logistic 回归（验证 c = {c_lr_val:.3f}）", loc="left")
    ax.grid(False)

    # 右图：CART 矩形阶梯曲面
    ax = axes[1]
    ax.imshow(Z_tr, origin="lower", extent=[x1_lim[0], x1_lim[1], x2_lim[0], x2_lim[1]],
              aspect="auto", cmap=cmap, vmin=0.0, vmax=0.90)
    for x0, x1, y0, y1, prob, n_node in regions:
        if x0 > x1_lim[0]:
            ax.plot([x0, x0], [y0, y1], color="white", lw=1.0)
        if x1 < x1_lim[1]:
            ax.plot([x1, x1], [y0, y1], color="white", lw=1.0)
        if y0 > x2_lim[0]:
            ax.plot([x0, x1], [y0, y0], color="white", lw=1.0)
        if y1 < x2_lim[1]:
            ax.plot([x0, x1], [y1, y1], color="white", lw=1.0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        txt_col = "white" if prob >= 0.45 else sp.INK
        ax.text(cx, cy, f"{prob:.0%}", ha="center", va="center",
                color=txt_col, fontsize=7.5, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.set_xlabel("年龄（岁）")
    ax.set_title(f"分类树 CART（{n_leaves} 结点，验证 c = {c_tr_val:.3f}）", loc="left")
    ax.grid(False)

    fig.subplots_adjust(left=0.09, right=0.87, bottom=0.17, top=0.88, wspace=0.08)
    cbar_ax = fig.add_axes([0.89, 0.17, 0.022, 0.71])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("预测事件概率", fontsize=7.5)
    cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    cbar.outline.set_linewidth(0.5)

    sp.save(fig, OUT / "S04a-tree-vs-logit")


def fig_nagelkerke():
    """4.2.2 节：按 Nagelkerke 定义重绘图 4.5，并与原图曲线（指数符号写反）对比。"""
    rates = [0.01, 0.02, 0.05, 0.10, 0.20, 0.50]
    cols = sp.ordinal(len(rates), light=0.82, dark=0.08)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    ax = axes[0]
    for k, r in enumerate(rates):
        d0 = -2 * (r * np.log(r) + (1 - r) * np.log(1 - r))  # -2 LL0 / n
        x = np.linspace(0, d0, 200)
        y = (1 - np.exp(-x)) / (1 - np.exp(-d0))
        c = cols[k] if cols is not None else None
        ax.plot(x, y, color=c, lw=1.5)
        ax.text(d0, 1.03, f"{r:.0%}", ha="center", va="bottom", fontsize=7, color=c)
        print(f"[S04a-nagel] 事件率 {r:.0%}: LR/n 上限 {d0:.3f}")
    ax.set_xlim(0, 1.45); ax.set_ylim(0, 1.12)
    ax.set_xlabel("LR / n"); ax.set_ylabel("Nagelkerke $R^2$")
    ax.set_title("按定义计算（上凸）", fontsize=9)
    ax = axes[1]
    r = 0.5; d0 = 2 * np.log(2)
    x = np.linspace(0, d0, 200)
    y_ok = (1 - np.exp(-x)) / (1 - np.exp(-d0))
    y_bk = (np.exp(x) - 1) / (np.exp(d0) - 1)
    ax.plot(x, y_ok, color=sp.CONTRAST, lw=1.7, label="按定义")
    ax.plot(x, y_bk, color=sp.CONTEXT, lw=1.5, ls="--", label="原书图 4.5 的曲线")
    for x0 in (0.4, 1.0):
        a = (1 - np.exp(-x0)) / (1 - np.exp(-d0)); b = (np.exp(x0) - 1) / (np.exp(d0) - 1)
        ax.plot([x0, x0], [b, a], color=sp.GRID, lw=0.8, zorder=0)
        ax.scatter([x0, x0], [a, b], s=16, color=[sp.CONTRAST, sp.CONTEXT], zorder=3)
        ax.annotate(f"{a:.2f}", (x0, a), xytext=(-4, 5), textcoords="offset points", ha="right", fontsize=7, color=sp.CONTRAST)
        ax.annotate(f"{b:.2f}", (x0, b), xytext=(4, -9), textcoords="offset points", ha="left", fontsize=7, color=sp.INK2)
        print(f"[S04a-nagel] 事件率 50%，LR/n={x0}: 按定义 {a:.3f}，原图曲线 {b:.3f}")
    ax.set_xlim(0, 1.45); ax.set_ylim(0, 1.05)
    ax.set_xlabel("LR / n"); ax.set_title("事件率 50%", fontsize=9)
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    fig.tight_layout()
    sp.save(fig, OUT / "S04a-nagel")


if __name__ == "__main__":
    fig_nagelkerke()
    fig_smearing()
    fig_bayes_logit()
    fig_naive_bayes()
    fig_tree_vs_logit()
