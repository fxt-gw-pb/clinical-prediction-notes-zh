"""S14 第 14 章补充图。在卷目录（2_模型开发/）下运行：
    python3 code/supfig_S14.py
或指定输出目录：
    SUPFIG_OUT=/path/to/out python3 supfig_S14.py

图中引用的数字在运行时打印，图注以打印结果为准。

S14-tbi-forest   IMPACT 15 项 TBI 研究：截距与 3 个预测因子的森林图、汇总 95% CI 与 95% 预测区间（表 14.2；14.1.2 节）
S14-aaa-compare  AAA 术后死亡预测：本地 ML、惩罚 ML、适应法 1 与总体校准法的系数及 95% CI 对比（表 14.4-14.6、14.3.1 节）
S14-stacking     小样本本地数据上，堆叠回归（3 个已发表模型）与本地全模型 ML、本地岭回归、单一已发表模型的性能对比（模拟；14.3.2 节）
S14-bayes-prior  贝叶斯有信息先验：不同先验等效事件数下，后验均值、95% 可信带与先验权重随本地事件数的变化（解析计算；14.3.3 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from scipy.special import expit
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def fig_tbi_forest():
    """原书表 14.2：IMPACT 15 项创伤性脑损伤（TBI）研究的 1x4 森林图与 95% 预测区间。"""
    # 表 14.2 逐项研究估计值与标准误 (est, se)，按研究 1-15 排列
    table14_2 = {
        "截距": {
            "studies": [
                (-1.22, 0.09), (-1.40, 0.10), (-1.35, 0.22), (-1.34, 0.09), (-1.73, 0.10),
                (-1.41, 0.19), (-0.93, 0.11), (-0.73, 0.12), (-1.28, 0.35), (-1.41, 0.12),
                (-1.44, 0.11), (-1.49, 0.17), (-1.43, 0.14), (-1.61, 0.11), (-2.07, 0.18),
            ],
            "pooled": (-1.35, 0.07),
            "tau": 0.25,
            "pi": (-1.92, -0.78),
        },
        "年龄（每 10 岁）": {
            "studies": [
                (0.20, 0.05), (0.21, 0.07), (0.28, 0.09), (0.20, 0.06), (0.21, 0.05),
                (0.30, 0.09), (0.43, 0.05), (0.47, 0.07), (0.38, 0.16), (0.40, 0.05),
                (0.22, 0.06), (0.24, 0.10), (0.22, 0.09), (0.17, 0.07), (0.52, 0.07),
            ],
            "pooled": (0.28, 0.03),
            "tau": 0.09,
            "pi": (0.08, 0.48),
        },
        "运动评分": {
            "studies": [
                (-0.39, 0.08), (-0.40, 0.08), (-0.28, 0.12), (-0.14, 0.07), (-0.52, 0.06),
                (-0.45, 0.13), (-0.30, 0.09), (-0.42, 0.10), (-0.23, 0.22), (-0.45, 0.09),
                (-0.40, 0.09), (-0.39, 0.11), (-0.42, 0.11), (-0.34, 0.09), (-0.59, 0.15),
            ],
            "pooled": (-0.38, 0.03),
            "tau": 0.07,
            "pi": (-0.55, -0.20),
        },
        "瞳孔反应": {
            "studies": [
                (0.41, 0.11), (0.36, 0.11), (0.71, 0.23), (0.74, 0.11), (0.52, 0.08),
                (0.82, 0.17), (1.01, 0.12), (0.57, 0.12), (0.34, 0.26), (0.80, 0.12),
                (0.43, 0.11), (0.68, 0.14), (0.68, 0.14), (0.29, 0.16), (0.91, 0.16),
            ],
            "pooled": (0.61, 0.06),
            "tau": 0.17,
            "pi": (0.21, 1.01),
        },
    }

    summary_parts = []
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 4.1), sharey=True)
    y_studies = np.arange(15, 0, -1, dtype=float)
    y_ci = -0.35
    y_pi = -1.45
    half_span = 1.22  # 四个面板采用相同的 log-OR 跨度（2.44），便于直接比较离散度与异质性

    for idx, (label, info) in enumerate(table14_2.items()):
        ax = axes[idx]
        est = np.array([x[0] for x in info["studies"]])
        se = np.array([x[1] for x in info["studies"]])
        mu, mu_se = info["pooled"]
        tau = info["tau"]
        pi_lo, pi_hi = info["pi"]
        ci_lo, ci_hi = mu - 1.96 * mu_se, mu + 1.96 * mu_se
        ci_w = ci_hi - ci_lo
        pi_w = pi_hi - pi_lo
        ratio = pi_w / ci_w
        summary_parts.append(
            f"{label}: 汇总 {mu:.2f} (95% CI [{ci_lo:.2f}, {ci_hi:.2f}], 宽 {ci_w:.2f}), "
            f"tau={tau:.2f}, 95% PI [{pi_lo:.2f}, {pi_hi:.2f}] (宽 {pi_w:.2f}, 为 CI 的 {ratio:.1f} 倍)"
        )

        # 汇总中心参考线与 0 参照线
        ax.axvline(mu, color=sp.FOCAL, lw=0.8, ls="--", alpha=0.65, zorder=1)
        if mu - half_span < 0 < mu + half_span:
            ax.axvline(0.0, color=sp.LIGHT, lw=0.7, ls=":", zorder=1)

        # 各研究点估计与 95% CI
        ax.errorbar(
            est, y_studies, xerr=1.96 * se, fmt="o", ms=3.0,
            color=sp.INK2, ecolor=sp.CONTEXT, elinewidth=0.9, capsize=0, zorder=3
        )
        # 标出正文中用偏移量法重估截距的研究 14
        ax.plot(est[13], y_studies[13], "o", ms=3.8, color=sp.GREEN, zorder=4)

        # 分隔线
        ax.axhline(0.35, color=sp.GRID, lw=0.9)

        # 底部：汇总 95% CI（实心蓝色菱形）
        diamond = Polygon(
            [(ci_lo, y_ci), (mu, y_ci + 0.32), (ci_hi, y_ci), (mu, y_ci - 0.32)],
            closed=True, facecolor=sp.FOCAL, edgecolor=sp.FOCAL, lw=0.8, zorder=4
        )
        ax.add_patch(diamond)

        # 底部：95% 预测区间（橙色横线 + 端点短竖线）
        ax.plot([pi_lo, pi_hi], [y_pi, y_pi], color=sp.CONTRAST, lw=2.0, zorder=4)
        ax.plot([pi_lo, pi_lo], [y_pi - 0.25, y_pi + 0.25], color=sp.CONTRAST, lw=1.4, zorder=4)
        ax.plot([pi_hi, pi_hi], [y_pi - 0.25, y_pi + 0.25], color=sp.CONTRAST, lw=1.4, zorder=4)
        ax.plot(mu, y_pi, "o", ms=2.8, color=sp.CONTRAST, zorder=5)

        ax.set_xlim(mu - half_span, mu + half_span)
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.8))
        ax.set_title(f"{label}\n($\\tau$ = {tau:.2f})", loc="left", fontsize=7.8)
        ax.set_xlabel("回归系数", fontsize=7.5)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=7)

    yticks = list(y_studies) + [y_ci, y_pi]
    ylabels = [f"研究 {i}" if i != 14 else "研究 14*" for i in range(1, 16)] + ["汇总 95% CI", "95% 预测区间"]
    axes[0].set_yticks(yticks, ylabels, fontsize=7.2)
    axes[0].set_ylim(-2.2, 15.8)

    # 给 y 轴底部两行汇总标签加粗配色
    tick_labels = axes[0].get_yticklabels()
    tick_labels[-2].set_color(sp.FOCAL)
    tick_labels[-2].set_fontweight("bold")
    tick_labels[-1].set_color(sp.CONTRAST)
    tick_labels[-1].set_fontweight("bold")
    tick_labels[13].set_color(sp.GREEN)

    or_span = np.exp(-0.78 - (-1.92))
    print("[S14-tbi-forest] " + "；".join(summary_parts) + f"；截距 95% PI 两端比值比相差 {or_span:.2f} 倍")
    fig.subplots_adjust(wspace=0.14)
    sp.save(fig, OUT / "S14-tbi-forest")


def fig_aaa_compare():
    """原书表 14.4-14.6 与 14.3.1 节：AAA 术后死亡预测（n=238/246，18 例死亡）五种估计方法对比。"""
    # 按“心脏合并症（强相关）”与“其他预测因子”分组排列
    items = [
        # (名称, 是否心脏合并症, 文献RE, 文献SE, 本地ML, 本地ML_SE, 本地惩罚, 适应法1, 适应法1_SE)
        ("心肌梗死史", True, 1.03, 0.32, 0.74, 0.57, 0.57, 0.27, 0.41),
        ("充血性心力衰竭", True, 1.59, 0.41, 1.04, 0.59, 0.67, 0.85, 0.47),
        ("心电图缺血", True, 1.51, 0.38, 0.99, 0.62, 0.63, 0.79, 0.48),
        ("肾功能受损", False, 1.30, 0.26, 1.12, 0.77, 0.74, 1.18, 0.41),
        ("肺功能受损", False, 0.85, 0.24, 0.61, 0.59, 0.39, 0.62, 0.34),
        ("年龄（每 10 岁）", False, 0.79, 0.11, 0.58, 0.39, 0.34, 0.38, 0.14),
        ("女性", False, 0.36, 0.18, 0.30, 0.86, 0.17, 0.38, 0.40),
    ]
    df = pd.DataFrame(
        items,
        columns=["name", "cardiac", "lit", "lit_se", "ml", "ml_se", "pen", "adapt", "adapt_se"],
    )
    df["overall"] = 0.69 * df["lit"]
    df["var_red_pct"] = 100.0 * (1.0 - (df["adapt_se"] ** 2) / (df["ml_se"] ** 2))

    # 打印关键数字
    vr_str = "，".join(f"{r.name} {r.var_red_pct:.0f}%" for r in df.itertuples())
    cardiac_str = "，".join(
        f"{r.name}: 适应法 {r.adapt:.2f} vs 总体校准 {r.overall:.2f}"
        for r in df[df["cardiac"]].itertuples()
    )
    print(f"[S14-aaa-compare] 适应法 1 相对本地 ML 的方差降幅：{vr_str}")
    print(
        f"[S14-aaa-compare] 心脏合并症分化：{cardiac_str}；"
        f"肾功能受损: 适应法 {df.loc[3, 'adapt']:.2f} vs 总体校准 {df.loc[3, 'overall']:.2f}；"
        f"年龄 SE 从 {df.loc[5, 'ml_se']:.2f} 降至 {df.loc[5, 'adapt_se']:.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.15), sharey=True, gridspec_kw={"width_ratios": [1.18, 1.0]})
    y = np.arange(len(df) - 1, -1, -1, dtype=float)

    # 两个面板统一加三项心脏合并症淡底色与分隔线
    for ax in axes:
        ax.axhspan(3.55, 6.55, color="#F3EFE6", alpha=0.85, zorder=0)
        ax.axhline(3.55, color=sp.LIGHT, lw=0.8, ls="--", zorder=1)
        ax.axvline(0.0, color=sp.INK2, lw=0.7, ls=":", zorder=1)
        ax.grid(axis="y", visible=False)

    # 左图：本地 ML（95% CI）、适应法 1（95% CI）、本地惩罚 ML（点估计）
    ax = axes[0]
    off_ml, off_ad, off_pen = 0.21, -0.02, -0.24
    ax.errorbar(
        df["ml"], y + off_ml, xerr=1.96 * df["ml_se"], fmt="o", ms=3.5,
        color=sp.CONTRAST, ecolor=sp.CONTRAST, elinewidth=1.0, capsize=2,
        label="本地多变量 ML（95% CI）", zorder=3
    )
    ax.errorbar(
        df["adapt"], y + off_ad, xerr=1.96 * df["adapt_se"], fmt="s", ms=3.7,
        color=sp.FOCAL, ecolor=sp.FOCAL, elinewidth=1.3, capsize=2,
        label="文献适应法 1（95% CI）", zorder=4
    )
    ax.scatter(
        df["pen"], y + off_pen, marker="D", s=18, color=sp.INK2,
        label="本地惩罚 ML（点估计）", zorder=3
    )
    ax.set_xlim(-1.6, 2.8)
    ax.set_xlabel("对数比值比（回归系数）")
    ax.set_title("与仅用本地数据对比：置信区间缩窄", loc="left", fontsize=8.0, pad=33)
    ax.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.015), ncol=2,
        fontsize=6.5, frameon=False, handletextpad=0.4, columnspacing=0.9
    )
    ax.text(-1.50, 6.45, "强相关心脏合并症", fontsize=6.7, color=sp.INK2, va="top")

    # 右图：文献单变量随机效应 -> 总体校准法（0.69 倍）vs 适应法 1
    ax = axes[1]
    for i, r in enumerate(df.itertuples()):
        yi = y[i]
        # 竖向短基准线对齐文献单变量点，再分别向左/右延伸至总体校准与适应法
        ax.plot([r.lit, r.lit], [yi - 0.13, yi + 0.13], color=sp.CONTEXT, lw=0.8, zorder=2)
        ax.plot([r.lit, r.overall], [yi + 0.13, yi + 0.13], color=sp.GREEN, lw=1.1, alpha=0.65, zorder=2)
        ax.plot([r.lit, r.adapt], [yi - 0.13, yi - 0.13], color=sp.FOCAL, lw=1.1, alpha=0.65, zorder=2)

    ax.scatter(
        df["lit"], y, marker="o", s=24, facecolors="white", edgecolors=sp.INK2,
        linewidths=1.1, label="文献单变量随机效应", zorder=4
    )
    ax.scatter(
        df["overall"], y + 0.13, marker="^", s=25, color=sp.GREEN,
        label="总体校准法（0.69 倍）", zorder=4
    )
    ax.scatter(
        df["adapt"], y - 0.13, marker="s", s=23, color=sp.FOCAL,
        label="文献适应法 1", zorder=5
    )
    ax.set_xlim(-0.05, 1.85)
    ax.set_xlabel("对数比值比（回归系数）")
    ax.set_title("从文献单变量出发：适应法保留相关差异", loc="left", fontsize=8.0, pad=33)
    ax.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.015), ncol=2,
        fontsize=6.5, frameon=False, handletextpad=0.4, columnspacing=0.9
    )

    axes[0].set_yticks(y, df["name"], fontsize=7.6)
    axes[0].set_ylim(-0.6, 6.6)
    fig.tight_layout()
    sp.save(fig, OUT / "S14-aaa-compare")


def _fit_logit(X, y, lam=0.0, max_iter=25):
    """带 L2 惩罚的 logistic 回归 Newton-Raphson 求解（不惩罚截距）。返回 (intercept, coef) 或 None。"""
    n, p = X.shape
    Xd = np.column_stack([np.ones(n), X])
    pen = np.zeros(p + 1)
    pen[1:] = lam
    b = np.zeros(p + 1)
    p0 = np.clip(y.mean(), 1e-4, 1 - 1e-4)
    b[0] = np.log(p0 / (1.0 - p0))
    for _ in range(max_iter):
        eta = np.clip(Xd @ b, -30.0, 30.0)
        mu = expit(eta)
        w = np.maximum(mu * (1.0 - mu), 1e-10)
        g = Xd.T @ (y - mu) - pen * b
        H = (Xd * w[:, None]).T @ Xd
        H[np.arange(p + 1), np.arange(p + 1)] += pen + 1e-9
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
        b += step
        if np.max(np.abs(step)) < 1e-7:
            break
    if not np.all(np.isfinite(b)) or np.max(np.abs(b[1:])) > 12.0:
        return None
    return b[0], b[1:]


def _fit_ridge_cv(X, y, lams, n_folds=5, rng=None):
    """分层 5 折交叉验证选择偏差最小的 L2 惩罚强度。"""
    idx1 = np.where(y == 1)[0]
    idx0 = np.where(y == 0)[0]
    if rng is not None:
        rng.shuffle(idx1)
        rng.shuffle(idx0)
    folds = np.zeros(len(y), dtype=int)
    folds[idx1] = np.arange(len(idx1)) % n_folds
    folds[idx0] = np.arange(len(idx0)) % n_folds
    best_lam, best_loss = lams[0], np.inf
    for lam in lams:
        loss = 0.0
        ok = True
        for k in range(n_folds):
            tr = folds != k
            va = ~tr
            fit = _fit_logit(X[tr], y[tr], lam=lam)
            if fit is None:
                ok = False
                break
            a, b = fit
            eta = np.clip(a + X[va] @ b, -30.0, 30.0)
            # 负对数似然：log(1 + exp(eta)) - y * eta
            loss += np.sum(np.logaddexp(0.0, eta) - y[va] * eta)
        if ok and loss < best_loss:
            best_loss = loss
            best_lam = lam
    return _fit_logit(X, y, lam=best_lam)


def _calib_slope(y, lp):
    """在测试总体上求 logistic 校准斜率（2 参数 Newton-Raphson）。"""
    fit = _fit_logit(lp[:, None], y, lam=0.0)
    return np.nan if fit is None else float(fit[1][0])


def fig_stacking(seed=1432, reps=200):
    """模拟 14.3.2 节堆叠回归：12 个预测因子、3 个不同变量子集的已发表模型。"""
    rng = np.random.default_rng(seed)
    p = 12
    # 构建块相关协方差矩阵（每 4 个临床预测因子块内相关 0.25，块间相关 0.05）
    cov = np.full((p, p), 0.05)
    for b in range(3):
        cov[4 * b:4 * b + 4, 4 * b:4 * b + 4] = 0.25
    np.fill_diagonal(cov, 1.0)
    chol = np.linalg.cholesky(cov)

    # 12 个异质性真实预测因子（有正有负、强弱不等，符合实际临床模型）
    beta_true = np.array([
        0.55, -0.45, 0.35, 0.25,
        0.50, -0.40, 0.30, -0.25,
        0.52, -0.38, 0.32, 0.22,
    ])
    alpha_true = -2.25  # 总体事件率约 15%

    def sample_data(n, alpha, beta):
        X = rng.standard_normal((n, p)) @ chol.T
        prob = expit(alpha + X @ beta)
        y = rng.binomial(1, prob).astype(float)
        return X, y

    # 独立大测试总体（代表本地目标总体）
    X_pop, y_pop = sample_data(20000, alpha_true, beta_true)
    prev_pop = float(y_pop.mean())
    c_oracle = roc_auc_score(y_pop, X_pop @ beta_true)

    # 3 个已发表模型（各含 5 个变量、在外部大样本上开发，彼此部分重叠且合集覆盖全部 12 个变量）
    subsets = [
        [0, 1, 2, 3, 4],
        [4, 5, 6, 7, 8],
        [0, 8, 9, 10, 11],
    ]
    ext_shifts = [0.40, -0.35, 0.25]
    pub_coefs = []
    pub_c = []
    for sub, shift in zip(subsets, ext_shifts):
        beta_ext = beta_true + rng.normal(0.0, 0.05, size=p)
        X_ext, y_ext = sample_data(4000, alpha_true + shift, beta_ext)
        _, b_sub = _fit_logit(X_ext[:, sub], y_ext, lam=0.0)
        pub_coefs.append((sub, b_sub))
        pub_c.append(roc_auc_score(y_pop, X_pop[:, sub] @ b_sub))

    LP_pop = np.column_stack([X_pop[:, sub] @ b for sub, b in pub_coefs])
    best_single_idx = int(np.argmax(pub_c))
    best_single_slope = _calib_slope(y_pop, LP_pop[:, best_single_idx])

    events_grid = [25, 50, 120]
    lams = np.geomspace(0.5, 50.0, 9)
    rows = []

    def eval_lp(lp):
        return roc_auc_score(y_pop, lp), _calib_slope(y_pop, lp)

    for ev in events_grid:
        n_loc = int(round(ev / prev_pop))
        for _ in range(reps):
            X_loc, y_loc = sample_data(n_loc, alpha_true, beta_true)
            if y_loc.sum() < 12:
                continue

            # 1. 本地全模型 ML（12 个预测因子，12 df）
            m_ml = _fit_logit(X_loc, y_loc, lam=0.0)
            if m_ml is not None:
                c_ml, sl_ml = eval_lp(X_pop @ m_ml[1])
                rows.append((ev, "本地全模型 ML (12 df)", c_ml, sl_ml))

            # 2. 本地岭回归（12 个预测因子，5 折 CV 选 L2 惩罚）
            m_rd = _fit_ridge_cv(X_loc, y_loc, lams, n_folds=5, rng=rng)
            if m_rd is not None:
                c_rd, sl_rd = eval_lp(X_pop @ m_rd[1])
                rows.append((ev, "本地岭回归 (12 变量)", c_rd, sl_rd))

            # 3. 堆叠回归（3 个已发表模型线性预测子，仅 3 df）
            LP_loc = np.column_stack([X_loc[:, sub] @ b for sub, b in pub_coefs])
            m_stk = _fit_logit(LP_loc, y_loc, lam=0.0)
            if m_stk is not None:
                c_stk, sl_stk = eval_lp(LP_pop @ m_stk[1])
                rows.append((ev, "堆叠回归 (3 df)", c_stk, sl_stk))

    res = pd.DataFrame(rows, columns=["events", "method", "c", "slope"])
    summ = res.groupby(["events", "method"]).agg(
        c_med=("c", "median"), c_q25=("c", lambda s: s.quantile(0.25)), c_q75=("c", lambda s: s.quantile(0.75)),
        sl_med=("slope", "median"), sl_q25=("slope", lambda s: s.quantile(0.25)), sl_q75=("slope", lambda s: s.quantile(0.75)),
        k=("c", "size"),
    )
    print(
        f"[S14-stacking] 测试总体事件率 {prev_pop:.1%}，真实全模型 c = {c_oracle:.3f}；"
        f"3 个单一已发表模型 c = {', '.join(f'{v:.3f}' for v in pub_c)}（最佳 {pub_c[best_single_idx]:.3f}，"
        f"总体校准斜率 {best_single_slope:.2f}）"
    )
    print("[S14-stacking] 各事件数中位数：\n" + summ[["c_med", "sl_med", "k"]].round(3).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2))
    x = np.arange(len(events_grid))
    methods_cfg = [
        ("堆叠回归 (3 df)", sp.FOCAL, "o", -0.18),
        ("本地岭回归 (12 变量)", sp.GREEN, "s", 0.0),
        ("本地全模型 ML (12 df)", sp.CONTRAST, "^", 0.18),
    ]

    # 左图：总体中的 c 统计量
    ax = axes[0]
    handles = []
    for mname, colr, mk, off in methods_cfg:
        sub = summ.xs(mname, level="method").loc[events_grid]
        h = ax.errorbar(
            x + off, sub["c_med"],
            yerr=[sub["c_med"] - sub["c_q25"], sub["c_q75"] - sub["c_med"]],
            fmt=mk, ms=4.2, color=colr, capsize=2.2, lw=1.2, label=mname, zorder=4
        )
        handles.append(h)
    ax.axhline(c_oracle, color=sp.INK2, ls="--", lw=0.85, zorder=2)
    ax.text(2.42, c_oracle + 0.003, f"真实全模型 {c_oracle:.3f}", ha="right", va="bottom", fontsize=6.6, color=sp.INK2)
    ax.axhline(pub_c[best_single_idx], color=sp.PURPLE, ls=":", lw=1.2, zorder=2)
    ax.text(
        2.42, pub_c[best_single_idx] - 0.003,
        f"最佳单一已发表模型 {pub_c[best_single_idx]:.3f}",
        ha="right", va="top", fontsize=6.6, color=sp.PURPLE
    )
    ax.set_xticks(x, [f"{e}\n(n≈{int(round(e / prev_pop))})" for e in events_grid])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0.705, 0.812)
    ax.set_xlabel("本地开发样本的事件数")
    ax.set_ylabel("测试总体中的 c 统计量")
    ax.set_title("区分度：堆叠融合 3 个模型的信息", loc="left", fontsize=8.0)

    # 右图：总体中的校准斜率
    ax = axes[1]
    for mname, colr, mk, off in methods_cfg:
        sub = summ.xs(mname, level="method").loc[events_grid]
        ax.errorbar(
            x + off, sub["sl_med"],
            yerr=[sub["sl_med"] - sub["sl_q25"], sub["sl_q75"] - sub["sl_med"]],
            fmt=mk, ms=4.2, color=colr, capsize=2.2, lw=1.2, zorder=4
        )
    ax.axhline(1.0, color=sp.INK2, ls="--", lw=0.85, zorder=2)
    ax.set_xticks(x, [str(e) for e in events_grid])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0.38, 1.44)
    ax.set_xlabel("本地开发样本的事件数")
    ax.set_ylabel("测试总体中的校准斜率")
    ax.set_title("校准斜率：低自由度大幅减轻过拟合", loc="left", fontsize=8.0)

    fig.legend(
        handles=handles, labels=[m[0] for m in methods_cfg],
        loc="upper center", bbox_to_anchor=(0.52, 1.03), ncol=3,
        fontsize=7.0, frameon=False, columnspacing=1.5
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    sp.save(fig, OUT / "S14-stacking")


def fig_bayes_prior():
    """14.3.3 节：贝叶斯有信息先验（正态共轭近似），后验均值、95% 可信带与先验权重随本地事件数变化。"""
    beta_prior = np.log(2.0)
    beta_ipd = np.log(4.0)
    priors = [
        (8, "弱先验（$E_0=8$，OR 区间 0.5-8.0）", sp.GREEN),
        (32, "中等先验（$E_0=32$，OR 区间 1.0-4.0）", sp.FOCAL),
        (128, "强先验（$E_0=128$，OR 区间 1.4-2.8）", sp.CONTRAST),
    ]

    E = np.geomspace(6, 420, 300)
    var_ipd = 4.0 / E
    se_ipd = np.sqrt(var_ipd)

    check_E = [20, 100, 300]
    lines = []
    for E0, lab, _ in priors:
        parts = []
        for ec in check_E:
            w = E0 / (E0 + ec)
            post_m = w * beta_prior + (1.0 - w) * beta_ipd
            post_se = np.sqrt(4.0 / (E0 + ec))
            parts.append(f"E={ec}: 权重 {w:.0%}, 后验 {post_m:.2f} (SE {post_se:.2f})")
        lines.append(f"E0={E0} [{'; '.join(parts)}]")
    print(
        f"[S14-bayes-prior] 先验均值 {beta_prior:.2f} (OR=2.0), 本地估计 {beta_ipd:.2f} (OR=4.0), "
        f"纯本地 E=20 时 SE={np.sqrt(4/20):.2f}；" + " | ".join(lines)
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.1))

    # 左图：后验均值曲线与 95% 可信带对比
    ax = axes[0]
    h_local = ax.fill_between(
        E, beta_ipd - 1.96 * se_ipd, beta_ipd + 1.96 * se_ipd,
        color=sp.LIGHT, alpha=0.35, label="纯本地 ML 95% CI", zorder=1
    )
    ax.axhline(beta_ipd, color=sp.INK2, ls="--", lw=0.9, zorder=2)
    ax.axhline(beta_prior, color=sp.INK2, ls=":", lw=0.9, zorder=2)

    handles_l = []
    for E0, lab, colr in priors:
        w = E0 / (E0 + E)
        post_m = w * beta_prior + (1.0 - w) * beta_ipd
        post_se = np.sqrt(4.0 / (E0 + E))
        short_lab = lab.split("（")[0] + f"（$E_0={E0}$）"
        (ln,) = ax.plot(E, post_m, color=colr, lw=1.6, label=short_lab, zorder=4)
        handles_l.append(ln)
        if E0 == 32:
            h_mod = ax.fill_between(
                E, post_m - 1.96 * post_se, post_m + 1.96 * post_se,
                color=colr, alpha=0.18, label="中等先验 95% 可信带", zorder=3
            )
    handles_l.extend([h_mod, h_local])

    ax.text(
        400, beta_ipd + 0.04, "本地似然估计 1.39 (OR=4)", ha="right", va="bottom",
        fontsize=6.4, color=sp.INK2, bbox=dict(fc="white", ec="none", alpha=0.72, pad=0.8), zorder=5
    )
    ax.text(400, beta_prior - 0.04, "先验均值 0.69 (OR=2)", ha="right", va="top", fontsize=6.4, color=sp.INK2)
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100, 200, 400], ["10", "20", "50", "100", "200", "400"])
    ax.set_xlim(6, 420)
    ax.set_ylim(0.10, 2.55)
    ax.set_xlabel("本地事件数 $E$（对数刻度）")
    ax.set_ylabel("后验回归系数（对数比值比）")
    ax.set_title("后验均值与 95% 区间随本地事件数收敛", loc="left", fontsize=7.9)
    ax.legend(handles=handles_l, loc="upper right", fontsize=6.1, frameon=True, facecolor="white", edgecolor="none", framealpha=0.88)

    # 右图：先验权重占比 E0 / (E0 + E)
    ax = axes[1]
    ax.axhline(50.0, color=sp.INK2, ls="--", lw=0.8, zorder=1)
    ax.text(405, 52.0, "权重 50% ($E = E_0$)", ha="right", va="bottom", fontsize=6.4, color=sp.INK2)
    for E0, lab, colr in priors:
        w = 100.0 * E0 / (E0 + E)
        ax.plot(E, w, color=colr, lw=1.6, label=lab, zorder=3)
        ax.plot(E0, 50.0, "o", ms=4.2, color=colr, zorder=4)
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100, 200, 400], ["10", "20", "50", "100", "200", "400"])
    ax.set_xlim(6, 420)
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("本地事件数 $E$（对数刻度）")
    ax.set_ylabel("外部先验所占权重（%）")
    ax.set_title("外部先验权重随本地信息增加而衰减", loc="left", fontsize=7.9)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.02), fontsize=5.9, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)

    fig.tight_layout()
    sp.save(fig, OUT / "S14-bayes-prior")


if __name__ == "__main__":
    fig_tbi_forest()
    fig_aaa_compare()
    fig_stacking()
    fig_bayes_prior()
