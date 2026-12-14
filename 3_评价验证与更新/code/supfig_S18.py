"""S18 第 18 章（18.1-18.5 节）补充图。
在卷目录（3_评价验证与更新/）下运行：
    python3 code/supfig_S18.py
可通过环境变量 SUPFIG_OUT 指定输出目录（默认 figures/sup）。
图中引用的数字在运行时打印，图注以打印结果为准。

S18-ci-pi-bias       均值置信区间、个体预测区间与系统校准偏倚（全模拟；18.2.2 节）
S18-se-covariate     相同线性预测子下不同协变量组合的预测标准误差异（全模拟；18.2.2 节末）
S18-format-deviation 睾丸癌模型不同呈现形式的个体预测概率偏离（n544.csv；18.3.3 节末）
S18-metamodel-tree   直接拟合分类树与基于基础模型的元模型树对比（全模拟；18.4.4 节末）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)
N544_PATH = Path("../src/supp/data/n544.csv")


def fig_ci_pi_bias(seed=1801):
    """18.2.2 节：连续结局 CI vs PI；二分类结局大样本窄 CI 无法覆盖系统校准偏倚。"""
    rng = np.random.default_rng(seed)

    # 左面板：连续结局（儿童年龄预测身高，n = 2000）
    n_lin = 2000
    age_c = rng.uniform(6.0, 14.0, n_lin)
    height = 75.0 + 6.5 * age_c + rng.normal(0.0, 5.0, n_lin)
    X_lin = sm.add_constant(age_c)
    ols = sm.OLS(height, X_lin).fit()

    xg = np.linspace(6.0, 14.0, 160)
    yhat = ols.params[0] + ols.params[1] * xg
    s_err = np.sqrt(ols.mse_resid)
    xbar = age_c.mean()
    sxx = np.sum((age_c - xbar) ** 2)
    t_crit = student_t.ppf(0.975, df=n_lin - 2)
    se_mean = s_err * np.sqrt(1.0 / n_lin + (xg - xbar) ** 2 / sxx)
    se_pred = s_err * np.sqrt(1.0 + 1.0 / n_lin + (xg - xbar) ** 2 / sxx)
    ci_hw_10 = t_crit * s_err * np.sqrt(1.0 / n_lin + (10.0 - xbar) ** 2 / sxx)
    pi_hw_10 = t_crit * s_err * np.sqrt(1.0 + 1.0 / n_lin + (10.0 - xbar) ** 2 / sxx)
    y_10 = ols.params[0] + ols.params[1] * 10.0

    # 右面板：二分类结局（急性心梗 30 天死亡率随年龄变化，开发总体 vs 外部偏移医院）
    def sim_binary(n_samp):
        age = np.clip(rng.normal(62.0, 11.0, n_samp), 40.0, 85.0)
        lp = -2.60 + 0.085 * (age - 60.0)
        y = rng.binomial(1, expit(lp))
        return age, y

    age_s, y_s = sim_binary(400)
    age_l, y_l = sim_binary(20000)
    m_s = sm.Logit(y_s, sm.add_constant(age_s - 60.0)).fit(disp=0)
    m_l = sm.Logit(y_l, sm.add_constant(age_l - 60.0)).fit(disp=0)

    ag = np.linspace(42.0, 84.0, 160)
    Xg = sm.add_constant(ag - 60.0)

    def pred_band(model, X_mat):
        cov = model.cov_params()
        lp = X_mat @ model.params
        se = np.sqrt(np.einsum("ij,jk,ik->i", X_mat, cov, X_mat))
        return expit(lp), expit(lp - 1.96 * se), expit(lp + 1.96 * se)

    ps, ps_lo, ps_hi = pred_band(m_s, Xg)
    pl, pl_lo, pl_hi = pred_band(m_l, Xg)
    p_ext = expit(-2.60 + 0.60 + 0.085 * (ag - 60.0))  # 外部医院基线对数比值高 +0.60

    idx75 = int(np.argmin(np.abs(ag - 75.0)))
    print(
        f"[S18-ci-pi-bias] 左图(n={n_lin}) 10 岁拟合身高 {y_10:.1f} cm，"
        f"95% 均值 CI 半宽 {ci_hw_10:.2f} cm，95% 个体 PI 半宽 {pi_hw_10:.1f} cm；"
        f"右图 75 岁：小样本(n=400, 死亡 {int(y_s.sum())}) 预测 {ps[idx75]:.1%} "
        f"(95% CI {ps_lo[idx75]:.1%}-{ps_hi[idx75]:.1%})，"
        f"大样本(n=20000, 死亡 {int(y_l.sum())}) 预测 {pl[idx75]:.1%} "
        f"(95% CI {pl_lo[idx75]:.1%}-{pl_hi[idx75]:.1%})，"
        f"外部偏移真实风险 {p_ext[idx75]:.1%}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))

    # 左图
    ax = axes[0]
    sub_idx = rng.choice(n_lin, 220, replace=False)
    ax.scatter(age_c[sub_idx], height[sub_idx], s=7, color=sp.LIGHT, alpha=0.65, edgecolors="none", zorder=1)
    ax.fill_between(xg, yhat - t_crit * se_pred, yhat + t_crit * se_pred,
                    color=sp.CONTRAST, alpha=0.14, label="95% 个体预测区间 (PI)", zorder=2)
    ax.plot(xg, yhat - t_crit * se_pred, color=sp.CONTRAST, ls="--", lw=0.9, zorder=3)
    ax.plot(xg, yhat + t_crit * se_pred, color=sp.CONTRAST, ls="--", lw=0.9, zorder=3)
    ax.fill_between(xg, yhat - t_crit * se_mean, yhat + t_crit * se_mean,
                    color=sp.FOCAL, alpha=0.45, zorder=4)
    ax.plot(xg, yhat, color=sp.FOCAL, lw=1.6, label="拟合均值及 95% 置信区间 (CI)", zorder=5)
    ax.annotate(
        f"10 岁时：\n95% CI 半宽 {ci_hw_10:.2f} cm\n95% PI 半宽 {pi_hw_10:.1f} cm",
        xy=(10.0, y_10),
        xytext=(10.6, 114.0),
        fontsize=6.8,
        color=sp.INK,
        bbox=dict(fc="white", ec=sp.GRID, pad=2.5, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.8),
        zorder=6,
    )
    ax.set_xlim(5.8, 14.2)
    ax.set_ylim(98, 184)
    ax.set_xlabel("年龄（岁）")
    ax.set_ylabel("身高（cm）")
    ax.set_title("连续结局（n = 2000）：均值 CI 极窄而个体 PI 仍宽", loc="left")
    ax.legend(loc="upper left", fontsize=6.8)

    # 右图
    ax = axes[1]
    ax.fill_between(ag, 100 * ps_lo, 100 * ps_hi, color=sp.CONTRAST, alpha=0.18,
                    label=f"小样本 (n = 400) 95% CI", zorder=2)
    ax.plot(ag, 100 * ps, color=sp.CONTRAST, lw=1.2, ls=":", zorder=3)
    ax.fill_between(ag, 100 * pl_lo, 100 * pl_hi, color=sp.FOCAL, alpha=0.35, zorder=4)
    ax.plot(ag, 100 * pl, color=sp.FOCAL, lw=1.6, label="大样本 (n = 20000) 及 95% CI", zorder=5)
    ax.plot(ag, 100 * p_ext, color=sp.GREEN, lw=1.6, ls="--",
            label="外部医院真实风险（截距 +0.60）", zorder=6)
    ax.plot([75.0, 75.0], [100 * pl[idx75], 100 * p_ext[idx75]],
            color=sp.GREEN, lw=1.1, ls=":", zorder=6)
    ax.annotate(
        f"75 岁：大样本 95% CI 极窄\n（{pl_lo[idx75]:.1%}-{pl_hi[idx75]:.1%}），"
        f"未覆盖外部真实值 {p_ext[idx75]:.1%}",
        xy=(75.0, 100 * p_ext[idx75]),
        xytext=(43.5, 36.5),
        fontsize=6.5,
        color=sp.INK,
        bbox=dict(fc="white", ec=sp.GRID, pad=2.4, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=sp.GREEN, lw=0.9),
        zorder=7,
    )
    ax.set_xlim(42, 84)
    ax.set_ylim(0, 62)
    ax.set_xlabel("年龄（岁）")
    ax.set_ylabel("30 天死亡风险（%）")
    ax.set_title("二分类结局：大样本窄 CI 不能反映系统校准偏倚", loc="left")
    ax.legend(loc="upper left", fontsize=6.6)

    fig.tight_layout()
    sp.save(fig, OUT / "S18-ci-pi-bias")


def fig_se_covariate(seed=1802):
    """18.2.2 节末：相同线性预测子下，不同协变量组合的精确预测标准误与 95% CI 差异。"""
    rng = np.random.default_rng(seed)
    n = 500
    x1 = rng.binomial(1, 0.45, n)       # 常见二分类特征
    x2 = rng.binomial(1, 0.35, n)       # 常见二分类特征
    x3 = rng.binomial(1, 0.08, n)       # 罕见高危二分类特征
    z_raw = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]], size=n)
    x4, x5 = z_raw[:, 0], z_raw[:, 1]   # 两个中度正相关的连续特征
    lp_true = -0.45 + 0.85 * x1 + 0.80 * x2 + 1.60 * x3 + 0.75 * x4 + 0.55 * x5
    y = rng.binomial(1, expit(lp_true))

    X = np.column_stack([np.ones(n), x1, x2, x3, x4, x5])
    mod = sm.Logit(y, X).fit(disp=0)
    cov = mod.cov_params()
    lp = X @ mod.params
    se = np.sqrt(np.einsum("ij,jk,ik->i", X, cov, X))

    # 全样本仅含截距时的 logit 标准误，用于计算原书 18.2.2 节“有效相似患者数”
    p_bar = y.mean()
    se_full = 1.0 / np.sqrt(n * p_bar * (1.0 - p_bar))

    # 按线性预测子分箱求中位 SE（模拟纸质列线图/评分表按总分给近似区间）
    bins = np.arange(-2.5, 3.01, 0.5)
    bin_id = np.digitize(lp, bins) - 1
    med_x, med_se = [], []
    for b in range(len(bins) - 1):
        m = bin_id == b
        if m.sum() >= 10:
            med_x.append(np.median(lp[m]))
            med_se.append(np.median(se[m]))
    med_x, med_se = np.array(med_x), np.array(med_se)

    # 在 lp 位于 [0.10, 0.55] 内寻找一对 lp 几乎相等（差 < 0.03）但 SE 差异最大的患者
    cand = np.where((lp >= 0.10) & (lp <= 0.55))[0]
    best_pair = None
    best_ratio = 0.0
    for i in cand:
        for j in cand:
            if abs(lp[i] - lp[j]) < 0.03 and se[j] > se[i]:
                ratio = se[j] / se[i]
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_pair = (i, j)
    idx_a, idx_b = best_pair
    lp_mid = 0.5 * (lp[idx_a] + lp[idx_b])
    se_approx = float(np.interp(lp_mid, med_x, med_se))

    neff_a = n * (se_full / se[idx_a]) ** 2
    neff_b = n * (se_full / se[idx_b]) ** 2
    neff_m = n * (se_full / se_approx) ** 2

    def ci_prob(lp_val, se_val):
        return expit(lp_val), expit(lp_val - 1.96 * se_val), expit(lp_val + 1.96 * se_val)

    pa, pa_lo, pa_hi = ci_prob(lp[idx_a], se[idx_a])
    pm, pm_lo, pm_hi = ci_prob(lp_mid, se_approx)
    pb, pb_lo, pb_hi = ci_prob(lp[idx_b], se[idx_b])

    print(
        f"[S18-se-covariate] 模拟 n={n}（事件 {int(y.sum())}，{p_bar:.1%}）；"
        f"中位 SE 范围 {med_se.min():.3f}-{med_se.max():.3f}；"
        f"患者 A(常见组合): lp={lp[idx_a]:.2f}, SE={se[idx_a]:.3f}, "
        f"p={pa:.1%} (95% CI {pa_lo:.1%}-{pa_hi:.1%}), 有效样本量 {neff_a:.0f}；"
        f"近似中位 SE={se_approx:.3f}, p={pm:.1%} (95% CI {pm_lo:.1%}-{pm_hi:.1%})；"
        f"患者 B(罕见组合): lp={lp[idx_b]:.2f}, SE={se[idx_b]:.3f} ({se[idx_b]/se[idx_a]:.1f} 倍), "
        f"p={pb:.1%} (95% CI {pb_lo:.1%}-{pb_hi:.1%}), 有效样本量 {neff_b:.0f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # 左面板：个体精确 SE vs 线性预测子
    ax = axes[0]
    ax.scatter(lp, se, s=10, color=sp.FOCAL, alpha=0.45, edgecolors="none", label="个体精确 SE", zorder=2)
    ax.plot(med_x, med_se, color=sp.INK2, lw=1.6, marker="s", ms=3.2,
            label="按总分分箱的中位 SE（纸质近似）", zorder=3)
    ax.plot([lp[idx_a], lp[idx_b]], [se[idx_a], se[idx_b]], color=sp.CONTRAST, ls="--", lw=1.0, zorder=4)
    ax.scatter([lp[idx_a]], [se[idx_a]], s=42, color=sp.GREEN, edgecolor="white", lw=0.8, zorder=5)
    ax.scatter([lp[idx_b]], [se[idx_b]], s=46, marker="D", color=sp.CONTRAST, edgecolor="white", lw=0.8, zorder=5)

    ax.annotate(
        f"患者 A（常见组合）\nSE = {se[idx_a]:.2f}",
        xy=(lp[idx_a], se[idx_a]),
        xytext=(lp[idx_a] + 0.72, se[idx_a] - 0.065),
        fontsize=6.8,
        color=sp.GREEN,
        fontweight="bold",
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.2),
        arrowprops=dict(arrowstyle="->", color=sp.GREEN, lw=0.8),
        zorder=6,
    )
    ax.annotate(
        f"患者 B（罕见组合）\nSE = {se[idx_b]:.2f}（{se[idx_b]/se[idx_a]:.1f} 倍）",
        xy=(lp[idx_b], se[idx_b]),
        xytext=(lp[idx_b] + 0.65, se[idx_b] + 0.03),
        fontsize=6.8,
        color=sp.CONTRAST,
        fontweight="bold",
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.2),
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8),
        zorder=6,
    )
    ax.set_xlim(-3.2, 3.6)
    ax.set_ylim(0.08, max(se.max() * 1.10, se[idx_b] + 0.16))
    ax.set_xlabel("线性预测子 lp")
    ax.set_ylabel("个体预测标准误 SE(lp)")
    ax.set_title("相同线性预测子下，个体精确 SE 分化明显", loc="left")
    ax.legend(loc="upper left", fontsize=6.6)

    # 右面板：A / 纸质近似 / B 的概率尺度 95% CI 对比
    ax = axes[1]
    items = [
        ("患者 A\n（常见组合）", pa, pa_lo, pa_hi, neff_a, sp.GREEN, "o"),
        ("同总分近似\n（中位 SE）", pm, pm_lo, pm_hi, neff_m, sp.INK2, "s"),
        ("患者 B\n（罕见组合）", pb, pb_lo, pb_hi, neff_b, sp.CONTRAST, "D"),
    ]
    ys = [2.0, 1.0, 0.0]
    ax.axvline(100 * pm, color=sp.LIGHT, ls="--", lw=0.9, zorder=1)
    for y_pos, (lab, p0, lo, hi, neff, col, mk) in zip(ys, items):
        ax.errorbar(
            100 * p0, y_pos,
            xerr=[[100 * (p0 - lo)], [100 * (hi - p0)]],
            fmt=mk, color=col, ms=5.0, lw=1.8, capsize=3.5, zorder=3,
        )
        ax.text(
            100 * p0, y_pos + 0.22,
            f"{p0:.0%}（95% CI: {lo:.0%}-{hi:.0%}；有效样本 ≈ {neff:.0f}）",
            ha="center", va="bottom", fontsize=6.4, color=col,
        )
    ax.set_yticks(ys, [it[0] for it in items])
    ax.set_ylim(-0.55, 2.75)
    ax.set_xlim(18, 88)
    ax.set_xlabel("预测结局概率（%）")
    ax.set_title(f"lp ≈ {lp_mid:.2f} 处的 95% 置信区间对比", loc="left")
    ax.grid(axis="y", visible=False)

    fig.tight_layout()
    sp.save(fig, OUT / "S18-se-covariate")


def fit_penalized_logit(X_pred, y, penalty=4.0, maxiter=50, tol=1e-10):
    """按 rms::lrm 方式拟合带方差缩放 L2 惩罚的 logistic 回归（截距不惩罚）。"""
    X_pred = np.asarray(X_pred, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X_pred.shape
    X = np.column_stack([np.ones(n), X_pred])
    # rms::penalty.matrix 对非截距列采用样本方差（ddof=1）作为缩放权重，使惩罚对尺度不变
    pen_diag = np.zeros(p + 1)
    pen_diag[1:] = penalty * np.var(X_pred, axis=0, ddof=1)
    P = np.diag(pen_diag)

    beta = np.zeros(p + 1)
    p0 = np.clip(y.mean(), 1e-4, 1 - 1e-4)
    beta[0] = np.log(p0 / (1.0 - p0))
    for _ in range(maxiter):
        eta = X @ beta
        prob = expit(eta)
        w = np.clip(prob * (1.0 - prob), 1e-12, None)
        grad = X.T @ (y - prob) - P @ beta
        hess = (X.T * w) @ X + P
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    return beta


def load_n544(path):
    """按 src/supp/chapters/18-presentation.qmd 的列映射读入 n544.csv 并打印列名核对。"""
    raw = pd.read_csv(path)
    print(f"[S18-format-deviation] 读入 {path}：shape={raw.shape}，原始列名={list(raw.columns)}")
    df = raw.copy()
    first_col = str(df.columns[0])
    if df.shape[1] >= 12 and (
        first_col.startswith("Unnamed") or first_col in ("", "X", "V1", "id", "ID")
        or np.array_equal(df.iloc[:, 0].values, np.arange(1, len(df) + 1))
    ):
        df = df.iloc[:, 1:].copy()

    expected = [
        "Teratoma", "Pre.AFP", "Pre.HCG", "Pre.lnLDH", "sqpost",
        "reduc10", "Necrosis", "Tumor", "Reduction", "LDHst", "Post.size",
    ]
    if set(expected).issubset(df.columns):
        df = df[expected].copy()
    elif df.shape[1] >= 11:
        df = df.iloc[:, :11].copy()
        df.columns = expected
    else:
        raise ValueError(f"n544.csv 列数不足 11 列：{list(df.columns)}")

    # 简单数学一致性核对（按 qmd 定义：sqpost ≈ sqrt(Post.size)，Pre.lnLDH ≈ ln(LDHst)）
    chk_sq = np.nanmedian(np.abs(df["sqpost"] ** 2 - df["Post.size"]))
    chk_ldh = np.nanmedian(np.abs(np.exp(df["Pre.lnLDH"]) - df["LDHst"]))
    print(
        f"[S18-format-deviation] 映射后列名={list(df.columns)}；"
        f"一致性自检：median|sqpost^2 - Post.size|={chk_sq:.3f}，"
        f"median|exp(Pre.lnLDH) - LDHst|={chk_ldh:.3f}"
    )
    return df


def _fit_score_to_prob(score, y, shrinkage=0.95):
    """按 18-presentation.qmd 的 make.score.matrix：用总分拟合斜率、乘收缩因子后重估截距。"""
    score = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=float)
    mult = sm.Logit(y, sm.add_constant(score)).fit(disp=0).params[1]
    shrunk_b = shrinkage * mult
    intercept = sm.GLM(
        y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=shrunk_b * score
    ).fit().params[0]
    return expit(intercept + shrunk_b * score)


def fig_format_deviation(df=None, path=N544_PATH):
    """18.3.3 节末：睾丸癌模型不同呈现形式的个体预测概率偏离对比（对应表 18.5）。"""
    if df is None:
        if not path.is_file():
            print(f"[S18-format-deviation] 跳过：未找到数据文件 {path}（需由本机持原书数据运行）")
            return False
        try:
            df = load_n544(path)
        except PermissionError:
            print(f"[S18-format-deviation] 跳过：无权限读取 {path}（需由本机持原书数据运行）")
            return False

    y = df["Necrosis"].astype(float).values
    X_full = np.column_stack([
        df["Teratoma"].astype(float).values,
        df["Pre.AFP"].astype(float).values,
        df["Pre.HCG"].astype(float).values,
        np.log(df["LDHst"].astype(float).values),
        np.sqrt(df["Post.size"].astype(float).values),
        df["Reduction"].astype(float).values,
    ])
    beta_pen = fit_penalized_logit(X_full, y, penalty=4.0)
    lp_pen = beta_pen[0] + X_full @ beta_pen[1:]
    p_exact = expit(lp_pen)
    c_exact = roc_auc_score(y, p_exact)

    # 1. 连续取整评分表（表 18.2 / 图 18.2）
    ldh_r = np.round(df["Pre.lnLDH"].astype(float).values * np.e / 2.5, 1)
    sqpost_r = np.round((df["sqpost"].astype(float).values - np.sqrt(10.0)) / (np.sqrt(10.0) - np.sqrt(40.0)), 1)
    reduc_5 = np.round(df["reduc10"].astype(float).values / 5.0, 1)
    sum_cont = df["Teratoma"].values + df["Pre.AFP"].values + df["Pre.HCG"].values + ldh_r + sqpost_r + reduc_5
    p_rounded = _fit_score_to_prob(sum_cont, y, shrinkage=0.95)

    # 2. 连续变量分类化评分表（表 18.5 第 3 行，18-presentation.qmd L386-394）
    pre_ldh = (df["Pre.lnLDH"].astype(float).values >= 0.0).astype(float)
    sqp = df["sqpost"].astype(float).values
    post2 = np.where(sqp < np.sqrt(20.0), 2.0, np.where(sqp < np.sqrt(50.0), 1.0, 0.0))
    red = df["Reduction"].astype(float).values
    reduc_r = np.where(red < 0.0, -1.0, np.where(red >= 50.0, 1.0, 0.0))
    sum_cat = df["Teratoma"].values + df["Pre.AFP"].values + df["Pre.HCG"].values + pre_ldh + post2 + reduc_r
    p_cat = _fit_score_to_prob(sum_cat, y, shrinkage=0.95)

    # 3. 简化二维表格（表 18.3 / 表 18.5 第 4 行）
    # 原书 18.2.5 节表 18.3：肿块增大、化疗后肿块 >= 50 mm 或有利特征 < 2 项统一划入切除区，
    # 其余按化疗后肿块分档（<=10, 11-20, 21-30, 31-49 mm）与 5 项有利特征总分（2-5）查表。
    score5_tab = (
        df["Teratoma"].values + df["Pre.AFP"].values + df["Pre.HCG"].values
        + (df["LDHst"].astype(float).values > 1.0).astype(float)
        + (red >= 70.0).astype(float)
    )
    post_mm = df["Post.size"].astype(float).values
    resect_zone = (red < 0.0) | (post_mm >= 50.0) | (score5_tab < 2.0)
    post_bin = np.where(
        post_mm <= 10.0, 0,
        np.where(post_mm <= 20.0, 1,
                 np.where(post_mm <= 30.0, 2, 3))
    )
    # 切除区外按 4 档肿块大小 + score5 拟合表格概率，切除区内统一取该区平均预测概率
    p_table = np.zeros(len(y), dtype=float)
    p_table[resect_zone] = y[resect_zone].mean()
    keep = ~resect_zone
    dum_k = pd.get_dummies(pd.Categorical(post_bin[keep], categories=[0, 1, 2, 3]), drop_first=True, dtype=float)
    X_tab = np.column_stack([np.ones(keep.sum()), dum_k.values, score5_tab[keep]])
    m_tab = sm.Logit(y[keep], X_tab).fit(disp=0)
    p_table[keep] = expit(X_tab @ m_tab.params)

    print(
        f"[S18-format-deviation] n={len(y)}（良性坏死 {int(y.sum())}，{y.mean():.1%}）；"
        f"惩罚模型(lambda=4) 系数=" + ", ".join(f"{b:.3f}" for b in beta_pen) + f"；精确模型 c={c_exact:.3f}"
    )

    panels = [
        ("连续取整评分表（表 18.2）", p_rounded, sp.FOCAL),
        ("分类化评分表", p_cat, sp.GREEN),
        ("简化二维表格（表 18.3）", p_table, sp.CONTRAST),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), sharex=True, sharey=True)
    grid_p = np.linspace(0.0, 100.0, 100)
    stats_msgs = []

    for ax, (title, p_alt, col) in zip(axes, panels):
        c_val = roc_auc_score(y, p_alt)
        abs_diff = 100.0 * np.abs(p_alt - p_exact)
        mae = abs_diff.mean()
        max_err = abs_diff.max()
        gt10 = np.mean(abs_diff > 10.0)
        stats_msgs.append(f"{title}: c={c_val:.3f}, MAE={mae:.1f}pp, Max={max_err:.1f}pp, >10pp占比={gt10:.1%}")

        ax.fill_between(grid_p, np.clip(grid_p - 10, 0, 100), np.clip(grid_p + 10, 0, 100),
                        color=sp.GRID, alpha=0.65, zorder=1)
        ax.plot([0, 100], [0, 100], color=sp.INK2, ls="--", lw=0.9, zorder=2)
        ax.scatter(100.0 * p_exact, 100.0 * p_alt, s=8, color=col, alpha=0.55, edgecolors="none", zorder=3)
        ax.text(
            4, 96,
            f"c = {c_val:.3f}\n平均偏离 {mae:.1f} 百分点\n最大偏离 {max_err:.1f} 百分点\n偏离 >10 百分点：{gt10:.0%}",
            ha="left", va="top", fontsize=6.4, color=sp.INK,
            bbox=dict(fc="white", ec=sp.GRID, pad=2.2, alpha=0.92),
            zorder=4,
        )
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(title, loc="left", fontsize=8.0)
        ax.set_xlabel("精确惩罚模型预测概率（%）", fontsize=7.5)

    axes[0].set_ylabel("简化形式预测概率（%）", fontsize=7.5)
    print("[S18-format-deviation] " + " | ".join(stats_msgs))
    fig.tight_layout()
    sp.save(fig, OUT / "S18-format-deviation")
    return True


def fig_metamodel_tree(seed=1805, reps=120):
    """18.4.4 节末：直接对 0/1 结局拟合分类树 vs 先拟合惩罚回归再构建元模型树。"""
    rng = np.random.default_rng(seed)
    beta_true = np.array([0.90, 0.75, 0.60, 0.45, 0.15, 0.0])
    intercept_true = -0.60
    p_dim = len(beta_true)

    # 独立大测试集，用于准确衡量真实总体区分度与个体预测波动
    n_test = 10000
    X_te = rng.normal(0.0, 1.0, (n_test, p_dim))
    p_te_true = expit(intercept_true + X_te @ beta_true)
    y_te = rng.binomial(1, p_te_true)

    sample_sizes = [200, 350, 600, 1000]
    auc_records = {n_tr: {"reg": [], "meta": [], "direct": []} for n_tr in sample_sizes}

    # 在 n = 350 时额外保存所有重复的个体测试预测，用于评估个体预测不稳定性
    focus_n = 350
    sub_n = 2000
    P_reg = np.zeros((reps, sub_n))
    P_meta = np.zeros((reps, sub_n))
    P_dir = np.zeros((reps, sub_n))
    brier_focus = {"reg": [], "meta": [], "direct": []}

    for n_tr in sample_sizes:
        for r in range(reps):
            X_tr = rng.normal(0.0, 1.0, (n_tr, p_dim))
            y_tr = rng.binomial(1, expit(intercept_true + X_tr @ beta_true))

            lr = LogisticRegression(C=0.5, max_iter=500).fit(X_tr, y_tr)
            p_tr_lr = lr.predict_proba(X_tr)[:, 1]
            p_te_lr = lr.predict_proba(X_te)[:, 1]

            dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=r).fit(X_tr, y_tr)
            p_te_dt = dt.predict_proba(X_te)[:, 1]

            mt = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=r).fit(X_tr, p_tr_lr)
            p_te_mt = mt.predict(X_te)

            auc_records[n_tr]["reg"].append(roc_auc_score(y_te, p_te_lr))
            auc_records[n_tr]["meta"].append(roc_auc_score(y_te, p_te_mt))
            auc_records[n_tr]["direct"].append(roc_auc_score(y_te, p_te_dt))

            if n_tr == focus_n:
                P_reg[r] = p_te_lr[:sub_n]
                P_meta[r] = p_te_mt[:sub_n]
                P_dir[r] = p_te_dt[:sub_n]
                brier_focus["reg"].append(brier_score_loss(y_te, p_te_lr))
                brier_focus["meta"].append(brier_score_loss(y_te, p_te_mt))
                brier_focus["direct"].append(brier_score_loss(y_te, p_te_dt))

    # 右面板：按真实风险的十分位分组，计算每组个体预测标准差的均值（百分点）
    p_sub = p_te_true[:sub_n]
    sd_reg = 100.0 * P_reg.std(axis=0, ddof=1)
    sd_meta = 100.0 * P_meta.std(axis=0, ddof=1)
    sd_dir = 100.0 * P_dir.std(axis=0, ddof=1)
    q_bins = pd.qcut(p_sub, 10, duplicates="drop")
    gdf = pd.DataFrame({
        "p": 100.0 * p_sub, "reg": sd_reg, "meta": sd_meta, "direct": sd_dir, "q": q_bins,
    }).groupby("q", observed=True).mean()

    print(
        f"[S18-metamodel-tree] 测试集事件率 {y_te.mean():.1%}；"
        f"n=200 中位 c：回归 {np.median(auc_records[200]['reg']):.3f}，元模型树 {np.median(auc_records[200]['meta']):.3f}，直接树 {np.median(auc_records[200]['direct']):.3f}；"
        f"n=350 中位 c：回归 {np.median(auc_records[350]['reg']):.3f}，元模型树 {np.median(auc_records[350]['meta']):.3f}，直接树 {np.median(auc_records[350]['direct']):.3f}；"
        f"n=350 平均 Brier：回归 {np.mean(brier_focus['reg']):.3f}，元模型树 {np.mean(brier_focus['meta']):.3f}，直接树 {np.mean(brier_focus['direct']):.3f}；"
        f"n=350 个体预测平均 SD：回归 {sd_reg.mean():.1f}pp，元模型树 {sd_meta.mean():.1f}pp，直接树 {sd_dir.mean():.1f}pp"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.95))

    # 左面板：不同开发样本量下的测试集 c 统计量（中位数 + IQR）
    ax = axes[0]
    xpos = np.arange(len(sample_sizes))
    series = [
        ("reg", "基础惩罚回归模型", sp.GREEN, -0.18, "^"),
        ("meta", "元模型树（拟合回归预测值）", sp.FOCAL, 0.0, "o"),
        ("direct", "直接分类树（拟合 0/1 结局）", sp.CONTRAST, 0.18, "s"),
    ]
    for key, lab, col, off, mk in series:
        meds, lo_err, hi_err = [], [], []
        for n_tr in sample_sizes:
            arr = np.array(auc_records[n_tr][key])
            q25, q50, q75 = np.quantile(arr, [0.25, 0.50, 0.75])
            meds.append(q50)
            lo_err.append(q50 - q25)
            hi_err.append(q75 - q50)
        ax.errorbar(
            xpos + off, meds, yerr=[lo_err, hi_err],
            fmt=mk + "-", color=col, ms=4.0, lw=1.2, capsize=2.5, label=lab,
        )
    ax.set_xticks(xpos, [str(n_tr) for n_tr in sample_sizes])
    ax.set_xlabel("开发样本量 n")
    ax.set_ylabel("测试集 c 统计量")
    ax.set_ylim(0.66, 0.835)
    ax.set_title("区分度：元模型树优于直接树，但仍低于回归", loc="left")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.57), fontsize=6.6)

    # 右面板：n = 350 时不同真实风险水平上的个体预测不稳定性（跨 120 次重复的 SD）
    ax = axes[1]
    ax.plot(gdf["p"], gdf["direct"], "-s", ms=3.5, color=sp.CONTRAST, lw=1.5, label="直接分类树")
    ax.plot(gdf["p"], gdf["meta"], "-o", ms=3.5, color=sp.FOCAL, lw=1.5, label="元模型树")
    ax.plot(gdf["p"], gdf["reg"], "-^", ms=3.5, color=sp.GREEN, lw=1.5, label="基础惩罚回归")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 26.5)
    ax.set_xlabel("测试患者的真实结局概率（%）")
    ax.set_ylabel("跨 120 次建模的预测概率 SD（百分点）")
    ax.set_title(f"个体预测波动（n = {focus_n}）：元模型树显著更稳", loc="left")
    ax.legend(loc="upper center", ncol=3, columnspacing=0.9, handlelength=1.6, fontsize=6.6)

    fig.tight_layout()
    sp.save(fig, OUT / "S18-metamodel-tree")


if __name__ == "__main__":
    fig_ci_pi_bias()
    fig_se_covariate()
    fig_format_deviation()
    fig_metamodel_tree()
