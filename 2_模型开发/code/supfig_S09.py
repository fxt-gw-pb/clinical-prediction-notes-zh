"""S09 第 9 章补充图（9.1-9.6 节）。
在卷目录（2_模型开发/）下运行：
    python3 code/supfig_S09.py
或指定输出目录：
    SUPFIG_OUT=/path/to/out python3 /path/to/supfig_S09.py
图中引用的数字在运行时打印，图注以打印结果为准。

S09-refcat     极小样本参照类别对哑变量估计精度与个体预测概率的影响（模拟；9.1.1 节）
S09-cutpoint   搜索最优切点导致的一类错误率膨胀与检验统计量偏移（模拟；9.2.1 节）
S09-fp         分数多项式的典型曲线形态及尾值与原点平移敏感性（模拟；9.3.2 节）
S09-rcs-tails  限制性立方样条与无尾部约束模型在数据两端的拟合稳定性对比（模拟；9.3.3 节）
S09-scale      GUSTO-I 年龄与 30 天死亡率在 logit 与概率尺度上的表现及 IQR 标尺（原书数据；9.5 节）
"""
import os
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import chi2

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)
GUSTO_CANDIDATES = [
    Path("../src/supp/data/gusto1.csv"),
    Path("../src/supp/data/gusto_age_STE.csv"),
]


def rcs_knots(x, k=5):
    """Harrell 默认分位数结点位置（与 rms::rcs 一致）。"""
    q_map = {
        3: [0.10, 0.50, 0.90],
        4: [0.05, 0.35, 0.65, 0.95],
        5: [0.05, 0.275, 0.50, 0.725, 0.95],
    }
    return np.quantile(x, q_map[k])


def rcs_basis(x, knots):
    """限制性立方样条基函数（k 结点返回 k-1 列，与 Hmisc::rcspline.eval norm=2 一致）。"""
    x = np.asarray(x, dtype=float)
    t = np.asarray(knots, dtype=float)
    k = len(t)
    scale = (t[-1] - t[0]) ** 2
    cols = [x]
    denom = t[-1] - t[-2]
    for j in range(k - 2):
        term1 = np.maximum(x - t[j], 0.0) ** 3
        term2 = np.maximum(x - t[-2], 0.0) ** 3 * (t[-1] - t[j]) / denom
        term3 = np.maximum(x - t[-1], 0.0) ** 3 * (t[-2] - t[j]) / denom
        cols.append((term1 - term2 + term3) / scale)
    return np.column_stack(cols)


def unconstrained_cs_basis(x, inner_knots, mean_x, sd_x):
    """相同内结点的无尾部线性约束三次样条（3 内结点 -> 6 列）。"""
    u = (np.asarray(x, dtype=float) - mean_x) / sd_x
    uk = (np.asarray(inner_knots, dtype=float) - mean_x) / sd_x
    cols = [u, u ** 2, u ** 3]
    for t in uk:
        cols.append(np.maximum(u - t, 0.0) ** 3)
    return np.column_stack(cols)


def poly4_basis(x, mean_x, sd_x):
    """标准化四次多项式基（4 列，与 5 结点 RCS 同为 4 df）。"""
    u = (np.asarray(x, dtype=float) - mean_x) / sd_x
    return np.column_stack([u, u ** 2, u ** 3, u ** 4])


def fp_term(z, p):
    return np.log(z) if p == 0 else np.power(z, p)


def fit_best_fp2(x, y, scale=10.0):
    """在标准幂次集合 {-2,-1,-0.5,0,0.5,1,2,3} 的 36 组 FP2 中选最大似然模型。"""
    powers = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0)
    z = np.asarray(x, dtype=float) / scale
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, p1 in enumerate(powers):
            for j in range(i, len(powers)):
                p2 = powers[j]
                f1 = fp_term(z, p1)
                f2 = f1 * np.log(z) if p1 == p2 else fp_term(z, p2)
                X = sm.add_constant(np.column_stack([f1, f2]), has_constant="add")
                try:
                    res = sm.Logit(y, X).fit(disp=0, maxiter=80)
                except Exception:  # noqa: BLE001
                    continue
                if not np.all(np.isfinite(res.params)) or not np.isfinite(res.llf):
                    continue
                if best is None or res.llf > best["llf"]:
                    best = {"p1": p1, "p2": p2, "res": res, "llf": res.llf, "scale": scale}
    return best


def predict_fp2(fp_fit, x_grid):
    z = np.asarray(x_grid, dtype=float) / fp_fit["scale"]
    p1, p2 = fp_fit["p1"], fp_fit["p2"]
    f1 = fp_term(z, p1)
    f2 = f1 * np.log(z) if p1 == p2 else fp_term(z, p2)
    X = sm.add_constant(np.column_stack([f1, f2]), has_constant="add")
    return X @ fp_fit["res"].params


def fmt_fp_pair(p1, p2):
    def _p(v):
        return f"{int(v)}" if float(v).is_integer() else f"{v:g}"
    return f"({_p(p1)}, {_p(p2)})"


def fig_refcat(seed=901):
    """S09-refcat: 极小样本参照类别对哑变量估计精度与个体预测概率的影响。"""
    rng = np.random.default_rng(seed)
    n = 600
    probs = [0.50, 0.28, 0.19, 0.03]
    cats = ["A", "B", "C", "D"]
    g = rng.choice(cats, size=n, p=probs)
    z = rng.normal(0.0, 1.0, size=n)
    beta_true = {"A": 0.0, "B": 0.65, "C": 1.25, "D": 0.70}
    eta = -2.2 + np.array([beta_true[c] for c in g]) + 0.65 * z
    y = rng.binomial(1, expit(eta))

    counts = {c: int(np.sum(g == c)) for c in cats}
    events = {c: int(np.sum(y[g == c])) for c in cats}

    def _fit_with_ref(ref):
        others = [c for c in cats if c != ref]
        cols = {f"{c} vs {ref}": (g == c).astype(float) for c in others}
        cols["Z"] = z
        X = sm.add_constant(pd.DataFrame(cols), has_constant="add")
        m = sm.Logit(y, X).fit(disp=0)
        return m, others

    m_A, others_A = _fit_with_ref("A")
    m_D, others_D = _fit_with_ref("D")
    m_null = sm.Logit(y, sm.add_constant(pd.DataFrame({"Z": z}), has_constant="add")).fit(disp=0)
    lr_A = 2.0 * (m_A.llf - m_null.llf)
    lr_p = chi2.sf(lr_A, df=3)

    p_A = m_A.predict()
    p_D = m_D.predict()
    max_diff = float(np.max(np.abs(p_A - p_D)))

    ci_A = m_A.conf_int()
    ci_D = m_D.conf_int()

    print(
        f"[S09-refcat] n={n}，总事件 {int(y.sum())}；各类人数(事件) "
        f"A:{counts['A']}({events['A']}), B:{counts['B']}({events['B']}), "
        f"C:{counts['C']}({events['C']}), D:{counts['D']}({events['D']})；"
        f"因子整体 LR chi2={lr_A:.2f} (3 df, p={lr_p:.1e})；"
        f"以 A 为参照: B vs A b={m_A.params['B vs A']:.2f} (SE={m_A.bse['B vs A']:.2f}, p={m_A.pvalues['B vs A']:.4f}), "
        f"C vs A b={m_A.params['C vs A']:.2f} (SE={m_A.bse['C vs A']:.2f}, p={m_A.pvalues['C vs A']:.1e}), "
        f"D vs A b={m_A.params['D vs A']:.2f} (SE={m_A.bse['D vs A']:.2f}, p={m_A.pvalues['D vs A']:.2f})；"
        f"以 D 为参照: A vs D p={m_D.pvalues['A vs D']:.2f} (SE={m_D.bse['A vs D']:.2f}), "
        f"B vs D p={m_D.pvalues['B vs D']:.2f} (SE={m_D.bse['B vs D']:.2f}), "
        f"C vs D p={m_D.pvalues['C vs D']:.2f} (SE={m_D.bse['C vs D']:.2f})；"
        f"个体预测概率最大绝对差 {max_diff:.1e}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.1), gridspec_kw={"width_ratios": [1.32, 1.0]})

    ax = axes[0]
    y_pos_A = [5.2, 4.2, 3.2]
    y_pos_D = [1.8, 0.8, -0.2]
    labels_A = [f"{c} 相对 A" for c in others_A]
    labels_D = [f"{c} 相对 D" for c in others_D]

    def _fmt_p(pv):
        return "$P$ < 0.001" if pv < 0.001 else f"$P$ = {pv:.2f}"

    for yp, c in zip(y_pos_A, others_A):
        key = f"{c} vs A"
        est = m_A.params[key]
        lo, hi = ci_A.loc[key, 0], ci_A.loc[key, 1]
        ax.errorbar(est, yp, xerr=[[est - lo], [hi - est]], fmt="o", ms=4.2,
                    color=sp.FOCAL, capsize=2.5, lw=1.4)
        ax.text(2.90, yp, _fmt_p(m_A.pvalues[key]), va="center", ha="left",
                fontsize=7.0, color=sp.FOCAL)

    for yp, c in zip(y_pos_D, others_D):
        key = f"{c} vs D"
        est = m_D.params[key]
        lo, hi = ci_D.loc[key, 0], ci_D.loc[key, 1]
        ax.errorbar(est, yp, xerr=[[est - lo], [hi - est]], fmt="s", ms=4.0,
                    color=sp.CONTRAST, capsize=2.5, lw=1.4)
        ax.text(2.90, yp, _fmt_p(m_D.pvalues[key]), va="center", ha="left",
                fontsize=7.0, color=sp.CONTRAST)

    ax.axvline(0.0, color=sp.INK2, ls="--", lw=0.8)
    ax.axhline(2.5, color=sp.LIGHT, ls=":", lw=0.9)
    ax.text(-2.75, 5.75, f"以最大类 A（n = {counts['A']}）为参照", color=sp.FOCAL,
            fontsize=7.3, fontweight="bold", va="bottom", ha="left")
    ax.text(-2.75, 2.15, f"以极小类 D（n = {counts['D']}）为参照", color=sp.CONTRAST,
            fontsize=7.3, fontweight="bold", va="bottom", ha="left")
    ax.set_yticks(y_pos_A + y_pos_D, labels_A + labels_D)
    ax.set_xlim(-2.9, 4.35)
    ax.set_ylim(-0.9, 6.45)
    ax.set_xlabel("哑变量回归系数（对数比值比及 95% CI）")
    ax.set_title("单个哑变量的估计与显著性改变", loc="left")
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    lim = max(float(p_A.max()), float(p_D.max())) * 1.08
    ax.plot([0, lim], [0, lim], color=sp.INK2, ls="--", lw=0.9, zorder=1)
    ax.scatter(p_A, p_D, s=11, color=sp.FOCAL, alpha=0.55, edgecolors="none", zorder=2)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("以大类 A 为参照的预测概率")
    ax.set_ylabel("以极小类 D 为参照的预测概率")
    ax.set_title("个体预测概率完全不变", loc="left")
    ax.text(
        0.04, 0.96,
        f"两编码下完全相同：\n整体 LR 卡方 = {lr_A:.2f}\n（3 df，$P$ < 0.001）\n预测最大差 < 1e-12",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.8, color=sp.INK,
        bbox=dict(fc="white", ec=sp.LIGHT, lw=0.6, pad=3.2),
    )

    fig.tight_layout()
    sp.save(fig, OUT / "S09-refcat")


def _logit_lr_1d_batch(x_mat, y_mat, n_iter=7):
    """对 R 次独立模拟的一维 logistic 回归 Y ~ 1 + X 精确批量计算 1 df 似然比卡方。"""
    R, n = x_mat.shape
    p0 = y_mat.mean(axis=1)
    ll0 = n * (p0 * np.log(p0) + (1.0 - p0) * np.log(1.0 - p0))

    b0 = np.log(p0 / (1.0 - p0))
    b1 = np.zeros(R)
    for _ in range(n_iter):
        eta = b0[:, None] + b1[:, None] * x_mat
        p = expit(eta)
        w = np.maximum(p * (1.0 - p), 1e-12)
        r = y_mat - p
        g0 = r.sum(axis=1)
        g1 = (r * x_mat).sum(axis=1)
        h00 = w.sum(axis=1)
        h01 = (w * x_mat).sum(axis=1)
        h11 = (w * x_mat * x_mat).sum(axis=1)
        det = h00 * h11 - h01 * h01
        b0 += (h11 * g0 - h01 * g1) / det
        b1 += (-h01 * g0 + h00 * g1) / det
    eta = b0[:, None] + b1[:, None] * x_mat
    p = np.clip(expit(eta), 1e-15, 1.0 - 1e-15)
    ll1 = (y_mat * np.log(p) + (1.0 - y_mat) * np.log(1.0 - p)).sum(axis=1)
    return 2.0 * (ll1 - ll0)


def _g2_2x2(a, b, c, d):
    """2x2 表精确似然比 G^2（等价于单二分类变量 logistic 回归 LR chi2）。"""
    n = a + b + c + d
    r1 = a + b
    r2 = c + d
    c1 = a + c
    c2 = b + d
    out = np.zeros_like(a, dtype=float)
    for obs, exp in (
        (a, r1 * c1 / n),
        (b, r1 * c2 / n),
        (c, r2 * c1 / n),
        (d, r2 * c2 / n),
    ):
        mask = obs > 0
        out[mask] += 2.0 * obs[mask] * np.log(obs[mask] / exp[mask])
    return out


def fig_cutpoint(seed=902, reps=2000, n=300):
    """S09-cutpoint: 搜索最优切点导致的一类错误率膨胀与检验统计量偏移。"""
    rng = np.random.default_rng(seed)
    x_mat = rng.normal(0.0, 1.0, size=(reps, n))
    y_mat = rng.binomial(1, 0.30, size=(reps, n)).astype(float)

    lr_lin = _logit_lr_1d_batch(x_mat, y_mat)
    m_chk = sm.Logit(y_mat[0], sm.add_constant(x_mat[0])).fit(disp=0)
    assert abs(lr_lin[0] - m_chk.llr) < 1e-8

    order = np.argsort(x_mat, axis=1)
    y_ord = np.take_along_axis(y_mat, order, axis=1)
    cum_y = np.cumsum(y_ord, axis=1)
    tot_y = cum_y[:, -1:]

    k_med = n // 2
    a_m = cum_y[:, k_med - 1]
    b_m = k_med - a_m
    c_m = tot_y[:, 0] - a_m
    d_m = (n - k_med) - c_m
    lr_med = _g2_2x2(a_m, b_m, c_m, d_m)

    k_lo, k_hi = int(round(0.10 * n)), int(round(0.90 * n))
    ks = np.arange(k_lo, k_hi + 1)[None, :]
    a_all = cum_y[:, k_lo - 1:k_hi]
    b_all = ks - a_all
    c_all = tot_y - a_all
    d_all = (n - ks) - c_all
    g2_all = _g2_2x2(a_all, b_all, c_all, d_all)
    best_idx = np.argmax(g2_all, axis=1)
    lr_opt = g2_all[np.arange(reps), best_idx]

    rows = np.arange(reps)
    ba = a_all[rows, best_idx]
    bb = b_all[rows, best_idx]
    bc = c_all[rows, best_idx]
    bd = d_all[rows, best_idx]
    or_opt = ((bc + 0.5) * (bb + 0.5)) / ((ba + 0.5) * (bd + 0.5))
    or_mag = np.maximum(or_opt, 1.0 / or_opt)

    c05 = chi2.ppf(0.95, df=1)
    c01 = chi2.ppf(0.99, df=1)
    fp05 = [float(np.mean(v > c05)) for v in (lr_lin, lr_med, lr_opt)]
    fp01 = [float(np.mean(v > c01)) for v in (lr_lin, lr_med, lr_opt)]
    med_or_sig = float(np.median(or_mag[lr_opt > c05]))

    print(
        f"[S09-cutpoint] 零效应模拟 n={n}, 重复 {reps} 次：LR chi2 中位数 连续线性 {np.median(lr_lin):.2f}, "
        f"固定中位数 {np.median(lr_med):.2f}, 搜索最优切点 {np.median(lr_opt):.2f}；"
        f"名义 p<0.05 实际一类错误率 连续线性 {fp05[0]:.1%}, 固定中位数 {fp05[1]:.1%}, 搜索最优切点 {fp05[2]:.1%}；"
        f"名义 p<0.01 实际一类错误率 连续线性 {fp01[0]:.1%}, 固定中位数 {fp01[1]:.1%}, 搜索最优切点 {fp01[2]:.1%}；"
        f"最优切点伪显著样本中位 OR 幅度 {med_or_sig:.2f}（真实 OR=1）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.95), gridspec_kw={"width_ratios": [1.22, 1.0]})

    ax = axes[0]
    bins = np.linspace(0.0, 12.5, 32)
    ax.hist(lr_lin, bins=bins, density=True, histtype="step",
            color=sp.FOCAL, lw=1.6, label="连续线性编码")
    ax.hist(lr_med, bins=bins, density=True, histtype="step",
            color=sp.GREEN, lw=1.4, ls="--", label="固定中位数切点")
    ax.hist(lr_opt, bins=bins, density=True,
            color=sp.CONTRAST, alpha=0.32, edgecolor=sp.CONTRAST, lw=0.9,
            label="搜索最优切点（P10-P90）")
    xs = np.linspace(0.08, 12.5, 300)
    ax.plot(xs, chi2.pdf(xs, df=1), color=sp.INK2, ls=":", lw=1.2, label="理论卡方分布（1 df）")
    ax.axvline(c05, color=sp.INK, ls="--", lw=0.85)
    ax.text(c05 + 0.25, 0.45, "$P$ = 0.05 临界值\n（3.84）", va="top", ha="left",
            fontsize=6.9, color=sp.INK)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 0.85)
    ax.set_xlabel("1 自由度似然比卡方统计量")
    ax.set_ylabel("密度")
    ax.legend(loc="upper right", fontsize=6.7)
    ax.set_title("无真实效应时检验统计量分布右移", loc="left")

    ax = axes[1]
    x_pos = np.arange(3)
    w = 0.34
    bars1 = ax.bar(x_pos - w / 2, [100 * v for v in fp05], width=w, color=sp.CONTRAST,
                   label="名义 $\\alpha$ = 0.05")
    bars2 = ax.bar(x_pos + w / 2, [100 * v for v in fp01], width=w, color=sp.FOCAL,
                   label="名义 $\\alpha$ = 0.01")
    ax.axhline(5.0, color=sp.CONTRAST, ls="--", lw=0.8, alpha=0.8)
    ax.axhline(1.0, color=sp.FOCAL, ls=":", lw=0.8, alpha=0.8)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%",
                ha="center", va="bottom", fontsize=6.7, color=sp.INK)
    ax.set_xticks(x_pos, ["连续线性", "固定中位数", "搜索最优切点"])
    ax.set_ylim(0, max(fp05) * 100 + 11)
    ax.set_ylabel("实际假阳性率（%）")
    ax.legend(loc="upper left", fontsize=6.9)
    ax.set_title("一类错误率大幅膨胀", loc="left")
    ax.grid(axis="x", visible=False)

    fig.tight_layout()
    sp.save(fig, OUT / "S09-cutpoint")


def fig_fp(seed=903):
    """S09-fp: 分数多项式的典型曲线形态及尾值与原点平移敏感性。"""
    rng_mc = np.random.default_rng(seed)
    n_mc = 30
    shift_c = 10.0

    records = []
    samples = []
    for _ in range(n_mc):
        x_m = rng_mc.lognormal(mean=1.30, sigma=0.55, size=594)
        x_e = rng_mc.uniform(28.0, 45.0, size=6)
        x_raw = np.concatenate([x_m, x_e])
        eta_true = -2.2 + 0.90 * np.log(x_raw)
        y = rng_mc.binomial(1, expit(eta_true))

        lo, hi = np.quantile(x_raw, [0.01, 0.99])
        x_win = np.clip(x_raw, lo, hi)
        xg = np.linspace(np.quantile(x_raw, 0.005), hi, 220)
        eta_g_true = -2.2 + 0.90 * np.log(xg)

        fp_raw = fit_best_fp2(x_raw, y)
        fp_win = fit_best_fp2(x_win, y)
        fp_shf = fit_best_fp2(x_win + shift_c, y)

        k_raw = rcs_knots(x_raw, 5)
        k_win = rcs_knots(x_win, 5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m_rcs_raw = sm.Logit(y, sm.add_constant(rcs_basis(x_raw, k_raw), has_constant="add")).fit(disp=0, maxiter=100)
            m_rcs_win = sm.Logit(y, sm.add_constant(rcs_basis(x_win, k_win), has_constant="add")).fit(disp=0, maxiter=100)

        p_fp_raw = predict_fp2(fp_raw, xg)
        p_fp_win = predict_fp2(fp_win, xg)
        p_fp_shf = predict_fp2(fp_shf, xg + shift_c)
        p_rcs_raw = sm.add_constant(rcs_basis(xg, k_raw), has_constant="add") @ m_rcs_raw.params
        p_rcs_win = sm.add_constant(rcs_basis(xg, k_win), has_constant="add") @ m_rcs_win.params

        rmse_fp_win = float(np.sqrt(np.mean((p_fp_raw - p_fp_win) ** 2)))
        rmse_rcs_win = float(np.sqrt(np.mean((p_rcs_raw - p_rcs_win) ** 2)))
        max_fp_win = float(np.max(np.abs(p_fp_raw - p_fp_win)))
        max_rcs_win = float(np.max(np.abs(p_rcs_raw - p_rcs_win)))
        max_fp_shf = float(np.max(np.abs(p_fp_shf - p_fp_win)))
        records.append((rmse_fp_win, rmse_rcs_win, max_fp_win, max_rcs_win, max_fp_shf))
        samples.append((x_raw, lo, hi, xg, eta_g_true, fp_raw, fp_win, fp_shf, p_fp_raw, p_fp_win, p_fp_shf))

    rec_df = pd.DataFrame(records, columns=["rmse_fp", "rmse_rcs", "max_fp", "max_rcs", "max_shf"])
    med_rmse_fp = float(rec_df["rmse_fp"].median())
    med_rmse_rcs = float(rec_df["rmse_rcs"].median())
    med_max_fp = float(rec_df["max_fp"].median())
    med_max_rcs = float(rec_df["max_rcs"].median())
    med_max_shf = float(rec_df["max_shf"].median())

    # 选同时接近缩尾变动中位数和原点平移变动中位数的典型样本
    score = ((rec_df["max_fp"] - med_max_fp) / max(med_max_fp, 1e-6)) ** 2 + (
        (rec_df["max_shf"] - med_max_shf) / max(med_max_shf, 1e-6)
    ) ** 2
    idx = int(score.idxmin())
    x_raw, lo, hi, xg, eta_g_true, fp_raw, fp_win, fp_shf, p_fp_raw, p_fp_win, p_fp_shf = samples[idx]

    print(
        f"[S09-fp] {n_mc} 次模拟（n=600，右偏对数正态 + 1% 右尾极端值）在 [P0.5, P99] 区间："
        f"未缩尾与缩尾后拟合曲线 RMSE 中位数 FP2={med_rmse_fp:.2f} vs 5 结点 RCS={med_rmse_rcs:.2f}；"
        f"最大绝对差中位数 FP2={med_max_fp:.2f} vs RCS={med_max_rcs:.2f}；"
        f"原点平移 x+10 后最大绝对差中位数 FP2={med_max_shf:.2f}（RCS 严格为 0.00）；"
        f"典型样本（缩尾区间 [{lo:.1f}, {hi:.1f}]）：未缩尾 FP2 {fmt_fp_pair(fp_raw['p1'], fp_raw['p2'])}，"
        f"缩尾后 FP2 {fmt_fp_pair(fp_win['p1'], fp_win['p2'])}（最大差 {rec_df.loc[idx, 'max_fp']:.2f}），"
        f"平移 x+10 后 FP2 {fmt_fp_pair(fp_shf['p1'], fp_shf['p2'])}（与缩尾后最大差 {rec_df.loc[idx, 'max_shf']:.2f}）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # 左面板：4 种典型 FP1 / FP2 曲线形态
    ax = axes[0]
    xg_l = np.linspace(0.5, 10.0, 300)
    curves = [
        ("FP1：p = 0（对数趋缓）", np.log(xg_l), sp.FOCAL, "-"),
        ("FP1：p = -1（倒数饱和）", -1.0 / xg_l, sp.GREEN, "--"),
        ("FP2：p = (0.5, 1)（单峰）", 2.4 * np.sqrt(xg_l) - 0.68 * xg_l, sp.CONTRAST, "-"),
        ("FP2：p = (0, 0)（重根 U 形）", -1.6 * np.log(xg_l) + 0.85 * (np.log(xg_l) ** 2), sp.PURPLE, "-."),
    ]
    for lab, yv, colr, ls in curves:
        yn = (yv - yv.min()) / (yv.max() - yv.min())
        ax.plot(xg_l, yn, color=colr, ls=ls, lw=1.6, label=lab)
    ax.set_xlim(0.5, 10.0)
    ax.set_ylim(-0.08, 1.38)
    ax.set_xlabel("连续预测因子 x（正值）")
    ax.set_ylabel("标准化函数值（仅示形态）")
    ax.legend(loc="upper right", fontsize=6.5)
    ax.set_title("少数幂次组合可刻画多种光滑形态", loc="left")

    # 右面板：FP2 对极端尾值与坐标原点平移的敏感性
    ax = axes[1]
    ax.plot(xg, eta_g_true, color=sp.INK, ls=":", lw=1.3, label="真实对数比值曲线")
    ax.plot(xg, p_fp_raw, color=sp.CONTRAST, ls="-", lw=1.7,
            label=f"FP2 未缩尾 {fmt_fp_pair(fp_raw['p1'], fp_raw['p2'])}")
    ax.plot(xg, p_fp_win, color=sp.FOCAL, ls="-", lw=1.6,
            label=f"FP2 缩尾后 {fmt_fp_pair(fp_win['p1'], fp_win['p2'])}")
    ax.plot(xg, p_fp_shf, color=sp.GREEN, ls="--", lw=1.5,
            label=f"FP2 缩尾且原点平移 x+10 {fmt_fp_pair(fp_shf['p1'], fp_shf['p2'])}")

    y_all = np.concatenate([eta_g_true, p_fp_raw, p_fp_win, p_fp_shf])
    ymin = max(-4.2, float(np.quantile(y_all, 0.01)) - 0.55)
    ymax = min(2.6, float(np.quantile(y_all, 0.99)) + 0.95)
    x_in = x_raw[(x_raw >= xg[0]) & (x_raw <= xg[-1])]
    ax.plot(x_in, np.full_like(x_in, ymin + 0.12), "|", color=sp.CONTEXT, ms=3.2, alpha=0.35)
    ax.set_xlim(xg[0] - 0.2, xg[-1] + 0.3)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("预测因子取值 x（展示 P0.5 至 P99 区间）")
    ax.set_ylabel("拟合的对数比值（logit）")
    ax.legend(loc="lower right", fontsize=6.3, bbox_to_anchor=(0.99, 0.05))
    ax.set_title("FP2 对尾部极端值与原点平移敏感", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S09-fp")


def _fit_curve_ci(X_train, y_train, X_grid):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sm.Logit(y_train, sm.add_constant(X_train, has_constant="add")).fit(disp=0, maxiter=100)
    Xg = sm.add_constant(X_grid, has_constant="add")
    eta = Xg @ m.params
    cov = np.asarray(m.cov_params())
    se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Xg, cov, Xg), 0.0))
    return m, eta, eta - 1.96 * se, eta + 1.96 * se


def fig_rcs_tails(seed=904):
    """S09-rcs-tails: 限制性立方样条与无尾部约束模型在数据两端的拟合稳定性对比。"""
    rng = np.random.default_rng(seed)
    n = 400
    n_mc = 50
    records = []
    samples = []

    for _ in range(n_mc):
        x = rng.normal(60.0, 12.0, size=n)
        eta_true = -1.70 + 0.060 * (x - 60.0) + 0.0012 * (x - 60.0) ** 2
        y = rng.binomial(1, expit(eta_true))
        knots5 = rcs_knots(x, k=5)
        inner3 = knots5[1:4]
        mx, sx = float(x.mean()), float(x.std())
        q_lo, q_hi = np.quantile(x, [0.005, 0.995])
        xg = np.linspace(q_lo, q_hi, 260)
        eta_g = -1.70 + 0.060 * (xg - 60.0) + 0.0012 * (xg - 60.0) ** 2
        tail = (xg < knots5[0]) | (xg > knots5[-1])
        try:
            _, r_e, r_lo, r_hi = _fit_curve_ci(rcs_basis(x, knots5), y, rcs_basis(xg, knots5))
            _, p_e, p_lo, p_hi = _fit_curve_ci(poly4_basis(x, mx, sx), y, poly4_basis(xg, mx, sx))
            _, u_e, u_lo, u_hi = _fit_curve_ci(
                unconstrained_cs_basis(x, inner3, mx, sx), y, unconstrained_cs_basis(xg, inner3, mx, sx)
            )
        except Exception:  # noqa: BLE001
            continue
        wr = float(np.mean(r_hi[tail] - r_lo[tail]))
        wp = float(np.mean(p_hi[tail] - p_lo[tail]))
        wu = float(np.mean(u_hi[tail] - u_lo[tail]))
        if not (np.isfinite(wr) and np.isfinite(wp) and np.isfinite(wu)) or wu > 40:
            continue
        er = float(np.sqrt(np.mean((r_e[tail] - eta_g[tail]) ** 2)))
        ep = float(np.sqrt(np.mean((p_e[tail] - eta_g[tail]) ** 2)))
        eu = float(np.sqrt(np.mean((u_e[tail] - eta_g[tail]) ** 2)))
        records.append((wp / wr, wu / wr, wr, wp, wu, er, ep, eu))
        samples.append((x, y, knots5, q_lo, q_hi, xg, eta_g, (r_e, r_lo, r_hi), (p_e, p_lo, p_hi), (u_e, u_lo, u_hi)))

    rec_df = pd.DataFrame(records, columns=["rp", "ru", "wr", "wp", "wu", "er", "ep", "eu"])
    med_rp, med_ru = float(rec_df["rp"].median()), float(rec_df["ru"].median())
    med_er, med_ep, med_eu = float(rec_df["er"].median()), float(rec_df["ep"].median()), float(rec_df["eu"].median())

    score = ((rec_df["ru"] - med_ru) / med_ru) ** 2 + ((rec_df["rp"] - med_rp) / med_rp) ** 2
    idx = int(score.idxmin())
    x, y, knots5, q_lo, q_hi, xg, eta_g, r_pack, p_pack, u_pack = samples[idx]
    row = rec_df.loc[idx]

    print(
        f"[S09-rcs-tails] {len(rec_df)} 次模拟（n={n}）两端 5% 尾部中位数："
        f"95% CI 宽度比 四次多项式/RCS={med_rp:.2f}，无约束三次样条/RCS={med_ru:.2f}；"
        f"尾部 RMSE 中位数 RCS={med_er:.2f}，四次多项式={med_ep:.2f}，无约束三次样条={med_eu:.2f}；"
        f"典型样本（事件 {int(y.sum())}，外结点 P5={knots5[0]:.1f}、P95={knots5[-1]:.1f}）："
        f"尾部平均 95% CI 宽度 RCS={row['wr']:.2f}，四次多项式={row['wp']:.2f}（{row['rp']:.1f} 倍），"
        f"无约束三次样条={row['wu']:.2f}（{row['ru']:.1f} 倍）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05), sharey=True)
    ylims = (-6.5, 4.2)
    panels = [
        (axes[0], p_pack, "四次多项式（4 df）", "同为 4 df：RCS 对比四次多项式"),
        (axes[1], u_pack, "无尾部约束三次样条（6 df）", "去掉两端线性约束的代价"),
    ]

    for i, (ax, (alt_e, alt_lo, alt_hi), alt_lab, title) in enumerate(panels):
        r_e, r_lo, r_hi = r_pack
        ax.axvspan(q_lo, knots5[0], color=sp.GRID, alpha=0.50, zorder=0)
        ax.axvspan(knots5[-1], q_hi, color=sp.GRID, alpha=0.50, zorder=0)
        ax.fill_between(xg, np.clip(alt_lo, ylims[0], ylims[1]), np.clip(alt_hi, ylims[0], ylims[1]),
                        color=sp.CONTRAST, alpha=0.18, zorder=1)
        ax.fill_between(xg, np.clip(r_lo, ylims[0], ylims[1]), np.clip(r_hi, ylims[0], ylims[1]),
                        color=sp.FOCAL, alpha=0.22, zorder=2)
        ax.plot(xg, eta_g, color=sp.INK, ls=":", lw=1.25, label="真实曲线", zorder=3)
        ax.plot(xg, alt_e, color=sp.CONTRAST, ls="--", lw=1.5, label=alt_lab, zorder=4)
        ax.plot(xg, r_e, color=sp.FOCAL, ls="-", lw=1.6, label="5 结点 RCS（4 df）", zorder=5)

        for ki, kv in enumerate(knots5):
            ax.axvline(kv, color=sp.INK2 if ki in (0, 4) else sp.LIGHT,
                       ls="--" if ki in (0, 4) else ":", lw=0.7, zorder=1)

        x_rug = x[(x >= q_lo) & (x <= q_hi)]
        ax.plot(x_rug, np.full_like(x_rug, ylims[0] + 0.22), "|", color=sp.INK2, ms=3.2, alpha=0.35)
        # 曲线左下往右上走：左上角与右下角天然纯空白，外结点标注绝不压线
        ax.text(knots5[0] - 0.8, ylims[1] - 0.25, "P5\n外结点", ha="right", va="top",
                fontsize=6.3, color=sp.INK2)
        ax.text(knots5[-1] + 0.8, ylims[0] + 0.55, "P95\n外结点", ha="left", va="bottom",
                fontsize=6.3, color=sp.INK2)

        ax.set_xlim(q_lo, q_hi)
        ax.set_ylim(*ylims)
        ax.set_xlabel("连续预测因子 x（阴影区为两端稀疏尾部）")
        if i == 0:
            ax.set_ylabel("拟合的对数比值（logit）与 95% 置信带")
        ax.legend(loc="upper left", fontsize=6.4, bbox_to_anchor=(0.20, 0.99))
        ax.set_title(title, loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S09-rcs-tails")


def _locate_gusto():
    for path in GUSTO_CANDIDATES:
        if path.is_file():
            return path
    return None


def fig_scale():
    """S09-scale: GUSTO-I 年龄与 30 天死亡率在对数比值尺度与绝对概率尺度上的表现及 IQR 标尺。"""
    data_path = _locate_gusto()
    if data_path is None:
        print(
            "[S09-scale] 未找到原书数据（尝试路径："
            + " / ".join(str(p) for p in GUSTO_CANDIDATES)
            + "），跳过出图；请由 Claude 在含 src/supp/data/ 的本机环境运行。"
        )
        return False

    df = pd.read_csv(data_path)
    print(f"[S09-scale] 读取 {data_path}，列名：{list(df.columns)}")
    if "AGE" not in df.columns or "DAY30" not in df.columns:
        raise ValueError(f"{data_path} 缺少 AGE 或 DAY30 列，实际列为 {list(df.columns)}")

    sub = df[["AGE", "DAY30"]].dropna()
    age = sub["AGE"].astype(float).values
    y = sub["DAY30"].astype(float).values

    m = sm.Logit(y, sm.add_constant(age, has_constant="add")).fit(disp=0)
    b0, b1 = float(m.params[0]), float(m.params[1])
    q25, q50, q75 = [float(v) for v in np.quantile(age, [0.25, 0.50, 0.75])]
    iqr = q75 - q25
    or_1y = float(np.exp(b1))
    or_10y = float(np.exp(10.0 * b1))
    or_iqr = float(np.exp(iqr * b1))

    p40, p50 = float(expit(b0 + b1 * 40.0)), float(expit(b0 + b1 * 50.0))
    p70, p80 = float(expit(b0 + b1 * 70.0)), float(expit(b0 + b1 * 80.0))
    d_low = 100.0 * (p50 - p40)
    d_high = 100.0 * (p80 - p70)

    print(
        f"[S09-scale] GUSTO-I n={len(sub)}，死亡 {int(y.sum())}（{y.mean():.1%}）；"
        f"截距 {b0:.3f}，斜率 {b1:.4f}/岁（OR={or_1y:.3f}/岁，OR={or_10y:.2f}/10岁）；"
        f"年龄中位数 {q50:.1f}，Q25={q25:.1f}，Q75={q75:.1f}，IQR={iqr:.1f} 岁（IQR OR={or_iqr:.2f}）；"
        f"40 至 50 岁死亡概率 {100 * p40:.1f}% 至 {100 * p50:.1f}%（+{d_low:.1f} 百分点），"
        f"70 至 80 岁 {100 * p70:.1f}% 至 {100 * p80:.1f}%（+{d_high:.1f} 百分点，约为前者 {d_high / d_low:.1f} 倍）"
    )

    xg = np.linspace(25.0, 90.0, 300)
    eta_g = b0 + b1 * xg
    prob_g = expit(eta_g)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05))

    # 左面板：对数比值尺度
    ax = axes[0]
    ax.axvspan(q25, q75, color=sp.SKY, alpha=0.18, zorder=0)
    ax.plot(xg, eta_g, color=sp.FOCAL, lw=1.8, zorder=3)
    for a1, a2, colr in ((40.0, 50.0, sp.GREEN), (70.0, 80.0, sp.CONTRAST)):
        y1, y2 = b0 + b1 * a1, b0 + b1 * a2
        ax.plot([a1, a2, a2], [y1, y1, y2], color=colr, lw=1.3, ls="--", zorder=4)
        ax.scatter([a1, a2], [y1, y2], s=18, color=colr, zorder=5)
        ax.text(a2 + 1.3, 0.5 * (y1 + y2), f"+{10 * b1:.2f}\n（OR {or_10y:.2f}）",
                va="center", ha="left", fontsize=6.6, color=colr)

    ax.text(0.5 * (q25 + q75), -0.15, f"IQR：{q25:.0f} 至 {q75:.0f} 岁\nOR = {or_iqr:.2f}",
            ha="center", va="top", fontsize=6.7, color=sp.FOCAL,
            bbox=dict(fc="white", ec=sp.SKY, lw=0.6, pad=2.2))
    counts_h, edges_h = np.histogram(age[(age >= 25) & (age <= 90)], bins=26)
    h_norm = counts_h / counts_h.max() * 0.85
    ax.bar(edges_h[:-1], h_norm, width=np.diff(edges_h), align="edge",
           bottom=-6.5, color=sp.LIGHT, edgecolor="none", alpha=0.75, zorder=1)

    ax.set_xlim(25, 97)
    ax.set_ylim(-6.5, 0.25)
    ax.set_xlabel("年龄（岁）")
    ax.set_ylabel("30 天死亡的对数比值（logit）")
    ax.set_title("对数比值尺度：每增 10 岁增量恒定", loc="left")

    # 右面板：绝对概率尺度
    ax = axes[1]
    ax.axvspan(q25, q75, color=sp.SKY, alpha=0.18, zorder=0)
    ax.plot(xg, prob_g, color=sp.FOCAL, lw=1.8, zorder=3)
    ax.plot([40.0, 50.0, 50.0], [p40, p40, p50], color=sp.GREEN, lw=1.3, ls="--", zorder=4)
    ax.scatter([40.0, 50.0], [p40, p50], s=18, color=sp.GREEN, zorder=5)
    ax.annotate(
        f"40 至 50 岁\n+{d_low:.1f} 百分点",
        xy=(50.0, p50), xytext=(30.0, 0.14),
        fontsize=6.8, color=sp.GREEN, ha="left", va="bottom",
        arrowprops=dict(arrowstyle="->", color=sp.GREEN, lw=0.8),
    )
    ax.plot([70.0, 80.0, 80.0], [p70, p70, p80], color=sp.CONTRAST, lw=1.3, ls="--", zorder=4)
    ax.scatter([70.0, 80.0], [p70, p80], s=18, color=sp.CONTRAST, zorder=5)
    ax.annotate(
        f"70 至 80 岁\n+{d_high:.1f} 百分点",
        xy=(80.0, 0.5 * (p70 + p80)), xytext=(52.0, 0.31),
        fontsize=6.8, color=sp.CONTRAST, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8),
    )

    ax.text(0.5 * (q25 + q75), 0.455, f"IQR（{iqr:.0f} 岁）", ha="center", va="top",
            fontsize=6.8, color=sp.FOCAL)
    ax.set_xlim(25, 92)
    ax.set_ylim(0.0, 0.48)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("年龄（岁）")
    ax.set_ylabel("预测 30 天死亡概率")
    ax.set_title("绝对概率尺度：相同年龄跨度增量不等", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S09-scale")
    return True


if __name__ == "__main__":
    fig_refcat()
    fig_cutpoint()
    fig_fp()
    fig_rcs_tails()
    fig_scale()
