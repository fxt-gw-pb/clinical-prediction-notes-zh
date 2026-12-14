"""S06 第 6 章（6.1–6.4 节）补充图。
在卷目录（1_预测模型基础/）下运行：
    python3 code/supfig_S06.py
可通过环境变量 SUPFIG_OUT 指定输出目录（默认 figures/sup）。
图中引用的数字在运行时打印，图注以打印结果为准。

S06-dichot      GUSTO-I：年龄在不同二分化切点下的似然比信息保留率与 65 岁切点跳变（6.2.1 节；原书数据）
S06-medicare    Medicare 120 万例：统计显著交互项的卡方占比与预测手术死亡率变化分布（6.2.2 节；原书数据）
S06-snr-nonlin  低/高信噪比与非线性交互强度下，logistic 回归与机器学习的测试集 c 统计量（6.3.2 节；模拟）
S06-tbi-opt     IMPACT TBI 15 个队列（表 6.4）：五类模型的表观与交叉验证 c 统计量及乐观度（6.3.3 节；表 6.4 汇总）
（另有一张方法选择流程概念图 S06-choose 以 TikZ 直接写在 supfig_S06.tex 中，放在 6.4 节末。）
"""
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def _find_col(df, target):
    low = {c.lower(): c for c in df.columns}
    if target.lower() in low:
        return low[target.lower()]
    raise KeyError(f"找不到列 {target}，当前列名：{list(df.columns)}")


def _bern_ll(k, n):
    if k <= 0 or k >= n:
        return 0.0
    p = k / n
    return k * np.log(p) + (n - k) * np.log(1.0 - p)


def _weighted_quantile(vals, weights, q):
    order = np.argsort(vals)
    v = np.asarray(vals)[order]
    w = np.asarray(weights)[order]
    cdf = np.cumsum(w) / np.sum(w)
    idx = min(int(np.searchsorted(cdf, q)), len(v) - 1)
    return float(v[idx])


def _plot_dichot_from_df(df, src_label):
    col_y = _find_col(df, "DAY30")
    col_age = _find_col(df, "AGE")
    sub = df[[col_y, col_age]].dropna().copy()
    y = sub[col_y].astype(float).values
    raw_age = sub[col_age].astype(float).values
    age = raw_age * 10.0 if np.median(raw_age) < 20.0 else raw_age

    m_lin = sm.Logit(y, sm.add_constant(age)).fit(disp=0)
    lr_lin = 2.0 * (m_lin.llf - m_lin.llnull)

    ind65 = (age >= 65.0).astype(float)
    m_65 = sm.Logit(y, sm.add_constant(ind65)).fit(disp=0)
    lr_65 = 2.0 * (m_65.llf - m_65.llnull)
    p_below = float(m_65.predict([1.0, 0.0])[0])
    p_above = float(m_65.predict([1.0, 1.0])[0])

    ll0 = _bern_ll(y.sum(), len(y))
    cuts = np.arange(40, 81, 1)
    lrs = np.empty(len(cuts))
    for i, c in enumerate(cuts):
        mask = age >= c
        ll1 = _bern_ll(y[mask].sum(), mask.sum()) + _bern_ll(y[~mask].sum(), (~mask).sum())
        lrs[i] = 2.0 * (ll1 - ll0)
    ret = 100.0 * lrs / lr_lin

    best_i = int(np.argmax(ret))
    best_c = int(cuts[best_i])
    best_lr = float(lrs[best_i])
    best_ret = float(ret[best_i])
    ret_65 = 100.0 * lr_65 / lr_lin

    p_lin_50 = float(m_lin.predict([1.0, 50.0])[0])
    p_lin_64 = float(m_lin.predict([1.0, 64.0])[0])
    p_lin_66 = float(m_lin.predict([1.0, 66.0])[0])
    p_lin_80 = float(m_lin.predict([1.0, 80.0])[0])

    marks = [50, 55, 60, 65, 70, 75]
    mark_str = "，".join(f"{c}岁 {ret[c - 40]:.1f}%" for c in marks)
    print(
        f"[S06-dichot] 来源={src_label}，n={len(y)}，死亡={int(y.sum())}（{y.mean():.1%}），"
        f"年龄中位数={np.median(age):.1f}岁；线性模型 LR={lr_lin:.1f}；"
        f"65岁切点 LR={lr_65:.1f}（保留 {ret_65:.1f}%）；"
        f"最高保留切点 {best_c}岁 LR={best_lr:.1f}（保留 {best_ret:.1f}%，仍损失 {100.0 - best_ret:.1f}%）；"
        f"各切点保留率：{mark_str}"
    )
    print(
        f"[S06-dichot] 预测死亡率：65岁二分化 <65岁 {p_below:.1%} vs >=65岁 {p_above:.1%}；"
        f"线性模型 50岁 {p_lin_50:.1%}，64岁 {p_lin_64:.1%}，66岁 {p_lin_66:.1%}，80岁 {p_lin_80:.1%}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.85))

    # 左图：全切点扫描
    ax = axes[0]
    ax.plot(cuts, ret, color=sp.FOCAL, lw=1.6, zorder=2)
    ax.fill_between(cuts, ret, 100.0, color=sp.LIGHT, alpha=0.25, zorder=1)
    ax.axhline(100.0, color=sp.INK2, ls="--", lw=0.8, zorder=1)
    ax.text(41.0, 102.0, "线性模型（100%）", color=sp.INK2, fontsize=6.8, va="bottom")

    mark_idx = [c - 40 for c in marks]
    ax.scatter(marks, ret[mark_idx], s=18, color=sp.FOCAL, zorder=3)
    ax.scatter([65], [ret_65], s=36, color=sp.CONTRAST, zorder=5)

    if abs(best_c - 65) <= 1:
        ax.annotate(
            f"65 岁切点（保留 {ret_65:.1f}%）\n最高仅 {best_ret:.1f}%（{best_c} 岁）",
            xy=(65, ret_65),
            xytext=(41.5, 76.0),
            fontsize=6.8,
            color=sp.CONTRAST,
            arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.7),
        )
    else:
        ax.scatter([best_c], [best_ret], s=36, color=sp.GREEN, zorder=5)
        ax.annotate(
            f"65 岁切点\n保留 {ret_65:.1f}%",
            xy=(65, ret_65),
            xytext=(41.5, 72.0),
            fontsize=6.8,
            color=sp.CONTRAST,
            arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.7),
        )
        ax.annotate(
            f"最高：{best_c} 岁\n保留 {best_ret:.1f}%",
            xy=(best_c, best_ret),
            xytext=(71.5, min(best_ret + 14.0, 88.0)),
            fontsize=6.8,
            color=sp.GREEN,
            arrowprops=dict(arrowstyle="-", color=sp.GREEN, lw=0.7),
        )

    ax.set_xlim(39, 81)
    ax.set_ylim(0, 114)
    ax.set_xlabel("二分化切点（岁）")
    ax.set_ylabel("相对线性模型的 LR 保留比例（%）")
    ax.set_title("任意切点均损失大量预后信息", loc="left")

    # 右图：50–80 岁概率尺度局部放大
    ax = axes[1]
    grid = np.linspace(50.0, 80.0, 300)
    p_grid = m_lin.predict(sm.add_constant(grid)) * 100.0
    ax.plot(grid, p_grid, color=sp.FOCAL, lw=1.7, label="线性模型")
    ax.plot([50.0, 65.0], [p_below * 100.0] * 2, color=sp.CONTRAST, lw=1.7, label="65 岁二分化")
    ax.plot([65.0, 80.0], [p_above * 100.0] * 2, color=sp.CONTRAST, lw=1.7)
    ax.plot([65.0, 65.0], [p_below * 100.0, p_above * 100.0], color=sp.CONTRAST, lw=1.0, ls=":")

    ax.annotate(
        "",
        xy=(65.0, p_above * 100.0),
        xytext=(65.0, p_below * 100.0),
        arrowprops=dict(arrowstyle="<->", color=sp.CONTRAST, lw=0.9),
    )
    ax.annotate(
        f"65 岁处跳变：\n{p_below:.1%} 至 {p_above:.1%}",
        xy=(64.8, 0.52 * (p_below + p_above) * 100.0),
        xytext=(62.2, 12.2),
        color=sp.CONTRAST,
        fontsize=6.8,
        va="center",
        ha="right",
        arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.7),
    )
    ax.scatter([64.0, 66.0], [p_lin_64 * 100.0, p_lin_66 * 100.0], s=22, color=sp.FOCAL, zorder=4)
    ax.annotate(
        f"线性模型：\n64 岁 {p_lin_64:.1%}，66 岁 {p_lin_66:.1%}",
        xy=(66.0, p_lin_66 * 100.0),
        xytext=(67.5, 2.3),
        color=sp.FOCAL,
        fontsize=6.6,
        va="bottom",
        ha="left",
        arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.7),
    )
    ax.set_xlim(49.5, 80.5)
    ax.set_ylim(0, max(p_grid.max(), p_above * 100.0) * 1.12)
    ax.set_xlabel("年龄（岁）")
    ax.set_ylabel("预测 30 天死亡率（%）")
    ax.legend(loc="upper left", fontsize=7.0)
    ax.set_title("50-80 岁局部放大：切点跳变与组内抹平", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S06-dichot")


def fig_dichot():
    candidates = [Path("../src/supp/data/gusto_age.csv"), Path("../src/supp/data/gusto1.csv")]
    df = None
    src = None
    for p in candidates:
        try:
            df = pd.read_csv(p)
            src = p
            break
        except (FileNotFoundError, PermissionError, OSError):
            continue
    if df is None:
        print("[S06-dichot] 跳过：无法读取 ../src/supp/data/gusto_age.csv 或 gusto1.csv（需在可访问原书数据的本机运行）")
        return
    print(f"[S06-dichot] 读取 {src}，列名：{list(df.columns)}")
    _plot_dichot_from_df(df, src.name)


def _plot_medicare_from_df(df, src_label):
    col_mort = _find_col(df, "mort")
    col_surg = _find_col(df, "surgery")
    col_age = _find_col(df, "age")
    col_w = _find_col(df, "w")

    sub = df[[col_mort, col_surg, col_age, col_w]].dropna().copy()
    y = sub[col_mort].astype(float).values
    w = sub[col_w].astype(float).values
    raw_age = sub[col_age].astype(float).values
    age10 = raw_age / 10.0 if np.median(raw_age) > 20.0 else raw_age
    age10_c = pd.Series(age10 - np.average(age10, weights=w), index=sub.index, name="age10_c")

    D = pd.get_dummies(sub[col_surg].astype(str), drop_first=True, dtype=float)
    df_surg = D.shape[1]
    X0 = np.ones((len(sub), 1))
    X_s = sm.add_constant(D, has_constant="add")
    X_m = sm.add_constant(pd.concat([D, age10_c], axis=1), has_constant="add")
    D_int = D.mul(age10_c, axis=0).add_suffix(":age10")
    X_i = sm.add_constant(pd.concat([D, age10_c, D_int], axis=1), has_constant="add")
    X_q = sm.add_constant(pd.concat([D, age10_c, (age10_c ** 2).rename("age10_sq")], axis=1), has_constant="add")

    def fit_glm(X):
        return sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=w).fit(maxiter=200)

    m0 = fit_glm(X0)
    ms = fit_glm(X_s)
    mm = fit_glm(X_m)
    mi = fit_glm(X_i)
    mq = fit_glm(X_q)

    N_tot = float(w.sum())
    dead_tot = float(w[y == 1].sum())
    lr_surg = 2.0 * (ms.llf - m0.llf)
    dlr_age = 2.0 * (mm.llf - ms.llf)
    lr_main = 2.0 * (mm.llf - m0.llf)
    dlr_int = 2.0 * (mi.llf - mm.llf)
    lr_int = 2.0 * (mi.llf - m0.llf)
    dlr_sq = 2.0 * (mq.llf - mm.llf)
    p_int = float(chi2.sf(dlr_int, df_surg))
    p_sq = float(chi2.sf(dlr_sq, 1))

    r2_max = 1.0 - np.exp(2.0 * m0.llf / N_tot)
    r2_main = 100.0 * (1.0 - np.exp(-lr_main / N_tot)) / r2_max
    r2_int = 100.0 * (1.0 - np.exp(-lr_int / N_tot)) / r2_max

    sub["p_main"] = mm.predict(X_m)
    sub["p_int"] = mi.predict(X_i)
    cells = sub.groupby([col_surg, col_age], as_index=False).agg(
        w=(col_w, "sum"),
        p_main=("p_main", "first"),
        p_int=("p_int", "first"),
    )
    cells["diff_pp"] = np.abs(cells["p_int"] - cells["p_main"]) * 100.0

    q50 = _weighted_quantile(cells["diff_pp"], cells["w"], 0.50)
    q75 = _weighted_quantile(cells["diff_pp"], cells["w"], 0.75)
    q90 = _weighted_quantile(cells["diff_pp"], cells["w"], 0.90)
    q95 = _weighted_quantile(cells["diff_pp"], cells["w"], 0.95)
    max_row = cells.loc[cells["diff_pp"].idxmax()]
    max_diff = float(max_row["diff_pp"])
    pct_lt_05 = 100.0 * cells.loc[cells["diff_pp"] < 0.5, "w"].sum() / N_tot
    pct_lt_10 = 100.0 * cells.loc[cells["diff_pp"] < 1.0, "w"].sum() / N_tot

    edges = [0.0, 0.1, 0.25, 0.5, 1.0, np.inf]
    bin_labels = ["< 0.1", "0.1-0.25", "0.25-0.5", "0.5-1.0", ">= 1.0"]
    bin_idx = np.digitize(cells["diff_pp"].values, edges[1:-1], right=False)
    bin_pct = [100.0 * cells.loc[bin_idx == k, "w"].sum() / N_tot for k in range(len(bin_labels))]

    print(
        f"[S06-medicare] 来源={src_label}，N={int(round(N_tot))}，死亡={int(round(dead_tot))}（{dead_tot / N_tot:.2%}），"
        f"术式={df_surg + 1} 种；LR(主效应)={lr_main:.1f}（R2={r2_main:.2f}%），"
        f"术式={lr_surg:.1f}（{100*lr_surg/lr_int:.1f}%），年龄={dlr_age:.1f}（{100*dlr_age/lr_int:.1f}%），"
        f"交互 dLR={dlr_int:.1f}（{df_surg} df，占 {100*dlr_int/lr_int:.2f}%，P={p_int:.2e}，R2={r2_int:.2f}%），"
        f"平方 dLR={dlr_sq:.1f}（1 df，P={p_sq:.3f}）"
    )
    print(
        f"[S06-medicare] |p_交互 - p_主效应|（百分点）：中位数={q50:.2f}，P75={q75:.2f}，P90={q90:.2f}，P95={q95:.2f}，"
        f"最大={max_diff:.2f}（{max_row[col_surg]}，{max_row[col_age]}岁）；"
        f"<0.5 百分点占 {pct_lt_05:.1f}%，<1.0 百分点占 {pct_lt_10:.1f}%；"
        f"各档占比=" + "，".join(f"{lb}:{v:.1f}%" for lb, v in zip(bin_labels, bin_pct))
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # 左图：似然比卡方贡献分解
    ax = axes[0]
    terms = [
        f"术式主效应\n({df_surg} df)",
        "年龄线性项\n(1 df)",
        f"术式与年龄交互\n({df_surg} df)",
        "年龄平方项\n(1 df)",
    ]
    vals = [lr_surg, dlr_age, dlr_int, dlr_sq]
    cols = [sp.FOCAL, sp.FOCAL, sp.CONTRAST, sp.INK2]
    ypos = np.arange(len(terms))[::-1]
    ax.barh(ypos, vals, height=0.58, color=cols)
    ax.set_yticks(ypos, terms, fontsize=7.0)
    ax.grid(axis="y", visible=False)

    p_int_txt = "P < 0.0001" if p_int < 1e-4 else f"P = {p_int:.4f}"
    p_sq_txt = "P < 0.0001" if p_sq < 1e-4 else f"P = {p_sq:.2f}"
    ann = [
        f"{lr_surg:,.0f}（{100 * lr_surg / lr_int:.1f}%）",
        f"{dlr_age:,.0f}（{100 * dlr_age / lr_int:.1f}%）",
        f"{dlr_int:.0f}（{100 * dlr_int / lr_int:.1f}%，{p_int_txt}）",
        f"{dlr_sq:.1f}（{100 * dlr_sq / lr_int:.2f}%，{p_sq_txt}）",
    ]
    vmax = max(vals)
    for y_i, v, txt, c in zip(ypos, vals, ann, cols):
        ax.text(v + vmax * 0.02, y_i, txt, va="center", ha="left", fontsize=6.8, color=c if c == sp.CONTRAST else sp.INK)
    ax.set_xlim(0, vmax * 1.62)
    ax.set_xlabel("似然比卡方增量")
    ax.set_title("交互项高度显著但卡方占比极微", loc="left")

    # 右图：预测概率绝对变化量的加权分布
    ax = axes[1]
    xpos = np.arange(len(bin_labels))
    bcols = [sp.FOCAL, sp.FOCAL, sp.FOCAL, sp.CONTRAST, sp.CONTRAST]
    ax.bar(xpos, bin_pct, width=0.62, color=bcols)
    for x_i, v in zip(xpos, bin_pct):
        ax.text(x_i, v + max(bin_pct) * 0.025, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.9, color=sp.INK)
    ax.set_xticks(xpos, bin_labels, fontsize=7.0)
    ax.set_ylim(0, max(bin_pct) * 1.32)
    ax.set_xlabel("加入交互项后预测死亡率绝对变化（百分点）")
    ax.set_ylabel("患者占比（%）")
    ax.grid(axis="x", visible=False)
    ax.text(
        0.97,
        0.95,
        f"中位数：{q50:.2f} 百分点\n90% 患者 <= {q90:.2f} 百分点\n< 0.5 百分点占 {pct_lt_05:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        color=sp.INK2,
        bbox=dict(fc="white", ec=sp.LIGHT, lw=0.6, pad=2.5),
    )
    ax.set_title("绝大多数患者的预测概率变化甚微", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S06-medicare")


def fig_medicare():
    p = Path("../src/supp/data/Fmort.csv")
    try:
        df = pd.read_csv(p)
    except (FileNotFoundError, PermissionError, OSError):
        print(f"[S06-medicare] 跳过：无法读取 {p}（需在可访问原书数据的本机运行）")
        return
    print(f"[S06-medicare] 读取 {p}，列名：{list(df.columns)}")
    _plot_medicare_from_df(df, p.name)


def fig_snr_nonlin(seed=603, n_dev=800, n_test=4000, reps=25):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    w_lin = np.array([1.2, 1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2])
    w_lin = w_lin / np.linalg.norm(w_lin)

    def _signal(X, gamma):
        f_lin = X @ w_lin
        f_nl = (
            (X[:, 0] ** 2 - 1.0) / np.sqrt(2.0)
            + (X[:, 1] ** 2 - 1.0) / np.sqrt(2.0)
            + X[:, 0] * X[:, 1]
            + X[:, 2] * X[:, 3]
            + X[:, 0] * X[:, 2]
        ) / np.sqrt(5.0)
        return np.sqrt(1.0 - gamma) * f_lin + np.sqrt(gamma) * f_nl

    def _find_alpha(s, gamma, target=0.25):
        X0 = np.random.default_rng(1).normal(size=(40000, 8))
        sig = s * _signal(X0, gamma)
        lo, hi = -10.0, 2.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if expit(mid + sig).mean() > target:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def _gen(n, s, gamma, alpha0, g_rng):
        X = g_rng.normal(size=(n, 8))
        p = expit(alpha0 + s * _signal(X, gamma))
        y = g_rng.binomial(1, p)
        return X, y, p

    gammas = [0.0, 0.2, 0.4, 0.6, 0.8]
    scenarios = [
        ("低信噪比（临床常见水平）", 1.35, (0.57, 0.83)),
        ("高信噪比（工程/识别水平）", 5.00, (0.70, 1.00)),
    ]
    models = [
        ("LR", "logistic 回归", sp.FOCAL, "-", "o"),
        ("RF", "随机森林", sp.GREEN, "-", "s"),
        ("SVM", "支持向量机（RBF）", sp.CONTRAST, "-", "^"),
        ("CART", "分类树（CART）", sp.PURPLE, "--", "D"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.15))
    x_pct = np.array(gammas) * 100.0
    te_rng = np.random.default_rng(900)
    Xte_base = te_rng.normal(size=(n_test, 8))
    Ute_base = te_rng.uniform(size=n_test)

    for ax, (title, s, ylim) in zip(axes, scenarios):
        bayes_vals = []
        means = {k: [] for k, *_ in models}
        sds = {k: [] for k, *_ in models}

        for g in gammas:
            a0 = _find_alpha(s, g)
            Xte = Xte_base
            pte = expit(a0 + s * _signal(Xte, g))
            yte = (Ute_base < pte).astype(int)
            b_auc = roc_auc_score(yte, pte)
            bayes_vals.append(b_auc)
            scores = {k: [] for k, *_ in models}
            for r in range(reps):
                Xtr, ytr, _ = _gen(n_dev, s, g, a0, rng)
                lr = LogisticRegression(C=1e4).fit(Xtr, ytr)
                scores["LR"].append(roc_auc_score(yte, lr.predict_proba(Xte)[:, 1]))

                rf = RandomForestClassifier(
                    n_estimators=100, min_samples_leaf=5, random_state=seed + r, n_jobs=1
                ).fit(Xtr, ytr)
                scores["RF"].append(roc_auc_score(yte, rf.predict_proba(Xte)[:, 1]))

                svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0)).fit(Xtr, ytr)
                scores["SVM"].append(roc_auc_score(yte, svm.decision_function(Xte)))

                dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=15, random_state=seed + r).fit(Xtr, ytr)
                scores["CART"].append(roc_auc_score(yte, dt.predict_proba(Xte)[:, 1]))

            for k, *_ in models:
                means[k].append(float(np.mean(scores[k])))
                sds[k].append(float(np.std(scores[k], ddof=1)))

            summary = "，".join(f"{k}={means[k][-1]:.3f}({sds[k][-1]:.3f})" for k, *_ in models)
            print(f"[S06-snr-nonlin] {title} gamma={int(g*100)}% Bayes={b_auc:.3f} | {summary}")

        ax.plot(x_pct, bayes_vals, color=sp.INK2, ls=":", lw=1.1, label="理论上限（Bayes）")
        for k, lab, colr, ls, mk in models:
            m_arr = np.array(means[k])
            sd_arr = np.array(sds[k])
            ax.plot(x_pct, m_arr, color=colr, ls=ls, marker=mk, ms=4.2, lw=1.5, label=lab)
            ax.fill_between(x_pct, m_arr - sd_arr, m_arr + sd_arr, color=colr, alpha=0.12, lw=0)

        ax.set_xticks(x_pct, [f"{int(v)}%" for v in x_pct])
        ax.set_xlim(-3, 83)
        ax.set_ylim(*ylim)
        ax.set_xlabel("非线性与交互项占信号方差比例")
        ax.set_title(title, loc="left")

    axes[0].set_ylabel("独立测试集 c 统计量（均值 +/- 1 SD）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        fontsize=6.9,
        bbox_to_anchor=(0.5, 1.03),
        handlelength=2.0,
        columnspacing=1.1,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    sp.save(fig, OUT / "S06-snr-nonlin")
    print(f"[S06-snr-nonlin] 模拟完成（n_dev={n_dev}，事件率=25%，n_test={n_test}，重复={reps}，耗时 {time.time() - t0:.1f}s）")


def fig_tbi_opt():
    # 原书表 6.4（van der Ploeg 等，15 个 IMPACT 队列，n = 11,026，6 个月死亡率 25%）
    rows = [
        ("logistic 回归（LR）", 0.812, 0.757),
        ("随机森林（RF）", 0.750, 0.735),
        ("支持向量机（SVM）", 0.833, 0.732),
        ("神经网络（NN）", 0.878, 0.674),
        ("分类与回归树（CART）", 0.744, 0.666),
    ]
    rows = sorted(rows, key=lambda r: r[2], reverse=True)
    parts = [f"{nm} 表观 {app:.3f}/验证 {cv:.3f}/乐观度 {app - cv:.3f}" for nm, app, cv in rows]
    print("[S06-tbi-opt] 原书表 6.4（按交叉验证 c 排序）：" + "；".join(parts))

    fig, ax = plt.subplots(figsize=(5.9, 2.8))
    y = np.arange(len(rows))[::-1]
    for yi, (nm, app, cv) in zip(y, rows):
        opt = app - cv
        ax.plot([cv, app], [yi, yi], color=sp.LIGHT, lw=2.5, zorder=1)
        ax.scatter([cv], [yi], s=48, color=sp.FOCAL, zorder=3, label="交叉验证 c 统计量" if yi == y[0] else None)
        ax.scatter(
            [app],
            [yi],
            s=48,
            facecolor="white",
            edgecolor=sp.CONTRAST,
            linewidth=1.6,
            zorder=3,
            label="表观 c 统计量" if yi == y[0] else None,
        )
        ax.text(cv - 0.007, yi, f"{cv:.3f}", ha="right", va="center", fontsize=7.2, color=sp.FOCAL, fontweight="bold")
        ax.text(app + 0.007, yi, f"{app:.3f}", ha="left", va="center", fontsize=7.2, color=sp.CONTRAST)
        ax.text(
            0.5 * (cv + app),
            yi + 0.21,
            f"乐观度 {opt:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color=sp.INK2,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6),
        )

    ax.axvline(rows[0][2], color=sp.FOCAL, ls="--", lw=0.7, alpha=0.45, zorder=0)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7.6)
    ax.set_xlim(0.615, 0.935)
    ax.set_ylim(-0.55, len(rows) - 0.25)
    ax.set_xlabel("中位 c 统计量（15 个 TBI 队列，n = 11,026）")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=7.2)
    ax.set_title("表观排名与跨队列验证排名明显不同", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S06-tbi-opt")


if __name__ == "__main__":
    fig_dichot()
    fig_medicare()
    fig_snr_nonlin()
    fig_tbi_opt()
