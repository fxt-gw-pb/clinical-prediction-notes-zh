"""S01 第 1 章（1.1–1.3 节）补充图。在卷目录（1_预测模型基础/）下运行：
    python3 code/supfig_S01.py
或指定输出目录：
    SUPFIG_OUT=/path/to/figs python3 /path/to/supfig_S01.py

图中引用的数字在运行时打印，图注以打印结果为准。

S01-arr       GUSTO-I 基线预测死亡风险分布，以及恒定相对治疗效应下的绝对风险降低与需治数（1.1.1 节，需原书 gusto1.csv）
S01-refclass  细分亚组经验率（窄参照类）与可加 logistic 预测模型的误差对比（模拟；1.2.1 节）
S01-ess       不同总样本量下事件数对系数估计精度的决定作用，以及本书公开数据集的候选 EPV 尺度（解析计算 + 表 24.3；1.2.3 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import expit

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)
GUSTO_DATA = Path("../src/supp/data/gusto1.csv")


def fig_arr(rr=0.85, harm=0.01):
    """GUSTO-I 基线预测死亡风险分布 + 恒定相对治疗效应下的 ARR 与 NNT。"""
    try:
        if not GUSTO_DATA.is_file():
            print(f"[S01-arr] 跳过：未找到原书数据文件 {GUSTO_DATA}（需由本机在含原书数据环境下运行）")
            return
        d = pd.read_csv(GUSTO_DATA)
    except (OSError, PermissionError) as exc:
        print(f"[S01-arr] 跳过：无法读取 {GUSTO_DATA}（{exc}；需由本机运行）")
        return

    print(f"[S01-arr] 列名核对：{list(d.columns)}")
    need = ["DAY30", "AGE", "KILLIP", "HYP", "HRT", "HIG", "DIA", "TTR", "SEX"]
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise ValueError(f"[S01-arr] 缺少预期列：{missing}")

    sub = d[need].apply(pd.to_numeric, errors="coerce").dropna().copy()
    y = sub["DAY30"].astype(float).values
    killip_dum = pd.get_dummies(sub["KILLIP"].astype(int), prefix="KILLIP", drop_first=True, dtype=float)
    X = pd.concat(
        [sub[["AGE", "HYP", "HRT", "HIG", "DIA", "TTR", "SEX"]].astype(float), killip_dum],
        axis=1,
    )
    X = sm.add_constant(X, has_constant="add")
    fit = sm.Logit(y, X).fit(disp=0, maxiter=100)
    p0 = np.asarray(fit.predict(X), dtype=float)

    rrr = 1.0 - rr
    p_star = harm / rrr
    arr = p0 * rrr

    q10, q25, q50, q75, q90 = np.quantile(p0, [0.10, 0.25, 0.50, 0.75, 0.90])
    dec = pd.qcut(p0, 10, labels=False)
    p_d1, p_d10 = p0[dec == 0].mean(), p0[dec == 9].mean()
    arr_d1, arr_d10 = p_d1 * rrr, p_d10 * rrr
    nnt_d1, nnt_d10 = 1.0 / arr_d1, 1.0 / arr_d10

    high = p0 >= p_star
    high_share = high.mean()
    benefit_share = arr[high].sum() / arr.sum()
    arr_high, arr_low = arr[high].mean(), arr[~high].mean()
    tail_over35 = (p0 > 0.35).mean()

    print(
        f"[S01-arr] n={len(sub)}，30 天死亡 {int(y.sum())} 例（{y.mean():.2%}）；"
        f"预测风险中位数 {q50:.2%}（IQR {q25:.2%}–{q75:.2%}，P10–P90 {q10:.2%}–{q90:.2%}，>35% 占 {tail_over35:.2%}）"
    )
    print(
        f"[S01-arr] 设 RR={rr:.2f}（RRR={rrr:.0%}），治疗危害门槛 {harm:.1%}（对应基线风险门槛 {p_star:.2%}，NNT={1/harm:.0f}）："
        f"最低十分位均风险 {p_d1:.2%}（ARR={arr_d1:.2%}，NNT={nnt_d1:.0f}），"
        f"最高十分位均风险 {p_d10:.2%}（ARR={arr_d10:.2%}，NNT={nnt_d10:.0f}）"
    )
    print(
        f"[S01-arr] 高于门槛（p0 >= {p_star:.2%}）患者占 {high_share:.1%}，"
        f"贡献总预期避免死亡数的 {benefit_share:.1%}；"
        f"高危组均 ARR={arr_high:.2%}（NNT={1/arr_high:.0f}），低危组均 ARR={arr_low:.2%}（NNT={1/arr_low:.0f}）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.85), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # 左面板：GUSTO-I 30 天预测死亡风险分布（按 6.7% 门槛着色）
    ax = axes[0]
    p_pct = 100.0 * p0
    p_star_pct = 100.0 * p_star
    bins = np.arange(0, 36, 1.0)
    counts, edges = np.histogram(p_pct[p_pct <= 35.0], bins=bins)
    pct_hist = 100.0 * counts / len(p0)
    centers = 0.5 * (edges[:-1] + edges[1:])
    colors = [sp.FOCAL if c >= p_star_pct else sp.LIGHT for c in centers]
    ax.bar(centers, pct_hist, width=0.92, color=colors, edgecolor="white", linewidth=0.4, zorder=2)

    ymax = float(pct_hist.max())
    ax.set_ylim(0, ymax * 1.24)
    ax.set_xlim(0, 35)
    ax.axvline(p_star_pct, color=sp.CONTRAST, ls="--", lw=1.2, zorder=3)
    ax.annotate(
        f"获益门槛 {p_star_pct:.1f}%\n（ARR = {100*harm:.0f}%）",
        xy=(p_star_pct, ymax * 0.92),
        xytext=(p_star_pct + 2.5, ymax * 1.04),
        fontsize=7.2,
        color=sp.CONTRAST,
        va="center",
        arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.7),
    )
    summary = (
        f"总体均值 {100*y.mean():.1f}%，中位数 {100*q50:.1f}%\n"
        f"高危组（蓝）：占 {100*high_share:.1f}% 患者\n"
        f"贡献 {100*benefit_share:.1f}% 总预期获益\n"
        f"（注：>35% 占 {100*tail_over35:.1f}%，未示）"
    )
    ax.text(
        0.97,
        0.72,
        summary,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        color=sp.INK,
        bbox=dict(fc="white", ec=sp.GRID, lw=0.6, pad=3.0),
    )
    ax.set_xlabel("基线预测 30 天死亡风险（%）")
    ax.set_ylabel("患者比例（%）")
    ax.set_title(f"GUSTO-I 基线风险分布（n = {len(sub):,}）", loc="left")

    # 右面板：恒定 RR = 0.85 下的 ARR 与对应 NNT
    ax = axes[1]
    grid_p = np.linspace(0, 35, 300)
    grid_arr = grid_p * rrr
    harm_pct = 100.0 * harm

    ax.fill_between(
        grid_p,
        harm_pct,
        grid_arr,
        where=grid_p >= p_star_pct,
        color=sp.FOCAL,
        alpha=0.14,
        zorder=1,
    )
    ax.fill_between(
        grid_p,
        grid_arr,
        harm_pct,
        where=grid_p <= p_star_pct,
        color=sp.CONTRAST,
        alpha=0.10,
        zorder=1,
    )
    ax.plot(grid_p, grid_arr, color=sp.FOCAL, lw=1.7, label=f"RR = {rr:.2f}（相对降低 {100*rrr:.0f}%）", zorder=3)
    ax.axhline(harm_pct, color=sp.CONTRAST, ls="--", lw=1.1, label=f"假设治疗危害（{harm_pct:.0f}%）", zorder=2)
    ax.plot([p_star_pct, p_star_pct], [0, harm_pct], color=sp.CONTRAST, ls=":", lw=0.9, zorder=2)

    # 三个代表性基线风险点
    pts = [(2.0, 2.0 * rrr, sp.INK2), (p_star_pct, harm_pct, sp.CONTRAST), (20.0, 20.0 * rrr, sp.FOCAL)]
    for px, py, colr in pts:
        ax.scatter([px], [py], s=22, color=colr, zorder=4)

    ax.annotate(
        "风险 2%：ARR 0.3%\n（NNT = 333）",
        xy=(2.0, 2.0 * rrr),
        xytext=(10.5, 0.44),
        fontsize=6.6,
        color=sp.INK2,
        va="center",
        arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.6),
    )
    ax.annotate(
        "风险 20%：ARR 3.0%\n（NNT = 33）",
        xy=(20.0, 20.0 * rrr),
        xytext=(12.2, 3.68),
        fontsize=6.8,
        color=sp.FOCAL,
        ha="center",
        arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.6),
    )
    ax.text(24.8, 1.55, "净获益区\n（ARR > 危害）", fontsize=6.8, color=sp.FOCAL, ha="center")

    ax.set_xlim(0, 35)
    ax.set_ylim(0, 5.7)
    ax.set_xlabel("基线预测 30 天死亡风险（%）")
    ax.set_ylabel("绝对风险降低 ARR（%）")
    ax.legend(loc="upper left", fontsize=6.8)
    ax.set_title("恒定相对效应下的个体绝对获益", loc="left")

    # 右侧次纵轴：与左轴 ARR 一一对应的 NNT = 100 / ARR(%)
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    arr_ticks = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
    ax2.set_yticks(arr_ticks)
    ax2.set_yticklabels([f"{int(round(100.0 / t))}" for t in arr_ticks])
    ax2.set_ylabel("对应需治数 NNT（例）", color=sp.INK2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(sp.INK2)
    ax2.spines["right"].set_linewidth(0.6)
    ax2.tick_params(axis="y", colors=sp.INK2)
    ax2.grid(False)

    fig.tight_layout()
    sp.save(fig, OUT / "S01-arr")


def fig_refclass(seed=2026, n=800, reps=300):
    """参照类问题与可加假定：精细亚组经验率 vs 可加 logistic 预测模型。"""
    rng = np.random.default_rng(seed)
    prev = np.array([0.40, 0.35, 0.30, 0.25, 0.20])
    beta0 = -3.35
    beta = np.array([0.95, 0.85, 0.75, 0.65, 0.55])

    # 32 个真实特征组合的精确总体概率与真实死亡风险
    combos5 = np.array([[int(b) for b in f"{i:05b}"] for i in range(32)], dtype=float)
    w5 = np.prod(np.where(combos5 == 1, prev, 1.0 - prev), axis=1)
    p_true5 = expit(beta0 + combos5 @ beta)
    pop_mean = float(np.sum(w5 * p_true5))

    # 针对前 k 个变量构造理论精确加权评估
    def eval_methods(X, y, k):
        # 构造当前样本对 32 个真实组合的预测值（按前 k 个特征映射）
        if k == 0:
            p_bar = np.full(32, y.mean())
            return p_bar, p_bar
        # 1) 精细亚组经验率（2^k 个完全独立参照类）
        powers = 1 << np.arange(k - 1, -1, -1)
        g_samp = (X[:, :k].astype(int) @ powers)
        g_all = (combos5[:, :k].astype(int) @ powers)
        p_sub = np.empty(32, dtype=float)
        overall = y.mean()
        empty_cells = 0
        for g in range(1 << k):
            mask = g_samp == g
            cnt = int(mask.sum())
            val = float(y[mask].mean()) if cnt > 0 else overall
            if cnt == 0:
                empty_cells += 1
            p_sub[g_all == g] = val

        # 2) 可加 logistic 回归（仅估 k+1 个参数）
        X_des = sm.add_constant(X[:, :k], has_constant="add")
        try:
            m = sm.Logit(y, X_des).fit(disp=0, maxiter=100)
            X_eval = sm.add_constant(combos5[:, :k], has_constant="add")
            p_mod = np.asarray(m.predict(X_eval), dtype=float)
        except Exception:  # noqa: BLE001
            p_mod = np.full(32, overall)
        return p_sub, p_mod

    # 先跑 300 次模拟（右面板）
    ks = list(range(6))
    rmse_sub = {k: [] for k in ks}
    rmse_mod = {k: [] for k in ks}
    small_cell_frac = {k: [] for k in ks}

    sample_store = None
    for r in range(reps):
        X = (rng.random((n, 5)) < prev).astype(float)
        p_ind = expit(beta0 + X @ beta)
        y = rng.binomial(1, p_ind).astype(float)
        for k in ks:
            p_sub, p_mod = eval_methods(X, y, k)
            rmse_sub[k].append(100.0 * np.sqrt(np.sum(w5 * (p_sub - p_true5) ** 2)))
            rmse_mod[k].append(100.0 * np.sqrt(np.sum(w5 * (p_mod - p_true5) ** 2)))
            if k > 0:
                powers = 1 << np.arange(k - 1, -1, -1)
                g_samp = X[:, :k].astype(int) @ powers
                counts = np.bincount(g_samp, minlength=1 << k)
                small_cell_frac[k].append(float(np.mean(counts < 10)))
        if r == 0:
            sample_store = (X, y)

    # 选一个 k=4 时两种方法 RMSE 均接近中位数的典型样本用于左面板
    med_sub4 = float(np.median(rmse_sub[4]))
    med_mod4 = float(np.median(rmse_mod[4]))
    rng_pick = np.random.default_rng(seed + 101)
    best_gap = 1e9
    chosen = None
    for _ in range(80):
        X = (rng_pick.random((n, 5)) < prev).astype(float)
        y = rng_pick.binomial(1, expit(beta0 + X @ beta)).astype(float)
        p_sub, p_mod = eval_methods(X, y, 4)
        e_sub = 100.0 * np.sqrt(np.sum(w5 * (p_sub - p_true5) ** 2))
        e_mod = 100.0 * np.sqrt(np.sum(w5 * (p_mod - p_true5) ** 2))
        gap = abs(e_sub - med_sub4) + abs(e_mod - med_mod4)
        # 同时要求 16 个组合都有样本（方便清晰展示，无空细胞歧义）
        powers4 = 1 << np.arange(3, -1, -1)
        counts4 = np.bincount(X[:, :4].astype(int) @ powers4, minlength=16)
        if counts4.min() >= 1 and gap < best_gap:
            best_gap = gap
            chosen = (X, y, counts4)

    X_ex, y_ex, counts4 = chosen
    # 按前 4 个变量的 16 个真实组合汇总左面板
    combos4 = np.array([[int(b) for b in f"{i:04b}"] for i in range(16)], dtype=float)
    w4 = np.prod(np.where(combos4 == 1, prev[:4], 1.0 - prev[:4]), axis=1)
    # 给定前 4 个特征时对第 5 个特征取期望的边际真实风险
    p_true4 = (
        (1.0 - prev[4]) * expit(beta0 + combos4 @ beta[:4])
        + prev[4] * expit(beta0 + combos4 @ beta[:4] + beta[4])
    )
    powers4 = 1 << np.arange(3, -1, -1)
    g_ex = X_ex[:, :4].astype(int) @ powers4
    p_sub4_ex = np.array([y_ex[g_ex == g].mean() for g in range(16)])
    m4 = sm.Logit(y_ex, sm.add_constant(X_ex[:, :4], has_constant="add")).fit(disp=0)
    p_mod4_ex = np.asarray(m4.predict(sm.add_constant(combos4, has_constant="add")), dtype=float)
    ex_mean = float(y_ex.mean())
    ex_rmse_sub = 100.0 * np.sqrt(np.sum(w4 * (p_sub4_ex - p_true4) ** 2))
    ex_rmse_mod = 100.0 * np.sqrt(np.sum(w4 * (p_mod4_ex - p_true4) ** 2))

    # 汇总打印
    med_sub = [float(np.median(rmse_sub[k])) for k in ks]
    med_mod = [float(np.median(rmse_mod[k])) for k in ks]
    q25_sub = [float(np.quantile(rmse_sub[k], 0.25)) for k in ks]
    q75_sub = [float(np.quantile(rmse_sub[k], 0.75)) for k in ks]
    q25_mod = [float(np.quantile(rmse_mod[k], 0.25)) for k in ks]
    q75_mod = [float(np.quantile(rmse_mod[k], 0.75)) for k in ks]

    print(
        f"[S01-refclass] 总体平均风险 {100*pop_mean:.1f}%（32 个组合真实风险 {100*p_true5.min():.1f}%–{100*p_true5.max():.1f}%）；"
        f"单次样本 n={n}（{int(y_ex.sum())} 例事件，16 个亚组人数范围 {counts4.min()}–{counts4.max()}）："
        f"亚组经验率 RMSE={ex_rmse_sub:.2f}%，可加模型 RMSE={ex_rmse_mod:.2f}%"
    )
    print(
        "[S01-refclass] 300 次模拟中位 RMSE（百分点）："
        + "；".join(
            f"k={k}（{1<<k} 组）亚组 {med_sub[k]:.2f} vs 模型 {med_mod[k]:.2f}"
            for k in ks
        )
    )
    print(
        f"[S01-refclass] k=5（32 个亚组）时样本量 < 10 人的亚组平均占 {100*np.mean(small_cell_frac[5]):.1f}%"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # 左面板：单个 n=800 样本中 16 个亚组的估计风险 vs 真实风险
    ax = axes[0]
    lim = 42.0
    ax.plot([0, lim], [0, lim], color=sp.INK2, ls="--", lw=0.8, zorder=1)
    ax.axhline(100.0 * ex_mean, color=sp.CONTEXT, ls=":", lw=1.1, label=f"群体平均（{100*ex_mean:.1f}%）", zorder=1)

    # 连线显示亚组经验率偏离真实值的幅度
    for t_p, s_p in zip(100.0 * p_true4, 100.0 * p_sub4_ex):
        ax.plot([t_p, t_p], [t_p, s_p], color=sp.CONTRAST, alpha=0.28, lw=0.7, zorder=2)

    ax.scatter(
        100.0 * p_true4,
        100.0 * p_sub4_ex,
        s=22,
        facecolors="white",
        edgecolors=sp.CONTRAST,
        linewidths=1.1,
        label="细分亚组经验率（16 组）",
        zorder=3,
    )
    ax.scatter(
        100.0 * p_true4,
        100.0 * p_mod4_ex,
        s=20,
        color=sp.FOCAL,
        label="可加 logistic 模型",
        zorder=4,
    )
    ax.text(39.0, 40.0, "理想预测", fontsize=6.6, color=sp.INK2, ha="right", va="bottom")
    ax.set_xlim(0, lim)
    ax.set_ylim(-1.0, lim)
    ax.set_xlabel("各特征组合的真实风险（%）")
    ax.set_ylabel("估计的风险（%）")
    ax.legend(loc="upper left", fontsize=6.7)
    ax.set_title(f"单次样本的 16 个患者特征组合（n = {n}）", loc="left")

    # 右面板：300 次模拟中 RMSE 随特征个数 k 变化
    ax = axes[1]
    x = np.array(ks)
    ax.fill_between(x, q25_sub, q75_sub, color=sp.CONTRAST, alpha=0.14, zorder=1)
    ax.fill_between(x, q25_mod, q75_mod, color=sp.FOCAL, alpha=0.16, zorder=1)
    ax.plot(x, med_sub, "-o", ms=3.8, color=sp.CONTRAST, lw=1.5, label="细分亚组经验率（无假定）", zorder=3)
    ax.plot(x, med_mod, "-s", ms=3.6, color=sp.FOCAL, lw=1.5, label="可加 logistic 模型", zorder=3)

    ax.annotate(
        f"亚组过窄、样本稀疏\n（32 组，RMSE = {med_sub[5]:.1f} 百分点）",
        xy=(5, med_sub[5]),
        xytext=(3.15, 9.55),
        fontsize=6.6,
        color=sp.CONTRAST,
        ha="center",
        arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.6),
    )
    ax.annotate(
        f"跨组借力\n（RMSE = {med_mod[5]:.1f} 百分点）",
        xy=(5, med_mod[5]),
        xytext=(3.95, 1.15),
        fontsize=6.6,
        color=sp.FOCAL,
        ha="center",
        arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.6),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\n({1<<k} 组)" for k in ks])
    ax.set_ylim(0, 11.2)
    ax.set_xlabel("纳入预测因子个数（及对应亚组数）")
    ax.set_ylabel("预测均方根误差 RMSE（百分点）")
    ax.legend(loc="lower left", fontsize=6.7)
    ax.set_title(f"{reps} 次模拟：中位数与四分位带", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S01-refclass")


def _logit_se(N, E, q=0.30, or_val=2.0):
    """给定总样本量 N、期望事件数 E、二分类因子暴露率 q 和真实 OR，求 log(OR) 精确渐近标准误。"""
    p_bar = E / N
    beta = np.log(or_val)
    b0 = brentq(lambda a: q * expit(a + beta) + (1.0 - q) * expit(a) - p_bar, -25.0, 25.0)
    p1 = expit(b0 + beta)
    p0 = expit(b0)
    var = 1.0 / (N * q * p1 * (1.0 - p1)) + 1.0 / (N * (1.0 - q) * p0 * (1.0 - p0))
    return float(np.sqrt(var))


def fig_ess():
    """有效样本量与回归系数精度（左）+ 本书表 24.3 公开数据集的候选 EPV 尺度（右）。"""
    # 左面板解析计算：N = 10000, 1000, 200
    e_10k = np.geomspace(8, 500, 200)
    e_1k = np.geomspace(8, 500, 200)
    e_200 = np.geomspace(8, 100, 140)

    se_10k = np.array([_logit_se(10000, e) for e in e_10k])
    se_1k = np.array([_logit_se(1000, e) for e in e_1k])
    se_200 = np.array([_logit_se(200, e) for e in e_200])

    # 关键打印点
    se_10k_10 = _logit_se(10000, 10)
    se_1k_10 = _logit_se(1000, 10)
    se_200_10 = _logit_se(200, 10)
    se_1k_50 = _logit_se(1000, 50)
    se_1k_100 = _logit_se(1000, 100)
    se_10k_100 = _logit_se(10000, 100)
    se_200_100 = _logit_se(200, 100)
    ci_lo10 = 2.0 * np.exp(-1.96 * se_10k_10)
    ci_hi10 = 2.0 * np.exp(1.96 * se_10k_10)
    ci_lo100 = 2.0 * np.exp(-1.96 * se_1k_100)
    ci_hi100 = 2.0 * np.exp(1.96 * se_1k_100)

    print(
        f"[S01-ess] 事件数 E=10（OR=2.0，暴露率 30%）：N=10,000（0.1%）SE={se_10k_10:.3f}（95% CI {ci_lo10:.2f}–{ci_hi10:.2f}），"
        f"N=1,000（1%）SE={se_1k_10:.3f}，N=200（5%）SE={se_200_10:.3f}"
    )
    print(
        f"[S01-ess] E=50（N=1,000）SE={se_1k_50:.3f}；"
        f"E=100：N=10,000（1%）SE={se_10k_100:.3f}，N=1,000（10%，95% CI {ci_lo100:.2f}–{ci_hi100:.2f}）SE={se_1k_100:.3f}，"
        f"N=200（50%）SE={se_200_100:.3f}"
    )

    # 右面板：原书第 24 章表 24.3 公开教学数据集（严格按表 24.3 患者数、事件数与候选预测因子总数）
    datasets = [
        ("GUSTO-I Sample5", 429, 24, 17),
        ("腹主动脉瘤 AAA", 238, 18, 7),
        ("GUSTO-I Sample4", 785, 52, 17),
        ("GUSTO-I 西部子集", 2188, 135, 17),
        ("SMART 队列", 3873, 460, 26),
        ("创伤性脑损伤 TBI（死亡）", 2159, 503, 14),
        ("睾丸癌开发集", 544, 245, 6),
        ("GUSTO-I 全集", 40830, 2851, 17),
    ]
    epvs = [ev / p for _, _, ev, p in datasets]
    print(
        "[S01-ess] 表 24.3 候选 EPV："
        + "；".join(f"{name} {ev}/{p}={ev/p:.1f} (n={n})" for (name, n, ev, p) in datasets)
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05), gridspec_kw={"width_ratios": [1.0, 1.12]})

    # 左面板
    ax = axes[0]
    ax.plot(e_10k, se_10k, color=sp.FOCAL, lw=1.8, label="总样本量 N = 10,000", zorder=3)
    ax.plot(e_1k, se_1k, color=sp.CONTRAST, lw=1.6, ls="--", label="总样本量 N = 1,000", zorder=4)
    ax.plot(e_200, se_200, color=sp.GREEN, lw=1.5, ls="-.", label="总样本量 N = 200", zorder=2)

    # 关键点标注
    ax.scatter([10, 100], [se_10k_10, se_200_100], s=22, color=[sp.FOCAL, sp.GREEN], zorder=5)
    ax.annotate(
        f"10 例事件：N = 10,000 与 1,000\n几乎重合（SE = {se_10k_10:.3f} 与 {se_1k_10:.3f}）\nOR 的 95% CI：{ci_lo10:.2f}–{ci_hi10:.2f}",
        xy=(10, se_10k_10),
        xytext=(24, 0.56),
        fontsize=6.4,
        color=sp.INK,
        va="center",
        arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.65),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=2.0),
    )
    ax.annotate(
        "N = 200（事件率 50%）\n非事件也仅 100 例",
        xy=(100, se_200_100),
        xytext=(72, 0.42),
        fontsize=6.4,
        color=sp.GREEN,
        va="center",
        ha="left",
        arrowprops=dict(arrowstyle="-", color=sp.GREEN, lw=0.65),
    )

    ax.set_xscale("log")
    ax.set_xlim(7.5, 560)
    ax.set_ylim(0, 0.80)
    ax.set_xticks([10, 20, 50, 100, 200, 500])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xticks([], minor=True)
    ax.set_xlabel("结局事件数（对数尺度）")
    ax.set_ylabel("对数比值比渐近标准误 SE")
    ax.legend(loc="upper right", fontsize=6.6)
    ax.set_title("事件数决定系数精度（真实 OR = 2.0）", loc="left")

    # 右面板：本书数据集的 EPV
    ax = axes[1]
    y_pos = np.arange(len(datasets))
    bar_colors = [
        sp.CONTRAST if v < 10 else (sp.FOCAL if v <= 50 else sp.GREEN)
        for v in epvs
    ]
    ax.barh(y_pos, epvs, height=0.60, color=bar_colors, alpha=0.88, zorder=2)
    ax.axvline(10, color=sp.CONTRAST, ls="--", lw=1.0, ymax=0.91, zorder=3)
    ax.axvline(50, color=sp.GREEN, ls="--", lw=1.0, ymax=0.91, zorder=3)

    ax.text(10, 7.62, "EPV = 10", fontsize=6.5, color=sp.CONTRAST, ha="center", va="bottom", zorder=4)
    ax.text(50, 7.62, "EPV = 50", fontsize=6.5, color=sp.GREEN, ha="center", va="bottom", zorder=4)

    for i, ((_, _, ev, p), val) in enumerate(zip(datasets, epvs)):
        lbl = f"{val:.1f} ({ev}/{p})" if val < 100 else f"{val:.0f} ({ev}/{p})"
        ax.text(
            val * 1.13,
            i,
            lbl,
            va="center",
            ha="left",
            fontsize=6.3,
            color=sp.INK,
            zorder=4,
            bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.6),
        )

    ax.set_xscale("log")
    ax.set_xlim(0.9, 880)
    ax.set_ylim(-0.6, 8.3)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xticks([], minor=True)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{name} (n={n:,})" for name, n, _, _ in datasets], fontsize=6.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("每变量事件数 EPV（事件数 / 候选因子数）")
    ax.set_title("本书公开教学数据集的 EPV 尺度（表 24.3）", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S01-ess")


if __name__ == "__main__":
    fig_arr()
    fig_refclass()
    fig_ess()
