"""S02 第 2 章（2.1-2.5 节）补充图。
在卷目录（1_预测模型基础/）下运行：
    python3 code/supfig_S02.py
或指定输出目录：
    SUPFIG_OUT=/path/to/out python3 supfig_S02.py
仅运行解析/模拟图（跳过原书数据）：
    SUPFIG_SIM_ONLY=1 SUPFIG_OUT=/path/to/out python3 supfig_S02.py

图中引用的数字在运行时打印，图注以打印结果为准。

S02-thresh   治疗阈值概率与危害/获益比的关系，及检查准确度对检查-治疗双阈值的影响（2.3.3 节）
S02-subgrp   检验亚组交互作用所需样本量倍数，及主效应 80% 效能试验检验交互的实际效能（2.3.7 节）
S02-tbi-sel  创伤性脑损伤（TBI1）试验传统切点入组与预后模型 50% 等风险边界对比（2.4.2 节，需原书数据）
S02-covadj   随机试验 logistic 回归协变量校正：效应与标准误比值及样本量节省比例（2.4.4 节）
S02-casemix  医院死亡率比较：粗死亡率与病例构成校正后 O/E 比排名变动（2.4.10 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import chi2, norm

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)
TBI_DATA = Path("../src/supp/data/TBI1.csv")


def fig_thresh():
    """2.3.3 节：治疗阈值概率曲线 + 不完美检查的检查-治疗双阈值区间（Pauker-Kassirer）。"""
    r = np.geomspace(0.004, 2.5, 400)
    pt = r / (1.0 + r)

    # 固定 B=10%, H=1%, 检查危害 C=0.1%（与原书图 2.2 右上、左下设定一致）
    B, H, C = 0.10, 0.01, 0.001
    pt_base = H / (B + H)
    q_star = 0.5 + C * (B + H) / (2.0 * H * B)
    q_grid = np.linspace(q_star, 1.0, 300)
    p_test = ((1.0 - q_grid) * H + C) / (q_grid * B + (1.0 - q_grid) * H)
    p_treat = (q_grid * H - C) / (q_grid * H + (1.0 - q_grid) * B)

    def pk_pair(q_val):
        lo = ((1.0 - q_val) * H + C) / (q_val * B + (1.0 - q_val) * H)
        hi = (q_val * H - C) / (q_val * H + (1.0 - q_val) * B)
        return lo, hi

    lo100, hi100 = pk_pair(1.00)
    lo90, hi90 = pk_pair(0.90)
    lo80, hi80 = pk_pair(0.80)
    print(
        f"[S02-thresh] H/B=1:100 -> pt={0.01/1.01:.2%}；1:10 -> {0.1/1.1:.1%}；"
        f"1:4 -> {0.25/1.25:.0%}；1:1 -> {1/2:.0%} | "
        f"B=10%, H=1%, C=0.1%（无检查阈值 {pt_base:.1%}）："
        f"完美检查(100%) 双阈值 {lo100:.1%}-{hi100:.1%}；"
        f"准确度 90% 时 {lo90:.1%}-{hi90:.1%}；80% 时 {lo80:.1%}-{hi80:.1%}；"
        f"临界准确度 {q_star:.1%} 以下无检查区间"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.95), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # 左面板
    ax = axes[0]
    ax.plot(r, pt, color=sp.FOCAL, lw=1.8)
    marks = [
        (0.01, "1:100\n(0.99%)", (0.013, 0.14), "left"),
        (0.10, "1:10 (9.1%)", (0.032, 0.27), "center"),
        (0.25, "1:4 (20%)", (0.068, 0.43), "center"),
        (1.00, "1:1 (50%)", (0.28, 0.62), "center"),
    ]
    for rv, txt, xytext, ha in marks:
        yv = rv / (1.0 + rv)
        ax.plot(rv, yv, "o", color=sp.CONTRAST, ms=4.5, zorder=4)
        ax.annotate(
            txt,
            xy=(rv, yv),
            xytext=xytext,
            ha=ha,
            va="bottom",
            fontsize=6.8,
            color=sp.INK,
            arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.7),
        )
    ax.text(0.012, 0.68, "高于曲线：倾向治疗", fontsize=7, color=sp.FOCAL)
    ax.text(2.35, 0.06, "低于曲线：倾向不治疗", fontsize=7, color=sp.INK2, ha="right")
    ax.set_xscale("log")
    ticks = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
    ax.set_xticks(ticks, ["1:100", "1:20", "1:10", "1:4", "1:2", "1:1", "2:1"])
    ax.minorticks_off()
    ax.set_xlim(0.004, 2.5)
    ax.set_ylim(0, 0.78)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("危害/获益比 H/B（对数刻度）")
    ax.set_ylabel("治疗阈值概率")
    ax.set_title("治疗阈值由危害/获益比决定", loc="left")

    # 右面板
    ax = axes[1]
    ax.fill_between(q_grid, p_test, p_treat, color=sp.SKY, alpha=0.22)
    ax.plot(q_grid, p_treat, color=sp.CONTRAST, lw=1.7, label="治疗阈值上限")
    ax.plot(q_grid, p_test, color=sp.FOCAL, lw=1.7, label="检查阈值下限")
    ax.axhline(pt_base, color=sp.INK2, ls="--", lw=0.85)
    ax.plot(q_star, pt_base, "o", color=sp.INK2, ms=4.2, zorder=4)
    for qv in (0.80, 0.90, 1.00):
        lo, hi = pk_pair(qv)
        ax.plot([qv, qv], [lo, hi], color=sp.INK2, ls=":", lw=0.7, zorder=2)
        ax.plot([qv, qv], [lo, hi], "o", color=sp.CONTRAST, ms=3.2, zorder=4)

    ax.annotate(
        f"临界值 {q_star:.1%}\n(无检查阈值 {pt_base:.1%})",
        xy=(q_star, pt_base),
        xytext=(0.515, 0.23),
        fontsize=6.4,
        color=sp.INK2,
        arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.7),
    )
    ax.annotate(
        f"80%: {lo80:.1%}-{hi80:.0%}",
        xy=(0.80, hi80),
        xytext=(0.64, 0.41),
        fontsize=6.4,
        color=sp.INK,
        arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.7),
    )
    ax.annotate(
        f"90%: {lo90:.1%}-{hi90:.0%}",
        xy=(0.90, hi90),
        xytext=(0.70, 0.59),
        fontsize=6.4,
        color=sp.INK,
        arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.7),
    )
    ax.annotate(
        f"100%: {lo100:.0%}-{hi100:.0%}",
        xy=(1.00, hi100),
        xytext=(0.76, 0.90),
        va="center",
        fontsize=6.4,
        color=sp.INK,
        arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.7),
    )
    ax.text(0.57, 0.69, "直接治疗", fontsize=7.2, color=sp.CONTRAST, fontweight="bold")
    ax.text(0.90, 0.16, "进一步\n检查", fontsize=7.0, color=sp.FOCAL, ha="center", fontweight="bold")
    ax.text(0.58, 0.015, "免查免治", fontsize=6.6, color=sp.INK2)

    ax.set_xlim(0.50, 1.02)
    ax.set_ylim(0, 1.0)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("检查准确度（灵敏度 = 特异度）")
    ax.set_ylabel("患病概率")
    ax.legend(loc="upper left", fontsize=6.4)
    ax.set_title("检查准确度越低，适合检查的区间越窄", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S02-thresh")


def fig_subgrp():
    """2.3.7 节：亚组交互作用所需样本量倍数与实际检验效能（两臂 1:1 随机化）。"""
    k = np.linspace(0.40, 1.40, 300)
    z_alpha = norm.ppf(0.975)
    z_main = z_alpha + norm.ppf(0.80)

    def mult(kv, qv):
        return 1.0 / (qv * (1.0 - qv) * kv ** 2)

    def power_int(kv, qv):
        z_int = kv * np.sqrt(qv * (1.0 - qv)) * z_main
        return norm.sf(z_alpha - z_int) + norm.cdf(-z_alpha - z_int)

    print(
        f"[S02-subgrp] 50%:50% 时 k=1.0 需 {mult(1.0, 0.5):.1f} 倍（主效应 80% 试验效能 {power_int(1.0, 0.5):.1%}），"
        f"k=0.5 需 {mult(0.5, 0.5):.1f} 倍（效能 {power_int(0.5, 0.5):.1%}）；"
        f"20%:80% 时 k=1.0 需 {mult(1.0, 0.2):.2f} 倍（效能 {power_int(1.0, 0.2):.1%}），"
        f"k=0.5 需 {mult(0.5, 0.2):.1f} 倍（效能 {power_int(0.5, 0.2):.1%}）；"
        f"10%:90% 时 k=0.5 需 {mult(0.5, 0.1):.1f} 倍（效能 {power_int(0.5, 0.1):.1%}）"
    )

    specs = [
        (0.5, "亚组比例 50%:50%", sp.FOCAL, "-"),
        (0.2, "亚组比例 20%:80%", sp.CONTRAST, "-"),
        (0.1, "亚组比例 10%:90%", sp.GREEN, "--"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))

    ax = axes[0]
    for qv, lab, colr, ls in specs:
        ax.plot(k, mult(k, qv), color=colr, ls=ls, lw=1.6, label=lab)
    pts = [
        (1.0, 0.5, sp.FOCAL, "k=1, 50%:50%\n4 倍", (1.03, 2.15), "left"),
        (0.5, 0.5, sp.FOCAL, "k=0.5, 50%:50%\n16 倍", (0.56, 7.2), "left"),
        (0.5, 0.2, sp.CONTRAST, "k=0.5, 20%:80%\n25 倍", (0.74, 29.0), "left"),
    ]
    for kv, qv, colr, txt, xytext, ha in pts:
        yv = mult(kv, qv)
        ax.plot(kv, yv, "o", color=colr, ms=4.5, zorder=4)
        ax.annotate(
            txt,
            xy=(kv, yv),
            xytext=xytext,
            ha=ha,
            va="center",
            fontsize=6.6,
            color=colr,
            arrowprops=dict(arrowstyle="-", color=colr, lw=0.7),
        )
    ax.set_yscale("log")
    yticks = [2, 4, 8, 16, 32, 64]
    ax.set_yticks(yticks, [f"{t} 倍" for t in yticks])
    ax.minorticks_off()
    ax.set_xlim(0.40, 1.40)
    ax.set_ylim(1.5, 80)
    ax.set_xlabel("亚组交互作用与主效应之比 k")
    ax.set_ylabel("相对主效应试验的样本量倍数")
    ax.legend(loc="upper right", fontsize=6.7)
    ax.set_title("检验交互作用所需样本量急剧增加", loc="left")

    ax = axes[1]
    for qv, lab, colr, ls in specs:
        ax.plot(k, power_int(k, qv), color=colr, ls=ls, lw=1.6, label=lab)
    ax.axhline(0.80, color=sp.INK2, ls="--", lw=0.8)
    ax.text(0.42, 0.82, "主效应设计效能 80%", fontsize=6.5, color=sp.INK2)
    ax.axhline(0.05, color=sp.LIGHT, ls=":", lw=0.9)
    ax.text(1.38, 0.065, "第一类错误率 5%", fontsize=6.3, color=sp.INK2, ha="right")

    p1 = power_int(1.0, 0.5)
    p05 = power_int(0.5, 0.5)
    ax.plot([1.0, 0.5], [p1, p05], "o", color=sp.FOCAL, ms=4.5, zorder=4)
    ax.annotate(
        f"k=1.0: 仅 {p1:.0%}",
        xy=(1.0, p1),
        xytext=(0.76, 0.45),
        fontsize=6.7,
        color=sp.FOCAL,
        arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.7),
    )
    ax.annotate(
        f"k=0.5: 仅 {p05:.0%}",
        xy=(0.5, p05),
        xytext=(0.45, 0.28),
        fontsize=6.7,
        color=sp.FOCAL,
        arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.7),
    )
    ax.set_xlim(0.40, 1.40)
    ax.set_ylim(0, 0.90)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("亚组交互作用与主效应之比 k")
    ax.set_ylabel("交互检验效能")
    ax.set_title("常规 RCT 检验亚组交互作用效能不足", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S02-subgrp")


def _parse_pupil_nonreact(series):
    """将 TBI1.csv 中的 pupil 列解析为双侧无反应指示变量（1=双侧无反应，0=至少一侧有反应）。
    按原书第 8 章代码（ch8_Fige）：1=双侧有反应，2=单侧无反应，3=双侧无反应。
    """
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().sum() == series.notna().sum():
        uniq = sorted(num.dropna().unique().tolist())
        if set(uniq).issubset({1.0, 2.0, 3.0}):
            return (num == 3.0).astype(int)
        if set(uniq).issubset({0.0, 1.0, 2.0}):
            return (num == 2.0).astype(int)
    low = series.astype(str).str.strip().str.lower()
    return low.str.contains("no|none|both non|3").astype(int)


def _plot_tbi_sel(df, save_stem):
    """根据含 age、nonreact、mort 列的 DataFrame 绘制 S02-tbi-sel 并打印关键数字。"""
    for nr_val, nr_lab in ((0, ">=1 侧有反应"), (1, "双侧无反应")):
        for old_val, age_lab in ((0, "<65岁"), (1, ">=65岁")):
            sub = df[(df["nonreact"] == nr_val) & ((df["age"] >= 65).astype(int) == old_val)]
            print(
                f"[S02-tbi-sel] 核对表2.4 {nr_lab} {age_lab}: "
                f"{int(sub['mort'].sum())}/{len(sub)} ({sub['mort'].mean():.1%})"
            )

    X = sm.add_constant(df[["age", "nonreact"]].astype(float), has_constant="add")
    mod = sm.Logit(df["mort"].astype(float), X).fit(disp=0)
    b0, b_age, b_nr = mod.params["const"], mod.params["age"], mod.params["nonreact"]
    age_cut_react = -b0 / b_age
    age_cut_nonreact = -(b0 + b_nr) / b_age

    df = df.copy()
    df["pred"] = mod.predict(X)
    trad = (df["age"] < 65) & (df["nonreact"] == 0)
    model_inc = df["pred"] < 0.50
    both = trad & model_inc
    add_old = (~trad) & model_inc & (df["nonreact"] == 0)
    add_young = (~trad) & model_inc & (df["nonreact"] == 1)
    n_tot = len(df)
    n_trad, n_mod = int(trad.sum()), int(model_inc.sum())
    m_trad, m_mod = df.loc[trad, "mort"].mean(), df.loc[model_inc, "mort"].mean()
    m_old = df.loc[add_old, "mort"].mean() if add_old.any() else np.nan
    m_young = df.loc[add_young, "mort"].mean() if add_young.any() else np.nan
    print(
        f"[S02-tbi-sel] n={n_tot}，死亡 {int(df['mort'].sum())}（{df['mort'].mean():.1%}）；"
        f"系数 截距={b0:.3f}, age={b_age:.4f}, nonreact={b_nr:.3f}；"
        f"50% 风险年龄界值：有反应 {age_cut_react:.1f} 岁，无反应 {age_cut_nonreact:.1f} 岁；"
        f"传统标准纳入 {n_trad}（{n_trad/n_tot:.1%}，死亡率 {m_trad:.1%}）；"
        f"模型标准纳入 {n_mod}（{n_mod/n_tot:.1%}，死亡率 {m_mod:.1%}），"
        f"净增加 {n_mod - n_trad} 例（65-{age_cut_react:.0f} 岁有反应 {int(add_old.sum())} 例[死亡率 {m_old:.1%}]，"
        f"<{age_cut_nonreact:.0f} 岁无反应 {int(add_young.sum())} 例[死亡率 {m_young:.1%}]）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax = axes[0]
    age_grid = np.linspace(15, 86, 250)
    p_react = expit(b0 + b_age * age_grid)
    p_nonreact = expit(b0 + b_age * age_grid + b_nr)

    ax.axhspan(0, 0.50, color=sp.SKY, alpha=0.08, zorder=0)
    ax.plot(age_grid, p_react, color=sp.FOCAL, lw=1.7, label="至少一侧瞳孔有反应")
    ax.plot(age_grid, p_nonreact, color=sp.CONTRAST, lw=1.7, label="双侧瞳孔无反应")

    bins = [14, 25, 35, 45, 55, 65, 75, 100]
    for nr_val, colr in ((0, sp.FOCAL), (1, sp.CONTRAST)):
        sub = df[df["nonreact"] == nr_val].copy()
        sub["bin"] = pd.cut(sub["age"], bins=bins)
        g = sub.groupby("bin", observed=True).agg(age=("age", "mean"), mort=("mort", "mean"), n=("mort", "size"))
        g = g[g["n"] >= 15]
        ax.scatter(g["age"], g["mort"], s=16, color=colr, alpha=0.65, edgecolors="white", lw=0.4, zorder=3)

    seg_old = (age_grid >= 65) & (age_grid <= age_cut_react)
    ax.plot(age_grid[seg_old], p_react[seg_old], color=sp.GREEN, lw=3.2, zorder=4)
    seg_young = age_grid <= age_cut_nonreact
    ax.plot(age_grid[seg_young], p_nonreact[seg_young], color=sp.ORANGE, lw=3.2, zorder=4)

    ax.axhline(0.50, color=sp.INK2, ls="--", lw=0.85)
    ax.axvline(65, color=sp.INK2, ls=":", lw=0.85)
    ax.plot([age_cut_nonreact, age_cut_react], [0.50, 0.50], "o", color=sp.INK, ms=4.2, zorder=5)

    ax.annotate(
        f"无反应界值\n{age_cut_nonreact:.0f} 岁",
        xy=(age_cut_nonreact, 0.50),
        xytext=(age_cut_nonreact + 8.0, 0.31),
        ha="center",
        fontsize=6.5,
        color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.7),
    )
    ax.annotate(
        f"有反应界值\n{age_cut_react:.0f} 岁",
        xy=(age_cut_react, 0.50),
        xytext=(min(80.0, age_cut_react), 0.24),
        ha="center",
        fontsize=6.5,
        color=sp.FOCAL,
        arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.7),
    )
    ax.text(63.8, 0.04, "传统切点 65 岁", fontsize=6.4, color=sp.INK2, ha="right", va="bottom")
    ax.text(46.0, 0.525, "50% 风险阈值", fontsize=6.5, color=sp.INK2, ha="center")

    ax.set_xlim(14, 87)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("年龄（岁）")
    ax.set_ylabel("6 个月死亡概率")
    ax.legend(loc="upper left", fontsize=6.5)
    ax.set_title("预测死亡风险与 50% 等风险边界", loc="left")

    ax = axes[1]
    y_pos = [0.95, 0.0]
    h = 0.42
    n_both = int(both.sum())
    n_old = int(add_old.sum())
    n_young = int(add_young.sum())

    ax.barh(y_pos[0], n_trad, height=h, color=sp.FOCAL, label="两法均纳入")
    ax.barh(y_pos[1], n_both, height=h, color=sp.FOCAL)
    ax.barh(y_pos[1], n_young, left=n_both, height=h, color=sp.ORANGE, label=f"<{age_cut_nonreact:.0f} 岁无反应")
    ax.barh(y_pos[1], n_old, left=n_both + n_young, height=h, color=sp.GREEN, label=f"65-{age_cut_react:.0f} 岁有反应")

    ax.text(
        n_trad + n_tot * 0.025,
        y_pos[0],
        f"{n_trad} 例 ({n_trad/n_tot:.1%})\n死亡率 {m_trad:.1%}",
        va="center",
        fontsize=6.4,
        color=sp.INK,
    )
    ax.text(
        n_mod + n_tot * 0.025,
        y_pos[1],
        f"{n_mod} 例 ({n_mod/n_tot:.1%})\n死亡率 {m_mod:.1%}",
        va="center",
        fontsize=6.4,
        color=sp.INK,
    )
    ax.set_yticks(y_pos, ["传统标准\n(<65 岁且有反应)", "预后模型\n(预测风险 <50%)"])
    ax.set_xlim(0, n_tot * 1.48)
    ax.set_ylim(-0.50, 1.92)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"纳入试验的患者数（总计 n = {n_tot}）")
    ax.legend(loc="upper left", fontsize=6.1, ncol=2, columnspacing=0.9, handlelength=1.4)
    ax.set_title("纳入人数与死亡率对比", loc="left")

    fig.tight_layout()
    if save_stem is not None:
        sp.save(fig, save_stem)
    else:
        fig.canvas.draw()
        plt.close(fig)


def fig_tbi_sel():
    """2.4.2 节：TBI1 真实数据中传统切点入组与预后模型 50% 等风险边界对比。"""
    if os.environ.get("SUPFIG_SIM_ONLY") == "1":
        print("[S02-tbi-sel] 跳过（SUPFIG_SIM_ONLY=1，需在本机用原书 TBI1.csv 运行）")
        return
    try:
        raw = pd.read_csv(TBI_DATA)
    except (FileNotFoundError, PermissionError) as exc:
        print(f"[S02-tbi-sel] 跳过（未能读取 {TBI_DATA}: {exc}）")
        return

    print(f"[S02-tbi-sel] 读取 {TBI_DATA}，形状 {raw.shape}，列名 {list(raw.columns)}")
    if "pupil" in raw.columns:
        print(f"[S02-tbi-sel] pupil 分布：{raw['pupil'].value_counts(dropna=False).to_dict()}")
    if "mort" in raw.columns:
        print(f"[S02-tbi-sel] mort 分布：{raw['mort'].value_counts(dropna=False).to_dict()}")

    df = raw[["age", "pupil", "mort"]].dropna().copy()
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["mort"] = pd.to_numeric(df["mort"], errors="coerce")
    df = df.dropna().copy()
    df["nonreact"] = _parse_pupil_nonreact(df["pupil"])
    _plot_tbi_sel(df, OUT / "S02-tbi-sel")


def fig_covadj():
    """2.4.4 节：平衡 RCT 中 logistic 回归协变量校正的不可折叠性与样本量节省。"""
    gh_x, gh_w = np.polynomial.hermite.hermgauss(80)
    x_std = np.sqrt(2.0) * gh_x
    w_std = gh_w / np.sqrt(np.pi)

    p0_target = 0.25          # 对照组边际事件率固定为 25%
    beta_cond = np.log(0.70)  # 真实条件处理效应 OR = 0.70
    gammas = np.linspace(0.0, 2.55, 80)

    r2_nag, ratio_b, ratio_se, ratio_z, ss_red = [], [], [], [], []
    for g in gammas:
        alpha = brentq(lambda a: np.sum(w_std * expit(a + g * x_std)) - p0_target, -12.0, 12.0)
        p0_x = expit(alpha + g * x_std)
        p1_x = expit(alpha + beta_cond + g * x_std)
        p0 = float(np.sum(w_std * p0_x))
        p1 = float(np.sum(w_std * p1_x))

        b_unadj = float(logit(p1) - logit(p0))
        v_unadj = 2.0 / (p0 * (1.0 - p0)) + 2.0 / (p1 * (1.0 - p1))

        w0 = p0_x * (1.0 - p0_x)
        w1 = p1_x * (1.0 - p1_x)
        I00 = 0.5 * np.sum(w_std * (w0 + w1))
        I01 = 0.5 * np.sum(w_std * w1)
        I02 = 0.5 * np.sum(w_std * (w0 + w1) * x_std)
        I11 = 0.5 * np.sum(w_std * w1)
        I12 = 0.5 * np.sum(w_std * w1 * x_std)
        I22 = 0.5 * np.sum(w_std * (w0 + w1) * (x_std ** 2))
        info = np.array([[I00, I01, I02], [I01, I11, I12], [I02, I12, I22]])
        v_adj = float(np.linalg.inv(info)[1, 1])

        rb = abs(beta_cond) / abs(b_unadj)
        rse = np.sqrt(v_adj / v_unadj)
        rz = rb / rse
        red = 1.0 - 1.0 / (rz ** 2)

        ll0 = p0 * np.log(p0) + (1.0 - p0) * np.log(1.0 - p0)
        ll1 = float(np.sum(w_std * (p0_x * np.log(np.clip(p0_x, 1e-15, 1 - 1e-15))
                                    + (1.0 - p0_x) * np.log(np.clip(1.0 - p0_x, 1e-15, 1 - 1e-15)))))
        r2_cs = 1.0 - np.exp(-2.0 * (ll1 - ll0))
        r2_max = 1.0 - np.exp(2.0 * ll0)
        r2_nag.append(100.0 * r2_cs / r2_max)
        ratio_b.append(rb)
        ratio_se.append(rse)
        ratio_z.append(rz)
        ss_red.append(100.0 * red)

    r2_nag = np.array(r2_nag)
    ratio_b = np.array(ratio_b)
    ratio_se = np.array(ratio_se)
    ratio_z = np.array(ratio_z)
    ss_red = np.array(ss_red)

    def at_r2(arr, target):
        return float(np.interp(target, r2_nag, arr))

    b40, se40, z40 = at_r2(ratio_b, 40), at_r2(ratio_se, 40), at_r2(ratio_z, 40)
    print(
        f"[S02-covadj] 边际对照风险 25%，条件 OR=0.70："
        f"R^2=20% 时 |beta| 比值 {at_r2(ratio_b, 20):.2f}、SE 比值 {at_r2(ratio_se, 20):.2f}、"
        f"|Z| 比值 {at_r2(ratio_z, 20):.2f}、样本量减少 {at_r2(ss_red, 20):.1f}%；"
        f"R^2=30% 时 |beta| {at_r2(ratio_b, 30):.2f}、SE {at_r2(ratio_se, 30):.2f}、"
        f"|Z| {at_r2(ratio_z, 30):.2f}、样本量减少 {at_r2(ss_red, 30):.1f}%；"
        f"R^2=40% 时 |beta| {b40:.2f}、SE {se40:.2f}、|Z| {z40:.2f}、"
        f"样本量减少 {at_r2(ss_red, 40):.1f}%"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.95))

    # 左面板：两条不重叠曲线（|beta| 比值 vs SE 比值），中间绿色阴影表示 |Z| 增益
    ax = axes[0]
    mask = r2_nag <= 50.0
    ax.axhline(1.0, color=sp.LIGHT, ls=":", lw=0.9)
    ax.fill_between(r2_nag[mask], ratio_se[mask], ratio_b[mask], color=sp.GREEN, alpha=0.14)
    ax.plot(r2_nag[mask], ratio_b[mask], color=sp.FOCAL, lw=1.8, label="效应大小 $|\\beta|$ 比值")
    ax.plot(r2_nag[mask], ratio_se[mask], color=sp.CONTRAST, lw=1.7, ls="--", label="标准误 SE 比值")

    ax.plot(40, b40, "o", color=sp.FOCAL, ms=4.2, zorder=4)
    ax.plot(40, se40, "o", color=sp.CONTRAST, ms=4.2, zorder=4)
    ax.text(39.0, b40 + 0.055, f"{b40:.2f}", fontsize=6.8, color=sp.FOCAL, ha="center")
    ax.text(40.0, se40 - 0.075, f"{se40:.2f}", fontsize=6.8, color=sp.CONTRAST, ha="center")
    ax.annotate(
        "",
        xy=(40, b40 - 0.015),
        xytext=(40, se40 + 0.015),
        arrowprops=dict(arrowstyle="<->", color=sp.GREEN, lw=1.1),
    )
    ax.annotate(
        f"$|Z|$ 增至 {z40:.2f} 倍\n(1.43 / 1.20)",
        xy=(40, 0.5 * (b40 + se40)),
        xytext=(15.5, 1.38),
        fontsize=6.5,
        color=sp.GREEN,
        arrowprops=dict(arrowstyle="-", color=sp.GREEN, lw=0.75),
    )

    ax.set_xlim(0, 50)
    ax.set_ylim(0.95, 1.80)
    ax.set_xlabel("基线预后模型的 Nagelkerke $R^2$（%）")
    ax.set_ylabel("校正分析 / 未校正分析的比值")
    ax.legend(loc="upper left", fontsize=6.6)
    ax.set_title("效应增幅超过标准误增幅，$|Z|$ 增大", loc="left")

    # 右面板：样本量减少比例 vs 表 2.7 实证点
    ax = axes[1]
    ax.plot([0, 50], [0, 50], color=sp.INK2, ls="--", lw=1.0, label="线性回归（减少 $R^2$）")
    ax.plot(r2_nag[mask], ss_red[mask], color=sp.FOCAL, lw=1.8, label="logistic 回归（理论曲线）")

    tab27 = [
        (13, 12, "AMI: 年龄", (16.5, 4.5), "center"),
        (25, 19, "AMI: 17 因子", (30.5, 11.0), "center"),
        (30, 25, "TBI: 3 因子", (20.5, 32.5), "center"),
        (40, 30, "TBI: 7 因子", (41.0, 20.5), "center"),
    ]
    xs = [t[0] for t in tab27]
    ys = [t[1] for t in tab27]
    ax.scatter(xs, ys, color=sp.CONTRAST, s=28, zorder=5, label="原书表 2.7 实证结果")
    for xv, yv, txt, xytext, ha in tab27:
        ax.annotate(
            txt,
            xy=(xv, yv),
            xytext=xytext,
            ha=ha,
            va="center",
            fontsize=6.4,
            color=sp.CONTRAST,
            arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.65),
        )

    ax.set_xlim(0, 50)
    ax.set_ylim(0, 50)
    ax.set_xlabel("基线预后模型的 Nagelkerke $R^2$（%）")
    ax.set_ylabel("所需样本量减少比例（%）")
    ax.legend(loc="upper left", fontsize=6.5)
    ax.set_title("logistic 回归样本量节省略低于 $R^2$", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S02-covadj")


def fig_casemix(seed=2026):
    """2.4.10 节：模拟 10 家医院的粗死亡率排名与病例构成校正后 O/E 比排名对照。"""
    rng = np.random.default_rng(seed)
    # 3 家高危转诊医院（A-C，收治重症比例高）与 7 家一般医院（D-J）
    # (医院名, 是否高危转诊中心, 病例平均严重度 mu_x, 真实医疗质量效应 delta_h [负值表示质量更优])
    hospitals = [
        ("医院 A", True, 0.95, -0.52),
        ("医院 B", True, 0.80, -0.35),
        ("医院 C", True, 0.70, 0.18),
        ("医院 D", False, -0.55, 0.50),
        ("医院 E", False, -0.45, 0.32),
        ("医院 F", False, -0.30, 0.10),
        ("医院 G", False, -0.15, 0.00),
        ("医院 H", False, -0.05, -0.10),
        ("医院 I", False, -0.25, -0.15),
        ("医院 J", False, 0.10, -0.22),
    ]
    n_per = 400
    alpha0, beta_x = -1.85, 1.05

    dfs = []
    for name, is_ref, mu_x, delta in hospitals:
        x = rng.normal(mu_x, 1.0, n_per)
        p_true = expit(alpha0 + beta_x * x + delta)
        y = rng.binomial(1, p_true)
        dfs.append(pd.DataFrame({"hosp": name, "ref": is_ref, "x": x, "y": y}))
    df = pd.concat(dfs, ignore_index=True)

    # 合并拟合基线风险预测模型（不含医院变量）以校正病例构成
    X = sm.add_constant(df[["x"]], has_constant="add")
    mod = sm.Logit(df["y"], X).fit(disp=0)
    df["p_hat"] = mod.predict(X)

    rows = []
    for name, is_ref, _, _ in hospitals:
        sub = df[df["hosp"] == name]
        O = int(sub["y"].sum())
        E = float(sub["p_hat"].sum())
        crude = O / len(sub)
        oe = O / E
        lo = (0.5 * chi2.ppf(0.025, 2 * O) / E) if O > 0 else 0.0
        hi = 0.5 * chi2.ppf(0.975, 2 * (O + 1)) / E
        rows.append({"hosp": name, "ref": is_ref, "n": len(sub), "O": O, "E": E,
                     "crude": crude, "oe": oe, "lo": lo, "hi": hi})
    res = pd.DataFrame(rows)
    res["rank_crude"] = res["crude"].rank(method="first").astype(int)
    res["rank_oe"] = res["oe"].rank(method="first").astype(int)

    overall_mort = df["y"].mean()
    print(f"[S02-casemix] 10 家医院共 n={len(df)}（每院 {n_per} 例），总死亡 {int(df['y'].sum())}（{overall_mort:.1%}）")
    for _, r in res.sort_values("rank_crude").iterrows():
        tag = "重症多" if r["ref"] else "一般"
        print(
            f"[S02-casemix] {r['hosp']}({tag}): 粗死亡率 {r['crude']:.1%} (第{int(r['rank_crude'])}名) -> "
            f"O/E={r['oe']:.2f} [95% CI {r['lo']:.2f}-{r['hi']:.2f}] (第{int(r['rank_oe'])}名), "
            f"O={int(r['O'])}, E={r['E']:.1f}"
        )

    left_df = res.sort_values("rank_crude").reset_index(drop=True)
    right_df = res.sort_values("rank_oe").reset_index(drop=True)
    y_vals = np.arange(len(res) - 1, -1, -1)
    left_y = {r["hosp"]: y_vals[i] for i, r in left_df.iterrows()}
    right_y = {r["hosp"]: y_vals[i] for i, r in right_df.iterrows()}

    # 4 列布局：第 3 列为空白间距列，彻底避免中间连线端点与右侧 y 轴标签重叠
    fig = plt.figure(figsize=(6.8, 3.45))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 0.44, 0.36, 1.22], wspace=0.04)
    ax_left = fig.add_subplot(gs[0, 0])
    ax_mid = fig.add_subplot(gs[0, 1])
    ax_right = fig.add_subplot(gs[0, 3])

    # 左面板：粗死亡率
    ax = ax_left
    ax.axvline(100 * overall_mort, color=sp.INK2, ls="--", lw=0.85, zorder=2)
    for i, r in left_df.iterrows():
        yv = y_vals[i]
        colr = sp.CONTRAST if r["ref"] else sp.FOCAL
        ax.barh(yv, 100 * r["crude"], height=0.58, color=colr, alpha=0.85, zorder=3)
        ax.text(
            100 * r["crude"] + 0.6,
            yv,
            f"{r['crude']:.1%}",
            va="center",
            fontsize=6.6,
            color=sp.INK,
            bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85),
            zorder=4,
        )
    ax.text(100 * overall_mort + 0.5, 9.6, f"总体 {overall_mort:.1%}", fontsize=6.4, color=sp.INK2, va="bottom")
    ax.set_yticks(y_vals, [f"{int(r['rank_crude'])}. {r['hosp']}" for _, r in left_df.iterrows()], fontsize=7)
    ax.set_xlim(0, max(100 * left_df["crude"]) + 7.5)
    ax.set_ylim(-0.65, 10.15)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("粗死亡率（%）")
    ax.set_title("未校正：粗死亡率排名", loc="left")

    # 中间通道：排名连线
    ax = ax_mid
    for _, r in res.iterrows():
        h = r["hosp"]
        colr = sp.CONTRAST if r["ref"] else sp.LIGHT
        lw = 1.65 if r["ref"] else 0.9
        zord = 3 if r["ref"] else 1
        ax.plot([0, 1], [left_y[h], right_y[h]], color=colr, lw=lw, zorder=zord)
        ax.scatter([0, 1], [left_y[h], right_y[h]], s=15, color=colr, zorder=zord + 1)
    ax.set_xlim(-0.10, 1.10)
    ax.set_ylim(-0.65, 10.15)
    ax.axis("off")
    ax.set_title("排名变动", loc="center")

    # 右面板：病例构成校正后 O/E 比及 95% CI
    ax = ax_right
    ax.axvline(1.0, color=sp.INK2, ls="--", lw=0.85, zorder=1)
    for i, r in right_df.iterrows():
        yv = y_vals[i]
        colr = sp.CONTRAST if r["ref"] else sp.FOCAL
        ax.errorbar(
            r["oe"], yv,
            xerr=[[r["oe"] - r["lo"]], [r["hi"] - r["oe"]]],
            fmt="o", ms=4.2, color=colr, capsize=2.2, lw=1.2, zorder=3
        )
    ax.set_yticks(y_vals, [f"{int(r['rank_oe'])}. {r['hosp']}" for _, r in right_df.iterrows()], fontsize=7)
    ax.set_xlim(0.38, max(right_df["hi"]) + 0.12)
    ax.set_ylim(-0.65, 10.15)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("观测-期望比 O/E（95% CI）")
    ax.set_title("病例构成校正后排名", loc="left")

    handles = [
        Line2D([0], [0], color=sp.CONTRAST, marker="o", ms=4.5, lw=1.6, label="重症比例高的医院（A-C）"),
        Line2D([0], [0], color=sp.FOCAL, marker="o", ms=4.5, lw=1.6, label="一般病例构成医院（D-J）"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.52, -0.02))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.89, bottom=0.20)
    sp.save(fig, OUT / "S02-casemix")


if __name__ == "__main__":
    fig_thresh()
    fig_subgrp()
    fig_tbi_sel()
    fig_covadj()
    fig_casemix()
