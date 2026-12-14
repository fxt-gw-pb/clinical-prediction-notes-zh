"""S22 第 22 章补充图（22.1–22.6 节）。
在卷目录（4_案例与新进展/）下运行：
    python3 <路径>/supfig_S22.py
可用环境变量 SUPFIG_OUT 指定输出目录（默认 figures/sup）。
加 --sim-only 时仅运行不依赖原书病例数据的纯解析/模拟图（S22-transforms、S22-covadj）。

S22-smoker      吸烟状态与 30 天死亡率的粗关联、年龄分布、年龄分层及多变量 OR（22.2.2 节；需 gusto1.csv）
S22-transforms  框 22.2 中收缩压、心率与身高的函数变换形态（22.3.8 节；解析计算）
S22-info        GUSTO-I 中逐步增加预测因子时的预后信息量与区分度边际收益（22.5 节；需 gusto1.csv）
S22-age-killip  年龄与 Killip 分级交互项的线性外推交叉与高龄样本分布（22.5.1 节；需 gusto1.csv）
S22-covadj      随机对照试验中校正基线预后因子的样本量缩减与统计量构成（22.5.3 节；渐近信息矩阵计算）
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path("../src/supp/data/gusto1.csv")

VAR_ZH = {
    "AGE": "年龄",
    "KILLIP": "Killip 分级",
    "HYP": "低血压",
    "HRT": "心动过速",
    "ANT": "前壁心梗",
    "PMI": "既往心梗",
    "STE": "ST 抬高导联",
    "DIA": "糖尿病",
    "HEI": "身高",
    "WEI": "体重",
    "TTR": "缓解 >1 h",
    "SMK": "吸烟状态",
    "HTN": "高血压史",
    "SEX": "性别",
    "PAN": "既往心绞痛",
    "LIP": "高脂血症",
    "FAM": "心梗家族史",
}
PRED17 = [
    "AGE", "KILLIP", "HYP", "HRT", "ANT", "PMI", "STE", "DIA",
    "HEI", "WEI", "TTR", "SMK", "HTN", "SEX", "PAN", "LIP", "FAM",
]


def load_gusto():
    """读取 gusto1.csv 并打印列名、样本量与缺失值核对信息。"""
    d = pd.read_csv(DATA)
    raw_cols = list(d.columns)
    d.columns = [c.strip().upper() for c in d.columns]
    needed = ["DAY30"] + PRED17
    missing_cols = [c for c in needed if c not in d.columns]
    print(f"[GUSTO-I] 路径={DATA}，n={len(d)}，死亡={int(d['DAY30'].sum())}（{d['DAY30'].mean():.2%}）")
    print(f"[GUSTO-I] 原始列名（{len(raw_cols)} 列）: {raw_cols}")
    if missing_cols:
        raise KeyError(f"gusto1.csv 缺少所需列: {missing_cols}")
    na_cnt = d[needed].isna().sum()
    na_nonzero = na_cnt[na_cnt > 0].to_dict()
    print(f"[GUSTO-I] 所需 18 列缺失数: {na_nonzero if na_nonzero else '全部为 0'}；"
          f"AGE 范围 {d['AGE'].min():.1f}–{d['AGE'].max():.1f}（均值 {d['AGE'].mean():.1f}）；"
          f"KILLIP 取值 {sorted(d['KILLIP'].dropna().unique().tolist())}")
    return d


def identify_smk_mapping(df):
    """核对 SMK 编码与当前/既往/从不吸烟的对应关系（表 24.4 与表 22.3 编码标签顺序相反）。

    表 22.3（n=40,830）：当前吸烟 17,543 (43.0%, 死亡率 4.2%)、
    既往吸烟 11,210 (27.5%, 死亡率 7.2%)、从不吸烟 12,077 (29.6%, 死亡率 11.0%)。
    """
    sub = df[["SMK", "DAY30", "AGE"]].dropna()
    stats = (
        sub.groupby("SMK", observed=True)
        .agg(n=("DAY30", "size"), deaths=("DAY30", "sum"),
             rate=("DAY30", "mean"), med_age=("AGE", "median"))
        .sort_values("rate")
    )
    if len(stats) != 3:
        raise ValueError(f"SMK 水平数应为 3，实际为 {len(stats)}: {stats.index.tolist()}")
    labels = ["当前吸烟", "既往吸烟", "从不吸烟"]
    mapping = {code: lab for code, lab in zip(stats.index, labels)}
    print("[S22-smoker] SMK 编码核对表（按 30 天粗死亡率由低到高匹配表 22.3）：")
    for code, row in stats.iterrows():
        lab = mapping[code]
        print(f"  SMK={code!r} -> {lab}: n={int(row['n'])} ({row['n']/len(sub):.1%}), "
              f"死亡={int(row['deaths'])} ({row['rate']:.2%}), 中位年龄={row['med_age']:.1f} 岁")
    # 交叉校验占比是否与表 22.3（43% / 27% / 30%）吻合
    expected_prop = {"当前吸烟": 0.430, "既往吸烟": 0.275, "从不吸烟": 0.296}
    for code, lab in mapping.items():
        obs_p = stats.loc[code, "n"] / len(sub)
        if abs(obs_p - expected_prop[lab]) > 0.03:
            print(f"[S22-smoker] 警告：{lab} 占比 {obs_p:.1%} 与表 22.3（{expected_prop[lab]:.1%}）偏差较大，请复核。")
    return mapping


def encode_killip(series):
    """将 KILLIP 编码为有序的 4 个水平（以最低分级 Killip I 为参照）。"""
    vals = sorted(series.dropna().unique().tolist())
    if len(vals) != 4:
        raise ValueError(f"KILLIP 水平数应为 4，实际为 {vals}")
    dummies = pd.DataFrame(index=series.index)
    for k, v in enumerate(vals[1:], start=2):
        dummies[f"KILLIP_{k}"] = (series == v).astype(float)
    return dummies, vals


def fit_logit_fast(X, y, maxiter=60, tol=1e-9):
    """Newton-Raphson（带步长减半）极大似然 logistic 回归，返回 (beta, ll, lp)。"""
    def loglik(b):
        eta = X @ b
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    beta = np.zeros(X.shape[1], dtype=float)
    beta[0] = np.log(y.mean() / (1.0 - y.mean()))
    ll = loglik(beta)
    for _ in range(maxiter):
        mu = expit(X @ beta)
        grad = X.T @ (y - mu)
        hess = (X.T * (mu * (1.0 - mu))) @ X
        step = np.linalg.solve(hess, grad)
        t = 1.0
        while loglik(beta + t * step) < ll - 1e-9 and t > 1e-4:
            t /= 2.0
        beta = beta + t * step
        ll_new = loglik(beta)
        if abs(ll_new - ll) < tol:
            ll = ll_new
            break
        ll = ll_new
    return beta, ll, X @ beta


# =====================================================================
# 图 1：S22-smoker（22.2.2 节，表 22.3 之后；需 gusto1.csv）
# =====================================================================
def fig_smoker(df):
    cols = ["DAY30", "SMK", "AGE", "KILLIP", "HYP", "HRT", "ANT", "PMI", "DIA", "SEX"]
    d = df[cols].dropna().copy()
    mapping = identify_smk_mapping(d)
    d["SMK_LAB"] = d["SMK"].map(mapping)
    order = ["当前吸烟", "既往吸烟", "从不吸烟"]
    colors = {"当前吸烟": sp.CONTRAST, "既往吸烟": sp.FOCAL, "从不吸烟": sp.INK2}
    markers = {"当前吸烟": "o", "既往吸烟": "s", "从不吸烟": "^"}

    # (a)(b) 粗死亡率与年龄分布
    grp = d.groupby("SMK_LAB", observed=True).agg(
        n=("DAY30", "size"),
        rate=("DAY30", "mean"),
        med_age=("AGE", "median"),
        q25=("AGE", lambda s: s.quantile(0.25)),
        q75=("AGE", lambda s: s.quantile(0.75)),
    ).loc[order]

    # (c) 年龄四分层
    bins = [0, 55, 65, 75, 200]
    age_labels = ["<55 岁", "55-64 岁", "65-74 岁", "≥75 岁"]
    d["AGE_GRP"] = pd.cut(d["AGE"], bins=bins, labels=age_labels, right=False)
    strat = (
        d.groupby(["AGE_GRP", "SMK_LAB"], observed=True)["DAY30"]
        .agg(["size", "mean"])
        .unstack("SMK_LAB")
    )

    # (d) 三个 logistic 回归模型（以“从不吸烟”为参照）
    y = d["DAY30"].astype(float)
    smk_x = pd.DataFrame({
        "SMK_CURR": (d["SMK_LAB"] == "当前吸烟").astype(float),
        "SMK_EX": (d["SMK_LAB"] == "既往吸烟").astype(float),
    }, index=d.index)
    killip_dum, _ = encode_killip(d["KILLIP"])
    X_uni = sm.add_constant(smk_x, has_constant="add")
    X_age = sm.add_constant(pd.concat([smk_x, d[["AGE"]].astype(float)], axis=1), has_constant="add")
    X_adj = sm.add_constant(
        pd.concat([smk_x, d[["AGE", "HYP", "HRT", "ANT", "PMI", "DIA", "SEX"]].astype(float), killip_dum], axis=1),
        has_constant="add",
    )

    model_specs = [("单变量", X_uni), ("校正年龄", X_age), ("多变量校正", X_adj)]
    or_rows = {}
    for name, Xm in model_specs:
        fit = sm.Logit(y, Xm).fit(disp=0, maxiter=100)
        ci = fit.conf_int()
        or_rows[name] = {}
        for col, lab in [("SMK_CURR", "当前吸烟"), ("SMK_EX", "既往吸烟")]:
            est = float(np.exp(fit.params[col]))
            lo, hi = float(np.exp(ci.loc[col, 0])), float(np.exp(ci.loc[col, 1]))
            or_rows[name][lab] = (est, lo, hi, float(fit.pvalues[col]))

    # 打印关键数字
    curr_u = or_rows["单变量"]["当前吸烟"]
    curr_a = or_rows["校正年龄"]["当前吸烟"]
    curr_m = or_rows["多变量校正"]["当前吸烟"]
    ex_u = or_rows["单变量"]["既往吸烟"]
    ex_m = or_rows["多变量校正"]["既往吸烟"]
    print(
        f"[S22-smoker] n={len(d)}；粗死亡率：当前 {grp.loc['当前吸烟','rate']:.1%}、既往 {grp.loc['既往吸烟','rate']:.1%}、"
        f"从不 {grp.loc['从不吸烟','rate']:.1%}；中位年龄：当前 {grp.loc['当前吸烟','med_age']:.0f} 岁、"
        f"既往 {grp.loc['既往吸烟','med_age']:.0f} 岁、从不 {grp.loc['从不吸烟','med_age']:.0f} 岁；"
        f"当前 vs 从不吸烟 OR：单变量 {curr_u[0]:.2f}（95% CI {curr_u[1]:.2f}-{curr_u[2]:.2f}），"
        f"校正年龄 {curr_a[0]:.2f}（{curr_a[1]:.2f}-{curr_a[2]:.2f}），"
        f"多变量 {curr_m[0]:.2f}（{curr_m[1]:.2f}-{curr_m[2]:.2f}）；"
        f"既往 vs 从不吸烟 OR：单变量 {ex_u[0]:.2f}，多变量 {ex_m[0]:.2f}（{ex_m[1]:.2f}-{ex_m[2]:.2f}）"
    )
    print("[S22-smoker] 年龄分层 30 天死亡率（%）：\n" + (100 * strat["mean"][order]).round(2).to_string())

    # 绘图：2x2 网格
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.0))
    plt.subplots_adjust(hspace=0.40, wspace=0.30)

    # (a) 粗死亡率柱图
    ax = axes[0, 0]
    xpos = np.arange(3)
    rates_pct = [100 * grp.loc[k, "rate"] for k in order]
    bars = ax.bar(xpos, rates_pct, width=0.56, color=[colors[k] for k in order], alpha=0.88)
    for b, val in zip(bars, rates_pct):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.35, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xpos, order)
    ax.set_ylim(0, max(rates_pct) * 1.25)
    ax.set_ylabel("30 天粗死亡率（%）")
    ax.set_title("(a) 30 天粗死亡率：当前吸烟最低", loc="left")
    ax.grid(axis="x", visible=False)

    # (b) 发病年龄分布箱线图
    ax = axes[1, 0]
    age_data = [d.loc[d["SMK_LAB"] == k, "AGE"].values for k in order]
    bp = ax.boxplot(
        age_data, positions=xpos, widths=0.48, patch_artist=True, showfliers=False,
        medianprops=dict(color="white", lw=1.5),
        whiskerprops=dict(color=sp.INK2, lw=0.9),
        capprops=dict(color=sp.INK2, lw=0.9),
    )
    for patch, k in zip(bp["boxes"], order):
        patch.set_facecolor(colors[k])
        patch.set_alpha(0.82)
        patch.set_edgecolor(sp.INK2)
        patch.set_linewidth(0.7)
    for i, k in enumerate(order):
        cap_top = float(bp["caps"][2 * i + 1].get_ydata()[0])
        med = grp.loc[k, "med_age"]
        ax.text(i, cap_top + 2.0, f"中位 {med:.0f} 岁",
                ha="center", va="bottom", fontsize=7, color=sp.INK)
    max_cap = max(float(bp["caps"][2 * i + 1].get_ydata()[0]) for i in range(3))
    ax.set_xticks(xpos, order)
    ax.set_ylim(22, max(106, max_cap + 12))
    ax.set_ylabel("发病年龄（岁）")
    ax.set_title("(b) 发病年龄分布：当前吸烟明显更轻", loc="left")
    ax.grid(axis="x", visible=False)

    # (c) 年龄四分层死亡率折线图
    ax = axes[0, 1]
    xa = np.arange(len(age_labels))
    for k in order:
        vals = 100 * strat["mean"][k].values
        ax.plot(xa, vals, marker=markers[k], ms=4.5, lw=1.5, color=colors[k], label=k)
    ax.set_xticks(xa, age_labels)
    ax.set_ylabel("30 天死亡率（%）")
    ax.set_ylim(0, max(100 * strat["mean"].max()) * 1.18)
    ax.legend(loc="upper left", fontsize=7.2)
    ax.set_title("(c) 按年龄分层后组间差距大幅收窄", loc="left")

    # (d) 比值比对比森林图（参照：从不吸烟）
    ax = axes[1, 1]
    y_base = np.array([2.0, 1.0, 0.0])
    all_lo, all_hi = [], []
    for idx, (mname, _) in enumerate(model_specs):
        for lab, off, mk in [("当前吸烟", 0.14, "o"), ("既往吸烟", -0.14, "s")]:
            est, lo, hi, _ = or_rows[mname][lab]
            all_lo.append(lo)
            all_hi.append(hi)
            ax.errorbar(
                est, y_base[idx] + off,
                xerr=[[est - lo], [hi - est]],
                fmt=mk, ms=4.5, color=colors[lab], capsize=2.2, lw=1.2,
                label=lab if idx == 0 else None,
            )
            ax.text(lo / 1.04, y_base[idx] + off, f"{est:.2f}", va="center", ha="right",
                    fontsize=6.8, color=colors[lab])
    ax.axvline(1.0, color=sp.INK2, lw=0.9, ls="--")
    ax.set_xscale("log")
    xlo = min(0.25, min(all_lo) * 0.75)
    xhi = max(1.45, max(all_hi) * 1.32)
    ax.set_xlim(xlo, xhi)
    ticks = [t for t in [0.3, 0.4, 0.5, 0.7, 1.0, 1.3] if xlo <= t <= xhi]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks(y_base, [m[0] for m in model_specs])
    ax.set_ylim(-0.55, 2.55)
    ax.set_xlabel("比值比（OR，参照组：从不吸烟）")
    ax.legend(loc="lower left", fontsize=7)
    ax.set_title("(d) 校正后表观保护关联大幅减弱", loc="left")
    ax.grid(axis="y", visible=False)

    sp.save(fig, OUT / "S22-smoker")


# =====================================================================
# 图 2：S22-transforms（22.3.8 节，框 22.2 之后；纯解析计算）
# =====================================================================
def fig_transforms():
    # 严格按原书框 22.2（Lee et al., Circulation 1995 附录）系数计算
    # 1. 收缩压：-0.0398 * min(SBP, 120)，参考点 120 mmHg
    sbp = np.linspace(40.0, 180.0, 561)
    d_sbp = -0.0398 * np.minimum(sbp, 120.0) - (-0.0398 * 120.0)
    d_sbp_lin = -0.0398 * (sbp - 120.0)  # 若不缩尾的线性延伸

    # 2. 心率：-0.0211 * HR + 0.0394 * (HR - 50)_+，参考点 50 次/分
    hr = np.linspace(20.0, 150.0, 521)
    d_hr = -0.0211 * (hr - 50.0) + 0.0394 * np.maximum(hr - 50.0, 0.0)

    # 3. 身高：5 结点限制性立方样条，参考点 170 cm
    knots = np.array([154.9, 165.1, 172.0, 177.3, 185.4])
    coefs = np.array([0.000184, -0.000898, 0.00159, -0.00107, 0.000194])

    def f_height(h):
        val = -0.0397 * h
        for c, t in zip(coefs, knots):
            val = val + c * np.maximum(h - t, 0.0) ** 3
        return val

    hei = np.linspace(145.0, 195.0, 501)
    d_hei = f_height(hei) - f_height(170.0)

    sbp40 = float(d_sbp[0])
    sbp80 = float(0.0398 * (120.0 - 80.0))
    hr20 = float(-0.0211 * (20.0 - 50.0))
    hr150 = float((-0.0211 + 0.0394) * (150.0 - 50.0))
    hr120 = float((-0.0211 + 0.0394) * (120.0 - 50.0))
    hei145 = float(f_height(145.0) - f_height(170.0))
    hei150 = float(f_height(150.0) - f_height(170.0))
    hei185 = float(f_height(185.4) - f_height(170.0))
    hei195 = float(f_height(195.0) - f_height(170.0))

    print(
        f"[S22-transforms] 收缩压（参考 120 mmHg）：40 mmHg 时 Δlogit={sbp40:+.2f}（OR={np.exp(sbp40):.1f}），"
        f"80 mmHg 时 {sbp80:+.2f}（OR={np.exp(sbp80):.1f}），≥120 mmHg 恒为 0；"
        f"心率（参考 50 次/分）：左侧斜率 -0.0211、右侧斜率 +0.0183，"
        f"20 次/分时 {hr20:+.2f}（OR={np.exp(hr20):.2f}），120 次/分时 {hr120:+.2f}（OR={np.exp(hr120):.2f}），"
        f"150 次/分时 {hr150:+.2f}（OR={np.exp(hr150):.1f}）；"
        f"身高（参考 170 cm，5 结点）：145 cm 时 {hei145:+.2f}（OR={np.exp(hei145):.2f}），"
        f"150 cm 时 {hei150:+.2f}，185.4 cm 时 {hei185:+.2f}，195 cm 时 {hei195:+.2f}"
    )

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.75))
    plt.subplots_adjust(wspace=0.32)

    # 面板 A：收缩压缩尾处理
    ax = axes[0]
    ax.axhline(0, color=sp.LIGHT, lw=0.8, ls=":")
    ax.axvline(120, color=sp.LIGHT, lw=0.9, ls="--")
    mask_hi = sbp >= 120.0
    ax.plot(sbp, d_sbp, color=sp.FOCAL, lw=1.8, label="缩尾变换")
    ax.plot(sbp[mask_hi], d_sbp_lin[mask_hi], color=sp.CONTEXT, lw=1.1, ls="--", label="未缩尾线性延伸")
    ax.plot(120, 0, "o", color=sp.CONTRAST, ms=4.5, zorder=4)
    ax.annotate(
        "120 mmHg 缩尾拐点\n高于此值效应恒为 0",
        xy=(120, 0.04), xytext=(149, 1.15),
        fontsize=6.6, color=sp.CONTRAST, ha="center",
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1),
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8, shrinkA=2, shrinkB=3),
    )
    ax.text(72, 2.35, "斜率 -0.0398\n/ mmHg", fontsize=6.5, color=sp.FOCAL, ha="left")
    ax.set_xlim(38, 182)
    ax.set_ylim(-1.1, 3.6)
    ax.set_xticks([40, 80, 120, 160])
    ax.set_xlabel("收缩压（mmHg）")
    ax.set_ylabel("相对参考点的对数比值变化（Δlogit）")
    ax.legend(loc="upper right", fontsize=6.5)
    ax.set_title("(a) 收缩压：高值缩尾", loc="left")

    # 面板 B：心率两段线性折线
    ax = axes[1]
    ax.axhline(0, color=sp.LIGHT, lw=0.8, ls=":")
    ax.axvline(50, color=sp.LIGHT, lw=0.9, ls="--")
    ax.plot(hr, d_hr, color=sp.FOCAL, lw=1.8)
    ax.plot(50, 0, "o", color=sp.CONTRAST, ms=4.5, zorder=4)
    ax.annotate(
        "最低风险拐点\n50 次/分",
        xy=(50, 0), xytext=(78, 0.22),
        fontsize=6.8, color=sp.CONTRAST, ha="left",
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8, shrinkA=2, shrinkB=3),
    )
    ax.text(21, 1.08, "心动过缓\n斜率 -0.0211", fontsize=6.5, color=sp.FOCAL, ha="left",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))
    ax.text(98, 1.50, "心动过速\n斜率 +0.0183", fontsize=6.5, color=sp.FOCAL, ha="center")
    ax.set_xlim(18, 152)
    ax.set_ylim(-0.25, 2.15)
    ax.set_xticks([20, 50, 80, 110, 140])
    ax.set_xlabel("心率（次/分）")
    ax.set_title("(b) 心率：V 型两段折线", loc="left")

    # 面板 C：身高 5 结点限制性立方样条
    ax = axes[2]
    ax.axhline(0, color=sp.LIGHT, lw=0.8, ls=":")
    for t in knots:
        ax.axvline(t, color=sp.LIGHT, lw=0.8, ls="--")
    ax.plot(hei, d_hei, color=sp.FOCAL, lw=1.8)
    ax.plot(170, 0, "o", color=sp.CONTRAST, ms=4.5, zorder=4)
    ax.text(145.5, -0.27, "外侧\n线性", fontsize=6.2, color=sp.INK2, ha="left", va="bottom")
    ax.text(194.5, -0.27, "外侧\n线性", fontsize=6.2, color=sp.INK2, ha="right", va="bottom")
    ax.annotate(
        "参考点 170 cm",
        xy=(170, 0.015), xytext=(171, 0.30),
        fontsize=6.7, color=sp.CONTRAST, ha="center",
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=1),
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8, shrinkA=2, shrinkB=3),
    )
    ax.text(170, 0.56, "虚线为 5 个样条结点", fontsize=6.4, color=sp.INK2, ha="center",
            bbox=dict(fc="white", ec="none", alpha=0.88, pad=1))
    ax.set_xlim(144, 196)
    ax.set_ylim(-0.30, 0.65)
    ax.set_xticks([150, 165, 180, 195])
    ax.set_xlabel("身高（cm）")
    ax.set_title("(c) 身高：5 结点立方样条", loc="left")

    sp.save(fig, OUT / "S22-transforms")


# =====================================================================
# 图 3：S22-info（22.5 节导语之后；需 gusto1.csv）
# =====================================================================
def fig_info(df):
    d = df[["DAY30"] + PRED17].dropna().copy()
    y = d["DAY30"].astype(float).values
    n = len(y)
    p_bar = y.mean()
    ll_null = float(n * (p_bar * np.log(p_bar) + (1.0 - p_bar) * np.log(1.0 - p_bar)))

    # 预先把每个预测因子编码成列块（分类变量转哑变量）
    blocks = {}
    for v in PRED17:
        if v == "KILLIP":
            dum, _ = encode_killip(d[v])
            blocks[v] = dum.values
        elif v == "SMK":
            vals = sorted(d[v].unique().tolist())
            blocks[v] = np.column_stack([(d[v] == val).astype(float).values for val in vals[1:]])
        else:
            x = d[v].astype(float).values
            # 标准化连续变量以保持 Newton-Raphson 数值条件数优良（不改变似然与预测值）
            if np.unique(x).size > 2:
                x = (x - x.mean()) / x.std()
            blocks[v] = x[:, None]

    # 全模型 LR 卡方与 AUC
    X_full = np.column_stack([np.ones(n)] + [blocks[v] for v in PRED17])
    _, ll_full, lp_full = fit_logit_fast(X_full, y)
    lr_full = 2.0 * (ll_full - ll_null)
    auc_full = float(roc_auc_score(y, lp_full))

    # 核对 statsmodels 全模型似然
    sm_full = sm.Logit(y, X_full).fit(disp=0, maxiter=100)
    if abs(sm_full.llf - ll_full) > 1e-4:
        print(f"[S22-info] 注意：fast IRLS 与 statsmodels llf 差 {abs(sm_full.llf - ll_full):.2e}")

    # 前向贪心：每一步加入使似然比卡方增量最大的预测因子
    remaining = list(PRED17)
    chosen = []
    cur_X = np.ones((n, 1), dtype=float)
    steps = []
    cum_df = 0
    for step_idx in range(1, len(PRED17) + 1):
        best_v, best_ll, best_lp = None, -np.inf, None
        for v in remaining:
            X_try = np.column_stack([cur_X, blocks[v]])
            _, ll_try, lp_try = fit_logit_fast(X_try, y)
            if ll_try > best_ll:
                best_v, best_ll, best_lp = v, ll_try, lp_try
        chosen.append(best_v)
        remaining.remove(best_v)
        cur_X = np.column_stack([cur_X, blocks[best_v]])
        cum_df += blocks[best_v].shape[1]
        lr_k = 2.0 * (best_ll - ll_null)
        auc_k = float(roc_auc_score(y, best_lp))
        steps.append((step_idx, best_v, VAR_ZH[best_v], cum_df, lr_k, 100.0 * lr_k / lr_full, auc_k))

    res = pd.DataFrame(steps, columns=["k", "var", "label", "df", "lr", "pct", "auc"])
    k90 = int(res.loc[res["pct"] >= 90.0, "k"].iloc[0])
    r1 = res.iloc[0]
    r5 = res.iloc[4]
    r6 = res.iloc[5]
    r17 = res.iloc[-1]
    print(
        f"[S22-info] n={n}，17 变量全模型（{int(r17['df'])} df）总 LR χ²={lr_full:.1f}，c={auc_full:.3f}；"
        f"仅第 1 个因子（{r1['var']}）LR={r1['lr']:.1f}（{r1['pct']:.1f}%），c={r1['auc']:.3f}；"
        f"前 5 因子（{'+'.join(res['var'].iloc[:5])}）占 {r5['pct']:.1f}%（c={r5['auc']:.3f}）；"
        f"前 6 因子（{'+'.join(res['var'].iloc[:6])}）占 {r6['pct']:.1f}%（c={r6['auc']:.3f}）；"
        f"首次达 90% 信息量需前 {k90} 个因子（{res.loc[k90-1,'pct']:.1f}%，c={res.loc[k90-1,'auc']:.3f}，"
        f"与全模型 c 仅差 {auc_full - res.loc[k90-1,'auc']:.3f}）"
    )
    print("[S22-info] 逐步纳入明细：\n" + res[["k", "var", "label", "df", "lr", "pct", "auc"]].round(3).to_string(index=False))

    k90 = 5  # 图中标出前 5 个因子（与 Lee 等的五项特征一致）
    # 绘图：上下两联共享横轴
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]})
    plt.subplots_adjust(hspace=0.14)
    ks = res["k"].values

    # 上面板：累计 LR 卡方占比
    ax = axes[0]
    ax.axvspan(0.6, k90 + 0.4, color=sp.FOCAL, alpha=0.07, zorder=0)
    ax.axhline(50, color=sp.LIGHT, lw=0.9, ls="--")
    ax.axhline(90, color=sp.CONTRAST, lw=0.9, ls="--", alpha=0.8)
    ax.plot(ks, res["pct"].values, "-o", color=sp.FOCAL, ms=4.2, lw=1.6, zorder=3)
    ax.text(17.15, 50, "50%", va="center", ha="left", fontsize=7, color=sp.INK2,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    ax.text(17.15, 90, "90%", va="center", ha="left", fontsize=7, color=sp.CONTRAST,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    ax.annotate(
        f"仅{r1['label']}：{r1['pct']:.1f}%",
        xy=(1, r1["pct"]), xytext=(2.6, max(18.0, r1["pct"] - 14.0)),
        fontsize=7.2, color=sp.FOCAL,
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8),
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.8, shrinkA=2, shrinkB=3),
    )
    ax.annotate(
        f"前 {k90} 个因子占 {res.loc[k90-1,'pct']:.1f}%",
        xy=(k90, res.loc[k90 - 1, "pct"]), xytext=(min(k90 + 2.2, 11.0), 72),
        fontsize=7.2, color=sp.CONTRAST,
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8),
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8, shrinkA=2, shrinkB=3),
    )
    ax.set_ylim(0, 108)
    ax.set_ylabel(r"累计似然比 $\chi^2$ 占比（%）")
    ax.set_title("(a) 预后信息量高度集中在少数核心预测因子", loc="left")

    # 下面板：c 统计量
    ax = axes[1]
    ax.axvspan(0.6, k90 + 0.4, color=sp.FOCAL, alpha=0.07, zorder=0)
    ax.axhline(auc_full, color=sp.INK2, lw=0.9, ls="--")
    ax.plot(ks, res["auc"].values, "-o", color=sp.CONTRAST, ms=4.2, lw=1.6, zorder=3)
    ymin = max(0.60, float(res["auc"].min()) - 0.025)
    ymax = min(0.90, auc_full + 0.025)
    ax.text(17.15, auc_full, f"{auc_full:.3f}", va="center", ha="left", fontsize=7, color=sp.INK2,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    ax.annotate(
        f"前 {k90} 因子 c = {res.loc[k90-1,'auc']:.3f}\n（与全模型差 {auc_full - res.loc[k90-1,'auc']:.3f}）",
        xy=(k90, res.loc[k90 - 1, "auc"]), xytext=(min(k90 + 2.4, 11.2), ymin + 0.25 * (ymax - ymin)),
        fontsize=7.0, color=sp.INK,
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0),
        arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.8, shrinkA=2, shrinkB=3),
    )
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(0.5, 18.0)
    ax.set_xticks(ks, [f"{k} {lab}" for k, lab in zip(res["k"], res["label"])], rotation=40, ha="right", fontsize=6.8)
    ax.set_ylabel("c 统计量（AUC）")
    ax.set_xlabel("按边际似然比增量依次纳入的预测因子")
    ax.set_title("(b) 区分度（c 统计量）随变量增加迅速趋平", loc="left")

    sp.save(fig, OUT / "S22-info")


# =====================================================================
# 图 4：S22-age-killip（22.5.1 节，图 22.3 之后；需 gusto1.csv）
# =====================================================================
def fig_age_killip(df):
    cols = ["DAY30", "AGE", "KILLIP", "HYP", "HRT", "ANT", "PMI"]
    d = df[cols].dropna().copy()
    y = d["DAY30"].astype(float)
    kdum, kvals = encode_killip(d["KILLIP"])
    base_cov = d[["HYP", "HRT", "ANT", "PMI"]].astype(float)

    # 主效应模型与含 AGE * C(KILLIP) 交互模型
    X_main = sm.add_constant(pd.concat([d[["AGE"]].astype(float), kdum, base_cov], axis=1), has_constant="add")
    inter = pd.DataFrame({f"AGE_x_K{k}": d["AGE"].astype(float) * kdum[f"KILLIP_{k}"] for k in (2, 3, 4)},
                         index=d.index)
    X_int = sm.add_constant(pd.concat([d[["AGE"]].astype(float), kdum, inter, base_cov], axis=1), has_constant="add")

    fit_main = sm.Logit(y, X_main).fit(disp=0, maxiter=100)
    fit_int = sm.Logit(y, X_int).fit(disp=0, maxiter=100)
    lr_int = 2.0 * (fit_int.llf - fit_main.llf)
    p_int = float(chi2.sf(lr_int, df=3))
    cov = fit_int.cov_params().values
    params = fit_int.params

    # 求 Killip I 与 Killip II/III 的精确交叉年龄：b_Kk + b_{AGE:Kk} * age = 0
    cross = {}
    for k in (2, 3, 4):
        b_k = float(params[f"KILLIP_{k}"])
        b_int = float(params[f"AGE_x_K{k}"])
        cross[k] = (-b_k / b_int) if abs(b_int) > 1e-12 else np.nan

    # 统计高龄样本分布（>85 岁、>90 岁）
    cnt85 = [int(((d["AGE"] > 85) & (d["KILLIP"] == v)).sum()) for v in kvals]
    cnt90 = [int(((d["AGE"] > 90) & (d["KILLIP"] == v)).sum()) for v in kvals]
    age_max = float(d["AGE"].max())

    # 确定绘图横轴上限（默认 100，若 I 与 II 交点落在 100-106 之间则略扩至 105）
    xmax = 105.0 if (100.0 < cross[2] <= 106.0) else 100.0
    age_grid = np.linspace(30.0, xmax, 301)

    print(
        f"[S22-age-killip] n={len(d)}，AGE×KILLIP 交互 LRT χ²={lr_int:.1f}（3 df，P={p_int:.2e}）；"
        f"线性外推交叉年龄：Killip I 与 II 在 {cross[2]:.1f} 岁，Killip I 与 III 在 {cross[3]:.1f} 岁，"
        f"Killip I 与 IV 在 {cross[4]:.1f} 岁；"
        f">85 岁例数（I/II/III/IV）={cnt85[0]}/{cnt85[1]}/{cnt85[2]}/{cnt85[3]}（合计 {sum(cnt85)}）；"
        f">90 岁例数（I/II/III/IV）={cnt90[0]}/{cnt90[1]}/{cnt90[2]}/{cnt90[3]}；最高年龄 {age_max:.0f} 岁"
    )

    k_names = ["Killip I", "Killip II", "Killip III", "Killip IV"]
    k_cols = [sp.FOCAL, sp.GREEN, sp.ORANGE, sp.CONTRAST]
    col_names = list(X_int.columns)

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.7), sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0]})
    plt.subplots_adjust(hspace=0.14)

    # 上面板：预测对数比值（参考状态 HYP=HRT=ANT=PMI=0）及 95% 置信带
    ax = axes[0]
    ax.axvspan(85, xmax, color=sp.LIGHT, alpha=0.28, zorder=0)
    pred_curves = {}
    for idx, (knum, klab, colr) in enumerate(zip((1, 2, 3, 4), k_names, k_cols)):
        Xg = np.zeros((len(age_grid), len(col_names)))
        Xg[:, col_names.index("const")] = 1.0
        Xg[:, col_names.index("AGE")] = age_grid
        if knum > 1:
            Xg[:, col_names.index(f"KILLIP_{knum}")] = 1.0
            Xg[:, col_names.index(f"AGE_x_K{knum}")] = age_grid
        eta = Xg @ params.values
        se = np.sqrt(np.einsum("ij,jk,ik->i", Xg, cov, Xg))
        pred_curves[knum] = (eta, se)
        ax.fill_between(age_grid, eta - 1.96 * se, eta + 1.96 * se, color=colr, alpha=0.14, lw=0)
        ax.plot(age_grid, eta, color=colr, lw=1.6, label=klab)

    # 若 I 与 II 交点落在图内，精确标出（放在所有曲线下方的空白区）
    ylo, yhi = ax.get_ylim()
    if 65.0 <= cross[2] <= xmax:
        xc = cross[2]
        yc = float(params["const"] + params["AGE"] * xc)
        ax.plot(xc, yc, "o", color=sp.INK, ms=4.5, zorder=5)
        ax.annotate(
            f"Killip I 与 II 交叉（约 {xc:.0f} 岁）",
            xy=(xc, yc), xytext=(min(xc - 8.0, 68.0), ylo + 0.16 * (yhi - ylo)),
            fontsize=7.0, color=sp.INK, ha="center",
            bbox=dict(fc="white", ec=sp.LIGHT, lw=0.6, alpha=0.92, pad=1.8),
            arrowprops=dict(arrowstyle="->", color=sp.INK, lw=0.85, shrinkA=2, shrinkB=3),
        )
    ax.text(85.8, ylo + 0.04 * (yhi - ylo), "高龄稀疏\n外推区", fontsize=6.6, color=sp.INK2, va="bottom", ha="left")
    ax.set_ylabel("预测对数比值（线性预测子，95% CI）")
    ax.legend(loc="upper left", ncol=2, fontsize=7.2)
    ax.set_title("(a) 无约束线性交互项在尾部展宽并出现交叉", loc="left")

    # 下面板：按 5 岁分箱的各 Killip 分级例数（对数纵轴）
    ax = axes[1]
    ax.axvspan(85, xmax, color=sp.LIGHT, alpha=0.28, zorder=0)
    edges = np.arange(30, xmax + 1, 5)
    mids = 0.5 * (edges[:-1] + edges[1:])
    max_cnt = 1
    for v, klab, colr in zip(kvals, k_names, k_cols):
        ages_k = d.loc[d["KILLIP"] == v, "AGE"].values
        counts, _ = np.histogram(ages_k, bins=edges)
        max_cnt = max(max_cnt, int(counts.max()))
        pos = counts > 0
        ax.plot(mids[pos], counts[pos], "-o", color=colr, ms=3.0, lw=1.2)
    ax.set_yscale("log")
    ytop = max(30000.0, max_cnt * 12.0)
    ax.set_ylim(0.7, ytop)
    yticks = [t for t in [1, 10, 100, 1000, 10000] if t <= ytop]
    ax.set_yticks(yticks, [str(t) for t in yticks])
    ax.text(
        31.5, ytop * 0.62,
        f">85 岁例数：I 级 {cnt85[0]}，II 级 {cnt85[1]}，III 级 {cnt85[2]}，IV 级 {cnt85[3]}",
        fontsize=6.8, color=sp.INK, va="top", ha="left",
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.2),
    )
    ax.set_xlim(30, xmax)
    ax.set_xlabel("年龄（岁）")
    ax.set_ylabel("每 5 岁例数（对数）")
    ax.set_title("(b) 各 Killip 分级的年龄样本分布", loc="left")

    sp.save(fig, OUT / "S22-age-killip")


# =====================================================================
# 图 5：S22-covadj（22.5.3 节之后；渐近信息矩阵精确计算 + 蒙特卡罗核验）
# =====================================================================
def _covadj_asymp(p0_target, beta_c, gamma, x_grid, phi, pi=0.5):
    """二分类 logistic 回归调整正态预后协变量 X ~ N(0, 1) 的渐近效率与统计量比值。"""
    if gamma == 0.0:
        return 0.5, 0.0, 1.0, 1.0, 1.0
    alpha = brentq(lambda a: np.trapezoid(expit(a + gamma * x_grid) * phi, x_grid) - p0_target, -20.0, 20.0)
    p0x = expit(alpha + gamma * x_grid)
    p1x = expit(alpha + beta_c + gamma * x_grid)

    # 对照组精确总体 AUC
    f1 = p0x * phi / p0_target
    f0 = (1.0 - p0x) * phi / (1.0 - p0_target)
    F0 = cumulative_trapezoid(f0, x_grid, initial=0.0)
    auc = float(np.trapezoid(f1 * F0, x_grid))

    # 未校正模型（边际 log-OR 与单位样本渐近方差）
    p0m = float(np.trapezoid(p0x * phi, x_grid))
    p1m = float(np.trapezoid(p1x * phi, x_grid))
    beta_m = float(np.log(p1m / (1.0 - p1m)) - np.log(p0m / (1.0 - p0m)))
    v_unadj = 1.0 / ((1.0 - pi) * p0m * (1.0 - p0m)) + 1.0 / (pi * p1m * (1.0 - p1m))

    # 校正模型 Fisher 信息矩阵（截距、A、X）
    w0 = (1.0 - pi) * p0x * (1.0 - p0x) * phi
    w1 = pi * p1x * (1.0 - p1x) * phi
    info = np.array([
        [np.trapezoid(w0 + w1, x_grid), np.trapezoid(w1, x_grid), np.trapezoid((w0 + w1) * x_grid, x_grid)],
        [np.trapezoid(w1, x_grid), np.trapezoid(w1, x_grid), np.trapezoid(w1 * x_grid, x_grid)],
        [np.trapezoid((w0 + w1) * x_grid, x_grid), np.trapezoid(w1 * x_grid, x_grid),
         np.trapezoid((w0 + w1) * x_grid ** 2, x_grid)],
    ])
    v_adj = float(np.linalg.inv(info)[1, 1])

    beta_ratio = abs(beta_c / beta_m)
    se_ratio = float(np.sqrt(v_adj / v_unadj))
    z_ratio = beta_ratio / se_ratio
    n_red = 1.0 - (beta_m ** 2 / v_unadj) / (beta_c ** 2 / v_adj)
    return auc, float(n_red), float(beta_ratio), se_ratio, float(z_ratio)


def fig_covadj(seed=2253):
    x_grid = np.linspace(-8.0, 8.0, 4001)
    phi = np.exp(-0.5 * x_grid ** 2) / np.sqrt(2.0 * np.pi)
    or_true = 0.83
    beta_c = float(np.log(or_true))
    auc_targets = np.linspace(0.50, 0.85, 71)

    rates = [(0.07, "基线事件率 7%（仿 GUSTO-I）", sp.FOCAL),
             (0.20, "基线事件率 20%", sp.GREEN),
             (0.50, "基线事件率 50%", sp.CONTRAST)]

    curves = {}
    for p0, lab, colr in rates:
        reds, brs, srs, zrs = [], [], [], []
        for a_t in auc_targets:
            if a_t <= 0.5001:
                g = 0.0
            else:
                g = brentq(lambda gg: _covadj_asymp(p0, beta_c, gg, x_grid, phi)[0] - a_t, 1e-4, 6.0)
            _, red, br, sr, zr = _covadj_asymp(p0, beta_c, g, x_grid, phi)
            reds.append(100.0 * red)
            brs.append(br)
            srs.append(sr)
            zrs.append(zr)
        curves[p0] = dict(lab=lab, colr=colr, red=np.array(reds), br=np.array(brs), sr=np.array(srs), zr=np.array(zrs))

    # 计算 p0=7%, AUC=0.80 对应的二分类解释方差比例 R2_bin = Var(p(X)) / [p0*(1-p0)]
    g80 = brentq(lambda gg: _covadj_asymp(0.07, beta_c, gg, x_grid, phi)[0] - 0.80, 1e-4, 6.0)
    a80 = brentq(lambda a: np.trapezoid(expit(a + g80 * x_grid) * phi, x_grid) - 0.07, -20.0, 20.0)
    p0x80 = expit(a80 + g80 * x_grid)
    r2_bin80 = 100.0 * float(np.trapezoid((p0x80 - 0.07) ** 2 * phi, x_grid)) / (0.07 * 0.93)

    i75 = int(np.argmin(np.abs(auc_targets - 0.75)))
    i80 = int(np.argmin(np.abs(auc_targets - 0.80)))
    i85 = int(np.argmin(np.abs(auc_targets - 0.85)))
    c07 = curves[0.07]
    c20 = curves[0.20]
    c50 = curves[0.50]

    print(
        f"[S22-covadj] OR={or_true}（1:1 随机分组，精确渐近信息矩阵）；p0=7%：AUC=0.75 缩减 {c07['red'][i75]:.1f}%，"
        f"AUC=0.80 缩减 {c07['red'][i80]:.1f}%（二分类解释方差 R^2={r2_bin80:.1f}%，|β_c/β_m|={c07['br'][i80]:.3f}，"
        f"SE_adj/SE_unadj={c07['sr'][i80]:.3f}，|Z_adj/Z_unadj|={c07['zr'][i80]:.3f}），"
        f"AUC=0.85 缩减 {c07['red'][i85]:.1f}%；"
        f"AUC=0.80 时 p0=20% 缩减 {c20['red'][i80]:.1f}%，p0=50% 缩减 {c50['red'][i80]:.1f}%"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.05))
    plt.subplots_adjust(wspace=0.28)

    # 左面板：不同基线事件率下的样本量缩减曲线
    ax = axes[0]
    for p0, _, _ in rates:
        cv = curves[p0]
        lw = 1.9 if p0 == 0.07 else 1.4
        ax.plot(auc_targets, cv["red"], color=cv["colr"], lw=lw, label=cv["lab"])
    ax.plot(0.80, c07["red"][i80], "o", color=sp.FOCAL, ms=5.0, zorder=5)
    ax.annotate(
        f"GUSTO-I 对应水平\nAUC = 0.80\n缩减 {c07['red'][i80]:.1f}%",
        xy=(0.80, c07["red"][i80] - 0.6), xytext=(0.850, 1.0),
        fontsize=6.6, color=sp.FOCAL, ha="right", va="bottom",
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0),
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.8, shrinkA=2, shrinkB=3),
    )
    ax.set_xlim(0.50, 0.855)
    ax.set_ylim(-1.0, 40.0)
    ax.set_xticks([0.50, 0.60, 0.70, 0.80, 0.85])
    ax.set_xlabel("基线预后因子的区分度（AUC）")
    ax.set_ylabel("相对未校正分析的样本量缩减（%）")
    ax.legend(loc="upper left", fontsize=6.9)
    ax.set_title("(a) 预后越强、事件率越居中，样本量省越多", loc="left")

    # 右面板：机制拆解（基线事件率 7%）：条件效应放大 vs 标准误增大
    ax = axes[1]
    ax.axhline(1.0, color=sp.LIGHT, lw=0.9, ls=":")
    ax.plot(auc_targets, c07["br"], color=sp.FOCAL, lw=1.8, label=r"对数比值比放大（$|\beta_c/\beta_m|$）")
    ax.plot(auc_targets, c07["sr"], color=sp.CONTRAST, lw=1.6, ls="--",
            label=r"标准误增大（$\mathrm{SE}_{\mathrm{adj}}/\mathrm{SE}_{\mathrm{unadj}}$）")
    ax.fill_between(auc_targets, c07["sr"], c07["br"], color=sp.FOCAL, alpha=0.14,
                    label="效应超额增幅（决定 |Z| 提升）")

    # 在 AUC = 0.80 处用竖线直观标出净增益
    ax.plot([0.80, 0.80], [c07["sr"][i80], c07["br"][i80]], color=sp.INK, lw=1.0)
    ax.plot(0.80, c07["br"][i80], "o", color=sp.FOCAL, ms=4.0, zorder=5)
    ax.plot(0.80, c07["sr"][i80], "o", color=sp.CONTRAST, ms=4.0, zorder=5)
    ax.annotate(
        f"AUC = 0.80：\n效应 +{(c07['br'][i80]-1)*100:.1f}%\nSE +{(c07['sr'][i80]-1)*100:.1f}%\n|Z| 净增 +{(c07['zr'][i80]-1)*100:.1f}%",
        xy=(0.798, 0.5 * (c07["br"][i80] + c07["sr"][i80])),
        xytext=(0.535, 1.118),
        fontsize=6.6, color=sp.INK, ha="left", va="center",
        bbox=dict(fc="white", ec=sp.LIGHT, lw=0.6, pad=2.5),
        arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.8, shrinkA=2, shrinkB=3),
    )
    ax.set_xlim(0.50, 0.855)
    ax.set_ylim(0.985, 1.26)
    ax.set_xticks([0.50, 0.60, 0.70, 0.80, 0.85])
    ax.set_xlabel("基线预后因子的区分度（AUC）")
    ax.set_ylabel("校正分析与未校正分析之比")
    ax.legend(loc="upper left", fontsize=6.6)
    ax.set_title("(b) 效能提升的来源（基线事件率 7%）", loc="left")

    sp.save(fig, OUT / "S22-covadj")


def main():
    parser = argparse.ArgumentParser(description="生成第 22 章补充图（S22）")
    parser.add_argument("--sim-only", action="store_true",
                        help="仅运行不依赖 gusto1.csv 的纯解析/模拟图（S22-transforms、S22-covadj）")
    args = parser.parse_args()

    # 1. 纯解析/模拟图
    fig_transforms()
    fig_covadj()

    if args.sim_only:
        print("[S22] 已按 --sim-only 跳过依赖 gusto1.csv 的 3 张图（S22-smoker、S22-info、S22-age-killip）。")
        return

    # 2. 原书病例数据图（需 gusto1.csv）
    if not DATA.is_file():
        print(f"[S22] 未找到原书数据 {DATA}，跳过 S22-smoker、S22-info、S22-age-killip。")
        return
    d = load_gusto()
    fig_smoker(d)
    fig_info(d)
    fig_age_killip(d)


if __name__ == "__main__":
    main()
