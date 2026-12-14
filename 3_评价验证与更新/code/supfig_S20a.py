"""S20a 第 20 章（20.1–20.6 节）补充图。
在卷目录（3_评价验证与更新/）下运行：
    python3 code/supfig_S20a.py
输出目录由环境变量 SUPFIG_OUT 指定（默认 figures/sup）。
图中引用的数字在运行时打印，图注以打印结果为准。

S20a-recal-perf         TIMI-II 在 sample5 更新后于 gustoB 的校准曲线与综合性能（20.3.3 节；需原书 CSV）
S20a-shrink-recal       表 20.5：向零收缩与向再校准值收缩的回归系数移动方向对比（20.4.1 节）
S20a-bayes-weight       贝叶斯截距更新的本地数据权重与预期均方误差（20.4.3 节）
S20a-samplesize-tradeoff 验证事件数与更新策略的外部校准斜率及 c 统计量（20.5.1 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)

PRED8 = ["SHO", "A65", "HIG", "DIA", "HYP", "HRT", "TTR", "SEX"]
# 原书 20.4.2 节 R 代码 timi8.par（表 20.2 截距四舍五入为 -4.47）
TIMI_INTERCEPT = -4.465
TIMI_BETA = np.array([1.79, 0.99, 0.92, 0.74, 0.69, 0.59, 0.53, 0.47])


def _prepare_gusto(df, label):
    """核对并整理 GUSTO-I 相关数据集的 8 个 TIMI-II 预测因子与 DAY30 结局。"""
    print(f"[S20a-recal-perf] {label} 原始列名: {list(df.columns)}")
    cmap = {c.upper(): c for c in df.columns}
    out = pd.DataFrame(index=df.index)
    if "DAY30" not in cmap:
        raise KeyError(f"{label} 缺少结局列 DAY30")
    out["DAY30"] = pd.to_numeric(df[cmap["DAY30"]], errors="coerce")

    for col in PRED8:
        if col in cmap:
            out[col] = pd.to_numeric(df[cmap[col]], errors="coerce")
        elif col == "A65" and "AGE" in cmap:
            out["A65"] = (pd.to_numeric(df[cmap["AGE"]], errors="coerce") > 65).astype(float)
            print(f"[S20a-recal-perf] {label} 由 AGE > 65 派生 A65")
        elif col == "SHO" and "KILLIP" in cmap:
            out["SHO"] = (pd.to_numeric(df[cmap["KILLIP"]], errors="coerce") >= 3).astype(float)
            print(f"[S20a-recal-perf] {label} 由 KILLIP >= 3 派生 SHO")
        else:
            raise KeyError(f"{label} 缺少预测因子列 {col}")

    before = len(out)
    out = out.dropna().reset_index(drop=True)
    if len(out) < before:
        print(f"[S20a-recal-perf] {label} 剔除缺失行 {before - len(out)} 例，余 {len(out)} 例")
    return out


def _rcs3_basis(x, knots):
    """3 节点限制性立方样条（Harrell 定义，2 个自由度：线性项 + 1 个非线性项）。"""
    t1, t2, t3 = knots
    denom = (t3 - t1) ** 2
    if denom <= 1e-12 or abs(t3 - t2) <= 1e-12:
        return x[:, None]
    u1 = np.maximum(x - t1, 0.0) ** 3
    u2 = np.maximum(x - t2, 0.0) ** 3
    u3 = np.maximum(x - t3, 0.0) ** 3
    s = (u1 - u2 * (t3 - t1) / (t3 - t2) + u3 * (t2 - t1) / (t3 - t2)) / denom
    return np.column_stack([x, s])


def _smooth_calib(y, lp, p_max=0.45):
    """用 3 节点 RCS logistic 回归拟合平滑校准曲线，同时返回各样本平滑观测风险以算 ICI。"""
    knots = np.quantile(lp, [0.10, 0.50, 0.90])
    use_rcs = (knots[1] > knots[0] + 1e-6) and (knots[2] > knots[1] + 1e-6)
    X_sp = _rcs3_basis(lp, knots) if use_rcs else lp[:, None]
    fit = sm.GLM(y, sm.add_constant(X_sp, has_constant="add"),
                 family=sm.families.Binomial()).fit()
    p_obs_all = np.asarray(fit.predict())
    lo, hi = np.quantile(lp, [0.005, 0.995])
    hi_cap = min(hi, np.log(p_max / (1.0 - p_max)))
    grid = np.linspace(lo, hi_cap, 200)
    Xg = _rcs3_basis(grid, knots) if use_rcs else grid[:, None]
    pred_obs = np.asarray(fit.predict(sm.add_constant(Xg, has_constant="add")))
    return expit(grid), pred_obs, p_obs_all


def fig_recal_perf():
    """图 1（20.3.3 节）：sample5 更新、gustoB 独立检验下的校准曲线与综合性能（ICI、尺度化 Brier）。"""
    p_dev = Path("../src/supp/data/sample5.csv")
    p_val = Path("../src/supp/data/gustoB.csv")
    try:
        raw_dev = pd.read_csv(p_dev)
        raw_val = pd.read_csv(p_val)
    except (FileNotFoundError, PermissionError, OSError) as exc:
        print(f"[S20a-recal-perf] 跳过：无法读取原书数据（{exc}），需在本机含 src/supp/data/ 目录的环境运行")
        return

    dev = _prepare_gusto(raw_dev, "sample5")
    val = _prepare_gusto(raw_val, "gustoB")
    X_dev, y_dev = dev[PRED8].to_numpy(float), dev["DAY30"].to_numpy(float)
    X_val, y_val = val[PRED8].to_numpy(float), val["DAY30"].to_numpy(float)
    lp1_dev = TIMI_INTERCEPT + X_dev @ TIMI_BETA
    lp1_val = TIMI_INTERCEPT + X_val @ TIMI_BETA

    # 方法 2：仅更新截距（偏移量 logistic 回归）
    m2 = sm.GLM(y_dev, np.ones((len(y_dev), 1)),
                family=sm.families.Binomial(), offset=lp1_dev).fit()
    a2 = float(m2.params[0])

    # 方法 3：再校准截距与斜率
    m3 = sm.GLM(y_dev, sm.add_constant(lp1_dev, has_constant="add"),
                family=sm.families.Binomial()).fit()
    a3, b3 = float(m3.params[0]), float(m3.params[1])

    # 方法 5：在本地小样本上全部重估 8 个因子
    m5 = sm.GLM(y_dev, sm.add_constant(X_dev, has_constant="add"),
                family=sm.families.Binomial()).fit()

    models = [
        ("方法 1：不更新", "方法 1\n不更新", lp1_val, sp.INK2, "-.", 1.35),
        ("方法 2：仅更新截距", "方法 2\n更新截距", a2 + lp1_val, sp.GREEN, "-", 1.7),
        ("方法 3：再校准截距与斜率", "方法 3\n截距+斜率", a3 + b3 * lp1_val, sp.FOCAL, "-", 1.65),
        ("方法 5：全部重估", "方法 5\n全部重估", sm.add_constant(X_val, has_constant="add") @ m5.params,
         sp.CONTRAST, "-", 1.55),
    ]

    rate_dev = float(y_dev.mean())
    rate_val = float(y_val.mean())
    brier_null = rate_val * (1.0 - rate_val)
    print(f"[S20a-recal-perf] sample5 n={len(y_dev)}（死亡 {int(y_dev.sum())}，{rate_dev:.2%}）；"
          f"gustoB n={len(y_val)}（死亡 {int(y_val.sum())}，{rate_val:.2%}）；"
          f"sample5 更新参数: 方法2 a={a2:.3f}，方法3 a={a3:.3f}, b={b3:.3f}")

    fig = plt.figure(figsize=(6.8, 3.55))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.0, 1.0],
                           wspace=0.42, hspace=0.55)
    ax_cal = fig.add_subplot(gs[:, 0])
    ax_ici = fig.add_subplot(gs[0, 1])
    ax_br = fig.add_subplot(gs[1, 1])

    lim = 0.45
    ax_cal.plot([0, lim], [0, lim], color=sp.LIGHT, ls="--", lw=0.9, zorder=1)

    stat_lines = []
    handles, labels = [], []
    short_names, colors_bar, ici_vals, sbr_vals, c_vals = [], [], [], [], []

    for name, sname, lp_v, colr, ls, lw in models:
        p_v = expit(lp_v)
        citl = float(sm.GLM(y_val, np.ones((len(y_val), 1)),
                            family=sm.families.Binomial(), offset=lp_v).fit().params[0])
        slope = float(sm.GLM(y_val, sm.add_constant(lp_v, has_constant="add"),
                             family=sm.families.Binomial()).fit().params[1])
        cstat = float(roc_auc_score(y_val, lp_v))
        px, py, p_obs_all = _smooth_calib(y_val, lp_v, p_max=lim)
        ici = 100.0 * float(np.mean(np.abs(p_obs_all - p_v)))
        sbr = 100.0 * (1.0 - float(brier_score_loss(y_val, p_v)) / brier_null)

        print(f"[S20a-recal-perf] {name}: 平均预测 {p_v.mean():.2%}，a|b=1 = {citl:+.3f}，"
              f"斜率 b = {slope:.3f}，c = {cstat:.3f}，ICI = {ici:.2f}%，尺度化 Brier = {sbr:.2f}%")

        line, = ax_cal.plot(px, py, color=colr, ls=ls, lw=lw, label=name, zorder=3)
        handles.append(line)
        labels.append(name)
        stat_lines.append(f"{name.split('：')[0]}: a={citl:+.2f}, b={slope:.2f}, c={cstat:.3f}")
        short_names.append(sname)
        colors_bar.append(colr)
        ici_vals.append(ici)
        sbr_vals.append(sbr)
        c_vals.append(cstat)

    ax_cal.set_xlim(0, lim)
    ax_cal.set_ylim(0, lim)
    ax_cal.set_xlabel("预测的 30 天死亡风险")
    ax_cal.set_ylabel("观测的 30 天死亡比例")
    ax_cal.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax_cal.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax_cal.text(0.03, 0.97, "\n".join(stat_lines), transform=ax_cal.transAxes,
                va="top", ha="left", fontsize=6.4, color=sp.INK,
                bbox=dict(fc="white", ec=sp.GRID, alpha=0.93, pad=3))
    ax_cal.set_title("独立检验集（gustoB）平滑校准曲线", loc="left")

    # 右上：平均绝对校准误差 ICI（越小越好）
    y_idx = np.arange(len(short_names))[::-1]
    ax_ici.barh(y_idx, ici_vals, height=0.58, color=colors_bar, alpha=0.88)
    for yi, v in zip(y_idx, ici_vals):
        ax_ici.text(v + 0.06, yi, f"{v:.2f}%", va="center", ha="left", fontsize=6.8, color=sp.INK)
    ax_ici.set_yticks(y_idx, [s.replace("\n", " ") for s in short_names], fontsize=6.8)
    ax_ici.set_xlim(0, max(ici_vals) * 1.32)
    ax_ici.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}%"))
    ax_ici.grid(axis="y", visible=False)
    ax_ici.set_title("平均绝对校准误差 ICI（越小越好）", loc="left", fontsize=8.0)

    # 右下：尺度化 Brier 分数（越大越好）
    ax_br.barh(y_idx, sbr_vals, height=0.58, color=colors_bar, alpha=0.88)
    for yi, v in zip(y_idx, sbr_vals):
        ax_br.text(v + 0.22, yi, f"{v:.2f}%", va="center", ha="left", fontsize=6.8, color=sp.INK)
    ax_br.set_yticks(y_idx, [s.replace("\n", " ") for s in short_names], fontsize=6.8)
    ax_br.set_xlim(0, max(sbr_vals) * 1.28)
    ax_br.set_xticks([0, 3, 6, 9, 12])
    ax_br.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_br.set_xlabel("独立检验集（gustoB）性能指标", fontsize=7.6)
    ax_br.grid(axis="y", visible=False)
    ax_br.set_title("尺度化 Brier 分数（越大越好）", loc="left", fontsize=8.0)

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=2, fontsize=7.2, columnspacing=1.8)
    fig.subplots_adjust(top=0.83, bottom=0.14, left=0.09, right=0.98)
    sp.save(fig, OUT / "S20a-recal-perf")


def fig_shrink_recal():
    """图 2（20.4.1 节）：原书表 20.5，向零收缩与向再校准值收缩的移动方向对比。"""
    # 原书表 20.5（GUSTO-I 西部地区 n=2188）：(名称, 本地重估, 再校准锚点, 向零收缩 s=0.96, 向再校准值收缩 s=0.71)
    rows = [
        ("糖尿病", 0.07, 0.84, 0.07, 0.29),
        ("缓解时间", 0.26, 0.60, 0.25, 0.36),
        ("高危", 0.85, 1.04, 0.81, 0.90),
        ("心动过速", 0.65, 0.67, 0.62, 0.65),
        ("女性", 0.62, 0.53, 0.60, 0.60),
        ("低血压", 1.22, 0.78, 1.17, 1.09),
        ("年龄 > 65 岁", 1.64, 1.12, 1.57, 1.49),
        ("休克", 2.40, 2.02, 2.30, 2.29),
    ]
    n = len(rows)
    y_pos = np.arange(n)[::-1].astype(float)
    y_pos[:4] += 0.35

    print("[S20a-shrink-recal] 表 20.5（西部地区 n=2188）：向零收缩 s=0.96，向再校准值收缩 s=0.71；"
          "糖尿病 0.07->0.29（锚点 0.84，向零仍为 0.07），缓解时间 0.26->0.36（锚点 0.60），"
          "高危 0.85->0.90（锚点 1.04），年龄 >65 岁 1.64->1.49（锚点 1.12），"
          "低血压 1.22->1.09（锚点 0.78），休克 2.40->2.29（锚点 2.02）")

    fig, ax = plt.subplots(figsize=(6.4, 4.25))

    ax.axhspan(y_pos[0] - 0.42, y_pos[0] + 0.42, color=sp.FOCAL, alpha=0.06, zorder=0)
    sep_y = 0.5 * (y_pos[3] + y_pos[4])
    ax.axhline(sep_y, color=sp.LIGHT, ls="--", lw=0.8, zorder=1)
    ax.text(2.58, sep_y + 0.10, "本地重估偏小：向再校准值拉高", ha="right", va="bottom",
            fontsize=6.8, color=sp.FOCAL)
    ax.text(2.58, sep_y - 0.10, "本地重估偏大：向再校准值拉低", ha="right", va="top",
            fontsize=6.8, color=sp.INK2)

    ax.axvline(0.0, color=sp.INK2, ls=":", lw=0.9, zorder=1)
    ax.text(0.03, y_pos[-1] - 0.56, "0（向零收缩锚点）", ha="left", va="bottom",
            fontsize=6.6, color=sp.INK2)

    dy = 0.17
    for idx, (name, reest, recal, s0, sr) in enumerate(rows):
        y = y_pos[idx]
        yu, yd = y + dy, y - dy

        # 上轨：向零收缩（始终向左拉向 0）
        ax.plot([0.0, s0], [yu, yu], color=sp.GRID, ls=":", lw=0.7, zorder=1)
        if abs(reest - s0) >= 0.025:
            ax.annotate("", xy=(s0, yu), xytext=(reest, yu),
                        arrowprops=dict(arrowstyle="-|>", color=sp.CONTRAST, lw=1.05,
                                        mutation_scale=7, shrinkA=3, shrinkB=3), zorder=3)
        ax.scatter(reest, yu, s=24, facecolors="white", edgecolors=sp.INK2, lw=1.0, zorder=4)
        ax.scatter(s0, yu, s=26, color=sp.CONTRAST, marker="o", zorder=5)

        # 下轨：向再校准值收缩（拉向绿色菱形锚点）
        ax.plot([sr, recal], [yd, yd], color=sp.GREEN, ls=":", lw=0.9, alpha=0.75, zorder=1)
        if abs(sr - reest) >= 0.025:
            ax.annotate("", xy=(sr, yd), xytext=(reest, yd),
                        arrowprops=dict(arrowstyle="-|>", color=sp.FOCAL, lw=1.35,
                                        mutation_scale=8, shrinkA=3, shrinkB=3), zorder=3)
        ax.scatter(reest, yd, s=24, facecolors="white", edgecolors=sp.INK2, lw=1.0, zorder=4)
        ax.scatter(recal, yd, s=30, color=sp.GREEN, marker="D", zorder=4)
        ax.scatter(sr, yd, s=28, color=sp.FOCAL, marker="s", zorder=5)

    # 重点标注（避开习题 20.4 的女性）
    ax.text(0.89, y_pos[0] - dy, "0.07 至 0.29（拉向 0.84；向零仍为 0.07）",
            va="center", ha="left", fontsize=6.9, color=sp.FOCAL, fontweight="bold")
    ax.text(0.65, y_pos[1] - dy, "0.26 至 0.36（拉向 0.60）",
            va="center", ha="left", fontsize=6.8, color=sp.FOCAL)
    ax.text(1.09, y_pos[2] - dy, "0.85 至 0.90（拉向 1.04）",
            va="center", ha="left", fontsize=6.8, color=sp.FOCAL)
    ax.text(1.70, y_pos[6] - dy, "1.64 至 1.49（向零为 1.57）",
            va="center", ha="left", fontsize=6.8, color=sp.INK2)

    h_reest = ax.scatter([], [], s=24, facecolors="white", edgecolors=sp.INK2, lw=1.0, label="本地重估（方法 5）")
    h_s0 = ax.scatter([], [], s=26, color=sp.CONTRAST, marker="o", label="向零收缩（s = 0.96）")
    h_sr = ax.scatter([], [], s=28, color=sp.FOCAL, marker="s", label="向再校准值收缩（s = 0.71）")
    h_recal = ax.scatter([], [], s=28, color=sp.GREEN, marker="D", label="再校准锚点（方法 3）")
    ax.legend(handles=[h_reest, h_s0, h_sr, h_recal], loc="upper center",
              bbox_to_anchor=(0.5, 1.09), ncol=4, fontsize=6.8, handletextpad=0.35, columnspacing=0.9)

    ax.set_yticks(y_pos, [r[0] for r in rows])
    ax.set_xlim(-0.08, 2.62)
    ax.set_ylim(y_pos[-1] - 0.68, y_pos[0] + 0.58)
    ax.set_xlabel("回归系数（对数比值比）")
    ax.grid(axis="y", visible=False)
    ax.set_title("表 20.5：上轨始终拉向零，下轨拉向原模型再校准值", loc="left", pad=27)
    fig.tight_layout()
    sp.save(fig, OUT / "S20a-shrink-recal")


def fig_bayes_weight():
    """图 3（20.4.3 节）：贝叶斯截距更新权重随本地事件数与异质性的变化及预期 MSE。"""
    E = np.geomspace(2.0, 500.0, 400)
    # 结局发生率 10%（n = 10 E），均质风险下截距渐近方差 sigma^2 = 1/E + 1/(9E) = 10/(9E)
    sigma2 = 10.0 / (9.0 * E)

    specs = [
        ("高异质性：1/4–4 倍", np.log(4.0) / 2.0, sp.CONTRAST),
        ("中异质性：1/2–2 倍", np.log(2.0) / 2.0, sp.FOCAL),
        ("低异质性：2/3–1.5 倍", np.log(1.5) / 2.0, sp.GREEN),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
    ax1, ax2 = axes

    ax1.axhline(0.50, color=sp.LIGHT, ls="--", lw=0.8, zorder=1)
    ax1.axhline(0.80, color=sp.LIGHT, ls="--", lw=0.8, zorder=1)

    summary_parts = []
    ann_offsets = [
        ((3.5, 0.40), (14.5, 0.73)),
        ((13.0, 0.42), (49.0, 0.72)),
        ((40.0, 0.42), (148.0, 0.72)),
    ]
    for (label, tau, colr), (pos50, pos80) in zip(specs, ann_offsets):
        tau2 = tau ** 2
        w = tau2 / (tau2 + sigma2)
        e50 = 10.0 / (9.0 * tau2)
        e80 = 4.0 * e50
        summary_parts.append(f"{label}(tau={tau:.2f}, tau2={tau2:.3f}): E50={e50:.1f}, E80={e80:.1f}")
        ax1.plot(E, w, color=colr, lw=1.6, label=f"{label}（$\\tau={tau:.2f}$）")
        ax1.scatter([e50, e80], [0.50, 0.80], s=18, color=colr, zorder=4)
        ax1.annotate(f"{e50:.1f}" if e50 < 10 else f"{e50:.0f}",
                     xy=(e50, 0.50), xytext=pos50, fontsize=6.6, color=colr,
                     arrowprops=dict(arrowstyle="-", color=colr, lw=0.6))
        ax1.annotate(f"{e80:.1f}" if e80 < 10 else f"{e80:.0f}",
                     xy=(e80, 0.80), xytext=pos80, fontsize=6.6, color=colr,
                     arrowprops=dict(arrowstyle="-", color=colr, lw=0.6))

    ax1.set_xscale("log")
    ticks = [2, 5, 10, 20, 50, 100, 200, 500]
    ax1.set_xticks(ticks, [str(t) for t in ticks])
    ax1.set_xlim(2, 500)
    ax1.set_ylim(0, 1.04)
    ax1.set_xlabel("本地验证样本事件数 E（结局率 10%，对数刻度）")
    ax1.set_ylabel("赋予本地截距的权重 w")
    ax1.legend(loc="lower right", fontsize=6.5)
    ax1.set_title("本地数据权重（标出 w = 0.50 与 0.80 的事件数）", loc="left")

    tau_mid = np.log(2.0) / 2.0
    tau2_mid = tau_mid ** 2
    mse_m1 = np.full_like(E, tau2_mid)
    mse_m2 = sigma2
    mse_bayes = (tau2_mid * sigma2) / (tau2_mid + sigma2)
    e_cross = 10.0 / (9.0 * tau2_mid)

    ax2.plot(E, mse_m1, color=sp.INK2, ls="--", lw=1.2, label="方法 1（不更新）")
    ax2.plot(E, mse_m2, color=sp.CONTRAST, lw=1.5, label="方法 2（仅用本地估计）")
    ax2.plot(E, mse_bayes, color=sp.FOCAL, lw=1.8, label="贝叶斯截距更新")
    ax2.plot([e_cross, e_cross], [0.5 * tau2_mid, tau2_mid], color=sp.FOCAL, ls=":", lw=1.0, zorder=4)
    ax2.scatter([e_cross, e_cross], [tau2_mid, 0.5 * tau2_mid],
                s=22, color=[sp.INK2, sp.FOCAL], zorder=5)
    ax2.annotate(f"交点 E ≈ {e_cross:.1f}\n贝叶斯 MSE 减半（{0.5 * tau2_mid:.3f}）",
                 xy=(e_cross * 1.06, 0.5 * tau2_mid), xytext=(23, 0.16),
                 fontsize=6.6, color=sp.FOCAL,
                 arrowprops=dict(arrowstyle="-|>", color=sp.FOCAL, lw=0.75,
                                 mutation_scale=7, connectionstyle="arc3,rad=0.14"))

    ax2.set_xscale("log")
    ax2.set_xticks(ticks, [str(t) for t in ticks])
    ax2.set_xlim(2, 500)
    ax2.set_ylim(0, 0.32)
    ax2.set_xlabel("本地验证样本事件数 E（对数刻度）")
    ax2.set_ylabel("截距估计的预期均方误差（MSE）")
    ax2.legend(loc="upper right", fontsize=6.6)
    ax2.set_title("中异质性（$\\tau=0.35$）下各方法的预期误差", loc="left")

    print("[S20a-bayes-weight] " + "；".join(summary_parts))
    for ec in (5, 10, 20, 50, 100):
        s2 = 10.0 / (9.0 * ec)
        mb = (tau2_mid * s2) / (tau2_mid + s2)
        print(f"[S20a-bayes-weight] 中异质性 E={ec}: w={tau2_mid / (tau2_mid + s2):.2f}, "
              f"MSE(方法1)={tau2_mid:.3f}, MSE(方法2)={s2:.3f}, MSE(贝叶斯)={mb:.3f}")

    fig.tight_layout()
    sp.save(fig, OUT / "S20a-bayes-weight")


def _fit_logit_irls(X, y, offset=None, max_iter=25, tol=1e-7):
    """二分类 logistic 回归极大似然估计（IRLS），支持偏移量并返回对数似然。"""
    n, k = X.shape
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=float)
    b = np.zeros(k)
    p0 = np.clip(y.mean(), 1e-4, 1.0 - 1e-4)
    if np.allclose(X[:, 0], 1.0):
        b[0] = np.log(p0 / (1.0 - p0)) - off.mean()
    eye = np.eye(k) * 1e-9
    converged = False
    for _ in range(max_iter):
        eta = np.clip(X @ b + off, -25.0, 25.0)
        p = expit(eta)
        w = np.clip(p * (1.0 - p), 1e-9, None)
        g = X.T @ (y - p)
        H = (X.T * w) @ X + eye
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return b, np.nan, False
        b = b + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    eta = np.clip(X @ b + off, -25.0, 25.0)
    p = np.clip(expit(eta), 1e-15, 1.0 - 1e-15)
    ll = float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    return b, ll, converged


def fig_samplesize_tradeoff(seed=2020, reps=200):
    """图 4（20.5.1 节）：模拟验证事件数与更新策略（方法 3、方法 5、方法 5s）的偏差-方差权衡。"""
    rng = np.random.default_rng(seed)
    p_dim = 8
    beta_orig = np.array([0.70, 0.60, 0.50, 0.45, 0.35, 0.30, 0.25, 0.20])
    alpha_orig = -2.05
    # 新情境：基线风险下降（结局率约 10.0%），且各预测因子真实系数发生温和偏移（c 上限高出原模型约 0.015）
    beta_new = np.array([0.52, 0.78, 0.50, 0.22, 0.56, 0.30, 0.16, 0.32])
    alpha_new = -2.785

    n_test = 40_000
    X_test = rng.standard_normal((n_test, p_dim))
    lp_true_test = alpha_new + X_test @ beta_new
    y_test = rng.binomial(1, expit(lp_true_test)).astype(float)
    lp1_test = alpha_orig + X_test @ beta_orig
    rate_new = float(y_test.mean())
    rate_orig_pred = float(expit(lp1_test).mean())
    c_true = float(roc_auc_score(y_test, lp_true_test))
    c_orig = float(roc_auc_score(y_test, lp1_test))
    b_orig_slope = float(_fit_logit_irls(
        np.column_stack([np.ones(n_test), lp1_test]), y_test)[0][1])

    print(f"[S20a-samplesize-tradeoff] 新情境检验总体 N={n_test}：真实事件率 {rate_new:.2%}，"
          f"原模型平均预测 {rate_orig_pred:.2%}；原模型外部 c={c_orig:.3f}（斜率 {b_orig_slope:.3f}），"
          f"新情境真实模型上限 c={c_true:.3f}")

    n_grid = [200, 400, 800, 1600, 3200, 6400]
    ev_labels = [int(round(n * 0.10)) for n in n_grid]
    rows = []

    for n_upd in n_grid:
        kept = 0
        attempts = 0
        while kept < reps and attempts < reps * 4:
            attempts += 1
            X_u = rng.standard_normal((n_upd, p_dim))
            y_u = rng.binomial(1, expit(alpha_new + X_u @ beta_new)).astype(float)
            if y_u.sum() < 10:
                continue
            lp1_u = alpha_orig + X_u @ beta_orig

            # 方法 3：再校准截距与斜率
            X3 = np.column_stack([np.ones(n_upd), lp1_u])
            b3_par, ll3, ok3 = _fit_logit_irls(X3, y_u)
            if not ok3 or not np.all(np.isfinite(b3_par)) or b3_par[1] <= 0.1 or abs(b3_par[1]) > 10:
                continue

            # 方法 5：全部重估
            X5 = np.column_stack([np.ones(n_upd), X_u])
            b5_par, ll5, ok5 = _fit_logit_irls(X5, y_u)
            if not ok5 or not np.all(np.isfinite(b5_par)) or np.max(np.abs(b5_par)) > 12:
                continue

            # 方法 5s：向方法 3 的再校准系数收缩（20.4.1 节启发式收缩因子）
            d_chi2 = max(2.0 * (ll5 - ll3), 0.0)
            df_diff = p_dim - 1
            s_recal = max(0.0, (d_chi2 - df_diff) / d_chi2) if d_chi2 > 1e-9 else 0.0
            beta5s = s_recal * b5_par[1:] + (1.0 - s_recal) * b3_par[1] * beta_orig
            a5s, _, ok5s = _fit_logit_irls(np.ones((n_upd, 1)), y_u, offset=X_u @ beta5s)
            if not ok5s:
                continue

            lp3_t = b3_par[0] + b3_par[1] * lp1_test
            lp5_t = b5_par[0] + X_test @ b5_par[1:]
            lp5s_t = a5s[0] + X_test @ beta5s

            sl3 = _fit_logit_irls(np.column_stack([np.ones(n_test), lp3_t]), y_test)[0][1]
            sl5 = _fit_logit_irls(np.column_stack([np.ones(n_test), lp5_t]), y_test)[0][1]
            sl5s = _fit_logit_irls(np.column_stack([np.ones(n_test), lp5s_t]), y_test)[0][1]

            c5 = roc_auc_score(y_test, lp5_t)
            c5s = roc_auc_score(y_test, lp5s_t)

            rows.append((n_upd, s_recal, sl3, sl5, sl5s, c_orig, c5, c5s))
            kept += 1

    res = pd.DataFrame(rows, columns=["n", "s_recal", "sl3", "sl5", "sl5s", "c3", "c5", "c5s"])
    summ = res.groupby("n").agg(
        s_med=("s_recal", "median"),
        sl3=("sl3", "median"), sl5=("sl5", "median"), sl5s=("sl5s", "median"),
        c3=("c3", "median"), c5=("c5", "median"), c5s=("c5s", "median"),
        k=("sl5", "size"),
    )
    print("[S20a-samplesize-tradeoff] 各样本量中位数（预期事件率 10%）：\n"
          + summ.round(3).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.1))
    x_ev = np.array(ev_labels, dtype=float)

    # 左图：外部校准斜率（中位数与四分位带）
    ax = axes[0]
    ax.axhline(1.0, color=sp.INK2, ls="--", lw=0.85, zorder=1)
    for col, lab, colr, mk in (
        ("sl3", "方法 3（再校准截距与斜率）", sp.GREEN, "^"),
        ("sl5", "方法 5（全部重估，无收缩）", sp.CONTRAST, "o"),
        ("sl5s", "方法 5s（向再校准值收缩）", sp.FOCAL, "s"),
    ):
        q = res.groupby("n")[col].quantile([0.25, 0.50, 0.75]).unstack()
        ax.fill_between(x_ev, q[0.25], q[0.75], color=colr, alpha=0.14, zorder=2)
        ax.plot(x_ev, q[0.50], color=colr, marker=mk, ms=3.8, lw=1.5, label=lab, zorder=3)

    ax.set_xscale("log")
    ax.set_xticks(x_ev, [str(e) for e in ev_labels])
    ax.set_xlabel("本地验证样本期望事件数 E（8 个预测因子）")
    ax.set_ylabel("独立检验总体中的校准斜率")
    ax.set_ylim(0.45, 1.25)
    ax.set_title("外部校准斜率（中位数与四分位区间）", loc="left")

    # 右图：外部 c 统计量
    ax = axes[1]
    ax.axhline(c_true, color=sp.INK2, ls="--", lw=0.85, zorder=1)
    ax.text(x_ev[0] * 1.03, c_true + 0.0018, f"真实模型上限 {c_true:.3f}",
            fontsize=6.6, color=sp.INK2, va="bottom", ha="left")
    ax.axhline(c_orig, color=sp.GREEN, ls="-", lw=1.4, zorder=2)
    ax.text(x_ev[-1], c_orig - 0.0022, f"方法 1–3（不改相对权重）{c_orig:.3f}",
            fontsize=6.4, color=sp.GREEN, va="top", ha="right")

    for col, colr, mk in (("c5", sp.CONTRAST, "o"), ("c5s", sp.FOCAL, "s")):
        q = res.groupby("n")[col].quantile([0.25, 0.50, 0.75]).unstack()
        ax.fill_between(x_ev, q[0.25], q[0.75], color=colr, alpha=0.14, zorder=2)
        ax.plot(x_ev, q[0.50], color=colr, marker=mk, ms=3.8, lw=1.5, zorder=3)

    ax.set_xscale("log")
    ax.set_xticks(x_ev, [str(e) for e in ev_labels])
    ax.set_xlabel("本地验证样本期望事件数 E（8 个预测因子）")
    ax.set_ylabel("独立检验总体中的 c 统计量")
    c_min = min(res.groupby("n")["c5"].quantile(0.25).min(), c_orig) - 0.008
    ax.set_ylim(c_min, c_true + 0.010)
    ax.set_title("外部区分度：小样本直接重估反逊于再校准", loc="left")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=3, fontsize=7.0, columnspacing=1.2)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    sp.save(fig, OUT / "S20a-samplesize-tradeoff")


if __name__ == "__main__":
    fig_recal_perf()
    fig_shrink_recal()
    fig_bayes_weight()
    fig_samplesize_tradeoff()
