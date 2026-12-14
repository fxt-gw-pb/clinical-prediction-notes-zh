"""S21 第 21 章补充图（21.1–21.2 节）。
在卷目录（3_评价验证与更新/）下运行：python3 code/supfig_S21.py
输出目录由环境变量 SUPFIG_OUT 指定（默认 figures/sup），同时保存 PDF 与 PNG。
图中引用的数字在运行时打印，图注以打印结果为准。

S21-slope   多中心再校准中的随机截距模型与随机斜率模型，及 GUSTO-I 48 大子样本实证（21.1.7 节；需原书 gusto1.csv）
S21-erank   期望秩（ER）的计算：从中心后验分布重叠到两两比较概率（21.2.1 节；纯模拟/解析）
S21-mor     中位比值比（MOR）的随机效应差值分布解释与随异质性变化曲线（21.2.3 节；纯解析）
S21-funnel  60 家模拟医院病例构成校正后观测-期望死亡比的漏斗图（21.2.8 节；纯模拟）
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, norm

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path("../src/supp/data/gusto1.csv")

# TIMI-II 模型的 8 个二分类预测因子及原书 21.1.8 节（表 20.2）给出的回归系数
PRED8 = ["SHO", "A65", "HIG", "DIA", "HYP", "HRT", "TTR", "SEX"]
TIMI8_INT = -4.465
TIMI8_COEF = np.array([1.79, 0.99, 0.92, 0.74, 0.69, 0.59, 0.53, 0.47])


def reml_eb(est, var):
    """两步法限制极大似然（REML）随机效应汇总及经验贝叶斯（EB）收缩。"""
    est = np.asarray(est, dtype=float)
    var = np.asarray(var, dtype=float)

    def neg_reml(tau2):
        w = 1.0 / (var + tau2)
        sw = w.sum()
        mu = (w * est).sum() / sw
        return 0.5 * (np.sum(np.log(var + tau2)) + np.log(sw) + np.sum(w * (est - mu) ** 2))

    upper = max(1.0, 5.0 * float(np.var(est)))
    res = minimize_scalar(neg_reml, bounds=(0.0, upper), method="bounded")
    tau2 = float(res.x)
    if neg_reml(0.0) <= neg_reml(tau2) + 1e-12:
        tau2 = 0.0
    w = 1.0 / (var + tau2)
    mu = float((w * est).sum() / w.sum())
    lam = tau2 / (tau2 + var) if tau2 > 0.0 else np.zeros_like(var)
    eb = mu + lam * (est - mu)
    return mu, tau2, eb, lam


def fig_slope():
    """S21-slope：随机截距模型 vs 随机斜率模型示意 + GUSTO-I 48 大子样本实证校准斜率。"""
    try:
        df = pd.read_csv(DATA)
    except (FileNotFoundError, PermissionError) as exc:
        print(f"[S21-slope] 跳过：无法读取 {DATA}（{type(exc).__name__}，待在本机用原书数据运行）")
        return

    print(f"[S21-slope] gusto1.csv 维度 {df.shape}，列名：{list(df.columns)}")
    colmap = {c.upper(): c for c in df.columns}
    need = ["DAY30", "GRPL"] + PRED8
    missing = [c for c in need if c not in colmap]
    if missing:
        print(f"[S21-slope] 错误：gusto1.csv 缺少列 {missing}，可用列：{list(df.columns)}")
        return

    y = df[colmap["DAY30"]].astype(float).values
    X8 = df[[colmap[c] for c in PRED8]].astype(float).values
    grp = df[colmap["GRPL"]].values
    lp1 = TIMI8_INT + X8 @ TIMI8_COEF

    # 全集整体再校准截距（固定斜率 = 1）与总体 logistic 再校准（截距 + 斜率）
    m_off = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp1).fit()
    a_off = float(m_off.params[0])
    m_all = sm.Logit(y, sm.add_constant(lp1)).fit(disp=0)
    a_all, b_all = float(m_all.params[0]), float(m_all.params[1])
    se_b_all = float(m_all.bse[1])

    # 按 48 个大子样本分别估计固定效应校准斜率及标准误
    rows = []
    for g in np.sort(np.unique(grp)):
        idx = grp == g
        yg, lpg = y[idx], lp1[idx]
        try:
            mg = sm.Logit(yg, sm.add_constant(lpg)).fit(disp=0, maxiter=100)
        except Exception:  # noqa: BLE001
            continue
        bg, seg = float(mg.params[1]), float(mg.bse[1])
        if np.isfinite(bg) and np.isfinite(seg) and seg > 0:
            rows.append((g, int(idx.sum()), int(yg.sum()), bg, seg, seg ** 2))

    res = pd.DataFrame(rows, columns=["grp", "n", "deaths", "b", "se", "var"])
    b_arr, se_arr, v_arr = res["b"].values, res["se"].values, res["var"].values

    # 固定效应异质性 Q 检验与两步法 REML 经验贝叶斯斜率收缩
    w0 = 1.0 / v_arr
    b_fe = float((w0 * b_arr).sum() / w0.sum())
    Q = float(np.sum(w0 * (b_arr - b_fe) ** 2))
    df_q = len(res) - 1
    p_q = float(chi2.sf(Q, df_q))
    mu_b, tau2_b, eb_b, lam_b = reml_eb(b_arr, v_arr)
    res["eb"] = eb_b
    res = res.sort_values("b").reset_index(drop=True)

    print(
        f"[S21-slope] GUSTO-I n={len(df)}，死亡 {int(y.sum())}，有效大子样本 {len(res)} 个；"
        f"全集整体再校准截距 {a_off:.3f}，总体校准斜率 {b_all:.3f} (SE {se_b_all:.3f})；"
        f"固定效应斜率范围 {b_arr.min():.2f}-{b_arr.max():.2f}（SD {b_arr.std(ddof=1):.3f}），"
        f"异质性检验 Q = {Q:.1f} (df = {df_q}, P = {p_q:.2f})；"
        f"REML 异质性 tau^2 = {tau2_b:.4f} (tau = {np.sqrt(tau2_b):.3f})，"
        f"EB 斜率范围 {eb_b.min():.3f}-{eb_b.max():.3f}（SD {eb_b.std(ddof=1):.3f}，均数 {mu_b:.3f}）"
    )

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.15), gridspec_kw={"width_ratios": [1.0, 1.0, 1.4]})
    lp_grid = np.linspace(-5.0, 0.0, 100)
    lp_ref = -2.6

    # 面板 A：随机截距 + 共同斜率
    ax = axes[0]
    ax.plot(lp_grid, lp_grid, color=sp.CONTEXT, ls=":", lw=0.9, label="原模型 ($a=0, b=1$)")
    u_shift = np.linspace(-0.60, 0.60, 7)
    for k, u in enumerate(u_shift):
        lab = "各中心曲线" if k == 0 else None
        ax.plot(lp_grid, a_off + u + lp_grid, color=sp.CONTRAST, lw=0.95, alpha=0.68, label=lab)
    ax.plot(lp_grid, a_off + lp_grid, color=sp.FOCAL, lw=1.8, label="总体均值线")
    ax.set_xlim(-5.0, 0.0)
    ax.set_ylim(-5.8, 0.7)
    ax.set_xlabel(r"原模型线性预测子 $\mathrm{lp}_1$")
    ax.set_ylabel(r"中心实际对数比值 $\mathrm{logit}(p)$")
    ax.set_title("A. 随机截距、共同斜率", loc="left")
    ax.legend(loc="upper left", fontsize=6.4)

    # 面板 B：随机截距 + 随机斜率
    ax = axes[1]
    ax.plot(lp_grid, lp_grid, color=sp.CONTEXT, ls=":", lw=0.9)
    b_demo = np.linspace(0.60, 1.40, 7)
    u_demo = np.array([-0.22, 0.16, -0.10, 0.22, -0.18, 0.12, 0.24])
    for b_d, u_d in zip(b_demo, u_demo):
        ax.plot(lp_grid, a_off + lp_ref + u_d + b_d * (lp_grid - lp_ref), color=sp.CONTRAST, lw=0.95, alpha=0.68)
    ax.plot(lp_grid, a_off + lp_grid, color=sp.FOCAL, lw=1.8)
    ax.set_xlim(-5.0, 0.0)
    ax.set_ylim(-5.8, 0.7)
    ax.set_yticklabels([])
    ax.set_xlabel(r"原模型线性预测子 $\mathrm{lp}_1$")
    ax.set_title("B. 随机截距与随机斜率", loc="left")

    # 面板 C：GUSTO-I 48 大子样本实证斜率（固定效应 vs 经验贝叶斯）
    ax = axes[2]
    ypos = np.arange(1, len(res) + 1)
    ci_lo = res["b"].values - 1.96 * res["se"].values
    ci_hi = res["b"].values + 1.96 * res["se"].values
    ax.hlines(ypos, ci_lo, ci_hi, color=sp.LIGHT, lw=0.75, zorder=1)
    ax.scatter(res["b"].values, ypos, s=11, color=sp.CONTRAST, alpha=0.85, zorder=2, label="固定效应 (95% CI)")
    ax.scatter(res["eb"].values, ypos, s=13, color=sp.FOCAL, zorder=3, label="经验贝叶斯")
    ax.axvline(b_all, color=sp.INK2, ls="--", lw=0.9, zorder=1)
    xlo = max(0.0, min(0.30, float(np.percentile(ci_lo, 2)) - 0.08))
    xhi = max(1.78, float(np.percentile(ci_hi, 98)) + 0.10)
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(-1.0, len(res) + 2.0)
    ax.set_yticks([1, 12, 24, 36, len(res)])
    ax.set_xlabel(r"校准斜率 $b$")
    ax.set_ylabel("大子样本排序（共 48 组）")
    ax.set_title("C. GUSTO-I 48 个大子样本斜率", loc="left")
    ax.text(
        0.04, 0.96,
        f"总体斜率 = {b_all:.2f}\n" + rf"异质性 $\tau$ = {np.sqrt(tau2_b):.3f}" + f"\n$Q$ = {Q:.1f} ($P$ = {p_q:.2f})",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=sp.INK,
        bbox=dict(fc="white", ec=sp.GRID, lw=0.6, pad=2.5),
    )
    ax.legend(loc="lower right", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    ax.grid(axis="y", visible=False)

    fig.tight_layout(w_pad=1.0)
    sp.save(fig, OUT / "S21-slope")


def fig_erank():
    """S21-erank：期望秩（ER）从中心后验分布重叠到两两比较概率的完整映射。"""
    # 设定 5 家模拟医院的样本量、固定效应估计与抽样标准误，在共同异质性 tau = 0.45 下计算精确 EB 后验
    tau = 0.45
    tau2 = tau ** 2
    specs = [
        ("医院 A", "小中心, n=25", -1.11, 0.65),
        ("医院 B", "大中心, n=300", -0.34, 0.125),
        ("医院 C", "中中心, n=120", -0.13, 0.23),
        ("医院 D", "中中心, n=100", 0.16, 0.25),
        ("医院 E", "大中心, n=260", 0.44, 0.16),
    ]
    names = [s[0] for s in specs]
    sublabs = [s[1] for s in specs]
    fe = np.array([s[2] for s in specs], dtype=float)
    se_fe = np.array([s[3] for s in specs], dtype=float)
    v_fe = se_fe ** 2

    lam = tau2 / (tau2 + v_fe)
    eb = lam * fe
    post_var = tau2 * v_fe / (tau2 + v_fe)
    post_sd = np.sqrt(post_var)

    # 按 21.2.1 节精确公式计算两两概率矩阵 P(alpha_EB,i > alpha_EB,j)（值越大表示结局越差）
    k = len(names)
    P = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(k):
            if i != j:
                P[i, j] = norm.cdf((eb[i] - eb[j]) / np.sqrt(post_var[i] + post_var[j]))

    er = 1.0 + np.nansum(P, axis=1)
    pcer = 100.0 * (er - 0.5) / k
    eb_rank = np.argsort(np.argsort(eb)) + 1

    summary = "；".join(
        f"{names[i]}(FE={fe[i]:+.2f}, EB={eb[i]:+.2f}, postSD={post_sd[i]:.2f}, "
        f"EB秩={eb_rank[i]}, ER={er[i]:.2f}, PCER={pcer[i]:.0f}%)"
        for i in range(k)
    )
    print(f"[S21-erank] tau={tau:.2f}；{summary}")
    print(
        f"[S21-erank] 关键两两概率：P(A>B)={P[0, 1]:.2f}，P(B>A)={P[1, 0]:.2f}；"
        f"P(A>C)={P[0, 2]:.2f} vs P(B>C)={P[1, 2]:.2f}；"
        f"P(A>D)={P[0, 3]:.2f} vs P(B>D)={P[1, 3]:.2f}；"
        f"ER 之和={er.sum():.2f}（均值 {er.mean():.2f}）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.45), gridspec_kw={"width_ratios": [1.08, 1.24]})

    # 左图：5 家医院后验正态密度曲线（按行与右图矩阵严格对齐，共享纵轴密度比例以如实反映精度差异）
    ax = axes[0]
    x = np.linspace(-1.35, 1.05, 500)
    max_pdf = float(np.max(norm.pdf(0.0, 0.0, post_sd)))
    scale = 0.78 / max_pdf
    row_colors = [sp.CONTRAST, sp.FOCAL, sp.INK2, sp.INK2, sp.INK2]

    ax.axvline(0.0, color=sp.CONTEXT, ls="--", lw=0.8, zorder=0)
    for i in range(k):
        y0 = k - 1 - i  # 顶行为医院 A（y=4），底行为医院 E（y=0）
        pdf = norm.pdf(x, eb[i], post_sd[i]) * scale
        col = row_colors[i]
        alpha_fill = 0.24 if i < 2 else 0.14
        lw_line = 1.5 if i < 2 else 1.05
        ax.hlines(y0, x[0], x[-1], color=sp.GRID, lw=0.6, zorder=1)
        ax.fill_between(x, y0, y0 + pdf, color=col, alpha=alpha_fill, zorder=2)
        ax.plot(x, y0 + pdf, color=col, lw=lw_line, zorder=3)
        ax.plot([eb[i], eb[i]], [y0, y0 + norm.pdf(eb[i], eb[i], post_sd[i]) * scale],
                color=col, lw=1.0, ls=":", zorder=4)
        ax.scatter([eb[i]], [y0], s=18, color=col, zorder=5)
        # 医院 A/B/C 均值偏左，标注放右侧空白；医院 D/E 均值偏右，标注放左侧空白，避免与密度曲线重叠
        if i <= 2:
            ax.text(1.02, y0 + 0.12, f"{eb[i]:+.2f} (SD {post_sd[i]:.2f})",
                    ha="right", va="bottom", fontsize=6.4, color=col if i < 2 else sp.INK2)
        else:
            ax.text(-1.32, y0 + 0.12, f"{eb[i]:+.2f} (SD {post_sd[i]:.2f})",
                    ha="left", va="bottom", fontsize=6.4, color=sp.INK2)

    ax.set_xlim(-1.35, 1.05)
    ax.set_ylim(-0.25, k + 0.25)
    ax.set_yticks([k - 1 - i + 0.18 for i in range(k)])
    ax.set_yticklabels([f"{names[i]}\n({sublabs[i]})" for i in range(k)], fontsize=6.8)
    for idx_tick, lbl in enumerate(ax.get_yticklabels()):
        if idx_tick < 2:
            lbl.set_color(row_colors[idx_tick])
            lbl.set_fontweight("bold")
    ax.set_xlabel("中心效应后验分布（对数比值，越低越好）")
    ax.set_title("A. 经验贝叶斯后验分布", loc="left", pad=8)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    # 右图：5x5 两两概率矩阵 P(alpha_i > alpha_j) + 右侧 ER / PCER 汇总列
    ax = axes[1]
    cmap = mcolors.LinearSegmentedColormap.from_list("oi_blue", ["#F7FAFC", "#A6CEE3", "#2B7BBA"])
    disp = np.where(np.isnan(P), 0.0, P)
    ax.imshow(disp, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto", zorder=1)

    for i in range(k):
        for j in range(k):
            if i == j:
                rect = plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#EFEFEF", edgecolor="white", lw=1.2, zorder=2)
                ax.add_patch(rect)
                ax.text(j, i, "-", ha="center", va="center", fontsize=7.5, color=sp.CONTEXT, zorder=3)
            else:
                rect = plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="none", edgecolor="white", lw=1.2, zorder=2)
                ax.add_patch(rect)
                val = P[i, j]
                txt_col = "white" if val >= 0.72 else sp.INK
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.2, color=txt_col, zorder=3)

    # 右侧附加 ER 与 PCER 两列（表头置于矩阵内部上方对齐，避免与图题争位）
    ax.plot([k - 0.42, k - 0.42], [-0.5, k - 0.5], color=sp.INK2, lw=0.7)
    ax.text(k + 0.18, -0.72, "ER", ha="center", va="center", fontsize=7.2, fontweight="bold", color=sp.INK)
    ax.text(k + 1.08, -0.72, "PCER", ha="center", va="center", fontsize=7.2, fontweight="bold", color=sp.INK)
    for i in range(k):
        col = row_colors[i]
        fw = "bold" if i < 2 else "normal"
        ax.text(k + 0.18, i, f"{er[i]:.2f}", ha="center", va="center", fontsize=7.4, color=col, fontweight=fw)
        ax.text(k + 1.08, i, f"{pcer[i]:.0f}%", ha="center", va="center", fontsize=7.2, color=col, fontweight=fw)

    ax.set_xlim(-0.5, k + 1.55)
    ax.set_ylim(k - 0.5, -0.95)
    ax.set_xticks(range(k))
    ax.set_xticklabels([f"对比 {c}" for c in ["A", "B", "C", "D", "E"]], fontsize=6.8)
    ax.set_yticks(range(k))
    ax.set_yticklabels(["A", "B", "C", "D", "E"], fontsize=7.2)
    for idx_tick, lbl in enumerate(ax.get_yticklabels()):
        if idx_tick < 2:
            lbl.set_color(row_colors[idx_tick])
            lbl.set_fontweight("bold")
    # 将横轴说明居中于 5x5 矩阵正下方（x = 2.0），不偏向右方汇总列
    ax.text(2.0, k + 0.12, r"列中心 $j$（格内为行 $i$ 劣于列 $j$ 的概率）",
            ha="center", va="top", fontsize=7.8, color=sp.INK)
    ax.set_title("B. 两两概率矩阵与期望秩（行和加 1）", loc="left", pad=8)
    ax.grid(False)
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(length=0)

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "S21-erank")


def fig_mor():
    """S21-mor：中位比值比（MOR）的差值分布几何解释与随异质性 tau 变化曲线。"""
    z75 = float(norm.ppf(0.75))  # 0.67448975
    tau2_stroke = 0.17
    tau_stroke = np.sqrt(tau2_stroke)
    sd_diff = np.sqrt(2.0 * tau2_stroke)
    m_stroke = sd_diff * z75
    mor_stroke = float(np.exp(m_stroke))
    or975_stroke = float(np.exp(1.96 * tau_stroke))

    tau2_gusto = 0.025
    tau_gusto = np.sqrt(tau2_gusto)
    mor_gusto = float(np.exp(np.sqrt(2.0 * tau2_gusto) * z75))
    or975_gusto = float(np.exp(1.96 * tau_gusto))

    print(
        f"[S21-mor] Phi^-1(0.75) = {z75:.4f}；"
        f"卒中案例 tau^2 = {tau2_stroke:.2f} (tau = {tau_stroke:.3f})：差值 SD = {sd_diff:.3f}，"
        f"中位绝对差 m = {m_stroke:.3f}，MOR = {mor_stroke:.2f}，97.5% 上限 OR = {or975_stroke:.2f}；"
        f"GUSTO-I tau^2 = {tau2_gusto:.3f} (tau = {tau_gusto:.3f})："
        f"MOR = {mor_gusto:.2f}，97.5% 上限 OR = {or975_gusto:.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.15), gridspec_kw={"width_ratios": [1.04, 1.0]})

    # 左图：随机效应差值 D = u1 - u2 ~ N(0, 2*tau^2) 的对称分布与 75% 分位点
    ax = axes[0]
    d = np.linspace(-1.85, 1.85, 500)
    pdf_single = norm.pdf(d, 0.0, tau_stroke)
    pdf_diff = norm.pdf(d, 0.0, sd_diff)

    ax.plot(d, pdf_single, color=sp.CONTEXT, ls="--", lw=1.0, label=r"单中心效应 $u \sim N(0,\ 0.17)$")
    ax.plot(d, pdf_diff, color=sp.FOCAL, lw=1.6, label=r"两中心之差 $D = u_1 - u_2 \sim N(0,\ 0.34)$")

    mask = (d >= -m_stroke) & (d <= m_stroke)
    ax.fill_between(d[mask], 0, pdf_diff[mask], color=sp.FOCAL, alpha=0.22)
    pdf_at_m = float(norm.pdf(m_stroke, 0.0, sd_diff))
    ax.plot([-m_stroke, -m_stroke], [0, pdf_at_m], color=sp.INK2, ls=":", lw=0.9)
    ax.plot([m_stroke, m_stroke], [0, 0.88], color=sp.CONTRAST, ls="--", lw=1.35)

    ax.text(0.0, 0.16, "中间 50%\n" + r"$|D| \leq m$", ha="center", va="bottom",
            fontsize=7.0, color=sp.FOCAL, fontweight="bold")
    ax.text(-1.14, 0.04, "左尾 25%", ha="center", va="bottom", fontsize=6.6, color=sp.INK2,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    ax.text(1.14, 0.04, "右尾 25%", ha="center", va="bottom", fontsize=6.6, color=sp.INK2,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    ax.annotate(
        f"75% 分位点 $m = {m_stroke:.2f}$\n" + r"$\mathrm{MOR} = \mathrm{e}^{0.39} = " + f"{mor_stroke:.2f}$",
        xy=(m_stroke, pdf_at_m),
        xytext=(0.72, 0.72),
        fontsize=6.6, color=sp.CONTRAST, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.9),
        bbox=dict(fc="white", ec="none", pad=1.2),
    )

    ax.set_xlim(-1.85, 1.85)
    ax.set_ylim(0, 1.32)
    ax.set_xlabel(r"对数比值比尺度（卒中案例：$\tau^2 = 0.17$）")
    ax.set_ylabel("概率密度")
    ax.set_title(r"A. 差值分布为何含 $\sqrt{2}$ 与 $0.6745$", loc="left")
    ax.legend(loc="upper left", fontsize=6.3)

    # 右图：tau 与 MOR、97.5% 分位中心相对均值 OR 上限的换算曲线
    ax = axes[1]
    t = np.linspace(0.0, 0.74, 300)
    mor_curve = np.exp(np.sqrt(2.0) * z75 * t)
    or975_curve = np.exp(1.96 * t)

    ax.plot(t, mor_curve, color=sp.FOCAL, lw=1.7, label="中位比值比 MOR（随机两家中心）")
    ax.plot(t, or975_curve, color=sp.CONTRAST, ls="--", lw=1.4, label="97.5% 分位中心相对均值的 OR")

    ax.scatter([tau_gusto, tau_stroke], [mor_gusto, mor_stroke], s=28, color=sp.FOCAL, zorder=4)
    ax.scatter([tau_stroke], [or975_stroke], s=24, color=sp.CONTRAST, zorder=4)

    ax.annotate(
        "GUSTO-I\n" + r"($\tau^2 = 0.025$, MOR = " + f"{mor_gusto:.2f})",
        xy=(tau_gusto, mor_gusto), xytext=(0.03, 2.02),
        fontsize=6.4, color=sp.FOCAL,
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.8),
        bbox=dict(fc="white", ec="none", pad=1.0),
    )
    ax.annotate(
        "卒中案例\n" + r"($\tau^2 = 0.17$, MOR = " + f"{mor_stroke:.2f})",
        xy=(tau_stroke, mor_stroke), xytext=(0.45, 1.06),
        fontsize=6.4, color=sp.FOCAL,
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.8),
        bbox=dict(fc="white", ec="none", pad=1.0),
    )
    ax.annotate(
        f"卒中 97.5% 上限\nOR = {or975_stroke:.2f}",
        xy=(tau_stroke, or975_stroke), xytext=(0.15, 2.95),
        fontsize=6.4, color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8),
        bbox=dict(fc="white", ec="none", pad=1.0),
    )

    ax.set_xlim(0.0, 0.76)
    ax.set_ylim(0.92, 4.45)
    xticks = [0.0, 0.2, 0.4, 0.6, 0.7]
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{v:.1f}\n({v ** 2:.2f})" for v in xticks], fontsize=6.8)
    ax.set_xlabel(r"中心间异质性标准差 $\tau$（括号内为方差 $\tau^2$）")
    ax.set_ylabel("比值比（OR）")
    ax.set_title("B. 异质性与比值比尺度的换算", loc="left")
    ax.legend(loc="upper left", fontsize=6.3)

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "S21-mor")


def fig_funnel(seed=2021):
    """S21-funnel：60 家模拟医院病例构成校正后观测-期望死亡比（O/E）的漏斗图。"""
    rng = np.random.default_rng(seed)
    k = 60
    # 对数均匀分布的医院病例量（约 80 至 1350 例，覆盖县级医院至大型三甲中心）
    n_hosp = np.round(np.exp(np.linspace(np.log(80), np.log(1350), k))).astype(int)
    rng.shuffle(n_hosp)

    # 模拟真实的中心间微小随机变异 + 3 家明确偏离的医院（2 家高死亡，1 家低死亡）
    u_true = rng.normal(0.0, 0.09, size=k)
    order_n = np.argsort(n_hosp)
    hi_large = int(order_n[-8])   # 大医院，真实死亡偏高
    hi_mid = int(order_n[34])     # 中等规模医院，真实死亡偏高
    lo_large = int(order_n[-5])   # 大医院，真实死亡偏低
    u_true[hi_large] = 0.44
    u_true[hi_mid] = 0.54
    u_true[lo_large] = -0.52

    # 各医院存在真实病例构成差异（平均病情严重度不同）
    cm_shift = rng.normal(0.0, 0.35, size=k)

    hosp_ids, x_list, y_list = [], [], []
    for i in range(k):
        ni = n_hosp[i]
        xi = rng.normal(cm_shift[i], 1.0, size=ni)
        lp = -2.45 + 0.90 * xi + u_true[i]
        pi = 1.0 / (1.0 + np.exp(-lp))
        yi = rng.binomial(1, pi)
        hosp_ids.append(np.full(ni, i, dtype=int))
        x_list.append(xi)
        y_list.append(yi)

    hosp_all = np.concatenate(hosp_ids)
    x_all = np.concatenate(x_list)
    y_all = np.concatenate(y_list)

    # 拟合全人群病例构成校正 logistic 回归模型，计算各医院期望死亡数 E 与观测死亡数 O
    m = sm.Logit(y_all, sm.add_constant(x_all)).fit(disp=0)
    p_hat = m.predict(sm.add_constant(x_all))

    df_h = (
        pd.DataFrame({"hosp": hosp_all, "O": y_all, "E": p_hat})
        .groupby("hosp", as_index=False)
        .agg(n=("O", "size"), O=("O", "sum"), E=("E", "sum"))
    )
    df_h["OE"] = df_h["O"] / df_h["E"]
    df_h["z"] = (df_h["O"] - df_h["E"]) / np.sqrt(df_h["E"])
    df_h["abs_z"] = df_h["z"].abs()

    in95 = df_h["abs_z"] <= 1.96
    mid998 = (df_h["abs_z"] > 1.96) & (df_h["abs_z"] <= 3.09)
    out998 = df_h["abs_z"] > 3.09

    # 找出最具对比意义的“小医院高 O/E 仍在 95% 限内”与“大医院中等 O/E 已超出 99.8% 限”
    small_in = df_h[in95 & (df_h["E"] <= 18.0)].sort_values("OE", ascending=False).iloc[0]
    large_out = df_h.loc[df_h["hosp"] == hi_large].iloc[0]

    print(
        f"[S21-funnel] {k} 家医院共 {len(y_all)} 例，死亡 {int(y_all.sum())} 例（{y_all.mean():.1%}）；"
        f"期望死亡数 E 范围 {df_h['E'].min():.1f}-{df_h['E'].max():.1f}，"
        f"O/E 范围 {df_h['OE'].min():.2f}-{df_h['OE'].max():.2f}；"
        f"95% 限内 {int(in95.sum())} 家，95%-99.8% 之间 {int(mid998.sum())} 家，超出 99.8% 限 {int(out998.sum())} 家；"
        f"对比案例：小医院(n={int(small_in['n'])}, E={small_in['E']:.1f}, O={int(small_in['O'])}, O/E={small_in['OE']:.2f}, z={small_in['z']:+.2f}) 仍在 95% 限内；"
        f"大医院(n={int(large_out['n'])}, E={large_out['E']:.1f}, O={int(large_out['O'])}, O/E={large_out['OE']:.2f}, z={large_out['z']:+.2f}) 超出 99.8% 限"
    )

    fig, ax = plt.subplots(figsize=(6.4, 3.35))
    e_grid = np.linspace(max(4.0, df_h["E"].min() * 0.85), df_h["E"].max() * 1.05, 400)
    up95 = 1.0 + 1.96 / np.sqrt(e_grid)
    lo95 = np.maximum(0.0, 1.0 - 1.96 / np.sqrt(e_grid))
    up998 = 1.0 + 3.09 / np.sqrt(e_grid)
    lo998 = np.maximum(0.0, 1.0 - 3.09 / np.sqrt(e_grid))

    ax.axhline(1.0, color=sp.INK2, lw=0.9, ls="-", zorder=1)
    ax.plot(e_grid, up95, color=sp.FOCAL, ls="--", lw=1.1, label=r"95% 控制限 ($1 \pm 1.96/\sqrt{E}$)", zorder=2)
    ax.plot(e_grid, lo95, color=sp.FOCAL, ls="--", lw=1.1, zorder=2)
    ax.plot(e_grid, up998, color=sp.INK2, ls="-", lw=1.1, label=r"99.8% 控制限 ($1 \pm 3.09/\sqrt{E}$)", zorder=2)
    ax.plot(e_grid, lo998, color=sp.INK2, ls="-", lw=1.1, zorder=2)

    ax.scatter(df_h.loc[in95, "E"], df_h.loc[in95, "OE"], s=20, color=sp.FOCAL, alpha=0.68,
               edgecolors="white", linewidths=0.4, label=f"95% 控制限内 ({int(in95.sum())} 家)", zorder=3)
    # 轻微描边突出标注的小医院点，便于视线定位
    ax.scatter([small_in["E"]], [small_in["OE"]], s=30, color=sp.FOCAL,
               edgecolors=sp.INK, linewidths=0.8, zorder=5)
    if mid998.any():
        ax.scatter(df_h.loc[mid998, "E"], df_h.loc[mid998, "OE"], s=26, marker="D", color=sp.ORANGE,
                   edgecolors=sp.INK, linewidths=0.4, label=f"95%-99.8% 之间 ({int(mid998.sum())} 家)", zorder=4)
    if out998.any():
        ax.scatter(df_h.loc[out998, "E"], df_h.loc[out998, "OE"], s=34, marker="s", color=sp.CONTRAST,
                   edgecolors=sp.INK, linewidths=0.5, label=f"超出 99.8% 控制限 ({int(out998.sum())} 家)", zorder=5)

    ax.annotate(
        f"小医院：$E = {small_in['E']:.1f}$，$O/E = {small_in['OE']:.2f}$\n仍在 95% 控制限内",
        xy=(small_in["E"], small_in["OE"]),
        xytext=(24, 2.02),
        fontsize=6.8, color=sp.FOCAL,
        arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.85, connectionstyle="arc3,rad=0.08"),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=2.0),
        zorder=6,
    )
    ax.annotate(
        f"大医院：$E = {large_out['E']:.1f}$，$O/E = {large_out['OE']:.2f}$\n超出 99.8% 控制限",
        xy=(large_out["E"], large_out["OE"]),
        xytext=(84, 1.84),
        fontsize=6.8, color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.85),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=2.0),
        zorder=6,
    )

    ax.set_xlim(0, df_h["E"].max() * 1.07)
    ax.set_ylim(0.0, max(2.45, df_h["OE"].max() + 0.35))
    ax.set_xlabel(r"期望死亡数 $E$（中心病例构成校正后的精度指标）")
    ax.set_ylabel(r"病例构成校正后的观测-期望比（$O/E$ 比）")
    ax.set_title("60 家模拟医院的风险校正漏斗图", loc="left")
    ax.legend(loc="lower right", fontsize=6.4, ncol=2, columnspacing=1.0, handletextpad=0.5)

    fig.tight_layout()
    sp.save(fig, OUT / "S21-funnel")


def main():
    parser = argparse.ArgumentParser(description="生成第 21 章补充图（S21）")
    parser.add_argument("--sim-only", action="store_true", help="仅运行纯模拟/解析图，跳过需读 gusto1.csv 的图")
    args = parser.parse_args()

    if args.sim_only:
        print("[S21-slope] 按 --sim-only 参数跳过（需本机读取 ../src/supp/data/gusto1.csv）")
    else:
        fig_slope()
    fig_erank()
    fig_mor()
    fig_funnel()


if __name__ == "__main__":
    main()
