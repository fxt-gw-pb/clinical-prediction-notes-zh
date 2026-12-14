"""S03 第 3 章补充图。在卷目录（1_预测模型基础/）下运行：
    python3 code/supfig_S03.py
或指定输出目录：
    SUPFIG_OUT=/path/to/out python3 supfig_S03.py
图中引用的数字在运行时打印，图注以打印结果为准。

S03-verif    部分证实偏倚与差异性证实偏倚对诊断指标与表观风险的影响（3.2.4 节）
S03-strength 二分类预测因子的效应量、阳性率与单变量似然比卡方（理论等高线 + GUSTO-I；3.3.1 节）
S03-outcome  连续、有序与二分类结局的统计检验效能与相对信息保留（模拟与渐近效率；3.5.6 节）
S03-riley    Riley 三准则下模型开发所需 EPV 与总样本量（闭式公式；3.7.2 节）
"""
import math
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2, norm, t as student_t
from statsmodels.miscmodels.ordinal_model import OrderedModel

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)
GUSTO_DATA = Path("../src/supp/data/gusto1.csv")
PRED8 = ["SHO", "A65", "HIG", "DIA", "HYP", "HRT", "TTR", "SEX"]
PRED8_ZH = {
    "SHO": "休克",
    "A65": "年龄 > 65 岁",
    "HIG": "前壁或陈旧梗死",
    "DIA": "糖尿病",
    "HYP": "低血压",
    "HRT": "心动过速",
    "TTR": "就诊延迟 > 1 h",
    "SEX": "女性",
}


def _metrics_2x2(tp, fn, fp, tn):
    n = tp + fn + fp + tn
    prev = (tp + fn) / n
    se = tp / (tp + fn)
    sp_ = tn / (fp + tn)
    ppv = tp / (tp + fp)
    fnr_pos = fn / (fn + tn)
    or_val = (tp * tn) / (fp * fn)
    return {
        "n": n,
        "prev": prev,
        "se": se,
        "sp": sp_,
        "p_pos": ppv,
        "p_neg": fnr_pos,
        "or": or_val,
    }


def fig_verif():
    """部分证实偏倚（3.2.1 节）与差异性证实偏倚（3.2.4 节急性阑尾炎 CRP 示例）的精确对比。"""
    # 基准队列：N = 1000，真实患病率 20%（200 患病，800 无病），真灵敏度 75%，真特异度 80%
    base = _metrics_2x2(tp=150, fn=50, fp=160, tn=640)
    # 方案 B（部分证实）：阳性 100% 查金标准，阴性仅随机抽取 20% 查金标准，未证实者剔除（n = 448）
    partial = _metrics_2x2(tp=150, fn=10, fp=160, tn=128)
    # 方案 C（差异性证实）：阳性 100% 手术病理，阴性靠临床随访；假定 60% 轻症真阳性自愈被归为无病
    diff = _metrics_2x2(tp=150, fn=20, fp=160, tn=670)

    print(
        f"[S03-verif] 基准(n={base['n']}): 患病率 {base['prev']:.1%}, 灵敏度 {base['se']:.1%}, "
        f"特异度 {base['sp']:.1%}, 阳性风险 {base['p_pos']:.1%}, 阴性风险 {base['p_neg']:.1%}, OR {base['or']:.1f}"
    )
    print(
        f"[S03-verif] 部分证实(n={partial['n']}): 患病率 {partial['prev']:.1%}, 灵敏度 {partial['se']:.1%}, "
        f"特异度 {partial['sp']:.1%}, 阳性风险 {partial['p_pos']:.1%}, 阴性风险 {partial['p_neg']:.1%}, OR {partial['or']:.1f}"
    )
    print(
        f"[S03-verif] 差异性证实(n={diff['n']}): 患病率 {diff['prev']:.1%}, 灵敏度 {diff['se']:.1%}, "
        f"特异度 {diff['sp']:.1%}, 阳性风险 {diff['p_pos']:.1%}, 阴性风险 {diff['p_neg']:.1%}, OR {diff['or']:.1f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    schemes = [
        ("全员金标准（真实值）", base, sp.FOCAL),
        ("部分证实（阴性仅 20% 查金标准）", partial, sp.CONTRAST),
        ("差异性证实（阴性仅临床随访）", diff, sp.GREEN),
    ]
    w = 0.25

    ax = axes[0]
    x = np.arange(3)
    for k, (lab, m, col) in enumerate(schemes):
        vals = [100 * m["prev"], 100 * m["se"], 100 * m["sp"]]
        bars = ax.bar(x + (k - 1) * w, vals, width=w, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.1)
    ax.set_xticks(x, ["表观患病率", "表观灵敏度", "表观特异度"])
    ax.set_ylim(0, 108)
    ax.set_ylabel("百分比（%）")
    ax.grid(axis="x", visible=False)
    ax.set_title("表观患病率与诊断准确度", loc="left")

    ax = axes[1]
    x2 = np.arange(2)
    for k, (lab, m, col) in enumerate(schemes):
        vals = [100 * m["p_pos"], 100 * m["p_neg"]]
        bars = ax.bar(x2 + (k - 1) * w, vals, width=w, color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(x2, ["检验阳性组", "检验阴性组"])
    ax.set_ylim(0, 62)
    ax.set_ylabel("组内表观患病概率（%）")
    ax.grid(axis="x", visible=False)
    ax.set_title("条件患病概率与表观比值比", loc="left")
    or_box = (
        f"表观比值比（OR）\n"
        f"全员金标准：{base['or']:.1f}\n"
        f"部分证实：{partial['or']:.1f}\n"
        f"差异性证实：{diff['or']:.1f}"
    )
    ax.text(
        0.96, 0.94, or_box, transform=ax.transAxes, ha="right", va="top", fontsize=6.8,
        color=sp.INK, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=sp.LIGHT, lw=0.7),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), fontsize=7.0)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    sp.save(fig, OUT / "S03-verif")


def _binary_expected_lr_c(p, or_val, phi=0.10, n=1000):
    """二分类预测因子在给定阳性率 p、真实比值比 or_val、总体事件率 phi 与样本量 n 下的期望 LR 卡方与总体 c 统计量。"""
    r = np.asarray(or_val, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    # 求解 (1-p)*u/(1+u) + p*r*u/(1+r*u) = phi，u = exp(alpha) > 0
    a = r * (1.0 - phi)
    b = (1.0 - p_arr) + p_arr * r - phi * (1.0 + r)
    c_coef = -phi
    u = (-b + np.sqrt(b * b - 4.0 * a * c_coef)) / (2.0 * a)
    q0 = u / (1.0 + u)
    q1 = (r * u) / (1.0 + r * u)
    kl0 = q0 * np.log(q0 / phi) + (1.0 - q0) * np.log((1.0 - q0) / (1.0 - phi))
    kl1 = q1 * np.log(q1 / phi) + (1.0 - q1) * np.log((1.0 - q1) / (1.0 - phi))
    lr = 2.0 * n * ((1.0 - p_arr) * kl0 + p_arr * kl1)
    c_stat = 0.5 + p_arr * (1.0 - p_arr) * (q1 - q0) / (2.0 * phi * (1.0 - phi))
    return lr, c_stat


def fig_strength():
    """预测因子的效应量（OR）、阳性率与单变量似然比卡方（左：理论等高线；右：GUSTO-I 实证）。"""
    lr_a, c_a = _binary_expected_lr_c(0.50, 2.0, phi=0.10, n=1000)
    lr_b, c_b = _binary_expected_lr_c(0.01, 2.5, phi=0.10, n=1000)
    print(
        f"[S03-strength-theory] N=1000, 事件率 10%: "
        f"(OR=2.0, 50%) 期望 LR chi2={lr_a:.1f}, c={c_a:.3f}; "
        f"(OR=2.5, 1%) 期望 LR chi2={lr_b:.1f}, c={c_b:.3f}"
    )

    if os.environ.get("SUPFIG_SIM_ONLY") == "1":
        print("[S03-strength] 已设置 SUPFIG_SIM_ONLY=1，跳过读取 gusto1.csv（由本机运行时生成）")
        return

    try:
        df = pd.read_csv(GUSTO_DATA)
    except (FileNotFoundError, PermissionError) as exc:
        print(f"[S03-strength] 无法读取 {GUSTO_DATA}（{exc}），跳过生成（由本机运行）")
        return

    print(f"[S03-strength] GUSTO-I 列名：{df.columns.tolist()}")
    y = df["DAY30"].astype(float)
    rows = []
    for col in PRED8:
        x = df[col].astype(float)
        X = sm.add_constant(x, has_constant="add")
        m = sm.Logit(y, X).fit(disp=0, maxiter=100)
        lr_chi2 = 2.0 * (m.llf - m.llnull)
        or_val = float(np.exp(m.params[col]))
        prev = float(x.mean())
        rows.append((col, PRED8_ZH[col], prev, or_val, lr_chi2))
    res = pd.DataFrame(rows, columns=["code", "name", "prev", "or", "lr"]).sort_values("lr", ascending=True)
    summary_str = "；".join(
        f"{r['code']}({r['name']}): 阳性率 {r['prev']:.1%}, OR {r['or']:.2f}, LR {r['lr']:.0f}"
        for _, r in res.iloc[::-1].iterrows()
    )
    print(f"[S03-strength] GUSTO-I n={len(df)}, 死亡 {int(y.sum())}({y.mean():.1%}); {summary_str}")

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.1), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # 左图：理论期望 LR 卡方等高线
    ax = axes[0]
    p_grid = np.linspace(0.005, 0.50, 220)
    or_grid = np.geomspace(1.08, 10.0, 220)
    PP, OO = np.meshgrid(p_grid, or_grid)
    LR_grid, _ = _binary_expected_lr_c(PP, OO, phi=0.10, n=1000)
    levels = [2, 5, 10, 20, 40]
    cs = ax.contour(100 * PP, OO, LR_grid, levels=levels, colors=sp.INK2, linewidths=0.8, linestyles="-")
    manual_pos = [(14.0, 1.50), (14.0, 1.86), (14.0, 2.34), (14.0, 3.18), (14.0, 4.78)]
    ax.clabel(cs, fmt=lambda v: rf"$\chi^2={int(v)}$", fontsize=6.3, inline=True, inline_spacing=3, manual=manual_pos)
    ax.scatter([50.0], [2.0], color=sp.FOCAL, s=36, zorder=4)
    ax.scatter([1.0], [2.5], color=sp.CONTRAST, s=36, zorder=4)
    ax.annotate(
        f"OR = 2.0，阳性率 50%\n期望 $\\chi^2$ = {lr_a:.1f}（$c$ = {c_a:.3f}）",
        xy=(50.0, 2.0), xytext=(22.0, 1.02), fontsize=6.3, color=sp.FOCAL, va="bottom",
        arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.8),
        bbox=dict(fc="white", ec="none", pad=0.8),
    )
    ax.annotate(
        f"OR = 2.5，阳性率 1%\n期望 $\\chi^2$ = {lr_b:.1f}（$c$ = {c_b:.3f}）",
        xy=(1.0, 2.5), xytext=(19.0, 6.7), fontsize=6.3, color=sp.CONTRAST, va="bottom",
        arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.8),
        bbox=dict(fc="white", ec="none", pad=0.8),
    )
    ax.set_yscale("log")
    ax.set_yticks([1, 1.5, 2, 3, 5, 8])
    ax.set_yticklabels(["1", "1.5", "2", "3", "5", "8"])
    ax.set_xlim(-1.5, 53.0)
    ax.set_ylim(0.96, 11.5)
    ax.set_xlabel("预测因子阳性率（%）")
    ax.set_ylabel("真实比值比（OR，对数刻度）")
    ax.set_title(r"理论等 $\chi^2$ 线（$N = 1000$，事件率 10%）", loc="left")

    # 右图：GUSTO-I 8 个核心二分类预测因子单变量 LR 卡方排位
    ax = axes[1]
    colors = [sp.CONTRAST if pr < 0.10 else sp.FOCAL for pr in res["prev"]]
    ypos = np.arange(len(res))
    ax.barh(ypos, res["lr"], color=colors, height=0.65)
    max_lr = float(res["lr"].max())
    for i, (_, r) in enumerate(res.iterrows()):
        prev_txt = f"{r['prev']:.1%}" if r["prev"] < 0.05 else f"{r['prev']:.0%}"
        ax.text(
            r["lr"] + max_lr * 0.025, i,
            f"OR = {r['or']:.1f}（{prev_txt}）",
            va="center", ha="left", fontsize=6.6, color=sp.INK,
        )
    ax.set_yticks(ypos, res["name"].tolist(), fontsize=7.2)
    ax.set_xlim(0, max_lr * 1.56)
    ax.set_xlabel("单变量似然比 $\\chi^2$（1 df）")
    ax.grid(axis="y", visible=False)
    ax.set_title("GUSTO-I 实证（n = 40 830）", loc="left")
    ax.legend(
        handles=[Patch(fc=sp.FOCAL, label=r"阳性率 $\geq$ 10%"), Patch(fc=sp.CONTRAST, label="阳性率 < 10%")],
        loc="lower right", fontsize=6.6,
    )

    fig.tight_layout()
    sp.save(fig, OUT / "S03-strength")


def _po_lrt_2xk(n0, n1):
    """2xK 列联表上比例优势模型（cumulative logit）对二分类预测因子的 1 df 似然比检验统计量。"""
    n_tot = n0 + n1
    # 剔除两端全零类别以保证累积阈值可识别
    keep = n_tot > 0
    c0, c1, ct = n0[keep], n1[keep], n_tot[keep]
    k = len(ct)
    if k < 2:
        return 0.0
    p_null = ct / ct.sum()
    ll_null = float(np.sum(ct * np.log(p_null)))
    cum = np.cumsum(p_null[:-1])
    # 初始截距参数化为递增量，保证 alpha_1 < alpha_2 < ... < alpha_{K-1}
    a0 = np.log(cum / (1.0 - cum))
    init = np.empty(k)
    init[0] = a0[0]
    if k > 2:
        init[1 : k - 1] = np.log(np.maximum(np.diff(a0), 1e-4))
    init[k - 1] = 0.0

    def neg_ll(theta):
        alphas = np.empty(k - 1)
        alphas[0] = theta[0]
        if k > 2:
            alphas[1:] = theta[0] + np.cumsum(np.exp(np.clip(theta[1 : k - 1], -20, 20)))
        beta = theta[k - 1]
        f0 = np.concatenate(([0.0], expit(alphas), [1.0]))
        f1 = np.concatenate(([0.0], expit(alphas - beta), [1.0]))
        p0 = np.diff(f0)
        p1 = np.diff(f1)
        if np.any(p0 <= 1e-15) or np.any(p1 <= 1e-15):
            return 1e12
        return -float(np.sum(c0 * np.log(p0)) + np.sum(c1 * np.log(p1)))

    res = minimize(neg_ll, init, method="BFGS", options={"gtol": 1e-7})
    ll_alt = -float(res.fun)
    return max(0.0, 2.0 * (ll_alt - ll_null))


def _binary_lrt_2x2(a, b, c, d):
    """2x2 表的精确 logistic 似然比统计量（G 统计量）。"""
    obs = np.array([[a, b], [c, d]], dtype=float)
    rsum = obs.sum(axis=1, keepdims=True)
    csum = obs.sum(axis=0, keepdims=True)
    tot = obs.sum()
    exp = rsum * csum / tot
    mask = obs > 0
    return max(0.0, float(2.0 * np.sum(obs[mask] * np.log(obs[mask] / exp[mask]))))


def _exact_po_are(probs):
    """正态潜变量离散化为类别概率 probs 时的比例优势模型相对 OLS 的精确 Pitman 渐近相对效率。"""
    probs = np.asarray(probs, dtype=float)
    probs = probs / probs.sum()
    cum = np.cumsum(probs[:-1])
    cuts = norm.ppf(cum)
    phi_c = norm.pdf(cuts)
    num = float(np.sum((probs[:-1] + probs[1:]) * phi_c)) ** 2
    den = (1.0 - float(np.sum(probs ** 3))) / 3.0
    return num / den


def fig_outcome(seed=303, n=300, reps=1000):
    """同一潜正态结局在连续、5 级有序与二分类尺度下的检验效能（模拟）及相对信息量（解析）。"""
    # 先与 statsmodels OrderedModel 交叉校验一次 2xK 比例优势似然比统计量
    rng_chk = np.random.default_rng(1)
    y_chk = rng_chk.normal(0.4 * np.r_[np.zeros(150), np.ones(150)], 1.0)
    x_chk = np.r_[np.zeros(150), np.ones(150)]
    q5 = norm.ppf([0.2, 0.4, 0.6, 0.8])
    cat_chk = np.digitize(y_chk, q5)
    n0_chk = np.bincount(cat_chk[:150], minlength=5)
    n1_chk = np.bincount(cat_chk[150:], minlength=5)
    lr_fast = _po_lrt_2xk(n0_chk, n1_chk)
    m_alt = OrderedModel(cat_chk, x_chk[:, None], distr="logit").fit(method="bfgs", disp=False)
    lr_sm = 2.0 * (m_alt.llf - m_alt.llnull)
    assert abs(lr_fast - lr_sm) < 1e-4, f"PO LRT mismatch: {lr_fast} vs {lr_sm}"

    rng = np.random.default_rng(seed)
    n0 = n // 2
    n1 = n - n0
    betas = np.array([0.0, 0.10, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60])
    crit_t = student_t.ppf(0.975, df=n - 2)
    crit_chi2 = chi2.ppf(0.95, df=1)
    cut_20 = norm.ppf(0.80)

    pw_cont, pw_ord5, pw_bin50, pw_bin20 = [], [], [], []
    for beta in betas:
        y0 = rng.normal(0.0, 1.0, size=(reps, n0))
        y1 = rng.normal(beta, 1.0, size=(reps, n1))

        # 1. 连续结局：两样本 t 检验（等价于 OLS）
        m0, m1 = y0.mean(axis=1), y1.mean(axis=1)
        s2 = (np.sum((y0 - m0[:, None]) ** 2, axis=1) + np.sum((y1 - m1[:, None]) ** 2, axis=1)) / (n - 2)
        t_stat = np.abs(m1 - m0) / np.sqrt(s2 * (1.0 / n0 + 1.0 / n1))
        pw_cont.append(float(np.mean(t_stat > crit_t)))

        # 2. 5 级有序（等分五分位）：比例优势模型 1 df LRT
        hits_ord = 0
        c0_all = np.digitize(y0, q5)
        c1_all = np.digitize(y1, q5)
        for r in range(reps):
            cnt0 = np.bincount(c0_all[r], minlength=5)
            cnt1 = np.bincount(c1_all[r], minlength=5)
            if _po_lrt_2xk(cnt0, cnt1) > crit_chi2:
                hits_ord += 1
        pw_ord5.append(hits_ord / reps)

        # 3 & 4. 二分类（50% 切点与 20% 切点）：logistic 1 df LRT
        hits_50, hits_20 = 0, 0
        a50 = np.sum(y0 > 0.0, axis=1)
        c50 = np.sum(y1 > 0.0, axis=1)
        a20 = np.sum(y0 > cut_20, axis=1)
        c20 = np.sum(y1 > cut_20, axis=1)
        for r in range(reps):
            if _binary_lrt_2x2(a50[r], n0 - a50[r], c50[r], n1 - c50[r]) > crit_chi2:
                hits_50 += 1
            if _binary_lrt_2x2(a20[r], n0 - a20[r], c20[r], n1 - c20[r]) > crit_chi2:
                hits_20 += 1
        pw_bin50.append(hits_50 / reps)
        pw_bin20.append(hits_20 / reps)

    i35 = int(np.argmin(np.abs(betas - 0.35)))
    print(
        f"[S03-outcome] n={n}, beta=0.35 检验效能({reps}次模拟): "
        f"连续 {pw_cont[i35]:.1%}, 5级有序 {pw_ord5[i35]:.1%}, "
        f"二分类50% {pw_bin50[i35]:.1%}, 二分类20% {pw_bin20[i35]:.1%}"
    )

    # 右图：精确 Pitman 渐近相对效率（相对连续结局 OLS = 100%）
    scales = [
        ("连续结局（OLS）", 1.0, sp.FOCAL),
        ("5 级有序（等分）", _exact_po_are([0.2] * 5), sp.GREEN),
        ("3 级有序（等分）", _exact_po_are([1 / 3] * 3), sp.SKY),
        ("5 级有序（GOS 比例）", _exact_po_are([0.23, 0.04, 0.12, 0.16, 0.45]), sp.GREEN),
        ("二分类（50% 切点）", _exact_po_are([0.5, 0.5]), sp.ORANGE),
        ("二分类（20% 切点）", _exact_po_are([0.8, 0.2]), sp.CONTRAST),
        ("二分类（10% 切点）", _exact_po_are([0.9, 0.1]), sp.CONTRAST),
    ]
    print(
        "[S03-outcome] 相对信息量(ARE): "
        + "；".join(f"{lab} {100 * val:.1f}%" for lab, val, _ in scales)
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), gridspec_kw={"width_ratios": [1.08, 1.05]})

    ax = axes[0]
    ax.plot(betas, 100 * np.array(pw_cont), "-o", ms=3, color=sp.FOCAL, label="连续结局")
    ax.plot(betas, 100 * np.array(pw_ord5), "-s", ms=3, color=sp.GREEN, label="5 级有序（等分）")
    ax.plot(betas, 100 * np.array(pw_bin50), "-^", ms=3, color=sp.ORANGE, label="二分类（50% 切点）")
    ax.plot(betas, 100 * np.array(pw_bin20), "-d", ms=3, color=sp.CONTRAST, label="二分类（20% 切点）")
    ax.axhline(80, color=sp.INK2, ls="--", lw=0.8)
    ax.text(0.01, 82, "80% 效能", fontsize=6.6, color=sp.INK2, va="bottom")
    ax.set_xlim(0, 0.61)
    ax.set_ylim(0, 104)
    ax.set_xlabel(r"潜在效应量 $\beta$（标准差单位）")
    ax.set_ylabel("检验效能（%）")
    ax.legend(loc="lower right", fontsize=6.6)
    ax.set_title(rf"检验效能曲线（$n = {n}$，$\alpha = 0.05$）", loc="left")

    ax = axes[1]
    rev = scales[::-1]
    y_pos = np.arange(len(rev))
    vals_pct = [100 * s[1] for s in rev]
    ax.barh(y_pos, vals_pct, color=[s[2] for s in rev], height=0.64)
    for i, v in enumerate(vals_pct):
        ax.text(v + 1.8, i, f"{v:.1f}%", va="center", ha="left", fontsize=6.7, color=sp.INK)
    ax.set_yticks(y_pos, [s[0] for s in rev], fontsize=7.0)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlim(0, 118)
    ax.set_xlabel("相对有效信息量（连续结局 = 100%）")
    ax.grid(axis="y", visible=False)
    ax.set_title("不同结局尺度的信息保留率", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S03-outcome")


def _riley_binary(p_params, phi, r2_nag, s_target=0.90, r2_diff=0.05, delta=0.05, ceil_int=False):
    """Riley 等（2019, 2020）二分类结局三准则最小样本量（与 CRAN pmsampsize_bin.R 一致）。"""
    ln_l0_per_n = phi * np.log(phi) + (1.0 - phi) * np.log(1.0 - phi)
    max_r2_cs = 1.0 - np.exp(2.0 * ln_l0_per_n)
    r2_cs = r2_nag * max_r2_cs
    n1 = p_params / ((s_target - 1.0) * np.log(1.0 - r2_cs / s_target))
    s2 = r2_cs / (r2_cs + r2_diff * max_r2_cs)
    n2 = p_params / ((s2 - 1.0) * np.log(1.0 - r2_cs / s2))
    n3 = ((1.96 / delta) ** 2) * phi * (1.0 - phi)
    if ceil_int:
        n1_i, n2_i, n3_i = math.ceil(float(n1)), math.ceil(float(n2)), math.ceil(float(n3))
        n_req = max(n1_i, n2_i, n3_i)
        return n_req, n_req * phi / p_params, (n1_i, n2_i, n3_i)
    n_req = np.maximum(np.maximum(n1, n2), n3)
    epv_req = n_req * phi / p_params
    return n_req, epv_req


def fig_riley():
    """Riley 三准则下二分类预测模型开发所需的 EPV 与总样本量（P = 10, S = 0.9, delta = 0.05）。"""
    p_params = 10
    phis = [0.05, 0.15, 0.30, 0.50]
    cols = [sp.FOCAL, sp.GREEN, sp.ORANGE, sp.CONTRAST]
    r2_grid = np.linspace(0.10, 0.55, 250)

    # 打印关键点数值（与 CRAN pmsampsize 一致取整数上限）
    for r2_pt in (0.15, 0.25, 0.50):
        parts = []
        for phi in phis:
            n_req, epv_req, ns = _riley_binary(p_params, phi, r2_pt, ceil_int=True)
            parts.append(f"phi={phi:.0%}: N={n_req} (n1={ns[0]},n2={ns[1]},n3={ns[2]}), EPV={epv_req:.1f}")
        print(f"[S03-riley] P={p_params}, Nagelkerke R2={r2_pt:.2f} -> " + " | ".join(parts))

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))

    for phi, col in zip(phis, cols):
        n_req, epv_req = _riley_binary(p_params, phi, r2_grid, ceil_int=False)
        lab = f"事件率 {phi:.0%}"
        axes[0].plot(r2_grid, epv_req, color=col, lw=1.6, label=lab)
        axes[1].plot(r2_grid, n_req, color=col, lw=1.6)

    ax = axes[0]
    ax.axhline(10, color=sp.INK2, ls="--", lw=0.8)
    ax.axhline(20, color=sp.INK2, ls=":", lw=0.8)
    ax.text(0.545, 10.6, "EPV = 10", ha="right", va="bottom", fontsize=6.6, color=sp.INK2)
    ax.text(0.545, 20.6, "EPV = 20", ha="right", va="bottom", fontsize=6.6, color=sp.INK2)
    ax.annotate(
        "准则 3 下限\n（N = 385，EPV = 19.2）",
        xy=(0.36, 19.2), xytext=(0.25, 36.0), fontsize=6.5, color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.8),
        bbox=dict(fc="white", ec="none", pad=1.0),
    )
    ax.set_xlim(0.10, 0.55)
    ax.set_ylim(0, 62)
    ax.set_xlabel(r"预期校正 Nagelkerke $R^2$")
    ax.set_ylabel("所需 EPV（每参数事件数）")
    ax.set_title("所需 EPV：事件率越高越易超过 10", loc="left")

    ax = axes[1]
    ax.set_xlim(0.10, 0.55)
    ax.set_ylim(0, 2900)
    ax.set_xlabel(r"预期校正 Nagelkerke $R^2$")
    ax.set_ylabel(r"所需总样本量 $N$")
    ax.set_title("所需总样本量：事件率越低越大", loc="left")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03), fontsize=7.0)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    sp.save(fig, OUT / "S03-riley")


if __name__ == "__main__":
    fig_verif()
    fig_strength()
    fig_outcome()
    fig_riley()
