"""S04b 第 4 章（4.4-4.8 节）补充图。在卷目录（1_预测模型基础/）下运行：
    python3 code/supfig_S04b.py
可通过环境变量 SUPFIG_OUT 指定输出目录（默认 figures/sup）。
图中引用的数字在运行时打印，图注以打印结果为准。

S04b-po-probs   比例优势模型从累积概率到各有序等级概率（4.4.1 节）
S04b-cox-ph     比例风险假定下的预测曲线与非比例风险带来的预测偏差（4.5.3 节）
S04b-comprisk   竞争死亡强度对精算风险（1 - KM）与实际风险（CIF）差异的影响（4.6.2 节）
S04b-dynamic    联合模型随纵向标志物更新的个体动态生存预测（4.7.2 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from statsmodels.duration.hazard_regression import PHReg

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def fig_po_probs():
    """4.4.1 节：4 级有序结局（仿 GOS 12/3/4/5）的比例优势模型。"""
    age = np.linspace(20, 85, 326)
    z = (age - 50.0) / 10.0
    a3, a4, a5 = 1.20, 0.25, -0.95
    beta = -0.60  # 每增加 10 岁，OR = exp(-0.60) ≈ 0.55

    c3 = expit(a3 + beta * z)  # P(Y >= 3)
    c4 = expit(a4 + beta * z)  # P(Y >= 4)
    c5 = expit(a5 + beta * z)  # P(Y >= 5)

    p12 = 1.0 - c3
    p3 = c3 - c4
    p4 = c4 - c5
    p5 = c5

    i50 = int(np.argmin(np.abs(age - 50.0)))
    i25 = int(np.argmin(np.abs(age - 25.0)))
    i75 = int(np.argmin(np.abs(age - 75.0)))
    i4_pk = int(np.argmax(p4))
    i3_pk = int(np.argmax(p3))

    print(
        f"[S04b-po-probs] 截距 ({a3:.2f}, {a4:.2f}, {a5:.2f})，斜率 {beta:.2f}/10岁（OR={np.exp(beta):.2f}）；"
        f"50岁累积概率 P(>=3)={c3[i50]:.1%}、P(>=4)={c4[i50]:.1%}、P(>=5)={c5[i50]:.1%}；"
        f"50岁等级概率 GOS 1-2={p12[i50]:.1%}、GOS 3={p3[i50]:.1%}、GOS 4={p4[i50]:.1%}、GOS 5={p5[i50]:.1%}；"
        f"GOS 4 峰值 {p4[i4_pk]:.1%}（{age[i4_pk]:.0f}岁），GOS 3 峰值 {p3[i3_pk]:.1%}（{age[i3_pk]:.0f}岁）；"
        f"25岁与75岁 GOS 5 分别为 {p5[i25]:.1%} 与 {p5[i75]:.1%}，GOS 1-2 分别为 {p12[i25]:.1%} 与 {p12[i75]:.1%}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.0))

    # 左图：累积概率曲线 + 50 岁纵向差值分解
    ax = axes[0]
    ax.plot(age, c3, color=sp.FOCAL, lw=1.6, label="P(GOS >= 3)")
    ax.plot(age, c4, color=sp.GREEN, lw=1.6, label="P(GOS >= 4)")
    ax.plot(age, c5, color=sp.CONTRAST, lw=1.6, label="P(GOS = 5)")

    x0 = 50.0
    bounds = [0.0, c5[i50], c4[i50], c3[i50], 1.0]
    seg_cols = [sp.FOCAL, sp.GREEN, sp.ORANGE, sp.CONTRAST]
    seg_labs = [
        f"GOS 5: {p5[i50]:.1%}",
        f"GOS 4: {p4[i50]:.1%}",
        f"GOS 3: {p3[i50]:.1%}",
        f"GOS 1-2: {p12[i50]:.1%}",
    ]
    # 手动微调 4 个标注落点，全部置于空白区，避免触碰曲线
    lab_xy = [
        (55.5, 0.055),  # GOS 5（橙线下方空白）
        (68.0, 0.61),   # GOS 4（蓝线上方空白）
        (64.0, 0.76),   # GOS 3（蓝线上方空白）
        (57.5, 0.91),   # GOS 1-2（顶部空白）
    ]
    for lo, hi, colr, lab, xy_t in zip(bounds[:-1], bounds[1:], seg_cols, seg_labs, lab_xy):
        ax.plot([x0, x0], [lo + 0.008, hi - 0.008], color=colr, lw=2.8, solid_capstyle="butt", zorder=3)
        mid = 0.5 * (lo + hi)
        ax.annotate(
            lab,
            xy=(x0 + 0.7, mid),
            xytext=xy_t,
            va="center",
            ha="left",
            fontsize=6.5,
            color=colr,
            arrowprops=dict(arrowstyle="-", color=colr, lw=0.65),
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6),
        )
    ax.scatter([x0, x0, x0], [c3[i50], c4[i50], c5[i50]], s=18, color=sp.INK, zorder=4)
    ax.text(x0, 1.025, "50 岁处切分", ha="center", va="bottom", fontsize=6.5, color=sp.INK2)

    ax.set_xlim(20, 85)
    ax.set_ylim(0, 1.10)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("年龄（岁）")
    ax.set_ylabel("累积概率")
    ax.set_title("三条累积曲线共享同一斜率", loc="left")
    ax.legend(loc="lower left", fontsize=6.5, handlelength=1.5)

    # 右图：相邻做差得到的四个有序等级预测概率
    ax = axes[1]
    ax.plot(age, p5, color=sp.FOCAL, lw=1.6, label="GOS 5（恢复良好）")
    ax.plot(age, p4, color=sp.GREEN, lw=1.6, label="GOS 4（中度残疾）")
    ax.plot(age, p3, color=sp.ORANGE, lw=1.6, label="GOS 3（重度残疾）")
    ax.plot(age, p12, color=sp.CONTRAST, lw=1.6, label="GOS 1-2（死亡/植物状态）")
    ax.axvline(x0, color=sp.LIGHT, ls="--", lw=0.9, zorder=1)
    ax.scatter([x0] * 4, [p5[i50], p4[i50], p3[i50], p12[i50]], s=16,
               color=[sp.FOCAL, sp.GREEN, sp.ORANGE, sp.CONTRAST], zorder=4)

    ax.set_xlim(20, 85)
    ax.set_ylim(0, 0.86)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("年龄（岁）")
    ax.set_ylabel("单个等级的预测概率")
    ax.set_title("相邻做差得到四个等级的预测概率", loc="left")
    ax.legend(loc="upper center", ncol=2, fontsize=6.3, columnspacing=0.8, handlelength=1.4)

    fig.tight_layout(w_pad=1.5)
    sp.save(fig, OUT / "S04b-po-probs")


def _km_curve(time, event, t_max=5.0):
    """计算 Kaplan-Meier 生存曲线（返回阶梯图坐标 t, S）。"""
    order = np.argsort(time)
    t_s = time[order]
    e_s = event[order]
    ev_times = np.unique(t_s[e_s == 1])

    ts = [0.0]
    ss = [1.0]
    surv = 1.0
    for tj in ev_times:
        if tj > t_max:
            break
        n_risk = np.sum(t_s >= tj)
        d_j = np.sum((t_s == tj) & (e_s == 1))
        if n_risk > 0 and d_j > 0:
            surv *= 1.0 - d_j / n_risk
            ts.append(tj)
            ss.append(surv)
    ts.append(t_max)
    ss.append(surv)
    return np.array(ts), np.array(ss)


def _eval_step(ts, ys, t_query):
    """在右连续阶梯函数 (ts, ys) 上取值。"""
    idx = np.searchsorted(ts, t_query, side="right") - 1
    idx = np.clip(idx, 0, len(ys) - 1)
    return ys[idx]


def fig_cox_ph(seed=2026045):
    """4.5.2-4.5.3 节：比例风险预测曲线与非比例风险下 Cox PH 预测偏差。"""
    # 左图：解析曲线 S(t | X) = S0(t)^HR，Weibull 基线 S0(5) = 0.70
    t_grid = np.linspace(0, 5.0, 250)
    lam0_5 = -np.log(0.70)
    k_wb = 1.2
    cumhaz0 = lam0_5 * (t_grid / 5.0) ** k_wb
    s0 = np.exp(-cumhaz0)
    hrs = [0.5, 1.0, 2.0, 4.0]
    s5_vals = {hr: 0.70 ** hr for hr in hrs}

    # 右图：模拟非比例风险队列（n = 4000，1:1 分组）
    # X=0: 恒定危险率 h0 = 0.08/年
    # X=1: 0-1 年 h1 = 0.40/年（真 HR = 5.0），1-5 年 h1 = 0.06/年（真 HR = 0.75）
    rng = np.random.default_rng(seed)
    n = 4000
    x = np.concatenate([np.zeros(n // 2), np.ones(n // 2)])
    h0 = 0.08
    h1_early, h1_late = 0.40, 0.06
    t_cut, t_max = 1.0, 5.0

    u = rng.uniform(0.0, 1.0, n)
    neg_log_u = -np.log(u)
    t_ev = np.empty(n)
    m0 = x == 0
    t_ev[m0] = neg_log_u[m0] / h0

    m1 = x == 1
    cum_at_cut = h1_early * t_cut
    e_early = m1 & (neg_log_u <= cum_at_cut)
    e_late = m1 & (neg_log_u > cum_at_cut)
    t_ev[e_early] = neg_log_u[e_early] / h1_early
    t_ev[e_late] = t_cut + (neg_log_u[e_late] - cum_at_cut) / h1_late

    t_cens = np.minimum(rng.exponential(1.0 / 0.03, n), t_max)
    obs_t = np.minimum(t_ev, t_cens)
    obs_e = (t_ev <= t_cens).astype(int)

    # 拟合全时段标准 Cox PH 模型
    res_full = PHReg(obs_t, x[:, None], status=obs_e).fit()
    beta_hat = float(res_full.params[0])
    hr_hat = np.exp(beta_hat)

    # 显式计算 Breslow 基线累积危险率（对应 X = 0）
    ev_times = np.unique(obs_t[obs_e == 1])
    ev_times = ev_times[ev_times <= t_max]
    eb = np.exp(beta_hat)
    bh_t = [0.0]
    bh_H = [0.0]
    cum_h = 0.0
    for tj in ev_times:
        at_risk = obs_t >= tj
        n0_r = np.sum(at_risk & m0)
        n1_r = np.sum(at_risk & m1)
        dj = np.sum((obs_t == tj) & (obs_e == 1))
        denom = n0_r + n1_r * eb
        if denom > 0 and dj > 0:
            cum_h += dj / denom
            bh_t.append(tj)
            bh_H.append(cum_h)
    bh_t.append(t_max)
    bh_H.append(cum_h)
    bh_t = np.array(bh_t)
    bh_H = np.array(bh_H)
    cox_s0 = np.exp(-bh_H)
    cox_s1 = np.exp(-bh_H * eb)

    # 分时段 Cox HR（0-1 年 与 1-5 年）
    t_e1 = np.minimum(obs_t, t_cut)
    e_e1 = ((obs_e == 1) & (obs_t <= t_cut)).astype(int)
    hr_early_hat = float(np.exp(PHReg(t_e1, x[:, None], status=e_e1).fit().params[0]))

    keep_late = obs_t > t_cut
    t_l2 = obs_t[keep_late] - t_cut
    e_l2 = obs_e[keep_late]
    x_l2 = x[keep_late]
    hr_late_hat = float(np.exp(PHReg(t_l2, x_l2[:, None], status=e_l2).fit().params[0]))

    km_t0, km_s0 = _km_curve(obs_t[m0], obs_e[m0], t_max)
    km_t1, km_s1 = _km_curve(obs_t[m1], obs_e[m1], t_max)

    km1_1y, cox1_1y = float(_eval_step(km_t1, km_s1, 1.0)), float(_eval_step(bh_t, cox_s1, 1.0))
    km0_1y, cox0_1y = float(_eval_step(km_t0, km_s0, 1.0)), float(_eval_step(bh_t, cox_s0, 1.0))
    km1_5y, cox1_5y = float(_eval_step(km_t1, km_s1, 5.0)), float(_eval_step(bh_t, cox_s1, 5.0))
    km0_5y, cox0_5y = float(_eval_step(km_t0, km_s0, 5.0)), float(_eval_step(bh_t, cox_s0, 5.0))
    gap1_1y = (cox1_1y - km1_1y) * 100.0
    gap0_1y = (km0_1y - cox0_1y) * 100.0

    print(
        f"[S04b-cox-ph] 左图5年生存率: HR=0.5->{s5_vals[0.5]:.1%}, HR=1->{s5_vals[1.0]:.1%}, "
        f"HR=2->{s5_vals[2.0]:.1%}, HR=4->{s5_vals[4.0]:.1%}; "
        f"右图(n={n}): 全期Cox HR={hr_hat:.2f}, 0-1年HR={hr_early_hat:.2f}, 1-5年HR={hr_late_hat:.2f}; "
        f"高危组1年生存 KM={km1_1y:.1%} vs Cox={cox1_1y:.1%}(差{gap1_1y:.1f}个百分点), 5年生存 KM={km1_5y:.1%} vs Cox={cox1_5y:.1%}; "
        f"低危组1年生存 KM={km0_1y:.1%} vs Cox={cox0_1y:.1%}(差{gap0_1y:.1f}个百分点), 5年生存 KM={km0_5y:.1%} vs Cox={cox0_5y:.1%}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.0))

    # 左图：比例风险成立
    ax = axes[0]
    styles = [
        (0.5, sp.GREEN, "-", f"HR = 0.5 ({s5_vals[0.5]:.1%})"),
        (1.0, sp.INK2, "--", f"HR = 1.0 基线 ({s5_vals[1.0]:.1%})"),
        (2.0, sp.FOCAL, "-", f"HR = 2.0 ({s5_vals[2.0]:.1%})"),
        (4.0, sp.CONTRAST, "-", f"HR = 4.0 ({s5_vals[4.0]:.1%})"),
    ]
    for hr, colr, ls, lab in styles:
        y = s0 ** hr
        ax.plot(t_grid, y, color=colr, ls=ls, lw=1.6)
        ax.text(5.12, y[-1], lab, va="center", ha="left", fontsize=6.4, color=colr)
    ax.set_xlim(0, 7.25)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_ylim(0, 1.04)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("随访时间（年）")
    ax.set_ylabel("预测生存概率")
    ax.set_title("比例风险：基线生存的 HR 次方", loc="left")

    # 右图：非比例风险下 KM vs Cox PH
    ax = axes[1]
    ax.step(km_t0, km_s0, where="post", color=sp.FOCAL, lw=1.6, label="低危组：KM")
    ax.step(bh_t, cox_s0, where="post", color=sp.FOCAL, lw=1.3, ls="--", label="低危组：Cox PH")
    ax.step(km_t1, km_s1, where="post", color=sp.CONTRAST, lw=1.6, label="高危组：KM")
    ax.step(bh_t, cox_s1, where="post", color=sp.CONTRAST, lw=1.3, ls="--", label="高危组：Cox PH")
    ax.axvline(1.0, color=sp.LIGHT, ls=":", lw=1.0, zorder=1)

    # 顶部空白区放分时段 HR 说明，绝不压图例或曲线
    ax.text(0.5, 0.57, f"0-1 年\nHR={hr_early_hat:.2f}", ha="center", va="center",
            fontsize=6.4, color=sp.INK2, bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    ax.text(3.35, 0.96, f"1-5 年 HR = {hr_late_hat:.2f}\n全期 Cox 合并 HR = {hr_hat:.2f}",
            ha="center", va="top", fontsize=6.4, color=sp.INK2,
            bbox=dict(fc="white", ec="none", alpha=0.88, pad=0.8))

    ax.annotate(
        f"1 年时高危组 Cox\n高估 {gap1_1y:.1f} 个百分点",
        xy=(1.03, 0.5 * (km1_1y + cox1_1y)),
        xytext=(1.75, 0.49),
        fontsize=6.4,
        color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.7),
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=0.8),
    )

    ax.set_xlim(0, 5.1)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_ylim(0.28, 1.04)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("随访时间（年）")
    ax.set_ylabel("生存概率")
    ax.set_title("早期高危、后期衰减：Cox PH 预测偏离", loc="left")
    ax.legend(loc="lower left", fontsize=6.3, ncol=2, columnspacing=0.9, handlelength=1.8)

    fig.tight_layout(w_pad=1.5)
    sp.save(fig, OUT / "S04b-cox-ph")


def _competing_curves(time, status, t_max=12.0):
    """计算目标事件（status=1）的精算 1-KM、Aalen-Johansen CIF1 与竞争事件 CIF2。"""
    order = np.argsort(time)
    t_s = time[order]
    s_s = status[order]
    ev_times = np.unique(t_s[s_s > 0])

    ts = [0.0]
    one_m_km = [0.0]
    cif1 = [0.0]
    cif2 = [0.0]

    s_km1 = 1.0
    s_all = 1.0
    c1 = 0.0
    c2 = 0.0

    for tj in ev_times:
        if tj > t_max:
            break
        n_risk = np.sum(t_s >= tj)
        d1 = np.sum((t_s == tj) & (s_s == 1))
        d2 = np.sum((t_s == tj) & (s_s == 2))
        if n_risk == 0:
            continue
        c1 += s_all * (d1 / n_risk)
        c2 += s_all * (d2 / n_risk)
        s_all *= 1.0 - (d1 + d2) / n_risk
        if d1 > 0:
            s_km1 *= 1.0 - d1 / n_risk
        ts.append(tj)
        one_m_km.append(1.0 - s_km1)
        cif1.append(c1)
        cif2.append(c2)

    ts.append(t_max)
    one_m_km.append(1.0 - s_km1)
    cif1.append(c1)
    cif2.append(c2)
    return np.array(ts), np.array(one_m_km), np.array(cif1), np.array(cif2)


def fig_comprisk(seed=2026046):
    """4.6.2 节：相同目标事件危险率下，低/高竞争死亡强度对 1 - KM 与 CIF 差异的影响。"""
    rng = np.random.default_rng(seed)
    n = 3000
    t_max = 12.0
    lam1 = 0.025  # 目标事件特定原因危险率（两组相同）
    lam_c = 0.020  # 独立随机失访

    scenarios = [
        ("低竞争死亡人群（例如较年轻队列）", 0.005),
        ("高竞争死亡人群（例如高龄队列）", 0.080),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.9), sharey=True)
    summary_parts = []

    for idx, (title, lam2) in enumerate(scenarios):
        t1 = rng.exponential(1.0 / lam1, n)
        t2 = rng.exponential(1.0 / lam2, n)
        tc = np.minimum(rng.exponential(1.0 / lam_c, n), t_max)
        obs_t = np.minimum(np.minimum(t1, t2), tc)
        status = np.zeros(n, dtype=int)
        status[(t1 <= t2) & (t1 <= tc)] = 1
        status[(t2 < t1) & (t2 <= tc)] = 2

        ts, km_risk, cif1, cif2 = _competing_curves(obs_t, status, t_max)
        km_10, cif_10 = float(_eval_step(ts, km_risk, 10.0)), float(_eval_step(ts, cif1, 10.0))
        km_12, cif_12 = float(_eval_step(ts, km_risk, 12.0)), float(_eval_step(ts, cif1, 12.0))
        c2_12 = float(_eval_step(ts, cif2, 12.0))
        gap_12 = km_12 - cif_12
        rel_12 = (km_12 / cif_12 - 1.0) * 100.0
        n1, n2 = int(np.sum(status == 1)), int(np.sum(status == 2))

        tag = "低竞争组" if idx == 0 else "高竞争组"
        summary_parts.append(
            f"{tag}(lam2={lam2:.3f}, 目标事件{n1}例/竞争死亡{n2}例, 12年竞争死亡CIF={c2_12:.1%}): "
            f"10年 1-KM={km_10:.1%} vs CIF={cif_10:.1%}; "
            f"12年 1-KM={km_12:.1%} vs CIF={cif_12:.1%}, 差值={gap_12*100:.1f}个百分点(相对高估{rel_12:.0f}%)"
        )

        ax = axes[idx]
        ax.step(ts, km_risk, where="post", color=sp.CONTRAST, lw=1.6, ls="--",
                label="精算风险（1 减去 KM，删失竞争死亡）")
        ax.step(ts, cif1, where="post", color=sp.FOCAL, lw=1.7,
                label="实际风险（Aalen-Johansen CIF）")
        ax.fill_between(ts, cif1, km_risk, step="post", color=sp.CONTRAST, alpha=0.16)

        ax.text(0.4, 0.328, f"12 年竞争死亡率：{c2_12:.1%}", fontsize=6.6, color=sp.INK2, va="top")

        if idx == 0:
            ax.annotate(
                f"12 年仅差 {gap_12*100:.1f} 个百分点\n（{km_12:.1%} 对 {cif_12:.1%}）",
                xy=(11.5, 0.5 * (km_12 + cif_12)),
                xytext=(3.8, 0.258),
                fontsize=6.5,
                color=sp.INK,
                arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.7),
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8),
            )
            ax.legend(loc="lower right", fontsize=6.2, handlelength=1.8)
        else:
            ax.annotate(
                f"12 年高估 {gap_12*100:.1f} 个百分点\n（{km_12:.1%} 对 {cif_12:.1%}）",
                xy=(11.8, 0.5 * (km_12 + cif_12)),
                xytext=(2.6, 0.262),
                fontsize=6.5,
                color=sp.CONTRAST,
                arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.7),
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8),
            )
            ax.plot([12.0, 12.0], [cif_12, km_12], color=sp.CONTRAST, lw=2.0, zorder=4)

        ax.set_xlim(0, 12.4)
        ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
        ax.set_ylim(0, 0.35)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel("随访时间（年）")
        if idx == 0:
            ax.set_ylabel("目标事件累积风险")
        ax.set_title(title, loc="left")

    print("[S04b-comprisk] " + "；".join(summary_parts))
    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "S04b-comprisk")


def _jm_dynamic_predict(t_obs, y_obs, s_lm, t_pred, beta, D, sigma_e, gamma_wb, rho_wb, alpha, rng, n_mc=20000):
    """给定纵向观测 (t_obs, y_obs) 与存活至界标 s_lm，按贝叶斯后验重要性抽样计算精确动态预测。"""
    mask = t_obs <= s_lm + 1e-9
    to = t_obs[mask]
    yo = y_obs[mask]
    Z = np.column_stack([np.ones_like(to), to])
    mu_y = Z @ beta

    D_inv = np.linalg.inv(D)
    prec = D_inv + (Z.T @ Z) / (sigma_e ** 2)
    cov_post = np.linalg.inv(prec)
    mean_post = cov_post @ (Z.T @ (yo - mu_y)) / (sigma_e ** 2)

    b_samp = rng.multivariate_normal(mean_post, cov_post, size=n_mc)
    b0 = beta[0] + b_samp[:, 0:1]
    b1 = beta[1] + b_samp[:, 1:2]

    t_max = float(t_pred[-1])
    grid = np.linspace(0.0, t_max, 501)
    dt = grid[1] - grid[0]
    mid = 0.5 * (grid[:-1] + grid[1:])
    h0_mid = gamma_wb * rho_wb * (mid ** (gamma_wb - 1.0))
    m_mid = b0 + b1 * mid[None, :]
    dh = h0_mid[None, :] * np.exp(alpha * (m_mid - 7.0)) * dt
    H_grid = np.concatenate([np.zeros((n_mc, 1)), np.cumsum(dh, axis=1)], axis=1)

    idx_s = int(np.searchsorted(grid, s_lm))
    if idx_s == 0:
        H_s = H_grid[:, 0]
    else:
        frac = (s_lm - grid[idx_s - 1]) / dt
        H_s = (1.0 - frac) * H_grid[:, idx_s - 1] + frac * H_grid[:, idx_s]

    log_w = -H_s
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    w /= np.sum(w)

    t_hist = np.linspace(0.0, s_lm, 60)
    m_hist_all = b0 + b1 * t_hist[None, :]
    m_hist_mean = w @ m_hist_all

    surv_mean = np.empty(len(t_pred))
    for k, tk in enumerate(t_pred):
        idx_k = int(np.searchsorted(grid, tk))
        if idx_k == 0:
            H_k = H_grid[:, 0]
        elif idx_k >= len(grid):
            H_k = H_grid[:, -1]
        else:
            frac = (tk - grid[idx_k - 1]) / dt
            H_k = (1.0 - frac) * H_grid[:, idx_k - 1] + frac * H_grid[:, idx_k]
        cond_s = np.exp(-(H_k - H_s))
        surv_mean[k] = float(w @ cond_s)

    return t_hist, m_hist_mean, surv_mean


def fig_dynamic(seed=2026049):
    """4.7.2 节：两名基线相同的患者在界标 s=1 年与 s=4 年时的联合模型动态生存预测。"""
    rng = np.random.default_rng(seed)

    # 联合模型真实参数（仿糖尿病 HbA1c 与并发症风险）
    beta = np.array([7.2, 0.15])
    sd0, sd1, corr = 0.70, 0.22, 0.20
    D = np.array([[sd0 ** 2, corr * sd0 * sd1], [corr * sd0 * sd1, sd1 ** 2]])
    sigma_e = 0.32
    gamma_wb, rho_wb = 1.20, 0.016
    alpha = 0.50  # HbA1c 每升高 1%，危险率乘以 exp(0.50) = 1.65

    # 两名基线真实值完全相同（7.2%）的患者：每 0.5 年测量一次
    t_meas = np.arange(0.0, 4.01, 0.5)
    eps_a = rng.normal(0.0, sigma_e, len(t_meas))
    eps_b = rng.normal(0.0, sigma_e, len(t_meas))
    eps_a[0] = 0.0
    eps_b[0] = 0.0
    y_a = 7.2 + 0.00 * t_meas + eps_a  # 患者 A：控制平稳
    y_b = 7.2 + 0.45 * t_meas + eps_b  # 患者 B：持续上升

    landmarks = [1.0, 4.0]
    t_max = 10.0

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05))
    summary = []

    for idx, s_lm in enumerate(landmarks):
        t_pred = np.linspace(s_lm, t_max, 90)
        th_a, mh_a, sa = _jm_dynamic_predict(
            t_meas, y_a, s_lm, t_pred, beta, D, sigma_e, gamma_wb, rho_wb, alpha, rng
        )
        th_b, mh_b, sb = _jm_dynamic_predict(
            t_meas, y_b, s_lm, t_pred, beta, D, sigma_e, gamma_wb, rho_wb, alpha, rng
        )
        _, _, s_base = _jm_dynamic_predict(
            t_meas[:1], np.array([7.2]), s_lm, t_pred, beta, D, sigma_e, gamma_wb, rho_wb, alpha, rng
        )

        summary.append(
            f"s={s_lm:.0f}年: 患者A预测10年生存={sa[-1]:.1%}(估计HbA1c={mh_a[-1]:.2f}%), "
            f"患者B={sb[-1]:.1%}(估计HbA1c={mh_b[-1]:.2f}%), 仅基线模型={s_base[-1]:.1%}"
        )

        ax = axes[idx]
        ax_r = ax.twinx()

        # 左区：历史纵向标志物（浅灰底色）
        ax.axvspan(0.0, s_lm, color="#F4F3F0", zorder=0)
        ax.axvline(s_lm, color=sp.INK2, ls="--", lw=1.0, zorder=3)

        m_obs = t_meas <= s_lm + 1e-9
        ax.scatter(t_meas[m_obs], y_a[m_obs], s=18, color=sp.FOCAL, zorder=4)
        ax.scatter(t_meas[m_obs], y_b[m_obs], s=18, color=sp.CONTRAST, marker="^", zorder=4)
        ax.plot(th_a, mh_a, color=sp.FOCAL, lw=1.5, zorder=3)
        ax.plot(th_b, mh_b, color=sp.CONTRAST, lw=1.5, zorder=3)

        # 右区：更新后的条件无事件生存概率
        ax_r.plot(t_pred, sa, color=sp.FOCAL, lw=1.7, label="患者 A（平稳）", zorder=3)
        ax_r.plot(t_pred, sb, color=sp.CONTRAST, lw=1.7, label="患者 B（上升）", zorder=3)
        ax_r.plot(t_pred, s_base, color=sp.INK2, ls=":", lw=1.35, label="仅用基线观测", zorder=4)

        # 区域说明放在 100% 线上方的专用留白带，绝不触碰曲线
        if s_lm >= 2.0:
            ax.text(0.5 * s_lm, 10.65, "历史观测 (HbA1c)", ha="center", va="center",
                    fontsize=6.3, color=sp.INK2)
        else:
            ax.text(0.5 * s_lm, 10.65, "历史", ha="center", va="center",
                    fontsize=6.3, color=sp.INK2)
        ax.text(0.5 * (s_lm + t_max), 10.65, f"以存活至 {s_lm:.0f} 年为条件的动态预测",
                ha="center", va="center", fontsize=6.3, color=sp.INK2)

        # 末点标注 10 年条件生存概率（s=1 时仅基线曲线与患者 B 重合，仅在 s=4 单标）
        ax_r.text(t_max + 0.14, sa[-1], f"{sa[-1]:.0%}", va="center", ha="left",
                  fontsize=6.6, color=sp.FOCAL, fontweight="bold")
        ax_r.text(t_max + 0.14, sb[-1], f"{sb[-1]:.0%}", va="center", ha="left",
                  fontsize=6.6, color=sp.CONTRAST, fontweight="bold")
        if idx == 1:
            ax_r.text(t_max + 0.14, s_base[-1], f"{s_base[-1]:.0%}", va="center", ha="left",
                      fontsize=6.3, color=sp.INK2)

        ax.set_xlim(-0.2, 11.25)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.set_ylim(5.5, 11.05)
        ax.set_yticks([6, 7, 8, 9, 10])
        ax.set_xlabel("随访时间（年）")
        if idx == 0:
            ax.set_ylabel("纵向标志物 HbA1c（%）")
        else:
            ax.tick_params(axis="y", labelleft=False)

        ax_r.set_ylim(0.0, 1.14)
        ax_r.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_r.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["left"].set_visible(False)
        ax_r.grid(False)
        if idx == 1:
            ax_r.spines["right"].set_visible(True)
            ax_r.spines["right"].set_color(sp.INK2)
            ax_r.spines["right"].set_linewidth(0.6)
            ax_r.tick_params(axis="y", colors=sp.INK2)
            ax_r.set_ylabel("条件无事件生存概率", color=sp.INK)
        else:
            ax_r.spines["right"].set_visible(False)
            ax_r.tick_params(axis="y", right=False, labelright=False)
            ax_r.legend(loc="lower left", bbox_to_anchor=(0.14, 0.03), fontsize=6.3, handlelength=1.6)

        ax.set_title(f"界标 s = {s_lm:.0f} 年：两例基线相同的患者", loc="left")

    print("[S04b-dynamic] " + "；".join(summary))
    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "S04b-dynamic")


if __name__ == "__main__":
    fig_po_probs()
    fig_cox_ph()
    fig_comprisk()
    fig_dynamic()
