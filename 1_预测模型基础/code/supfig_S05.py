"""S05 第 5 章补充图。在卷目录（1_预测模型基础/）下运行：python3 code/supfig_S05.py
图中引用的数字在运行时打印，图注以打印结果为准。

S05-shrink   50 个中心的死亡率：观测值、收缩后的估计与真实值（5.1.4 节）
S05-optim    GUSTO-I：开发样本的事件数与表观 c 统计量、总体 c 统计量、校准斜率（5.2.4–5.2.5 节）
S05-calib    小样本与大样本开发的模型在总体中的校准曲线（5.2.4 节）
S05-testim   检验估计偏倚随 真实效应/标准误 和筛选阈值的变化（解析计算；5.2.1 节）
S05-stepboot Sample5（n = 429）中后退法逐步选择在 200 个自助样本中的入选频率与变量组合（5.3.5 节）
S05-boot     自助法乐观校正：一个开发样本内的乐观值分布；40 个开发样本中校正前后与总体 c 的差（5.3.4 节）
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path("figures/sup")
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path("../src/supp/data/gusto1.csv")
PRED8 = ["SHO", "A65", "HIG", "DIA", "HYP", "HRT", "TTR", "SEX"]


def fig_shrink(seed=2019):
    rng = np.random.default_rng(seed)
    k, n, pbar, tau = 50, 20, 0.10, 0.02
    true = np.clip(rng.normal(pbar, tau, k), 0.01, 0.30)
    obs = rng.binomial(n, true) / n
    m = obs.mean()
    s2 = m * (1 - m) / n                               # 每个中心观测率的抽样方差
    tau2 = max(obs.var(ddof=1) - s2, 0.0)              # 矩估计的真实异质性
    lam = tau2 / (tau2 + s2)
    shr = m + lam * (obs - m)
    mse_obs, mse_shr = np.mean((obs - true) ** 2), np.mean((shr - true) ** 2)
    print(f"[S05-shrink] 平均观测率 {m:.3f}；估计的 tau {np.sqrt(tau2):.3f}；收缩系数 {lam:.2f}；"
          f"观测值 MSE {mse_obs * 1e4:.1f}e-4，收缩后 MSE {mse_shr * 1e4:.1f}e-4；观测值范围 {obs.min():.2f}–{obs.max():.2f}")
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    ys = {"观测死亡率": 2.0, "收缩后的估计": 1.0, "真实死亡率": 0.0}
    jit = rng.uniform(-0.12, 0.12, k)
    for i in range(k):
        ax.plot([obs[i], shr[i]], [2.0 + jit[i], 1.0], color=sp.LIGHT, lw=0.6, zorder=1)
        ax.plot([shr[i], true[i]], [1.0, 0.0], color=sp.GRID, lw=0.6, zorder=1)
    ax.scatter(obs, 2.0 + jit, s=12, color=sp.CONTRAST, zorder=2)
    ax.scatter(shr, np.ones(k), s=12, color=sp.FOCAL, zorder=2)
    ax.scatter(true, np.zeros(k), s=12, color=sp.GREEN, zorder=2)
    ax.axvline(m, color=sp.INK2, lw=0.8, ls="--")
    ax.text(m, 2.45, f"平均 {m:.1%}", ha="center", va="bottom", color=sp.INK2)
    ax.set_yticks(list(ys.values()), list(ys.keys()))
    ax.set_ylim(-0.4, 2.7)
    ax.set_xlabel("30 天死亡率")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.set_title(f"每个中心 20 例：观测值向平均数收缩（收缩系数 {lam:.2f}）", loc="left")
    sp.save(fig, OUT / "S05-shrink")


def fit(df):
    X = sm.add_constant(df[PRED8].astype(float), has_constant="add")
    return sm.Logit(df["DAY30"].astype(float), X).fit(disp=0, maxiter=100)


def fig_optim(seed=5, reps=200):
    d = pd.read_csv(DATA)
    rate = d["DAY30"].mean()
    Xall = sm.add_constant(d[PRED8].astype(float), has_constant="add")
    yall = d["DAY30"].values
    full = fit(d)
    c_full = roc_auc_score(yall, Xall @ full.params)
    print(f"[S05-optim] GUSTO-I 全集 n={len(d)}，死亡 {int(yall.sum())}（{rate:.1%}）；全集拟合的 c = {c_full:.3f}")
    rng = np.random.default_rng(seed)
    events = [20, 40, 80, 160, 320]
    rows = []
    for ev in events:
        n = int(round(ev / rate))
        for r in range(reps):
            s = d.iloc[rng.choice(len(d), n, replace=False)]
            if s["DAY30"].sum() < 3:
                continue
            try:
                m = fit(s)
            except Exception:  # noqa: BLE001 小样本偶有完全分离
                continue
            if not np.all(np.isfinite(m.params)) or np.abs(m.params).max() > 15:
                continue
            lp_s = sm.add_constant(s[PRED8].astype(float), has_constant="add") @ m.params
            lp = Xall @ m.params
            app = roc_auc_score(s["DAY30"], lp_s)
            pop = roc_auc_score(yall, lp)
            slope = sm.Logit(yall, sm.add_constant(lp.values)).fit(disp=0).params[1]
            rows.append((ev, n, app, pop, slope))
    res = pd.DataFrame(rows, columns=["events", "n", "app", "pop", "slope"])
    summ = res.groupby("events").agg(n=("n", "first"), app=("app", "median"), pop=("pop", "median"),
                                     slope=("slope", "median"), k=("app", "size"))
    summ["optimism"] = summ["app"] - summ["pop"]
    print("[S05-optim] 中位数：\n" + summ.round(3).to_string())
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    ax = axes[0]
    x = np.arange(len(events))
    for col, lab, colr, off in (("app", "表观 c（开发样本）", sp.CONTRAST, -0.12), ("pop", "总体中的 c", sp.FOCAL, 0.12)):
        q = res.groupby("events")[col].quantile([0.25, 0.5, 0.75]).unstack()
        ax.errorbar(x + off, q[0.5], yerr=[q[0.5] - q[0.25], q[0.75] - q[0.5]], fmt="o", ms=3.5, color=colr,
                    capsize=2, lw=1, label=lab)
    ax.axhline(c_full, color=sp.INK2, ls="--", lw=0.8)
    ax.text(0.5, c_full + 0.003, f"全集拟合 {c_full:.3f}", ha="center", va="bottom", color=sp.INK2, fontsize=7)
    ax.set_xticks(x, [f"{e}\n(n≈{int(round(e / rate))})" for e in events])
    ax.set_xlabel("开发样本的死亡数")
    ax.set_ylabel("c 统计量")
    ax.legend(loc="lower right", fontsize=7)
    ax.set_title("区分度：表观值偏高", loc="left")
    ax = axes[1]
    q = res.groupby("events")["slope"].quantile([0.25, 0.5, 0.75]).unstack()
    ax.errorbar(x, q[0.5], yerr=[q[0.5] - q[0.25], q[0.75] - q[0.5]], fmt="o", ms=3.5, color=sp.FOCAL, capsize=2, lw=1)
    ax.axhline(1, color=sp.INK2, ls="--", lw=0.8)
    ax.set_xticks(x, [str(e) for e in events])
    ax.set_xlabel("开发样本的死亡数")
    ax.set_ylabel("总体中的校准斜率")
    ax.set_title("校准斜率：小样本时小于 1", loc="left")
    fig.tight_layout()
    sp.save(fig, OUT / "S05-optim")
    return d


def calib_curve(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True).mean()
    return g["p"].values, g["y"].values


def fig_calib(d, seed=11):
    rate = d["DAY30"].mean()
    Xall = sm.add_constant(d[PRED8].astype(float), has_constant="add")
    yall = d["DAY30"].values
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    for ev, colr, lab in ((40, sp.CONTRAST, "开发样本 40 例死亡"), (400, sp.FOCAL, "开发样本 400 例死亡")):
        while True:
            s = d.iloc[rng.choice(len(d), int(round(ev / rate)), replace=False)]
            m = fit(s)
            lp = Xall @ m.params
            slope = sm.Logit(yall, sm.add_constant(lp.values)).fit(disp=0).params[1]
            if ev == 400 or 0.55 < slope < 0.8:       # 选一个斜率典型的小样本（200 次模拟的中位数附近）
                break
        p = 1 / (1 + np.exp(-lp.values))
        px, py = calib_curve(yall, p)
        ax.plot(px, py, "-o", ms=3, color=colr, label=f"{lab}（斜率 {slope:.2f}）")
        print(f"[S05-calib] {lab}: 总体中的校准斜率 {slope:.2f}；最高十分位组 预测 {px[-1]:.3f} 观测 {py[-1]:.3f}；"
              f"最低十分位组 预测 {px[0]:.3f} 观测 {py[0]:.3f}")
    lim = 0.45
    ax.plot([0, lim], [0, lim], color=sp.INK2, ls="--", lw=0.8)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("预测的 30 天死亡风险（十分位组平均）")
    ax.set_ylabel("观测的死亡比例")
    ax.legend(loc="upper left", fontsize=6.8)
    ax.set_title("过拟合的模型预测过于极端", loc="left")
    sp.save(fig, OUT / "S05-calib")


def boot_optimism(s, B, rng):
    Xs = sm.add_constant(s[PRED8].astype(float), has_constant="add")
    ys = s["DAY30"].values
    app = roc_auc_score(ys, Xs @ fit(s).params)
    opt = []
    while len(opt) < B:
        i = rng.integers(0, len(s), len(s))
        b = s.iloc[i]
        if b["DAY30"].sum() < 3:
            continue
        try:
            m = fit(b)
        except Exception:  # noqa: BLE001
            continue
        if not np.all(np.isfinite(m.params)) or np.abs(m.params).max() > 15:
            continue
        xb = Xs.iloc[i]
        opt.append(roc_auc_score(ys[i], xb @ m.params) - roc_auc_score(ys, Xs @ m.params))
    return app, np.array(opt)


def fig_boot(d, ev=40, reps=40, B=100, seed=7):
    rate = d["DAY30"].mean()
    n = int(round(ev / rate))
    Xall = sm.add_constant(d[PRED8].astype(float), has_constant="add")
    yall = d["DAY30"].values
    rng = np.random.default_rng(seed)
    rows, samples = [], []
    while len(rows) < reps:
        s = d.iloc[rng.choice(len(d), n, replace=False)]
        try:
            m = fit(s)
        except Exception:  # noqa: BLE001
            continue
        if np.abs(m.params).max() > 15:
            continue
        pop = roc_auc_score(yall, Xall @ m.params)
        app, opt = boot_optimism(s, B, rng)
        rows.append((app, app - opt.mean(), pop))
        samples.append(s)
    r = pd.DataFrame(rows, columns=["app", "corr", "pop"])
    gap = r["app"] - r["pop"]
    k = int((gap - gap.median()).abs().idxmin())     # 左图用表观乐观程度居中的那个样本
    app, opt = boot_optimism(samples[k], 200, rng)
    pop = r.loc[k, "pop"]
    print(f"[S05-boot] 左图的开发样本 n={n}：表观 c {app:.3f}；200 次自助法乐观值均数 {opt.mean():.3f}"
          f"（四分位 {np.quantile(opt, .25):.3f}–{np.quantile(opt, .75):.3f}）；校正后 {app - opt.mean():.3f}；总体中 {pop:.3f}")
    e_app, e_corr = r["app"] - r["pop"], r["corr"] - r["pop"]
    print(f"[S05-boot] {reps} 个开发样本：表观 c − 总体 c 均数 {e_app.mean():.3f}（SD {e_app.std():.3f}）；"
          f"校正后 − 总体 c 均数 {e_corr.mean():.3f}（SD {e_corr.std():.3f}）")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    ax.hist(opt, bins=24, color=sp.FOCAL, alpha=0.75, edgecolor="white")
    ax.axvline(opt.mean(), color=sp.CONTRAST, lw=1.4)
    ax.axvline(0, color=sp.INK2, lw=0.8, ls="--")
    ax.text(opt.mean() - 0.004, ax.get_ylim()[1] * 0.97, f"均数 {opt.mean():.3f}", color=sp.CONTRAST, va="top", ha="right",
            fontsize=7.5, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_xlabel("每个自助样本的乐观值\n（自助样本中的 c 减去原样本中的 c）")
    ax.set_ylabel("自助样本数")
    ax.set_title(f"一个开发样本（n = {n}，{ev} 例死亡）", loc="left")
    ax = axes[1]
    pos = [0, 1]
    for k, (vals, colr) in enumerate(((e_app, sp.CONTRAST), (e_corr, sp.FOCAL))):
        jx = pos[k] + rng.uniform(-0.15, 0.15, len(vals))
        ax.scatter(jx, vals, s=9, color=colr, alpha=0.7)
        ax.plot([pos[k] - 0.28, pos[k] + 0.28], [vals.mean()] * 2, color=colr, lw=2)
    ax.axhline(0, color=sp.INK2, lw=0.8, ls="--")
    ax.set_xticks(pos, ["表观 c", "乐观校正后的 c"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("估计值减去总体中的 c")
    ax.set_title(f"{reps} 个开发样本", loc="left")
    fig.tight_layout()
    sp.save(fig, OUT / "S05-boot")


def fig_testim():
    r = np.linspace(0.25, 4.5, 300)                    # 真实效应 / 标准误
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    cols = [sp.CONTRAST, sp.FOCAL, sp.GREEN, sp.INK2]
    for (alpha, lab), colr in zip(((0.001, "p < 0.001"), (0.05, "p < 0.05"), (0.157, "p < 0.157（相当于 AIC）"),
                                   (0.5, "p < 0.5")), cols):
        c = norm.ppf(1 - alpha / 2)
        up = r * norm.sf(c - r) + norm.pdf(c - r)      # E[X; X > c]，X ~ N(r, 1)
        lo = r * norm.cdf(-c - r) - norm.pdf(-c - r)   # E[X; X < -c]
        pw = norm.sf(c - r) + norm.cdf(-c - r)
        bias = 100 * ((up + lo) / pw / r - 1)
        ax.plot(r, bias, color=colr, lw=1.6, label=lab)
        if alpha == 0.05:
            i = np.argmin(abs(r - 2))
            ax.plot(r[i], bias[i], "o", color=colr, ms=5)
            ax.annotate(f"原书图 5.5 的情形\n（效应/标准误 = 2，高估 {bias[i]:.0f}%）", (r[i], bias[i]), (2.45, 95),
                        fontsize=7, color=colr, arrowprops=dict(arrowstyle="-", color=colr, lw=0.7))
            print(f"[S05-testim] p<0.05：效应/标准误 = 1 时高估 {bias[np.argmin(abs(r - 1))]:.0f}%，= 2 时 {bias[i]:.0f}%（入选概率 {pw[i]:.2f}），"
                  f"= 3 时 {bias[np.argmin(abs(r - 3))]:.0f}%")
    ax.set_ylim(0, 250)
    ax.set_xlim(0.25, 4.5)
    ax.set_xlabel("真实系数 / 标准误")
    ax.set_ylabel("入选后系数的平均高估（%）")
    ax.legend(title="入选标准", fontsize=7, title_fontsize=7.5, loc="upper right")
    ax.set_title("效应越弱、标准越严，入选的系数高估越多", loc="left")
    sp.save(fig, OUT / "S05-testim")


def backward(df, cand, sls=0.05):
    keep = list(cand)
    while keep:
        X = sm.add_constant(df[keep].astype(float), has_constant="add")
        try:
            m = sm.Logit(df["DAY30"].astype(float), X).fit(disp=0, maxiter=100)
            pv = m.pvalues.drop("const")
        except Exception:  # noqa: BLE001 完全分离时按最不显著处理
            return None
        if not np.all(np.isfinite(pv)):
            pv = pv.fillna(1.0)
        worst = pv.idxmax()
        if pv[worst] < sls:
            break
        keep.remove(worst)
    return tuple(keep)


def fig_stepboot(B=200, seed=429):
    d = pd.read_csv("../src/supp/data/sample5.csv")
    names = {"SHO": "休克", "A65": "年龄 > 65", "HIG": "前壁或陈旧梗死", "DIA": "糖尿病", "HYP": "低血压",
             "HRT": "心动过速", "TTR": "就诊延迟 > 1 h", "SEX": "女性"}
    orig = backward(d, PRED8)
    rng = np.random.default_rng(seed)
    sel = []
    while len(sel) < B:
        b = d.iloc[rng.integers(0, len(d), len(d))]
        k = backward(b, PRED8)
        if k is not None:
            sel.append(k)
    M = pd.DataFrame([[v in k for v in PRED8] for k in sel], columns=PRED8)
    freq = M.mean().sort_values()
    combos = pd.Series([" + ".join(k) if k else "（空模型）" for k in sel]).value_counts()
    same = combos.get(" + ".join(orig), 0)
    print(f"[S05-stepboot] n={len(d)}，死亡 {int(d.DAY30.sum())}；原样本选中 {orig}")
    print(f"[S05-stepboot] 入选频率：" + "，".join(f"{v} {freq[v]:.0%}" for v in freq.index[::-1]))
    print(f"[S05-stepboot] {B} 个自助样本中不同的变量组合 {len(combos)} 种；与原样本相同的 {same} 次（{same / B:.0%}）；"
          f"最常见的组合 {combos.index[0]} 出现 {combos.iloc[0]} 次；入选变量个数 中位数 {M.sum(1).median():.0f}，范围 {M.sum(1).min()}–{M.sum(1).max()}")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    book3 = ("SHO", "A65", "HYP")                     # 原书 5.3.5 节在原样本中选出的 3 个变量
    colr = [sp.CONTRAST if v in book3 else sp.LIGHT for v in freq.index]
    ax.barh([names[v] for v in freq.index], 100 * freq.values, color=colr)
    for i, v in enumerate(freq.values):
        ax.text(100 * v + 1.5, i, f"{v:.0%}", va="center", fontsize=7)
    ax.set_xlim(0, 112)
    ax.set_xlabel("在 200 个自助样本中入选的比例（%）")
    ax.set_title("各预测因子的入选频率", loc="left")
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    order = list(freq.index[::-1])
    sub = M.iloc[:30][order].T.astype(int)
    ax.pcolormesh(sub.values, cmap=plt.matplotlib.colors.ListedColormap(["#F2F2F2", sp.FOCAL]),
                  edgecolors="white", linewidth=0.6)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(order)) + 0.5, [names[v] for v in order], fontsize=7)
    ax.set_xticks([0.5, 9.5, 19.5, 29.5], ["1", "10", "20", "30"])
    ax.set_xlabel("自助样本编号")
    ax.set_title(f"前 30 个自助样本选中的变量（蓝色）", loc="left")
    ax.grid(False)
    fig.tight_layout()
    sp.save(fig, OUT / "S05-stepboot")


if __name__ == "__main__":
    fig_shrink()
    fig_testim()
    fig_stepboot()
    d = fig_optim()
    fig_calib(d)
    fig_boot(d)
