"""S19b 第 19 章（19.9–19.10 节）补充图。
在卷目录（3_评价验证与更新/）下运行：
    python3 code/supfig_S19b.py
输出目录由环境变量 SUPFIG_OUT 指定（默认 figures/sup）。
图中引用的数字在运行时打印，图注以打印结果为准。

S19b-split   样本拆分比例下的过拟合偏倚与验证估计变异（19.9 节）
S19b-equiv   传统差异检验与等效性检验判读，以及单/两样本检验效能（19.9.1 节）
S19b-power   按事件数与总样本量比较不同结局发生率下的外部验证效能（19.9.2–19.9.3 节）
S19b-member  用 M 统计量与归属模型量化开发集与验证集的病例构成差异（19.10 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import gaussian_kde, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def fit_logit(X, y, offset=None, max_iter=25, tol=1e-8):
    """用阻尼 Newton-Raphson (IRLS) 拟合 logistic 回归，返回 (beta, se, loglik)。"""
    n, p = X.shape
    beta = np.zeros(p)
    off = np.zeros(n) if offset is None else offset
    for _ in range(max_iter):
        eta = np.clip(X @ beta + off, -30.0, 30.0)
        mu = expit(eta)
        w = np.maximum(mu * (1.0 - mu), 1e-12)
        g = X.T @ (y - mu)
        H = (X.T * w) @ X
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None, None, None
        max_step = np.max(np.abs(step))
        if max_step > 5.0:
            step = step * (5.0 / max_step)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    if not np.all(np.isfinite(beta)) or np.max(np.abs(beta)) > 20.0:
        return None, None, None
    eta = np.clip(X @ beta + off, -30.0, 30.0)
    mu = expit(eta)
    w = np.maximum(mu * (1.0 - mu), 1e-12)
    ll = float(np.sum(y * np.log(np.clip(mu, 1e-15, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - mu, 1e-15, 1.0))))
    try:
        se = np.sqrt(np.diag(np.linalg.inv((X.T * w) @ X)))
    except np.linalg.LinAlgError:
        return None, None, None
    if not np.all(np.isfinite(se)):
        return None, None, None
    return beta, se, ll


def auc_hanley_se(y, score):
    """二分类 c 统计量及 Hanley-McNeil 渐近标准误。"""
    auc = float(roc_auc_score(y, score))
    n1 = int(np.sum(y))
    n0 = len(y) - n1
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc ** 2 / (1.0 + auc)
    var = (auc * (1.0 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0)
    return auc, float(np.sqrt(max(var, 1e-12)))


def se_auc_formula(c, n1, n0):
    """给定理论 c 统计量、事件数 n1 与非事件数 n0 的 Hanley-McNeil 标准误。"""
    q1 = c / (2.0 - c)
    q2 = 2.0 * c ** 2 / (1.0 + c)
    return float(np.sqrt((c * (1.0 - c) + (n1 - 1) * (q1 - c ** 2) + (n0 - 1) * (q2 - c ** 2)) / (n1 * n0)))


def fig_split(seed=1901, reps=600):
    """S19b-split：固定总样本量下，不同开发/验证拆分比例的过拟合偏倚与验证变异权衡。"""
    rng = np.random.default_rng(seed)
    sds = np.arange(1.0, 0.05, -0.1)  # 与 19.5.2 / 19.8.1 节一致的 10 预测因子设定
    beta_true = np.full(10, 0.76)
    sig0 = float(np.sqrt(np.sum((beta_true * sds) ** 2)))

    # 预计算精确总体 c(rho) 查表与无抽样噪声的总体校准斜率参照点
    z1 = rng.normal(0.0, 1.0, 250000)
    z2 = rng.normal(0.0, 1.0, 250000)
    y_big = rng.binomial(1, expit(sig0 * z1))
    rho_grid = np.linspace(0.65, 1.0, 71)
    c_grid = np.array([roc_auc_score(y_big, r * z1 + np.sqrt(max(0.0, 1.0 - r ** 2)) * z2) for r in rho_grid])
    c_ideal = float(c_grid[-1])

    X_pop = rng.normal(0.0, sds, size=(2500, 10))
    p_pop = expit(X_pop @ beta_true)
    X_pop_c = np.column_stack([np.ones(len(X_pop)), X_pop])

    N_tot = 600
    fracs = [0.25, 1.0 / 3.0, 0.50, 2.0 / 3.0, 0.80, 0.85]
    labels = ["25:75", "1:2\n(33:67)", "50:50", "2:1\n(67:33)", "80:20", "85:15"]

    # 全样本开发（不拆分，用于对照）
    b_full, c_full = [], []
    for _ in range(reps):
        X = rng.normal(0.0, sds, size=(N_tot, 10))
        y = rng.binomial(1, expit(X @ beta_true))
        bhat, _, _ = fit_logit(np.column_stack([np.ones(N_tot), X]), y)
        if bhat is None:
            continue
        lp_p = X_pop_c @ bhat
        bp, _, _ = fit_logit(np.column_stack([np.ones(len(lp_p)), lp_p]), p_pop)
        if bp is None:
            continue
        rho = np.clip(np.sum(beta_true * bhat[1:] * sds ** 2) / (sig0 * np.sqrt(np.sum((bhat[1:] * sds) ** 2))), 0.65, 1.0)
        b_full.append(bp[1])
        c_full.append(float(np.interp(rho, rho_grid, c_grid)))
    b_full_m, c_full_m = float(np.mean(b_full)), float(np.mean(c_full))

    rows = []
    for frac, lab in zip(fracs, labels):
        n_dev = int(round(N_tot * frac))
        n_val = N_tot - n_dev
        b_pop, b_val, c_pop, c_val = [], [], [], []
        for _ in range(reps):
            X = rng.normal(0.0, sds, size=(N_tot, 10))
            y = rng.binomial(1, expit(X @ beta_true))
            bhat, _, _ = fit_logit(np.column_stack([np.ones(n_dev), X[:n_dev]]), y[:n_dev])
            if bhat is None:
                continue
            lp_p = X_pop_c @ bhat
            bp, _, _ = fit_logit(np.column_stack([np.ones(len(lp_p)), lp_p]), p_pop)
            if bp is None:
                continue
            rho = np.clip(np.sum(beta_true * bhat[1:] * sds ** 2) / (sig0 * np.sqrt(np.sum((bhat[1:] * sds) ** 2))), 0.65, 1.0)
            cp = float(np.interp(rho, rho_grid, c_grid))

            lp_v = np.column_stack([np.ones(n_val), X[n_dev:]]) @ bhat
            bv, _, _ = fit_logit(np.column_stack([np.ones(n_val), lp_v]), y[n_dev:])
            if bv is None or bv[1] < -0.5 or bv[1] > 3.5:
                continue
            cv = float(roc_auc_score(y[n_dev:], lp_v))
            b_pop.append(bp[1])
            c_pop.append(cp)
            b_val.append(bv[1])
            c_val.append(cv)
        rows.append({
            "frac": frac, "lab": lab, "n_dev": n_dev, "n_val": n_val,
            "b_pop": float(np.mean(b_pop)),
            "b_med": float(np.median(b_val)),
            "b_p10": float(np.percentile(b_val, 10)),
            "b_p90": float(np.percentile(b_val, 90)),
            "b_sd": float(np.std(b_val)),
            "c_pop": float(np.mean(c_pop)),
            "c_med": float(np.median(c_val)),
            "c_p10": float(np.percentile(c_val, 10)),
            "c_p90": float(np.percentile(c_val, 90)),
            "c_sd": float(np.std(c_val)),
        })
    df = pd.DataFrame(rows)
    r50 = df.loc[df["frac"] == 0.50].iloc[0]
    r67 = df.loc[np.isclose(df["frac"], 2.0 / 3.0)].iloc[0]
    r85 = df.loc[df["frac"] == 0.85].iloc[0]
    r25 = df.loc[df["frac"] == 0.25].iloc[0]
    print(
        f"[S19b-split] N={N_tot}（50% 事件率，10 因子，理论 c={c_ideal:.3f}；全样本开发 总体斜率={b_full_m:.3f}，总体 c={c_full_m:.3f}）| "
        f"25:75 斜率={r25.b_pop:.3f}(SD {r25.b_sd:.3f}) c={r25.c_pop:.3f}(SD {r25.c_sd:.3f})；"
        f"50:50 斜率={r50.b_pop:.3f}(SD {r50.b_sd:.3f}) c={r50.c_pop:.3f}(SD {r50.c_sd:.3f})；"
        f"2:1 斜率={r67.b_pop:.3f}(SD {r67.b_sd:.3f}) c={r67.c_pop:.3f}(SD {r67.c_sd:.3f})；"
        f"85:15 斜率={r85.b_pop:.3f}(SD {r85.b_sd:.3f}) c={r85.c_pop:.3f}(SD {r85.c_sd:.3f})"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05))
    x = np.arange(len(fracs))

    # 左图：校准斜率
    ax = axes[0]
    ax.axvspan(2.65, 3.35, color=sp.GRID, alpha=0.55, zorder=0)
    ax.fill_between(x, df["b_p10"], df["b_p90"], color=sp.CONTRAST, alpha=0.18, label="验证集估计 10%-90% 范围")
    ax.plot(x, df["b_p10"], color=sp.CONTRAST, lw=0.8, ls=":")
    ax.plot(x, df["b_p90"], color=sp.CONTRAST, lw=0.8, ls=":")
    ax.plot(x, df["b_pop"], "-o", color=sp.FOCAL, ms=4.2, lw=1.6, label="模型在总体中的平均真实斜率", zorder=3)
    ax.axhline(1.0, color=sp.INK2, lw=0.8, ls="--")
    ax.axhline(b_full_m, color=sp.GREEN, lw=1.0, ls="-.", label=f"全样本建模 ({b_full_m:.2f})")
    ax.text(0.02, 1.035, "理想斜率 1.0", color=sp.INK2, fontsize=6.8, va="bottom")
    ax.text(3.0, 1.325, "2:1 折中", color=sp.INK2, fontsize=6.7, ha="center", va="top")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylim(0.38, 1.36)
    ax.set_xlabel("开发集 : 验证集 拆分比例")
    ax.set_ylabel("校准斜率 b")
    ax.set_title("校准斜率：开发少则过拟合重，验证少则波动大", loc="left", fontsize=8.0)
    ax.legend(loc="lower right", fontsize=6.3, handlelength=2.0)

    # 右图：c 统计量
    ax = axes[1]
    ax.axvspan(2.65, 3.35, color=sp.GRID, alpha=0.55, zorder=0)
    ax.fill_between(x, df["c_p10"], df["c_p90"], color=sp.CONTRAST, alpha=0.18, label="验证集估计 10%-90% 范围")
    ax.plot(x, df["c_p10"], color=sp.CONTRAST, lw=0.8, ls=":")
    ax.plot(x, df["c_p90"], color=sp.CONTRAST, lw=0.8, ls=":")
    ax.plot(x, df["c_pop"], "-o", color=sp.FOCAL, ms=4.2, lw=1.6, label="模型在总体中的平均真实 c", zorder=3)
    ax.axhline(c_full_m, color=sp.GREEN, lw=1.0, ls="-.", label=f"全样本建模 ({c_full_m:.3f})")
    ax.text(3.0, 0.728, "2:1 折中", color=sp.INK2, fontsize=6.7, ha="center", va="bottom")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylim(0.722, 0.878)
    ax.set_xlabel("开发集 : 验证集 拆分比例")
    ax.set_ylabel("c 统计量")
    ax.set_title("区分度：验证集缩小使 c 的区间明显张开", loc="left", fontsize=8.0)
    ax.legend(loc="upper left", fontsize=6.3, handlelength=2.0)

    fig.tight_layout(w_pad=1.8)
    sp.save(fig, OUT / "S19b-split")


def fig_equiv(seed=1902):
    """S19b-equiv：左图为传统差异检验与等效性检验判读；右图为单样本与两样本检验效能对照。"""
    # 用大样本精确计算校准斜率的渐近标准误（lp ~ N(0, 1.5^2)，50% 事件率）
    rng = np.random.default_rng(seed)
    lp_grid = rng.normal(0.0, 1.5, 400000)

    def slope_se(b_true, E_val):
        N = 2 * E_val
        p = expit(b_true * lp_grid)
        w = p * (1.0 - p)
        I = np.array([[w.mean(), (w * lp_grid).mean()], [(w * lp_grid).mean(), (w * lp_grid ** 2).mean()]])
        return float(np.sqrt(np.linalg.inv(I)[1, 1] / N))

    z90 = float(norm.ppf(0.95))  # 90% 双侧置信区间，对应两侧各 alpha = 0.05 单侧检验
    eq_lo, eq_hi = 0.85, 1.15
    cases = [
        ("小样本 (50 例事件)\nb = 0.84", 0.84, slope_se(0.84, 50), "结论不明", sp.INK2),
        ("小样本 (50 例事件)\nb = 0.99", 0.99, slope_se(0.99, 50), "仍不能证等效", sp.INK2),
        ("大样本 (500 例事件)\nb = 0.84", 0.84, slope_se(0.84, 500), "检出校准不良", sp.CONTRAST),
        ("大样本 (500 例事件)\nb = 0.99", 0.99, slope_se(0.99, 500), "通过等效检验", sp.GREEN),
    ]
    ci_strs = []
    for _, b_hat, se, verdict, _ in cases:
        lo, hi = b_hat - z90 * se, b_hat + z90 * se
        ci_strs.append(f"b={b_hat:.2f} [{lo:.2f}, {hi:.2f}] ({verdict})")

    # 右图：单样本 vs 两样本检验效能（表 19.8 场景：c 从 0.821 降至 0.778，差值 -0.043，单侧 alpha = 0.05）
    c_dev, c_val = 0.821, 0.778
    dc = c_dev - c_val
    E_vals = np.linspace(50, 1000, 191)
    se_vals = np.array([se_auc_formula(c_val, e, e) for e in E_vals])

    curves = [
        ("单样本检验（开发模型视为固定）", np.inf, sp.FOCAL, "-"),
        ("两样本检验（开发集 500 例事件）", 500, sp.GREEN, "--"),
        ("两样本检验（开发集 150 例事件）", 150, sp.CONTRAST, "-."),
    ]
    pw_summary = []
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.15), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # 左图
    ax = axes[0]
    ax.axvspan(eq_lo, eq_hi, color=sp.GREEN, alpha=0.11, zorder=0)
    ax.axvline(eq_lo, color=sp.GREEN, lw=0.8, ls=":", zorder=1)
    ax.axvline(eq_hi, color=sp.GREEN, lw=0.8, ls=":", zorder=1)
    ax.axvline(1.0, color=sp.INK2, lw=0.9, ls="--", zorder=1)
    ys = np.arange(len(cases))[::-1]
    for y_pos, (label, b_hat, se, verdict, colr) in zip(ys, cases):
        lo, hi = b_hat - z90 * se, b_hat + z90 * se
        ax.plot([lo, hi], [y_pos, y_pos], color=colr, lw=2.0, solid_capstyle="round", zorder=2)
        ax.plot(b_hat, y_pos, "o", color=colr, ms=4.8, zorder=3)
        ax.text(hi + 0.03, y_pos, verdict, color=colr, va="center", ha="left", fontsize=6.9, fontweight="bold",
                zorder=4, bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.8))
    ax.text(1.0, 3.55, "理想值 1.0", color=sp.INK2, ha="center", va="bottom", fontsize=6.8)
    ax.text(1.0, -0.68, "可接受等效区间 [0.85, 1.15]", color=sp.GREEN, ha="center", va="bottom", fontsize=6.7,
            bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.6))
    ax.set_yticks(ys, [c[0] for c in cases], fontsize=6.9)
    ax.set_xlim(0.42, 1.74)
    ax.set_ylim(-0.82, 3.88)
    ax.set_xlabel("校准斜率 b 及 90% 置信区间（对应单侧 alpha = 0.05）", fontsize=7.3)
    ax.grid(axis="y", visible=False)
    ax.set_title("传统检验 vs 等效性检验的区间判读", loc="left", fontsize=8.0)

    # 右图
    ax = axes[1]
    for lab, E_dev, colr, ls in curves:
        se_dev = 0.0 if np.isinf(E_dev) else se_auc_formula(c_dev, E_dev, E_dev)
        se_tot = np.sqrt(se_vals ** 2 + se_dev ** 2)
        pw = 100.0 * norm.cdf(dc / se_tot - z90)
        ax.plot(E_vals, pw, color=colr, ls=ls, lw=1.6, label=lab)
        pw500 = float(100.0 * norm.cdf(dc / np.sqrt(se_auc_formula(c_val, 500, 500) ** 2 + se_dev ** 2) - z90))
        pw1000 = float(100.0 * norm.cdf(dc / np.sqrt(se_auc_formula(c_val, 1000, 1000) ** 2 + se_dev ** 2) - z90))
        ceil = 100.0 if se_dev == 0 else float(100.0 * norm.cdf(dc / se_dev - z90))
        pw_summary.append(f"{lab}: E=500时{pw500:.0f}%，E=1000时{pw1000:.0f}%，上限{ceil:.0f}%")
        if E_dev == 150:
            ax.axhline(ceil, color=colr, lw=0.75, ls=":", alpha=0.8)
            ax.text(985, ceil + 2.0, f"开发集 150 事件时效能上限 {ceil:.0f}%", color=colr, ha="right", va="bottom", fontsize=6.5)

    ax.axhline(80.0, color=sp.INK2, lw=0.8, ls="--")
    ax.text(70, 82.0, "80% 效能线", color=sp.INK2, fontsize=6.7, va="bottom")
    ax.set_xlim(50, 1000)
    ax.set_ylim(0, 104)
    ax.set_xlabel("验证集事件数（50% 事件率）", fontsize=7.5)
    ax.set_ylabel("检验效能（%）")
    ax.set_title("检出 c 下降 0.043：单样本 vs 两样本检验", loc="left", fontsize=8.0)
    ax.legend(loc="lower right", fontsize=6.3, handlelength=2.2)

    print("[S19b-equiv] 左图 90% CI: " + "；".join(ci_strs))
    print("[S19b-equiv] 右图效能: " + " | ".join(pw_summary))

    fig.tight_layout(w_pad=1.6)
    sp.save(fig, OUT / "S19b-equiv")


def fig_power(seed=1903, reps=1000):
    """S19b-power：按验证事件数与按总样本量比较 50% 与 10% 发生率下的外部验证效能。"""
    rng = np.random.default_rng(seed)
    lp_big = rng.normal(0.0, 1.5, 400000)
    b0_10_dev = float(brentq(lambda a: expit(a + lp_big).mean() - 0.10, -10.0, 5.0))
    b0_10_true = float(brentq(lambda a: expit(a + 0.84 * lp_big).mean() - 0.10, -10.0, 5.0))
    c_ref_50 = float(roc_auc_score(rng.binomial(1, expit(lp_big)), lp_big))
    c_ref_10 = float(roc_auc_score(rng.binomial(1, expit(b0_10_dev + lp_big)), lp_big))
    c_val_50 = float(roc_auc_score(rng.binomial(1, expit(0.84 * lp_big)), lp_big))
    c_val_10 = float(roc_auc_score(rng.binomial(1, expit(b0_10_true + 0.84 * lp_big)), lp_big))

    z_crit = float(norm.ppf(0.95))  # 单侧 alpha = 0.05
    E_grid_50 = [50, 100, 150, 200, 300, 400, 500, 650, 800, 1000]
    E_grid_10 = [25, 50, 100, 150, 200, 300, 400, 500]

    def run_sim(inc, b0_t, c_ref, E_grid):
        out = []
        for E in E_grid:
            N = int(round(E / inc))
            rej_b = 0
            rej_c = 0
            ok = 0
            for _ in range(reps):
                lp = rng.normal(0.0, 1.5, N)
                y = rng.binomial(1, expit(b0_t + 0.84 * lp))
                n1 = int(y.sum())
                if n1 < 5 or (N - n1) < 5:
                    continue
                b1, _, ll1 = fit_logit(np.column_stack([np.ones(N), lp]), y)
                b0, _, ll0 = fit_logit(np.ones((N, 1)), y, offset=lp)
                if b1 is None or b0 is None:
                    continue
                lr = max(0.0, 2.0 * (ll1 - ll0))
                c_hat, se_c = auc_hanley_se(y, lp)
                ok += 1
                if b1[1] < 1.0 and np.sqrt(lr) > z_crit:
                    rej_b += 1
                if (c_hat - c_ref) / se_c < -z_crit:
                    rej_c += 1
            out.append((E, N, 100.0 * rej_b / ok, 100.0 * rej_c / ok))
        return pd.DataFrame(out, columns=["E", "N", "pw_b", "pw_c"])

    df50 = run_sim(0.50, 0.0, c_ref_50, E_grid_50)
    df10 = run_sim(0.10, b0_10_true, c_ref_10, E_grid_10)

    def pick(df, col, val):
        return df.loc[df[col] == val].iloc[0]

    p50_100, p10_100 = pick(df50, "E", 100), pick(df10, "E", 100)
    p50_200, p10_200 = pick(df50, "E", 200), pick(df10, "E", 200)
    p50_500 = pick(df50, "E", 500)
    print(
        f"[S19b-power] 真实斜率 b=0.84（50% 发生率 c: {c_ref_50:.3f}->{c_val_50:.3f}；10% 发生率 c: {c_ref_10:.3f}->{c_val_10:.3f}）| "
        f"E=100: 10% (N=1000) 斜率 {p10_100.pw_b:.1f}% / c {p10_100.pw_c:.1f}% vs 50% (N=200) 斜率 {p50_100.pw_b:.1f}% / c {p50_100.pw_c:.1f}%；"
        f"E=200: 10% (N=2000) 斜率 {p10_200.pw_b:.1f}% / c {p10_200.pw_c:.1f}% vs 50% (N=400) 斜率 {p50_200.pw_b:.1f}% / c {p50_200.pw_c:.1f}%；"
        f"50% 在 E=500 (N=1000) 斜率 {p50_500.pw_b:.1f}% / c {p50_500.pw_c:.1f}%"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.05), sharey=True)

    # 左图：横轴为事件数 E
    ax = axes[0]
    df50_l = df50[df50["E"] <= 800]
    ax.plot(df10["E"], df10["pw_b"], "-o", ms=3.5, color=sp.FOCAL, lw=1.6, label="10% 发生率：校准斜率 b < 1")
    ax.plot(df50_l["E"], df50_l["pw_b"], "-s", ms=3.3, color=sp.CONTRAST, lw=1.6, label="50% 发生率：校准斜率 b < 1")
    ax.plot(df10["E"], df10["pw_c"], "--o", ms=3.0, color=sp.FOCAL, lw=1.3, alpha=0.85, label="10% 发生率：c 统计量下降")
    ax.plot(df50_l["E"], df50_l["pw_c"], "--s", ms=2.8, color=sp.CONTRAST, lw=1.3, alpha=0.85, label="50% 发生率：c 统计量下降")
    ax.axhline(80.0, color=sp.INK2, lw=0.8, ls=":")
    ax.axvline(100.0, color=sp.LIGHT, lw=0.8, ls="--")
    ax.annotate("", xy=(100, p10_100.pw_b - 1.5), xytext=(100, p50_100.pw_b + 1.5),
                arrowprops=dict(arrowstyle="<->", color=sp.INK2, lw=0.9))
    ax.text(
        795, 10,
        f"100 例事件时（校准斜率）：\n"
        f"10% 发生率 (N = 1000)：{p10_100.pw_b:.0f}%\n"
        f"50% 发生率 (N = 200)：{p50_100.pw_b:.0f}%",
        ha="right", va="bottom", fontsize=6.4, color=sp.INK,
        bbox=dict(fc="white", ec=sp.LIGHT, lw=0.7, alpha=0.95, pad=3.0),
    )
    ax.set_xlim(0, 825)
    ax.set_ylim(0, 104)
    ax.set_xlabel("验证集事件数")
    ax.set_ylabel("检验效能（%）")
    ax.set_title("按事件数看：低发生率非事件多，效能反而略高", loc="left", fontsize=7.8)

    # 右图：横轴为总样本量 N
    ax = axes[1]
    ax.plot(df10["N"], df10["pw_b"], "-o", ms=3.5, color=sp.FOCAL, lw=1.6, label="10% 发生率：校准斜率 b < 1")
    ax.plot(df50["N"], df50["pw_b"], "-s", ms=3.3, color=sp.CONTRAST, lw=1.6, label="50% 发生率：校准斜率 b < 1")
    ax.plot(df10["N"], df10["pw_c"], "--o", ms=3.0, color=sp.FOCAL, lw=1.3, alpha=0.85, label="10% 发生率：c 统计量下降")
    ax.plot(df50["N"], df50["pw_c"], "--s", ms=2.8, color=sp.CONTRAST, lw=1.3, alpha=0.85, label="50% 发生率：c 统计量下降")
    ax.axhline(80.0, color=sp.INK2, lw=0.8, ls=":")
    ax.text(4900, 82.0, "80% 效能", color=sp.INK2, ha="right", va="bottom", fontsize=6.6)
    ax.set_xlim(0, 5100)
    ax.set_xlabel("验证集总样本量 N")
    ax.set_title("按总样本量看：低发生率需成倍扩增样本量", loc="left", fontsize=7.8)
    ax.legend(loc="lower right", fontsize=6.3, handlelength=2.2)

    fig.tight_layout(w_pad=1.3)
    sp.save(fig, OUT / "S19b-power")


def fig_member(seed=1904):
    """S19b-member：用 M 统计量（预测风险分组重叠）与归属模型（归属 c 统计量）量化病例构成差异。"""
    rng = np.random.default_rng(seed)
    sds = np.arange(1.0, 0.05, -0.1)
    beta_true = np.full(10, 0.76)

    n_dev, n_val = 2000, 2000
    X_dev = rng.normal(0.0, sds, size=(n_dev, 10))
    X_same = rng.normal(0.0, sds, size=(n_val, 10))
    # 模拟转诊中心病例构成偏移：前 4 个强预测因子均值右移（病情偏重）且前 2 个略收窄
    shift = np.array([0.65, 0.55, 0.45, 0.35, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) * sds
    scale = np.array([0.90, 0.90, 0.95, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]) * sds
    X_shift = rng.normal(shift, scale, size=(n_val, 10))

    # 原书 19.10 节的 6 个预测概率分组
    bins = np.array([0.0, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0001])
    bin_labs = ["0-25%", "26-50%", "51-75%", "76-90%", "91-95%", "96-100%"]
    p_dev = expit(X_dev @ beta_true)
    f_dev = np.histogram(p_dev, bins=bins)[0] / n_dev

    scenarios = [("同源验证集（相同病例构成）", X_same), ("异源验证集（病情偏重偏移）", X_shift)]
    results = []
    for title, Xv in scenarios:
        p_v = expit(Xv @ beta_true)
        f_v = np.histogram(p_v, bins=bins)[0] / n_val
        ov = np.minimum(f_dev, f_v)
        M_stat = float(ov.sum())

        X_all = np.vstack([X_dev, Xv])
        s_all = np.concatenate([np.zeros(n_dev, dtype=int), np.ones(n_val, dtype=int)])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(s_all))
        for tr, te in cv.split(X_all, s_all):
            clf = LogisticRegression(C=1e4, max_iter=500).fit(X_all[tr], s_all[tr])
            oof[te] = clf.predict_proba(X_all[te])[:, 1]
        c_mem = float(roc_auc_score(s_all, oof))
        results.append((title, f_v, ov, M_stat, oof[:n_dev], oof[n_dev:], c_mem))

    print(
        f"[S19b-member] n_dev={n_dev}, n_val={n_val} | "
        f"同源: M={results[0][3]:.3f}, 归属 c={results[0][6]:.3f}；"
        f"偏移: M={results[1][3]:.3f}, 归属 c={results[1][6]:.3f} "
        f"(偏移后 >75% 高风险占比: 开发 {f_dev[3:].sum():.1%} vs 验证 {results[1][1][3:].sum():.1%})"
    )

    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.7))
    bx = np.arange(len(bin_labs))
    w = 0.36

    def logit_kde(probs, grid_p, bw=0.32):
        """在 logit 尺度做核密度估计并按雅可比换回 (0, 1)，避免端点截断失真。"""
        p_clip = np.clip(probs, 1e-4, 1.0 - 1e-4)
        z = np.log(p_clip / (1.0 - p_clip))
        gz = np.log(grid_p / (1.0 - grid_p))
        return gaussian_kde(z, bw_method=bw)(gz) / (grid_p * (1.0 - grid_p))

    for col_i, (title, f_v, ov, M_stat, m_dev, m_val, c_mem) in enumerate(results):
        # 上排：M 统计量（预测风险 6 组分布与重叠面积）
        ax = axes[0, col_i]
        ax.bar(bx - w / 2, 100 * f_dev, width=w, color=sp.FOCAL, alpha=0.68, label="开发集", zorder=2)
        ax.bar(bx + w / 2, 100 * f_v, width=w, color=sp.CONTRAST, alpha=0.68, label="验证集", zorder=2)
        ax.bar(bx, 100 * ov, width=2 * w, facecolor="none", edgecolor=sp.GREEN, lw=1.0, hatch="////",
               label="两组较小占比（求和得 M）", zorder=3)
        note_m = f"M = {M_stat:.2f}（高于 0.88）" if M_stat >= 0.88 else f"M = {M_stat:.2f}（低于 0.88）"
        col_m = sp.GREEN if M_stat >= 0.88 else sp.CONTRAST
        ax.text(0.97, 0.94, note_m, transform=ax.transAxes, ha="right", va="top",
                fontsize=7.2, fontweight="bold", color=col_m,
                bbox=dict(fc="white", ec=col_m, lw=0.7, alpha=0.92, pad=2.0))
        ax.set_xticks(bx, bin_labs, fontsize=6.4, rotation=16)
        ax.set_ylim(0, 44)
        if col_i == 0:
            ax.set_ylabel("患者占比（%）")
            ax.legend(loc="upper left", fontsize=6.0, handlelength=1.4)
        ax.set_xlabel("模型预测结局风险分组", fontsize=7.2)
        ax.set_title(f"{title}：预测风险分布", loc="left", fontsize=7.8)

        # 下排：归属模型预测概率密度
        ax = axes[1, col_i]
        grid = np.linspace(0.01, 0.99, 400)
        kde_d = logit_kde(m_dev, grid, bw=0.34)
        kde_v = logit_kde(m_val, grid, bw=0.34)
        ax.fill_between(grid, kde_d, color=sp.FOCAL, alpha=0.20)
        ax.plot(grid, kde_d, color=sp.FOCAL, lw=1.6, label="开发集患者")
        ax.fill_between(grid, kde_v, color=sp.CONTRAST, alpha=0.20)
        ax.plot(grid, kde_v, color=sp.CONTRAST, lw=1.6, label="验证集患者")
        ax.axvline(0.50, color=sp.INK2, lw=0.8, ls="--")
        ymax = max(kde_d.max(), kde_v.max()) * 1.24
        ax.set_ylim(0, ymax)
        ax.set_xlim(0.0, 1.0)
        col_c = sp.GREEN if c_mem < 0.55 else sp.CONTRAST
        ax.text(0.97, 0.93, f"归属 c = {c_mem:.2f}", transform=ax.transAxes, ha="right", va="top",
                fontsize=7.2, fontweight="bold", color=col_c,
                bbox=dict(fc="white", ec=col_c, lw=0.7, alpha=0.92, pad=2.0))
        if col_i == 0:
            ax.set_ylabel("核密度估计")
            ax.legend(loc="upper left", fontsize=6.4, handlelength=1.8)
        ax.set_xlabel("归属模型预测的“属于验证集”概率", fontsize=7.2)
        ax.set_title("归属模型（5 折交叉验证）", loc="left", fontsize=7.8)

    fig.tight_layout(h_pad=1.5, w_pad=1.4)
    sp.save(fig, OUT / "S19b-member")


if __name__ == "__main__":
    fig_split()
    fig_equiv()
    fig_power()
    fig_member()
