"""S24 第 24 章补充图。在卷目录（4_案例与新进展/）下运行：
    python3 code/supfig_S24.py
输出目录由环境变量 SUPFIG_OUT 指定（默认 figures/sup）。
只运行无需原书数据的模拟与汇总图可设 SUPFIG_SIM_ONLY=1。
图中引用的数字在运行时打印，图注以打印结果为准。

S24-step-pen  GUSTO-I 小样本中向后逐步选择入选不稳定性与惩罚估计的系数波动（24.1.1 节；读 gusto1.csv）
S24-valsize   外部验证事件数对校准斜率估计精度与校准不良检出效能的影响（24.2.1 节；参数模拟）
S24-ml-curve  GUSTO-I 上不同训练样本量下惩罚 logistic 回归与机器学习的验证学习曲线（24.3.2 节；读 gusto1.csv）
S24-datasets  全书五大核心公开案例数据集的样本量、事件数与候选预测因子规模总览（24.5 节；表 24.3–24.8 汇总数）
（注：24.4.2 节规范架构图 S24-guidelines 直接以 TikZ 写在 supfig_S24.tex 中。）
"""
import os
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.colors import ListedColormap
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)
DATA_GUSTO = Path("../src/supp/data/gusto1.csv")
SIM_ONLY = os.environ.get("SUPFIG_SIM_ONLY", "0") == "1"

PRED8 = ["A65", "SEX", "DIA", "HYP", "HRT", "HIG", "SHO", "TTR"]
PRED9_EXTRA = ["PMI", "HEI", "WEI", "SMK", "HTN", "LIP", "PAN", "FAM", "ST4"]
PRED17 = PRED8 + PRED9_EXTRA
NAMES8 = {
    "SHO": "休克",
    "A65": "年龄 > 65 岁",
    "HIG": "前壁或陈旧梗死",
    "DIA": "糖尿病",
    "HYP": "低血压",
    "HRT": "心动过速",
    "TTR": "胸痛缓解 > 1 h",
    "SEX": "女性",
}


def load_gusto(path=DATA_GUSTO):
    df = pd.read_csv(path)
    print(f"[S24] gusto1.csv 原始列名 ({len(df.columns)} 列): {list(df.columns)}")
    df.columns = [c.strip().upper() for c in df.columns]
    print(f"[S24] gusto1.csv 样本量 n = {len(df)}，30 天死亡 {int(df['DAY30'].sum())} ({df['DAY30'].mean():.2%})")
    return df


def _fit_logit_sm(X_df, y):
    Xd = sm.add_constant(X_df.astype(float), has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sm.Logit(y.astype(float), Xd).fit(disp=0, maxiter=100)


def _backward_p05(df, cols, sls=0.05):
    keep = list(cols)
    y = df["DAY30"].values.astype(float)
    while keep:
        try:
            m = _fit_logit_sm(df[keep], y)
            pv = m.pvalues.drop("const")
        except Exception:  # noqa: BLE001 小样本偶有完全分离
            return None
        if not np.all(np.isfinite(m.params)) or np.abs(m.params.drop("const")).max() > 15:
            return None
        pv = pv.fillna(1.0)
        worst = pv.idxmax()
        if pv[worst] < sls:
            coef = {c: 0.0 for c in cols}
            for c in keep:
                coef[c] = float(m.params[c])
            return keep, coef
        keep.remove(worst)
    return [], {c: 0.0 for c in cols}


def _fit_ridge_pml(Xs, y, lam):
    """标准化设计矩阵上的 L2 惩罚极大似然估计（对应 rms::pentrace）。"""
    n, p = Xs.shape
    Xd = np.column_stack([np.ones(n), Xs])
    pen = np.zeros(p + 1)
    pen[1:] = lam
    beta = np.zeros(p + 1)
    p0 = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
    beta[0] = np.log(p0 / (1.0 - p0))
    for _ in range(30):
        mu = expit(Xd @ beta)
        w = np.clip(mu * (1.0 - mu), 1e-9, None)
        grad = Xd.T @ (y - mu) - pen * beta
        H = (Xd.T * w) @ Xd + np.diag(pen)
        step = np.linalg.solve(H, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    mu = np.clip(expit(Xd @ beta), 1e-12, 1.0 - 1e-12)
    ll = float(np.sum(y * np.log(mu) + (1.0 - y) * np.log(1.0 - mu)))
    w = np.clip(mu * (1.0 - mu), 1e-9, None)
    I_unpen = (Xd.T * w) @ Xd
    I_pen = I_unpen + np.diag(pen)
    df_eff = float(np.trace(np.linalg.solve(I_pen, I_unpen)) - 1.0)
    return beta, ll, df_eff


def _ridge_pentrace(X_raw, y, grid=(1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 30)):
    mu_x = X_raw.mean(axis=0)
    sd_x = X_raw.std(axis=0, ddof=1)
    sd_x = np.where(sd_x > 0, sd_x, 1.0)
    Xs = (X_raw - mu_x) / sd_x
    p0 = float(np.clip(y.mean(), 1e-9, 1.0 - 1e-9))
    ll0 = float(len(y) * (p0 * np.log(p0) + (1.0 - p0) * np.log(1.0 - p0)))
    best_aic = -np.inf
    best_beta = None
    best_lam = grid[0]
    for lam in grid:
        b, ll, df_eff = _fit_ridge_pml(Xs, y, lam)
        aic = 2.0 * (ll - ll0) - 2.0 * df_eff
        if aic > best_aic:
            best_aic = aic
            best_beta = b
            best_lam = lam
    return best_beta[1:] / sd_x, best_lam


def _lasso_cv_coefs(X_raw, y, seed):
    mu_x = X_raw.mean(axis=0)
    sd_x = X_raw.std(axis=0, ddof=1)
    sd_x = np.where(sd_x > 0, sd_x, 1.0)
    Xs = (X_raw - mu_x) / sd_x
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cs = np.logspace(-2.5, 1.5, 25)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegressionCV(
            Cs=cs, cv=cv, penalty="l1", solver="liblinear",
            scoring="neg_log_loss", tol=1e-3, max_iter=400,
        )
        clf.fit(Xs, y.astype(int))
    return clf.coef_.ravel() / sd_x


def fig_step_pen(df, max_groups=50, seed=2401):
    """补图 24.1：50 个 GUSTO-I 小样本中的向后逐步选择不稳定性与惩罚估计系数波动。"""
    full_m = _fit_logit_sm(df[PRED8], df["DAY30"].values)
    full_coef = {c: float(full_m.params[c]) for c in PRED8}

    if "GRPS" in df.columns:
        grp_ids = sorted(df["GRPS"].dropna().unique())
        sub_iter = [(int(g), df[df["GRPS"] == g]) for g in grp_ids]
    else:
        print("[S24-step-pen] 警告：未找到 GRPS 列，改用固定种子按 121 组随机划分。")
        rng_g = np.random.default_rng(seed)
        perm = rng_g.permutation(len(df))
        chunks = np.array_split(perm, 121)
        sub_iter = [(i + 1, df.iloc[idx]) for i, idx in enumerate(chunks)]

    inc_rows, step_rows, ridge_rows, lasso_rows = [], [], [], []
    ev_counts, n_counts = [], []
    for gid, s in sub_iter:
        if len(inc_rows) >= max_groups:
            break
        y = s["DAY30"].values.astype(float)
        # 与原书 11-main-effects-select.qmd 一致：排除 SHO 完全分离或全模型不收敛的组
        if ((y == 1) & (s["SHO"].values == 1)).sum() == 0 or ((y == 0) & (s["SHO"].values == 1)).sum() == 0:
            continue
        if y.sum() < 5:
            continue
        bw = _backward_p05(s, PRED8, sls=0.05)
        if bw is None:
            continue
        kept, bw_coef = bw
        X_raw = s[PRED8].values.astype(float)
        r_coef, _ = _ridge_pentrace(X_raw, y)
        l_coef = _lasso_cv_coefs(X_raw, y, seed=seed + gid)

        inc_rows.append([1 if c in kept else 0 for c in PRED8])
        step_rows.append([bw_coef[c] for c in PRED8])
        ridge_rows.append(r_coef)
        lasso_rows.append(l_coef)
        ev_counts.append(int(y.sum()))
        n_counts.append(len(s))

    K = len(inc_rows)
    M_inc = pd.DataFrame(inc_rows, columns=PRED8)
    M_step = pd.DataFrame(step_rows, columns=PRED8)
    M_ridge = pd.DataFrame(ridge_rows, columns=PRED8)
    M_lasso = pd.DataFrame(lasso_rows, columns=PRED8)

    freq = M_inc.mean().sort_values(ascending=False)
    combos = pd.Series(
        ["+".join([c for c in PRED8 if row[c] == 1]) or "空模型" for _, row in M_inc.iterrows()]
    ).value_counts()
    top_combo, top_cnt = combos.index[0], int(combos.iloc[0])

    print(
        f"[S24-step-pen] 有效小样本 K={K}（样本量均值 {np.mean(n_counts):.0f}，"
        f"死亡数均值 {np.mean(ev_counts):.1f}，范围 {min(ev_counts)}-{max(ev_counts)}）；"
        f"p<0.05 逐步选择出现 {len(combos)} 种不同组合，最常见组合 {top_combo} 仅占 {top_cnt}/{K} ({top_cnt / K:.0%})；"
        f"入选变量数中位数 {M_inc.sum(1).median():.0f}（范围 {M_inc.sum(1).min()}-{M_inc.sum(1).max()}）"
    )
    print(
        "[S24-step-pen] 各变量入选率："
        + "，".join(f"{c} {freq[c]:.0%}" for c in freq.index)
    )

    show_vars = ["A65", "HYP", "DIA"]
    for v in show_vars:
        sv = M_step[v].values
        rv = M_ridge[v].values
        lv = M_lasso[v].values
        sel_mask = sv != 0
        cond_mean = float(sv[sel_mask].mean()) if sel_mask.any() else float("nan")
        print(
            f"[S24-step-pen] {v} ({NAMES8[v]}): 全集参考={full_coef[v]:.2f} | "
            f"逐步 入选率={sel_mask.mean():.0%}, 入选均值={cond_mean:.2f}, 总SD={sv.std(ddof=1):.2f} | "
            f"岭 均值={rv.mean():.2f}, SD={rv.std(ddof=1):.2f} | "
            f"lasso 非零率={(lv != 0).mean():.0%}, 均值={lv.mean():.2f}, SD={lv.std(ddof=1):.2f}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.25), gridspec_kw={"width_ratios": [1.08, 1.32]})

    # 左图：50 个独立小样本 × 8 预测因子的入选热图
    ax = axes[0]
    order = list(freq.index)
    mat = M_inc[order].T.values
    cmap = ListedColormap(["#EFECE6", sp.FOCAL])
    ax.pcolormesh(mat, cmap=cmap, edgecolors="white", linewidth=0.45)
    ax.invert_yaxis()
    ax.set_yticks(
        np.arange(len(order)) + 0.5,
        [f"{NAMES8[c]} ({freq[c]:.0%})" for c in order],
        fontsize=7,
    )
    xticks = [0.5, 9.5, 19.5, 29.5, 39.5, K - 0.5]
    xlabels = ["1", "10", "20", "30", "40", str(K)]
    ax.set_xticks(xticks, xlabels)
    ax.set_xlabel(f"独立小样本编号（共 {len(combos)} 种组合，最常见占 {top_cnt / K:.0%}）")
    ax.set_title("向后逐步选择入选情况（蓝色 = 入选）", loc="left")
    ax.grid(False)

    # 右图：3 个代表性预测因子的回归系数分布对比
    ax = axes[1]
    rng_jit = np.random.default_rng(seed + 99)
    offsets = (-0.24, 0.0, 0.24)
    methods = [
        ("向后逐步 (P < 0.05)", M_step, sp.CONTRAST, "o"),
        ("岭惩罚 (L2)", M_ridge, sp.FOCAL, "s"),
        ("lasso (L1)", M_lasso, sp.GREEN, "^"),
    ]
    ax.axhline(0.0, color=sp.LIGHT, lw=0.8, zorder=1)
    y_vals_all = []
    for gi, v in enumerate(show_vars):
        ref = full_coef[v]
        ax.plot(
            [gi - 0.37, gi + 0.37], [ref, ref],
            color=sp.INK2, ls="--", lw=1.1, zorder=4,
            label="全集参考系数 (n = 40,830)" if gi == 0 else None,
        )
        for (mlab, M_df, colr, mk), off in zip(methods, offsets):
            vals = np.clip(M_df[v].values, -0.8, 3.0)
            y_vals_all.append(vals)
            jx = gi + off + rng_jit.uniform(-0.065, 0.065, K)
            ax.scatter(
                jx, vals, s=11, color=colr, marker=mk, alpha=0.58,
                edgecolors="none", zorder=2,
                label=mlab if gi == 0 else None,
            )
            med = float(np.median(M_df[v].values))
            ax.plot([gi + off - 0.09, gi + off + 0.09], [med, med], color=colr, lw=2.0, zorder=5)

    all_v = np.concatenate(y_vals_all)
    y_lo = min(-0.35, float(np.quantile(all_v, 0.01)) - 0.15)
    y_hi = min(3.20, max(2.65, float(np.quantile(all_v, 0.99)) + 0.50))
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlim(-0.52, len(show_vars) - 0.48)
    ax.set_xticks(range(len(show_vars)), [NAMES8[v] for v in show_vars])
    ax.set_ylabel("logistic 回归系数估计值")
    ax.set_title("3 个代表性预测因子的系数分布", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(
        loc="upper right", fontsize=6.6, handlelength=1.6, markerscale=1.0,
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
    )

    fig.tight_layout(w_pad=1.4)
    sp.save(fig, OUT / "S24-step-pen")


def _fit_calib_slope(lp, y):
    """二参数 logistic 校准回归 logit P(Y=1) = a + b * lp，返回 (b, se_b)。"""
    b0, b1 = 0.0, 1.0
    for _ in range(20):
        p = expit(b0 + b1 * lp)
        w = p * (1.0 - p)
        g0 = np.sum(y - p)
        g1 = np.sum((y - p) * lp)
        h00 = np.sum(w)
        h01 = np.sum(w * lp)
        h11 = np.sum(w * lp * lp)
        det = h00 * h11 - h01 * h01
        if det <= 1e-12:
            return np.nan, np.nan
        d0 = (h11 * g0 - h01 * g1) / det
        d1 = (-h01 * g0 + h00 * g1) / det
        b0 += d0
        b1 += d1
        if abs(d0) + abs(d1) < 1e-8:
            break
    p = expit(b0 + b1 * lp)
    w = p * (1.0 - p)
    h00 = np.sum(w)
    h01 = np.sum(w * lp)
    h11 = np.sum(w * lp * lp)
    det = h00 * h11 - h01 * h01
    if det <= 1e-12:
        return np.nan, np.nan
    se_b1 = float(np.sqrt(h00 / det))
    return float(b1), se_b1


def fig_valsize(reps=1000, seed=2402):
    """补图 24.2：外部验证事件数对校准斜率估计精度与校准不良检出效能的影响（参数模拟）。"""
    prev = 0.10
    target_c = 0.78
    rng_cal = np.random.default_rng(24020)
    z_big = rng_cal.standard_normal(400_000)

    def find_intercept(sigma):
        return brentq(lambda m: expit(m + sigma * z_big).mean() - prev, -10.0, 5.0)

    def pop_auc(sigma):
        mu = find_intercept(sigma)
        eta = mu + sigma * z_big
        y_tmp = rng_cal.binomial(1, expit(eta))
        return roc_auc_score(y_tmp, eta), mu

    sigma0 = brentq(lambda s: pop_auc(s)[0] - target_c, 0.5, 2.5, xtol=1e-3)
    c_real, mu0 = pop_auc(sigma0)

    E_list = [25, 50, 100, 200, 400, 600]
    rng = np.random.default_rng(seed)
    results = {}
    z_crit = 1.959963984540054

    for beta_true in (0.75, 0.85):
        sig_lp = sigma0 / beta_true
        a_lp = find_intercept(sig_lp)
        rows = []
        for E in E_list:
            N = int(round(E / prev))
            slopes, rej = [], []
            for _ in range(reps):
                z = rng.standard_normal(N)
                eta_true = mu0 + sigma0 * z
                lp = a_lp + sig_lp * z
                y = rng.binomial(1, expit(eta_true))
                if y.sum() < 3 or y.sum() > N - 3:
                    continue
                b1, se1 = _fit_calib_slope(lp, y)
                if np.isfinite(b1) and np.isfinite(se1) and se1 > 0:
                    slopes.append(b1)
                    rej.append(abs((b1 - 1.0) / se1) > z_crit)
            slopes = np.array(slopes)
            rows.append(
                {
                    "E": E,
                    "N": N,
                    "med": float(np.median(slopes)),
                    "q025": float(np.quantile(slopes, 0.025)),
                    "q25": float(np.quantile(slopes, 0.25)),
                    "q75": float(np.quantile(slopes, 0.75)),
                    "q975": float(np.quantile(slopes, 0.975)),
                    "power": 100.0 * float(np.mean(rej)),
                }
            )
        results[beta_true] = pd.DataFrame(rows)

    r75 = results[0.75]
    r85 = results[0.85]
    summary_75 = "；".join(
        f"E={int(r.E)} 中位数 {r.med:.2f} (95% 区间 {r.q025:.2f}-{r.q975:.2f}, 效能 {r.power:.0f}%)"
        for r in r75.itertuples()
    )
    summary_85 = "；".join(
        f"E={int(r.E)} 效能 {r.power:.0f}%"
        for r in r85.itertuples()
    )
    print(f"[S24-valsize] 设定：事件率 {prev:.0%}，外部真实 c={c_real:.3f}，每档 {reps} 次模拟")
    print(f"[S24-valsize] 真实斜率 0.75：{summary_75}")
    print(f"[S24-valsize] 真实斜率 0.85：{summary_85}")

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05))

    # 左图：校准斜率估计的漏斗分布带（真实斜率 = 0.75）
    ax = axes[0]
    ex = r75["E"].values
    ax.fill_between(ex, r75["q025"], r75["q975"], color=sp.FOCAL, alpha=0.16, label="95% 经验分布区间")
    ax.fill_between(ex, r75["q25"], r75["q75"], color=sp.FOCAL, alpha=0.36, label="四分位间距 (IQR)")
    ax.plot(ex, r75["med"], "-o", color=sp.FOCAL, lw=1.6, ms=3.8, label="估计中位数")
    ax.axhline(1.0, color=sp.CONTRAST, ls="--", lw=1.0)
    ax.axhline(0.75, color=sp.INK2, ls=":", lw=0.95)
    ax.text(590, 1.022, "理想值 = 1.0", ha="right", va="bottom", color=sp.CONTRAST, fontsize=7)
    ax.text(26, 0.725, "真实斜率 = 0.75", ha="left", va="top", color=sp.INK2, fontsize=6.8,
            bbox=dict(fc="white", ec="none", alpha=0.72, pad=1.0))
    ax.set_xscale("log")
    ax.set_xticks(E_list)
    ax.set_xticklabels([str(e) for e in E_list])
    ax.minorticks_off()
    ax.set_xlim(22, 680)
    ax.set_ylim(0.36, 1.26)
    ax.set_xlabel("外部验证集期望事件数（事件率 10%）")
    ax.set_ylabel("估计的校准斜率")
    ax.set_title("校准斜率估计精度（真实斜率 = 0.75）", loc="left")
    ax.legend(loc="lower right", fontsize=6.6)

    # 右图：对 H0: b = 1 (alpha = 0.05) 的检出效能曲线
    ax = axes[1]
    for e_ref in (100, 200):
        ax.axvline(e_ref, color=sp.LIGHT, ls=":", lw=0.9, zorder=1)
    ax.axhline(80, color=sp.INK2, ls="--", lw=0.85, zorder=1)
    ax.text(24, 82.5, "80% 效能线", ha="left", va="bottom", color=sp.INK2, fontsize=6.8)

    ax.plot(r75["E"], r75["power"], "-o", color=sp.CONTRAST, lw=1.6, ms=3.8, label="真实斜率 = 0.75", zorder=3)
    ax.plot(r85["E"], r85["power"], "-s", color=sp.FOCAL, lw=1.6, ms=3.8, label="真实斜率 = 0.85", zorder=3)

    # 关键点数值标注，避免重叠
    ann75 = {25: (6, 6), 50: (0, 6), 100: (-11, 6)}
    for r in r75.itertuples():
        if int(r.E) in ann75:
            dx, dy = ann75[int(r.E)]
            ax.annotate(
                f"{r.power:.0f}%", (r.E, r.power),
                xytext=(dx, dy), textcoords="offset points",
                ha="center", va="bottom", fontsize=6.8, color=sp.CONTRAST,
            )
    ann85 = {100: (0, -10), 200: (2, -10), 400: (14, -3)}
    for r in r85.itertuples():
        if int(r.E) in ann85:
            dx, dy = ann85[int(r.E)]
            ax.annotate(
                f"{r.power:.0f}%", (r.E, r.power),
                xytext=(dx, dy), textcoords="offset points",
                ha="center", va="top", fontsize=6.8, color=sp.FOCAL,
            )

    ax.set_xscale("log")
    ax.set_xticks(E_list)
    ax.set_xticklabels([str(e) for e in E_list])
    ax.minorticks_off()
    ax.set_xlim(22, 680)
    ax.set_ylim(0, 108)
    ax.set_xlabel("外部验证集期望事件数（事件率 10%）")
    ax.set_ylabel("检出校准不良的效能（%）")
    ax.set_title("双侧检验 H0: 斜率 = 1 的效能", loc="left")
    ax.legend(loc="lower right", fontsize=6.8)

    fig.tight_layout(w_pad=1.4)
    sp.save(fig, OUT / "S24-valsize")


def _prepare_pred17(df):
    missing_cols = [c for c in PRED17 if c not in df.columns]
    if missing_cols:
        raise KeyError(f"gusto1.csv 缺少列：{missing_cols}；现有列：{list(df.columns)}")
    sub = df[PRED17].copy()
    if sub["SMK"].nunique(dropna=True) > 2:
        sub = pd.get_dummies(sub, columns=["SMK"], drop_first=True, dtype=float)
    return sub.astype(float)


def fig_ml_curve(df, seed=2403):
    """补图 24.3：GUSTO-I 上不同训练样本量下惩罚 logistic 回归与机器学习模型的独立验证学习曲线。"""
    y_all = df["DAY30"].values.astype(int)
    X8_df = df[PRED8].astype(float)
    X17_df = _prepare_pred17(df)
    X8_all = X8_df.values
    X17_all = X17_df.values

    idx_all = np.arange(len(df))
    idx_pool, idx_val = train_test_split(
        idx_all, test_size=10830, stratify=y_all, random_state=seed,
    )
    X8_val, X17_val, y_val = X8_all[idx_val], X17_all[idx_val], y_all[idx_val]
    X8_pool, X17_pool, y_pool = X8_all[idx_pool], X17_all[idx_pool], y_all[idx_pool]

    # 若存在偶发缺失值，以训练池中位数填补（零验证集泄露）
    if np.isnan(X17_pool).any() or np.isnan(X17_val).any():
        med17 = np.nanmedian(X17_pool, axis=0)
        X17_pool = np.where(np.isnan(X17_pool), med17, X17_pool)
        X17_val = np.where(np.isnan(X17_val), med17, X17_val)

    bs_null = float(brier_score_loss(y_val, np.full(len(y_val), y_val.mean())))
    event_rate = float(y_pool.mean())
    n_grid = [400, 800, 1600, 3200, 8000, 20000]
    rep_map = {400: 20, 800: 20, 1600: 20, 3200: 15, 8000: 10, 20000: 10}

    records = []
    pos_idx = np.where(y_pool == 1)[0]
    neg_idx = np.where(y_pool == 0)[0]
    rng = np.random.default_rng(seed + 1)

    for n_tr in n_grid:
        n_pos = int(round(n_tr * event_rate))
        n_neg = n_tr - n_pos
        for r in range(rep_map[n_tr]):
            sub_idx = np.concatenate([
                rng.choice(pos_idx, n_pos, replace=False),
                rng.choice(neg_idx, n_neg, replace=False),
            ])
            rng.shuffle(sub_idx)
            y_tr = y_pool[sub_idx]
            X8_tr = X8_pool[sub_idx]
            X17_tr = X17_pool[sub_idx]
            rs = seed * 100 + n_tr + r

            # 1) 8 核心变量岭惩罚 logistic 回归
            sc8 = StandardScaler()
            X8_tr_s = sc8.fit_transform(X8_tr)
            X8_va_s = sc8.transform(X8_val)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m_ridge = LogisticRegressionCV(
                    Cs=np.logspace(-3, 2, 10), cv=5, penalty="l2",
                    solver="lbfgs", scoring="neg_log_loss", max_iter=300,
                ).fit(X8_tr_s, y_tr)
            p_ridge = m_ridge.predict_proba(X8_va_s)[:, 1]

            # 2) 17 变量 lasso logistic 回归
            sc17 = StandardScaler()
            X17_tr_s = sc17.fit_transform(X17_tr)
            X17_va_s = sc17.transform(X17_val)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m_lasso = LogisticRegressionCV(
                    Cs=np.logspace(-3, 1.2, 10), cv=5, penalty="l1",
                    solver="liblinear", tol=1e-3, scoring="neg_log_loss", max_iter=300,
                ).fit(X17_tr_s, y_tr)
            p_lasso = m_lasso.predict_proba(X17_va_s)[:, 1]

            # 3) 17 变量随机森林
            m_rf = RandomForestClassifier(
                n_estimators=120, min_samples_leaf=5, max_features="sqrt",
                n_jobs=-1, random_state=rs,
            ).fit(X17_tr, y_tr)
            p_rf = m_rf.predict_proba(X17_val)[:, 1]

            # 4) 17 变量梯度 boosting 树
            m_gb = HistGradientBoostingClassifier(
                max_iter=100, learning_rate=0.05, max_depth=3,
                min_samples_leaf=10, early_stopping=False, random_state=rs,
            ).fit(X17_tr, y_tr)
            p_gb = m_gb.predict_proba(X17_val)[:, 1]

            for mname, pr in [
                ("ridge8", p_ridge),
                ("lasso17", p_lasso),
                ("rf17", p_rf),
                ("gbdt17", p_gb),
            ]:
                auc = float(roc_auc_score(y_val, pr))
                sbs = 100.0 * (1.0 - float(brier_score_loss(y_val, pr)) / bs_null)
                records.append((n_tr, mname, auc, sbs))

    res = pd.DataFrame(records, columns=["n_train", "model", "auc", "sbs"])
    piv_auc = res.groupby(["n_train", "model"])["auc"].median().unstack()
    piv_sbs = res.groupby(["n_train", "model"])["sbs"].median().unstack()
    print(f"[S24-ml-curve] 独立验证集 n={len(y_val)}（死亡 {int(y_val.sum())}，事件率 {y_val.mean():.2%}）")
    print("[S24-ml-curve] 验证集 c 统计量中位数：\n" + piv_auc[["ridge8", "lasso17", "rf17", "gbdt17"]].round(3).to_string())
    print("[S24-ml-curve] 验证集尺度化 Brier 分数（%）中位数：\n" + piv_sbs[["ridge8", "lasso17", "rf17", "gbdt17"]].round(1).to_string())

    styles = [
        ("ridge8", "8 因子岭回归（学科预选）", sp.FOCAL, "o"),
        ("lasso17", "17 因子 lasso 回归", sp.GREEN, "s"),
        ("rf17", "17 因子随机森林", sp.ORANGE, "^"),
        ("gbdt17", "17 因子梯度 boosting", sp.CONTRAST, "D"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.1))
    xtick_labs = [f"{n:,}\n(~{int(round(n * event_rate))})" for n in n_grid]

    for ax, metric, ylabel, title in [
        (axes[0], "auc", "独立验证集 c 统计量", "区分度学习曲线"),
        (axes[1], "sbs", "独立验证集尺度化 Brier 分数（%）", "整体性能学习曲线"),
    ]:
        for key, lab, colr, mk in styles:
            sub = res[res["model"] == key]
            q = sub.groupby("n_train")[metric].quantile([0.25, 0.5, 0.75]).unstack()
            xs = q.index.values
            ax.fill_between(xs, q[0.25], q[0.75], color=colr, alpha=0.14)
            ax.plot(xs, q[0.5], f"-{mk}", color=colr, lw=1.55, ms=3.8, label=lab)
        if metric == "sbs":
            ax.axhline(0.0, color=sp.INK2, ls="--", lw=0.85)
            ax.text(n_grid[-1], 0.4, "零模型基准 = 0%", ha="right", va="bottom", color=sp.INK2, fontsize=6.6)
        ax.set_xscale("log")
        ax.set_xticks(n_grid)
        ax.set_xticklabels(xtick_labs, fontsize=6.6)
        ax.minorticks_off()
        ax.set_xlabel("训练样本量（括号内为平均死亡事件数）")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")

    axes[0].legend(loc="lower right", fontsize=6.5)
    fig.tight_layout(w_pad=1.4)
    sp.save(fig, OUT / "S24-ml-curve")


def fig_datasets():
    """补图 24.5：全书五大核心公开案例数据集的信息量全景（原书表 24.3–24.8 汇总数字）。"""
    rows = [
        # (名称, 简短主题, p, E, N, 结局类型, 文本偏移dx(pt), dy(pt), ha, va)
        ("GUSTO-I 全集", "大规模模拟与 7 步建模", 17, 2851, 40830, "短期二分类", 14, 2, "left", "center"),
        ("GUSTO-I 西部", "区域更新", 17, 135, 2188, "短期二分类", 9, 0, "left", "center"),
        ("GUSTO-I Sample4", "惩罚估计", 17, 52, 785, "短期二分类", 8, 0, "left", "center"),
        ("GUSTO-I Sample5", "小样本逐步选择", 17, 24, 429, "短期二分类", 8, -1, "left", "center"),
        ("SMART", "生存与多重插补", 26, 460, 3873, "长期生存", 2, 13, "right", "bottom"),
        ("睾丸癌（开发）", "连续变量变换与收缩", 6, 245, 544, "二分类诊断", 8, -3, "left", "center"),
        ("睾丸癌（验证）", "外部验证", 6, 76, 273, "二分类诊断", 8, 12, "left", "center"),
        ("AAA", "融合文献先验", 7, 18, 238, "短期二分类", 8, 0, "left", "center"),
        ("TBI（不良结局）", "有序结局与缺失", 14, 851, 2159, "6 个月神经功能", -10, 8, "right", "center"),
        ("TBI（死亡）", "外部验证与评分表", 14, 503, 2159, "6 个月神经功能", -10, -8, "right", "center"),
    ]
    df = pd.DataFrame(rows, columns=["name", "role", "p", "E", "N", "otype", "dx", "dy", "ha", "va"])
    df["epv"] = df["E"] / df["p"]

    epv_str = "；".join(f"{r.name} N={r.N}, E={r.E}, p={r.p} (EPV={r.epv:.1f})" for r in df.itertuples())
    print(f"[S24-datasets] 共 {len(df)} 个数据子集：{epv_str}")

    color_map = {
        "短期二分类": sp.FOCAL,
        "二分类诊断": sp.GREEN,
        "6 个月神经功能": sp.ORANGE,
        "长期生存": sp.CONTRAST,
    }

    fig, ax = plt.subplots(figsize=(6.9, 4.25))

    # EPV 参考曲线与低 EPV 阴影
    px = np.linspace(3.5, 29.8, 200)
    ax.fill_between(px, 9.0, 10.0 * px, color=sp.GRID, alpha=0.50, zorder=0)
    ax.text(29.3, 13.0, "EPV < 10（高过拟合风险区）", ha="right", va="bottom", color=sp.INK2, fontsize=6.8)
    for epv_ref, x_lab in ((10, 29.4), (20, 29.4), (50, 24.8)):
        ax.plot(px, epv_ref * px, color=sp.INK2, ls="--", lw=0.75, alpha=0.7, zorder=1)
        ax.text(x_lab, epv_ref * x_lab * 1.08, f"EPV = {epv_ref}", ha="right", va="bottom",
                color=sp.INK2, fontsize=6.6)

    # 同一研究的嵌套/关联子集竖向连线
    for x_grp, e_lo, e_hi in ((17, 24, 2851), (6, 76, 245), (14, 503, 851)):
        ax.plot([x_grp, x_grp], [e_lo, e_hi], color=sp.LIGHT, ls=":", lw=1.0, zorder=1)

    # 绘制气泡（面积与 sqrt(N) 成正比）
    def _size(n_val):
        return 18.0 + 1.65 * np.sqrt(n_val)

    for otype, colr in color_map.items():
        sub = df[df["otype"] == otype]
        ax.scatter(
            sub["p"], sub["E"], s=_size(sub["N"].values),
            color=colr, alpha=0.86, edgecolors="white", linewidths=0.8,
            zorder=3,
        )

    # 精细标注每个案例的名称、样本量/事件数与核心示范主题
    for r in df.itertuples():
        label = f"{r.name}\n(N={r.N:,}, E={r.E:,}; {r.role})"
        ax.annotate(
            label, (r.p, r.E),
            xytext=(r.dx, r.dy), textcoords="offset points",
            ha=r.ha, va=r.va, fontsize=6.2, color=sp.INK,
            linespacing=1.16, zorder=4,
        )

    ax.set_yscale("log")
    ax.set_xlim(3.5, 30.2)
    ax.set_ylim(10, 11500)
    ax.set_xticks([5, 10, 15, 20, 25])
    ax.set_yticks([10, 20, 50, 100, 200, 500, 1000, 2000, 5000])
    ax.set_yticklabels(["10", "20", "50", "100", "200", "500", "1,000", "2,000", "5,000"])
    ax.minorticks_off()
    ax.set_xlabel("候选预测因子数 p")
    ax.set_ylabel("结局事件数 E（对数刻度）")
    ax.set_title("全书五个公开案例的信息量分布（气泡面积与 N 的平方根成正比）", loc="left")

    # 双图例：左上角统一圆点大小的结局类型；右上角高处（远高于 EPV=50 线）的样本量参考
    type_handles = [
        ax.scatter([], [], s=42, color=colr, edgecolors="white", linewidths=0.6, label=otype)
        for otype, colr in color_map.items()
    ]
    leg1 = ax.legend(handles=type_handles, title="结局类型", loc="upper left",
                     fontsize=6.5, title_fontsize=6.8,
                     frameon=True, facecolor="white", edgecolor="none", framealpha=0.88)
    ax.add_artist(leg1)

    size_handles = [
        ax.scatter([], [], s=_size(nv), color=sp.LIGHT, edgecolors=sp.INK2, linewidths=0.6, label=f"N = {nv:,}")
        for nv in (500, 3000, 40000)
    ]
    ax.legend(handles=size_handles, title="样本量参考", loc="upper right",
              fontsize=6.3, title_fontsize=6.6, labelspacing=1.35, handletextpad=1.0, borderpad=0.5,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.88)

    fig.tight_layout()
    sp.save(fig, OUT / "S24-datasets")


if __name__ == "__main__":
    fig_valsize()
    fig_datasets()
    if SIM_ONLY:
        print("[S24] SUPFIG_SIM_ONLY=1：跳过需读取原书 gusto1.csv 的 S24-step-pen 与 S24-ml-curve。")
    else:
        gusto = load_gusto(DATA_GUSTO)
        fig_step_pen(gusto)
        fig_ml_curve(gusto)
