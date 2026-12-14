"""S10 第 10 章补充图。在卷目录（2_模型开发/）下运行：python3 code/supfig_S10.py
可用环境变量 SUPFIG_OUT 指定输出目录（默认 figures/sup）。
图中引用的数字在运行时打印，图注以打印结果为准。

S10-suppress  预测因子相关性对单变量效应的放大与遮蔽（模拟；10.1.3 节）
S10-rare      低频强预测因子在不同样本量下的分离风险与系数变异（模拟；10.1.5 节）
S10-comorbi   食管癌术后死亡预测中 5 种合并症的患病率与等权重假定偏离检验（EsoSurgery.csv；10.2.2 节）
S10-pca       无监督主成分降维的样本外表现：信号方向与方差方向一致或偏离（模拟；10.2.4 节）
S10-pool      合并亚组共享主效应与独立建模的偏倚-方差权衡及交互检验效能（模拟；10.3.2 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)
DATA_ESO = Path("../src/supp/data/EsoSurgery.csv")


def _fit_logit(X, y, max_iter=40, tol=1e-8):
    """快速带步长折半回溯的 logistic 回归极大似然求解（与 statsmodels.Logit 一致）。"""
    beta = np.zeros(X.shape[1])
    ym = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
    beta[0] = np.log(ym / (1.0 - ym))

    def loglik(b):
        eta = X @ b
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)))

    ll = loglik(beta)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(mu * (1.0 - mu), 1e-12)
        g = X.T @ (y - mu)
        H = (X.T * w) @ X
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None, None, None, False
        alpha = 1.0
        b_try = beta
        ll_try = ll
        while alpha > 1e-6:
            b_try = beta + alpha * step
            ll_try = loglik(b_try)
            if ll_try >= ll - 1e-10:
                break
            alpha *= 0.5
        beta, ll = b_try, ll_try
        if np.max(np.abs(beta)) > 15.0:
            return None, None, None, False
        if np.max(np.abs(alpha * step)) < tol:
            eta = np.clip(X @ beta, -30.0, 30.0)
            mu = 1.0 / (1.0 + np.exp(-eta))
            w = np.maximum(mu * (1.0 - mu), 1e-12)
            try:
                cov = np.linalg.inv((X.T * w) @ X)
            except np.linalg.LinAlgError:
                return None, None, None, False
            diag = np.diag(cov)
            if np.any(diag <= 0) or not np.all(np.isfinite(diag)):
                return None, None, None, False
            return beta, np.sqrt(diag), ll, True
    return None, None, None, False


def _pop_univariate_slope(rho, b0, b1, b2, z_q, w_q):
    """Gauss-Hermite 数值积分求总体单变量 logistic 回归斜率。"""
    sd2 = np.sqrt(max(1.0 - rho ** 2, 1e-12))
    eta = b0 + (b1 + rho * b2) * z_q[:, None] + b2 * sd2 * z_q[None, :]
    py_x1 = (1.0 / (1.0 + np.exp(-eta))) @ w_q
    a, s = b0, b1 + rho * b2
    for _ in range(30):
        mu = 1.0 / (1.0 + np.exp(-np.clip(a + s * z_q, -30.0, 30.0)))
        wt = w_q * mu * (1.0 - mu)
        g0 = np.sum(w_q * (py_x1 - mu))
        g1 = np.sum(w_q * z_q * (py_x1 - mu))
        H00 = np.sum(wt)
        H01 = np.sum(wt * z_q)
        H11 = np.sum(wt * z_q ** 2)
        da, ds = np.linalg.solve([[H00, H01], [H01, H11]], [g0, g1])
        a += da
        s += ds
        if max(abs(da), abs(ds)) < 1e-10:
            break
    return float(s)


def fig_suppress(seed=1001, n=450, reps=500):
    """10.1.3 节：两预测因子相关系数对单变量对数比值比及显著检出率的影响。"""
    b0, b1, b2 = -1.8, 0.55, 1.10
    z_q, w_q = np.polynomial.hermite.hermgauss(35)
    z_q = z_q * np.sqrt(2.0)
    w_q = w_q / np.sqrt(np.pi)

    rho_fine = np.linspace(-0.75, 0.75, 121)
    uni_pop = np.array([_pop_univariate_slope(r, b0, b1, b2, z_q, w_q) for r in rho_fine])

    rho_grid = np.array([-0.7, -0.6, -0.5, -0.4, -0.3, -0.15, 0.0, 0.15, 0.3, 0.5, 0.7])
    rng = np.random.default_rng(seed)
    uni_pos, uni_neg, multi_pos = [], [], []
    zcrit = 1.959963984540054
    ones = np.ones(n)
    for r in rho_grid:
        sd2 = np.sqrt(1.0 - r ** 2)
        u_p = u_n = m_p = ok_u_cnt = ok_m_cnt = 0
        for _ in range(reps):
            x1 = rng.normal(size=n)
            x2 = r * x1 + sd2 * rng.normal(size=n)
            p = 1.0 / (1.0 + np.exp(-(b0 + b1 * x1 + b2 * x2)))
            y = rng.binomial(1, p)
            bu, seu, _, oku = _fit_logit(np.column_stack([ones, x1]), y)
            bm, sem, _, okm = _fit_logit(np.column_stack([ones, x1, x2]), y)
            if oku:
                ok_u_cnt += 1
                z = bu[1] / seu[1]
                if z > zcrit:
                    u_p += 1
                elif z < -zcrit:
                    u_n += 1
            if okm:
                ok_m_cnt += 1
                if bm[1] / sem[1] > zcrit:
                    m_p += 1
        uni_pos.append(100.0 * u_p / max(ok_u_cnt, 1))
        uni_neg.append(100.0 * u_n / max(ok_u_cnt, 1))
        multi_pos.append(100.0 * m_p / max(ok_m_cnt, 1))

    uni_pos = np.array(uni_pos)
    uni_neg = np.array(uni_neg)
    multi_pos = np.array(multi_pos)

    def _u_at(r_val):
        return _pop_univariate_slope(r_val, b0, b1, b2, z_q, w_q)

    idx_m7 = int(np.argmin(np.abs(rho_grid - (-0.7))))
    idx_m5 = int(np.argmin(np.abs(rho_grid - (-0.5))))
    idx_0 = int(np.argmin(np.abs(rho_grid - 0.0)))
    idx_p5 = int(np.argmin(np.abs(rho_grid - 0.5)))
    idx_p7 = int(np.argmin(np.abs(rho_grid - 0.7)))
    print(
        f"[S10-suppress] 真实多变量 beta1={b1:.2f}（beta2={b2:.2f}）；"
        f"总体单变量斜率：rho=-0.7 时 {_u_at(-0.7):.3f}，rho=-0.5 时 {_u_at(-0.5):.3f}，"
        f"rho=0 时 {_u_at(0.0):.3f}，rho=+0.5 时 {_u_at(0.5):.3f}，rho=+0.7 时 {_u_at(0.7):.3f}"
    )
    print(
        f"[S10-suppress] n={n}（{reps} 次模拟）正向检出率（P<0.05 且 beta1>0）："
        f"rho=-0.7 单变量 {uni_pos[idx_m7]:.1f}%（误判显著负效应 {uni_neg[idx_m7]:.1f}%）vs 多变量 {multi_pos[idx_m7]:.1f}%；"
        f"rho=-0.5 单变量 {uni_pos[idx_m5]:.1f}% vs 多变量 {multi_pos[idx_m5]:.1f}%；"
        f"rho=0 单变量 {uni_pos[idx_0]:.1f}% vs 多变量 {multi_pos[idx_0]:.1f}%；"
        f"rho=+0.5 单变量 {uni_pos[idx_p5]:.1f}% vs 多变量 {multi_pos[idx_p5]:.1f}%；"
        f"rho=+0.7 单变量 {uni_pos[idx_p7]:.1f}% vs 多变量 {multi_pos[idx_p7]:.1f}%"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.95))

    # 左图：总体单变量斜率 vs 真实多变量斜率
    ax = axes[0]
    ax.axvspan(-0.75, 0.0, color=sp.GRID, alpha=0.35, zorder=0)
    ax.axhline(b1, color=sp.FOCAL, ls="--", lw=1.2, label=f"真实多变量系数（{b1:.2f}）")
    ax.axhline(0.0, color=sp.INK2, ls=":", lw=0.9)
    ax.plot(rho_fine, uni_pop, color=sp.CONTRAST, lw=1.8, label="总体单变量系数")
    ax.scatter([-0.5, 0.0, 0.5], [_u_at(-0.5), _u_at(0.0), _u_at(0.5)],
               color=sp.CONTRAST, s=22, zorder=4)
    ax.annotate("完全遮蔽\n（0.00）", xy=(-0.5, 0.0), xytext=(-0.48, -0.34),
                fontsize=6.8, color=sp.CONTRAST, ha="center",
                arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.7))
    ax.annotate(f"正相关放大\n（{_u_at(0.5):.2f}）", xy=(0.5, _u_at(0.5)), xytext=(0.24, 1.15),
                fontsize=6.8, color=sp.CONTRAST, ha="center",
                arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.7))
    ax.text(-0.72, 1.33, "负相关区（遮蔽）", fontsize=6.8, color=sp.INK2, va="top")
    ax.text(0.72, -0.35, "正相关区（放大）", fontsize=6.8, color=sp.INK2, ha="right", va="bottom")
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylim(-0.42, 1.42)
    ax.set_xlabel(r"预测因子间相关系数 $\rho = \mathrm{corr}(X_1, X_2)$")
    ax.set_ylabel(r"$X_1$ 的对数比值比")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.87), fontsize=6.8,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.82)
    ax.set_title("单变量效应随相关性偏离多变量真值", loc="left")

    # 右图：中等样本量检出率
    ax = axes[1]
    ax.axvspan(-0.75, 0.0, color=sp.GRID, alpha=0.35, zorder=0)
    ax.plot(rho_grid, multi_pos, "-o", ms=3.2, color=sp.FOCAL, lw=1.5, label="多变量检验（正向显著）")
    ax.plot(rho_grid, uni_pos, "-s", ms=3.2, color=sp.CONTRAST, lw=1.5, label="单变量筛选（正向显著）")
    ax.plot(rho_grid, uni_neg, "--^", ms=3.0, color=sp.GREEN, lw=1.2, label="单变量误判为负向显著")
    ax.axhline(5.0, color=sp.INK2, ls=":", lw=0.8)
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylim(-3, 108)
    ax.set_xlabel(r"预测因子间相关系数 $\rho = \mathrm{corr}(X_1, X_2)$")
    ax.set_ylabel("达到 $P < 0.05$ 的比例（%）")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), fontsize=6.5)
    ax.set_title(f"样本量 n = {n} 时的显著检出率", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S10-suppress")


def fig_rare(seed=1002, reps=1000):
    """10.1.5 节：低频强预测因子（阳性率 2%，真实 OR = 11）在不同样本量下的分离与变异。"""
    rng = np.random.default_rng(seed)
    prev = 0.02
    b_true = float(np.log(11.0))
    b0, b_age = -2.95, 0.75
    ns = [200, 400, 800, 2000, 4000]

    zero_pct, sep_pct, stats_rows = [], [], []
    all_betas = []
    # 计算大样本总体事件率与单变量 OR 参考
    x_big = rng.binomial(1, prev, size=200000)
    age_big = rng.normal(size=200000)
    y_big = rng.binomial(1, 1.0 / (1.0 + np.exp(-(b0 + b_true * x_big + b_age * age_big))))
    ev_rate = y_big.mean()

    for n in ns:
        n_zero = 0
        n_sep = 0
        betas = []
        ones = np.ones(n)
        for _ in range(reps):
            x = rng.binomial(1, prev, size=n)
            age = rng.normal(size=n)
            y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(b0 + b_true * x + b_age * age))))
            nx = int(x.sum())
            if nx == 0:
                n_zero += 1
                continue
            yx = int(y[x == 1].sum())
            if yx == 0 or yx == nx:
                n_sep += 1
                continue
            b, _, _, ok = _fit_logit(np.column_stack([ones, age, x]), y)
            if not ok:
                n_sep += 1
            else:
                betas.append(float(b[2]))
        betas = np.array(betas)
        all_betas.append(betas)
        zero_pct.append(100.0 * n_zero / reps)
        sep_pct.append(100.0 * n_sep / reps)
        stats_rows.append((
            n, 100.0 * n_zero / reps, 100.0 * n_sep / reps,
            100.0 * (n_zero + n_sep) / reps,
            np.median(betas), np.quantile(betas, 0.25), np.quantile(betas, 0.75),
            np.quantile(betas, 0.10), np.quantile(betas, 0.90),
        ))

    print(f"[S10-rare] 模拟设定：阳性率 {prev:.0%}，真实多变量 beta={b_true:.2f}（OR=11），总体事件率 {ev_rate:.1%}，每档 {reps} 次模拟")
    for row in stats_rows:
        n, zp, sp_, fp, med, q25, q75, q10, q90 = row
        print(
            f"[S10-rare] n={n:4d}（期望阳性 {n*prev:4.0f} 例）：无阳性 {zp:.1f}%，完全分离 {sp_:.1f}%，合计失效 {fp:.1f}%；"
            f"收敛解中位 beta={med:.2f}（IQR {q25:.2f}-{q75:.2f}，P10-P90 {q10:.2f}-{q90:.2f}，"
            f"对应 OR {np.exp(q10):.1f}-{np.exp(q90):.1f}）"
        )

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
    x_pos = np.arange(len(ns))
    x_labels = [f"{n}\n({int(round(n*prev))})" for n in ns]

    # 左图：失效率堆叠柱图
    ax = axes[0]
    ax.bar(x_pos, sep_pct, width=0.56, color=sp.CONTRAST, label="完全分离（无有限 MLE）")
    ax.bar(x_pos, zero_pct, bottom=sep_pct, width=0.56, color=sp.INK2, label="样本中无阳性病例")
    for i, (zp, sp_) in enumerate(zip(zero_pct, sep_pct)):
        tot = zp + sp_
        ax.text(i, tot + 0.8, f"{tot:.1f}%", ha="center", va="bottom", fontsize=7, color=sp.INK)
    ax.set_xticks(x_pos, x_labels)
    ax.set_ylim(0, max(zero_pct[0] + sep_pct[0], 25) * 1.24)
    ax.set_xlabel("开发样本量（括号内为期望阳性例数）")
    ax.set_ylabel("无法获得有限估计的比例（%）")
    ax.legend(loc="upper right", fontsize=6.6)
    ax.grid(axis="x", visible=False)
    ax.set_title("小样本下的估计失效比例", loc="left")

    # 右图：可收敛样本的系数分位数区间（P10-P90 细线 + IQR 粗线 + 中位点）
    ax = axes[1]
    ax.axhline(b_true, color=sp.INK2, ls="--", lw=1.0)
    ax.annotate(f"真实系数 {b_true:.2f}（OR = 11）",
                xy=(3.5, b_true), xytext=(3.15, 1.25),
                ha="center", va="center", fontsize=6.7, color=sp.INK2,
                arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.7))
    for i, row in enumerate(stats_rows):
        _, _, _, _, med, q25, q75, q10, q90 = row
        ax.plot([i, i], [q10, q90], color=sp.FOCAL, lw=1.1, zorder=2)
        ax.plot([i, i], [q25, q75], color=sp.FOCAL, lw=4.2, solid_capstyle="butt", zorder=3)
        ax.scatter([i], [med], color="white", edgecolor=sp.FOCAL, lw=1.2, s=24, zorder=4)
    # 图例占位
    ax.plot([], [], color=sp.FOCAL, lw=4.2, label="四分位距（P25-P75）")
    ax.plot([], [], color=sp.FOCAL, lw=1.1, label="P10-P90 范围")
    ax.scatter([], [], color="white", edgecolor=sp.FOCAL, lw=1.2, s=22, label="中位数")
    ax.set_xticks(x_pos, [str(n) for n in ns])
    ax.set_xlim(-0.5, len(ns) - 0.5)
    ax.set_ylim(0.8, 4.45)
    ax.set_xlabel("开发样本量")
    ax.set_ylabel("收敛样本的对数比值比估计")
    ax.legend(loc="upper right", fontsize=6.5)
    ax.grid(axis="x", visible=False)
    ax.set_title("可收敛样本中的系数估计离散度", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S10-rare")


def _plot_comorbi(rows, b_sum, se_sum, lr_sum, lr_full, chi2_4, p_4, n_tot, n_ev):
    """绘制 5 种合并症患病率与等权重偏离森林图。"""
    df_plot = pd.DataFrame(rows).sort_values("prev", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.85), sharey=True, gridspec_kw={"width_ratios": [1, 1.35]})

    # 左图：患病率条形图（低患病率 < 5% 用对比色高亮）
    ax = axes[0]
    bar_cols = [sp.CONTRAST if p < 5.0 else sp.FOCAL for p in df_plot["prev"]]
    ax.barh(y_pos, df_plot["prev"], height=0.56, color=bar_cols)
    max_prev = float(df_plot["prev"].max())
    for i, r in df_plot.iterrows():
        ax.text(r["prev"] + max_prev * 0.03, i, f"{r['prev']:.1f}%（约 {r['eff_n']:.0f} 例）",
                va="center", ha="left", fontsize=6.8, color=sp.INK)
    ax.set_yticks(y_pos, df_plot["label"])
    ax.set_xlim(0, max_prev * 1.55)
    ax.set_xlabel("患病率（%）")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"各合并症患病率（n = {n_tot}）", loc="left")

    # 右图：相对等权重总分共同斜率的偏离及 95% CI
    ax = axes[1]
    ax.axvline(0.0, color=sp.INK2, ls="--", lw=0.9)
    for i, r in df_plot.iterrows():
        colr = sp.CONTRAST if r["prev"] < 5.0 else sp.FOCAL
        ax.errorbar(r["dev"], i, xerr=1.96 * r["se"], fmt="o", ms=4.2, color=colr,
                    ecolor=colr, elinewidth=1.2, capsize=2.5, zorder=3)
    lo_min = float((df_plot["dev"] - 1.96 * df_plot["se"]).min())
    hi_max = float((df_plot["dev"] + 1.96 * df_plot["se"]).max())
    span = hi_max - lo_min
    x_left = min(lo_min - 0.08 * span, -1.5)
    x_right = hi_max + 0.40 * span
    for i, r in df_plot.iterrows():
        sign = "+" if r["dev"] >= 0 else ""
        ax.text(hi_max + 0.05 * span, i, f"{sign}{r['dev']:.2f} (P = {r['p']:.2f})",
                va="center", ha="left", fontsize=6.6, color=sp.INK2)
    ax.set_xlim(x_left, x_right)
    ax.set_xlabel(f"相对总分共同斜率（{b_sum:.2f}）的偏离与 95% CI")
    ax.grid(axis="y", visible=False)
    ax.set_title(rf"等权重偏离检验（整体 $\chi^2$ = {chi2_4:.1f}，df = 4，P = {p_4:.2f}）", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S10-comorbi")


def fig_comorbi():
    """10.2.2 节：食管癌手术数据（EsoSurgery.csv）5 种合并症患病率与等权重假定偏离检验。"""
    try:
        d = pd.read_csv(DATA_ESO)
    except (FileNotFoundError, PermissionError, OSError) as exc:
        print(f"[S10-comorbi] 跳过：无法读取 {DATA_ESO}（{exc}；需由本机在 2_模型开发 目录下运行）")
        return

    print(f"[S10-comorbi] 列名：{list(d.columns)}")
    # 按 10-restrict-cand-pred.qmd 核对列名（兼容大小写差异）
    col_map = {c.lower(): c for c in d.columns}
    req_specs = [
        ("d30", "D30"), ("comorbi", "COMORBI"),
        ("cpd", "CPD"), ("cardio", "Cardio"), ("diabetes", "Diabetes"),
        ("liver", "Liver"), ("renal", "Renal"),
    ]
    resolved = {}
    for key, expected in req_specs:
        if expected in d.columns:
            resolved[key] = expected
        elif key in col_map:
            resolved[key] = col_map[key]
        else:
            raise KeyError(f"EsoSurgery.csv 缺少列 {expected}（现有列：{list(d.columns)}）")

    comps = [
        ("cpd", "慢性肺部疾病"),
        ("cardio", "心血管疾病"),
        ("diabetes", "糖尿病"),
        ("liver", "肝病"),
        ("renal", "肾病"),
    ]
    use_cols = [resolved["d30"], resolved["comorbi"]] + [resolved[k] for k, _ in comps]
    sub = d[use_cols].dropna().astype(float)
    y = sub[resolved["d30"]]
    s_col = sub[resolved["comorbi"]]
    comp_cols = [resolved[k] for k, _ in comps]
    sum_match = bool(np.allclose(s_col.values, sub[comp_cols].sum(axis=1).values, atol=1e-4))

    fit1 = sm.Logit(y, sm.add_constant(s_col, has_constant="add")).fit(disp=0)
    fit_full = sm.Logit(y, sm.add_constant(sub[comp_cols], has_constant="add")).fit(disp=0)
    lr_sum = float(2.0 * (fit1.llf - fit1.llnull))
    lr_full = float(2.0 * (fit_full.llf - fit_full.llnull))
    chi2_4 = max(0.0, lr_full - lr_sum)
    p_4 = float(chi2.sf(chi2_4, 4))
    b_sum = float(fit1.params.iloc[1])
    se_sum = float(fit1.bse.iloc[1])

    print(
        f"[S10-comorbi] n={len(sub)}，30 天死亡 {int(y.sum())}（{y.mean():.1%}）；"
        f"COMORBI 与 5 项之和一致={sum_match}；总分斜率 {b_sum:.2f} (±{se_sum:.2f})，"
        f"总分 LR={lr_sum:.1f}，5 项全模型 LR={lr_full:.1f}，整体偏离检验 chi2={chi2_4:.1f}（df=4，P={p_4:.2f}）"
    )
    rows = []
    for k, label in comps:
        col = resolved[k]
        prev = float(100.0 * sub[col].mean())
        eff_n = float(sub[col].sum())
        Xi = sm.add_constant(sub[[resolved["comorbi"], col]], has_constant="add")
        fiti = sm.Logit(y, Xi).fit(disp=0)
        dev = float(fiti.params.iloc[2])
        se = float(fiti.bse.iloc[2])
        lr_i = float(2.0 * (fiti.llf - fiti.llnull))
        p_lrt = float(chi2.sf(max(0.0, lr_i - lr_sum), 1))
        p_wald = float(fiti.pvalues.iloc[2])
        rows.append({"key": k, "label": label, "prev": prev, "eff_n": eff_n, "dev": dev, "se": se, "p": p_wald})
        print(
            f"[S10-comorbi] {label}({col}): 患病率 {prev:.1f}%（有效例数 {eff_n:.1f}），"
            f"偏离系数 {dev:+.2f} (±{se:.2f})，95% CI [{dev-1.96*se:+.2f}, {dev+1.96*se:+.2f}]，"
            f"Wald P={p_wald:.2f}（LRT P={p_lrt:.2f}）"
        )

    _plot_comorbi(rows, b_sum, se_sum, lr_sum, lr_full, chi2_4, p_4, len(sub), int(y.sum()))


def fig_pca(seed=1004, n_train=250, n_test=15000, reps=300):
    """10.2.4 节：无监督主成分降维在小样本下的表现（信号与高方差方向一致 vs 正交）。"""
    rng = np.random.default_rng(seed)
    r_within = 0.72

    def gen_X(n):
        F = rng.normal(size=(n, 3))
        E = rng.normal(size=(n, 12))
        X = np.empty((n, 12))
        for g in range(3):
            X[:, 4 * g:4 * g + 4] = np.sqrt(r_within) * F[:, g:g + 1] + np.sqrt(1.0 - r_within) * E[:, 4 * g:4 * g + 4]
        return X

    Xte = gen_X(n_test)
    pca_pop = PCA().fit((Xte - Xte.mean(0)) / Xte.std(0))
    var_pct = 100.0 * pca_pop.explained_variance_ratio_
    top3_pct = float(var_pct[:3].sum())

    # 两种真实信号结构，标准化为完全相同的线性预测子标准差（1.20）与真实 c 统计量
    w_align = np.repeat([0.65, 0.55, 0.45], 4) / 4.0
    w_align = w_align / np.std(Xte @ w_align) * 1.20
    w_orth = np.array([1, -1, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0], dtype=float)
    w_orth = w_orth / np.std(Xte @ w_orth) * 1.20

    b0 = -1.75
    ones_tr = np.ones(n_train)
    ones_te = np.ones(n_test)
    results = {}
    for key, w in (("align", w_align), ("orth", w_orth)):
        p_te = 1.0 / (1.0 + np.exp(-(b0 + Xte @ w)))
        yte = rng.binomial(1, p_te)
        c_oracle = float(roc_auc_score(yte, p_te))
        c_full, c_pcr, sl_full, sl_pcr = [], [], [], []
        for _ in range(reps):
            Xtr = gen_X(n_train)
            ytr = rng.binomial(1, 1.0 / (1.0 + np.exp(-(b0 + Xtr @ w))))
            bf, _, _, okf = _fit_logit(np.column_stack([ones_tr, Xtr]), ytr)
            mu = Xtr.mean(0)
            sd = np.maximum(Xtr.std(0), 1e-8)
            Ztr_std = (Xtr - mu) / sd
            Zte_std = (Xte - mu) / sd
            pca = PCA(n_components=3).fit(Ztr_std)
            P_tr = pca.transform(Ztr_std)
            P_te = pca.transform(Zte_std)
            bp, _, _, okp = _fit_logit(np.column_stack([ones_tr, P_tr]), ytr)
            if okf and okp:
                lpf = bf[0] + Xte @ bf[1:]
                lpp = bp[0] + P_te @ bp[1:]
                c_full.append(roc_auc_score(yte, lpf))
                c_pcr.append(roc_auc_score(yte, lpp))
                sf, _, _, ok1 = _fit_logit(np.column_stack([ones_te, lpf]), yte)
                sp_, _, _, ok2 = _fit_logit(np.column_stack([ones_te, lpp]), yte)
                if ok1:
                    sl_full.append(sf[1])
                if ok2:
                    sl_pcr.append(sp_[1])
        results[key] = {
            "rate": float(yte.mean()),
            "oracle": c_oracle,
            "c_full": np.array(c_full),
            "c_pcr": np.array(c_pcr),
            "sl_full": np.array(sl_full),
            "sl_pcr": np.array(sl_pcr),
        }

    print(f"[S10-pca] 12 个预测因子（3 簇×4 变量，簇内 r={r_within:.2f}）：前 3 主成分累计解释 {top3_pct:.1f}% 方差（PC1-3 分别 {var_pct[0]:.1f}%/{var_pct[1]:.1f}%/{var_pct[2]:.1f}%）")
    for key, lab in (("align", "信号沿高方差主成分"), ("orth", "信号在低方差簇内差值")):
        r = results[key]
        sl_f_med = float(np.median(r["sl_full"]))
        sl_p_med = float(np.median(r["sl_pcr"]))
        sl_f_med = 0.0 if abs(sl_f_med) < 0.005 else sl_f_med
        sl_p_med = 0.0 if abs(sl_p_med) < 0.005 else sl_p_med
        print(
            f"[S10-pca] {lab}（n={n_train}，事件率 {r['rate']:.1%}，真实上限 c={r['oracle']:.3f}）："
            f"12 变量全模型 c={np.median(r['c_full']):.3f}（IQR {np.quantile(r['c_full'],.25):.3f}-{np.quantile(r['c_full'],.75):.3f}，校准斜率 {sl_f_med:.2f}）；"
            f"前 3 主成分回归 c={np.median(r['c_pcr']):.3f}（IQR {np.quantile(r['c_pcr'],.25):.3f}-{np.quantile(r['c_pcr'],.75):.3f}，校准斜率 {sl_p_med:.2f}）"
        )

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.95), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # 左图：12 个主成分解释的 X 方差比例
    ax = axes[0]
    pcs = np.arange(1, 13)
    cols = [sp.FOCAL] * 3 + [sp.LIGHT] * 9
    ax.bar(pcs, var_pct, width=0.66, color=cols)
    ax.axvline(3.5, color=sp.INK2, ls="--", lw=0.9)
    ax.annotate(f"前 3 个主成分\n累计解释 {top3_pct:.1f}%",
                xy=(3.2, var_pct[2] * 0.92), xytext=(4.5, var_pct[0] * 0.90),
                ha="left", va="center", fontsize=6.8, color=sp.FOCAL,
                arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.8))
    ax.text(8.0, 12.5, "仅依赖自变量 X 的方差\n完全不看结局 Y", ha="center", va="center",
            fontsize=6.8, color=sp.INK2, bbox=dict(fc="white", ec=sp.GRID, lw=0.7, pad=3))
    ax.set_xticks(pcs)
    ax.set_ylim(0, var_pct[0] + 5.5)
    ax.set_xlabel("主成分序号")
    ax.set_ylabel("解释的自变量方差比例（%）")
    ax.grid(axis="x", visible=False)
    ax.set_title("无监督主成分分解（12 个相关预测因子）", loc="left")

    # 右图：样本外 c 统计量对比
    ax = axes[1]
    oracle_mean = 0.5 * (results["align"]["oracle"] + results["orth"]["oracle"])
    ax.axhline(oracle_mean, color=sp.INK2, ls="--", lw=0.9)
    ax.text(1.48, oracle_mean + 0.008, f"真实模型上限 {oracle_mean:.3f}", ha="right", va="bottom",
            fontsize=6.6, color=sp.INK2)
    ax.axhline(0.5, color=sp.GRID, ls=":", lw=0.9)

    centers = [0.0, 1.0]
    offs = (-0.20, 0.20)
    for gi, key in enumerate(("align", "orth")):
        r = results[key]
        for (arr, sl_arr, colr, lab, off) in (
            (r["c_full"], r["sl_full"], sp.CONTRAST, "12 变量全模型（12 df）", offs[0]),
            (r["c_pcr"], r["sl_pcr"], sp.FOCAL, "前 3 主成分回归（3 df）", offs[1]),
        ):
            med = float(np.median(arr))
            q25, q75 = float(np.quantile(arr, 0.25)), float(np.quantile(arr, 0.75))
            q10, q90 = float(np.quantile(arr, 0.10)), float(np.quantile(arr, 0.90))
            xp = centers[gi] + off
            ax.plot([xp, xp], [q10, q90], color=colr, lw=1.1, zorder=2)
            ax.plot([xp, xp], [q25, q75], color=colr, lw=4.5, solid_capstyle="butt", zorder=3,
                    label=lab if gi == 0 else None)
            ax.scatter([xp], [med], color="white", edgecolor=colr, lw=1.2, s=24, zorder=4)
            sl_med = float(np.median(sl_arr))
            sl_med = 0.0 if abs(sl_med) < 0.005 else sl_med
            if key == "orth" and off > 0:
                ax.text(xp, q90 + 0.015, f"{med:.3f}\n斜率 {sl_med:.2f}", ha="center", va="bottom",
                        fontsize=6.3, color=colr)
            else:
                ax.text(xp, q10 - 0.018, f"{med:.3f}\n斜率 {sl_med:.2f}", ha="center", va="top",
                        fontsize=6.3, color=colr)

    ax.set_xticks(centers, ["信号在主成分方向\n（簇共同潜因子）", "信号在低方差方向\n（簇内变量之差）"])
    ax.set_xlim(-0.52, 1.52)
    ax.set_ylim(0.45, 0.855)
    ax.set_ylabel("独立测试集 c 统计量")
    ax.legend(loc="lower left", fontsize=6.5)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"小样本（n = {n_train}，约 50 例事件）样本外区分度", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S10-pca")


def fig_pool(seed=1005, n0=200, n1=200, reps=500):
    """10.3.2 节：合并辅助亚组共享主效应 vs 目标亚组独立建模的偏倚-方差权衡及交互检验效能。"""
    rng = np.random.default_rng(seed)
    b0_int, b1_int = -2.10, -0.85
    b0_vec = np.array([0.55, 0.50, 0.45, 0.40, 0.35, 0.30])
    u_diff = np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0])  # 6 个预测因子中有 2 个存在亚组斜率差异
    deltas = np.array([0.0, 0.15, 0.30, 0.40, 0.50, 0.60, 0.75, 0.90, 1.05])

    X_test = rng.normal(size=(20000, 6))
    p_true = 1.0 / (1.0 + np.exp(-(b0_int + X_test @ b0_vec)))
    y_test = rng.binomial(1, p_true)
    brier_oracle = float(np.mean(p_true * (1.0 - p_true)))
    rate0_pop = float(p_true.mean())
    X_te_s = np.column_stack([np.ones(len(X_test)), X_test])
    X_te_p = np.column_stack([np.ones(len(X_test)), np.zeros(len(X_test)), X_test])
    ones_te = np.ones(len(y_test))

    # 辅助亚组基线事件率参考（delta=0 时）
    rate1_pop = float(np.mean(1.0 / (1.0 + np.exp(-(b1_int + X_test @ b0_vec)))))

    ones0 = np.ones(n0)
    ones_all = np.ones(n0 + n1)
    G_all = np.concatenate([np.zeros(n0), np.ones(n1)])

    bs_split_m, bs_pool_m, power_pct = [], [], []
    slope_split_m, slope_pool_m = [], []
    for delta in deltas:
        b1_vec = b0_vec + delta * u_diff
        bs_s, bs_p, pw = [], [], []
        sl_s, sl_p = [], []
        for rep_i in range(reps):
            X0 = rng.normal(size=(n0, 6))
            y0 = rng.binomial(1, 1.0 / (1.0 + np.exp(-(b0_int + X0 @ b0_vec))))
            X1 = rng.normal(size=(n1, 6))
            y1 = rng.binomial(1, 1.0 / (1.0 + np.exp(-(b1_int + X1 @ b1_vec))))
            b_s, _, _, ok_s = _fit_logit(np.column_stack([ones0, X0]), y0)
            Xall = np.vstack([X0, X1])
            yall = np.concatenate([y0, y1])
            Xp = np.column_stack([ones_all, G_all, Xall])
            b_p, _, ll_p, ok_p = _fit_logit(Xp, yall)
            _, _, ll_int, ok_int = _fit_logit(np.column_stack([Xp, G_all[:, None] * Xall]), yall)
            if ok_s and ok_p and ok_int:
                lp_s = X_te_s @ b_s
                lp_p = X_te_p @ b_p
                ps = 1.0 / (1.0 + np.exp(-lp_s))
                pp = 1.0 / (1.0 + np.exp(-lp_p))
                # 精确条件期望 Brier 分数 E[(Y - p_hat)^2 | X]，消除测试集结局抽样噪声
                bs_s.append(float(np.mean(p_true * (1.0 - p_true) + (p_true - ps) ** 2)))
                bs_p.append(float(np.mean(p_true * (1.0 - p_true) + (p_true - pp) ** 2)))
                pw.append(chi2.sf(max(0.0, 2.0 * (ll_int - ll_p)), 6) < 0.05)
                if delta in (0.0, 0.50, 0.90) and rep_i < 200:
                    s1, _, _, ok1 = _fit_logit(np.column_stack([ones_te, lp_s]), y_test)
                    s2, _, _, ok2 = _fit_logit(np.column_stack([ones_te, lp_p]), y_test)
                    if ok1:
                        sl_s.append(s1[1])
                    if ok2:
                        sl_p.append(s2[1])
        bs_split_m.append(float(np.mean(bs_s)))
        bs_pool_m.append(float(np.mean(bs_p)))
        power_pct.append(float(100.0 * np.mean(pw)))
        slope_split_m.append(float(np.median(sl_s)) if sl_s else np.nan)
        slope_pool_m.append(float(np.median(sl_p)) if sl_p else np.nan)

    bs_split_m = np.array(bs_split_m)
    bs_pool_m = np.array(bs_pool_m)
    power_pct = np.array(power_pct)

    # 线性插值求两曲线交点 delta* 与交点处检验效能
    diff = bs_pool_m - bs_split_m
    cross_idx = int(np.where(diff >= 0)[0][0])
    d0, d1 = deltas[cross_idx - 1], deltas[cross_idx]
    f0, f1 = diff[cross_idx - 1], diff[cross_idx]
    delta_star = float(d0 + (0.0 - f0) * (d1 - d0) / (f1 - f0))
    brier_star = float(np.interp(delta_star, deltas, bs_pool_m))
    power_star = float(np.interp(delta_star, deltas, power_pct))

    print(
        f"[S10-pool] 目标亚组 n0={n0}（事件率 {rate0_pop:.1%}），辅助亚组 n1={n1}（事件率 {rate1_pop:.1%}），"
        f"6 个预测因子中 2 个斜率相差 +-delta；真实模型 Brier={brier_oracle:.4f}；"
        f"临界交点 delta*={delta_star:.2f}（OR 比 {np.exp(delta_star):.2f}），交点处整体交互检验效能={power_star:.1f}%"
    )
    for i, d in enumerate(deltas):
        extra = ""
        if np.isfinite(slope_split_m[i]):
            extra = f"，校准斜率 拆分 {slope_split_m[i]:.2f} vs 合并 {slope_pool_m[i]:.2f}"
        print(
            f"[S10-pool] delta={d:.2f}: 拆分 Brier={bs_split_m[i]:.4f}，合并 Brier={bs_pool_m[i]:.4f}，"
            f"交互检验效能={power_pct[i]:.1f}%{extra}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.9))

    # 左图：目标亚组测试集 Brier 分数
    ax = axes[0]
    ax.axvspan(0.0, delta_star, color=sp.FOCAL, alpha=0.07, zorder=0)
    ax.plot(deltas, bs_split_m, "-s", ms=3.2, color=sp.CONTRAST, lw=1.5, label=f"仅目标亚组独立建模（n = {n0}）")
    ax.plot(deltas, bs_pool_m, "-o", ms=3.4, color=sp.FOCAL, lw=1.7, label=f"合并两亚组共享主效应（n = {n0+n1}）")
    ax.axhline(brier_oracle, color=sp.INK2, ls=":", lw=0.9)
    ax.text(1.03, brier_oracle + 0.0003, f"真实模型下界 {brier_oracle:.3f}", ha="right", va="bottom",
            fontsize=6.5, color=sp.INK2)
    ax.axvline(delta_star, color=sp.INK2, ls="--", lw=0.9)
    ax.scatter([delta_star], [brier_star], color=sp.INK, s=24, zorder=5)
    ax.text(delta_star * 0.48, 0.1232, "合并建模占优\n（方差下降 > 偏倚）", ha="center", va="top",
            fontsize=6.6, color=sp.FOCAL)
    ax.text(0.5 * (delta_star + 1.05), 0.1232, "独立建模占优", ha="center", va="top",
            fontsize=6.6, color=sp.CONTRAST)
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.1095, 0.1245)
    ax.set_xlabel(r"两亚组真实斜率差异幅度 $|\Delta\beta|$")
    ax.set_ylabel("目标亚组测试集 Brier 分数（越低越好）")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.11), fontsize=6.4,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.88)
    ax.set_title("合并借力与独立建模的样本外误差", loc="left")

    # 右图：整体 6 df 交互检验效能
    ax = axes[1]
    ax.axvspan(0.0, delta_star, color=sp.FOCAL, alpha=0.07, zorder=0)
    ax.plot(deltas, power_pct, "-o", ms=3.4, color=sp.GREEN, lw=1.7)
    ax.axvline(delta_star, color=sp.INK2, ls="--", lw=0.9)
    ax.axhline(80.0, color=sp.INK2, ls=":", lw=0.9)
    ax.text(0.04, 82.0, "80% 检验效能参考线", fontsize=6.5, color=sp.INK2, va="bottom")
    ax.scatter([delta_star], [power_star], color=sp.INK, s=24, zorder=5)
    ax.annotate(rf"临界点 $|\Delta\beta|$ = {delta_star:.2f}" + f"\n检出率仅 {power_star:.0f}%",
                xy=(delta_star, power_star), xytext=(delta_star + 0.12, power_star - 24),
                fontsize=6.7, color=sp.INK,
                arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.8))
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0, 105)
    ax.set_xlabel(r"两亚组真实斜率差异幅度 $|\Delta\beta|$")
    ax.set_ylabel("整体交互检验检出率（P < 0.05，%）")
    ax.set_title("小样本中交互整体检验（6 df）的效能", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S10-pool")


if __name__ == "__main__":
    fig_suppress()
    fig_rare()
    fig_comorbi()
    fig_pca()
    fig_pool()
