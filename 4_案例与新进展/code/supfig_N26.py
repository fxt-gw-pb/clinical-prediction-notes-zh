"""N26 第 26 章《模型稳定性与个体预测的不确定性》统计图脚本。
运行方式（在 work/ 下）：python3 supfig_N26.py
输出目录由环境变量 SUPFIG_OUT 指定（默认 figures/sup），同时保存 PDF 与 PNG。
运行时打印图中全部关键数字，正文与图注以打印结果为准。

N26-pred-instab   小样本（N=300）与大样本（N=5000）的预测不稳定图并排对照
N26-indiv-dist    同一名患者在 200 个自助模型下的风险分布与决策阈值翻转
N26-calib-instab  小样本（N=300）与大样本（N=5000）的校准不稳定图并排对照
N26-mape-ss       平均 MAPE 与个体 95% 稳定区间宽度随开发样本量及建模方法的变化
N26-conformal-cov 标准分裂共形与分组 Mondrian 共形的总体/亚组覆盖率，及分布漂移下的覆盖退化
"""
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from statsmodels.nonparametric.smoothers_lowess import lowess

# 优先兼容卷目录 scripts/ 与绝对路径
for cand in [
    Path("scripts"),
    (Path(__file__).resolve().parents[1] / "scripts"),
]:
    if (cand / "sci_palette.py").is_file():
        sys.path.insert(0, str(cand))
        break
import sci_palette as sp  # noqa: E402

sp.apply(font_size=8)
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 公共数据生成过程（图 1–3 共用：8 个预测因子，事件率约 12%，总体 c ≈ 0.80）
# ---------------------------------------------------------------------------
TRUE_INTERCEPT = -2.40
TRUE_BETA = np.array([0.75, 0.55, 0.45, -0.40, 0.35, -0.30, 0.25, 0.20])


def gen_clinical_data(rng, n):
    """生成 8 个标准正态预测因子（轻度相关）与二分类临床结局。"""
    p = len(TRUE_BETA)
    # 轻度等相关结构 (rho = 0.15)
    rho = 0.15
    cov = np.full((p, p), rho)
    np.fill_diagonal(cov, 1.0)
    L = np.linalg.cholesky(cov)
    X = rng.standard_normal((n, p)) @ L.T
    lp = TRUE_INTERCEPT + X @ TRUE_BETA
    prob = expit(lp)
    y = rng.binomial(1, prob)
    return X, y, prob


def fit_unpenalized_logit(X, y):
    """拟合无惩罚 logistic 回归（轻微正则 C=1e6 仅防极小自助样本完全分离）。"""
    clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    clf.fit(X, y)
    return clf


def run_bootstrap_stability(X, y, B=200, seed=2601, X_extra=None):
    """执行 Riley & Collins (2023) 自助法稳定性评估流程。"""
    rng = np.random.default_rng(seed)
    n = len(y)
    orig_mod = fit_unpenalized_logit(X, y)
    p_orig = orig_mod.predict_proba(X)[:, 1]
    c_app = float(roc_auc_score(y, p_orig))

    p_boot = np.empty((n, B), dtype=float)
    c_boot_in = np.empty(B, dtype=float)
    c_boot_orig = np.empty(B, dtype=float)
    p_extra_orig = orig_mod.predict_proba(X_extra)[:, 1] if X_extra is not None else None
    p_extra_boot = np.empty((len(X_extra), B), dtype=float) if X_extra is not None else None

    for b in range(B):
        # 确保自助样本包含两类结局
        for _ in range(20):
            idx = rng.integers(0, n, size=n)
            yb = y[idx]
            if yb.sum() >= 3 and (n - yb.sum()) >= 3:
                break
        Xb = X[idx]
        mb = fit_unpenalized_logit(Xb, yb)
        pb_in = mb.predict_proba(Xb)[:, 1]
        pb_orig = mb.predict_proba(X)[:, 1]
        p_boot[:, b] = pb_orig
        c_boot_in[b] = roc_auc_score(yb, pb_in)
        c_boot_orig[b] = roc_auc_score(y, pb_orig)
        if X_extra is not None:
            p_extra_boot[:, b] = mb.predict_proba(X_extra)[:, 1]

    optimism_c = float(np.mean(c_boot_in - c_boot_orig))
    c_corr = c_app - optimism_c
    mape_i = np.mean(np.abs(p_boot - p_orig[:, None]), axis=1)
    mape_avg = float(np.mean(mape_i))
    mape_max = float(np.max(mape_i))
    q_lo = np.percentile(p_boot, 2.5, axis=1)
    q_hi = np.percentile(p_boot, 97.5, axis=1)

    return {
        "p_orig": p_orig,
        "p_boot": p_boot,
        "y": y,
        "c_app": c_app,
        "c_corr": c_corr,
        "c_boot_orig": c_boot_orig,
        "mape_i": mape_i,
        "mape_avg": mape_avg,
        "mape_max": mape_max,
        "q_lo": q_lo,
        "q_hi": q_hi,
        "p_extra_orig": p_extra_orig,
        "p_extra_boot": p_extra_boot,
    }


def smooth_bounds(x, y_lo, y_hi, frac=0.45):
    """用 loess 平滑 2.5% 与 97.5% 稳定区间边界，按 x 排序返回。"""
    order = np.argsort(x)
    xs = x[order]
    delta = 0.005 * (xs[-1] - xs[0]) if len(xs) > 600 else 0.0
    lo_s = np.clip(lowess(y_lo[order], xs, frac=frac, delta=delta, return_sorted=False), 0.0, 1.0)
    hi_s = np.clip(lowess(y_hi[order], xs, frac=frac, delta=delta, return_sorted=False), 0.0, 1.0)
    return xs, lo_s, hi_s


def build_index_patients():
    """构造 3 名代表性个体（真实风险精确为 0.10、0.25、0.50），仅沿第一主方向缩放。"""
    direction = TRUE_BETA / np.linalg.norm(TRUE_BETA)
    denom = float(direction @ TRUE_BETA)
    targets = [0.10, 0.25, 0.50]
    rows = []
    for pt in targets:
        scale = (float(logit(pt)) - TRUE_INTERCEPT) / denom
        rows.append(scale * direction)
    return np.vstack(rows), np.array(targets)


def fig_1_2_3():
    """同时计算小样本（N=300）与大样本（N=5000）的 200 次自助结果，生成图 1、图 2 与图 3。"""
    rng_s = np.random.default_rng(202601)
    X_s, y_s, _ = gen_clinical_data(rng_s, 300)
    rng_l = np.random.default_rng(202602)
    X_l, y_l, _ = gen_clinical_data(rng_l, 5000)

    X_idx, p_idx_true = build_index_patients()

    res_s = run_bootstrap_stability(X_s, y_s, B=200, seed=2611, X_extra=X_idx)
    res_l = run_bootstrap_stability(X_l, y_l, B=200, seed=2612, X_extra=X_idx)

    # ---- 图 1：小样本 vs 大样本预测不稳定图 ----
    # 找出原估计风险接近 0.30 的个体以报告具体稳定区间
    i_s30 = int(np.argmin(np.abs(res_s["p_orig"] - 0.30)))
    i_l30 = int(np.argmin(np.abs(res_l["p_orig"] - 0.30)))

    print(
        f"[N26-pred-instab] 小样本 N=300（事件 {int(y_s.sum())} 例，EPP={y_s.sum()/8:.1f}）："
        f"表观 c={res_s['c_app']:.3f}，校正 c={res_s['c_corr']:.3f}，"
        f"平均 MAPE={res_s['mape_avg']:.4f}，最大 MAPE={res_s['mape_max']:.3f}；"
        f"原风险 {res_s['p_orig'][i_s30]:.2f} 个体的 95% 稳定区间为 "
        f"[{res_s['q_lo'][i_s30]:.2f}, {res_s['q_hi'][i_s30]:.2f}]"
    )
    print(
        f"[N26-pred-instab] 大样本 N=5000（事件 {int(y_l.sum())} 例，EPP={y_l.sum()/8:.1f}）："
        f"表观 c={res_l['c_app']:.3f}，校正 c={res_l['c_corr']:.3f}，"
        f"平均 MAPE={res_l['mape_avg']:.4f}，最大 MAPE={res_l['mape_max']:.3f}；"
        f"原风险 {res_l['p_orig'][i_l30]:.2f} 个体的 95% 稳定区间为 "
        f"[{res_l['q_lo'][i_l30]:.2f}, {res_l['q_hi'][i_l30]:.2f}]"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.35), sharey=True)
    rng_vis = np.random.default_rng(77)

    panels = [
        (axes[0], res_s, f"A. 小样本（$N=300$，事件 {int(y_s.sum())} 例，EPP = {y_s.sum()/8:.1f}）", True),
        (axes[1], res_l, f"B. 大样本（$N=5000$，事件 {int(y_l.sum())} 例，EPP = {y_l.sum()/8:.1f}）", False),
    ]
    for ax, res, title, is_small in panels:
        n_obs = len(res["p_orig"])
        # 散点子抽样防止 PDF 过大（统计量均基于全样本）
        sub_i = np.arange(n_obs) if n_obs <= 300 else rng_vis.choice(n_obs, size=300, replace=False)
        sub_b = rng_vis.choice(res["p_boot"].shape[1], size=60, replace=False)
        xx = np.repeat(res["p_orig"][sub_i], len(sub_b))
        yy = res["p_boot"][sub_i][:, sub_b].ravel()

        ax.scatter(xx, yy, s=2.2, color=sp.CONTEXT, alpha=0.18, edgecolors="none", rasterized=True, zorder=1)
        ax.plot([0, 1], [0, 1], color=sp.INK2, ls="--", lw=1.0, label="完全一致线（45°）", zorder=2)

        xs, lo_s, hi_s = smooth_bounds(res["p_orig"], res["q_lo"], res["q_hi"], frac=0.45 if is_small else 0.20)
        # 仅绘到 99% 原风险分位数以免极右端少量点导致平滑边界抖动
        xmax_s = float(np.percentile(res["p_orig"], 99.0))
        mask = xs <= xmax_s
        ax.plot(xs[mask], lo_s[mask], color=sp.CONTRAST, lw=1.35, label="95% 稳定区间（loess 平滑）", zorder=3)
        ax.plot(xs[mask], hi_s[mask], color=sp.CONTRAST, lw=1.35, zorder=3)

        ax.set_xlim(0.0, 0.72)
        ax.set_ylim(0.0, 0.88)
        ax.set_xlabel("原模型估计风险")
        ax.set_title(title, loc="left", pad=6)

        box_txt = (
            f"校正 $c$ = {res['c_corr']:.2f}（表观 {res['c_app']:.2f}）\n"
            f"平均 MAPE = {res['mape_avg']:.4f}\n"
            f"最大 MAPE = {res['mape_max']:.3f}"
        )
        ax.text(
            0.04, 0.95, box_txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=6.8, color=sp.INK,
            bbox=dict(fc="white", ec=sp.GRID, lw=0.6, pad=3.0), zorder=5,
        )
        if is_small:
            ax.set_ylabel("自助模型估计风险（$B = 200$）")
            ax.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "N26-pred-instab")

    # ---- 图 2：同一名患者在 200 个自助模型下的风险分布 ----
    thresh = 0.20
    names_pt = ["患者甲\n（真风险 0.10）", "患者乙\n（真风险 0.25）", "患者丙\n（真风险 0.50）"]
    for k in range(3):
        bs = res_s["p_extra_boot"][k]
        bl = res_l["p_extra_boot"][k]
        os_val = res_s["p_extra_orig"][k]
        ol_val = res_l["p_extra_orig"][k]
        cii_s = float(np.mean((bs >= thresh) != (os_val >= thresh)))
        cii_l = float(np.mean((bl >= thresh) != (ol_val >= thresh)))
        flip_below_s = float(np.mean(bs < thresh))
        flip_below_l = float(np.mean(bl < thresh))
        print(
            f"[N26-indiv-dist] 真风险={p_idx_true[k]:.2f} | "
            f"小样本(N=300): 原预测={os_val:.3f}, 95%区间=[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}], "
            f"范围=[{bs.min():.3f}, {bs.max():.3f}], <0.20比例={flip_below_s:.1%}, CII={cii_s:.1%} | "
            f"大样本(N=5000): 原预测={ol_val:.3f}, 95%区间=[{np.percentile(bl, 2.5):.3f}, {np.percentile(bl, 97.5):.3f}], "
            f"<0.20比例={flip_below_l:.1%}, CII={cii_l:.1%}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.25), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Panel A：3 名患者的小样本 vs 大样本自助分布（水平误差线 + 散点抖动）
    ax = axes[0]
    rng_jit = np.random.default_rng(123)
    ax.axvline(thresh, color=sp.GREEN, ls="--", lw=1.1, zorder=1, label=r"临床决策阈值 $p_t = 0.20$")
    for k in range(3):
        yc = 2 - k
        bs = res_s["p_extra_boot"][k]
        bl = res_l["p_extra_boot"][k]
        # 小样本在上方 +0.16，大样本在下方 -0.16
        jit_s = rng_jit.uniform(-0.07, 0.07, size=len(bs))
        jit_l = rng_jit.uniform(-0.07, 0.07, size=len(bl))
        ax.scatter(bs, yc + 0.16 + jit_s, s=7, color=sp.CONTRAST, alpha=0.28, edgecolors="none",
                   label="小样本 ($N=300$)" if k == 0 else None, zorder=2)
        ax.scatter(bl, yc - 0.16 + jit_l, s=7, color=sp.FOCAL, alpha=0.35, edgecolors="none",
                   label="大样本 ($N=5000$)" if k == 0 else None, zorder=2)
        # 95% 区间加粗线 + 原模型菱形
        ax.plot([np.percentile(bs, 2.5), np.percentile(bs, 97.5)], [yc + 0.16, yc + 0.16],
                color=sp.CONTRAST, lw=2.0, zorder=3)
        ax.plot([np.percentile(bl, 2.5), np.percentile(bl, 97.5)], [yc - 0.16, yc - 0.16],
                color=sp.FOCAL, lw=2.0, zorder=3)
        ax.scatter([res_s["p_extra_orig"][k]], [yc + 0.16], s=32, marker="D", color="white",
                   edgecolors=sp.CONTRAST, linewidths=1.2, zorder=4)
        ax.scatter([res_l["p_extra_orig"][k]], [yc - 0.16], s=32, marker="D", color="white",
                   edgecolors=sp.FOCAL, linewidths=1.2, zorder=4)
        # 真实风险短竖标
        ax.plot([p_idx_true[k], p_idx_true[k]], [yc - 0.34, yc + 0.34], color=sp.INK, ls=":", lw=1.0, zorder=1,
                label="真实风险" if k == 0 else None)

    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(names_pt, fontsize=7.2)
    ax.set_xlim(0.0, 0.92)
    ax.set_ylim(-0.5, 2.65)
    ax.set_xlabel("200 个自助模型给出的估计风险")
    ax.set_title("A. 三名代表性患者的自助风险分布", loc="left", pad=6)
    ax.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    ax.grid(axis="y", visible=False)

    # Panel B：聚焦患者乙（真风险 0.25）的 200 次自助直方图与决策翻转
    ax = axes[1]
    bs2 = res_s["p_extra_boot"][1]
    bl2 = res_l["p_extra_boot"][1]
    bins = np.linspace(0.0, 0.65, 27)
    ax.hist(bs2, bins=bins, density=True, color=sp.CONTRAST, alpha=0.35, edgecolor=sp.CONTRAST, lw=0.7,
            label=f"小样本 ($N=300$)")
    ax.hist(bl2, bins=bins, density=True, color=sp.FOCAL, alpha=0.55, edgecolor=sp.FOCAL, lw=0.7,
            label=f"大样本 ($N=5000$)")
    ax.axvline(thresh, color=sp.GREEN, ls="--", lw=1.3, label=r"治疗阈值 $p_t = 0.20$")
    ax.axvline(0.25, color=sp.INK, ls=":", lw=1.1, label="真实风险 0.25")
    flip_s = float(np.mean(bs2 < thresh))
    flip_l = float(np.mean(bl2 < thresh))
    ax.text(
        0.96, 0.62,
        f"跨至阈值以下比例：\n小样本 {flip_s:.1%}\n大样本 {flip_l:.1%}",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.8, color=sp.INK,
        bbox=dict(fc="white", ec=sp.GRID, lw=0.6, pad=2.8),
    )
    ax.set_xlim(0.0, 0.65)
    ax.set_xlabel("患者乙的自助估计风险")
    ax.set_ylabel("概率密度")
    ax.set_title("B. 患者乙（真风险 0.25）的阈值翻转", loc="left", pad=6)
    ax.legend(loc="upper right", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "N26-indiv-dist")

    # ---- 图 3：小样本 vs 大样本校准不稳定图 ----
    # 使用自然三次样条/多项式 logistic 平滑器在原数据结局上拟合 200 条自助校准曲线
    def fit_calib_curves(p_orig, p_boot, y, grid, n_curves=200):
        """用带轻微岭正则的三次多项式 logit 校准模型拟合平滑校准曲线（稳健且快速）。"""
        def one_curve(p):
            pc = np.clip(p, 1e-4, 1.0 - 1e-4)
            lp = logit(pc)
            # 标准化 logit 防止高次项数值病态
            mu, sd = lp.mean(), lp.std() + 1e-6
            z = (lp - mu) / sd
            Z = np.column_stack([z, z**2, z**3])
            clf = LogisticRegression(C=20.0, solver="newton-cholesky", tol=1e-3, max_iter=100)
            clf.fit(Z, y)
            zg = (logit(grid) - mu) / sd
            Zg = np.column_stack([zg, zg**2, zg**3])
            return clf.predict_proba(Zg)[:, 1]

        app_curve = one_curve(p_orig)
        boot_curves = np.empty((n_curves, len(grid)), dtype=float)
        for b in range(n_curves):
            boot_curves[b] = one_curve(p_boot[:, b])
        return app_curve, boot_curves

    grid = np.linspace(0.02, 0.65, 100)
    app_s, curves_s = fit_calib_curves(res_s["p_orig"], res_s["p_boot"], y_s, grid, n_curves=200)
    app_l, curves_l = fit_calib_curves(res_l["p_orig"], res_l["p_boot"], y_l, grid, n_curves=200)

    # 汇报在预测风险 0.30 处 200 条校准曲线的 95% 垂直跨度
    idx30 = int(np.argmin(np.abs(grid - 0.30)))
    lo_cs30, hi_cs30 = np.percentile(curves_s[:, idx30], [2.5, 97.5])
    lo_cl30, hi_cl30 = np.percentile(curves_l[:, idx30], [2.5, 97.5])
    print(
        f"[N26-calib-instab] 预测风险 0.30 处 200 条自助校准曲线的 95% 范围："
        f"小样本 N=300 为 [{lo_cs30:.3f}, {hi_cs30:.3f}]（宽度 {hi_cs30 - lo_cs30:.3f}，表观 {app_s[idx30]:.3f}）；"
        f"大样本 N=5000 为 [{lo_cl30:.3f}, {hi_cl30:.3f}]（宽度 {hi_cl30 - lo_cl30:.3f}，表观 {app_l[idx30]:.3f}）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
    for ax, app_c, b_cs, title, is_small, span_txt in [
        (axes[0], app_s, curves_s, "A. 小样本（$N=300$，200 条自助校准曲线）", True,
         f"预测风险 0.30 处\n95% 范围：{lo_cs30:.2f}–{hi_cs30:.2f}"),
        (axes[1], app_l, curves_l, "B. 大样本（$N=5000$，200 条自助校准曲线）", False,
         f"预测风险 0.30 处\n95% 范围：{lo_cl30:.2f}–{hi_cl30:.2f}"),
    ]:
        for b in range(b_cs.shape[0]):
            ax.plot(grid, b_cs[b], color=sp.CONTEXT, lw=0.45, alpha=0.22, zorder=1)
        ax.plot([0, 0.70], [0, 0.70], color=sp.INK2, ls=":", lw=1.0, label="理想校准线（45°）", zorder=2)
        ax.plot(grid, np.percentile(b_cs, 2.5, axis=0), color=sp.CONTRAST, ls="--", lw=1.15,
                label="自助曲线 95% 包络", zorder=3)
        ax.plot(grid, np.percentile(b_cs, 97.5, axis=0), color=sp.CONTRAST, ls="--", lw=1.15, zorder=3)
        ax.plot(grid, app_c, color=sp.FOCAL, lw=1.7, label="原模型表观校准曲线", zorder=4)
        ax.set_xlim(0.0, 0.68)
        ax.set_ylim(0.0, 0.75)
        ax.set_xlabel("模型估计风险")
        ax.set_title(title, loc="left", pad=6)
        ax.text(
            0.04, 0.95, span_txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=6.8, color=sp.INK,
            bbox=dict(fc="white", ec=sp.GRID, lw=0.6, pad=2.8), zorder=5,
        )
        if is_small:
            ax.set_ylabel("原开发数据中的平滑观测风险")
            ax.legend(loc="lower right", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "N26-calib-instab")


def fig_4_mape_ss():
    """图 4：平均 MAPE 与中等风险个体 95% 区间宽度随开发样本量及建模方法的变化。"""
    rng_pop = np.random.default_rng(26040)
    # 5 个真实预测因子 + 10 个独立噪声变量（共 15 个候选参数），事件率约 15%
    beta_true = np.array([0.85, 0.65, -0.55, 0.45, -0.35] + [0.0] * 10)
    intercept = -2.15
    p_dim = len(beta_true)

    def gen_dgp(rng, n):
        X = rng.standard_normal((n, p_dim))
        prob = expit(intercept + X @ beta_true)
        y = rng.binomial(1, prob)
        return X, y, prob

    X_pop, y_pop, p_pop = gen_dgp(rng_pop, 5000)
    c_true = float(roc_auc_score(y_pop, p_pop))
    prev_true = float(p_pop.mean())
    # 计算真实模型在总体上的对数似然以得理论 Cox-Snell R^2 与 Riley 最低样本量（目标 S = 0.90）
    ll_null = np.sum(y_pop * np.log(prev_true) + (1 - y_pop) * np.log(1 - prev_true))
    ll_true = np.sum(y_pop * np.log(np.clip(p_pop, 1e-12, 1 - 1e-12))
                     + (1 - y_pop) * np.log(np.clip(1 - p_pop, 1e-12, 1 - 1e-12)))
    r2_cs = float(1.0 - np.exp(-2.0 * (ll_true - ll_null) / len(y_pop)))
    S_target = 0.90
    n_min_riley = int(np.ceil(p_dim / ((S_target - 1.0) * np.log(1.0 - r2_cs / S_target))))

    # 选取目标总体中真实风险落在 [0.25, 0.35] 的 30 名代表性中等风险个体，平均其跨重复 95% 稳定区间宽度以消除单点蒙特卡罗噪声
    mid_mask = (p_pop >= 0.25) & (p_pop <= 0.35)
    X_mid = X_pop[mid_mask][:30]

    sample_sizes = [200, 400, 750, 1500, 3000, 5000]
    n_reps = 100
    cs_grid = np.logspace(-1.6, 1.2, 6)
    methods = [
        ("full", "无惩罚全模型（15 变量）", sp.CONTRAST, "-o"),
        ("lasso", "lasso logistic 回归", sp.FOCAL, "-s"),
        ("rf_def", "随机森林（不限树深）", sp.ORANGE, "--^"),
        ("rf_reg", "随机森林（限树深 = 5，叶结点 ≥ 15）", sp.GREEN, "-D"),
    ]

    mape_mean = {m[0]: [] for m in methods}
    width95_mid = {m[0]: [] for m in methods}

    rng = np.random.default_rng(26041)
    for N in sample_sizes:
        m_list = {m[0]: [] for m in methods}
        mid_preds = {m[0]: [] for m in methods}
        for _ in range(n_reps):
            Xd, yd, _ = gen_dgp(rng, N)
            if yd.sum() < 8:
                continue
            # 1. 无惩罚全模型
            m_full = LogisticRegression(C=1e6, solver="newton-cholesky", tol=1e-3, max_iter=100).fit(Xd, yd)
            p_f = m_full.predict_proba(X_pop)[:, 1]
            m_list["full"].append(float(np.mean(np.abs(p_f - p_pop))))
            mid_preds["full"].append(m_full.predict_proba(X_mid)[:, 1])

            # 2. lasso (3 折交叉验证选惩罚参数)
            m_las = LogisticRegressionCV(
                Cs=cs_grid, cv=3, penalty="l1", solver="liblinear", scoring="neg_log_loss",
                tol=2e-3, max_iter=150, random_state=int(rng.integers(1e6)),
            ).fit(Xd, yd)
            p_la = m_las.predict_proba(X_pop)[:, 1]
            m_list["lasso"].append(float(np.mean(np.abs(p_la - p_pop))))
            mid_preds["lasso"].append(m_las.predict_proba(X_mid)[:, 1])

            # 3. 随机森林默认不限树深
            m_rfd = RandomForestClassifier(
                n_estimators=200, max_depth=None, min_samples_leaf=1,
                random_state=int(rng.integers(1e6)), n_jobs=-1,
            ).fit(Xd, yd)
            p_rd = m_rfd.predict_proba(X_pop)[:, 1]
            m_list["rf_def"].append(float(np.mean(np.abs(p_rd - p_pop))))
            mid_preds["rf_def"].append(m_rfd.predict_proba(X_mid)[:, 1])

            # 4. 随机森林受限复杂度（限树深 = 5，最小叶结点 = 15）
            m_rf5 = RandomForestClassifier(
                n_estimators=200, max_depth=5, min_samples_leaf=15,
                random_state=int(rng.integers(1e6)), n_jobs=-1,
            ).fit(Xd, yd)
            p_r5 = m_rf5.predict_proba(X_pop)[:, 1]
            m_list["rf_reg"].append(float(np.mean(np.abs(p_r5 - p_pop))))
            mid_preds["rf_reg"].append(m_rf5.predict_proba(X_mid)[:, 1])

        for key, _, _, _ in methods:
            mape_mean[key].append(float(np.mean(m_list[key])))
            arr = np.vstack(mid_preds[key])  # shape: (n_reps, 30)
            w95_each = np.percentile(arr, 97.5, axis=0) - np.percentile(arr, 2.5, axis=0)
            width95_mid[key].append(float(np.mean(w95_each)))

    print(
        f"[N26-mape-ss] DGP：15 候选变量（5 真 + 10 噪声），总体事件率 {prev_true:.3f}，"
        f"理论 c={c_true:.3f}，Cox-Snell R^2={r2_cs:.3f}，Riley 最低样本量(S=0.90) N_min={n_min_riley}"
    )
    for key, label, _, _ in methods:
        vals_m = ", ".join(f"N={N}:{v:.4f}" for N, v in zip(sample_sizes, mape_mean[key]))
        vals_w = ", ".join(f"N={N}:{v:.3f}" for N, v in zip(sample_sizes, width95_mid[key]))
        print(f"[N26-mape-ss] {label} | 平均MAPE: {vals_m}")
        print(f"[N26-mape-ss] {label} | 中危个体(p=0.25-0.35)平均95%区间宽度: {vals_w}")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5))
    for key, label, col, fmt in methods:
        axes[0].plot(sample_sizes, mape_mean[key], fmt, color=col, lw=1.4, ms=4.2, label=label)
        axes[1].plot(sample_sizes, width95_mid[key], fmt, color=col, lw=1.4, ms=4.2, label=label)

    for ax, ylab, title in [
        (axes[0], "目标总体平均 MAPE（相对真实风险）", "A. 总体平均预测误差随样本量下降"),
        (axes[1], "中危个体平均 95% 区间宽度", "B. 中危个体（真风险 0.25–0.35）估计波动宽度"),
    ]:
        ax.set_xscale("log")
        ax.set_xticks(sample_sizes)
        ax.set_xticklabels([str(s) for s in sample_sizes], fontsize=7.0)
        ax.axvline(n_min_riley, color=sp.INK2, ls=":", lw=1.0)
        ax.set_xlabel("开发样本量 $N$（对数刻度）")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", pad=6)

    axes[0].set_ylim(0.0, max(max(v) for v in mape_mean.values()) * 1.12)
    axes[1].set_ylim(0.0, max(max(v) for v in width95_mid.values()) * 1.08)
    axes[0].text(n_min_riley * 1.07, 0.008,
                 f"$N_{{\\min}}={n_min_riley}$（目标 $S=0.90$）", fontsize=6.5, color=sp.INK2, va="bottom")
    axes[1].text(n_min_riley * 1.07, 0.015,
                 f"$N_{{\\min}}={n_min_riley}$", fontsize=6.5, color=sp.INK2, va="bottom")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=2, fontsize=6.8, frameon=True, facecolor="white", edgecolor=sp.GRID)
    fig.tight_layout(rect=[0.0, 0.11, 1.0, 1.0], w_pad=1.2)
    sp.save(fig, OUT / "N26-mape-ss")


def fig_5_conformal_cov():
    """图 5（正文中图 6）：标准分裂共形 vs 分组 Mondrian 共形的边际/亚组覆盖率，及分布漂移失效。"""
    rng = np.random.default_rng(26080)
    alpha = 0.10
    target = 1.0 - alpha

    # 模拟连续临床指标预测（如术后住院天数/收缩压残差），两个可观测亚组：
    # 亚组 A（常规患者，占比 85%，残差 SD = 1.0），亚组 B（高合并症亚组，占比 15%，残差 SD = 2.6）
    p_B = 0.15
    sd_A, sd_B = 1.0, 2.6

    def sim_scores(n, prob_B=p_B, shift_mean=0.0, shift_scale=1.0):
        g = (rng.random(n) < prob_B).astype(int)  # 0=常规亚组 A, 1=复杂亚组 B
        sd = np.where(g == 0, sd_A, sd_B) * shift_scale
        resid = rng.normal(shift_mean, sd)
        s = np.abs(resid)
        return g, s

    n_cal = 1000
    n_test = 4000
    n_trials = 200

    cov_std_all, cov_std_A, cov_std_B = [], [], []
    cov_mon_all, cov_mon_A, cov_mon_B = [], [], []
    width_std, width_mon_A, width_mon_B = [], [], []

    for _ in range(n_trials):
        g_cal, s_cal = sim_scores(n_cal)
        g_te, s_te = sim_scores(n_test)

        # 标准分裂共形（单一分位数）
        q_level = np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal
        q_std = float(np.quantile(s_cal, min(q_level, 1.0), method="higher"))
        hit_std = s_te <= q_std
        cov_std_all.append(hit_std.mean())
        cov_std_A.append(hit_std[g_te == 0].mean())
        cov_std_B.append(hit_std[g_te == 1].mean())
        width_std.append(2.0 * q_std)

        # 分组（Mondrian）共形
        s_A, s_B = s_cal[g_cal == 0], s_cal[g_cal == 1]
        nA, nB = len(s_A), len(s_B)
        q_A = float(np.quantile(s_A, min(np.ceil((nA + 1) * (1.0 - alpha)) / nA, 1.0), method="higher"))
        q_B = float(np.quantile(s_B, min(np.ceil((nB + 1) * (1.0 - alpha)) / nB, 1.0), method="higher"))
        q_vec = np.where(g_te == 0, q_A, q_B)
        hit_mon = s_te <= q_vec
        cov_mon_all.append(hit_mon.mean())
        cov_mon_A.append(hit_mon[g_te == 0].mean())
        cov_mon_B.append(hit_mon[g_te == 1].mean())
        width_mon_A.append(2.0 * q_A)
        width_mon_B.append(2.0 * q_B)

    # Panel B：外部医院分布漂移（高合并症占比升至 30%，且残差均值平移 delta 从 0 增至 2.0）
    deltas = np.linspace(0.0, 2.0, 9)
    cov_drift_mean = []
    cov_drift_lo = []
    cov_drift_hi = []
    cov_drift_B_mean = []

    for d in deltas:
        c_all_d, c_B_d = [], []
        for _ in range(120):
            _, s_cal = sim_scores(n_cal, prob_B=p_B, shift_mean=0.0, shift_scale=1.0)
            q_level = np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal
            q_std = float(np.quantile(s_cal, min(q_level, 1.0), method="higher"))
            g_te, s_te = sim_scores(n_test, prob_B=0.15 + 0.15 * (d / 2.0), shift_mean=d, shift_scale=1.0 + 0.15 * d)
            hit = s_te <= q_std
            c_all_d.append(hit.mean())
            c_B_d.append(hit[g_te == 1].mean())
        cov_drift_mean.append(float(np.mean(c_all_d)))
        cov_drift_lo.append(float(np.percentile(c_all_d, 2.5)))
        cov_drift_hi.append(float(np.percentile(c_all_d, 97.5)))
        cov_drift_B_mean.append(float(np.mean(c_B_d)))

    print(
        f"[N26-conformal-cov] 目标覆盖 90.0%（n_cal={n_cal}，200 次重复）：\n"
        f"  标准分裂共形：总体={np.mean(cov_std_all):.1%}，常规亚组 A={np.mean(cov_std_A):.1%}，"
        f"复杂亚组 B={np.mean(cov_std_B):.1%}（区间半宽 q={np.mean(width_std)/2:.2f}）\n"
        f"  分组 Mondrian 共形：总体={np.mean(cov_mon_all):.1%}，常规亚组 A={np.mean(cov_mon_A):.1%}（半宽 {np.mean(width_mon_A)/2:.2f}），"
        f"复杂亚组 B={np.mean(cov_mon_B):.1%}（半宽 {np.mean(width_mon_B)/2:.2f}）\n"
        f"  分布漂移（均值平移 delta）：delta=0 -> {cov_drift_mean[0]:.1%}；"
        f"delta=1.0 -> {cov_drift_mean[4]:.1%}（亚组 B {cov_drift_B_mean[4]:.1%}）；"
        f"delta=2.0 -> {cov_drift_mean[-1]:.1%}（亚组 B {cov_drift_B_mean[-1]:.1%}）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.25), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A：分组柱状图比较覆盖率
    ax = axes[0]
    cats = ["总体\n（边际）", "常规亚组 A\n（占 85%）", "复杂亚组 B\n（占 15%）"]
    x = np.arange(len(cats))
    w = 0.34
    std_vals = [100 * np.mean(cov_std_all), 100 * np.mean(cov_std_A), 100 * np.mean(cov_std_B)]
    mon_vals = [100 * np.mean(cov_mon_all), 100 * np.mean(cov_mon_A), 100 * np.mean(cov_mon_B)]

    b1 = ax.bar(x - w / 2, std_vals, width=w, color=sp.CONTRAST, alpha=0.85, label="标准分裂共形")
    b2 = ax.bar(x + w / 2, mon_vals, width=w, color=sp.FOCAL, alpha=0.88, label="分组（Mondrian）共形")
    ax.axhline(90.0, color=sp.INK, ls="--", lw=1.05, label="名义覆盖水平（90%）")

    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 1.1, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=6.6, color=sp.INK)

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.0)
    ax.set_ylim(45, 114)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_ylabel("实测覆盖率（%）")
    ax.set_title("A. 边际覆盖与亚组覆盖对照", loc="left", pad=6)
    ax.legend(loc="upper right", fontsize=6.3, ncol=2, columnspacing=0.8, handletextpad=0.4,
              frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # Panel B：分布漂移下覆盖率崩塌
    ax = axes[1]
    c_all_pct = 100 * np.array(cov_drift_mean)
    c_lo_pct = 100 * np.array(cov_drift_lo)
    c_hi_pct = 100 * np.array(cov_drift_hi)
    c_B_pct = 100 * np.array(cov_drift_B_mean)

    ax.axhline(90.0, color=sp.INK, ls="--", lw=1.05, label="名义覆盖水平（90%）")
    ax.fill_between(deltas, c_lo_pct, c_hi_pct, color=sp.FOCAL, alpha=0.18)
    ax.plot(deltas, c_all_pct, "-o", color=sp.FOCAL, lw=1.5, ms=4.0, label="总体实测覆盖率（含 95% 带）")
    ax.plot(deltas, c_B_pct, "--s", color=sp.CONTRAST, lw=1.35, ms=3.8, label="复杂亚组 B 实测覆盖率")
    ax.set_xlim(-0.05, 2.08)
    ax.set_ylim(30, 102)
    ax.set_xlabel(r"外部场景复合分布漂移强度 $\delta$")
    ax.set_ylabel("实测覆盖率（%）")
    ax.set_title("B. 可交换性破坏（分布漂移）导致覆盖失效", loc="left", pad=6)
    ax.legend(loc="lower left", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "N26-conformal-cov")


def main():
    t0 = time.time()
    fig_1_2_3()
    print(f"[timing] fig_1_2_3: {time.time() - t0:.1f}s", flush=True)
    t1 = time.time()
    fig_4_mape_ss()
    print(f"[timing] fig_4_mape_ss: {time.time() - t1:.1f}s", flush=True)
    t2 = time.time()
    fig_5_conformal_cov()
    print(f"[timing] fig_5_conformal_cov: {time.time() - t2:.1f}s", flush=True)
    print(f"全部统计图绘制完成，总耗时 {time.time() - t0:.1f} 秒，保存至 {OUT.resolve()}", flush=True)


if __name__ == "__main__":
    main()
