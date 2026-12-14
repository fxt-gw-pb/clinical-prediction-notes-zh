"""S17 第 17 章（17.1–17.4 节）补充图。
在卷目录（3_评价验证与更新/）下运行：
    SUPFIG_OUT=figures/sup python3 code/supfig_S17.py
图中引用的数字在运行时打印，图注以打印结果为准。

S17-split   小样本 50:50 随机拆分验证的剧烈波动，以及不同事件数下与表观、自助法验证的误差对比（17.2.2 节）
S17-select  内部验证跳过变量筛选造成的乐观度低估，以及 10 折交叉验证与自助法的选模稳定性对比（17.2.3–17.2.4 节）
S17-iecv    多中心留一中心（内部–外部）交叉验证中各中心样本量对外部 c 统计量与校准斜率精度的影响（17.3.3 节）
"""
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm, rankdata

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


# ---------- 快速且精确的底层统计工具 ----------

def fit_logit(X, y, maxiter=25, tol=1e-7, max_abs_beta=15.0):
    """带截距的极大似然 logistic 回归（Newton-Raphson / IRLS）。
    返回 (beta, se, pvals, ok)；beta[0] 为截距。若出现完全分离或发散则 ok=False。
    """
    n = len(y)
    Xd = np.column_stack([np.ones(n), X]) if X.size else np.ones((n, 1))
    p_dim = Xd.shape[1]
    beta = np.zeros(p_dim)
    y_mean = np.clip(y.mean(), 1e-4, 1.0 - 1e-4)
    beta[0] = np.log(y_mean / (1.0 - y_mean))

    converged = False
    for _ in range(maxiter):
        eta = np.clip(Xd @ beta, -30.0, 30.0)
        mu = expit(eta)
        w = np.maximum(mu * (1.0 - mu), 1e-12)
        grad = Xd.T @ (y - mu)
        H = (Xd.T * w) @ Xd
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            return None, None, None, False
        if not np.all(np.isfinite(step)):
            return None, None, None, False
        max_step = np.max(np.abs(step))
        if max_step > 5.0:
            step = step * (5.0 / max_step)
        beta = beta + step
        if np.max(np.abs(beta)) > max_abs_beta:
            return None, None, None, False
        if max_step < tol:
            converged = True
            break

    if not converged:
        return None, None, None, False

    eta = np.clip(Xd @ beta, -30.0, 30.0)
    mu = expit(eta)
    w = mu * (1.0 - mu)
    H = (Xd.T * w) @ Xd
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None, None, None, False
    diag = np.diag(cov)
    if np.any(diag <= 0) or not np.all(np.isfinite(diag)):
        return None, None, None, False
    se = np.sqrt(diag)
    pvals = 2.0 * norm.sf(np.abs(beta / se))
    return beta, se, pvals, True


def univar_wald_pvals(X, y, maxiter=15, tol=1e-7):
    """对 X 的所有列并行做单变量带截距 logistic 回归，返回每列的 Wald p 值向量。"""
    _, p = X.shape
    y_col = y[:, None]
    y_mean = np.clip(y.mean(), 1e-4, 1.0 - 1e-4)
    b0 = np.full(p, np.log(y_mean / (1.0 - y_mean)))
    b1 = np.zeros(p)
    for _ in range(maxiter):
        eta = np.clip(b0[None, :] + X * b1[None, :], -30.0, 30.0)
        mu = expit(eta)
        w = np.maximum(mu * (1.0 - mu), 1e-12)
        r = y_col - mu
        g0 = r.sum(axis=0)
        g1 = (X * r).sum(axis=0)
        h00 = w.sum(axis=0)
        h01 = (w * X).sum(axis=0)
        h11 = (w * X * X).sum(axis=0)
        det = h00 * h11 - h01 * h01
        valid = det > 1e-12
        d0 = np.where(valid, (h11 * g0 - h01 * g1) / np.where(valid, det, 1.0), 0.0)
        d1 = np.where(valid, (-h01 * g0 + h00 * g1) / np.where(valid, det, 1.0), 0.0)
        b0 += np.clip(d0, -4.0, 4.0)
        b1 += np.clip(d1, -4.0, 4.0)
        if np.max(np.abs(d0)) < tol and np.max(np.abs(d1)) < tol:
            break
    eta = np.clip(b0[None, :] + X * b1[None, :], -30.0, 30.0)
    mu = expit(eta)
    w = np.maximum(mu * (1.0 - mu), 1e-12)
    h00 = w.sum(axis=0)
    h01 = (w * X).sum(axis=0)
    h11 = (w * X * X).sum(axis=0)
    det = h00 * h11 - h01 * h01
    var1 = np.where(det > 1e-12, h00 / np.where(det > 1e-12, det, 1.0), np.inf)
    se1 = np.sqrt(np.maximum(var1, 1e-12))
    z1 = np.where(np.isfinite(se1) & (np.abs(b1) < 15.0), np.abs(b1) / se1, 0.0)
    return 2.0 * norm.sf(z1)


def auc_fast(y, score):
    """快速计算二分类 c 统计量（AUC），与 sklearn.metrics.roc_auc_score 等价。"""
    y = np.asarray(y, dtype=int)
    pos = y == 1
    n1 = int(pos.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(score)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def delong_auc_ci(y, score, alpha=0.05):
    """精确 DeLong 方差法计算 AUC 及其 logit 尺度反变换 95% 置信区间。"""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    x = score[y == 1]
    z = score[y == 0]
    m, n = len(x), len(z)
    diff = x[:, None] - z[None, :]
    psi = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
    v10 = psi.mean(axis=1)
    v01 = psi.mean(axis=0)
    auc = float(v10.mean())
    s10 = np.var(v10, ddof=1) if m > 1 else 0.0
    s01 = np.var(v01, ddof=1) if n > 1 else 0.0
    se = float(np.sqrt(max(s10 / m + s01 / n, 1e-12)))
    zcrit = norm.ppf(1.0 - alpha / 2.0)
    auc_c = np.clip(auc, 1e-6, 1.0 - 1e-6)
    logit_auc = np.log(auc_c / (1.0 - auc_c))
    se_logit = se / (auc_c * (1.0 - auc_c))
    lo = float(expit(logit_auc - zcrit * se_logit))
    hi = float(expit(logit_auc + zcrit * se_logit))
    return auc, lo, hi, se


def calib_slope(y, lp):
    """以线性预测子 lp 为唯一协变量拟合 logistic 回归，返回校准斜率及其 SE。"""
    beta, se, _, ok = fit_logit(np.asarray(lp).reshape(-1, 1), y, max_abs_beta=25.0)
    if not ok:
        return np.nan, np.nan
    return float(beta[1]), float(se[1])


def predict_lp(X, beta):
    if X.size == 0:
        return np.full(len(X), beta[0])
    return beta[0] + X @ beta[1:]


# ---------- 图 1：S17-split（17.2.2 节） ----------

def _sim_ami_cohort(rng, n):
    """模拟接近 17.2.2 节 GUSTO-I 8 预测因子结构的临床队列（含 1 个稀有强因子，总体最优 c ~0.79）。"""
    x0 = rng.binomial(1, 0.025, size=n).astype(float)  # 稀有强因子（类似休克，~2.5%）
    x1 = rng.standard_normal(n)                        # 连续预测因子（标准化年龄）
    x2 = rng.binomial(1, 0.45, size=n).astype(float)   # 高危梗死部位
    x3 = rng.binomial(1, 0.12, size=n).astype(float)   # 低血压
    x4 = rng.binomial(1, 0.33, size=n).astype(float)   # 心动过速
    x5 = rng.binomial(1, 0.15, size=n).astype(float)   # 糖尿病
    x6 = rng.binomial(1, 0.60, size=n).astype(float)   # 就诊延迟
    x7 = rng.binomial(1, 0.27, size=n).astype(float)   # 女性
    X = np.column_stack([x0, x1, x2, x3, x4, x5, x6, x7])
    beta_true = np.array([2.20, 0.85, 0.65, 1.05, 0.60, 0.45, 0.35, 0.25])
    eta = -3.72 + X @ beta_true
    y = rng.binomial(1, expit(eta)).astype(float)
    return X, y


def _bootstrap_c_full(X, y, B, rng):
    """全模型（8 预测因子预设）的自助法乐观度校正 c 统计量。"""
    beta0, _, _, ok0 = fit_logit(X, y)
    if not ok0:
        return np.nan, np.nan
    app = auc_fast(y, predict_lp(X, beta0))
    n = len(y)
    opts = []
    attempts = 0
    while len(opts) < B and attempts < B * 3:
        attempts += 1
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() < 4 or yb.sum() > n - 4:
            continue
        Xb = X[idx]
        bb, _, _, ok = fit_logit(Xb, yb)
        if not ok:
            continue
        c_boot = auc_fast(yb, predict_lp(Xb, bb))
        c_test = auc_fast(y, predict_lp(X, bb))
        opts.append(c_boot - c_test)
    if len(opts) < max(15, B // 3):
        return app, np.nan
    return app, app - float(np.mean(opts))


def fig_split(seed=2017):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    X_pop, y_pop = _sim_ami_cohort(rng, 40_000)
    pop_rate = float(y_pop.mean())
    beta_pop, _, _, _ = fit_logit(X_pop, y_pop)
    c_oracle = auc_fast(y_pop, predict_lp(X_pop, beta_pop))

    # --- 左图：单份小样本（n=430）的 1000 次 50:50 随机拆分 ---
    n_small = 430
    while True:
        Xs, ys = _sim_ami_cohort(rng, n_small)
        n_ev = int(ys.sum())
        n_rare = int(Xs[:, 0].sum())
        if 24 <= n_ev <= 30 and 7 <= n_rare <= 11:
            bs, _, _, ok_s = fit_logit(Xs, ys)
            if ok_s:
                break

    c_app_s = auc_fast(ys, predict_lp(Xs, bs))
    c_true_s = auc_fast(y_pop, predict_lp(X_pop, bs))
    _, c_boot_s = _bootstrap_c_full(Xs, ys, B=500, rng=rng)

    n_splits = 1000
    n_tr = n_small // 2
    split_cs = []
    test_rates = []
    sep_or_fail = 0
    zero_rare_tr = 0
    for _ in range(n_splits):
        perm = rng.permutation(n_small)
        tr, te = perm[:n_tr], perm[n_tr:]
        Xtr, ytr = Xs[tr], ys[tr]
        Xte, yte = Xs[te], ys[te]
        test_rates.append(float(yte.mean()))
        if Xtr[:, 0].sum() == 0:
            zero_rare_tr += 1
        b_tr, _, _, ok = fit_logit(Xtr, ytr)
        if not ok:
            sep_or_fail += 1
            continue
        split_cs.append(auc_fast(yte, predict_lp(Xte, b_tr)))

    split_cs = np.array(split_cs)
    test_rates = np.array(test_rates)
    sep_pct = 100.0 * sep_or_fail / n_splits

    print(
        f"[S17-split-left] 模拟总体事件率 {pop_rate:.1%}（总体最优 c={c_oracle:.3f}）；"
        f"单份小样本 n={n_small}，事件 {n_ev} 例（{n_ev/n_small:.1%}），稀有因子 {n_rare} 例；"
        f"全样本表观 c={c_app_s:.3f}，500 次自助校正 c={c_boot_s:.3f}，总体真值 c={c_true_s:.3f}；"
        f"{n_splits} 次 50:50 拆分：测试集事件率范围 {test_rates.min():.1%}–{test_rates.max():.1%}，"
        f"训练集稀有因子为 0 占 {100*zero_rare_tr/n_splits:.1f}%，分离/拟合失败占 {sep_pct:.1f}%；"
        f"有效拆分（{len(split_cs)} 次）测试集 c 中位数 {np.median(split_cs):.3f}，"
        f"四分位 {np.quantile(split_cs, 0.25):.3f}–{np.quantile(split_cs, 0.75):.3f}，"
        f"5%–95% 分位 {np.quantile(split_cs, 0.05):.3f}–{np.quantile(split_cs, 0.95):.3f}，"
        f"全距 {split_cs.min():.3f}–{split_cs.max():.3f}"
    )

    # --- 右图：不同事件数下的误差对比（8 个标准正态预测因子，无稀疏分离干扰，总体事件率 ~10%，最优 c ~0.79） ---
    X_pop2 = rng.standard_normal((40_000, 8))
    beta2 = np.array([0.75, 0.60, 0.50, 0.40, 0.35, 0.25, 0.20, 0.15])
    y_pop2 = rng.binomial(1, expit(-2.72 + X_pop2 @ beta2)).astype(float)
    rate2 = float(y_pop2.mean())
    b_pop2, _, _, _ = fit_logit(X_pop2, y_pop2)
    c_ora2 = auc_fast(y_pop2, predict_lp(X_pop2, b_pop2))

    event_targets = [25, 50, 100, 200, 400]
    rows = []
    for ev in event_targets:
        n_cur = int(round(ev / rate2))
        reps_cur = 150 if ev <= 100 else 100
        B_cur = 80 if ev <= 100 else 50
        got = 0
        while got < reps_cur:
            idx = rng.integers(0, len(y_pop2), size=n_cur)
            Xd, yd = X_pop2[idx], y_pop2[idx]
            if yd.sum() < 10:
                continue
            bd, _, _, ok_d = fit_logit(Xd, yd)
            if not ok_d:
                continue
            c_pop_m = auc_fast(y_pop2, predict_lp(X_pop2, bd))
            c_app = auc_fast(yd, predict_lp(Xd, bd))

            perm = rng.permutation(n_cur)
            tr, te = perm[: n_cur // 2], perm[n_cur // 2 :]
            b_tr, _, _, ok_tr = fit_logit(Xd[tr], yd[tr])
            c_sp = auc_fast(yd[te], predict_lp(Xd[te], b_tr)) if ok_tr else np.nan

            _, c_bt = _bootstrap_c_full(Xd, yd, B=B_cur, rng=rng)
            if np.isnan(c_bt):
                continue

            rows.append((ev, c_app - c_pop_m, c_sp - c_pop_m, c_bt - c_pop_m))
            got += 1

    df = pd.DataFrame(rows, columns=["events", "err_app", "err_split", "err_boot"])
    summary_parts = [f"右图总体事件率 {rate2:.1%}（最优 c={c_ora2:.3f}）"]
    for ev, g in df.groupby("events"):
        m_a, iqr_a = g["err_app"].median(), g["err_app"].quantile(0.75) - g["err_app"].quantile(0.25)
        sp_v = g["err_split"].dropna()
        m_s, iqr_s = sp_v.median(), sp_v.quantile(0.75) - sp_v.quantile(0.25)
        m_b, iqr_b = g["err_boot"].median(), g["err_boot"].quantile(0.75) - g["err_boot"].quantile(0.25)
        rmse_a = float(np.sqrt(np.mean(g["err_app"] ** 2)))
        rmse_s = float(np.sqrt(np.mean(sp_v**2)))
        rmse_b = float(np.sqrt(np.mean(g["err_boot"] ** 2)))
        summary_parts.append(
            f"E={ev}: 表观 {m_a:+.3f}(IQR {iqr_a:.3f}, RMSE {rmse_a:.3f}), "
            f"拆分 {m_s:+.3f}(IQR {iqr_s:.3f}, RMSE {rmse_s:.3f}, 有效 {len(sp_v)}/{len(g)}), "
            f"自助 {m_b:+.3f}(IQR {iqr_b:.3f}, RMSE {rmse_b:.3f})"
        )
    print("[S17-split-right] " + " | ".join(summary_parts) + f"  ({time.time() - t0:.1f}s)")

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0), gridspec_kw={"width_ratios": [1.05, 1.15]})

    ax = axes[0]
    ax.hist(
        split_cs, bins=22, color=sp.GREEN, alpha=0.68, edgecolor="white", linewidth=0.5,
        label="50:50 随机拆分测试集 c",
    )
    ax.axvline(c_true_s, color=sp.INK2, lw=1.35, ls="--", label=f"全样本模型总体真值 ({c_true_s:.3f})")
    ax.axvline(c_boot_s, color=sp.FOCAL, lw=1.55, ls="-", label=f"自助法乐观度校正 ({c_boot_s:.3f})")
    ax.axvline(c_app_s, color=sp.CONTRAST, lw=1.45, ls=":", label=f"全样本表观 c ({c_app_s:.3f})")
    ax.set_xlabel("测试集 c 统计量")
    ax.set_ylabel("有效拆分次数")
    ax.set_xlim(max(0.45, split_cs.min() - 0.02), min(0.99, max(split_cs.max(), c_app_s) + 0.03))
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.42)
    ax.legend(loc="upper left", fontsize=6.4, handlelength=1.6, labelspacing=0.32)
    ax.set_title(f"单份小样本（n = {n_small}，{n_ev} 例事件）的反复拆分", loc="left")

    ax = axes[1]
    x_pos = np.arange(len(event_targets))
    specs = [
        ("err_app", "表观验证", sp.CONTRAST, -0.22, "s"),
        ("err_split", "单次 50:50 拆分", sp.GREEN, 0.0, "^"),
        ("err_boot", "自助法乐观度校正", sp.FOCAL, 0.22, "o"),
    ]
    for col, lab, colr, off, mk in specs:
        meds, lo_err, hi_err = [], [], []
        for ev in event_targets:
            vals = df.loc[df["events"] == ev, col].dropna()
            q25, q50, q75 = vals.quantile([0.25, 0.50, 0.75])
            meds.append(q50)
            lo_err.append(q50 - q25)
            hi_err.append(q75 - q50)
        ax.errorbar(
            x_pos + off, meds, yerr=[lo_err, hi_err],
            fmt=mk, ms=3.8, color=colr, capsize=2.2, lw=1.15, label=lab,
        )
    ax.axhline(0.0, color=sp.INK2, lw=0.8, ls="--")
    ax.set_xticks(x_pos, [str(e) for e in event_targets])
    ax.set_xlabel("开发样本的期望事件数")
    ax.set_ylabel("估计的 c 减去总体真值")
    ax.legend(loc="lower right", fontsize=6.6, handlelength=1.4)
    ax.set_title("不同事件数下的误差（中位数与四分位距）", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S17-split")


# ---------- 图 2：S17-select（17.2.3–17.2.4 节） ----------

def _sim_selection_data(rng, n):
    """30 个候选预测因子（对齐原书 17.2.4 节示例）：3 强 + 3 弱 + 24 噪声，总体事件率约 16%。"""
    X = rng.standard_normal((n, 30))
    beta_true = np.zeros(30)
    beta_true[:6] = [0.65, 0.55, 0.45, 0.28, 0.22, 0.16]
    eta = -1.98 + X @ beta_true
    y = rng.binomial(1, expit(eta)).astype(float)
    return X, y


def _stepwise_pipeline(X, y, p_uni=0.50, p_back=0.157):
    """原书 17.2.4 节典型自动筛选策略：单变量初筛（p < 0.50）+ 多变量向后逐步剔除（p < 0.157，相当于 AIC）。"""
    pvals_u = univar_wald_pvals(X, y)
    keep = [j for j in range(X.shape[1]) if pvals_u[j] < p_uni]
    while keep:
        beta, _, pv, ok = fit_logit(X[:, keep], y)
        if not ok:
            # 若个别自助样本因变量过多发生分离，按单变量最弱先删 1 个再继续
            if len(keep) <= 1:
                return None, None, False
            worst_u = max(range(len(keep)), key=lambda idx: pvals_u[keep[idx]])
            keep.pop(worst_u)
            continue
        pv_vars = pv[1:]
        worst_pos = int(np.argmax(pv_vars))
        if pv_vars[worst_pos] < p_back:
            return tuple(keep), beta, True
        keep.pop(worst_pos)
    y_mean = np.clip(y.mean(), 1e-4, 1.0 - 1e-4)
    return (), np.array([np.log(y_mean / (1.0 - y_mean))]), True


def _eval_selected(X, y, keep, beta):
    if len(keep) == 0:
        return 0.5, np.nan
    lp = predict_lp(X[:, list(keep)], beta)
    return auc_fast(y, lp), lp


def fig_select(seed=1724):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    X_pop, y_pop = _sim_selection_data(rng, 40_000)
    beta_oracle, _, _, _ = fit_logit(X_pop[:, :6], y_pop)
    c_oracle = auc_fast(y_pop, predict_lp(X_pop[:, :6], beta_oracle))

    n_dev = 380  # 平均约 60 例事件，30 个候选变量（EPV ≈ 2）
    reps = 50
    B_boot = 80
    rows = []
    saved_samples = []

    got = 0
    while got < reps:
        Xd, yd = _sim_selection_data(rng, n_dev)
        if yd.sum() < 25:
            continue
        keep, beta_d, ok_d = _stepwise_pipeline(Xd, yd)
        if not ok_d or len(keep) < 3:
            continue
        c_app, _ = _eval_selected(Xd, yd, keep, beta_d)
        c_pop, lp_pop = _eval_selected(X_pop, y_pop, keep, beta_d)
        slope_pop, _ = calib_slope(y_pop, lp_pop)

        opt_cheat_c, opt_cheat_s = [], []
        opt_honest_c, opt_honest_s = [], []

        for _ in range(B_boot):
            idx = rng.integers(0, n_dev, size=n_dev)
            Xb, yb = Xd[idx], yd[idx]
            if yb.sum() < 12 or yb.sum() > n_dev - 12:
                continue

            # (a) 跳过筛选的“作弊”自助法：固定 keep
            bc, _, _, ok_c = fit_logit(Xb[:, list(keep)], yb)
            if ok_c:
                c_b = auc_fast(yb, predict_lp(Xb[:, list(keep)], bc))
                lp_orig_c = predict_lp(Xd[:, list(keep)], bc)
                c_t = auc_fast(yd, lp_orig_c)
                sl_t, _ = calib_slope(yd, lp_orig_c)
                if np.isfinite(sl_t):
                    opt_cheat_c.append(c_b - c_t)
                    opt_cheat_s.append(1.0 - sl_t)

            # (b) 完整重演筛选的“诚实”自助法
            kb, bh, ok_h = _stepwise_pipeline(Xb, yb)
            if ok_h:
                c_bh, _ = _eval_selected(Xb, yb, kb, bh)
                c_th, lp_orig_h = _eval_selected(Xd, yd, kb, bh)
                opt_honest_c.append(c_bh - c_th)
                if len(kb) > 0:
                    sl_th, _ = calib_slope(yd, lp_orig_h)
                    if np.isfinite(sl_th):
                        opt_honest_s.append(1.0 - sl_th)

        if len(opt_cheat_c) < 40 or len(opt_honest_c) < 40:
            continue

        c_cheat = c_app - float(np.mean(opt_cheat_c))
        c_honest = c_app - float(np.mean(opt_honest_c))
        sl_cheat = 1.0 - float(np.mean(opt_cheat_s))
        sl_honest = 1.0 - float(np.mean(opt_honest_s))
        n_noise_sel = sum(1 for j in keep if j >= 6)

        rows.append((c_app, c_cheat, c_honest, c_pop, sl_cheat, sl_honest, slope_pop, len(keep), n_noise_sel))
        saved_samples.append((Xd, yd, keep, c_app - c_pop))
        got += 1

    res = pd.DataFrame(
        rows,
        columns=["c_app", "c_cheat", "c_honest", "c_pop", "sl_cheat", "sl_honest", "sl_pop", "k_sel", "k_noise"],
    )
    e_app = res["c_app"] - res["c_pop"]
    e_cheat = res["c_cheat"] - res["c_pop"]
    e_honest = res["c_honest"] - res["c_pop"]
    opt_true_mean = float(e_app.mean())
    opt_cheat_mean = float((res["c_app"] - res["c_cheat"]).mean())
    opt_honest_mean = float((res["c_app"] - res["c_honest"]).mean())

    print(
        f"[S17-select-left] 模拟总体事件率 {y_pop.mean():.1%}（真模型 c={c_oracle:.3f}）；"
        f"{reps} 份开发样本（n={n_dev}，30 候选变量：3 强 + 3 弱 + 24 噪声，单变量 p<0.50 + 向后 p<0.157）："
        f"平均入选 {res['k_sel'].mean():.1f} 个变量（含噪声 {res['k_noise'].mean():.1f} 个）；"
        f"平均表观 c={res['c_app'].mean():.3f}，总体真值 c={res['c_pop'].mean():.3f}（真实乐观度 {opt_true_mean:.3f}）；"
        f"跳过筛选自助法估计乐观度仅 {opt_cheat_mean:.3f}（校正后仍高估 {e_cheat.mean():+.3f}，SD {e_cheat.std():.3f}）；"
        f"重演筛选自助法估计乐观度 {opt_honest_mean:.3f}（校正后误差 {e_honest.mean():+.3f}，SD {e_honest.std():.3f}）；"
        f"校准斜率均值：总体真值 {res['sl_pop'].mean():.2f}，跳过筛选 {res['sl_cheat'].mean():.2f}，重演筛选 {res['sl_honest'].mean():.2f}"
    )

    # --- 右图：代表性开发样本中 10 折 CV 与 200 次自助法的各变量入选频率 ---
    med_gap = float(e_app.median())
    cand_idx = [
        i for i, (_, _, kp, _) in enumerate(saved_samples)
        if sum(1 for j in kp if j >= 6) >= 2 and sum(1 for j in kp if 3 <= j < 6) >= 1
    ]
    if not cand_idx:
        cand_idx = list(range(len(saved_samples)))
    rep_i = min(cand_idx, key=lambda i: abs(saved_samples[i][3] - med_gap))
    X_rep, y_rep, keep_rep, _ = saved_samples[rep_i]

    pos_i = np.where(y_rep == 1)[0]
    neg_i = np.where(y_rep == 0)[0]
    rng.shuffle(pos_i)
    rng.shuffle(neg_i)
    folds = [np.concatenate([p, q]) for p, q in zip(np.array_split(pos_i, 10), np.array_split(neg_i, 10))]
    cv_sets = []
    for f in range(10):
        tr_idx = np.concatenate([folds[j] for j in range(10) if j != f])
        kf, _, ok_f = _stepwise_pipeline(X_rep[tr_idx], y_rep[tr_idx])
        if ok_f:
            cv_sets.append(kf)

    B_stab = 200
    boot_sets = []
    while len(boot_sets) < B_stab:
        idx = rng.integers(0, n_dev, size=n_dev)
        kb, _, ok_b = _stepwise_pipeline(X_rep[idx], y_rep[idx])
        if ok_b:
            boot_sets.append(kb)

    cv_freq = np.array([np.mean([j in s for s in cv_sets]) for j in range(30)])
    bt_freq = np.array([np.mean([j in s for s in boot_sets]) for j in range(30)])
    cv_combos = len(set(cv_sets))
    bt_combos = len(set(boot_sets))
    cv_same = float(np.mean([s == keep_rep for s in cv_sets]))
    bt_same = float(np.mean([s == keep_rep for s in boot_sets]))

    noise_order = sorted(range(6, 30), key=lambda j: (j in keep_rep, cv_freq[j] + bt_freq[j]), reverse=True)[:4]
    show_vars = list(range(6)) + noise_order
    labels_y = []
    for j in show_vars:
        tag = "强" if j < 3 else ("弱" if j < 6 else "噪声")
        star = " [原选]" if j in keep_rep else ""
        labels_y.append(f"X{j + 1} ({tag}){star}")

    print(
        f"[S17-select-right] 代表性样本（n={n_dev}，事件 {int(y_rep.sum())} 例，原选 {len(keep_rep)} 个变量："
        f"{[f'X{j+1}' for j in keep_rep]}）："
        f"10 折 CV 产生 {cv_combos} 种组合（与原样本相同占 {cv_same:.0%}），"
        f"200 次自助法产生 {bt_combos} 种组合（与原样本相同占 {bt_same:.0%}）；"
        f"10 折 CV 入选率落于 0% 或 100% 的变量占 {np.mean((cv_freq == 0) | (cv_freq == 1)):.0%}，"
        f"200 次自助法入选率落于 20%–80% 的变量共 {int(np.sum((bt_freq >= 0.2) & (bt_freq <= 0.8)))} 个"
        f"  ({time.time() - t0:.1f}s)"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.15), gridspec_kw={"width_ratios": [1.0, 1.18]})

    ax = axes[0]
    groups = [
        (e_app.values, "表观 c", sp.CONTRAST),
        (e_cheat.values, "跳过筛选\n的自助法", sp.ORANGE),
        (e_honest.values, "重演筛选\n的自助法", sp.FOCAL),
    ]
    for k, (vals, _, colr) in enumerate(groups):
        jx = k + rng.uniform(-0.17, 0.17, size=len(vals))
        ax.scatter(jx, vals, s=11, color=colr, alpha=0.68, edgecolors="none")
        m_val = float(np.mean(vals))
        ax.plot([k - 0.30, k + 0.30], [m_val, m_val], color=colr, lw=2.0, zorder=4)
        ax.text(
            k, np.max(vals) + 0.008, f"均值 {m_val:+.3f}",
            ha="center", va="bottom", fontsize=6.6, color=colr, fontweight="bold",
        )
    ax.axhline(0.0, color=sp.INK2, lw=0.85, ls="--")
    ax.set_xticks([0, 1, 2], [g[1] for g in groups])
    ax.set_xlim(-0.55, 2.55)
    all_v = np.concatenate([e_app.values, e_cheat.values, e_honest.values])
    ax.set_ylim(all_v.min() - 0.018, all_v.max() + 0.036)
    ax.set_ylabel("估计的 c 减去总体真值")
    ax.set_title(f"{reps} 份模拟样本：是否重演筛选步骤", loc="left")

    ax = axes[1]
    y_pos = np.arange(len(show_vars))
    for i, j in enumerate(show_vars):
        ax.plot([100 * cv_freq[j], 100 * bt_freq[j]], [i, i], color=sp.LIGHT, lw=1.2, zorder=1)
    # 10 折 CV 用白底橙边空心菱形，200 次自助法用蓝色实心圆点，重合在 100% 时亦清晰可辨
    ax.scatter(
        100 * cv_freq[show_vars], y_pos, s=36, marker="D",
        facecolors="white", edgecolors=sp.CONTRAST, linewidths=1.35, zorder=3,
        label="10 折交叉验证",
    )
    ax.scatter(
        100 * bt_freq[show_vars], y_pos, s=22, marker="o",
        color=sp.FOCAL, zorder=4, label="200 次自助法",
    )
    ax.axhline(5.5, color=sp.INK2, lw=0.7, ls="--")
    ax.text(103, 5.32, "真实因子", ha="right", va="bottom", fontsize=6.3, color=sp.INK2)
    ax.text(-2, 5.68, "高频噪声因子", ha="left", va="top", fontsize=6.3, color=sp.INK2)
    ax.set_yticks(y_pos, labels_y, fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlim(-6, 108)
    ax.set_xlabel("变量入选比例（%）")
    ax.grid(axis="y", visible=False)
    ax.legend(
        loc="lower right", fontsize=6.5, handletextpad=0.3,
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.88,
    )
    ax.set_title("单份样本的入选频率（CV 易显虚假稳定）", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S17-select")


# ---------- 图 3：S17-iecv（17.3.3 节） ----------

def fig_iecv(seed=2026):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    center_ns = [80, 100, 120, 150, 180, 220, 280, 340, 420, 500, 620, 720]
    beta_true = np.array([0.70, 0.55, -0.50, 0.40, 0.35, -0.30])
    b0_true = -1.65

    X_big = rng.standard_normal((50_000, 6))
    lp_big = b0_true + X_big @ beta_true
    y_big = rng.binomial(1, expit(lp_big)).astype(float)
    c_true = auc_fast(y_big, lp_big)

    centers = []
    for k, n_k in enumerate(center_ns, start=1):
        Xk = rng.standard_normal((n_k, 6))
        yk = rng.binomial(1, expit(b0_true + Xk @ beta_true)).astype(float)
        centers.append((k, Xk, yk))

    recs = []
    for k, X_val, y_val in centers:
        X_tr = np.vstack([c[1] for c in centers if c[0] != k])
        y_tr = np.concatenate([c[2] for c in centers if c[0] != k])
        b_tr, _, _, ok = fit_logit(X_tr, y_tr)
        assert ok, f"中心 {k} 训练集拟合失败"
        lp_val = predict_lp(X_val, b_tr)
        auc_k, c_lo, c_hi, _ = delong_auc_ci(y_val, lp_val)
        sl_k, sl_se = calib_slope(y_val, lp_val)
        sl_lo = sl_k - 1.96 * sl_se
        sl_hi = sl_k + 1.96 * sl_se
        recs.append((k, len(y_val), int(y_val.sum()), auc_k, c_lo, c_hi, sl_k, sl_lo, sl_hi))

    res = pd.DataFrame(
        recs,
        columns=["center", "n", "events", "c", "c_lo", "c_hi", "slope", "sl_lo", "sl_hi"],
    )
    res = res.sort_values(["events", "n"]).reset_index(drop=True)
    res["c_width"] = res["c_hi"] - res["c_lo"]
    res["sl_width"] = res["sl_hi"] - res["sl_lo"]

    small4 = res.iloc[:4]
    large4 = res.iloc[-4:]
    cov_c = int(((res["c_lo"] <= c_true) & (res["c_hi"] >= c_true)).sum())
    cov_s = int(((res["sl_lo"] <= 1.0) & (res["sl_hi"] >= 1.0)).sum())
    print(
        f"[S17-iecv] 12 家模拟中心（总 n={res['n'].sum()}，总事件 {res['events'].sum()} 例，"
        f"零真实异质性，总体真实 c={c_true:.3f}，真实校准斜率=1.00）："
        f"最小 4 家中心（事件 {small4['events'].min()}–{small4['events'].max()} 例）"
        f"c 范围 {small4['c'].min():.3f}–{small4['c'].max():.3f}（95% CI 均宽 {small4['c_width'].mean():.3f}），"
        f"斜率范围 {small4['slope'].min():.2f}–{small4['slope'].max():.2f}（95% CI 均宽 {small4['sl_width'].mean():.2f}）；"
        f"最大 4 家中心（事件 {large4['events'].min()}–{large4['events'].max()} 例）"
        f"c 范围 {large4['c'].min():.3f}–{large4['c'].max():.3f}（95% CI 均宽 {large4['c_width'].mean():.3f}），"
        f"斜率范围 {large4['slope'].min():.2f}–{large4['slope'].max():.2f}（95% CI 均宽 {large4['sl_width'].mean():.2f}）；"
        f"95% CI 覆盖真值中心数：c 为 {cov_c}/12，斜率为 {cov_s}/12  ({time.time() - t0:.1f}s)"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.55), sharey=True)
    y_pos = np.arange(len(res))
    y_labs = [f"中心 {i + 1} ({int(r.events)}/{int(r.n)})" for i, r in res.iterrows()]
    is_small = res.index < 4  # 最小的 4 家中心（事件数约 15–35 例）

    ax = axes[0]
    ax.axvline(c_true, color=sp.INK2, lw=0.95, ls="--")
    for i, r in res.iterrows():
        colr = sp.CONTRAST if is_small[i] else sp.FOCAL
        ax.plot([r.c_lo, r.c_hi], [i, i], color=colr, lw=1.25, zorder=2)
        ax.scatter(r.c, i, s=22, color=colr, zorder=3)
    ax.set_yticks(y_pos, y_labs, fontsize=6.9)
    ax.invert_yaxis()
    ax.set_xlim(max(0.45, res["c_lo"].min() - 0.03), min(1.0, res["c_hi"].max() + 0.03))
    ax.set_xlabel("外部 c 统计量（95% CI）")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"区分度（虚线为总体真值 {c_true:.3f}）", loc="left")

    ax = axes[1]
    ax.axvline(1.0, color=sp.INK2, lw=0.95, ls="--")
    for i, r in res.iterrows():
        colr = sp.CONTRAST if is_small[i] else sp.FOCAL
        ax.plot([r.sl_lo, r.sl_hi], [i, i], color=colr, lw=1.25, zorder=2)
        ax.scatter(r.slope, i, s=22, color=colr, zorder=3)
    ax.set_xlim(max(-0.2, res["sl_lo"].min() - 0.12), min(2.8, res["sl_hi"].max() + 0.12))
    ax.set_xlabel("外部校准斜率（95% CI）")
    ax.grid(axis="y", visible=False)
    ax.set_title("校准斜率（虚线为理想值 1.00）", loc="left")

    # 共享顶部图例，完全不压住任何数据与误差棒
    handles = [
        plt.Line2D([], [], color=sp.CONTRAST, marker="o", ms=4.2, lw=1.3,
                   label=f"较小中心（前 4 家，事件 {int(small4['events'].min())}–{int(small4['events'].max())} 例）"),
        plt.Line2D([], [], color=sp.FOCAL, marker="o", ms=4.2, lw=1.3,
                   label=f"较大中心（后 8 家，事件 {int(res.iloc[4]['events'])}–{int(res.iloc[-1]['events'])} 例）"),
        plt.Line2D([], [], color=sp.INK2, ls="--", lw=0.95, label="模拟真值（无中心间异质性）"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=6.6,
               frameon=False, bbox_to_anchor=(0.52, 0.995), columnspacing=1.2)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    sp.save(fig, OUT / "S17-iecv")


if __name__ == "__main__":
    t0 = time.time()
    fig_split()
    fig_select()
    fig_iecv()
    print(f"[S17] 总耗时 {time.time() - t0:.1f} s，输出目录：{OUT}")
