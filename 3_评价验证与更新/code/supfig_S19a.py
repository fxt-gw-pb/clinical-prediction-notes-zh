"""S19a 第 19 章（19.1–19.8 节）补充图。
在卷目录（3_评价验证与更新/）下运行：
    python3 code/supfig_S19a.py
可通过环境变量 SUPFIG_OUT 指定输出目录（默认 figures/sup）。
只运行模拟图时可加参数 --sim-only（跳过需要读取 gusto1.csv 的 S19a-casemix）。

图中引用的数字在运行时打印，图注以打印结果为准。

S19a-noncollaps  遗漏预测因子的不可折叠性效应与混杂效应（数值积分；19.2.1 节）
S19a-casemix     GUSTO-I：已观测预测因子分布收窄与加宽时区分度变化而校准不变（19.3.3 节）
S19a-mbc         用基于模型的一致性统计量（mbc）拆解病例构成变化与系数失配（模拟；19.7.3 节）
S19a-valsize     验证样本事件数对整体校准、校准斜率与 c 统计量估计精度的影响（模拟；19.8.1 节）
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)
GUSTO_PATH = Path("../src/supp/data/gusto1.csv")
GUSTO_PRED8 = ["AGE", "KILLIP", "HYP", "HRT", "HIG", "DIA", "TTR", "SEX"]


# ---------------------------------------------------------------------------
# 公共数值工具
# ---------------------------------------------------------------------------

def fast_auc(y, score):
    """基于平均秩次的 c 统计量（与 roc_auc_score 等价）。"""
    y = np.asarray(y, dtype=int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(score)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fit_citl(y, lp):
    """固定斜率 b = 1 时估计整体校准截距 a|b=1。"""
    y = np.asarray(y, dtype=float)
    lp = np.asarray(lp, dtype=float)
    a = 0.0
    for _ in range(20):
        p = expit(a + lp)
        h = float(np.sum(p * (1.0 - p)))
        if h < 1e-12:
            return np.nan
        step = float(np.sum(y - p)) / h
        a += step
        if abs(step) < 1e-10:
            break
    return a if np.isfinite(a) and abs(a) < 20 else np.nan


def fit_cal_slope(y, lp):
    """一元 logistic 校准模型 y ~ a + b * lp 的极大似然估计。"""
    y = np.asarray(y, dtype=float)
    lp = np.asarray(lp, dtype=float)
    a, b = 0.0, 1.0
    for _ in range(30):
        p = expit(a + b * lp)
        w = p * (1.0 - p)
        r = y - p
        g0 = float(np.sum(r))
        g1 = float(np.sum(r * lp))
        h00 = float(np.sum(w))
        h01 = float(np.sum(w * lp))
        h11 = float(np.sum(w * lp * lp))
        det = h00 * h11 - h01 * h01
        if det < 1e-12:
            return np.nan, np.nan
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        a += da
        b += db
        if abs(da) < 1e-10 and abs(db) < 1e-10:
            break
    if not (np.isfinite(a) and np.isfinite(b)) or abs(b) > 10:
        return np.nan, np.nan
    return a, b


def fit_logit_matrix(y, X):
    """多变量 logistic 回归（Newton-Raphson，用于大样本与自助法快速拟合）。"""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    beta = np.zeros(X.shape[1])
    for _ in range(25):
        eta = np.clip(X @ beta, -30.0, 30.0)
        p = expit(eta)
        w = p * (1.0 - p)
        g = X.T @ (y - p)
        H = (X * w[:, None]).T @ X
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return beta if np.all(np.isfinite(beta)) and np.max(np.abs(beta)) < 25 else None


# ---------------------------------------------------------------------------
# 图 1：S19a-noncollaps（19.2.1 节末）
# ---------------------------------------------------------------------------

def fig_noncollaps():
    gh_x, gh_w = hermgauss(60)
    nodes = np.sqrt(2.0) * gh_x
    weights = gh_w / np.sqrt(np.pi)

    b_unadj = 1.5
    bz = 1.5
    target = float(np.sum(weights * nodes * expit(b_unadj * nodes)))

    def solve_bxz(r):
        sig = bz * np.sqrt(1.0 - r * r)

        def score(bxz):
            eta = (bxz + r * bz) * nodes[:, None] + sig * nodes[None, :]
            p_x = expit(eta) @ weights
            return float(np.sum(weights * nodes * p_x)) - target

        return brentq(score, -2.0, 6.0)

    rs = np.linspace(-0.30, 0.70, 201)
    b_log = np.array([solve_bxz(r) for r in rs])
    b_lin = b_unadj - bz * rs

    r_eq = brentq(lambda r: solve_bxz(r) - b_unadj, 0.0, 0.6)
    b0 = solve_bxz(0.0)
    b05 = solve_bxz(0.50)
    b_m03 = solve_bxz(-0.30)

    print(
        f"[S19a-noncollaps] 固定未校正系数={b_unadj:.2f}、beta_z={bz:.2f}："
        f"r=-0.30 时条件系数 {b_m03:.2f}（线性 {b_unadj - bz * (-0.30):.2f}）；"
        f"r=0 时 {b0:.2f}（纯不可折叠性 +{b0 - b_unadj:.2f}）；"
        f"抵消平衡点 r={r_eq:.3f}（条件系数 {b_unadj:.2f}，混杂 -{bz * r_eq:.2f}、不可折叠性 +{bz * r_eq:.2f}）；"
        f"r=0.50 时 {b05:.2f}（线性 {b_unadj - 0.5 * bz:.2f}，混杂 -{0.5 * bz:.2f}、不可折叠性 +{b05 - (b_unadj - 0.5 * bz):.2f}）"
    )

    fig, ax = plt.subplots(figsize=(5.9, 3.6))

    # 仅用淡蓝色带标出两线之差（不可折叠性推升），避免与混杂重叠变灰
    ax.fill_between(rs, b_lin, b_log, color=sp.FOCAL, alpha=0.14, label="不可折叠性（分层）效应")

    ax.axvline(0.0, color=sp.LIGHT, lw=0.8, zorder=1)
    ax.axhline(b_unadj, color=sp.INK2, lw=0.95, ls=":", zorder=2)
    ax.text(-0.29, b_unadj + 0.04, "未校正系数 = 1.50", color=sp.INK2, fontsize=7.2, va="bottom")

    ax.plot(rs, b_lin, color=sp.CONTRAST, lw=1.5, ls="--", label="线性模型（仅混杂效应）", zorder=3)
    ax.plot(rs, b_log, color=sp.FOCAL, lw=2.0, label="logistic 模型（混杂与不可折叠性叠加）", zorder=4)

    # 标注三个关键点：r = 0, r_eq, r = 0.50
    key_r = [0.0, r_eq, 0.50]
    key_b = [b0, b_unadj, b05]
    ax.scatter(key_r, key_b, s=26, color=sp.FOCAL, edgecolors="white", linewidth=0.7, zorder=6)

    # r = 0 处的垂直箭头（纯不可折叠性）
    ax.annotate(
        "", xy=(0.0, b0 - 0.03), xytext=(0.0, b_unadj + 0.02),
        arrowprops=dict(arrowstyle="->,head_width=0.18,head_length=0.25", color=sp.FOCAL, lw=1.35),
        zorder=5,
    )
    ax.annotate(
        f"r = 0：纯不可折叠性\n1.50 → {b0:.2f}（+{b0 - b_unadj:.2f}）",
        xy=(0.0, b0), xytext=(0.11, 2.34),
        fontsize=7.2, color=sp.FOCAL,
        arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.75, shrinkA=2, shrinkB=4),
    )

    # r ≈ 0.33 平衡点：并排展示混杂向下 (-0.49) 与不可折叠性向上 (+0.49) 精确抵消
    b_lin_eq = b_unadj - r_eq * bz
    ax.annotate(
        "", xy=(r_eq - 0.011, b_lin_eq + 0.02), xytext=(r_eq - 0.011, b_unadj - 0.03),
        arrowprops=dict(arrowstyle="->,head_width=0.15,head_length=0.20", color=sp.CONTRAST, lw=1.15),
        zorder=5,
    )
    ax.annotate(
        "", xy=(r_eq + 0.011, b_unadj - 0.03), xytext=(r_eq + 0.011, b_lin_eq + 0.02),
        arrowprops=dict(arrowstyle="->,head_width=0.15,head_length=0.20", color=sp.FOCAL, lw=1.15),
        zorder=5,
    )
    ax.annotate(
        f"r = {r_eq:.2f}：两效应抵消\n混杂 (-{r_eq * bz:.2f}) 与不可折叠性 (+{r_eq * bz:.2f})",
        xy=(r_eq, b_unadj), xytext=(0.37, 1.94),
        fontsize=7.1, color=sp.INK,
        arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.75, shrinkA=2, shrinkB=4),
    )

    # r = 0.50 处并排上下箭头（混杂压低 vs 不可折叠性推升）
    b_lin05 = b_unadj - 0.50 * bz
    ax.annotate(
        "", xy=(0.489, b_lin05 + 0.02), xytext=(0.489, b_unadj - 0.02),
        arrowprops=dict(arrowstyle="->,head_width=0.16,head_length=0.22", color=sp.CONTRAST, lw=1.25),
        zorder=5,
    )
    ax.annotate(
        "", xy=(0.511, b05 - 0.03), xytext=(0.511, b_lin05 + 0.02),
        arrowprops=dict(arrowstyle="->,head_width=0.16,head_length=0.22", color=sp.FOCAL, lw=1.25),
        zorder=5,
    )
    ax.annotate(
        f"r = 0.50：混杂 (-{0.50 * bz:.2f}) 强于\n不可折叠性 (+{b05 - b_lin05:.2f}) → {b05:.2f}",
        xy=(0.50, b05), xytext=(0.24, 0.43),
        fontsize=7.1, color=sp.INK,
        arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.75, shrinkA=2, shrinkB=4),
    )

    ax.set_xlim(-0.32, 0.73)
    ax.set_ylim(0.28, 2.72)
    ax.set_xlabel("预测因子 x 与遗漏预测因子 z 的相关系数 r")
    ax.set_ylabel("校正 z 后 x 的条件回归系数")
    ax.set_title("遗漏强预测因子（z 的系数为 1.5）时，不可折叠性与混杂的共同作用", loc="left")
    ax.legend(loc="lower left", fontsize=7.0, handlelength=1.8)
    fig.tight_layout()
    sp.save(fig, OUT / "S19a-noncollaps")


# ---------------------------------------------------------------------------
# 图 2：S19a-casemix（19.3.3 节末，基于原书 GUSTO-I 数据）
# ---------------------------------------------------------------------------

def _encode_gusto_design(df):
    """构造 8 因子设计矩阵（KILLIP 按 1–4 分类设 3 个哑变量，其余 7 个按连续或 0/1）。"""
    killip_raw = df["KILLIP"]
    if killip_raw.dtype == object:
        roman = {"I": 1, "II": 2, "III": 3, "IV": 4}
        killip = killip_raw.astype(str).str.strip().map(lambda s: roman.get(s.upper(), s))
        killip = pd.to_numeric(killip, errors="coerce")
    else:
        killip = pd.to_numeric(killip_raw, errors="coerce")

    X = pd.DataFrame(index=df.index)
    X["const"] = 1.0
    X["AGE"] = pd.to_numeric(df["AGE"], errors="coerce")
    X["KILLIP2"] = (killip == 2).astype(float)
    X["KILLIP3"] = (killip == 3).astype(float)
    X["KILLIP4"] = (killip == 4).astype(float)
    for col in ["HYP", "HRT", "HIG", "DIA", "TTR", "SEX"]:
        X[col] = pd.to_numeric(df[col], errors="coerce")
    y = pd.to_numeric(df["DAY30"], errors="coerce")
    return X, y, killip


def _decile_calibration(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True).mean()
    return g["p"].to_numpy(), g["y"].to_numpy()


def plot_casemix_from_df(df, out_stem, seed=2019):
    """给定含 DAY30 与 8 个预测因子的 DataFrame，绘制 2x3 病例构成对照图并打印关键数字。"""
    orig_cols = list(df.columns)
    df = df.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    print(f"[S19a-casemix] 原始列名（{len(orig_cols)} 列）：{orig_cols}")

    needed = ["DAY30"] + GUSTO_PRED8
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"GUSTO-I 缺少所需列：{missing}")

    X_all, y_all, killip_all = _encode_gusto_design(df)
    valid_mask = X_all.notna().all(axis=1) & y_all.notna() & killip_all.notna()
    X_all = X_all.loc[valid_mask].reset_index(drop=True)
    y_all = y_all.loc[valid_mask].astype(int).reset_index(drop=True)
    killip_all = killip_all.loc[valid_mask].astype(int).reset_index(drop=True)
    age_all = X_all["AGE"].to_numpy()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y_all))
    half = len(y_all) // 2
    dev_idx, val_idx = perm[:half], perm[half:]

    model = sm.Logit(y_all.iloc[dev_idx], X_all.iloc[dev_idx]).fit(disp=0, maxiter=100)
    lp_val = (X_all.iloc[val_idx] @ model.params).to_numpy()
    p_val = expit(lp_val)
    y_val = y_all.iloc[val_idx].to_numpy()
    age_val = age_all[val_idx]
    kil_val = killip_all.iloc[val_idx].to_numpy()

    # 三种仅依赖已观测预测因子 X（AGE、KILLIP）的验证病例构成
    m_homo = (age_val >= 55) & (age_val <= 70) & (kil_val == 1)
    m_full = np.ones(len(val_idx), dtype=bool)
    is_extreme = (age_val < 55) | (age_val >= 75) | (kil_val >= 2)
    m_hetero = is_extreme | (rng.random(len(val_idx)) < 0.15)

    groups = [
        ("较同质子集（55–70 岁且 Killip 1 级）", m_homo, sp.CONTRAST),
        ("全谱验证集（完整验证半集）", m_full, sp.FOCAL),
        ("较异质子集（两端抽样加宽）", m_hetero, sp.GREEN),
    ]

    stats = []
    max_dec = 0.0
    for title, mask, colr in groups:
        lp_g, p_g, y_g = lp_val[mask], p_val[mask], y_val[mask]
        citl = fit_citl(y_g, lp_g)
        a_free, slope = fit_cal_slope(y_g, lp_g)
        c_stat = roc_auc_score(y_g, lp_g)
        px, py = _decile_calibration(y_g, p_g)
        max_dec = max(max_dec, float(px.max()), float(py.max()))
        stats.append(dict(
            title=title, colr=colr, n=int(mask.sum()), ev=int(y_g.sum()),
            rate=float(y_g.mean()), sd_lp=float(lp_g.std(ddof=1)),
            citl=citl, a_free=a_free, slope=slope, c=c_stat,
            lp=lp_g, p=p_g, px=px, py=py,
        ))

    dev_lp = (X_all.iloc[dev_idx] @ model.params).to_numpy()
    dev_c = roc_auc_score(y_all.iloc[dev_idx], dev_lp)
    summary_parts = [
        f"{s['title'].split('（')[0]}: n={s['n']}, 死亡={s['ev']}({s['rate']:.1%}), "
        f"SD(lp)={s['sd_lp']:.2f}, a|b=1={s['citl']:+.2f}, b={s['slope']:.2f}, c={s['c']:.3f}"
        for s in stats
    ]
    print(
        f"[S19a-casemix] 完整样本 n={len(y_all)}（开发 {len(dev_idx)}，表观 c={dev_c:.3f}；验证半集 {len(val_idx)}）| "
        + "；".join(summary_parts)
    )

    # 统一坐标轴范围
    lp_lo = float(np.quantile(lp_val, 0.003)) - 0.3
    lp_hi = float(np.quantile(lp_val, 0.997)) + 0.4
    p_lim = min(0.50, max(0.35, np.ceil(max_dec * 20) / 20 + 0.04))

    fig, axes = plt.subplots(
        2, 3, figsize=(6.9, 4.4),
        gridspec_kw={"height_ratios": [0.78, 1.22], "hspace": 0.38, "wspace": 0.24},
    )

    bins = np.linspace(lp_lo, lp_hi, 32)
    ymax_hist = 0.0
    for j, s in enumerate(stats):
        ax = axes[0, j]
        counts, _, _ = ax.hist(
            s["lp"], bins=bins, density=True,
            color=s["colr"], alpha=0.58, edgecolor="white", linewidth=0.4,
        )
        ymax_hist = max(ymax_hist, float(counts.max()))

    for j, s in enumerate(stats):
        ax_top = axes[0, j]
        ax_top.set_xlim(lp_lo, lp_hi)
        ax_top.set_ylim(0, ymax_hist * 1.20)
        ax_top.text(
            0.97, 0.92,
            f"SD(lp) = {s['sd_lp']:.2f}\nn = {s['n']:,}",
            transform=ax_top.transAxes, ha="right", va="top",
            fontsize=7.0, color=sp.INK,
            bbox=dict(fc="white", ec="none", alpha=0.82, pad=1.5),
        )
        short_titles = ["较同质子集\n55–70 岁、Killip 1 级", "全谱验证集\n完整验证半集", "较异质子集\n两端抽样加宽"]
        ax_top.set_title(short_titles[j], loc="left", fontsize=8.0)
        ax_top.set_xlabel("线性预测子 lp", fontsize=7.5)
        if j == 0:
            ax_top.set_ylabel("概率密度", fontsize=7.5)
        else:
            ax_top.set_yticklabels([])

        ax_bot = axes[1, j]
        ax_bot.plot([0, p_lim], [0, p_lim], color=sp.INK2, ls="--", lw=0.85, zorder=1)
        lp_grid = np.linspace(np.quantile(s["lp"], 0.01), np.quantile(s["lp"], 0.99), 120)
        ax_bot.plot(expit(lp_grid), expit(s["a_free"] + s["slope"] * lp_grid),
                    color=s["colr"], lw=1.5, zorder=2)
        ax_bot.scatter(s["px"], s["py"], s=20, color=s["colr"], edgecolors="white", linewidth=0.5, zorder=3)
        ax_bot.set_xlim(0, p_lim)
        ax_bot.set_ylim(0, p_lim)
        ax_bot.set_aspect("equal", adjustable="box")
        ax_bot.text(
            0.04, 0.95,
            f"a|b=1 = {s['citl']:+.2f}\n斜率 b = {s['slope']:.2f}\nc = {s['c']:.3f}",
            transform=ax_bot.transAxes, ha="left", va="top",
            fontsize=7.2, color=sp.INK,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.8),
        )
        ax_bot.set_xlabel("预测 30 天死亡风险", fontsize=7.5)
        if j == 0:
            ax_bot.set_ylabel("观测死亡比例", fontsize=7.5)
        else:
            ax_bot.set_yticklabels([])

    sp.save(fig, out_stem)


def fig_casemix(seed=2019):
    try:
        df = pd.read_csv(GUSTO_PATH)
    except (FileNotFoundError, PermissionError, OSError) as exc:
        print(f"[S19a-casemix] 未能读取 {GUSTO_PATH}（{type(exc).__name__}），已跳过；请在本机运行以生成该图。")
        return False
    plot_casemix_from_df(df, OUT / "S19a-casemix", seed=seed)
    return True


# ---------------------------------------------------------------------------
# 图 3：S19a-mbc（19.7.3 节末，纯模拟）
# ---------------------------------------------------------------------------

def fig_mbc(seed=2019, n_dev=5000, n_val=5000, B_boot=100, M_mbc=200):
    rng = np.random.default_rng(seed)
    sds = np.arange(1.0, 0.05, -0.1)  # 1.0, 0.9, ..., 0.1（同 19.5.2 节）
    sd_xsum = float(np.sqrt(np.sum(sds ** 2)))
    beta_true = np.full(10, 0.76)

    # 1. 开发集建模与自助法内部验证
    X_dev = rng.normal(0.0, sds, (n_dev, 10))
    y_dev = rng.binomial(1, expit(X_dev @ beta_true))
    Xd = np.column_stack([np.ones(n_dev), X_dev])
    b_dev = fit_logit_matrix(y_dev, Xd)
    c_app = fast_auc(y_dev, Xd @ b_dev)

    opts = []
    for _ in range(B_boot):
        idx = rng.integers(0, n_dev, n_dev)
        bb = fit_logit_matrix(y_dev[idx], Xd[idx])
        if bb is not None:
            opts.append(fast_auc(y_dev[idx], Xd[idx] @ bb) - fast_auc(y_dev, Xd @ bb))
    c_int = c_app - float(np.mean(opts))

    def eval_scenario(X_val, y_val):
        Xv = np.column_stack([np.ones(len(y_val)), X_val])
        lp_v = Xv @ b_dev
        p_v = expit(lp_v)
        c_ext = fast_auc(y_val, lp_v)
        mbc_vals = [fast_auc(rng.binomial(1, p_v), lp_v) for _ in range(M_mbc)]
        mbc = float(np.mean(mbc_vals))
        b_ref = fit_logit_matrix(y_val, Xv)
        c_ref = fast_auc(y_val, Xv @ b_ref)
        slope = fit_cal_slope(y_val, lp_v)[1]
        return mbc, c_ext, c_ref, slope

    # 情境 A：病例构成变窄（仅按已观测 X 筛选较同质人群），真实系数完全不变
    X_pool = rng.normal(0.0, sds, (n_val * 4, 10))
    keep = np.abs(X_pool.sum(axis=1) / sd_xsum) < 1.18
    X_valA = X_pool[keep][:n_val]
    y_valA = rng.binomial(1, expit(X_valA @ beta_true))
    mbcA, extA, refA, slA = eval_scenario(X_valA, y_valA)

    # 情境 B：病例构成不变，预测因子真实系数失配（奇数项 *0.25，偶数项 *1.5，同 19.5.2 节）
    X_valB = rng.normal(0.0, sds, (n_val, 10))
    mult = np.array([0.25, 1.5] * 5)
    y_valB = rng.binomial(1, expit(X_valB @ (beta_true * mult)))
    mbcB, extB, refB, slB = eval_scenario(X_valB, y_valB)

    print(
        f"[S19a-mbc] 开发集 n={n_dev}（表观 c={c_app:.3f}，内部验证 c={c_int:.3f}）|"
        f" 情境 A（病例构成变窄、系数不变，n={n_val}）：mbc={mbcA:.3f}，外部验证={extA:.3f}，重拟合={refA:.3f}，"
        f"校准斜率={slA:.2f}（病例构成贡献 {mbcA - c_int:+.3f}，系数贡献 {extA - mbcA:+.3f}）|"
        f" 情境 B（病例构成不变、系数失配，n={n_val}）：mbc={mbcB:.3f}，外部验证={extB:.3f}，重拟合={refB:.3f}，"
        f"校准斜率={slB:.2f}（病例构成贡献 {mbcB - c_int:+.3f}，系数贡献 {extB - mbcB:+.3f}）"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.35), sharey=True)
    xs = np.array([0, 1, 2, 3])
    xlabels = ["内部验证", "模型参照值\n(mbc)", "实际外部\n验证", "验证集\n重拟合"]

    panels = [
        (
            axes[0],
            "情境 A：病例构成变窄，系数不变",
            [c_int, mbcA, extA, refA],
            f"病例构成贡献\n{mbcA - c_int:+.3f}",
            f"系数贡献\n{extA - mbcA:+.3f}",
            "A",
        ),
        (
            axes[1],
            "情境 B：病例构成不变，系数失配",
            [c_int, mbcB, extB, refB],
            f"病例构成贡献\n{mbcB - c_int:+.3f}",
            f"系数贡献\n{extB - mbcB:+.3f}",
            "B",
        ),
    ]

    ymin, ymax = 0.685, 0.855
    for idx_p, (ax, title, vals, lab_cm, lab_cf, tag) in enumerate(panels):
        # 水平辅助虚线标出内部验证与 mbc 标尺
        ax.axhline(vals[0], color=sp.LIGHT, lw=0.8, ls=":", zorder=1)
        ax.axhline(vals[1], color=sp.FOCAL, lw=0.75, ls="--", alpha=0.45, zorder=1)

        # 分段着色：0->1 蓝（病例构成），1->2 橙（系数差异），2->3 绿虚线（重拟合）
        ax.plot(xs[0:2], vals[0:2], color=sp.FOCAL, lw=2.2, zorder=3,
                label="内部验证 → mbc（病例构成）" if idx_p == 0 else None)
        ax.plot(xs[1:3], vals[1:3], color=sp.CONTRAST, lw=2.2, zorder=3,
                label="mbc → 外部验证（系数差异）" if idx_p == 0 else None)
        ax.plot(xs[2:4], vals[2:4], color=sp.GREEN, lw=1.8, ls="--", zorder=3,
                label="外部验证 → 重拟合（验证集上限）" if idx_p == 0 else None)

        dot_colors = [sp.INK2, sp.FOCAL, sp.CONTRAST, sp.GREEN]
        ax.scatter(xs, vals, s=42, color=dot_colors, edgecolors="white", linewidth=0.8, zorder=4)

        # 数值标签（避免压线）
        if tag == "A":
            offsets = [(0, 9), (0, -14), (0, -14), (0, 9)]
        else:
            offsets = [(0, 9), (0, 9), (0, -14), (0, 9)]
        for x0, y0, (dx, dy), dc in zip(xs, vals, offsets, dot_colors):
            va = "bottom" if dy > 0 else "top"
            ax.annotate(
                f"{y0:.3f}", xy=(x0, y0), xytext=(dx, dy), textcoords="offset points",
                ha="center", va=va, fontsize=7.4, fontweight="bold", color=dc,
            )

        # 拆解箭头与文字（箭头置于端点正上方，完全不与斜线交叉）
        if tag == "A":
            ax.annotate(
                "", xy=(1.00, vals[1] + 0.005), xytext=(1.00, vals[0] - 0.002),
                arrowprops=dict(arrowstyle="->,head_width=0.18,head_length=0.22", color=sp.FOCAL, lw=1.35),
                zorder=5,
            )
            ax.text(1.09, 0.5 * (vals[0] + vals[1]) + 0.002, lab_cm, color=sp.FOCAL,
                    fontsize=7.2, ha="left", va="center")
            ax.text(1.55, vals[1] + 0.010, lab_cf, color=sp.CONTRAST,
                    fontsize=7.0, ha="center", va="bottom")
        else:
            ax.text(0.50, vals[0] - 0.015, lab_cm, color=sp.FOCAL,
                    fontsize=7.0, ha="center", va="top")
            ax.annotate(
                "", xy=(2.00, vals[2] + 0.005), xytext=(2.00, vals[1] - 0.002),
                arrowprops=dict(arrowstyle="->,head_width=0.18,head_length=0.22", color=sp.CONTRAST, lw=1.35),
                zorder=5,
            )
            ax.text(1.91, 0.5 * (vals[1] + vals[2]) + 0.020, lab_cf, color=sp.CONTRAST,
                    fontsize=7.2, ha="right", va="center")
            ax.text(2.68, 0.5 * (vals[2] + vals[3]) - 0.014, "重拟合恢复", color=sp.GREEN,
                    fontsize=7.0, ha="left", va="center")

        ax.set_xticks(xs, xlabels, fontsize=7.4)
        ax.set_xlim(-0.35, 3.45)
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontsize=8.4)

    axes[0].set_ylabel("c 统计量")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3,
        bbox_to_anchor=(0.52, -0.01), fontsize=7.1, frameon=False, columnspacing=1.3,
    )
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    sp.save(fig, OUT / "S19a-mbc")


# ---------------------------------------------------------------------------
# 图 4：S19a-valsize（19.8.1 节末，纯模拟）
# ---------------------------------------------------------------------------

def fig_valsize(seed=2019, reps=1000):
    rng = np.random.default_rng(seed)
    sds = np.arange(1.0, 0.05, -0.1)  # 1.0, 0.9, ..., 0.1
    sd_lp = float(0.76 * np.sqrt(np.sum(sds ** 2)))  # 1.4912，对应 50% 发生率时真 c = 0.812

    z_ref = rng.normal(0.0, sd_lp, 500_000)
    a10 = brentq(lambda a: float(expit(a + z_ref).mean()) - 0.10, -5.0, 0.0)
    c_true_50 = fast_auc(rng.binomial(1, expit(z_ref)), z_ref)
    c_true_10 = fast_auc(rng.binomial(1, expit(a10 + z_ref)), a10 + z_ref)

    events = [25, 50, 100, 150, 200, 300, 400, 500]
    results = {}

    for inc, a0 in [(0.50, 0.0), (0.10, a10)]:
        rows = []
        for ev in events:
            n = int(round(ev / inc))
            a_list, b_list, c_list = [], [], []
            for _ in range(reps):
                lp = rng.normal(a0, sd_lp, n)
                y = rng.binomial(1, expit(lp))
                if y.sum() < 2 or y.sum() > n - 2:
                    continue
                a_hat = fit_citl(y, lp)
                _, b_hat = fit_cal_slope(y, lp)
                if np.isfinite(a_hat) and np.isfinite(b_hat):
                    a_list.append(a_hat)
                    b_list.append(b_hat)
                    c_list.append(fast_auc(y, lp))
            a_arr = np.asarray(a_list)
            b_arr = np.asarray(b_list)
            c_arr = np.asarray(c_list)
            rows.append(dict(
                events=ev, n=n, k=len(b_arr),
                hw_a=1.96 * float(a_arr.std(ddof=1)),
                hw_b=1.96 * float(b_arr.std(ddof=1)),
                hw_c=1.96 * float(c_arr.std(ddof=1)),
                mean_b=float(b_arr.mean()),
            ))
        results[inc] = pd.DataFrame(rows)

    def _pick(inc, ev):
        row = results[inc].loc[results[inc]["events"] == ev].iloc[0]
        return row

    r50_50, r50_100, r50_200, r50_500 = (_pick(0.50, e) for e in (50, 100, 200, 500))
    r10_50, r10_100, r10_200, r10_500 = (_pick(0.10, e) for e in (50, 100, 200, 500))
    print(
        f"[S19a-valsize] 重复 {reps} 次（真 c：50% 时 {c_true_50:.3f}，10% 时 {c_true_10:.3f}）|"
        f" 50% 发生率 95%CI 半宽（a|b=1 / 斜率 b / c）："
        f"50 事件 {r50_50.hw_a:.2f}/{r50_50.hw_b:.2f}/{r50_50.hw_c:.3f}（斜率均值 {r50_50.mean_b:.2f}），"
        f"100 事件 {r50_100.hw_a:.2f}/{r50_100.hw_b:.2f}/{r50_100.hw_c:.3f}，"
        f"200 事件 {r50_200.hw_a:.2f}/{r50_200.hw_b:.2f}/{r50_200.hw_c:.3f}，"
        f"500 事件 {r50_500.hw_a:.2f}/{r50_500.hw_b:.2f}/{r50_500.hw_c:.3f} |"
        f" 10% 发生率："
        f"50 事件 {r10_50.hw_a:.2f}/{r10_50.hw_b:.2f}/{r10_50.hw_c:.3f}（斜率均值 {r10_50.mean_b:.2f}），"
        f"100 事件 {r10_100.hw_a:.2f}/{r10_100.hw_b:.2f}/{r10_100.hw_c:.3f}，"
        f"200 事件 {r10_200.hw_a:.2f}/{r10_200.hw_b:.2f}/{r10_200.hw_c:.3f}，"
        f"500 事件 {r10_500.hw_a:.2f}/{r10_500.hw_b:.2f}/{r10_500.hw_c:.3f}"
    )

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.75))
    specs = [
        ("hw_a", "整体校准 a|b = 1", 0.80, "95% 置信区间半宽"),
        ("hw_b", "校准斜率 b", 0.88, None),
        ("hw_c", "区分度 c 统计量", 0.135, None),
    ]

    for j, (col, title, ytop, ylab) in enumerate(specs):
        ax = axes[j]
        for inc, lab, colr, mk in [
            (0.50, "发生率 50%（N = 2E）", sp.CONTRAST, "o"),
            (0.10, "发生率 10%（N = 10E）", sp.FOCAL, "s"),
        ]:
            df_r = results[inc]
            ax.plot(df_r["events"], df_r[col], color=colr, marker=mk, ms=3.4, lw=1.5, label=lab)

        ax.axvline(100, color=sp.INK2, ls="--", lw=0.85, zorder=1)
        ax.axvline(200, color=sp.LIGHT, ls="--", lw=0.85, zorder=1)
        ax.text(106, ytop * 0.96, "100", color=sp.INK2, fontsize=6.8, va="top", ha="left")
        ax.text(206, ytop * 0.96, "200", color=sp.INK2, fontsize=6.8, va="top", ha="left")

        ax.set_xlim(0, 525)
        ax.set_ylim(0, ytop)
        ax.set_xticks([0, 100, 200, 300, 400, 500])
        ax.set_xlabel("验证集事件数 E")
        if ylab:
            ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontsize=8.3)
        if j == 0:
            ax.legend(loc="upper right", fontsize=6.6, bbox_to_anchor=(1.0, 0.85),
                      frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)

    fig.tight_layout()
    sp.save(fig, OUT / "S19a-valsize")


def main():
    parser = argparse.ArgumentParser(description="生成第 19 章（19.1–19.8 节）补充图")
    parser.add_argument("--sim-only", action="store_true", help="仅运行纯模拟图，跳过读取 gusto1.csv")
    args = parser.parse_args()

    fig_noncollaps()
    if not args.sim_only:
        fig_casemix()
    else:
        print("[S19a-casemix] 已启用 --sim-only，跳过读取 gusto1.csv。")
    fig_mbc()
    fig_valsize()


if __name__ == "__main__":
    main()
