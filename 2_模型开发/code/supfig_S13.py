"""S13 第 13 章补充图。在卷目录（2_模型开发/）下运行：
    python3 code/supfig_S13.py
或指定输出目录：
    SUPFIG_OUT=/path/to/out python3 supfig_S13.py
图中引用的数字在运行时打印，图注以打印结果为准。

S13-heur-contour  启发式收缩因子 s = (chi2 - df) / chi2 的等高线及 sample4 两模型位置（13.2.2 节）
S13-firth-sep     完全分离与非分离稀疏数据下的标准剖面对数似然与 Firth 惩罚剖面对数似然（13.3.5 节）
S13-pen-geom      L2、弹性网与 L1 的约束域几何及强相关预测因子下的分组效应（13.5.1 节）
S13-slope-var     小样本与较大样本中各收缩方法在独立验证集上的校准斜率抽样分布（13.6 节）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def _fit_logit_mle(X, y, max_iter=30, tol=1e-8):
    """牛顿迭代拟合无惩罚 logistic 回归，返回 (beta, lr_chi2, converged)。"""
    n, p = X.shape
    Xd = np.column_stack([np.ones(n), X])
    ybar = np.clip(float(np.mean(y)), 1e-6, 1.0 - 1e-6)
    beta = np.zeros(p + 1)
    beta[0] = np.log(ybar / (1.0 - ybar))
    llnull = n * (ybar * np.log(ybar) + (1.0 - ybar) * np.log(1.0 - ybar))

    def loglik(b):
        eta = np.clip(Xd @ b, -30.0, 30.0)
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)))

    ll = loglik(beta)
    converged = False
    for _ in range(max_iter):
        eta = np.clip(Xd @ beta, -30.0, 30.0)
        prob = expit(eta)
        w = prob * (1.0 - prob) + 1e-12
        grad = Xd.T @ (y - prob)
        H = (Xd.T * w) @ Xd
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            return None, np.nan, False
        if not np.all(np.isfinite(step)):
            return None, np.nan, False
        alpha = 1.0
        while alpha > 1e-4:
            cand = beta + alpha * step
            ll_new = loglik(cand)
            if ll_new >= ll - 1e-10:
                beta, ll = cand, ll_new
                break
            alpha *= 0.5
        if np.max(np.abs(alpha * step)) < tol:
            converged = True
            break
    lr_chi2 = 2.0 * (ll - llnull)
    return beta, lr_chi2, converged


def _fit_ridge_path(X, y, lams):
    """热启动牛顿迭代求解平均负对数似然 + 0.5*lam*||b||_2^2 路径（截距不惩罚）。"""
    n, p = X.shape
    Xd = np.column_stack([np.ones(n), X])
    ybar = np.clip(float(y.mean()), 1e-6, 1.0 - 1e-6)
    b = np.zeros(p + 1)
    b[0] = np.log(ybar / (1.0 - ybar))
    P = np.eye(p + 1)
    P[0, 0] = 0.0
    out = np.empty((len(lams), p + 1))
    for k, lam in enumerate(lams):
        for _ in range(15):
            eta = np.clip(Xd @ b, -30.0, 30.0)
            pr = expit(eta)
            w = np.maximum(pr * (1.0 - pr), 1e-8)
            g = (Xd.T @ (pr - y)) / n + lam * (P @ b)
            H = ((Xd.T * w) @ Xd) / n + lam * P
            step = np.linalg.solve(H, g)
            b -= step
            if np.max(np.abs(step)) < 1e-7:
                break
        out[k] = b
    return out


def _fit_enet_path(X, y, lams, alpha=1.0):
    """热启动 IRLS + 坐标下降求解平均负对数似然 + lam*[(1-a)/2*||b||_2^2 + a*||b||_1]。"""
    n, p = X.shape
    ybar = np.clip(float(y.mean()), 1e-6, 1.0 - 1e-6)
    b0 = float(np.log(ybar / (1.0 - ybar)))
    b = np.zeros(p)
    out = np.empty((len(lams), p + 1))
    cols = [X[:, j] for j in range(p)]
    cols_sq = [c * c for c in cols]

    for k, lam in enumerate(lams):
        l1 = alpha * lam
        l2 = (1.0 - alpha) * lam
        for _ in range(15):
            eta = np.clip(b0 + X @ b, -30.0, 30.0)
            pr = expit(eta)
            w = np.maximum(pr * (1.0 - pr), 1e-6)
            wr = y - pr
            w_sum = float(w.sum())
            b0_old, b_old = b0, b.copy()
            for _ in range(8):
                max_chg = 0.0
                db0 = float(wr.sum()) / w_sum
                b0 += db0
                wr -= w * db0
                if abs(db0) > max_chg:
                    max_chg = abs(db0)
                for j in range(p):
                    xj = cols[j]
                    aj = float(np.dot(w, cols_sq[j])) / n
                    cj = float(np.dot(wr, xj)) / n + aj * b[j]
                    denom = aj + l2
                    if denom > 1e-12:
                        if cj > l1:
                            bj_new = (cj - l1) / denom
                        elif cj < -l1:
                            bj_new = (cj + l1) / denom
                        else:
                            bj_new = 0.0
                    else:
                        bj_new = 0.0
                    diff = bj_new - b[j]
                    if diff != 0.0:
                        wr -= (w * xj) * diff
                        b[j] = bj_new
                        if abs(diff) > max_chg:
                            max_chg = abs(diff)
                if max_chg < 1e-5:
                    break
            if max(abs(b0 - b0_old), float(np.max(np.abs(b - b_old)))) < 1e-5:
                break
        out[k, 0] = b0
        out[k, 1:] = b
    return out


def _cv_penalized_logit(X, y, lams, path_fn, cv_splits):
    """按分层交叉验证的二项偏差最小化选择最优 lambda 并重拟合。"""
    dev = np.zeros(len(lams))
    for tr, va in cv_splits:
        B_path = path_fn(X[tr], y[tr], lams)
        eta_va = np.clip(B_path[:, 0:1] + B_path[:, 1:] @ X[va].T, -30.0, 30.0)
        dev += np.sum(np.logaddexp(0.0, eta_va) - y[va][None, :] * eta_va, axis=1)
    best_idx = int(np.argmin(dev))
    return path_fn(X, y, lams[: best_idx + 1])[-1]


def _cal_slope_safe(y_val, lp_val, max_iter=25, tol=1e-7):
    """中心化 lp 后用带回溯牛顿法求独立验证集上的校准斜率 b：logit P(Y=1) = a + b*lp。"""
    if np.std(lp_val) < 1e-6:
        return np.nan
    lp_c = lp_val - float(np.mean(lp_val))
    ybar = np.clip(float(np.mean(y_val)), 1e-6, 1.0 - 1e-6)
    a, b = float(np.log(ybar / (1.0 - ybar))), 0.5

    def loglik(a_, b_):
        e = np.clip(a_ + b_ * lp_c, -30.0, 30.0)
        return float(np.sum(y_val * e - np.logaddexp(0.0, e)))

    cur = loglik(a, b)
    for _ in range(max_iter):
        e = np.clip(a + b * lp_c, -30.0, 30.0)
        p = expit(e)
        w = p * (1.0 - p) + 1e-12
        r = y_val - p
        g0 = float(np.sum(r))
        g1 = float(np.dot(r, lp_c))
        h00 = float(np.sum(w))
        h01 = float(np.dot(w, lp_c))
        h11 = float(np.dot(w, lp_c * lp_c))
        det = h00 * h11 - h01 * h01
        if det <= 1e-12:
            return np.nan
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        step = 1.0
        while step > 1e-4:
            cand = loglik(a + step * da, b + step * db)
            if cand >= cur - 1e-10:
                a += step * da
                b += step * db
                cur = cand
                break
            step *= 0.5
        if max(abs(step * da), abs(step * db)) < tol:
            break
    return b if np.isfinite(b) else np.nan


def fig_heur_contour():
    """13.2.2 节：启发式收缩因子 s = (chi2 - df) / chi2 等高线图 + sample4 两模型点。"""
    chi2 = np.linspace(10.0, 200.0, 400)
    df = np.linspace(1.0, 30.0, 300)
    C, D = np.meshgrid(chi2, df)
    S = (C - D) / C

    fig, ax = plt.subplots(figsize=(6.2, 3.35))

    levels_fill = [0.0, 0.50, 0.70, 0.80, 0.90, 0.95, 1.00]
    S_valid = np.ma.masked_where(S < 0, S)
    cf = ax.contourf(C, D, S_valid, levels=levels_fill, cmap="viridis", alpha=0.22)
    cbar = fig.colorbar(cf, ax=ax, pad=0.02, aspect=26)
    cbar.set_label("启发式收缩因子 s", fontsize=7.5)
    cbar.set_ticks([0.0, 0.50, 0.70, 0.80, 0.90, 0.95, 1.00])
    cbar.ax.tick_params(labelsize=7)

    # 灰底斜线标出 chi2 <= df（s <= 0）区域
    ax.fill_between(chi2, np.minimum(chi2, 30.0), 30.0, where=(chi2 <= 30.0),
                    color="#E8E7E2", hatch="///", edgecolor=sp.LIGHT, linewidth=0.4, zorder=2)
    ax.plot([10.0, 30.0], [10.0, 30.0], color=sp.INK2, lw=0.9, ls=":", zorder=3)
    ax.text(11.8, 25.5, "s <= 0\n(信号未\n超噪声)", fontsize=6.3, color=sp.INK2,
            ha="left", va="center", bbox=dict(fc="#F6F5F2", ec="none", pad=1.2), zorder=5)

    contour_specs = [
        (0.50, 56.0, 28.0, "s = 0.50"),
        (0.70, 93.0, 27.9, "s = 0.70"),
        (0.80, 140.0, 28.0, "s = 0.80"),
        (0.90, 179.0, 17.9, "s = 0.90"),
        (0.95, 179.0, 8.95, "s = 0.95"),
    ]
    for s_val, lx, ly, lab in contour_specs:
        x_end = min(200.0, 30.0 / (1.0 - s_val))
        xs = np.array([10.0, x_end])
        ys = (1.0 - s_val) * xs
        lw = 1.15 if s_val in (0.80, 0.90) else 0.85
        ax.plot(xs, ys, color=sp.INK2, lw=lw, ls="--" if s_val in (0.50, 0.70) else "-", alpha=0.85, zorder=3)
        ax.text(lx, ly, lab, fontsize=6.8, color=sp.INK, ha="center", va="center",
                bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0), zorder=4)

    # 原书 13.2.2 节 sample4 两个模型位置
    p8 = (62.6, 8.0)
    p17 = (73.5, 17.0)
    s8 = (p8[0] - p8[1]) / p8[0]
    s17 = (p17[0] - p17[1]) / p17[0]

    ax.annotate("", xy=(p17[0] - 1.2, p17[1] - 0.9), xytext=(p8[0] + 1.2, p8[1] + 0.9),
                arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.32",
                                color=sp.INK, lw=1.05, ls="-"), zorder=5)
    ax.scatter([p8[0]], [p8[1]], s=44, color=sp.FOCAL, edgecolor="white", linewidth=0.9, zorder=6)
    ax.scatter([p17[0]], [p17[1]], s=44, color=sp.CONTRAST, edgecolor="white", linewidth=0.9, zorder=6)

    ax.annotate(f"sample4：8 因子模型\n$\\chi^2 = 62.6$，df = 8，s = {s8:.2f}",
                xy=p8, xytext=(105.0, 2.2), fontsize=6.9, color=sp.FOCAL, fontweight="bold",
                bbox=dict(fc="white", ec=sp.FOCAL, lw=0.6, alpha=0.95, pad=2.0),
                arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.8), zorder=7)
    ax.annotate(f"sample4：17 因子模型\n$\\chi^2 = 73.5$，df = 17，s = {s17:.2f}",
                xy=p17, xytext=(116.0, 21.8), fontsize=6.9, color=sp.CONTRAST, fontweight="bold",
                bbox=dict(fc="white", ec=sp.CONTRAST, lw=0.6, alpha=0.95, pad=2.0),
                arrowprops=dict(arrowstyle="-", color=sp.CONTRAST, lw=0.8), zorder=7)

    ax.set_xlim(10.0, 200.0)
    ax.set_ylim(1.0, 30.0)
    ax.set_xlabel("模型似然比卡方统计量（model $\\chi^2$）")
    ax.set_ylabel("候选自由度（df）")
    ax.set_title("启发式收缩因子 $s = (\\chi^2 - \\mathrm{df}) / \\chi^2$ 的等高线", loc="left")
    ax.grid(color=sp.GRID, lw=0.45, alpha=0.7)

    print(f"[S13-heur-contour] sample4 8因子: chi2={p8[0]:.1f}, df={int(p8[1])}, s={s8:.3f}; "
          f"17因子: chi2={p17[0]:.1f}, df={int(p17[1])}, s={s17:.3f}; "
          f"增量 d_chi2={p17[0]-p8[0]:.1f}, d_df={int(p17[1]-p8[1])}; "
          f"达到 s=0.90 需 chi2=80 (df=8) 与 chi2=170 (df=17); 达到 s=0.95 需 chi2=160 (df=8)")
    sp.save(fig, OUT / "S13-heur-contour")


def _profile_loglik_2x2(beta1_grid, n0, d0, n1, d1, firth=False):
    """二分类预测因子 2x2 表 logistic 回归的标准 / Firth 剖面对数似然。"""
    vals = np.empty_like(beta1_grid)
    for idx, b1 in enumerate(beta1_grid):
        def neg_obj(b0):
            p0 = np.clip(expit(b0), 1e-15, 1.0 - 1e-15)
            p1 = np.clip(expit(b0 + b1), 1e-15, 1.0 - 1e-15)
            ll = (d0 * np.log(p0) + (n0 - d0) * np.log(1.0 - p0)
                  + d1 * np.log(p1) + (n1 - d1) * np.log(1.0 - p1))
            if firth:
                pen = 0.5 * (np.log(n0 * n1)
                             + np.log(p0) + np.log(1.0 - p0)
                             + np.log(p1) + np.log(1.0 - p1))
                ll += pen
            return -ll
        res = minimize_scalar(neg_obj, bounds=(-12.0, 12.0), method="bounded")
        vals[idx] = -res.fun
    return vals


def fig_firth_sep():
    """13.3.5 节：完全分离与非分离稀疏数据下的标准对数似然 vs Firth 惩罚对数似然。"""
    n0, d0, n1 = 54, 10, 6
    b1_grid = np.linspace(-0.5, 9.5, 400)

    ll_sep = _profile_loglik_2x2(b1_grid, n0, d0, n1, 6, firth=False)
    ll_sep_firth = _profile_loglik_2x2(b1_grid, n0, d0, n1, 6, firth=True)
    p0_mle = d0 / n0
    ll_sup = d0 * np.log(p0_mle) + (n0 - d0) * np.log(1.0 - p0_mle)
    b1_sep_firth = np.log(((6 + 0.5) / 0.5) / ((d0 + 0.5) / (n0 - d0 + 0.5)))
    ll_sep_firth_peak = _profile_loglik_2x2(np.array([b1_sep_firth]), n0, d0, n1, 6, firth=True)[0]

    ll_ok = _profile_loglik_2x2(b1_grid, n0, d0, n1, 4, firth=False)
    ll_ok_firth = _profile_loglik_2x2(b1_grid, n0, d0, n1, 4, firth=True)
    b1_ok_mle = np.log((4.0 / 2.0) / (d0 / (n0 - d0)))
    b1_ok_firth = np.log(((4 + 0.5) / (2 + 0.5)) / ((d0 + 0.5) / (n0 - d0 + 0.5)))
    ll_ok_mle_peak = _profile_loglik_2x2(np.array([b1_ok_mle]), n0, d0, n1, 4, firth=False)[0]
    ll_ok_firth_peak = _profile_loglik_2x2(np.array([b1_ok_firth]), n0, d0, n1, 4, firth=True)[0]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.95), sharey=False)

    ax = axes[0]
    ax.plot(b1_grid, ll_sep, color=sp.CONTRAST, lw=1.6, label="标准剖面对数似然")
    ax.plot(b1_grid, ll_sep_firth, color=sp.FOCAL, lw=1.6, label="Firth 惩罚剖面对数似然")
    ax.axhline(ll_sup, color=sp.CONTRAST, lw=0.85, ls="--", alpha=0.8)
    ax.axvline(b1_sep_firth, color=sp.FOCAL, lw=0.85, ls=":", alpha=0.85)
    ax.scatter([b1_sep_firth], [ll_sep_firth_peak], s=34, color=sp.FOCAL, edgecolor="white", lw=0.7, zorder=5)

    ax.annotate(f"渐近上界 {ll_sup:.2f}\n（标准 ML 发散至正无穷）",
                xy=(7.6, ll_sup), xytext=(4.2, ll_sup + 0.85), fontsize=6.6, color=sp.CONTRAST,
                ha="left", va="bottom",
                arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.75))
    ax.annotate(f"Firth 有限峰值\nb = {b1_sep_firth:.2f}",
                xy=(b1_sep_firth, ll_sep_firth_peak), xytext=(4.7, ll_sep_firth_peak - 3.3),
                fontsize=6.8, color=sp.FOCAL, fontweight="bold",
                bbox=dict(fc="white", ec=sp.FOCAL, lw=0.55, pad=1.6),
                arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.8))

    ax.set_xlim(-0.5, 9.5)
    ax.set_ylim(-36.0, -23.5)
    ax.set_xlabel("回归系数 b1")
    ax.set_ylabel("剖面对数似然")
    ax.set_title("完全分离（x = 1 组 6/6 死亡）", loc="left")
    leg0 = ax.legend(loc="lower right", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    leg0.set_zorder(6)

    ax = axes[1]
    ax.plot(b1_grid, ll_ok, color=sp.CONTRAST, lw=1.6, label="标准剖面对数似然")
    ax.plot(b1_grid, ll_ok_firth, color=sp.FOCAL, lw=1.6, label="Firth 惩罚剖面对数似然")
    ax.axvline(b1_ok_mle, color=sp.CONTRAST, lw=0.85, ls="--", alpha=0.75)
    ax.axvline(b1_ok_firth, color=sp.FOCAL, lw=0.85, ls=":", alpha=0.85)
    ax.scatter([b1_ok_mle], [ll_ok_mle_peak], s=32, color=sp.CONTRAST, edgecolor="white", lw=0.7, zorder=5)
    ax.scatter([b1_ok_firth], [ll_ok_firth_peak], s=32, color=sp.FOCAL, edgecolor="white", lw=0.7, zorder=5)

    ax.annotate(f"Firth：b = {b1_ok_firth:.2f}（收缩比 {b1_ok_firth / b1_ok_mle:.2f}）",
                xy=(b1_ok_firth, ll_ok_firth_peak), xytext=(3.6, -28.4),
                fontsize=6.7, color=sp.FOCAL, fontweight="bold",
                bbox=dict(fc="white", ec=sp.FOCAL, lw=0.55, pad=1.6),
                arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.8))
    ax.annotate(f"标准 ML：b = {b1_ok_mle:.2f}",
                xy=(b1_ok_mle, ll_ok_mle_peak), xytext=(5.1, -31.6),
                fontsize=6.8, color=sp.CONTRAST, fontweight="bold",
                bbox=dict(fc="white", ec=sp.CONTRAST, lw=0.55, pad=1.6),
                arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.8))

    ax.set_xlim(-0.5, 9.5)
    ax.set_ylim(-46.0, -26.8)
    ax.set_xlabel("回归系数 b1")
    ax.set_ylabel("剖面对数似然")
    ax.set_title("无分离稀疏数据（x = 1 组 4/6 死亡）", loc="left")
    leg1 = ax.legend(loc="lower left", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    leg1.set_zorder(6)

    fig.tight_layout()
    print(f"[S13-firth-sep] n=60 (x=0: 10/54, x=1: n1=6); "
          f"完全分离(6/6): 标准ML渐近上界={ll_sup:.2f} (b1->+inf), Firth峰值 b1={b1_sep_firth:.2f} (OR={np.exp(b1_sep_firth):.1f}, 惩罚似然={ll_sep_firth_peak:.2f}); "
          f"无分离(4/6): 标准ML b1={b1_ok_mle:.2f}, Firth b1={b1_ok_firth:.2f}, 收缩比={b1_ok_firth/b1_ok_mle:.3f}")
    sp.save(fig, OUT / "S13-firth-sep")


def _en_boundary_first_quadrant(alpha, n_pts=300):
    """按 13.5.1 式 (1-alpha)/2 * ||b||_2^2 + alpha * ||b||_1 = (1+alpha)/2 求第一象限边界。"""
    c = 0.5 * (1.0 + alpha)
    b1 = np.linspace(0.0, 1.0, n_pts)
    if alpha == 1.0:
        b2 = 1.0 - b1
    elif alpha == 0.0:
        b2 = np.sqrt(np.maximum(0.0, 1.0 - b1 ** 2))
    else:
        A = 0.5 * (1.0 - alpha)
        B = alpha
        C_term = A * b1 ** 2 + B * b1 - c
        disc = np.maximum(0.0, B ** 2 - 4.0 * A * C_term)
        b2 = (-B + np.sqrt(disc)) / (2.0 * A)
    return b1, b2


def _full_boundary(alpha):
    x1, y1 = _en_boundary_first_quadrant(alpha)
    xs = np.concatenate([x1, x1[::-1], -x1, -x1[::-1]])
    ys = np.concatenate([y1, -y1[::-1], -y1, y1[::-1]])
    return xs, ys


def fig_pen_geom(seed=1305, reps=80):
    """13.5.1 节：左图 L2/弹性网/L1 约束域几何；右图 强相关预测因子下的分组效应模拟。"""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.25), gridspec_kw={"width_ratios": [1.0, 1.08]})

    # ---- 左面板：约束域几何与损失等高线 ----
    ax = axes[0]
    for alpha, colr, ls, lab in [
        (0.0, sp.FOCAL, "-", "岭回归（L2，alpha = 0）"),
        (0.5, sp.GREEN, "-", "弹性网（alpha = 0.5）"),
        (1.0, sp.CONTRAST, "--", "lasso（L1，alpha = 1）"),
    ]:
        xs, ys = _full_boundary(alpha)
        if alpha == 1.0:
            ax.fill(xs, ys, color=sp.CONTRAST, alpha=0.08, zorder=1)
        ax.plot(xs, ys, color=colr, lw=1.55, ls=ls, label=lab, zorder=3)

    b_ml = np.array([0.48, 1.72])
    H = np.array([[1.25, 0.35], [0.35, 0.85]])

    def loss_fn(b):
        d = b - b_ml
        return float(d @ H @ d)

    res_l2 = minimize(loss_fn, x0=np.array([0.2, 0.9]),
                      constraints={"type": "ineq", "fun": lambda b: 1.0 - np.dot(b, b)})
    b_l2 = res_l2.x
    v_l2 = loss_fn(b_l2)
    v_vtx = loss_fn(np.array([0.0, 1.0]))

    gx = np.linspace(-1.28, 1.66, 260)
    gy = np.linspace(-1.58, 2.02, 260)
    GX, GY = np.meshgrid(gx, gy)
    DX, DY = GX - b_ml[0], GY - b_ml[1]
    Z = H[0, 0] * DX ** 2 + 2 * H[0, 1] * DX * DY + H[1, 1] * DY ** 2
    ax.contour(GX, GY, Z, levels=[0.18, v_l2, v_vtx], colors=[sp.LIGHT, sp.FOCAL, sp.CONTRAST],
               linestyles=["-", ":", ":"], linewidths=[0.8, 1.0, 1.0], zorder=2)

    ax.axhline(0, color=sp.INK2, lw=0.5, zorder=1)
    ax.axvline(0, color=sp.INK2, lw=0.5, zorder=1)
    ax.scatter([b_ml[0]], [b_ml[1]], s=26, color=sp.INK, zorder=6)
    ax.text(b_ml[0] + 0.08, b_ml[1] + 0.03, "无惩罚 ML", fontsize=6.6, color=sp.INK, va="bottom")

    ax.scatter([b_l2[0]], [b_l2[1]], s=30, color=sp.FOCAL, edgecolor="white", lw=0.7, zorder=6)
    ax.annotate(f"L2 切点\n({b_l2[0]:.2f}, {b_l2[1]:.2f})",
                xy=(b_l2[0], b_l2[1]), xytext=(0.94, 0.25), fontsize=6.5, color=sp.FOCAL,
                bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0),
                arrowprops=dict(arrowstyle="->", color=sp.FOCAL, lw=0.75))

    ax.scatter([0.0], [1.0], s=32, color=sp.CONTRAST, edgecolor="white", lw=0.7, zorder=7)
    ax.annotate("顶点 (0, 1)\nb1 精确为 0",
                xy=(0.0, 1.0), xytext=(-1.22, 1.38), fontsize=6.5, color=sp.CONTRAST, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.75))

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.28, 1.66)
    ax.set_ylim(-1.62, 2.02)
    ax.set_xlabel("标准化系数 b1")
    ax.set_ylabel("标准化系数 b2")
    ax.set_title("约束域几何：尖角产生稀疏，弧边稳健", loc="left")
    leg = ax.legend(loc="lower center", fontsize=6.2, ncol=1, borderaxespad=0.25,
                    frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    leg.set_zorder(8)
    ax.grid(False)

    # ---- 右面板：强相关预测因子 (r = 0.95) + 7 个噪声变量下的分组效应模拟 ----
    rng = np.random.default_rng(seed)
    n_sim = 180
    p_tot = 10
    rho = 0.95
    cov = np.eye(p_tot)
    cov[0, 1] = cov[1, 0] = rho
    L_chol = np.linalg.cholesky(cov)
    beta_true = np.array([0.65, 0.65, 0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    b0_true = -1.10

    lams_r = np.geomspace(2.0, 5e-4, 18)
    res_b12 = {"ridge": [], "en": [], "lasso": []}
    noise_zero = {"ridge": [], "en": [], "lasso": []}

    for r_idx in range(reps):
        X = rng.standard_normal((n_sim, p_tot)) @ L_chol.T
        y = rng.binomial(1, expit(b0_true + X @ beta_true))
        Xs = StandardScaler().fit_transform(X)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + r_idx)
        splits = list(skf.split(Xs, y))

        lam_max = float(np.max(np.abs(Xs.T @ (y - y.mean())))) / n_sim
        lams_l1 = lam_max * np.geomspace(1.0, 0.01, 18)
        lams_en = (lam_max / 0.5) * np.geomspace(1.0, 0.01, 18)

        b_r = _cv_penalized_logit(Xs, y, lams_r, _fit_ridge_path, splits)
        b_en = _cv_penalized_logit(Xs, y, lams_en, lambda X_, y_, ls: _fit_enet_path(X_, y_, ls, alpha=0.5), splits)
        b_l = _cv_penalized_logit(Xs, y, lams_l1, lambda X_, y_, ls: _fit_enet_path(X_, y_, ls, alpha=1.0), splits)

        for key, coef in [("ridge", b_r[1:]), ("en", b_en[1:]), ("lasso", b_l[1:])]:
            res_b12[key].append(coef[:2])
            noise_zero[key].append(np.mean(np.abs(coef[3:]) < 1e-8))

    ax = axes[1]
    arr_r = np.array(res_b12["ridge"])
    arr_en = np.array(res_b12["en"])
    arr_l = np.array(res_b12["lasso"])

    lim_hi = max(1.55, float(np.ceil(max(arr_l.max(), arr_en.max(), arr_r.max()) * 10) / 10) + 0.08)
    ax.plot([-0.05, lim_hi - 0.04], [-0.05, lim_hi - 0.04], color=sp.INK2, lw=0.8, ls="--", zorder=1)
    ax.scatter(arr_l[:, 0], arr_l[:, 1], s=15, color=sp.CONTRAST, alpha=0.62, marker="^",
               label="lasso（alpha = 1）", zorder=2)
    ax.scatter(arr_en[:, 0], arr_en[:, 1], s=15, color=sp.GREEN, alpha=0.72, marker="o",
               label="弹性网（alpha = 0.5）", zorder=3)
    ax.scatter(arr_r[:, 0], arr_r[:, 1], s=13, color=sp.FOCAL, alpha=0.58, marker="s",
               label="岭回归（alpha = 0）", zorder=4)
    ax.scatter([beta_true[0]], [beta_true[1]], s=68, color=sp.INK, marker="*", zorder=6,
               label="真实值（0.65, 0.65）")

    ax.set_xlim(-0.08, lim_hi)
    ax.set_ylim(-0.08, lim_hi)
    ax.set_xlabel("X1 的估计系数 b1")
    ax.set_ylabel("X2 的估计系数 b2（与 X1 相关 r = 0.95）")
    ax.set_title(f"强相关两因子的估计分布（{reps} 次模拟）", loc="left")
    leg_r = ax.legend(loc="upper right", fontsize=6.4, frameon=True,
                      facecolor="white", framealpha=0.92, edgecolor="none")
    leg_r.set_zorder(7)

    diff_r = np.median(np.abs(arr_r[:, 0] - arr_r[:, 1]))
    diff_en = np.median(np.abs(arr_en[:, 0] - arr_en[:, 1]))
    diff_l = np.median(np.abs(arr_l[:, 0] - arr_l[:, 1]))
    drop_l = np.mean((np.abs(arr_l[:, 0]) < 1e-8) | (np.abs(arr_l[:, 1]) < 1e-8))
    drop_en = np.mean((np.abs(arr_en[:, 0]) < 1e-8) | (np.abs(arr_en[:, 1]) < 1e-8))
    nz_r = np.mean(noise_zero["ridge"])
    nz_en = np.mean(noise_zero["en"])
    nz_l = np.mean(noise_zero["lasso"])

    print(f"[S13-pen-geom] 左图 L2切点=({b_l2[0]:.2f}, {b_l2[1]:.2f}); "
          f"右图 n={n_sim}, p={p_tot}(7噪声), r={rho:.2f}, reps={reps}: "
          f"|b1-b2| 中位数 岭={diff_r:.2f}, 弹性网={diff_en:.2f}, lasso={diff_l:.2f}; "
          f"至少一相关变量被置零比例: lasso={drop_l:.1%}, 弹性网={drop_en:.1%}; "
          f"7个噪声变量置零比例: 岭={nz_r:.1%}, 弹性网={nz_en:.1%}, lasso={nz_l:.1%}")
    fig.tight_layout()
    sp.save(fig, OUT / "S13-pen-geom")


def fig_slope_var(seed=1306, reps=150):
    """13.6 节：小样本 (EPV 约 3) 与较大样本 (EPV 约 10) 中各收缩方法的验证校准斜率分布。"""
    rng = np.random.default_rng(seed)
    p = 8
    rho = 0.20
    cov = np.full((p, p), rho)
    np.fill_diagonal(cov, 1.0)
    L_chol = np.linalg.cholesky(cov)

    # 8 个强弱不等的真实预测因子，事件率约 8%，总体 c 约 0.80
    beta_true = np.array([0.55, 0.45, 0.35, 0.30, 0.22, 0.18, 0.12, 0.06])
    b0_true = -3.05

    N_val = 20000
    X_val = rng.standard_normal((N_val, p)) @ L_chol.T
    y_val = rng.binomial(1, expit(b0_true + X_val @ beta_true))
    c_true = roc_auc_score(y_val, X_val @ beta_true)
    ev_rate = float(y_val.mean())

    lams_l2 = np.geomspace(2.0, 1e-4, 18)

    configs = [
        ("small", 300),
        ("large", 1000),
    ]
    methods = [
        ("ml", "标准 ML", sp.INK2),
        ("heur", "启发式\n均匀收缩", sp.FOCAL),
        ("ridge", "岭回归\n(L2 CV)", sp.GREEN),
        ("lasso", "lasso\n(L1 CV)", sp.CONTRAST),
    ]

    all_res = {}
    for tag, n_dev in configs:
        slopes = {k: [] for k, _, _ in methods}
        events_list = []
        s_neg_cnt = 0
        lasso_null_cnt = 0

        for r_idx in range(reps):
            while True:
                X_dev = rng.standard_normal((n_dev, p)) @ L_chol.T
                y_dev = rng.binomial(1, expit(b0_true + X_dev @ beta_true))
                if y_dev.sum() >= 6:
                    break
            events_list.append(int(y_dev.sum()))

            # 1. 标准 ML
            b_ml, lr_chi2, conv = _fit_logit_mle(X_dev, y_dev)
            if conv and b_ml is not None and np.max(np.abs(b_ml[1:])) < 12.0:
                lp_ml = b_ml[0] + X_val @ b_ml[1:]
                sl_ml = _cal_slope_safe(y_val, lp_ml)
                slopes["ml"].append(sl_ml)

                # 2. 启发式均匀收缩 s = (LR - p) / LR；验证斜率即 sl_ml / s
                s_heur = (lr_chi2 - p) / lr_chi2 if lr_chi2 > 0 else -1.0
                if s_heur <= 0.05:
                    s_neg_cnt += 1
                    slopes["heur"].append(np.nan)
                else:
                    slopes["heur"].append(sl_ml / s_heur)
            else:
                slopes["ml"].append(np.nan)
                slopes["heur"].append(np.nan)

            scaler = StandardScaler().fit(X_dev)
            Xd_s = scaler.transform(X_dev)
            Xv_s = scaler.transform(X_val)

            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + r_idx)
            splits = list(skf.split(Xd_s, y_dev))

            # 3. 岭回归 (5 折 CV 最小化二项偏差)
            b_l2 = _cv_penalized_logit(Xd_s, y_dev, lams_l2, _fit_ridge_path, splits)
            slopes["ridge"].append(_cal_slope_safe(y_val, b_l2[0] + Xv_s @ b_l2[1:]))

            # 4. lasso (5 折 CV 最小化二项偏差)
            lam_max = float(np.max(np.abs(Xd_s.T @ (y_dev - y_dev.mean())))) / n_dev
            lams_l1 = lam_max * np.geomspace(1.0, 0.005, 18)
            b_l1 = _cv_penalized_logit(Xd_s, y_dev, lams_l1, lambda X_, y_, ls: _fit_enet_path(X_, y_, ls, alpha=1.0), splits)
            if np.max(np.abs(b_l1[1:])) < 1e-5:
                lasso_null_cnt += 1
                slopes["lasso"].append(np.nan)
            else:
                slopes["lasso"].append(_cal_slope_safe(y_val, b_l1[0] + Xv_s @ b_l1[1:]))

        all_res[tag] = (slopes, float(np.mean(events_list)), s_neg_cnt, lasso_null_cnt)

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.3), sharey=True)
    y_lo, y_cap, y_top = 0.25, 2.20, 2.38

    print(f"[S13-slope-var] 模拟设定: p=8, 验证集 N={N_val}, 总体事件率={ev_rate:.1%}, 真实模型 c={c_true:.3f}, 每组重复 {reps} 次")
    for ax, (tag, n_dev) in zip(axes, configs):
        slopes, mean_ev, s_neg_cnt, lasso_null_cnt = all_res[tag]
        ax.axhspan(0.8, 1.2, color="#EFECE6", zorder=0)
        ax.axhline(1.0, color=sp.INK2, lw=0.95, ls="--", zorder=1)

        summary_parts = []
        for i, (key, lab, colr) in enumerate(methods):
            arr = np.array(slopes[key], dtype=float)
            valid = arr[np.isfinite(arr)]
            n_over = int(np.sum(valid > y_cap))
            med = float(np.median(valid))
            q25, q75 = float(np.quantile(valid, 0.25)), float(np.quantile(valid, 0.75))
            q10, q90 = float(np.quantile(valid, 0.10)), float(np.quantile(valid, 0.90))
            in_band = float(np.mean((valid >= 0.8) & (valid <= 1.2)))
            summary_parts.append(
                f"{key}: med={med:.2f} (IQR {q25:.2f}-{q75:.2f}, 10-90% {q10:.2f}-{q90:.2f}, "
                f"落入0.8-1.2占{in_band:.0%}, >{y_cap:.1f}有{n_over}次, 有效{len(valid)}/{reps})"
            )

            in_range = valid[valid <= y_cap]
            jx = i + rng.uniform(-0.18, 0.18, len(in_range))
            ax.scatter(jx, np.maximum(in_range, y_lo + 0.02), s=7.0, color=colr, alpha=0.30,
                       edgecolors="none", zorder=2)
            if n_over > 0:
                jx_over = i + rng.uniform(-0.14, 0.14, n_over)
                ax.scatter(jx_over, np.full(n_over, y_cap), s=13.0, color=colr, alpha=0.65,
                           marker="^", edgecolors="none", zorder=3)
                ax.text(i, y_cap + 0.06, f">{y_cap:.1f}：{n_over} 次", ha="center", va="bottom",
                        fontsize=6.2, color=colr, fontweight="bold")

            # 10-90% 须线 + 四分位盒 + 中位数横线
            ax.plot([i, i], [max(q10, y_lo), min(q90, y_cap)], color=colr, lw=1.15, zorder=3)
            ax.add_patch(plt.Rectangle((i - 0.16, max(q25, y_lo)), 0.32,
                                       min(q75, y_cap) - max(q25, y_lo),
                                       facecolor="white", edgecolor=colr, lw=1.2, alpha=0.92, zorder=4))
            ax.plot([i - 0.16, i + 0.16], [med, med], color=colr, lw=2.1, zorder=5)

        print(f"[S13-slope-var] {tag} (n={n_dev}, 平均事件数={mean_ev:.1f}, heur无效={s_neg_cnt}, lasso全零={lasso_null_cnt}): "
              + " | ".join(summary_parts))

        ax.set_xticks(range(len(methods)), [lab for _, lab, _ in methods], fontsize=7.2)
        ax.set_yticks([0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2])
        ax.set_xlim(-0.55, len(methods) - 0.45)
        ax.set_ylim(y_lo, y_top)
        epv_str = "3" if tag == "small" else "10"
        ax.set_title(f"{'小样本' if tag == 'small' else '较大样本'}（n = {n_dev}，约 {mean_ev:.0f} 例事件，EPV 约 {epv_str}）",
                     loc="left")
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("独立验证集上的校准斜率")
    axes[1].text(-0.42, 2.28, "虚线：理想校准斜率 = 1\n灰带：0.8 至 1.2 区间\n盒与须：四分位与 10%-90% 分位",
                 fontsize=6.5, color=sp.INK2, ha="left", va="top",
                 bbox=dict(fc="white", ec=sp.LIGHT, lw=0.6, pad=2.5))
    fig.tight_layout()
    sp.save(fig, OUT / "S13-slope-var")


if __name__ == "__main__":
    fig_heur_contour()
    fig_firth_sep()
    fig_pen_geom()
    fig_slope_var()
