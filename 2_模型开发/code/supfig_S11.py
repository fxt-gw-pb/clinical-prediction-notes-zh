"""S11 第 11 章补充图（11.1–11.8 节）。
在卷目录（2_模型开发/）下运行：
    python3 code/supfig_S11.py
或指定输出目录：
    SUPFIG_OUT=/path/to/figs python3 supfig_S11.py
图中引用的数字在运行时打印，图注以打印结果为准。

S11-collin  共线性对单个回归系数估计与个体风险预测的不同影响（11.1.3 节；模拟）
S11-aicbic  AIC 与 BIC 对应的临界 p 值随自由度与有效样本量的变化（11.2.2 节；解析计算）
S11-noise   噪声变量增多时全模型、向后逐步选择与 lasso 的独立验证性能（11.5 节；模拟）
S11-univar  单变量初筛遗漏受负相关遮蔽的预测因子（11.6.1 节；模拟）
"""
import os
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from scipy.stats import chi2, norm
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def _fit_logit(X, y, maxiter=25, tol=1e-7):
    """用 Newton-Raphson (IRLS) 拟合带截距的 logistic 回归，返回 (intercept, coef, pvalues) 或 None。"""
    n, p = X.shape
    Xd = np.column_stack([np.ones(n), X])
    beta = np.zeros(p + 1, dtype=float)
    for _ in range(maxiter):
        eta = np.clip(Xd @ beta, -30.0, 30.0)
        mu = expit(eta)
        w = np.maximum(mu * (1.0 - mu), 1e-10)
        H = (Xd.T * w) @ Xd
        g = Xd.T @ (y - mu)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    if not (np.all(np.isfinite(beta)) and np.max(np.abs(beta)) < 20.0):
        return None
    eta = np.clip(Xd @ beta, -30.0, 30.0)
    mu = expit(eta)
    w = np.maximum(mu * (1.0 - mu), 1e-10)
    try:
        cov = np.linalg.inv((Xd.T * w) @ Xd)
    except np.linalg.LinAlgError:
        return None
    se = np.sqrt(np.maximum(np.diag(cov), 1e-16))
    pv = 2.0 * norm.sf(np.abs(beta / se))
    return float(beta[0]), beta[1:], pv[1:]


def _backward_select(X, y, alpha):
    """基于 Wald 检验 p 值的向后逐步选择（均为 1 df 预测因子）。"""
    p = X.shape[1]
    keep = list(range(p))
    while keep:
        out = _fit_logit(X[:, keep], y)
        if out is None:
            return None
        b0, b, pv = out
        pv = np.where(np.isfinite(pv), pv, 1.0)
        worst = int(np.argmax(pv))
        if pv[worst] < alpha:
            coef = np.zeros(p, dtype=float)
            coef[keep] = b
            return b0, coef, keep
        keep.pop(worst)
    p_bar = np.clip(np.mean(y), 1e-6, 1.0 - 1e-6)
    return float(np.log(p_bar / (1.0 - p_bar))), np.zeros(p, dtype=float), []


def _calib_slope(y_val, lp_val):
    """用 2 参数 Newton-Raphson 计算独立验证集上的校准斜率。"""
    if np.std(lp_val) < 1e-8:
        return np.nan
    out = _fit_logit(lp_val[:, None], y_val, maxiter=20, tol=1e-6)
    if out is None:
        return np.nan
    return float(out[1][0])


def fig_collin(seed=1101):
    """11.1.3 节：共线性使单个系数剧烈波动，但同结构新患者的预测误差保持稳定。"""
    rng = np.random.default_rng(seed)
    n_dev = 400
    n_val = 15000
    b0, b1, b2 = -1.2, 0.70, 0.70

    # 左图：r = 0.20 与 r = 0.95 下 250 次重复样本的 (b1_hat, b2_hat)
    clouds = {}
    for r in (0.20, 0.95):
        L = np.linalg.cholesky([[1.0, r], [r, 1.0]])
        pts = []
        nonsig_any = 0
        for _ in range(250):
            X = rng.standard_normal((n_dev, 2)) @ L.T
            y = rng.binomial(1, expit(b0 + b1 * X[:, 0] + b2 * X[:, 1]))
            out = _fit_logit(X, y)
            if out is None:
                continue
            _, coef, pv = out
            pts.append(coef)
            if pv[0] >= 0.05 or pv[1] >= 0.05:
                nonsig_any += 1
        clouds[r] = (np.array(pts), nonsig_any / len(pts))

    # 右图：r 从 0 增至 0.96，比较 SD(b1_hat)、同相关结构预测 RMSE、相关消失(r_new=0)预测 RMSE
    r_grid = [0.0, 0.3, 0.5, 0.7, 0.85, 0.92, 0.96]
    sd_b1, rmse_same, rmse_shift = [], [], []
    reps = 400
    X_indep = rng.standard_normal((n_val, 2))
    eta_indep_true = b0 + b1 * X_indep[:, 0] + b2 * X_indep[:, 1]
    for r in r_grid:
        L = np.linalg.cholesky([[1.0, r], [r, 1.0]])
        X_same = rng.standard_normal((n_val, 2)) @ L.T
        eta_same_true = b0 + b1 * X_same[:, 0] + b2 * X_same[:, 1]
        b1_list, e_same, e_shift = [], [], []
        for _ in range(reps):
            X = rng.standard_normal((n_dev, 2)) @ L.T
            y = rng.binomial(1, expit(b0 + b1 * X[:, 0] + b2 * X[:, 1]))
            out = _fit_logit(X, y)
            if out is None:
                continue
            b0_h, coef, _ = out
            b1_list.append(coef[0])
            eta_same_h = b0_h + X_same @ coef
            eta_indep_h = b0_h + X_indep @ coef
            e_same.append(np.sqrt(np.mean((eta_same_h - eta_same_true) ** 2)))
            e_shift.append(np.sqrt(np.mean((eta_indep_h - eta_indep_true) ** 2)))
        sd_b1.append(np.std(b1_list, ddof=1))
        rmse_same.append(np.mean(e_same))
        rmse_shift.append(np.mean(e_shift))

    pts02, ns02 = clouds[0.20]
    pts95, ns95 = clouds[0.95]
    print(
        f"[S11-collin] r=0.20 (VIF={1/(1-0.2**2):.2f}): SD(b1)={pts02[:,0].std(ddof=1):.2f}, "
        f"至少一个系数 p>=0.05 比例 {ns02:.1%}; "
        f"r=0.95 (VIF={1/(1-0.95**2):.1f}): SD(b1)={pts95[:,0].std(ddof=1):.2f}, "
        f"SD(b1+b2)={(pts95[:,0]+pts95[:,1]).std(ddof=1):.2f}, 至少一个系数 p>=0.05 比例 {ns95:.1%}; "
        f"r=0 -> 0.96: SD(b1) {sd_b1[0]:.2f} -> {sd_b1[-1]:.2f}, "
        f"同结构预测 RMSE {rmse_same[0]:.2f} -> {rmse_same[-1]:.2f}, "
        f"相关消失(r_new=0)预测 RMSE {rmse_shift[0]:.2f} -> {rmse_shift[-1]:.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), gridspec_kw={"width_ratios": [1.05, 1.05]})

    ax = axes[0]
    x_line = np.linspace(-0.7, 2.1, 100)
    ax.plot(x_line, (b1 + b2) - x_line, color=sp.INK2, ls="--", lw=0.8, zorder=1,
            label=r"$\hat\beta_1 + \hat\beta_2 = 1.40$")
    ax.scatter(pts95[:, 0], pts95[:, 1], s=11, color=sp.CONTRAST, alpha=0.55, edgecolors="none",
               zorder=2, label="r = 0.95（VIF = 10.3）")
    ax.scatter(pts02[:, 0], pts02[:, 1], s=11, color=sp.FOCAL, alpha=0.70, edgecolors="none",
               zorder=3, label="r = 0.20（VIF = 1.04）")
    ax.scatter([b1], [b2], marker="X", s=45, color=sp.INK, zorder=4, label="真值 (0.70, 0.70)")
    ax.axhline(0, color=sp.LIGHT, lw=0.7, zorder=0)
    ax.axvline(0, color=sp.LIGHT, lw=0.7, zorder=0)
    ax.set_xlim(-0.85, 2.25)
    ax.set_ylim(-0.85, 2.25)
    ax.set_xlabel(r"估计系数 $\hat\beta_1$")
    ax.set_ylabel(r"估计系数 $\hat\beta_2$")
    ax.legend(loc="upper right", fontsize=6.6, handletextpad=0.4)
    ax.set_title("高共线性下单个系数彼此代偿", loc="left")

    ax = axes[1]
    ax.plot(r_grid, sd_b1, "-o", ms=4, color=sp.CONTRAST, label=r"单个系数标准差 SD($\hat\beta_1$)")
    ax.plot(r_grid, rmse_same, "-s", ms=4, color=sp.FOCAL, label="同结构新患者预测误差 RMSE")
    ax.plot(r_grid, rmse_shift, "--^", ms=4, color=sp.GREEN, label="新人群相关消失（r = 0）预测 RMSE")
    ax.set_xlim(-0.03, 1.0)
    ax.set_ylim(0, max(max(sd_b1), max(rmse_shift)) * 1.18)
    ax.set_xlabel("预测因子相关系数 r")
    ax.set_ylabel("标准差 / 对数优势预测 RMSE")
    ax.legend(loc="upper left", fontsize=6.6, handletextpad=0.4)
    ax.set_title("相关结构不变时预测精度几乎不受损", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S11-collin")


def fig_aicbic():
    """11.2.2 节：AIC 与 BIC 隐含的临界 p 值随自由度与有效样本量的变化。"""
    dfs = np.arange(1, 11)
    p_aic = chi2.sf(2 * dfs, dfs)

    n_grid = np.geomspace(20, 5000, 300)
    p_bic = {df: chi2.sf(df * np.log(n_grid), df) for df in (1, 2, 4)}

    def bic_p(n, df=1):
        return float(chi2.sf(df * np.log(n), df))

    print(
        f"[S11-aicbic] AIC 临界 p: df=1 {p_aic[0]:.3f}, df=2 {p_aic[1]:.3f}, df=3 {p_aic[2]:.3f}, "
        f"df=4 {p_aic[3]:.3f}, df=5 {p_aic[4]:.3f}, df=8 {p_aic[7]:.3f}; "
        f"BIC (df=1): N=20 {bic_p(20):.3f}, N=50 {bic_p(50):.3f}, N=200 {bic_p(200):.3f}, "
        f"N=1000 {bic_p(1000):.3f}, N=2000 {bic_p(2000):.3f}; "
        f"BIC (df=4): N=50 {bic_p(50,4):.4f}, N=200 {bic_p(200,4):.4f}, N=1000 {bic_p(1000,4):.5f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.95), gridspec_kw={"width_ratios": [1.0, 1.18]})

    ax = axes[0]
    ax.plot(dfs, p_aic, "-o", ms=4.2, color=sp.FOCAL, label=r"AIC（$\chi^2 > 2\,df$）")
    ax.axhline(0.05, color=sp.CONTRAST, ls="--", lw=0.9, label="$P$ = 0.05")
    for d in (1, 2, 4, 8):
        val = p_aic[d - 1]
        dy = 0.008 if d != 8 else 0.012
        ax.text(d, val + dy, f"{val:.3f}", ha="center", va="bottom", fontsize=6.6, color=sp.FOCAL)
    ax.set_xticks(dfs)
    ax.set_xlim(0.35, 10.65)
    ax.set_ylim(0, 0.195)
    ax.set_xlabel("单个预测因子的自由度 df")
    ax.set_ylabel("等价临界 $P$ 值")
    ax.legend(loc="upper right", fontsize=6.8)
    ax.set_title("AIC：随自由度增加略微收紧", loc="left")

    ax = axes[1]
    styles = [
        (1, sp.FOCAL, "-"),
        (2, sp.CONTRAST, "--"),
        (4, sp.GREEN, "-."),
    ]
    for df, colr, ls in styles:
        ax.plot(n_grid, p_bic[df], ls=ls, color=colr, lw=1.5)
    ax.axhline(0.1573, color=sp.INK2, ls=":", lw=0.9)
    ax.axhline(0.05, color=sp.INK2, ls="--", lw=0.8)

    # 直接标注参考线与三条 BIC 曲线，避免图例遮挡曲线
    ax.text(4800, 0.175, "AIC（df = 1，$P$ = 0.157）", ha="right", va="bottom", fontsize=6.4, color=sp.INK2)
    ax.text(4800, 0.056, "$P$ = 0.05", ha="right", va="bottom", fontsize=6.4, color=sp.INK2)
    ax.text(3200, bic_p(3200, 1) * 1.45, "BIC（df = 1）", ha="center", va="bottom", fontsize=6.6,
            color=sp.FOCAL, fontweight="bold")
    ax.text(1400, bic_p(1400, 2) * 0.42, "BIC（df = 2）", ha="center", va="top", fontsize=6.6,
            color=sp.CONTRAST, fontweight="bold")
    ax.text(24, 0.00050, "BIC（df = 4）", ha="left", va="center", fontsize=6.6,
            color=sp.GREEN, fontweight="bold")

    for n_pt, xy_text in ((50, (85, 0.068)), (1000, (540, 0.0036))):
        yp = bic_p(n_pt, 1)
        ax.scatter([n_pt], [yp], s=22, color=sp.FOCAL, zorder=4)
        ax.annotate(
            f"N = {n_pt}\n$P$ = {yp:.3f}",
            xy=(n_pt, yp),
            xytext=xy_text,
            fontsize=6.3,
            color=sp.FOCAL,
            arrowprops=dict(arrowstyle="-", color=sp.FOCAL, lw=0.6),
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(18, 5500)
    ax.set_ylim(1e-4, 0.34)
    ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000, 5000])
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.set_yticks([1e-4, 1e-3, 1e-2, 0.05, 0.2])
    ax.set_yticklabels(["0.0001", "0.001", "0.01", "0.05", "0.2"])
    ax.minorticks_off()
    ax.set_xlabel("有效样本量 N（对数刻度）")
    ax.set_ylabel("等价临界 $P$ 值（对数刻度）")
    ax.set_title("BIC：随有效样本量与自由度急剧收紧", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S11-aicbic")


def fig_noise(seed=1105, reps=80):
    """11.5 节：在 8 个真预测因子上逐步加入纯噪声变量，对比全模型、向后逐步选择与 lasso。"""
    rng = np.random.default_rng(seed)
    n_dev = 500
    n_val = 15000
    b0 = -1.65
    # 8 个真预测因子：2 强、3 中、3 弱，彼此具轻度相关 (r = 0.2)
    beta_true = np.array([0.65, 0.55, 0.45, 0.35, 0.30, 0.25, 0.20, 0.15])
    p_true = len(beta_true)
    cov_true = 0.20 * np.ones((p_true, p_true)) + 0.80 * np.eye(p_true)
    L_true = np.linalg.cholesky(cov_true)

    q_grid = [0, 4, 8, 12, 20]
    q_max = max(q_grid)

    X_val_true = rng.standard_normal((n_val, p_true)) @ L_true.T
    X_val_noise = rng.standard_normal((n_val, q_max))
    lp_oracle = b0 + X_val_true @ beta_true
    y_val = rng.binomial(1, expit(lp_oracle))
    c_oracle = roc_auc_score(y_val, lp_oracle)
    ev_rate = y_val.mean()

    methods = ["full", "bw05", "aic", "lasso"]
    records = {m: {q: [] for q in q_grid} for m in methods}
    kept_counts = {m: {q: [] for q in q_grid} for m in ("bw05", "aic", "lasso")}

    Cs = np.logspace(-1.8, 0.9, 14)
    aic_alpha = float(chi2.sf(2, 1))

    for _ in range(reps):
        X_tr_true = rng.standard_normal((n_dev, p_true)) @ L_true.T
        X_tr_noise_all = rng.standard_normal((n_dev, q_max))
        y_tr = rng.binomial(1, expit(b0 + X_tr_true @ beta_true))
        if y_tr.sum() < 15:
            continue

        for q in q_grid:
            if q == 0:
                X_tr = X_tr_true
                X_va = X_val_true
            else:
                X_tr = np.column_stack([X_tr_true, X_tr_noise_all[:, :q]])
                X_va = np.column_stack([X_val_true, X_val_noise[:, :q]])

            out_f = _fit_logit(X_tr, y_tr)
            if out_f is not None:
                b0_f, bf, _ = out_f
                lp = b0_f + X_va @ bf
                records["full"][q].append((roc_auc_score(y_val, lp), _calib_slope(y_val, lp)))

            out_05 = _backward_select(X_tr, y_tr, alpha=0.05)
            if out_05 is not None:
                b0_05, b05, keep05 = out_05
                lp = b0_05 + X_va @ b05
                records["bw05"][q].append((roc_auc_score(y_val, lp), _calib_slope(y_val, lp)))
                n_t = sum(1 for idx in keep05 if idx < p_true)
                kept_counts["bw05"][q].append((n_t, len(keep05) - n_t))

            out_aic = _backward_select(X_tr, y_tr, alpha=aic_alpha)
            if out_aic is not None:
                b0_a, ba, keepa = out_aic
                lp = b0_a + X_va @ ba
                records["aic"][q].append((roc_auc_score(y_val, lp), _calib_slope(y_val, lp)))
                n_t = sum(1 for idx in keepa if idx < p_true)
                kept_counts["aic"][q].append((n_t, len(keepa) - n_t))

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_va_s = scaler.transform(X_va)
            clf = LogisticRegressionCV(
                Cs=Cs,
                cv=5,
                penalty="l1",
                solver="liblinear",
                scoring="neg_log_loss",
                tol=1e-3,
                max_iter=300,
                random_state=0,
            )
            clf.fit(X_tr_s, y_tr)
            bl = clf.coef_[0]
            b0_l = float(clf.intercept_[0])
            lp = b0_l + X_va_s @ bl
            records["lasso"][q].append((roc_auc_score(y_val, lp), _calib_slope(y_val, lp)))
            nz = np.where(np.abs(bl) > 1e-6)[0]
            n_t = int(np.sum(nz < p_true))
            kept_counts["lasso"][q].append((n_t, int(len(nz) - n_t)))

    summ_c = {m: [] for m in methods}
    summ_s = {m: [] for m in methods}
    for m in methods:
        for q in q_grid:
            arr = np.array(records[m][q], dtype=float)
            summ_c[m].append(np.nanmean(arr[:, 0]))
            summ_s[m].append(np.nanmedian(arr[:, 1]))

    k8_05 = np.mean(kept_counts["bw05"][8], axis=0)
    k8_aic = np.mean(kept_counts["aic"][8], axis=0)
    k8_las = np.mean(kept_counts["lasso"][8], axis=0)
    print(
        f"[S11-noise] n_dev={n_dev}（事件率 {ev_rate:.1%}，约 {n_dev*ev_rate:.0f} 例事件，{reps} 次重复），"
        f"真实总体 c={c_oracle:.3f}；"
        f"q=0 验证 c: 全模型 {summ_c['full'][0]:.3f}, AIC {summ_c['aic'][0]:.3f}, "
        f"p<0.05 {summ_c['bw05'][0]:.3f}, lasso {summ_c['lasso'][0]:.3f}；"
        f"q=8 验证 c: 全模型 {summ_c['full'][2]:.3f}, AIC {summ_c['aic'][2]:.3f}, "
        f"p<0.05 {summ_c['bw05'][2]:.3f}, lasso {summ_c['lasso'][2]:.3f}（q=8 平均保留真/噪声: "
        f"p<0.05 {k8_05[0]:.1f}/{k8_05[1]:.1f}, AIC {k8_aic[0]:.1f}/{k8_aic[1]:.1f}, "
        f"lasso {k8_las[0]:.1f}/{k8_las[1]:.1f}）；"
        f"q=20 验证 c: 全模型 {summ_c['full'][-1]:.3f}, AIC {summ_c['aic'][-1]:.3f}, "
        f"p<0.05 {summ_c['bw05'][-1]:.3f}, lasso {summ_c['lasso'][-1]:.3f}；"
        f"校准斜率中位数 (q=0 / q=8 / q=20): "
        f"全模型 {summ_s['full'][0]:.2f}/{summ_s['full'][2]:.2f}/{summ_s['full'][-1]:.2f}, "
        f"p<0.05 {summ_s['bw05'][0]:.2f}/{summ_s['bw05'][2]:.2f}/{summ_s['bw05'][-1]:.2f}, "
        f"AIC {summ_s['aic'][0]:.2f}/{summ_s['aic'][2]:.2f}/{summ_s['aic'][-1]:.2f}, "
        f"lasso {summ_s['lasso'][0]:.2f}/{summ_s['lasso'][2]:.2f}/{summ_s['lasso'][-1]:.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
    cfg = [
        ("full", "全模型", sp.FOCAL, "o", "-"),
        ("aic", "向后选择（AIC）", sp.PURPLE, "^", "--"),
        ("bw05", "向后选择（$P$ < 0.05）", sp.CONTRAST, "s", "-."),
        ("lasso", "lasso（交叉验证）", sp.GREEN, "D", "-"),
    ]

    ax = axes[0]
    for m, lab, colr, mk, ls in cfg:
        ax.plot(q_grid, summ_c[m], marker=mk, ms=4.2, ls=ls, color=colr, label=lab)
    ax.axhline(c_oracle, color=sp.INK2, ls=":", lw=0.9)
    ax.text(20.2, c_oracle + 0.0025, f"真实模型 c = {c_oracle:.3f}", ha="right", va="bottom",
            fontsize=6.6, color=sp.INK2)
    ax.set_xticks(q_grid)
    ax.set_xlim(-0.8, 21.0)
    c_min = min(min(v) for v in summ_c.values())
    ax.set_ylim(c_min - 0.015, c_oracle + 0.018)
    ax.set_xlabel("加入的纯噪声变量个数")
    ax.set_ylabel("独立验证集 c 统计量（均值）")
    ax.legend(loc="lower left", fontsize=6.6, handlelength=2.1)
    ax.set_title("区分度：严苛筛选未必优于全模型", loc="left")

    ax = axes[1]
    for m, lab, colr, mk, ls in cfg:
        ax.plot(q_grid, summ_s[m], marker=mk, ms=4.2, ls=ls, color=colr, label=lab)
    ax.axhline(1.0, color=sp.INK2, ls=":", lw=0.9)
    ax.text(20.2, 1.015, "理想斜率 = 1", ha="right", va="bottom", fontsize=6.6, color=sp.INK2)
    ax.set_xticks(q_grid)
    ax.set_xlim(-0.8, 21.0)
    s_min = min(min(v) for v in summ_s.values())
    s_max = max(max(v) for v in summ_s.values())
    ax.set_ylim(max(0.3, s_min - 0.07), max(1.15, s_max + 0.07))
    ax.set_xlabel("加入的纯噪声变量个数")
    ax.set_ylabel("独立验证集校准斜率（中位数）")
    ax.set_title("校准斜率：lasso 显著减轻过拟合", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S11-noise")


def fig_univar(seed=1106, reps=300):
    """11.6.1 节：单变量初筛因负相关遮蔽效应误删真预测因子。"""
    rng = np.random.default_rng(seed)
    n_dev = 500
    n_val = 15000
    b0 = -1.35
    # x1 与 x2 真实系数均为正，但彼此负相关 (r = -0.58)，导致 x2 的单变量效应被遮蔽
    beta = np.array([1.05, 0.70, 0.55, 0.45, 0.25, 0.0])
    p = len(beta)
    cov = np.eye(p)
    cov[0, 1] = cov[1, 0] = -0.58
    L = np.linalg.cholesky(cov)

    X_val = rng.standard_normal((n_val, p)) @ L.T
    lp_val_true = b0 + X_val @ beta
    y_val = rng.binomial(1, expit(lp_val_true))
    c_true = roc_auc_score(y_val, lp_val_true)

    b2_uni, b2_mul = [], []
    p2_uni_pass = 0
    keep_x2 = {"uni_bw": 0, "bw": 0, "full": 0}
    c_vals = {"uni_bw": [], "bw": [], "full": []}

    for _ in range(reps):
        X = rng.standard_normal((n_dev, p)) @ L.T
        y = rng.binomial(1, expit(b0 + X @ beta))

        uni_keep = []
        b2_u = None
        for j in range(p):
            out_u = _fit_logit(X[:, [j]], y)
            if out_u is None:
                continue
            _, bu, pvu = out_u
            if j == 1:
                b2_u = bu[0]
                if pvu[0] < 0.20:
                    p2_uni_pass += 1
            if pvu[0] < 0.20:
                uni_keep.append(j)

        out_f = _fit_logit(X, y)
        if out_f is None or b2_u is None:
            continue
        b0_f, bf, _ = out_f
        b2_uni.append(b2_u)
        b2_mul.append(bf[1])
        keep_x2["full"] += 1
        c_vals["full"].append(roc_auc_score(y_val, b0_f + X_val @ bf))

        out_bw = _backward_select(X, y, alpha=0.05)
        if out_bw is not None:
            b0_b, bb, kb = out_bw
            if 1 in kb:
                keep_x2["bw"] += 1
            c_vals["bw"].append(roc_auc_score(y_val, b0_b + X_val @ bb))

        if uni_keep:
            out_ub = _backward_select(X[:, uni_keep], y, alpha=0.05)
            if out_ub is not None:
                b0_ub, bub_sub, kub_sub = out_ub
                kub = [uni_keep[idx] for idx in kub_sub]
                bub = np.zeros(p)
                for idx, orig_j in enumerate(uni_keep):
                    bub[orig_j] = bub_sub[idx]
                if 1 in kub:
                    keep_x2["uni_bw"] += 1
                c_vals["uni_bw"].append(roc_auc_score(y_val, b0_ub + X_val @ bub))
        else:
            c_vals["uni_bw"].append(0.5)

    n_ok = len(b2_uni)
    b2_uni = np.array(b2_uni)
    b2_mul = np.array(b2_mul)
    r_uni_bw = keep_x2["uni_bw"] / len(c_vals["uni_bw"])
    r_bw = keep_x2["bw"] / len(c_vals["bw"])
    c_ub_m, c_bw_m, c_f_m = np.mean(c_vals["uni_bw"]), np.mean(c_vals["bw"]), np.mean(c_vals["full"])
    c_ub_q = np.quantile(c_vals["uni_bw"], [0.25, 0.5, 0.75])
    c_bw_q = np.quantile(c_vals["bw"], [0.25, 0.5, 0.75])
    c_f_q = np.quantile(c_vals["full"], [0.25, 0.5, 0.75])
    print(
        f"[S11-univar] n_dev={n_dev}（事件率 {y_val.mean():.1%}，{n_ok} 次重复），r(x1,x2)=-0.58，真值 b2={beta[1]:.2f}；"
        f"单变量 b2 均值 {b2_uni.mean():.2f}（p<0.20 通过率 {p2_uni_pass/n_ok:.1%}），"
        f"多变量 b2 均值 {b2_mul.mean():.2f}；"
        f"最终入选 x2 比例：初筛+向后 {r_uni_bw:.1%} vs 直接向后 {r_bw:.1%}；"
        f"独立验证 c 均值/中位数(IQR)：初筛+向后 {c_ub_m:.3f}/{c_ub_q[1]:.3f}({c_ub_q[0]:.3f}-{c_ub_q[2]:.3f})，"
        f"直接向后 {c_bw_m:.3f}/{c_bw_q[1]:.3f}({c_bw_q[0]:.3f}-{c_bw_q[2]:.3f})，"
        f"全模型 {c_f_m:.3f}/{c_f_q[1]:.3f}({c_f_q[0]:.3f}-{c_f_q[2]:.3f})（真实模型 {c_true:.3f}）"
    )

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.85), gridspec_kw={"width_ratios": [1.18, 0.88, 1.05]})

    ax = axes[0]
    jit = rng.uniform(-0.07, 0.07, n_ok)
    show_n = min(40, n_ok)
    for i in range(show_n):
        ax.plot([0 + jit[i], 1 + jit[i]], [b2_uni[i], b2_mul[i]], color=sp.LIGHT, lw=0.55, zorder=1)
    ax.scatter(np.zeros(n_ok) + jit, b2_uni, s=8, color=sp.CONTRAST, alpha=0.45, edgecolors="none", zorder=2)
    ax.scatter(np.ones(n_ok) + jit, b2_mul, s=8, color=sp.FOCAL, alpha=0.45, edgecolors="none", zorder=2)
    ax.plot([-0.22, 0.22], [b2_uni.mean()] * 2, color=sp.INK, lw=2.0, zorder=4)
    ax.plot([0.78, 1.22], [b2_mul.mean()] * 2, color=sp.INK, lw=2.0, zorder=4)
    ax.axhline(beta[1], color=sp.GREEN, ls="--", lw=0.9, zorder=0)
    ax.axhline(0, color=sp.INK2, ls=":", lw=0.7, zorder=0)
    ax.text(-0.34, beta[1] + 0.04, f"真值 {beta[1]:.2f}", fontsize=6.5, color=sp.GREEN, ha="left")
    ax.text(0, b2_uni.min() - 0.07, f"均数 {b2_uni.mean():.2f}", fontsize=6.6, color=sp.CONTRAST,
            ha="center", va="top", fontweight="bold")
    ax.text(1, b2_mul.max() + 0.05, f"均数 {b2_mul.mean():.2f}", fontsize=6.6, color=sp.FOCAL,
            ha="center", va="bottom", fontweight="bold")
    ax.set_xticks([0, 1], ["单变量回归", "多变量全模型"])
    ax.set_xlim(-0.42, 1.42)
    ax.set_ylim(-0.46, 1.40)
    ax.set_ylabel(r"$x_2$ 的估计系数 $\hat\beta_2$")
    ax.grid(axis="x", visible=False)
    ax.set_title("单变量中被负相关遮蔽", loc="left")

    ax = axes[1]
    rates = [100 * r_uni_bw, 100 * r_bw, 100.0]
    bars = ax.bar([0, 1, 2], rates, width=0.56, color=[sp.CONTRAST, sp.FOCAL, sp.GREEN])
    labels_bar = [f"{rates[0]:.1f}%", f"{rates[1]:.1f}%", "100%"]
    for b_rect, v, lb in zip(bars, rates, labels_bar):
        ax.text(b_rect.get_x() + b_rect.get_width() / 2, v + 2.5, lb, ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks([0, 1, 2], ["初筛+\n向后", "直接\n向后", "全模型"])
    ax.set_ylim(0, 118)
    ax.set_ylabel(r"$x_2$ 最终入选比例（%）")
    ax.grid(axis="x", visible=False)
    ax.set_title(r"$x_2$ 的入选率", loc="left")

    ax = axes[2]
    keys = ["uni_bw", "bw", "full"]
    cols = [sp.CONTRAST, sp.FOCAL, sp.GREEN]
    for idx, (k, colr) in enumerate(zip(keys, cols)):
        vals = np.array(c_vals[k])
        q25, q50, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
        jx = idx + rng.uniform(-0.12, 0.12, len(vals))
        ax.scatter(jx, vals, s=6, color=colr, alpha=0.22, edgecolors="none", zorder=1)
        ax.errorbar(idx, q50, yerr=[[q50 - q25], [q75 - q50]], fmt="o", ms=4.5, color=colr,
                    capsize=3, lw=1.4, zorder=3)
    ax.axhline(c_true, color=sp.INK2, ls="--", lw=0.8)
    ax.text(2.42, c_true + 0.0018, f"真实 {c_true:.3f}", ha="right", va="bottom", fontsize=6.5, color=sp.INK2)
    ax.set_xticks([0, 1, 2], ["初筛+\n向后", "直接\n向后", "全模型"])
    ax.set_xlim(-0.5, 2.5)
    c_low = min(np.quantile(c_vals["uni_bw"], 0.05), np.quantile(c_vals["bw"], 0.05))
    ax.set_ylim(c_low - 0.012, c_true + 0.014)
    ax.set_ylabel("独立验证集 c 统计量")
    ax.grid(axis="x", visible=False)
    ax.set_title("误删真因子拖累区分度", loc="left")

    fig.tight_layout()
    sp.save(fig, OUT / "S11-univar")


if __name__ == "__main__":
    fig_collin()
    fig_aicbic()
    fig_noise()
    fig_univar()
