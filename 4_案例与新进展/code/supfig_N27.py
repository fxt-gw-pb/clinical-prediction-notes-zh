"""N27 第 27 章《机器学习与人工智能预测模型》统计图生成脚本。
在 work/ 目录下运行：MPLCONFIGDIR=/tmp/mpl_cache python3 supfig_N27.py
输出目录由环境变量 SUPFIG_OUT 指定（默认 figures/sup），同时保存 PDF 与 PNG。
图中引用的数字在运行时打印，图注以打印结果为准。

N27-learning-curve  机器学习与 logistic 回归的样本量学习曲线与乐观度（27.2 节；模拟数据）
N27-leakage-noise   纯噪声特征下的数据泄漏与规范嵌套交叉验证对比（27.4 节；模拟数据）
N27-imbalance       类别不平衡校正对测试集校准曲线与临床决策曲线的影响（27.5 节；模拟数据）
N27-metrics         各类性能指标随患病率与决策阈值的变化（27.6 节；解析模型）
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc as sk_auc
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier
import statsmodels.api as sm

# 定位 sci_palette.py（兼容在卷目录或独立 work 目录运行）
_PALETTE_CANDIDATES = [
    Path("scripts"),
    Path(__file__).resolve().parent / "scripts",
    (Path(__file__).resolve().parents[1] / "scripts"),
]
for _cand in _PALETTE_CANDIDATES:
    if (_cand / "sci_palette.py").is_file():
        sys.path.insert(0, str(_cand))
        break
import sci_palette as sp  # noqa: E402

sp.apply(font_size=8)
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def smote_resample(X, y, rng, k=5):
    """在二分类数据上对少数类执行 SMOTE 过采样至 1:1 平衡（k 近邻插值）。"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    vals, counts = np.unique(y, return_counts=True)
    min_cls = vals[np.argmin(counts)]
    maj_cls = vals[np.argmax(counts)]
    X_min = X[y == min_cls]
    X_maj = X[y == maj_cls]
    n_syn = len(X_maj) - len(X_min)
    if n_syn <= 0 or len(X_min) < 2:
        return X.copy(), y.copy()
    k_eff = min(k, len(X_min) - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(X_min)
    _, idx = nn.kneighbors(X_min)
    neigh_idx = idx[:, 1:]
    base_ids = rng.integers(0, len(X_min), size=n_syn)
    nb_choices = rng.integers(0, k_eff, size=n_syn)
    lam = rng.random(size=(n_syn, 1))
    X_base = X_min[base_ids]
    X_nb = X_min[neigh_idx[base_ids, nb_choices]]
    X_syn = X_base + lam * (X_nb - X_base)
    X_out = np.vstack([X_maj, X_min, X_syn])
    y_out = np.concatenate([
        np.full(len(X_maj), maj_cls, dtype=int),
        np.full(len(X_min) + n_syn, min_cls, dtype=int),
    ])
    return X_out, y_out


def fig_learning_curve(seed=202701):
    """N27-learning-curve：logistic 回归与机器学习算法的样本量学习曲线及乐观度。"""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    p = 10
    beta = np.array([0.62, 0.54, 0.46, 0.38, 0.32, 0.26, 0.20, 0.14, 0.08, 0.06])

    def true_lp(X):
        return (
            -1.78
            + X @ beta
            + 0.16 * (X[:, 0] ** 2 - 1.0)
            + 0.20 * X[:, 0] * X[:, 1]
        )

    # 独立大测试集评估真实上限与各模型验证性能
    X_test = rng.normal(0.0, 1.0, size=(12000, p))
    p_test = expit(true_lp(X_test))
    y_test = rng.binomial(1, p_test)
    prev = float(y_test.mean())
    auc_oracle = float(roc_auc_score(y_test, p_test))

    epv_grid = [5, 10, 20, 40, 80, 150, 250]
    n_rep = 10
    models_spec = [
        ("logistic 回归", sp.BLUE, "-", "o"),
        ("随机森林", sp.VERMILLION, "-", "s"),
        ("梯度 boosting", sp.GREEN, "-", "^"),
        ("分类树（CART）", sp.ORANGE, "--", "D"),
    ]
    val_res = {m[0]: np.zeros((len(epv_grid), n_rep)) for m in models_spec}
    opt_res = {m[0]: np.zeros((len(epv_grid), n_rep)) for m in models_spec}

    for i, epv in enumerate(epv_grid):
        n_tr = int(round(epv * p / prev))
        for r in range(n_rep):
            X_tr = rng.normal(0.0, 1.0, size=(n_tr, p))
            y_tr = rng.binomial(1, expit(true_lp(X_tr)))
            rs = int(rng.integers(0, 1_000_000))
            clfs = {
                "logistic 回归": LogisticRegression(C=1e6, max_iter=300),
                "随机森林": RandomForestClassifier(
                    n_estimators=50, min_samples_leaf=5, max_features="sqrt",
                    random_state=rs, n_jobs=1,
                ),
                "梯度 boosting": GradientBoostingClassifier(
                    n_estimators=50, max_depth=3, learning_rate=0.08,
                    min_samples_leaf=15, subsample=0.8, random_state=rs,
                ),
                "分类树（CART）": DecisionTreeClassifier(
                    max_depth=5, min_samples_leaf=10, random_state=rs,
                ),
            }
            for name, clf in clfs.items():
                clf.fit(X_tr, y_tr)
                p_app = clf.predict_proba(X_tr)[:, 1]
                p_val = clf.predict_proba(X_test)[:, 1]
                a_app = roc_auc_score(y_tr, p_app)
                a_val = roc_auc_score(y_test, p_val)
                val_res[name][i, r] = a_val
                opt_res[name][i, r] = a_app - a_val

    print(
        f"[N27-learning-curve] p={p}, 测试集事件率={prev:.1%}, 真实数据生成模型理论 c={auc_oracle:.3f}, "
        f"重复={n_rep}, 耗时={time.time() - t0:.1f}s"
    )
    for name, _, _, _ in models_spec:
        vm = val_res[name].mean(axis=1)
        om = opt_res[name].mean(axis=1)
        pts = ", ".join(f"EPV={e}: val={v:.3f}(opt={o:.3f})" for e, v, o in zip(epv_grid, vm, om))
        print(f"  {name}: {pts}")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.55))

    # 面板 A：验证 c 统计量学习曲线
    ax = axes[0]
    ax.axhline(auc_oracle, color=sp.CONTEXT, ls=":", lw=1.05)
    ax.text(255, auc_oracle + 0.004, f"理论上限 {auc_oracle:.3f}", ha="right", va="bottom", fontsize=6.4, color=sp.INK2)
    handles = []
    for name, col, ls, mk in models_spec:
        mean_v = val_res[name].mean(axis=1)
        sd_v = val_res[name].std(axis=1, ddof=1)
        (ln,) = ax.plot(epv_grid, mean_v, color=col, ls=ls, marker=mk, ms=4.2, lw=1.5, label=name)
        handles.append(ln)
        ax.fill_between(epv_grid, mean_v - sd_v, mean_v + sd_v, color=col, alpha=0.11, lw=0)
    ax.set_xscale("log")
    ax.set_xticks(epv_grid)
    ax.set_xticklabels([str(e) for e in epv_grid])
    ax.minorticks_off()
    ax.set_ylim(0.59, 0.805)
    ax.set_xlabel("每变量事件数（EPV，对数尺度）")
    ax.set_ylabel("独立测试集验证 $c$ 统计量")
    ax.set_title("A. 样本外验证区分度学习曲线", loc="left")

    # 面板 B：乐观度随 EPV 变化
    ax = axes[1]
    ax.axhline(0.01, color=sp.INK2, ls="--", lw=0.9)
    ax.text(255, 0.016, "低乐观度线 0.01", ha="right", va="bottom", fontsize=6.3, color=sp.INK2)
    max_o = 0.0
    for name, col, ls, mk in models_spec:
        mean_o = opt_res[name].mean(axis=1)
        max_o = max(max_o, float(mean_o.max()))
        ax.plot(epv_grid, mean_o, color=col, ls=ls, marker=mk, ms=4.2, lw=1.5)
    ax.set_xscale("log")
    ax.set_xticks(epv_grid)
    ax.set_xticklabels([str(e) for e in epv_grid])
    ax.minorticks_off()
    ax.set_ylim(-0.008, max(0.31, max_o + 0.025))
    ax.set_xlabel("每变量事件数（EPV，对数尺度）")
    ax.set_ylabel("表观乐观度（表观 $c$ $-$ 验证 $c$）")
    ax.set_title("B. 乐观度随样本量收窄速度", loc="left")

    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, -0.02),
        ncol=4,
        fontsize=7.0,
        frameon=False,
        columnspacing=1.6,
    )
    fig.tight_layout(rect=[0, 0.07, 1, 1], w_pad=1.3)
    sp.save(fig, OUT / "N27-learning-curve")


def fig_leakage_noise(seed=202702):
    """N27-leakage-noise：纯噪声特征下数据泄漏与规范交叉验证对比。"""
    t0 = time.time()
    rng = np.random.default_rng(seed)

    # 面板 A：单变量筛选在 CV 外 vs CV 内，随候选纯噪声特征数 p 变化
    n = 200
    k_top = 10
    p_grid = [20, 50, 100, 250, 500, 1000, 2000]
    n_rep_a = 30
    auc_leak = np.zeros((len(p_grid), n_rep_a))
    auc_clean = np.zeros((len(p_grid), n_rep_a))

    def topk_tstat(X_sub, y_sub, k):
        x1 = X_sub[y_sub == 1]
        x0 = X_sub[y_sub == 0]
        diff = np.abs(x1.mean(axis=0) - x0.mean(axis=0))
        se = np.sqrt(x1.var(axis=0, ddof=1) / len(x1) + x0.var(axis=0, ddof=1) / len(x0) + 1e-12)
        t_abs = diff / se
        return np.argsort(t_abs)[-k:]

    for idx_p, p in enumerate(p_grid):
        for r in range(n_rep_a):
            X = rng.normal(0.0, 1.0, size=(n, p))
            y = np.array([0] * (n // 2) + [1] * (n // 2))
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(0, 1_000_000)))

            # 错误做法：全集先筛选前 10 个特征，再 5 折 CV
            top_all = topk_tstat(X, y, k_top)
            oof_leak = np.zeros(n)
            for tr, te in skf.split(X, y):
                clf = LogisticRegression(C=1.0, max_iter=300)
                clf.fit(X[tr][:, top_all], y[tr])
                oof_leak[te] = clf.predict_proba(X[te][:, top_all])[:, 1]
            auc_leak[idx_p, r] = roc_auc_score(y, oof_leak)

            # 正确做法：每折训练集内部独立筛选前 10 个特征
            oof_clean = np.zeros(n)
            for tr, te in skf.split(X, y):
                top_tr = topk_tstat(X[tr], y[tr], k_top)
                clf = LogisticRegression(C=1.0, max_iter=300)
                clf.fit(X[tr][:, top_tr], y[tr])
                oof_clean[te] = clf.predict_proba(X[te][:, top_tr])[:, 1]
            auc_clean[idx_p, r] = roc_auc_score(y, oof_clean)

    # 面板 B：固定 p=1000, n=200，对比 4 种常见流程（30 次重复）
    n_rep_b = 30
    p_b = 1000
    res_fs_leak = np.zeros(n_rep_b)
    res_smote_leak = np.zeros(n_rep_b)
    res_tune_bias = np.zeros(n_rep_b)
    res_nested_cv = np.zeros(n_rep_b)

    k_candidates = [3, 5, 10, 20, 40]
    c_candidates = [0.01, 0.1, 1.0, 10.0]

    for r in range(n_rep_b):
        X = rng.normal(0.0, 1.0, size=(n, p_b))
        y = np.array([0] * (n // 2) + [1] * (n // 2))
        skf_out = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(0, 1_000_000)))

        # 1. 全集特征筛选后 5 折 CV
        top_all = topk_tstat(X, y, k_top)
        oof = np.zeros(n)
        for tr, te in skf_out.split(X, y):
            clf = LogisticRegression(C=1.0, max_iter=200).fit(X[tr][:, top_all], y[tr])
            oof[te] = clf.predict_proba(X[te][:, top_all])[:, 1]
        res_fs_leak[r] = roc_auc_score(y, oof)

        # 2. 不平衡纯噪声（20% 事件，p=20）全集先 SMOTE 再 5 折 CV（随机森林）
        X_imb = rng.normal(0.0, 1.0, size=(n, 20))
        y_imb = np.array([0] * 160 + [1] * 40)
        X_sm, y_sm = smote_resample(X_imb, y_imb, rng, k=5)
        skf_sm = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(0, 1_000_000)))
        oof_sm = np.zeros(len(y_sm))
        for tr, te in skf_sm.split(X_sm, y_sm):
            rf = RandomForestClassifier(n_estimators=40, max_depth=8, random_state=r, n_jobs=1)
            rf.fit(X_sm[tr], y_sm[tr])
            oof_sm[te] = rf.predict_proba(X_sm[te])[:, 1]
        res_smote_leak[r] = roc_auc_score(y_sm, oof_sm)

        # 3. 单层 CV 网格调参直接报告最优配置 c（无外层隔离，20 组候选配置）
        best_single = 0.0
        folds_out = list(skf_out.split(X, y))
        top_by_fold = [topk_tstat(X[tr], y[tr], max(k_candidates)) for tr, _ in folds_out]
        for kc in k_candidates:
            for cc in c_candidates:
                oof_t = np.zeros(n)
                for (tr, te), top_max in zip(folds_out, top_by_fold):
                    top_tr = top_max[-kc:]
                    clf = LogisticRegression(C=cc, max_iter=200).fit(X[tr][:, top_tr], y[tr])
                    oof_t[te] = clf.predict_proba(X[te][:, top_tr])[:, 1]
                val_a = roc_auc_score(y, oof_t)
                if val_a > best_single:
                    best_single = val_a
        res_tune_bias[r] = best_single

        # 4. 规范嵌套 CV（外层 5 折 × 内层 3 折，筛选与调参全部局限在内层）
        oof_nest = np.zeros(n)
        for (tr, te), top_max in zip(folds_out, top_by_fold):
            X_tr_o, y_tr_o = X[tr], y[tr]
            skf_in = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(rng.integers(0, 1_000_000)))
            folds_in = list(skf_in.split(X_tr_o, y_tr_o))
            top_in_by_fold = [topk_tstat(X_tr_o[itr], y_tr_o[itr], 20) for itr, _ in folds_in]
            best_in, best_cfg = -1.0, (10, 1.0)
            for kc in [5, 10, 20]:
                for cc in [0.1, 1.0, 10.0]:
                    oof_in = np.zeros(len(y_tr_o))
                    for (itr, ite), ti_max in zip(folds_in, top_in_by_fold):
                        top_i = ti_max[-kc:]
                        clf = LogisticRegression(C=cc, max_iter=200).fit(X_tr_o[itr][:, top_i], y_tr_o[itr])
                        oof_in[ite] = clf.predict_proba(X_tr_o[ite][:, top_i])[:, 1]
                    a_in = roc_auc_score(y_tr_o, oof_in)
                    if a_in > best_in:
                        best_in, best_cfg = a_in, (kc, cc)
            top_o = top_max[-best_cfg[0]:]
            clf_o = LogisticRegression(C=best_cfg[1], max_iter=200).fit(X_tr_o[:, top_o], y_tr_o)
            oof_nest[te] = clf_o.predict_proba(X[te][:, top_o])[:, 1]
        res_nested_cv[r] = roc_auc_score(y, oof_nest)

    print(f"[N27-leakage-noise] n={n}, 纯噪声（真实 c = 0.500）, 耗时={time.time() - t0:.1f}s")
    print("  面板 A（全集初筛泄漏 vs 折内筛选）:")
    for idx_p, p in enumerate(p_grid):
        print(
            f"    p={p:4d}: 泄漏={auc_leak[idx_p].mean():.3f}±{auc_leak[idx_p].std(ddof=1):.3f}, "
            f"折内={auc_clean[idx_p].mean():.3f}±{auc_clean[idx_p].std(ddof=1):.3f}"
        )
    print(
        f"  面板 B（{n_rep_b} 次重复均值±SD）: "
        f"全集初筛+CV={res_fs_leak.mean():.3f}±{res_fs_leak.std(ddof=1):.3f}; "
        f"拆分前SMOTE+CV={res_smote_leak.mean():.3f}±{res_smote_leak.std(ddof=1):.3f}; "
        f"单层CV报最优={res_tune_bias.mean():.3f}±{res_tune_bias.std(ddof=1):.3f}; "
        f"规范嵌套CV={res_nested_cv.mean():.3f}±{res_nested_cv.std(ddof=1):.3f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # 面板 A
    ax = axes[0]
    ax.axhline(0.50, color=sp.CONTEXT, ls="--", lw=0.9, label="真实水平（随机猜测 0.50）")
    m_l, s_l = auc_leak.mean(axis=1), auc_leak.std(axis=1, ddof=1)
    m_c, s_c = auc_clean.mean(axis=1), auc_clean.std(axis=1, ddof=1)
    ax.plot(p_grid, m_l, color=sp.CONTRAST, marker="o", ms=4.2, lw=1.6, label="全集初筛后再做 5 折 CV（泄漏）")
    ax.fill_between(p_grid, m_l - s_l, m_l + s_l, color=sp.CONTRAST, alpha=0.14, lw=0)
    ax.plot(p_grid, m_c, color=sp.FOCAL, marker="s", ms=4.2, lw=1.6, label="筛选置于训练折内（规范）")
    ax.fill_between(p_grid, m_c - s_c, m_c + s_c, color=sp.FOCAL, alpha=0.14, lw=0)
    ax.set_xscale("log")
    ax.set_xticks(p_grid)
    ax.set_xticklabels([str(p) for p in p_grid], fontsize=7.0)
    ax.minorticks_off()
    ax.set_ylim(0.38, 1.00)
    ax.set_xlabel("候选纯噪声特征数 $p$（对数尺度，$n = 200$）")
    ax.set_ylabel("交叉验证估计的 $c$ 统计量")
    ax.set_title("A. 特征数增长时泄漏的虚高效应", loc="left")
    ax.legend(loc="upper left", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # 面板 B：横向箱线 + 散点
    ax = axes[1]
    groups = [
        ("规范嵌套 CV\n（全流程隔离）", res_nested_cv, sp.FOCAL),
        ("单层 CV 调参\n（直接报最优配置）", res_tune_bias, sp.ORANGE),
        ("拆分前 SMOTE\n（20% 事件率）", res_smote_leak, sp.PURPLE),
        ("全集初筛后 CV\n（$p = 1000$ 选 10）", res_fs_leak, sp.CONTRAST),
    ]
    ax.axvline(0.50, color=sp.CONTEXT, ls="--", lw=0.9, zorder=1)
    y_pos = np.arange(len(groups))
    for i, (lbl, vals, col) in enumerate(groups):
        bp = ax.boxplot(
            vals, positions=[i], vert=False, widths=0.45, patch_artist=True,
            showfliers=False,
            boxprops=dict(facecolor=col, alpha=0.22, edgecolor=col, lw=1.1),
            medianprops=dict(color=col, lw=1.8),
            whiskerprops=dict(color=col, lw=1.0),
            capprops=dict(color=col, lw=1.0),
        )
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(vals, np.full(len(vals), i) + jitter, s=10, color=col, alpha=0.55, edgecolors="none", zorder=3)
        ax.text(
            min(0.975, vals.max() + 0.015), i, f"{vals.mean():.3f}",
            ha="left", va="center", fontsize=6.8, fontweight="bold", color=col,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([g[0] for g in groups], fontsize=6.8)
    ax.set_xlim(0.33, 1.05)
    ax.set_xlabel("交叉验证估计的 $c$ 统计量（真实值 = 0.50）")
    ax.set_title("B. 不同泄漏来源在纯噪声下的虚高幅度", loc="left")
    ax.grid(axis="y", visible=False)

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "N27-leakage-noise")


def fig_imbalance(seed=202703):
    """N27-imbalance：类别不平衡校正（RUS、ROS、SMOTE）对测试集校准与决策曲线的危害。"""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    p = 8
    beta = np.full(p, 0.39)  # 8 个独立标准正态变量，真实 c 约 0.78

    # 精确求截距使真实总体事件率 = 0.10
    X_cal_ref = rng.normal(0.0, 1.0, size=(200000, p))
    lp_no_int = X_cal_ref @ beta
    alpha0 = brentq(lambda a: expit(a + lp_no_int).mean() - 0.10, -6.0, 0.0)

    n_train = 3000
    n_test = 50000
    X_tr = rng.normal(0.0, 1.0, size=(n_train, p))
    y_tr = rng.binomial(1, expit(alpha0 + X_tr @ beta))
    X_te = rng.normal(0.0, 1.0, size=(n_test, p))
    y_te = rng.binomial(1, expit(alpha0 + X_te @ beta))

    idx1 = np.where(y_tr == 1)[0]
    idx0 = np.where(y_tr == 0)[0]

    # 1. 无校正
    datasets = {"无校正": (X_tr, y_tr)}
    # 2. RUS（随机欠采样多数类至 1:1）
    pick0 = rng.choice(idx0, size=len(idx1), replace=False)
    idx_rus = np.concatenate([idx1, pick0])
    datasets["随机欠采样（RUS）"] = (X_tr[idx_rus], y_tr[idx_rus])
    # 3. ROS（随机过采样少数类至 1:1）
    pick1 = rng.choice(idx1, size=len(idx0), replace=True)
    idx_ros = np.concatenate([idx0, pick1])
    datasets["随机过采样（ROS）"] = (X_tr[idx_ros], y_tr[idx_ros])
    # 4. SMOTE（k=5 合成少数类至 1:1）
    datasets["SMOTE"] = smote_resample(X_tr, y_tr, rng, k=5)

    styles = {
        "无校正": (sp.BLUE, "-", 1.9),
        "随机欠采样（RUS）": (sp.VERMILLION, "--", 1.5),
        "随机过采样（ROS）": (sp.GREEN, "-.", 1.5),
        "SMOTE": (sp.PURPLE, ":", 1.8),
    }

    preds = {}
    metrics_info = {}
    for name, (Xd, yd) in datasets.items():
        clf = LogisticRegression(C=1e6, max_iter=500).fit(Xd, yd)
        pr = np.clip(clf.predict_proba(X_te)[:, 1], 1e-6, 1 - 1e-6)
        lp_te = logit(pr)
        c_val = roc_auc_score(y_te, pr)
        # 校准截距 a（固定斜率=1）与校准斜率 b
        m_int = sm.GLM(y_te, np.ones((n_test, 1)), family=sm.families.Binomial(), offset=lp_te).fit()
        a_cal = float(m_int.params[0])
        m_slp = sm.Logit(y_te, sm.add_constant(lp_te)).fit(disp=0)
        b_cal = float(m_slp.params[1])
        preds[name] = pr
        metrics_info[name] = (c_val, a_cal, b_cal, float(pr.mean()))

    prev_te = float(y_te.mean())
    prev_tr = float(y_tr.mean())
    theo_shift = float(np.log((1.0 - prev_tr) / prev_tr))
    print(
        f"[N27-imbalance] 训练集 n={n_train} (事件 {int(y_tr.sum())}, {prev_tr:.1%}), "
        f"测试集 n={n_test} (事件 {int(y_te.sum())}, {prev_te:.1%}), "
        f"理论截距平移 Δα = +{theo_shift:.2f} (预期校准截距 ≈ -{theo_shift:.2f}), 耗时={time.time() - t0:.1f}s"
    )
    for name, (cv, ac, bc, pm) in metrics_info.items():
        print(f"  {name}: c={cv:.3f}, 平均预测风险={pm:.1%}, 校准截距 a={ac:+.2f}, 校准斜率 b={bc:.2f}")

    # 决策曲线：计算各阈值净获益
    t_grid = np.linspace(0.01, 0.50, 99)
    nb_all = prev_te - (1.0 - prev_te) * (t_grid / (1.0 - t_grid))
    nb_models = {}
    for name, pr in preds.items():
        nbs = []
        for t in t_grid:
            hi = pr >= t
            tp = np.sum(hi & (y_te == 1)) / n_test
            fp = np.sum(hi & (y_te == 0)) / n_test
            nbs.append(tp - fp * (t / (1.0 - t)))
        nb_models[name] = np.array(nbs)

    for t_chk in [0.10, 0.20, 0.30]:
        idx_t = int(np.argmin(np.abs(t_grid - t_chk)))
        vals_str = ", ".join(f"{nm}={nb_models[nm][idx_t]:+.4f}" for nm in datasets)
        print(f"  阈值 t={t_grid[idx_t]:.2f} 净获益: 全部治疗={nb_all[idx_t]:+.4f}, {vals_str}")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35))

    # 面板 A：平滑校准曲线（在 logit 尺度上以二次多项式 logistic 回归拟合平滑校准曲线，覆盖 1%–99% 预测范围）
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=sp.CONTEXT, ls=":", lw=1.0, label="理想校准线")
    for name, pr in preds.items():
        col, ls, lw = styles[name]
        lp = logit(pr)
        X_cal = np.column_stack([np.ones_like(lp), lp, lp ** 2])
        m_cal = sm.Logit(y_te, X_cal).fit(disp=0)
        p_lo, p_hi = np.quantile(pr, [0.005, 0.995])
        px = np.linspace(p_lo, p_hi, 120)
        lp_g = logit(px)
        py = m_cal.predict(np.column_stack([np.ones_like(lp_g), lp_g, lp_g ** 2]))
        cv, ac, bc, _ = metrics_info[name]
        lab = f"{name} ($c$={cv:.2f}, $a$={ac:+.2f})"
        ax.plot(px, py, color=col, ls=ls, lw=lw, label=lab)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("模型预测事件概率")
    ax.set_ylabel("测试集观测事件比例")
    ax.set_title("A. 校准曲线：不平衡校正严重高估风险", loc="left")
    ax.legend(loc="upper left", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # 面板 B：临床决策曲线分析（DCA）
    ax = axes[1]
    ax.axhline(0.0, color=sp.INK2, ls="-", lw=0.85, label="全部不治疗")
    ax.plot(t_grid, nb_all, color=sp.CONTEXT, ls="--", lw=1.0, label="全部治疗")
    for name in datasets:
        col, ls, lw = styles[name]
        ax.plot(t_grid, nb_models[name], color=col, ls=ls, lw=lw, label=name)
    ax.set_xlim(0.0, 0.45)
    ax.set_ylim(-0.18, 0.115)
    ax.set_xlabel("临床决策阈值 $t$")
    ax.set_ylabel("净获益（NB）")
    ax.set_title("B. 决策曲线：过度治疗致净获益跌破零线", loc="left")
    idx_ann = int(np.argmin(np.abs(t_grid - 0.21)))
    ax.annotate(
        "失准模型净获益 < 0\n（劣于全部不治疗）",
        xy=(0.21, nb_models["SMOTE"][idx_ann]),
        xytext=(0.26, -0.068),
        fontsize=6.3, color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.85),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=1.8),
    )
    ax.legend(loc="upper right", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "N27-imbalance")


def fig_metrics():
    """N27-metrics：解析双正态完美校准模型下各类指标随患病率与决策阈值的变化。"""
    # 设定 S|Y=0 ~ N(0,1), S|Y=1 ~ N(mu,1)，使 AUROC 精确等于 0.85
    auroc_target = 0.85
    mu = float(np.sqrt(2.0) * norm.ppf(auroc_target))

    def metrics_at(pi, t):
        """完美校准模型在患病率 pi 与阈值 t 处的精确解析指标。"""
        # 后验 logit(p(s)) = logit(pi) + mu*s - 0.5*mu^2 >= logit(t)
        s_star = (logit(t) - logit(pi) + 0.5 * mu ** 2) / mu
        sens = float(norm.sf(s_star - mu))
        spec = float(norm.cdf(s_star))
        tp = pi * sens
        fp = (1.0 - pi) * (1.0 - spec)
        tn = (1.0 - pi) * spec
        fn = pi * (1.0 - sens)
        acc = tp + tn
        youden = sens + spec - 1.0
        ppv = tp / (tp + fp) if (tp + fp) > 1e-15 else 0.0
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 1e-15 else 0.0
        nb = tp - fp * (t / (1.0 - t))
        snb = nb / pi
        return acc, youden, f1, sens, spec, ppv, nb, snb

    def exact_auprc(pi):
        """解析积分计算 AUPRC = ∫_0^1 PPV(recall) d(recall)。"""
        def integrand(r):
            r_c = np.clip(r, 1e-10, 1.0 - 1e-10)
            s = mu + norm.isf(r_c)  # sens(s) = r
            fpr = norm.sf(s)
            denom = pi * r_c + (1.0 - pi) * fpr
            return (pi * r_c) / denom if denom > 0 else 0.0
        val, _ = quad(integrand, 0.0, 1.0, limit=200)
        return float(val)

    # 面板 A：患病率 pi 从 0.01 到 0.50（固定 AUROC = 0.85，固定切点 t = 0.50）
    pi_grid = np.linspace(0.01, 0.50, 80)
    auroc_arr = np.full_like(pi_grid, auroc_target)
    auprc_arr = np.array([exact_auprc(pi) for pi in pi_grid])
    acc50_arr = np.array([metrics_at(pi, 0.50)[0] for pi in pi_grid])
    f150_arr = np.array([metrics_at(pi, 0.50)[2] for pi in pi_grid])

    # 面板 B：固定患病率 pi = 0.15，阈值 t 从 0.02 到 0.70
    pi0 = 0.15
    t_grid = np.linspace(0.02, 0.70, 200)
    res_b = np.array([metrics_at(pi0, t) for t in t_grid])
    acc_b = res_b[:, 0]
    youd_b = res_b[:, 1]
    f1_b = res_b[:, 2]
    snb_b = res_b[:, 7]
    snb_all = (pi0 - (1.0 - pi0) * (t_grid / (1.0 - t_grid))) / pi0

    t_acc_opt = float(t_grid[np.argmax(acc_b)])
    t_youd_opt = float(t_grid[np.argmax(youd_b)])
    t_f1_opt = float(t_grid[np.argmax(f1_b)])

    print(f"[N27-metrics] 解析双正态模型 (mu={mu:.4f}, 恒定 AUROC={auroc_target:.3f})")
    for pi_chk in [0.01, 0.05, 0.15, 0.50]:
        a_p = exact_auprc(pi_chk)
        ac, _, f1v, se, spc, _, _, _ = metrics_at(pi_chk, 0.50)
        print(f"  面板 A pi={pi_chk:.2f}: AUROC=0.850, AUPRC={a_p:.3f}, 准确率(t=0.5)={ac:.3f}, F1(t=0.5)={f1v:.3f}, 灵敏度={se:.3f}")
    print(
        f"  面板 B (pi={pi0:.2f}): 准确率峰值 t={t_acc_opt:.2f} ({acc_b.max():.3f}), "
        f"Youden 峰值 t={t_youd_opt:.2f} ({youd_b.max():.3f}), "
        f"F1 峰值 t={t_f1_opt:.2f} ({f1_b.max():.3f}); "
        f"在 t=0.10 时 sNB={metrics_at(pi0, 0.10)[7]:.3f} (全部治疗 sNB={(pi0 - (1 - pi0) * (0.10 / 0.90)) / pi0:.3f})"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35))

    # 面板 A：随患病率变化
    ax = axes[0]
    ax.plot(pi_grid * 100, auroc_arr, color=sp.BLUE, lw=1.7, label="AUROC（恒定 0.85）")
    ax.plot(pi_grid * 100, auprc_arr, color=sp.GREEN, lw=1.6, ls="-.", label="AUPRC（强依赖患病率）")
    ax.plot(pi_grid * 100, acc50_arr, color=sp.VERMILLION, lw=1.6, ls="--", label="准确率（$t = 0.50$）")
    ax.plot(pi_grid * 100, f150_arr, color=sp.PURPLE, lw=1.6, ls=":", label="F1 分数（$t = 0.50$）")
    ax.annotate(
        f"患病率 1% 时\n准确率达 {acc50_arr[0]:.1%}",
        xy=(1.0, acc50_arr[0]), xytext=(12, 0.92),
        fontsize=6.4, color=sp.VERMILLION,
        arrowprops=dict(arrowstyle="->", color=sp.VERMILLION, lw=0.85),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=1.6),
    )
    ax.set_xlim(0, 51)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("人群事件患病率（%）")
    ax.set_ylabel("指标取值")
    ax.set_title("A. 固定区分度时指标随患病率漂移", loc="left")
    ax.legend(loc="lower right", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # 面板 B：随决策阈值变化（标出各分类指标隐含的最优切点）
    ax = axes[1]
    ax.axhline(0.0, color=sp.INK2, ls="-", lw=0.75)
    ax.plot(t_grid, np.maximum(snb_all, -0.15), color=sp.CONTEXT, ls=":", lw=1.0, label="全部治疗（sNB）")
    ax.plot(t_grid, snb_b, color=sp.BLUE, lw=1.8, label="标准化净获益（sNB）")
    ax.plot(t_grid, acc_b, color=sp.VERMILLION, ls="--", lw=1.4, label="准确率")
    ax.plot(t_grid, youd_b, color=sp.GREEN, ls="-.", lw=1.4, label="Youden 指数")
    ax.plot(t_grid, f1_b, color=sp.PURPLE, ls=":", lw=1.7, label="F1 分数")

    # 标出三个分类指标的峰值切点
    ax.scatter([t_acc_opt], [acc_b.max()], s=26, color=sp.VERMILLION, zorder=5)
    ax.scatter([t_youd_opt], [youd_b.max()], s=26, color=sp.GREEN, zorder=5)
    ax.scatter([t_f1_opt], [f1_b.max()], s=26, color=sp.PURPLE, zorder=5)

    ax.annotate(
        f"准确率峰值 $t = {t_acc_opt:.2f}$",
        xy=(t_acc_opt, acc_b.max()), xytext=(0.43, 0.995),
        fontsize=6.3, color=sp.VERMILLION, ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=sp.VERMILLION, lw=0.85),
        bbox=dict(fc="white", ec="none", alpha=0.90, pad=1.0),
    )
    ax.annotate(
        f"Youden 峰值\n$t = \\pi = {t_youd_opt:.2f}$",
        xy=(t_youd_opt, youd_b.max()), xytext=(0.145, 0.29),
        fontsize=6.2, color=sp.GREEN, ha="center",
        arrowprops=dict(arrowstyle="->", color=sp.GREEN, lw=0.8),
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0),
    )
    ax.annotate(
        f"F1 峰值\n$t = {t_f1_opt:.2f}$",
        xy=(t_f1_opt, f1_b.max()), xytext=(0.36, 0.16),
        fontsize=6.2, color=sp.PURPLE, ha="center",
        arrowprops=dict(arrowstyle="->", color=sp.PURPLE, lw=0.8),
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0),
    )

    ax.set_xlim(0.0, 0.70)
    ax.set_ylim(-0.08, 1.09)
    ax.set_xlabel(r"决策阈值 $t$（固定患病率 $\pi = 15\%$）")
    ax.set_ylabel("指标取值")
    ax.set_title("B. 各分类指标隐含不同的最优切点", loc="left")
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.795),
        fontsize=5.8,
        ncol=1,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor=sp.GRID,
    )

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "N27-metrics")


def main():
    t_all = time.time()
    fig_learning_curve()
    fig_leakage_noise()
    fig_imbalance()
    fig_metrics()
    print(f"[DONE] 全部 4 张统计图已生成至 {OUT.resolve()}，总耗时 {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
