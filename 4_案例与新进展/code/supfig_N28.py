"""N28 第 28 章补充图（干预下的预测：预测与因果）。
运行方式：
  在 work/ 下运行：python3 supfig_N28.py
  或在卷四目录（4_案例与新进展/）下运行：SUPFIG_OUT=figures/sup python3 code/supfig_N28.py
输出目录由环境变量 SUPFIG_OUT 指定（默认 figures/sup），同时保存 PDF 与 PNG。
图中引用的数字在运行时打印，图注与正文以打印结果为准。

N28-treat-prop     开发队列治疗比例与适应证混杂对传统模型预测风险的影响（28.2 节）
N28-predictimands  四种预测估计目标（predictimand）在同一模拟生存队列中的累积风险曲线（28.3 节）
N28-paradox        模型部署前后的校准曲线变化（治疗悖论）与朴素重拟合导致的漏治风险（28.4 节）
N28-cf-eval        直接评价（朴素法、子集法）与反事实加权评价（IPW、DR）的校准曲线与指标对照（28.7 节）
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_n28")

import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from scipy.special import expit, logit

# 优先加载当前目录 scripts/sci_palette.py，其次回退到卷四脚本目录
_FALLBACK_SCRIPTS = (Path(__file__).resolve().parents[1] / "scripts")
if Path("scripts/sci_palette.py").is_file():
    sys.path.insert(0, "scripts")
elif (_FALLBACK_SCRIPTS / "sci_palette.py").is_file():
    sys.path.insert(0, str(_FALLBACK_SCRIPTS))
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def _solve_intercept(linpart, target_mean):
    """二分法求解 logistic 截距使平均概率等于 target_mean。"""
    lo, hi = -15.0, 15.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if expit(mid + linpart).mean() < target_mean:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _weighted_auc(y, score, w):
    """计算（加权）成对 ROC 曲线下面积（AUC），精确按 Boyer (2025) 式 (A16) 实现。"""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    w = np.asarray(w, dtype=float)
    pos = y == 1
    neg = y == 0
    s_pos, w_pos = score[pos], w[pos]
    s_neg, w_neg = score[neg], w[neg]
    if len(s_pos) == 0 or len(s_neg) == 0:
        return np.nan
    # 按分数排序并用前缀和在 O(n log n) 内精确计算加权成对一致比例
    order_neg = np.argsort(s_neg)
    s_neg_s = s_neg[order_neg]
    w_neg_s = w_neg[order_neg]
    cum_w_neg = np.cumsum(w_neg_s)
    idx_lt = np.searchsorted(s_neg_s, s_pos, side="left")
    idx_le = np.searchsorted(s_neg_s, s_pos, side="right")
    w_lt = np.where(idx_lt > 0, cum_w_neg[np.maximum(idx_lt - 1, 0)], 0.0)
    w_le = np.where(idx_le > 0, cum_w_neg[np.maximum(idx_le - 1, 0)], 0.0)
    w_eq = w_le - w_lt
    num = np.sum(w_pos * (w_lt + 0.5 * w_eq))
    den = np.sum(w_pos) * np.sum(w_neg)
    return float(num / den)


def fig_treat_prop(seed=2801):
    """N28-treat-prop：治疗比例与适应证混杂对忽略治疗模型预测风险的影响。"""
    rng = np.random.default_rng(seed)
    n = 40000
    x = rng.normal(0.0, 1.0, size=n)
    x_grid = np.linspace(-2.0, 2.5, 250)
    true_curve = expit(-1.6 + 1.1 * x_grid)
    true_mean = float(expit(-1.6 + 1.1 * x).mean())
    true_at_15 = float(expit(-1.6 + 1.1 * 1.5))

    prev_list = [0.0, 0.15, 0.30, 0.45, 0.60]
    curves_ign = {}
    curve_ipw_60 = None
    summary_rows = []

    for p_tr in prev_list:
        if p_tr == 0.0:
            a = np.zeros(n, dtype=int)
        else:
            alpha_a = _solve_intercept(1.2 * x, p_tr)
            a = rng.binomial(1, expit(alpha_a + 1.2 * x))
        p_y = expit(-1.6 + 1.1 * x - 1.1 * a)
        y = rng.binomial(1, p_y)

        # 忽略治疗模型
        m_ign = sm.Logit(y, sm.add_constant(x)).fit(disp=0)
        pred_ign_grid = m_ign.predict(sm.add_constant(x_grid))
        pred_ign_all = m_ign.predict(sm.add_constant(x))
        ign_at_15 = float(m_ign.predict([1.0, 1.5])[0])
        ign_slope = float(m_ign.params[1])

        # IPW 反事实模型（针对 A=0 未治疗风险）
        if p_tr == 0.0:
            pred_ipw_all = pred_ign_all
            ipw_at_15 = ign_at_15
            ipw_slope = ign_slope
        else:
            m_ps = sm.Logit(a, sm.add_constant(x)).fit(disp=0)
            p_untreated = np.clip(1.0 - m_ps.predict(sm.add_constant(x)), 1e-4, 1.0)
            w_untreated = np.where(a == 0, 1.0 / p_untreated, 0.0)
            idx0 = a == 0
            m_ipw = sm.GLM(
                y[idx0], sm.add_constant(x[idx0]),
                family=sm.families.Binomial(), freq_weights=w_untreated[idx0]
            ).fit()
            pred_ipw_all = m_ipw.predict(sm.add_constant(x))
            ipw_at_15 = float(m_ipw.predict([1.0, 1.5])[0])
            ipw_slope = float(m_ipw.params[1])
            if np.isclose(p_tr, 0.60):
                curve_ipw_60 = m_ipw.predict(sm.add_constant(x_grid))

        if p_tr in (0.15, 0.30, 0.60):
            curves_ign[p_tr] = pred_ign_grid

        summary_rows.append({
            "p_tr": p_tr,
            "obs_tr": float(a.mean()),
            "ign_mean": float(pred_ign_all.mean()),
            "ipw_mean": float(pred_ipw_all.mean()),
            "ign_15": ign_at_15,
            "ipw_15": ipw_at_15,
            "ign_slope": ign_slope,
            "ipw_slope": ipw_slope,
        })

    print(f"[N28-treat-prop] 真实未治疗平均风险={true_mean:.1%}，X=1.5 处真实未治风险={true_at_15:.1%}（真实斜率=1.10）")
    for r in summary_rows:
        print(
            f"  治疗比例 {r['p_tr']:.0%}：忽略治疗均值={r['ign_mean']:.1%} (X=1.5 预测={r['ign_15']:.1%}, "
            f"系数={r['ign_slope']:.2f}) | IPW 均值={r['ipw_mean']:.1%} (X=1.5 预测={r['ipw_15']:.1%}, 系数={r['ipw_slope']:.2f})"
        )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.15), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # 左图：不同治疗比例下的预测风险曲线
    ax = axes[0]
    ax.plot(x_grid, true_curve * 100, color=sp.INK, lw=1.9, label="真实未治疗风险", zorder=4)
    ax.plot(x_grid, curves_ign[0.15] * 100, color=sp.SKY, lw=1.4, label="忽略治疗（15% 获治）", zorder=2)
    ax.plot(x_grid, curves_ign[0.30] * 100, color=sp.ORANGE, lw=1.4, label="忽略治疗（30% 获治）", zorder=2)
    ax.plot(x_grid, curves_ign[0.60] * 100, color=sp.CONTRAST, lw=1.5, label="忽略治疗（60% 获治）", zorder=3)
    ax.plot(x_grid, curve_ipw_60 * 100, color=sp.GREEN, lw=1.5, ls="--", label="IPW 反事实（60% 获治）", zorder=5)

    r60 = summary_rows[-1]
    ax.annotate(
        "", xy=(1.5, r60["ign_15"] * 100), xytext=(1.5, true_at_15 * 100),
        arrowprops=dict(arrowstyle="<->", color=sp.CONTRAST, lw=1.1),
    )
    ax.annotate(
        f"$X=1.5$ 低估 {(true_at_15 - r60['ign_15'])*100:.1f} 个百分点\n({true_at_15*100:.1f}% → {r60['ign_15']*100:.1f}%)",
        xy=(1.5, 0.5 * (true_at_15 + r60["ign_15"]) * 100),
        xytext=(0.55, 10.5),
        fontsize=6.3, color=sp.CONTRAST, va="center", ha="left",
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.85, connectionstyle="arc3,rad=0.18"),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, alpha=0.95, pad=1.8),
    )
    ax.set_xlim(-2.0, 2.55)
    ax.set_ylim(0, 82)
    ax.set_xlabel(r"基线危险评分 $X$")
    ax.set_ylabel("预测结局风险（%）")
    ax.set_title("A. 预测曲线随治疗比例下移", loc="left")
    ax.legend(loc="upper left", fontsize=6.2)

    # 右图：高危患者（X=1.5）预测风险偏倚与总体平均风险偏倚
    ax = axes[1]
    pts = np.array([r["p_tr"] * 100 for r in summary_rows])
    bias_hi_ign = np.array([(r["ign_15"] - true_at_15) * 100 for r in summary_rows])
    bias_hi_ipw = np.array([(r["ipw_15"] - true_at_15) * 100 for r in summary_rows])
    bias_mn_ign = np.array([(r["ign_mean"] - true_mean) * 100 for r in summary_rows])
    bias_mn_ipw = np.array([(r["ipw_mean"] - true_mean) * 100 for r in summary_rows])

    ax.axhline(0.0, color=sp.CONTEXT, ls=":", lw=0.9)
    ax.plot(pts, bias_hi_ign, color=sp.CONTRAST, marker="s", ms=4.5, lw=1.5, label=r"忽略治疗：高危者 ($X=1.5$)")
    ax.plot(pts, bias_mn_ign, color=sp.ORANGE, marker="o", ms=4.2, lw=1.4, ls="-.", label="忽略治疗：全人群均值")
    ax.plot(pts, bias_hi_ipw, color=sp.GREEN, marker="^", ms=4.5, lw=1.4, ls="--", label=r"IPW 反事实：高危者 ($X=1.5$)")
    ax.plot(pts, bias_mn_ipw, color=sp.FOCAL, marker="d", ms=3.8, lw=1.2, ls=":", label="IPW 反事实：全人群均值")

    ax.set_xlim(-3, 64)
    ax.set_ylim(-28, 6)
    ax.set_xticks([0, 15, 30, 45, 60])
    ax.set_xlabel("开发队列治疗覆盖比例（%）")
    ax.set_ylabel("相对真实未治疗风险的偏倚（百分点）")
    ax.set_title("B. 未治疗风险的低估幅度随治疗比例增大", loc="left")
    ax.legend(loc="lower left", fontsize=6.1)

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "N28-treat-prop")


def fig_predictimands(seed=2802):
    """N28-predictimands：同一模拟透析-移植队列中四种 predictimand 的 10 年累积风险曲线。"""
    rng = np.random.default_rng(seed)
    n = 16000
    # 模拟 10 年、每 0.25 年（季）一个时间步（共 40 步），含基线年龄与时变合并症负荷 L(t)
    dt = 0.25
    n_steps = 40
    t_grid = np.arange(0, n_steps + 1) * dt

    # 生成两组代表性基线档案：50 岁与 70 岁各一半，便于精确估计条件累积风险
    ages = np.concatenate([np.full(n // 2, 50.0), np.full(n // 2, 70.0)])
    age_c = (ages - 60.0) / 10.0  # 50 岁为 -1，70 岁为 +1

    # 时变合并症/衰弱负荷 L(t)：随时间略增长，更高 L(t) 升高死亡危险率但降低移植机会
    L = rng.normal(0.0, 0.7, size=n)
    treated = np.zeros(n, dtype=bool)
    alive_obs = np.ones(n, dtype=bool)
    alive_hyp = np.ones(n, dtype=bool)

    T_obs = np.full(n, np.inf)
    V_obs = np.full(n, np.inf)
    T_hyp = np.full(n, np.inf)

    # 同步生成观测世界与假想不治疗世界（共用随机噪声实现精准对照）
    L_hyp = L.copy()
    for step in range(1, n_steps + 1):
        t_now = step * dt
        # 观测世界：若仍存活且未移植，按当前 (age, L) 决定是否移植
        can_tx = alive_obs & (~treated)
        # 50 岁移植年强度显著高于 70 岁；L 越低（越健康）移植率越高
        haz_tx = 0.145 * np.exp(-0.95 * age_c - 0.55 * L)
        p_tx = 1.0 - np.exp(-haz_tx * dt)
        u_tx = rng.random(n)
        new_tx = can_tx & (u_tx < p_tx)
        treated[new_tx] = True
        V_obs[new_tx] = t_now

        # 死亡危险率：移植使死亡危险率降至 0.30 倍；L 升高死亡危险率
        haz_d_obs = 0.115 * np.exp(0.45 * age_c + 0.48 * L + np.where(treated, np.log(0.30), 0.0))
        haz_d_hyp = 0.115 * np.exp(0.45 * age_c + 0.48 * L_hyp)
        p_d_obs = 1.0 - np.exp(-haz_d_obs * dt)
        p_d_hyp = 1.0 - np.exp(-haz_d_hyp * dt)
        u_d = rng.random(n)

        died_obs = alive_obs & (u_d < p_d_obs)
        alive_obs[died_obs] = False
        T_obs[died_obs] = t_now

        died_hyp = alive_hyp & (u_d < p_d_hyp)
        alive_hyp[died_hyp] = False
        T_hyp[died_hyp] = t_now

        # 时变协变量演化（移植后 L 恶化减缓）
        eps_L = rng.normal(0.0, 0.16, size=n)
        L = L + np.where(treated, 0.01, 0.04) + eps_L
        L_hyp = L_hyp + 0.04 + eps_L

    def calc_curves(mask):
        m = mask.sum()
        comp = np.array([np.mean(np.minimum(T_obs[mask], V_obs[mask]) <= t) for t in t_grid])
        hyp = np.array([np.mean(T_hyp[mask] <= t) for t in t_grid])
        ign = np.array([np.mean(T_obs[mask] <= t) for t in t_grid])
        wu = np.array([np.mean((T_obs[mask] <= t) & (T_obs[mask] < V_obs[mask])) for t in t_grid])
        # 同时计算“在移植处简单删失（未用 IPCW）”的 1-KM，展示忽略时变混杂时的偏移
        surv_naive = np.ones_like(t_grid)
        s = 1.0
        for idx_t in range(1, len(t_grid)):
            t_now = t_grid[idx_t]
            at_risk = (T_obs[mask] >= t_now) & (V_obs[mask] > t_now)
            deaths = (T_obs[mask] == t_now) & (V_obs[mask] > t_now)
            if at_risk.sum() > 0:
                s *= (1.0 - deaths.sum() / at_risk.sum())
            surv_naive[idx_t] = s
        naive_cens = 1.0 - surv_naive
        tx_10 = float(np.mean(V_obs[mask] <= 10.0))
        return comp, hyp, ign, wu, naive_cens, tx_10, m

    c50 = calc_curves(ages == 50.0)
    c70 = calc_curves(ages == 70.0)

    print(
        f"[N28-predictimands] 50 岁（10年移植率 {c50[5]:.1%}）：复合={c50[0][-1]:.1%}，"
        f"假想不治疗={c50[1][-1]:.1%}（简单删失={c50[4][-1]:.1%}），忽略治疗={c50[2][-1]:.1%}，治疗开始前={c50[3][-1]:.1%}"
    )
    print(
        f"[N28-predictimands] 70 岁（10年移植率 {c70[5]:.1%}）：复合={c70[0][-1]:.1%}，"
        f"假想不治疗={c70[1][-1]:.1%}（简单删失={c70[4][-1]:.1%}），忽略治疗={c70[2][-1]:.1%}，治疗开始前={c70[3][-1]:.1%}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.45), sharey=True)
    panels = [
        (axes[0], c50, f"A. 50 岁患者（10 年获治率 {c50[5]:.0%}）", True),
        (axes[1], c70, f"B. 70 岁患者（10 年获治率 {c70[5]:.0%}）", False),
    ]

    for ax, res, title, show_naive_lbl in panels:
        comp, hyp, ign, wu, naive_cens, _, _ = res
        ax.plot(t_grid, comp * 100, color=sp.CONTRAST, lw=1.7, label="复合结局（事件或治疗）")
        ax.plot(t_grid, hyp * 100, color=sp.FOCAL, lw=1.7, label="假想不治疗（反事实）")
        ax.plot(t_grid, naive_cens * 100, color=sp.SKY, lw=1.3, ls=":", label="治疗时简单删失（有偏）")
        ax.plot(t_grid, ign * 100, color=sp.INK, lw=1.6, ls="--", label="忽略治疗（现行诊疗）")
        ax.plot(t_grid, wu * 100, color=sp.GREEN, lw=1.7, ls="-.", label="治疗开始前（竞争风险）")

        # 右端数值标注（自动错开避免重叠）
        end_items = [
            (comp[-1] * 100, sp.CONTRAST, f"{comp[-1]*100:.0f}%"),
            (hyp[-1] * 100, sp.FOCAL, f"{hyp[-1]*100:.0f}%"),
            (ign[-1] * 100, sp.INK, f"{ign[-1]*100:.0f}%"),
            (wu[-1] * 100, sp.GREEN, f"{wu[-1]*100:.0f}%"),
        ]
        if show_naive_lbl:
            end_items.append((naive_cens[-1] * 100, sp.SKY, f"{naive_cens[-1]*100:.0f}%"))
        ys_sorted = sorted(range(len(end_items)), key=lambda i: end_items[i][0])
        y_pos = [item[0] for item in end_items]
        for k_i in range(1, len(ys_sorted)):
            prev_idx, cur_idx = ys_sorted[k_i - 1], ys_sorted[k_i]
            if y_pos[cur_idx] - y_pos[prev_idx] < 6.5:
                y_pos[cur_idx] = y_pos[prev_idx] + 6.5
        for idx_e, (_, col, txt) in enumerate(end_items):
            ax.text(10.18, y_pos[idx_e], txt, fontsize=6.8, color=col,
                    va="center", ha="left", fontweight="bold")

        ax.set_xlim(0, 11.45)
        ax.set_ylim(0, 104)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.set_xlabel("随访时间（年）")
        ax.set_title(title, loc="left")

    axes[0].set_ylabel("累积发生风险（%）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.03),
               ncol=3, fontsize=6.4, frameon=False, columnspacing=1.2, handlelength=2.2)
    fig.tight_layout(rect=[0, 0, 1, 0.89], w_pad=1.0)
    sp.save(fig, OUT / "N28-predictimands")


def fig_paradox(seed=2803):
    """N28-paradox：模型部署前后校准曲线变化（治疗悖论）与朴素重拟合导致的低估漏治。"""
    rng = np.random.default_rng(seed)
    n_pre, n_post = 12000, 12000
    thresh = 0.20

    # 部署前开发与基线验证数据（无目标干预）
    x_dev = rng.normal(0.0, 1.0, size=n_pre)
    y_dev = rng.binomial(1, expit(-1.8 + 1.2 * x_dev))
    m_pre = sm.Logit(y_dev, sm.add_constant(x_dev)).fit(disp=0)

    x_pre = rng.normal(0.0, 1.0, size=n_pre)
    y_pre = rng.binomial(1, expit(-1.8 + 1.2 * x_pre))
    p_pre = m_pre.predict(sm.add_constant(x_pre))

    # 部署后队列：预测风险 >= 20% 触发高比例有效干预（OR = exp(-1.35) ≈ 0.26）
    x_post = rng.normal(0.0, 1.0, size=n_post)
    p_post_pred = m_pre.predict(sm.add_constant(x_post))
    p_treat = 0.04 + 0.84 * expit((p_post_pred - thresh) / 0.025)
    a_post = rng.binomial(1, p_treat)
    y_post = rng.binomial(1, expit(-1.8 + 1.2 * x_post - 1.35 * a_post))

    # 十分位分箱校准
    def decile_cal(pred, obs, g=10):
        qs = np.quantile(pred, np.linspace(0, 1, g + 1))
        qs[0] -= 1e-9
        qs[-1] += 1e-9
        px, py = [], []
        for k in range(g):
            m = (pred > qs[k]) & (pred <= qs[k + 1])
            px.append(pred[m].mean())
            py.append(obs[m].mean())
        return np.array(px), np.array(py)

    px_pre, py_pre = decile_cal(p_pre, y_pre)
    px_post, py_post = decile_cal(p_post_pred, y_post)

    # 校准截距、斜率与 O/E 比
    oe_pre = float(y_pre.mean() / p_pre.mean())
    oe_post = float(y_post.mean() / p_post_pred.mean())
    lp_pre = logit(np.clip(p_pre, 1e-6, 1 - 1e-6))
    lp_post = logit(np.clip(p_post_pred, 1e-6, 1 - 1e-6))
    slope_pre = float(sm.Logit(y_pre, sm.add_constant(lp_pre)).fit(disp=0).params[1])
    slope_post = float(sm.Logit(y_post, sm.add_constant(lp_post)).fit(disp=0).params[1])
    high_mask = p_post_pred >= thresh
    obs_hi_post = float(y_post[high_mask].mean())
    pred_hi_post = float(p_post_pred[high_mask].mean())
    treat_hi_post = float(a_post[high_mask].mean())

    # 朴素重拟合：误把部署后“高估”当作模型漂移，用 (x_post, y_post) 直接重拟合
    m_refit = sm.Logit(y_post, sm.add_constant(x_post)).fit(disp=0)
    x_new = rng.normal(0.0, 1.0, size=20000)
    p_true_new = expit(-1.8 + 1.2 * x_new)
    p_refit_new = m_refit.predict(sm.add_constant(x_new))
    need_treat = p_true_new >= thresh
    missed_rate = float(np.mean(p_refit_new[need_treat] < thresh))

    p_grid_x = np.linspace(-2.0, 2.6, 250)
    p_true_grid = expit(-1.8 + 1.2 * p_grid_x)
    p_refit_grid = m_refit.predict(sm.add_constant(p_grid_x))
    refit_at_true35 = float(m_refit.predict([1.0, (logit(0.35) + 1.8) / 1.2])[0])

    print(
        f"[N28-paradox] 部署前：O/E={oe_pre:.2f}，校准斜率={slope_pre:.2f}；"
        f"部署后（高危组治疗率 {treat_hi_post:.1%}）：O/E={oe_post:.2f}，校准斜率={slope_post:.2f}，"
        f"高危组预测均值={pred_hi_post:.1%} vs 观测事件率={obs_hi_post:.1%}"
    )
    print(
        f"[N28-paradox] 朴素重拟合用于新未治疗队列：真实高危者（p0>=20%）占比 {need_treat.mean():.1%}，"
        f"其中被朴素重拟合误判为低危（<20%）的漏治比例={missed_rate:.1%}；"
        f"真实未治风险 35% 处朴素重拟合仅预测 {refit_at_true35:.1%}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))

    # 左图：部署前 vs 部署后校准曲线
    ax = axes[0]
    ax.plot([0, 65], [0, 65], color=sp.CONTEXT, ls="--", lw=0.9, label="理想校准线")
    ax.axvline(thresh * 100, color=sp.INK2, ls=":", lw=1.0)
    ax.plot(px_pre * 100, py_pre * 100, color=sp.FOCAL, marker="o", ms=4.2, lw=1.5,
            label=f"部署前（$O/E$={oe_pre:.2f}，斜率={slope_pre:.2f}）")
    ax.plot(px_post * 100, py_post * 100, color=sp.CONTRAST, marker="s", ms=4.2, lw=1.5,
            label=f"部署后（$O/E$={oe_post:.2f}，斜率={slope_post:.2f}）")
    ax.text(thresh * 100 + 1.0, 2.5, "干预阈值 20%", fontsize=6.4, color=sp.INK2, ha="left", va="bottom",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))
    ax.annotate(
        "高危组获治后\n事件减少→看似高估",
        xy=(px_post[-2] * 100, py_post[-2] * 100),
        xytext=(34, 8),
        fontsize=6.4, color=sp.CONTRAST,
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.9),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=1.8),
    )
    ax.set_xlim(0, 62)
    ax.set_ylim(0, 62)
    ax.set_xlabel("原模型预测未治疗风险（%）")
    ax.set_ylabel("验证队列观测事件比例（%）")
    ax.set_title("A. 部署后表观校准下坠（治疗悖论）", loc="left")
    ax.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # 右图：朴素重拟合模型对新未治疗患者的预测严重低估与漏治区
    ax = axes[1]
    ax.plot([0, 65], [0, 65], color=sp.FOCAL, lw=1.5, ls="--", label="理想预测（45° 线）")
    ax.plot(p_true_grid * 100, p_refit_grid * 100, color=sp.CONTRAST, lw=1.7, label="部署后朴素重拟合模型")
    ax.axvline(thresh * 100, color=sp.INK2, ls=":", lw=0.9)
    ax.axhline(thresh * 100, color=sp.INK2, ls=":", lw=0.9)

    # 标出漏治区（真实风险 >= 20% 且重拟合预测 < 20%）
    miss_zone = (p_true_grid >= thresh) & (p_refit_grid < thresh)
    if miss_zone.any():
        ax.fill_between(
            p_true_grid[miss_zone] * 100,
            p_refit_grid[miss_zone] * 100,
            thresh * 100,
            color=sp.ORANGE, alpha=0.25, label=f"误判漏治区（漏治 {missed_rate:.0%} 高危者）"
        )
    ax.annotate(
        f"真实 35% → 仅预测 {refit_at_true35*100:.1f}%\n（低于 20% 而漏治）",
        xy=(35, refit_at_true35 * 100),
        xytext=(33, 6.5),
        fontsize=6.3, color=sp.CONTRAST, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.9),
        bbox=dict(fc="white", ec=sp.GRID, lw=0.5, pad=1.8),
    )
    ax.set_xlim(0, 62)
    ax.set_ylim(0, 62)
    ax.set_xlabel("新患者真实未治疗风险（%）")
    ax.set_ylabel("模型输出预测风险（%）")
    ax.set_title("B. 朴素重拟合导致高危漏治", loc="left")
    ax.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "N28-paradox")


def fig_cf_eval(seed=2804):
    """N28-cf-eval：直接评价（朴素法、子集法）与反事实加权评价（IPW、DR）的校准曲线与性能对照。"""
    rng = np.random.default_rng(seed)

    def gen_data(n, force_a=None):
        cov = np.array([[1.0, 0.35, 0.45], [0.35, 1.0, 0.35], [0.45, 0.35, 1.0]])
        Z = rng.multivariate_normal([0.0, 0.0, 0.0], cov, size=n)
        x1, x2, L = Z[:, 0], Z[:, 1], Z[:, 2]
        p_a = expit(-0.2 + 0.8 * x1 + 0.4 * x2 + 1.1 * L)
        a = np.full(n, force_a, dtype=int) if force_a is not None else rng.binomial(1, p_a)
        p_y = expit(-0.9 + 0.9 * x1 + 0.6 * x2 + 0.9 * L - 1.5 * a)
        y = rng.binomial(1, p_y)
        return x1, x2, L, a, y

    # 1. 开发集（N=16000）：只用部署可得预测因子 X*=(X1, X2)，但开发时可用完整混杂集 X=(X1, X2, L)
    x1_tr, x2_tr, L_tr, a_tr, y_tr = gen_data(16000)
    Xstar_tr = sm.add_constant(np.column_stack([x1_tr, x2_tr]))
    Xfull_tr = sm.add_constant(np.column_stack([x1_tr, x2_tr, L_tr]))

    # 模型 1：反事实定制模型（开发集 IPW 拟合未治风险）
    ps_tr = sm.Logit(a_tr, Xfull_tr).fit(disp=0).predict(Xfull_tr)
    e0_tr = np.clip(1.0 - ps_tr, 1e-3, 1.0)
    idx0_tr = a_tr == 0
    m_cf = sm.GLM(
        y_tr[idx0_tr], Xstar_tr[idx0_tr],
        family=sm.families.Binomial(), freq_weights=1.0 / e0_tr[idx0_tr]
    ).fit()

    # 模型 2：忽略治疗的常规模型
    m_naive = sm.Logit(y_tr, Xstar_tr).fit(disp=0)

    # 2. 独立观察性验证集（N=16000）与理想反事实真值验证集（N=100000, A=0）
    x1_te, x2_te, L_te, a_te, y_te = gen_data(16000)
    Xstar_te = sm.add_constant(np.column_stack([x1_te, x2_te]))
    Xfull_te = sm.add_constant(np.column_stack([x1_te, x2_te, L_te]))

    x1_gt, x2_gt, L_gt, _, y_gt = gen_data(100000, force_a=0)
    Xstar_gt = sm.add_constant(np.column_stack([x1_gt, x2_gt]))

    # 在验证集独立拟合倾向评分 e0(X) 与未治结局多余模型 m0(X)
    e0_te = np.clip(1.0 - sm.Logit(a_te, Xfull_te).fit(disp=0).predict(Xfull_te), 1e-3, 1.0)
    idx0_te = a_te == 0
    m0_te = sm.Logit(y_te[idx0_te], Xfull_te[idx0_te]).fit(disp=0).predict(Xfull_te)
    w_ipw_te = np.where(idx0_te, 1.0 / e0_te, 0.0)

    def eval_model(model, name):
        pred_te = model.predict(Xstar_te)
        pred_gt = model.predict(Xstar_gt)

        # 真实反事实指标
        bs_truth = float(np.mean((y_gt - pred_gt) ** 2))
        auc_truth = _weighted_auc(y_gt, pred_gt, np.ones(len(y_gt)))

        # 朴素直接评价（全验证集观测结局）
        bs_naive = float(np.mean((y_te - pred_te) ** 2))
        auc_naive = _weighted_auc(y_te, pred_te, np.ones(len(y_te)))

        # 仅未治疗子集评价（A=0 子集，不加权）
        bs_sub = float(np.mean((y_te[idx0_te] - pred_te[idx0_te]) ** 2))
        auc_sub = _weighted_auc(y_te[idx0_te], pred_te[idx0_te], np.ones(idx0_te.sum()))

        # IPW 反事实评价（Boyer 2025 式 (6) & (A16)）
        bs_ipw = float(np.mean(w_ipw_te * (y_te - pred_te) ** 2))
        auc_ipw = _weighted_auc(y_te[idx0_te], pred_te[idx0_te], 1.0 / e0_te[idx0_te])

        # DR 反事实评价（Boyer 2025 式 (7)，二分类条件平方损失 h0(X)=m0(1-pred)^2 + (1-m0)pred^2）
        h0 = m0_te * (1.0 - pred_te) ** 2 + (1.0 - m0_te) * (pred_te ** 2)
        bs_dr = float(np.mean(h0 + w_ipw_te * ((y_te - pred_te) ** 2 - h0)))

        # 结局回归（OM）反事实 AUC 作为 DR/OM 参照（Boyer 2025 式 (A15)）
        # 为保持 O(n log n) 速度，按 pred_te 排序利用前缀和精确计算 OM AUC
        order = np.argsort(pred_te)
        p_s = pred_te[order]
        m_s = m0_te[order]
        w0_s = 1.0 - m_s
        cum_w0 = np.cumsum(w0_s)
        idx_lt = np.searchsorted(p_s, p_s, side="left")
        idx_le = np.searchsorted(p_s, p_s, side="right")
        w_lt = np.where(idx_lt > 0, cum_w0[np.maximum(idx_lt - 1, 0)], 0.0)
        w_le = np.where(idx_le > 0, cum_w0[np.maximum(idx_le - 1, 0)], 0.0)
        auc_om = float(np.sum(m_s * (w_lt + 0.5 * (w_le - w_lt - w0_s))) / (np.sum(m_s) * np.sum(w0_s) - np.sum(m_s * w0_s)))

        print(
            f"[N28-cf-eval] {name} | Brier: 朴素={bs_naive:.4f}, 子集={bs_sub:.4f}, IPW={bs_ipw:.4f}, "
            f"DR={bs_dr:.4f}, 真值={bs_truth:.4f} | AUC: 朴素={auc_naive:.3f}, 子集={auc_sub:.3f}, "
            f"IPW={auc_ipw:.3f}, OM={auc_om:.3f}, 真值={auc_truth:.3f}"
        )
        return {
            "pred_te": pred_te, "pred_gt": pred_gt,
            "bs": [bs_naive, bs_sub, bs_ipw, bs_dr, bs_truth],
            "auc": [auc_naive, auc_sub, auc_ipw, auc_om, auc_truth],
        }

    print(f"[N28-cf-eval] 验证集治疗比例={a_te.mean():.1%}，观测事件率={y_te.mean():.1%}，真实未治事件率={y_gt.mean():.1%}")
    res_cf = eval_model(m_cf, "反事实定制模型")
    res_na = eval_model(m_naive, "忽略治疗模型")

    # 针对反事实定制模型计算 10 等分组校准曲线
    pred_cf = res_cf["pred_te"]
    qs = np.quantile(pred_cf, np.linspace(0, 1, 11))
    qs[0] -= 1e-9
    qs[-1] += 1e-9
    px_bins, py_naive, py_sub, py_ipw, py_truth = [], [], [], [], []
    pred_cf_gt = res_cf["pred_gt"]
    for k in range(10):
        m = (pred_cf > qs[k]) & (pred_cf <= qs[k + 1])
        m0 = m & idx0_te
        mg = (pred_cf_gt > qs[k]) & (pred_cf_gt <= qs[k + 1])
        px_bins.append(pred_cf[m].mean() * 100)
        py_naive.append(y_te[m].mean() * 100)
        py_sub.append(y_te[m0].mean() * 100)
        py_ipw.append((np.sum(w_ipw_te[m] * y_te[m]) / np.sum(w_ipw_te[m])) * 100)
        py_truth.append(y_gt[mg].mean() * 100)

    oe_naive = float(y_te.mean() / pred_cf.mean())
    oe_sub = float(y_te[idx0_te].mean() / pred_cf[idx0_te].mean())
    oe_ipw = float((np.sum(w_ipw_te * y_te) / np.sum(w_ipw_te)) / pred_cf.mean())
    oe_truth = float(y_gt.mean() / pred_cf_gt.mean())
    print(
        f"[N28-cf-eval] 反事实定制模型校准 O/E：朴素={oe_naive:.2f}，子集={oe_sub:.2f}，"
        f"IPW={oe_ipw:.2f}，真值={oe_truth:.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.25), gridspec_kw={"width_ratios": [1.05, 1.05]})

    # 左图：校准曲线对比（评估正确的反事实定制模型）
    ax = axes[0]
    ax.plot([0, 96], [0, 96], color=sp.CONTEXT, ls=":", lw=0.9)
    ax.plot(px_bins, py_truth, color=sp.INK, lw=1.7, ls="--", label=f"真实反事实（$O/E$={oe_truth:.2f}）", zorder=4)
    ax.plot(px_bins, py_ipw, color=sp.FOCAL, marker="o", ms=4.0, lw=1.6, label=f"IPW 加权评价（$O/E$={oe_ipw:.2f}）", zorder=5)
    ax.plot(px_bins, py_sub, color=sp.ORANGE, marker="^", ms=4.0, lw=1.4, ls="-.", label=f"仅未治疗子集（$O/E$={oe_sub:.2f}）", zorder=3)
    ax.plot(px_bins, py_naive, color=sp.CONTRAST, marker="s", ms=3.8, lw=1.4, label=f"朴素直接评价（$O/E$={oe_naive:.2f}）", zorder=2)

    ax.set_xlim(0, 96)
    ax.set_ylim(0, 96)
    ax.set_xlabel("反事实定制模型预测未治风险（%）")
    ax.set_ylabel("验证集估计事件比例（%）")
    ax.set_title("A. 同一好模型在不同评价下的校准曲线", loc="left")
    ax.legend(loc="upper left", fontsize=6.0)

    # 右图：Brier 分数对比（常规评价偏倚/反转优劣，IPW 与 DR 还原真值并选对模型）
    ax = axes[1]
    methods = ["朴素\n直接", "仅未治\n子集", "反事实\nIPW", "反事实\nDR", "反事实\n真值"]
    x_pos = np.arange(len(methods))
    w_bar = 0.34
    b1 = ax.bar(x_pos - w_bar / 2, res_cf["bs"], width=w_bar, color=sp.FOCAL, label="反事实定制模型（应更优）", zorder=3)
    b2 = ax.bar(x_pos + w_bar / 2, res_na["bs"], width=w_bar, color=sp.CONTRAST, alpha=0.85, label="忽略治疗模型（有偏）", zorder=3)

    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.003, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=5.8, color=sp.INK)

    ax.axvline(1.5, color=sp.INK2, ls="--", lw=0.8)
    ax.text(0.5, 0.212, "常规评价（误选或偏低）", ha="center", va="top", fontsize=6.2, color=sp.CONTRAST, fontweight="bold")
    ax.text(3.0, 0.212, "反事实评价（还原真值）", ha="center", va="top", fontsize=6.2, color=sp.FOCAL, fontweight="bold")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(methods, fontsize=6.8)
    ax.set_ylim(0, 0.27)
    ax.set_ylabel("Brier 分数（越低越好）")
    ax.set_title("B. 评价方法对模型优劣判断的影响", loc="left")
    ax.legend(loc="upper center", ncol=1, fontsize=6.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    ax.grid(axis="x", visible=False)

    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "N28-cf-eval")


def main():
    fig_treat_prop()
    fig_predictimands()
    fig_paradox()
    fig_cf_eval()


if __name__ == "__main__":
    main()
