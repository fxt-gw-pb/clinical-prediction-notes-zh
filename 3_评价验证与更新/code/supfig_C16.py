"""C16 配套译读补充图：净获益的置信区间为何不宜逐条比较（模拟，情景仿 Vickers 等 2023：患病率 25%、AUC 0.76、阈值 10%）。
在卷目录（3_评价验证与更新/）下运行：python3 code/supfig_C16.py
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "scripts")
import sci_palette as sp  # noqa: E402

sp.apply()
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)
BLUE, RED, GREEN, ORANGE, SKY, PURPLE = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7"


def save(fig, name):
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{e}", dpi=200)

from scipy.optimize import brentq  # noqa: E402
from scipy.special import expit  # noqa: E402

rng = np.random.default_rng(20261214)
Z = rng.standard_normal(400_000)


def pars(prev, auc):
    """线性预测子 ~ N(mu, sd)，完全校准；求 mu、sd 使患病率与 AUC 达到目标。"""
    def mu_of(sd):
        return brentq(lambda m: expit(m + sd * Z).mean() - prev, -8, 3)

    def auc_of(sd):
        r = expit(mu_of(sd) + sd * Z)
        o = np.argsort(r)
        r = r[o]
        c0 = np.cumsum(1 - r)
        return (r * c0).sum() / (r.sum() * (1 - r).sum())
    sd = brentq(lambda s: auc_of(s) - auc, 0.3, 3)
    return mu_of(sd), sd


mu, sd = pars(0.25, 0.76)
pt, w = 0.10, 0.10 / 0.90
R = expit(mu + sd * Z)
NBm = (R * (R >= pt)).mean() - w * ((1 - R) * (R >= pt)).mean()
NBa = R.mean() - w * (1 - R.mean())
print(f"mu = {mu:.2f}, sd = {sd:.2f}；总体净获益：模型 {NBm:.4f}，全部活检 {NBa:.4f}，差 {NBm - NBa:.4f}，每 100 人净减少活检 {(NBm - NBa) / w * 100:.1f}")
Ns = [600, 1200, 5000, 20000]
res = []
for n in Ns:
    m, a = [], []
    for _ in range(3000):
        r = expit(mu + sd * rng.standard_normal(n))
        y = rng.random(n) < r
        s = r >= pt
        m.append((y & s).mean() - w * (~y & s).mean())
        a.append(y.mean() - w * (~y).mean())
    m, a = np.array(m), np.array(a)
    q = lambda v: np.percentile(v, [2.5, 97.5])  # noqa: E731
    res.append((q(m), q(a), q(m - a), np.corrcoef(m, a)[0, 1], (m > a).mean()))
    print(f"n = {n}: 模型 {q(m).round(4)}，全部活检 {q(a).round(4)}，差值 {q(m - a).round(4)}，两者相关 {res[-1][3]:.3f}，模型更优的样本占 {res[-1][4]:.1%}")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.3))
x = np.arange(len(Ns))
for k, (e, c, l, dx) in enumerate(((NBm, BLUE, "模型", -0.12), (NBa, ORANGE, "全部活检", 0.12))):
    a.vlines(x + dx, [r[k][0] for r in res], [r[k][1] for r in res], color=c, lw=2.2)
    a.plot(x + dx, [e] * len(Ns), "o", color=c, ms=5.5, label=l)
a.set_ylabel("净获益")
a.legend(fontsize=8, frameon=False, loc="upper right")
a.set_title("A  分别给两种策略加区间", loc="left", fontsize=9.5)
b.vlines(x, [r[2][0] for r in res], [r[2][1] for r in res], color=GREEN, lw=2.2)
b.plot(x, [NBm - NBa] * len(Ns), "o", color=GREEN, ms=5.5)
b.axhline(0, color="0.4", lw=0.9, ls="--")
for i, r in enumerate(res):
    b.text(i + 0.1, NBm - NBa, f"{r[4] * 100:.0f}%" if r[4] < 0.995 else ">99%", fontsize=8, va="center", color="0.25")
b.set_ylabel("净获益之差：模型减全部活检")
b.set_title("B  对差值加区间（数字为模型更优的概率）", loc="left", fontsize=9.5)
for ax in (a, b):
    ax.set_xticks(x, [f"{n}" for n in Ns])
    ax.set_xlabel("验证样本量")
    ax.set_xlim(-0.5, 3.6)
fig.tight_layout()
save(fig, "C16-nb-interval")
