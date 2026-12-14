"""C15 配套译读补充图：积分校准指数 ICI 的含义（模拟数据）。
在卷目录（3_评价验证与更新/）下运行：python3 code/supfig_C15.py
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

from statsmodels.nonparametric.smoothers_lowess import lowess  # noqa: E402

rng = np.random.default_rng(20261214)
n = 4000
lp = rng.normal(-2.0, 1.0, n)
p = 1 / (1 + np.exp(-lp))                               # 预测风险
t = 1 / (1 + np.exp(-(lp - 0.55 * np.maximum(lp + 1.5, 0))))  # 真实风险：高风险端被高估
y = rng.binomial(1, t)
o = np.argsort(p)
p, y, t = p[o], y[o], t[o]
pc = lowess(y, p, frac=0.4, it=0, return_sorted=False)  # 平滑校准曲线
d = np.abs(pc - p)
ICI, E50, E90, EMAX = d.mean(), np.median(d), np.quantile(d, 0.9), d.max()
print(f"n = {n}, 事件 {y.sum()}；ICI = {ICI:.3f}, E50 = {E50:.3f}, E90 = {E90:.3f}, Emax = {EMAX:.3f}（在 p = {p[d.argmax()]:.2f} 处）")
print(f"预测风险 < 0.3 的患者占 {(p < 0.3).mean():.1%}；只对 p < 0.3 计算的平均距离 {d[p < 0.3].mean():.3f}，p >= 0.3 为 {d[p >= 0.3].mean():.3f}")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw={"width_ratios": [1.1, 1]})
a.plot([0, 1], [0, 1], color="0.4", lw=1, ls="--", label="理想校准")
a.plot(p, pc, color=BLUE, lw=2, label="平滑校准曲线")
a.fill_between(p, pc, p, color=RED, alpha=0.22, lw=0, label=r"垂直距离 $|x-x_c|$")
h, e = np.histogram(p, bins=50, range=(0, 1))
a.bar(e[:-1], h / h.max() * 0.16, width=0.02, align="edge", bottom=-0.18, color="0.6", lw=0)
a.axhline(-0.18, color="0.6", lw=0.5)
a.text(0.98, -0.10, "预测风险的分布", fontsize=7.5, ha="right", color="0.35")
a.set_xlim(0, 0.95)
a.set_ylim(-0.19, 0.95)
a.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
a.set_xlabel("预测风险 x")
a.set_ylabel("观测风险（平滑）")
a.legend(loc="upper left", fontsize=7.5, frameon=False)
a.set_title("A  校准曲线与垂直距离", loc="left", fontsize=9.5)
b.hist(d, bins=40, color=SKY, lw=0)
b.set_yscale("log")
b.set_ylim(1, 20000)
for v, nme, c, k in ((E50, "$E_{50}$", GREEN, 11000), (ICI, "ICI", RED, 5200), (E90, "$E_{90}$", PURPLE, 2500), (EMAX, "$E_{max}$", "0.25", 1200)):
    b.axvline(v, color=c, lw=1.6)
    right = v > 0.8 * EMAX
    b.text(v + (-0.004 if right else 0.004), k, f"{nme} = {v:.3f}", color=c, fontsize=8.5, ha="right" if right else "left",
           bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
b.set_xlabel("每名患者的垂直距离")
b.set_ylabel("患者数（对数尺度）")
b.set_title("B  距离的分布与四个汇总指标", loc="left", fontsize=9.5)
fig.tight_layout()
save(fig, "C15-ici")
