"""C13 配套译读补充图：收缩不能代替样本量（A 取自 Van Calster 等 2020 正文数字；B 由启发式公式计算）。
在卷目录（2_模型开发/）下运行：python3 code/supfig_C13.py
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


M = [("极大似然（不收缩）", 1.25, 0.71), ("自助法均匀收缩", 0.94, 0.46), ("Firth 校正", 0.98, 0.56),
     ("惩罚极大似然（PML）", 1.29, 0.77), ("似然比均匀收缩", 1.69, 1.06), ("岭回归", 2.23, 1.39),
     ("自适应 lasso", 3.11, 2.19), ("lasso", 4.05, 2.91)]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={"width_ratios": [1.25, 1]})
y = np.arange(len(M))[::-1]
a.hlines(y, [m[2] for m in M], [m[1] for m in M], color="0.75", lw=1.4)
a.plot([m[1] for m in M], y, "o", color=RED, ms=6, label="EPV = 3")
a.plot([m[2] for m in M], y, "s", color=BLUE, ms=5.5, label="EPV = 5")
a.axvline(1.25, color=RED, lw=0.8, ls=":")
a.axvline(0.71, color=BLUE, lw=0.8, ls=":")
a.set_yticks(y, [m[0] for m in M])
a.set_xlabel("校准斜率对 1 的均方根距离（对数尺度，越小越好）", fontsize=8)
a.legend(fontsize=8, frameon=False, loc="upper right")
a.set_title("A  单个数据集上校准斜率有多不可靠", loc="left", fontsize=9.5)
R = np.linspace(0.02, 0.7, 400)
for r, c in ((5, RED), (10, ORANGE), (20, GREEN), (50, BLUE)):
    S = 1 + 1 / (r * np.log(1 - R))
    b.plot(R, np.where(S > 0, S, np.nan), color=c, lw=1.7, label=f"{r}")
    r0 = 1 - np.exp(-1 / (r * 0.1))
    print(f"n/p = {r}: S = 0.9 需要 R2 = {r0:.2f}；R2 = 0.2 时 S = {1 + 1 / (r * np.log(0.8)):.2f}")
b.axhline(0.9, color="0.4", lw=0.9, ls="--")
b.text(0.005, 0.915, "S = 0.9", fontsize=7.5, ha="left", color="0.3")
b.set_ylim(0, 1.02)
b.set_xlim(0, 0.7)
b.set_xlabel(r"表观 Cox-Snell $R^2$")
b.set_ylabel("启发式收缩因子 S")
b.legend(title="每个参数的患者数 n/p", title_fontsize=7.5, fontsize=7.5, frameon=False, loc="lower right", ncol=2)
b.set_title(r"B  $S$ 随 $R^2$ 与样本量的变化", loc="left", fontsize=9.5)
fig.tight_layout()
save(fig, "C13-shrinkage-limits")
