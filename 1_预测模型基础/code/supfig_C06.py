"""C06 配套译读补充图：机器学习与 logistic 回归的 logit(AUC) 差值（Christodoulou 等 2019，原文图 4 的汇总数值）。
在卷目录（1_预测模型基础/）下运行：python3 code/supfig_C06.py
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

# 算法, (低偏倚风险: n, 估计, 下限, 上限), (高偏倚风险: …)
D = [
    ("全部机器学习算法", (145, 0.00, -0.18, 0.18), (137, 0.34, 0.20, 0.47)),
    ("单棵分类树", (16, -0.34, -0.65, -0.04), (26, 0.05, -0.10, 0.20)),
    ("随机森林", (39, 0.06, -0.15, 0.26), (20, 0.41, 0.22, 0.60)),
    ("支持向量机", (17, 0.03, -0.20, 0.26), (26, 0.33, 0.19, 0.48)),
    ("人工神经网络", (27, -0.12, -0.35, 0.12), (25, 0.71, 0.55, 0.88)),
    ("其他算法", (46, -0.09, -0.30, 0.12), (40, 0.31, 0.15, 0.47)),
]
assert sum(d[1][0] for d in D[1:]) == 145 and sum(d[2][0] for d in D[1:]) == 137
BLUE, RED = "#0072B2", "#D55E00"
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={"width_ratios": [1.75, 1]})
for i, (name, lo, hi) in enumerate(D):
    y = len(D) - 1 - i
    for (n, e, l, u), c, dy, m in ((lo, BLUE, 0.16, "o"), (hi, RED, -0.16, "s")):
        a.plot([l, u], [y + dy] * 2, color=c, lw=1.6)
        a.plot(e, y + dy, m, color=c, ms=5.5 if i else 7)
        a.text(0.97, y + dy, f"{n}", color=c, fontsize=7.5, va="center", ha="right")
a.axvline(0, color="0.35", lw=0.9, ls="--")
a.axhline(len(D) - 1.5, color="0.8", lw=0.8)
a.text(0.97, len(D) - 0.47, "比较组数", fontsize=7.5, ha="right", va="bottom", color="0.3")
a.set_yticks(range(len(D)), [d[0] for d in D][::-1])
a.set_ylim(-0.6, len(D) - 0.1)
a.set_xlim(-0.75, 1.0)
a.set_xlabel("logit(AUC) 差值：机器学习减 logistic 回归")
a.plot([], [], "o-", color=BLUE, label="低偏倚风险比较")
a.plot([], [], "s-", color=RED, label="高偏倚风险比较")
a.legend(loc="upper center", bbox_to_anchor=(0.45, 1.17), ncol=2, fontsize=8, frameon=False)
a.set_title("A", loc="left", fontweight="bold")

p = np.linspace(0.55, 0.95, 200)
L = np.log(p / (1 - p))
for d, c, t in ((0.34, RED, "差值 0.34（高偏倚风险合计）"), (0.0, BLUE, "差值 0（低偏倚风险合计）")):
    q = 1 / (1 + np.exp(-(L + d)))
    b.plot(p, q, color=c, lw=1.8, label=t)
for r in (0.70, 0.80, 0.90):
    q = 1 / (1 + np.exp(-(np.log(r / (1 - r)) + 0.34)))
    b.plot([r, r], [r, q], color="0.45", lw=0.9)
    b.plot(r, q, "s", color=RED, ms=4)
    b.annotate(f"+{q - r:.3f}", (r, q), xytext=(-4, 5), textcoords="offset points", fontsize=7.5, ha="right")
    print(f"LR 的 AUC = {r:.2f}，logit 差 0.34 -> ML 的 AUC = {q:.3f}（+{q - r:.3f}）")
b.set_xlabel("logistic 回归的 AUC")
b.set_ylabel("机器学习的 AUC")
b.set_xlim(0.55, 0.95)
b.set_ylim(0.55, 1.0)
b.legend(loc="lower right", fontsize=7, frameon=False)
b.set_title("B", loc="left", fontweight="bold")
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(OUT / f"C06-logit-auc.{e}", dpi=200)
