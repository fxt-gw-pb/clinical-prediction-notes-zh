"""C21 配套译读补充图：15 项创伤性脑损伤研究中各预测因子系数的异质性（Steyerberg 等 2019，原文表 3）。
在卷目录（3_评价验证与更新/）下运行：python3 code/supfig_C21.py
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
# 每列：15 项研究的系数（标准误）；汇总值、95% 预测区间、I2
COL = {
    "年龄（每 10 岁）": ([.20, .21, .28, .20, .21, .30, .43, .47, .38, .40, .22, .24, .22, .17, .52],
                  [.05, .07, .09, .06, .05, .09, .05, .07, .16, .05, .06, .10, .09, .07, .07], .28, .03, .08, .48, 67),
    "瞳孔对光反应": ([.41, .36, .71, .74, .52, .82, 1.01, .57, .34, .80, .43, .68, .68, .29, .91],
               [.11, .11, .23, .11, .08, .17, .12, .12, .26, .12, .11, .14, .14, .16, .16], .61, .06, .21, 1.01, 65),
    "低血压": ([1.03, .75, .97, .22, .77, -.60, 1.21, 1.31, .71, .73, .34, .83, .26, .46, .54],
            [.21, .19, .35, .23, .17, .63, .22, .25, .59, .24, .30, .34, .30, .26, .37], .71, .10, .08, 1.34, 49),
    "CT 分级": ([.56, .34, .47, .33, .38, .38, .36, .43, .64, .31, .38, .36, .52, .53, .29],
              [.10, .10, .15, .10, .08, .08, .11, .12, .28, .11, .11, .21, .14, .11, .14], .40, .03, .25, .55, 0),
}
fig, axs = plt.subplots(1, 4, figsize=(7.6, 4.3), sharey=True)
for k, (ax, (name, (b, se, m, sm, lo, hi, i2))) in enumerate(zip(axs, COL.items())):
    b, se = np.array(b), np.array(se)
    y = np.arange(15, 0, -1) + 2
    ax.axvspan(lo, hi, color=ORANGE, alpha=0.18, lw=0)
    ax.axvline(m, color=RED, lw=0.9, ls=":")
    ax.axvline(0, color="0.4", lw=0.8)
    ax.hlines(y, b - 1.96 * se, b + 1.96 * se, color=BLUE, lw=1.3)
    ax.plot(b, y, "o", color=BLUE, ms=4)
    ax.hlines(1.4, m - 1.96 * sm, m + 1.96 * sm, color=RED, lw=3)
    ax.plot(m, 1.4, "D", color=RED, ms=5.5)
    ax.hlines(0.3, lo, hi, color=ORANGE, lw=3)
    ax.set_title(f"{name}\n" + rf"$I^2$ = {i2}%", fontsize=8.5)
    ax.set_xlabel("回归系数", fontsize=8)
    ax.set_yticks(list(y) + [1.4, 0.3], [f"研究 {i}" for i in range(1, 16)] + ["汇总（95% CI）", "95% 预测区间"], fontsize=7.5)
    ax.grid(axis="y", visible=False)
    inside = ((b >= lo) & (b <= hi)).sum()
    print(f"{name}: 汇总 {m}，CI 宽 {3.92 * sm:.2f}，预测区间宽 {hi - lo:.2f}，15 项点估计中 {inside} 项落在预测区间内")
fig.tight_layout(w_pad=0.6)
save(fig, "C21-forest")
