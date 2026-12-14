"""C09 配套译读补充图：各处理方法的验证 c 指数随开发样本事件数的变化（Collins 等 2016，原文表 2、表 3 的验证列）。
在卷目录（2_模型开发/）下运行：python3 code/supfig_C09.py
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


EV = [25, 50, 100, 2000]
HIP = {  # 髋部骨折，验证列
    "线性": [0.8678, 0.8828, 0.8860, 0.8880],
    "分数多项式": [0.8666, 0.8827, 0.8854, 0.8885],
    "限制性立方样条（3 结点）": [0.8656, 0.8821, 0.8859, 0.8882],
    "五等分组": [0.8485, 0.8639, 0.8699, 0.8752],
    "三等分组": [0.8218, 0.8349, 0.8403, 0.8394],
    "中位数二分化": [0.7654, 0.7780, 0.7820, 0.7864],
    "“最优”切点二分化": [0.7631, 0.7798, 0.7818, 0.7722],
}
CVD = {  # 心血管疾病，验证列
    "线性": [0.7920, 0.8043, 0.8095, 0.8141],
    "分数多项式": [0.7810, 0.7973, 0.8078, 0.8155],
    "限制性立方样条（3 结点）": [0.7708, 0.7960, 0.8071, 0.8155],
    "五等分组": [0.7418, 0.7732, 0.7903, 0.8061],
    "三等分组": [0.7479, 0.7678, 0.7788, 0.7877],
    "中位数二分化": [0.7302, 0.7447, 0.7525, 0.7604],
    "“最优”切点二分化": [0.7237, 0.7439, 0.7591, 0.7739],
}
STY = {"线性": (BLUE, "o", "-"), "分数多项式": (GREEN, "^", "-"), "限制性立方样条（3 结点）": (SKY, "D", "-"),
       "五等分组": (ORANGE, "s", "--"), "三等分组": (PURPLE, "v", "--"),
       "中位数二分化": (RED, "o", ":"), "“最优”切点二分化": ("0.25", "x", ":")}
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.7))
x = np.arange(4)
for ax, D, t, lim in ((axs[0], HIP, "A  髋部骨折模型", (0.75, 0.90)), (axs[1], CVD, "B  心血管疾病模型", (0.71, 0.83))):
    for k, v in D.items():
        c, m, ls = STY[k]
        ax.plot(x, v, color=c, marker=m, ls=ls, ms=4.5, lw=1.5, label=k)
    ax.set_xticks(x, [str(e) for e in EV])
    ax.set_xlabel("开发样本的事件数")
    ax.set_ylabel("验证 c 指数")
    ax.set_ylim(*lim)
    ax.set_title(t, loc="left", fontsize=9.5)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
fig.tight_layout(rect=(0, 0.13, 1, 1))
save(fig, "C09-c-by-events")
for D, t in ((HIP, "髋部骨折"), (CVD, "心血管疾病")):
    print(t, "2000 例事件：线性 − 中位数二分化 =", round(D["线性"][3] - D["中位数二分化"][3], 3),
          "；25 例事件：", round(D["线性"][0] - D["中位数二分化"][0], 3),
          "；25 例事件的线性 − 2000 例事件的二分化 =", round(D["线性"][0] - D["中位数二分化"][3], 3))
