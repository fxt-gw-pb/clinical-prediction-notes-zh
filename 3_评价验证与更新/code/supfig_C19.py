"""C19 配套译读补充图：同一个模型在别处的表现（A、B 取自 Van Calster 等 2023 正文数字；C 为模拟）。
在卷目录（3_评价验证与更新/）下运行：python3 code/supfig_C19.py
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

from scipy.special import expit, logit  # noqa: E402
import statsmodels.api as sm  # noqa: E402

fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.6, 3.1), gridspec_kw={"width_ratios": [1.15, 1, 1.1]})
# A：Wang 模型，24 个队列的合并值与 95% 预测区间
D = [("c 统计量", 0.77, 0.63, 0.87, None), ("O:E 比", 0.65, 0.23, 1.89, 1), ("校准斜率", 0.50, 0.34, 0.66, 1)]
for i, (n, e, l, u, ref) in enumerate(D):
    y = 2 - i
    a.plot([l, u], [y, y], color=BLUE, lw=3, solid_capstyle="butt")
    a.plot(e, y, "o", color=RED, ms=6.5, zorder=3)
    a.text(max(e, 0.62), y + 0.17, f"{e:.2f}（{l:.2f}–{u:.2f}）", fontsize=7.5, ha="center")
a.axvline(1, color="0.4", lw=0.9, ls="--")
a.set_yticks([2, 1, 0], [d[0] for d in D])
a.set_ylim(-0.4, 2.6)
a.set_xlim(-0.05, 2.05)
a.set_xticks([0, 0.5, 1, 1.5, 2])
a.set_xlabel("合并值与 95% 预测区间")
a.set_title("A  地点不同", loc="left", fontsize=9.5)
# B：EuroSCORE 随时间
b.plot([2001, 2011], [5.6, 7.6], "s-", color=RED, lw=1.8, label="平均预测死亡率")
b.plot([2001, 2011], [4.1, 2.8], "o-", color=BLUE, lw=1.8, label="观测死亡率")
for x, o, e in ((2001, 4.1, 5.6), (2011, 2.8, 7.6)):
    b.text(x + (0.4 if x == 2001 else -0.4), (o + e) / 2, f"O:E = {o / e:.2f}", fontsize=7.5, ha="left" if x == 2001 else "right", va="center")
    print(f"EuroSCORE {x}: O:E = {o / e:.2f}")
b.set_xticks([2001, 2011], ["研究初期", "研究末期"])
b.set_xlim(1999.5, 2012.5)
b.set_ylim(0, 10)
b.set_ylabel("院内死亡率（%）")
b.legend(fontsize=7.5, frameon=False, loc="upper left")
b.set_title("B  时间不同", loc="left", fontsize=9.5)
# C：测量精密度不同
rng = np.random.default_rng(20261214)
n = 400_000


def sim(sd_err):
    x = rng.standard_normal(n)
    y = rng.random(n) < expit(1.4 * x - 1.0)
    return x + sd_err * rng.standard_normal(n), y


w, y = sim(1.0)
fit = sm.Logit(y, sm.add_constant(w)).fit(disp=0).params
c.plot([0, 1], [0, 1], color="0.4", lw=1, ls="--")
for s, col, lab in ((0.4, GREEN, "验证时更精密"), (1.0, "0.5", "与开发时相同"), (2.0, RED, "验证时更粗糙")):
    w, y = sim(s)
    lp = fit[0] + fit[1] * w
    sl = sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params
    g = np.linspace(*np.quantile(lp, [0.01, 0.99]), 100)
    c.plot(expit(g), expit(sl[0] + sl[1] * g), color=col, lw=2, label=f"{lab}（斜率 {sl[1]:.2f}）")
    print(f"验证误差 SD = {s}: 校准斜率 = {sl[1]:.2f}")
c.set_xlim(0, 1)
c.set_ylim(0, 1)
c.set_xlabel("预测风险")
c.set_ylabel("观测风险")
c.legend(fontsize=6.5, frameon=False, loc="lower right", borderaxespad=0.1)
c.set_title("C  测量方式不同", loc="left", fontsize=9.5)
fig.tight_layout(w_pad=1.2)
save(fig, "C19-three-reasons")
