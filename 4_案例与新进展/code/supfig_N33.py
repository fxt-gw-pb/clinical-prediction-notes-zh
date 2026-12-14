"""N33 第 33 章统计图（TRIPOD+AI 与 PROBAST+AI）。
在 work/ 目录下运行：MPLCONFIGDIR=/tmp/mpl_cache python3 supfig_N33.py
在卷目录（4_案例与新进展/）下运行：SUPFIG_OUT=figures/sup python3 code/supfig_N33.py
输出目录由环境变量 SUPFIG_OUT 指定（默认 figures/sup），同时保存 PDF 与 PNG。
图中引用的数字在运行时打印，图注以打印结果为准。

N33-tripod-adherence  已发表回归与机器学习预测模型的 TRIPOD 条目完整报告率，及肿瘤 ML 模型的开放科学实践
                      （数据来源：Heus 等 2018、Andaur Navarro 等 2022、Collins 等 2024）
N33-probast-rob       肿瘤 ML 模型的 PROBAST 各域偏倚风险分布，及全专科 ML 模型在分析域的信号问题表现
                      （数据来源：Dhiman 等 2022、Andaur Navarro 等 2021）
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# 优先从当前目录的 scripts/ 导入，其次从项目卷四目录导入 sci_palette
_CANDIDATES = [
    Path("scripts"),
    Path(__file__).resolve().parent.parent / "scripts",
    (Path(__file__).resolve().parents[1] / "scripts"),
]
for _p in _CANDIDATES:
    if (_p / "sci_palette.py").is_file():
        sys.path.insert(0, str(_p))
        break

import sci_palette as sp  # noqa: E402

sp.apply(font_size=7.8)
OUT = Path(os.environ.get("SUPFIG_OUT", "figures/sup"))
OUT.mkdir(parents=True, exist_ok=True)


def fig_tripod_adherence():
    """N33-tripod-adherence：TRIPOD 逐条完整报告率（回归 vs ML）+ 开放科学实践现状。"""
    # 面板 A 数据：17 个关键 TRIPOD-2015 条目的完整报告率（%）
    # 回归模型：Heus 等 (2018, BMC Med 16:120, n=170 模型，表 1 与正文；中位报告率 44%，IQR 35%-52%)
    # 机器学习模型：Andaur Navarro 等 (2022, BMC Med Res Methodol 22:12, n=152 研究，摘要与表 2；中位报告率 38.7%，IQR 31.0%-46.5%)
    items = [
        ("4a 数据来源", 95.0, 98.0),
        ("19b 总体解释", 96.0, 94.7),
        ("18 研究局限性", 88.0, 81.6),
        ("3a 背景与依据", 81.0, 80.9),
        ("5b 入选标准", 79.0, 69.1),
        ("3b 研究目标", 63.0, 81.6),
        ("20 临床意义", 59.0, 40.1),
        ("9 缺失数据处理", 39.0, 28.9),
        ("7a 预测因子定义", 25.0, 21.1),
        ("13b 基线与缺失人数", 21.0, 25.0),
        ("10b 建模与验证步骤", 24.0, 14.5),
        ("10d 性能指标设定", 21.0, 12.5),
        ("15a 完整模型设定", 17.0, 5.2),
        ("16 性能估计与区间", 14.0, 5.9),
        ("7b 预测因子设盲", 6.0, 4.6),
        ("1 规范文题", 5.0, 4.6),
        ("2 完整摘要", 2.0, 0.0),
    ]
    med_reg, med_ml = 44.0, 38.7

    # 面板 B 数据：Collins 等 (2024, J Clin Epidemiol 165:111199, n=46 肿瘤 ML 预后模型研究，表 2–3)
    # (条目, 频数, 比例%, 分组: 'pub'=出版形式合规 / 'repro'=实质可复现实践)
    opensci = [
        ("利益冲突声明", 45, 45 / 46 * 100, "pub"),
        ("作者贡献声明", 38, 38 / 46 * 100, "pub"),
        ("资助声明", 37, 37 / 46 * 100, "pub"),
        ("数据共享声明", 35, 35 / 46 * 100, "pub"),
        ("开放获取发表", 33, 33 / 46 * 100, "pub"),
        ("代码共享声明", 12, 12 / 46 * 100, "pub"),
        ("提供可用模型", 11, 11 / 46 * 100, "repro"),
        ("实际公开代码", 10, 10 / 46 * 100, "repro"),
        ("提及报告规范", 8, 8 / 46 * 100, "repro"),
        ("实际公开数据", 2, 2 / 46 * 100, "repro"),
        ("公开研究方案", 1, 1 / 46 * 100, "repro"),
        ("研究预注册", 1, 1 / 46 * 100, "repro"),
    ]

    print("[N33-tripod-adherence] 面板 A：总体中位完整报告率 回归 = 44.0% (IQR 35%-52%, n=170)，ML = 38.7% (IQR 31.0%-46.5%, n=152)")
    for name, r_val, m_val in items:
        print(f"  {name}: 回归 {r_val:.1f}% vs ML {m_val:.1f}% (差值 {m_val - r_val:+.1f} 百分点)")
    print("[N33-tripod-adherence] 面板 B：开放科学实践 (Collins 2024, n=46)")
    for name, cnt, pct, grp in opensci:
        print(f"  [{grp}] {name}: {cnt}/46 ({pct:.1f}%)")

    fig, axes = plt.subplots(
        1, 2, figsize=(7.45, 4.45), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    # ── 面板 A：哑铃图对比回归 vs ML ──
    ax = axes[0]
    n_it = len(items)
    y_pos = np.arange(n_it)[::-1]
    reg_vals = np.array([x[1] for x in items])
    ml_vals = np.array([x[2] for x in items])
    labels_a = [x[0] for x in items]

    # 关键方法/结果短板区域浅底提示（从 9 缺失数据处理 往下到 2 完整摘要）
    ax.axhspan(-0.55, 9.5, color="#F6F5F2", zorder=0)

    ax.axvline(med_reg, color=sp.FOCAL, ls="--", lw=0.85, alpha=0.65, zorder=1)
    ax.axvline(med_ml, color=sp.CONTRAST, ls=":", lw=0.95, alpha=0.75, zorder=1)

    for yi, rv, mv in zip(y_pos, reg_vals, ml_vals):
        ax.plot([rv, mv], [yi, yi], color=sp.LIGHT, lw=1.6, zorder=2)

    ax.scatter(
        reg_vals, y_pos, s=28, color=sp.FOCAL, marker="o",
        edgecolors="white", linewidths=0.45, zorder=4,
        label=r"回归模型（Heus 2018，$n = 170$）",
    )
    ax.scatter(
        ml_vals, y_pos, s=26, color=sp.CONTRAST, marker="D",
        edgecolors="white", linewidths=0.45, zorder=5,
        label=r"机器学习（Andaur Navarro 2022，$n = 152$）",
    )

    # 标注中位线（置于图顶内部留白处）
    ax.text(med_reg + 1.5, n_it - 0.12, f"回归中位 {med_reg:.0f}%",
            color=sp.FOCAL, fontsize=6.4, ha="left", va="bottom")
    ax.text(med_ml - 1.5, n_it - 0.12, f"ML 中位 {med_ml:.1f}%",
            color=sp.CONTRAST, fontsize=6.4, ha="right", va="bottom")

    # 标注低报告率高危组数值（15a, 16, 2）避免拥挤
    for idx_hl, dy_off in [(12, 0.0), (13, 0.0), (16, 0.0)]:
        yi = y_pos[idx_hl]
        rv, mv = reg_vals[idx_hl], ml_vals[idx_hl]
        ax.text(max(rv, mv) + 2.4, yi + dy_off, f"回归 {rv:.0f}%，机器学习 {mv:.1f}%",
                fontsize=6.2, color=sp.INK2, va="center", ha="left")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=6.8)
    ax.set_xlim(-3, 105)
    ax.set_ylim(-0.7, n_it + 0.55)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("完整报告率（%）")
    ax.set_title("A. TRIPOD 关键条目完整报告率", loc="left", pad=8)
    ax.grid(axis="y", visible=False)
    ax.legend(
        loc="lower right", fontsize=6.2, frameon=True,
        facecolor="white", framealpha=0.92, edgecolor=sp.GRID,
    )

    # ── 面板 B：开放科学水平条形图 ──
    ax = axes[1]
    n_os = len(opensci)
    # 在出版形式合规(6条)与实质可复现实践(6条)之间插入一点间距
    y_b = np.array([12.4, 11.4, 10.4, 9.4, 8.4, 7.4, 5.8, 4.8, 3.8, 2.8, 1.8, 0.8])
    pcts_b = np.array([x[2] for x in opensci])
    cnts_b = [x[1] for x in opensci]
    grps_b = [x[3] for x in opensci]
    labels_b = [x[0] for x in opensci]
    colors_b = [sp.FOCAL if g == "pub" else sp.CONTRAST for g in grps_b]

    ax.barh(y_b, pcts_b, height=0.66, color=colors_b, alpha=0.88, edgecolor="none", zorder=3)
    ax.axhline(6.6, color=sp.LIGHT, ls="--", lw=0.8, zorder=2)

    for yi, pct, cnt, grp in zip(y_b, pcts_b, cnts_b, grps_b):
        col = sp.FOCAL if grp == "pub" else sp.CONTRAST
        ax.text(
            pct + 1.8, yi, f"{pct:.0f}% ({cnt}/46)",
            va="center", ha="left", fontsize=6.4, color=col,
        )

    # 分区小标签
    ax.text(126, 12.8, "出版与声明类", ha="right", va="bottom",
            fontsize=6.4, color=sp.FOCAL, fontweight="bold")
    ax.text(126, 6.22, "实质可重复类", ha="right", va="bottom",
            fontsize=6.4, color=sp.CONTRAST, fontweight="bold")

    # 突出“数据共享声明 76% -> 实际公开 4%”的巨大落差标注（箭头指向数值标签右侧留白，不遮挡文字）
    ax.annotate(
        "声明与实质落差\n76% → 4%",
        xy=(30.5, 2.8), xytext=(60, 2.8),
        fontsize=6.4, color=sp.CONTRAST, fontweight="bold", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=sp.CONTRAST, lw=0.95),
        bbox=dict(fc="white", ec=sp.CONTRAST, lw=0.6, pad=2.4),
        zorder=6,
    )

    ax.set_yticks(y_b)
    ax.set_yticklabels(labels_b, fontsize=6.8)
    ax.set_xlim(0, 128)
    ax.set_ylim(0.0, 13.5)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("达到比例（%，$n = 46$）")
    ax.set_title("B. 肿瘤 ML 模型开放科学实践（Collins 等 2024b）", loc="left", pad=8)
    ax.grid(axis="y", visible=False)

    fig.tight_layout(w_pad=1.4)
    sp.save(fig, OUT / "N33-tripod-adherence")


def fig_probast_rob():
    """N33-probast-rob：PROBAST 各域偏倚风险分布（开发 vs 外部验证）+ 分析域逐题拆解。"""
    # 面板 A 数据：Dhiman 等 (2022, Diagn Progn Res 6:13, Fig 2)
    # 肿瘤 ML 预后模型：开发 n=152，外部验证 n=37；严格来自原文 Fig 2 频数
    domains_a = [
        ("总体判断", (7, 17, 128), (1, 17, 19)),
        ("分析域", (14, 15, 123), (7, 11, 19)),
        ("研究对象域", (93, 41, 18), (19, 11, 7)),
        ("结局域", (111, 29, 12), (23, 9, 5)),
        ("预测因子域", (81, 70, 1), (22, 15, 0)),
    ]

    # 面板 B 数据：Andaur Navarro 等 (2021, BMJ 375:n2281, Table 1, n=152 全专科 ML 模型开发)
    # 每行：(信号问题简称, 是/可能是数, 信息不足数, 否/可能否数)
    sq_b = [
        ("4.1 合理事件数", 52, 15, 85),
        ("4.2 连续/分类因子处理", 37, 81, 34),
        ("4.3 纳入全部入组者", 84, 39, 29),
        ("4.4 缺失数据处理", 20, 70, 62),
        ("4.5 避免单变量筛选", 101, 23, 28),
        ("4.6 数据复杂性处理", 63, 54, 35),
        ("4.7 性能恰当评价", 15, 91, 46),
        ("4.8 过拟合与乐观度", 76, 17, 59),
    ]

    print("[N33-probast-rob] 面板 A：Dhiman 等 (2022) 肿瘤 ML 模型 PROBAST 偏倚风险分布")
    for dom, (dl, du, dh), (vl, vu, vh) in domains_a:
        nd, nv = dl + du + dh, vl + vu + vh
        print(
            f"  {dom}: 开发(n={nd}) 低 {dl}({dl/nd*100:.1f}%)/不清 {du}({du/nd*100:.1f}%)/高 {dh}({dh/nd*100:.1f}%)；"
            f"验证(n={nv}) 低 {vl}({vl/nv*100:.1f}%)/不清 {vu}({vu/nv*100:.1f}%)/高 {vh}({vh/nv*100:.1f}%)"
        )
    print("[N33-probast-rob] 面板 B：Andaur Navarro 等 (2021) 分析域信号问题 (n=152 开发模型)")
    for name, yes_n, ni_n, no_n in sq_b:
        tot = yes_n + ni_n + no_n
        print(
            f"  {name}: 是/可能是 {yes_n}({yes_n/tot*100:.1f}%)，"
            f"信息不足 {ni_n}({ni_n/tot*100:.1f}%)，否/可能否 {no_n}({no_n/tot*100:.1f}%)"
        )

    fig, axes = plt.subplots(
        1, 2, figsize=(7.45, 3.85), gridspec_kw={"width_ratios": [1.05, 1.08]}
    )

    col_low = sp.GREEN
    col_unc = sp.ORANGE
    col_hi = sp.CONTRAST

    # ── 面板 A：各域开发 vs 外部验证 100% 堆叠水平条形图 ──
    ax = axes[0]
    y_centers = np.arange(len(domains_a))[::-1] * 2.4
    bar_h = 0.78
    yticks_a, ylabels_a = [], []

    for idx, (dom, (dl, du, dh), (vl, vu, vh)) in enumerate(domains_a):
        yc = y_centers[idx]
        # 上条为开发，下条为验证
        for offset, counts, tag in [(+0.44, (dl, du, dh), "开发"), (-0.44, (vl, vu, vh), "验证")]:
            tot = sum(counts)
            pcts = [c / tot * 100.0 for c in counts]
            y = yc + offset
            yticks_a.append(y)
            ylabels_a.append(f"{dom}（{tag}）" if tag == "开发" else f"（{tag}）")

            left = 0.0
            for k, (p, c, txt_col) in enumerate(
                zip(pcts, [col_low, col_unc, col_hi], ["white", sp.INK, "white"])
            ):
                lab = None
                if idx == 0 and tag == "开发":
                    lab = ["低风险", "不清楚", "高风险"][k]
                ax.barh(y, p, left=left, height=bar_h, color=c, edgecolor="white", lw=0.6, label=lab, zorder=3)
                if p >= 8.5:
                    fs_seg = 5.7 if p < 11.5 else 6.2
                    ax.text(
                        left + p / 2.0, y, f"{p:.0f}%",
                        ha="center", va="center", fontsize=fs_seg,
                        color=txt_col, fontweight="bold" if k == 2 else "normal", zorder=4,
                    )
                left += p

        # 组间淡分隔线
        if idx < len(domains_a) - 1:
            ax.axhline(yc - 1.2, color=sp.GRID, lw=0.65, zorder=1)

    ax.set_yticks(yticks_a)
    ax.set_yticklabels(ylabels_a, fontsize=6.6)
    ax.set_xlim(0, 100)
    ax.set_ylim(-1.1, y_centers[0] + 1.25)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(r"模型比例（%；开发 $n = 152$，验证 $n = 37$）")
    ax.set_title("A. 肿瘤 ML 各域偏倚风险（Dhiman 2022）", loc="left", pad=24)
    ax.grid(axis="y", visible=False)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.085),
        ncol=3, fontsize=6.5, handlelength=1.1, columnspacing=1.0,
    )

    # ── 面板 B：分析域 8 道信号问题 100% 堆叠水平条形图 ──
    ax = axes[1]
    y_b = np.arange(len(sq_b))[::-1]
    for idx, (name, yes_n, ni_n, no_n) in enumerate(sq_b):
        tot = yes_n + ni_n + no_n
        pcts = [yes_n / tot * 100.0, ni_n / tot * 100.0, no_n / tot * 100.0]
        y = y_b[idx]
        left = 0.0
        for k, (p, c, txt_col) in enumerate(
            zip(pcts, [col_low, col_unc, col_hi], ["white", sp.INK, "white"])
        ):
            lab = ["是/可能是", "信息不足", "否/可能否"][k] if idx == 0 else None
            ax.barh(y, p, left=left, height=0.66, color=c, edgecolor="white", lw=0.6, label=lab, zorder=3)
            if p >= 8.5:
                fs_seg = 5.7 if p < 11.5 else 6.3
                ax.text(
                    left + p / 2.0, y, f"{p:.0f}%",
                    ha="center", va="center", fontsize=fs_seg,
                    color=txt_col, fontweight="bold" if k == 2 else "normal", zorder=4,
                )
            left += p

    ax.set_yticks(y_b)
    ax.set_yticklabels([x[0] for x in sq_b], fontsize=6.7)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.65, len(sq_b) - 0.35)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("模型比例（%，$n = 152$）")
    ax.set_title("B. 分析域信号问题拆解（Andaur Navarro 2021）", loc="left", pad=24)
    ax.grid(axis="y", visible=False)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.085),
        ncol=3, fontsize=6.5, handlelength=1.1, columnspacing=1.0,
    )

    fig.tight_layout(w_pad=1.6)
    sp.save(fig, OUT / "N33-probast-rob")


def main():
    fig_tripod_adherence()
    fig_probast_rob()


if __name__ == "__main__":
    main()
