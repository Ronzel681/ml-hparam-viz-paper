# -*- coding: utf-8 -*-
"""
补充图表（第 3、5 章素材）
==========================

产出（均在 ../out/）：
    fig6_decision_boundary.png   参考标签判据在 (训练准确率, 泛化差距) 平面的可视化
    fig7_hparam_fault_map.png    超参空间 (学习率, 隐藏层宽度) 中的训练状态分布
    fig8_confidence_latency.png  智能体自报置信度与正确性 + 诊断延迟分布

全部沿用课程正面示范的呈现层（见 viz_style.py）：
    ggplot 灰底白网格 / 标题左对齐 / 图例外置 / 颜色+形状双通道 / 300 dpi

用法：
    python make_figs_extra.py
"""
from __future__ import annotations

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from viz_style import (CN, DATA, MARKERS, ORDER, PALETTE,  # noqa: E402
                       finish, legend_outside, save, use_course_style)

# gen_sweep.py 中 diagnose() 的真实阈值，图中阈值线必须与代码一致
OVERFIT_TR_ACC = 0.90     # 过拟合必要条件：final_train_acc >= 0.90
OVERFIT_GAP = 0.12        # 过拟合充分条件：final_gap >= 0.12
UNDERFIT_TR_ACC = 0.72    # 欠拟合条件：final_train_acc < 0.72
UNDERFIT_GAP = 0.03       # 且 final_gap < 0.03


def load():
    runs = pd.read_csv(os.path.join(DATA, "runs.csv"))
    v1 = pd.read_csv(os.path.join(DATA, "agent_eval_v1.csv"))
    v2 = pd.read_csv(os.path.join(DATA, "agent_eval_v2.csv"))
    return runs, v1, v2


def _scatter_by_mode(ax, df, xcol, ycol, size=62):
    """按训练状态分组的散点：颜色 + 形状双通道（课程第 5 条验收标准）。"""
    for mode in ORDER:
        sub = df[df["fault_mode"] == mode]
        if sub.empty:
            continue
        ax.scatter(sub[xcol], sub[ycol], s=size, c=PALETTE[mode],
                   marker=MARKERS[mode], alpha=.88,
                   edgecolors="white", linewidths=.6, zorder=3)


def _mode_handles(df):
    """图例句柄：5 类全在，不做 handles[:n] 硬截（课程第 4 条验收标准）。"""
    return [Line2D([0], [0], linestyle="none", marker=MARKERS[m],
                   markersize=8, markerfacecolor=PALETTE[m],
                   markeredgecolor="white", markeredgewidth=.5,
                   label=f"{CN[m]}（{int((df['fault_mode'] == m).sum())} 组）")
            for m in ORDER]


# ======================================================================
# 图 6：参考标签判据在 (训练准确率, 泛化差距) 平面的结构
# ======================================================================
def fig6_decision_boundary(runs: pd.DataFrame):
    """
    把 diagnose() 的过拟合 / 欠拟合两条判据画成平面上的阈值线。

    为什么这张图值得画：论文第 3.5 节说「参考标签由实测指标按预定义判据生成」，
    但判据本身一直只是文字描述。画出来之后，读者可以直接看到
    ① 阈值把平面切成了哪几块 ② 每一类训练状态实际落在哪一块
    ③ 哪些判据在这一平面内可分、哪些不可分。

    注意：平台期与正常收敛的判据依赖 late_acc_gain 与 val_acc，
    无法在这个二维平面里分开，所以这两类会混在同一区域——
    这本身是如实的呈现，不做美化。
    """
    d = runs[runs["fault_mode"] != "diverging"].copy()

    YLO, YHI = -0.09, 0.34
    fig, ax = plt.subplots(figsize=(9.4, 6.6))

    def _yfrac(v):
        """数据坐标 → axvspan 用的 axes 分数坐标。"""
        return (v - YLO) / (YHI - YLO)

    # 判据区底色：让阈值切出的区域一眼可读
    ax.axvspan(OVERFIT_TR_ACC, 1.02, ymin=_yfrac(OVERFIT_GAP), ymax=1.0,
               color=PALETTE["overfit"], alpha=.07, zorder=0)
    ax.axvspan(-0.02, UNDERFIT_TR_ACC, ymin=0.0, ymax=_yfrac(UNDERFIT_GAP),
               color=PALETTE["underfit"], alpha=.07, zorder=0)

    _scatter_by_mode(ax, d, "final_train_acc", "final_gap")

    # 阈值线（与 gen_sweep.py 的 diagnose() 完全一致）
    ax.axvline(OVERFIT_TR_ACC, color="#1A1A1A", lw=1.4, ls="--", zorder=2)
    ax.axhline(OVERFIT_GAP, color="#1A1A1A", lw=1.4, ls="--", zorder=2)
    ax.axvline(UNDERFIT_TR_ACC, color="#52525B", lw=1.2, ls=":", zorder=2)
    ax.axhline(UNDERFIT_GAP, color="#52525B", lw=1.2, ls=":", zorder=2)

    # 区域标注 —— 全部放在无数据的空白区，不压点
    ax.text(0.885, 0.332, "过拟合判据区：train_acc ≥ 0.90 且 gap ≥ 0.12\n"
                          "9 组过拟合全部落在此区内",
            ha="right", va="top", fontsize=9.0, color="#8A3A12", linespacing=1.5)
    ax.text(0.015, -0.082, "欠拟合判据区：train_acc < 0.72 且 gap < 0.03\n"
                           "14 组欠拟合全部落在此区内",
            ha="left", va="bottom", fontsize=9.0, color="#4B4580", linespacing=1.5)
    ax.text(0.015, 0.332, "平台期与正常收敛在此平面内不可分\n"
                          "二者的判据依赖 late_acc_gain 与 final_val_acc，\n"
                          "属于另一组变量",
            ha="left", va="top", fontsize=8.8, color="#52525B", linespacing=1.5)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(YLO, YHI)
    finish(ax, xlabel="末轮训练准确率 final_train_acc（比例）",
           ylabel="末轮泛化差距 final_gap = train − val（比例）",
           title="参考标签判据的平面结构：阈值线即 diagnose() 的实际判定条件")

    # 图例：发散组在本图确实未画，但必须保留条目并说明原因（课程第 4 条：不硬截）
    handles = _mode_handles(d)
    handles[-1].set_label("发散（10 组，末轮指标缺失，未画）")
    legend_outside(ax, handles, "训练状态（颜色 + 形状）")
    fig.text(0.125, -0.005,
             f"基于 {len(d)} 组非发散实验；虚线为过拟合判据，点线为欠拟合判据，"
             "浅色底为对应判据区。发散实验的末轮指标缺失，不在此平面内。",
             fontsize=8.8, color="#8A8A93")
    save(fig, "fig10_decision_boundary.png")


# ======================================================================
# 图 7：超参空间中的训练状态分布
# ======================================================================
def fig7_hparam_fault_map(runs: pd.DataFrame):
    """
    学习率 × 隐藏层宽度平面上的训练状态分布。

    实测结论（写进标题，不做美化）：
      · 发散几乎由学习率单独决定 —— lr < 0.3 的 45 组里发散 0 组；
        lr ≥ 0.3 的 15 组里发散 10 组（67%）。
      · 其余四类在 (lr, hidden_width) 平面上高度重叠，单看超参无法区分，
        必须联合结果指标才能判定 —— 这正是第 2.1 节「多维性」的实证。
    """
    fig, ax = plt.subplots(figsize=(9.4, 6.2))
    _scatter_by_mode(ax, runs, "lr", "hidden_width")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(0.3, color="#1A1A1A", lw=1.4, ls="--", zorder=2)
    ax.text(0.3, 2.0, " lr = 0.3\n 左侧 45 组：发散 0 组\n 右侧 15 组：发散 10 组",
            ha="left", va="bottom", fontsize=9.0, color="#8A3A12", linespacing=1.5)

    finish(ax, xlabel="学习率 lr（对数刻度，无量纲）",
           ylabel="隐藏层宽度 hidden_width（神经元数，对数刻度）",
           title="超参空间中的训练状态分布：发散由学习率单独决定，其余状态高度重叠")
    legend_outside(ax, _mode_handles(runs), "训练状态（颜色 + 形状）")
    fig.text(0.125, -0.005,
             "全部 60 组实验；两个轴均为对数刻度。"
             "发散实验的末轮指标虽缺失，但其超参配置本身完整，故全部可画。",
             fontsize=8.8, color="#8A8A93")
    save(fig, "fig9_hparam_fault_map.png")


# ======================================================================
# 图 8：自报置信度与分类正确性的关系 + 诊断延迟
# ======================================================================
def fig8_confidence_latency(v1: pd.DataFrame, v2: pd.DataFrame):
    """
    左：自报置信度是否随分类正确性变化。
    右：两种提示策略的诊断延迟分布。

    左图要如实呈现一个事实：v2 全部判对，其置信度集中在 0.95~1.00，
    因此**无法计算**置信度与正确性的相关系数（样本方差为 0）。
    这不是数据缺失，是 v2 在本批数据上没有提供可用于区分对错的信号。
    """
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4))
    fig.subplots_adjust(top=0.82, wspace=0.42)

    # ---- 左：置信度分组 ----
    ax = axes[0]
    groups, labels, colors = [], [], []
    for df, tag in [(v1, "v1"), (v2, "v2")]:
        for ok, name in [(True, "判对"), (False, "判错")]:
            sub = df[df["llm_correct"] == ok]
            if sub.empty:
                continue
            groups.append(sub["confidence"].to_numpy())
            labels.append(f"{tag}\n{name}\n(n={len(sub)})")
            colors.append(PALETTE["healthy"] if ok else PALETTE["diverging"])

    bp = ax.boxplot(groups, positions=range(len(groups)), widths=.55,
                    patch_artist=True, showfliers=False, zorder=2,
                    medianprops=dict(color="#1A1A1A", lw=1.6),
                    whiskerprops=dict(color="#71717A", lw=1.1),
                    capprops=dict(color="#71717A", lw=1.1))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(.28)
        patch.set_edgecolor("#71717A")
        patch.set_linewidth(1.0)

    rng = np.random.default_rng(7)
    for i, g in enumerate(groups):
        jitter = rng.uniform(-.13, .13, size=len(g))
        ax.scatter(np.full(len(g), i) + jitter, g, s=26,
                   c=colors[i], marker="o", alpha=.85,
                   edgecolors="white", linewidths=.5, zorder=3)

    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(labels, fontsize=9)
    finish(ax, ylabel="模型自报置信度 confidence（0–1）",
           title="置信度是否随正确性变化")

    # ---- 右：延迟分布 ----
    ax = axes[1]
    lat = [v1["latency"].to_numpy(), v2["latency"].to_numpy()]
    bp = ax.boxplot(lat, positions=[0, 1], widths=.5, patch_artist=True,
                    showfliers=False, zorder=2,
                    medianprops=dict(color="#1A1A1A", lw=1.6),
                    whiskerprops=dict(color="#71717A", lw=1.1),
                    capprops=dict(color="#71717A", lw=1.1))
    for patch, c in zip(bp["boxes"], [PALETTE["overfit"], PALETTE["plateau"]]):
        patch.set_facecolor(c)
        patch.set_alpha(.28)
        patch.set_edgecolor("#71717A")
        patch.set_linewidth(1.0)
    for i, g in enumerate(lat):
        jitter = rng.uniform(-.12, .12, size=len(g))
        ax.scatter(np.full(len(g), i) + jitter, g, s=26,
                   c=[PALETTE["overfit"], PALETTE["plateau"]][i],
                   marker="o", alpha=.85, edgecolors="white",
                   linewidths=.5, zorder=3)
        ax.text(i, g.max() + .35, f"均值 {g.mean():.1f} s",
                ha="center", va="bottom", fontsize=9, color="#52525B")

    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"提示策略 v1\n(n={len(v1)})", f"提示策略 v2\n(n={len(v2)})"],
                       fontsize=9)
    ax.set_ylim(0, max(v1["latency"].max(), v2["latency"].max()) + 1.6)
    finish(ax, ylabel="单次诊断延迟（秒）",
           title="两种提示策略的诊断延迟")

    fig.suptitle("自报置信度与分类正确性的关系及诊断成本",
                 x=0.075, ha="left", fontsize=14, color="#1A1A1A", y=1.02,
                 fontweight="bold")
    fig.text(0.075, 0.935,
             "左：v2 全部判对、置信度集中在 0.95~1.00，样本方差为 0，"
             "因此无法计算置信度与正确性的相关系数；右：延迟差异很小，"
             "提示策略改写没有带来额外成本",
             fontsize=9.5, color="#71717A")
    save(fig, "fig11_confidence_latency.png")


def main():
    use_course_style()
    runs, v1, v2 = load()
    print(f"载入 runs={runs.shape} v1={v1.shape} v2={v2.shape}")
    print("生成补充图中 ...")
    fig6_decision_boundary(runs)
    fig7_hparam_fault_map(runs)
    fig8_confidence_latency(v1, v2)
    print("完成")


if __name__ == "__main__":
    main()
