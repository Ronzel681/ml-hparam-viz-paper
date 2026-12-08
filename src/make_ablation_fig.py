# -*- coding: utf-8 -*-
"""
提示词消融配图
==============

产出第 5 章用的消融对比图：
    fig4_prompt_ablation.png   v1 vs v2 的混淆矩阵 + v1 错判在判据平面上的位置

设计要点：
    · 分类目用定性色板 + 形状双通道（沿用全篇规范）
    · 数值对比用发散色阶，0 为中性中心
    · 三联图并排，一眼看清「错在哪、错多少、是不是边界问题」

用法：
    python make_ablation_fig.py --v1 agent_eval_v1 --v2 agent_eval_v2
"""
from __future__ import annotations

import argparse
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
from viz_style import DATA, DPI, OUT, finish, use_course_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)

use_course_style()

FAULT_CN = {"healthy": "正常收敛", "overfit": "过拟合", "underfit": "欠拟合",
            "plateau": "平台期", "diverging": "发散"}
ORDER = ["healthy", "overfit", "underfit", "plateau", "diverging"]
PALETTE = {"healthy": "#2B5C8F", "overfit": "#D95F02", "underfit": "#7570B3",
           "plateau": "#1B9E77", "diverging": "#C0392B"}


def confusion(df):
    idx = {l: i for i, l in enumerate(ORDER)}
    m = np.zeros((len(ORDER), len(ORDER)))
    for t, p in zip(df["truth"], df["llm"]):
        m[idx[t], idx[p]] += 1
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="agent_eval_v1")
    ap.add_argument("--v2", default="agent_eval_v2")
    args = ap.parse_args()

    use_course_style()          # 每次开跑都重新套课程样式

    d1 = pd.read_csv(os.path.join(DATA, f"{args.v1}.csv"))
    d2 = pd.read_csv(os.path.join(DATA, f"{args.v2}.csv"))
    common = sorted(set(d1["run_id"]) & set(d2["run_id"]))
    d1 = d1[d1["run_id"].isin(common)].reset_index(drop=True)
    d2 = d2[d2["run_id"].isin(common)].reset_index(drop=True)
    n = len(common)

    fig = plt.figure(figsize=(15.4, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.32,
                          left=0.055, right=0.985, top=0.80, bottom=0.13)

    # ---- ① v1 混淆矩阵 ----
    for k, (d, tag) in enumerate([(d1, "v1"), (d2, "v2")]):
        ax = fig.add_subplot(gs[0, k])
        cm = confusion(d)
        # 发散色阶：0 为中性中心（偏离对角线的程度）
        off = cm.copy().astype(float)
        np.fill_diagonal(off, 0)
        lim = max(1, off.max())
        im = ax.imshow(off, cmap="RdBu_r",
                       norm=matplotlib.colors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim))
        for i in range(len(ORDER)):
            for j in range(len(ORDER)):
                v = cm[i, j]
                if v == 0:
                    continue
                tc = "white" if off[i, j] > lim * 0.55 else "#1A1A1A"
                ax.text(j, i, int(v), ha="center", va="center",
                        fontsize=11, color=tc, fontweight="bold")
        ax.set_xticks(range(len(ORDER)))
        ax.set_yticks(range(len(ORDER)))
        ax.set_xticklabels([FAULT_CN[o] for o in ORDER], rotation=38,
                           ha="right", fontsize=9)
        ax.set_yticklabels([FAULT_CN[o] for o in ORDER], fontsize=9)
        acc = d["llm_correct"].mean()
        wrong = int((~d["llm_correct"]).sum())
        finish(ax, xlabel="LLM 预测", ylabel="真实标签",
               title=f"提示词 {tag}：准确率 {acc:.0%}（错 {wrong}/{n}）")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)

    # ---- ③ v1 错判样本在判据平面上的位置 ----
    # 说明：早期版本此面板为「到判定边界的余量散点」。复核发现该余量跨类别不可比
    # （阈值宽度不同、剩余类无单一门槛、发散样本恒为 0），无法支持「错判集中在模糊带」，
    # 故改为直接呈现错判样本在判据平面上的实测位置，不做任何跨类别分箱。
    ax = fig.add_subplot(gs[0, 2])
    p1 = d1.dropna(subset=["final_train_acc", "final_gap"]).copy()
    ok = p1[p1["llm_correct"]]
    bad = p1[~p1["llm_correct"]]
    bad_of = bad[bad["llm"] == "overfit"]      # 被误判为过拟合的样本
    bad_ot = bad[bad["llm"] != "overfit"]

    xlo, xhi = 0.28, 1.03
    ylo, yhi = -0.10, 0.36
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    # 过拟合判据区：train_acc >= 0.90 且 final_gap >= 0.12
    ax.axvspan(0.90, xhi, ymin=(0.12 - ylo) / (yhi - ylo), ymax=1,
               color="#D95F02", alpha=0.10, zorder=1, lw=0)
    # 欠拟合判据区：train_acc < 0.72 且 final_gap < 0.03
    ax.axvspan(xlo, 0.72, ymin=0, ymax=(0.03 - ylo) / (yhi - ylo),
               color="#7570B3", alpha=0.10, zorder=1, lw=0)
    ax.axvline(0.90, color="#D95F02", lw=1.2, ls="--", zorder=2)
    ax.axhline(0.12, color="#D95F02", lw=1.2, ls="--", zorder=2)
    ax.axvline(0.72, color="#7570B3", lw=1.2, ls=":", zorder=2)
    ax.axhline(0.03, color="#7570B3", lw=1.2, ls=":", zorder=2)

    ax.scatter(ok["final_train_acc"], ok["final_gap"], c="#B6C2CF", marker="o",
               s=34, alpha=0.75, edgecolors="white", linewidths=0.5, zorder=3)
    ax.scatter(bad_ot["final_train_acc"], bad_ot["final_gap"], c="#DC2626", marker="X",
               s=64, alpha=0.95, edgecolors="white", linewidths=0.7, zorder=5)
    ax.scatter(bad_of["final_train_acc"], bad_of["final_gap"], c="#F59E0B", marker="s",
               s=70, alpha=0.95, edgecolors="#7C2D12", linewidths=0.9, zorder=6)

    ax.text(0.965, 0.335, "过拟合判据区", fontsize=8.8, color="#B45309",
            ha="right", va="top")
    ax.text(0.30, -0.085, "欠拟合判据区", fontsize=8.8, color="#4C1D95",
            ha="left", va="bottom")
    ax.annotate(f"被误判为过拟合 {len(bad_of)} 组\ntrain_acc 全部 < 0.90",
                xy=(0.845, 0.205), xytext=(0.545, 0.240), fontsize=8.8, color="#7C2D12",
                ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#F59E0B", lw=0.8,
                          alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.1,
                                connectionstyle="arc3,rad=-0.12"))
    finish(ax, xlabel="末轮训练准确率 final_train_acc",
           ylabel="末轮泛化差距 final_gap",
           title="v1 的错判落在判据平面的哪里？")
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#B6C2CF",
               markeredgecolor="white", markersize=7, label=f"v1 判对（{len(ok)}）"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#F59E0B",
               markeredgecolor="#7C2D12", markersize=7,
               label=f"错判为过拟合（{len(bad_of)}）"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="#DC2626",
               markeredgecolor="white", markersize=7,
               label=f"其余错判（{len(bad_ot)}）"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=8.8,
              handletextpad=0.4, labelspacing=0.35)

    fig.text(0.055, 0.925,
             "两种提示策略的对照：把自然语言描述换成带数值门槛的合取条件",
             fontsize=14.5, color="#1A1A1A", ha="left", va="bottom",
             fontweight="bold")
    fig.text(0.055, 0.878,
             f"同一批 {n} 组实验、同一模型。左：v1 描述式提示策略；中：v2 合取条件式提示策略；"
             f"右：v1 的 {len(bad)} 组错判在「训练准确率 × 泛化差距」判据平面上的实测位置"
             f"（已剔除 {n - len(p1)} 组末轮指标缺失的发散实验）",
             fontsize=9.5, color="#71717A", ha="left", va="bottom")

    out = os.path.join(OUT, "fig4_prompt_ablation.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  fig4_prompt_ablation.png")
    print(f"  v1 准确率 {d1['llm_correct'].mean():.1%}　v2 准确率 {d2['llm_correct'].mean():.1%}")


if __name__ == "__main__":
    main()
