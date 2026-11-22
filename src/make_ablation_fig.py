# -*- coding: utf-8 -*-
"""
提示词消融配图
==============

产出第 5 章用的消融对比图：
    fig4_prompt_ablation.png   v1 vs v2 的混淆矩阵 + 分类目准确率 + 边界余量散点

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
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "out")
os.makedirs(OUT, exist_ok=True)

DPI = 200

_CJK = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "STHeiti",
        "Songti SC", "Arial Unicode MS"]
_avail = {f.name for f in fm.fontManager.ttflist}
CJK = next((f for f in _CJK if f in _avail), None)
if CJK is None:
    raise RuntimeError("未找到中文字体")
FONT_RC = {"font.sans-serif": [CJK, "DejaVu Sans"],
           "font.family": "sans-serif",
           "axes.unicode_minus": False}
plt.rcParams.update(FONT_RC)
plt.rcParams.update({"figure.dpi": DPI, "savefig.dpi": DPI})

FAULT_CN = {"healthy": "正常收敛", "overfit": "过拟合", "underfit": "欠拟合",
            "plateau": "平台期", "diverging": "发散"}
ORDER = ["healthy", "overfit", "underfit", "plateau", "diverging"]
PALETTE = {"healthy": "#2B5C8F", "overfit": "#D95F02", "underfit": "#7570B3",
           "plateau": "#1B9E77", "diverging": "#C0392B"}


def finish(ax, xlabel=None, ylabel=None, title=None):
    plt.rcParams.update(FONT_RC)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color="#333333")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color="#333333")
    if title:
        ax.set_title(title, loc="left", fontsize=12, color="#1A1A1A", pad=9)
    ax.tick_params(labelsize=9, colors="#555555", length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#CCCCCC")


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
        ax.set_facecolor("#FCFCFD")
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

    # ---- ③ 边界余量 vs 判定对错 ----
    ax = fig.add_subplot(gs[0, 2])
    ax.set_facecolor("#FCFCFD")
    margin_file = os.path.join(DATA, f"{args.v1}_with_margin.csv")
    margins = {}
    if os.path.exists(margin_file):
        md = pd.read_csv(margin_file).set_index("run_id")
        margins = md["margin"].to_dict()

    for d, tag, color, mk, off_y in [(d1, "v1", "#DC2626", "X", 0.06),
                                     (d2, "v2", "#16A34A", "o", -0.06)]:
        xs, ys, cs = [], [], []
        for _, r in d.iterrows():
            m = margins.get(r["run_id"], np.nan)
            if not np.isfinite(m):
                continue
            xs.append(m)
            ys.append(off_y + (r["llm_correct"] * 0.02))
            cs.append(color if not r["llm_correct"] else "#94A3B8")
        ax.scatter(xs, ys, c=cs, marker=mk, s=58, alpha=0.9,
                   edgecolors="white", linewidths=0.7, zorder=4)

    ax.axvline(0, color="#94A3B8", lw=1.2, ls="--", zorder=2)
    ax.axvline(0.05, color="#CBD5E1", lw=1.2, ls=":", zorder=2)
    ax.set_ylim(-0.16, 0.16)
    ax.set_yticks([-0.06, 0.06])
    ax.set_yticklabels(["提示词 v1", "提示词 v2"], fontsize=10)
    finish(ax, xlabel="该实验到自身判定边界的余量（越大越稳健）",
           ylabel="", title="错误是否集中在边界附近？")
    ax.text(0.05, 0.145, "模糊带边界", fontsize=8.6, color="#94A3B8", ha="left")
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#94A3B8",
               markeredgecolor="white", markersize=8, label="判对"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="#DC2626",
               markeredgecolor="white", markersize=8, label="判错"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=9.5,
              ncol=2, handletextpad=0.4)

    fig.text(0.055, 0.925,
             "提示词消融：把自然语言描述换成带数值门槛的合取条件",
             fontsize=14.5, color="#1A1A1A", ha="left", va="bottom",
             fontweight="bold")
    fig.text(0.055, 0.878,
             f"同一批 {n} 组实验、同一模型。左：v1 描述式提示词；中：v2 合取条件式提示词；"
             "右：每组实验到判定边界的余量 —— 错误是否集中在模糊带内",
             fontsize=9.5, color="#71717A", ha="left", va="bottom")

    out = os.path.join(OUT, "fig4_prompt_ablation.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  fig4_prompt_ablation.png")
    print(f"  v1 准确率 {d1['llm_correct'].mean():.1%}　v2 准确率 {d2['llm_correct'].mean():.1%}")


if __name__ == "__main__":
    main()
