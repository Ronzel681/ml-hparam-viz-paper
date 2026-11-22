# -*- coding: utf-8 -*-
"""
诊断分歧的归因分析
==================

回答一个问题：**LLM 判错的那些实验，是 LLM 真错了，还是 ground truth 的硬阈值
制造了一个人为的「模糊带」？**

方法：把每组实验按其**离判定边界的距离**分层，看分歧是否集中在边界附近。

    margin = 到最近判定边界的距离（各判据取最小值）

若分歧全部集中在小 margin 区间 → 说明分歧源于定义模糊，不是能力差距。
若分歧出现在大 margin 区间 → 说明 LLM 确有系统性判断错误。

这个分析是论文第 5 章「深度分析」的关键：它决定了这个评测到底能得出什么结论。

用法：
    python analyze_disagreement.py --eval agent_eval_quick
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
REPORTS = os.path.join(HERE, "..", "reports")

sys.path.insert(0, HERE)
from gen_sweep import diagnose  # noqa: E402

FAULT_CN = {"healthy": "正常收敛", "overfit": "过拟合", "underfit": "欠拟合",
            "plateau": "平台期", "diverging": "发散"}


def margin_to_boundary(row: dict) -> tuple:
    """
    返回 (margin, 说明)。

    margin = 该实验**离自己真实标签的判定边界有多远**（正数 = 稳稳落在标签区内）。

    ⚠️ 必须按「真实标签」算，而不是对所有边界取最小值 —— 后者会让每个实验
       都落在其它标签的负侧，得出「全是负数」的无意义结论。

    各标签的余量定义（label 区间的临界距离）：
        过拟合   min(train_acc - 0.90, gap - 0.12)   合取条件，取最紧的那个
        欠拟合   min(0.72 - train_acc, 0.03 - gap)
        平台期   min(0.008 - |late_gain|, 0.78 - val_acc)
        正常收敛 距「最近一个故障条件被触发」的距离（取负的最小值）
        发散     0（已触发硬判据）
    """
    if row.get("diverged"):
        return 0.0, "发散（已触发硬判据）"

    tr = row.get("final_train_acc", np.nan)
    va = row.get("final_val_acc", np.nan)
    gap = row.get("final_gap", np.nan)
    lg = row.get("late_acc_gain", np.nan)
    label = row.get("truth") or row.get("fault_mode")

    if label == "overfit":
        if not (np.isfinite(tr) and np.isfinite(gap)):
            return np.nan, "无法计算"
        return min(tr - 0.90, gap - 0.12), "过拟合（train_acc≥0.90 且 gap≥0.12）"

    if label == "underfit":
        if not (np.isfinite(tr) and np.isfinite(gap)):
            return np.nan, "无法计算"
        return min(0.72 - tr, 0.03 - gap), "欠拟合（train_acc<0.72 且 gap<0.03）"

    if label == "plateau":
        if not (np.isfinite(lg) and np.isfinite(va)):
            return np.nan, "无法计算"
        return min(0.008 - abs(lg), 0.78 - va), "平台期（|late_gain|<0.008 且 val_acc<0.78）"

    if label == "healthy":
        # 正常收敛 = 三个故障条件都没触发；余量 = 距「最近一个被触发」的距离
        cand = []
        if np.isfinite(tr) and np.isfinite(gap):
            cand.append(max(0.90 - tr, 0.12 - gap))   # 过拟合条件的缺口
        if np.isfinite(tr) and np.isfinite(gap):
            cand.append(max(tr - 0.72, gap - 0.03))   # 欠拟合条件的缺口
        if np.isfinite(lg) and np.isfinite(va):
            cand.append(max(abs(lg) - 0.008, va - 0.78))
        if not cand:
            return np.nan, "无法计算"
        return min(cand), "正常收敛（三个故障条件均未触发）"

    return np.nan, "无法计算"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="agent_eval")
    args = ap.parse_args()

    runs = pd.read_csv(os.path.join(DATA, "runs.csv"))
    ev = pd.read_csv(os.path.join(DATA, f"{args.eval}.csv"))

    merged = ev.merge(runs[["run_id", "late_acc_gain", "diverged", "loss_peak",
                            "partially_diverged"]], on="run_id", how="left")

    margins, bounds = [], []
    for _, r in merged.iterrows():
        m, b = margin_to_boundary(r.to_dict())
        margins.append(m)
        bounds.append(b)
    merged["margin"] = margins
    merged["nearest_boundary"] = bounds

    L = []
    A = L.append
    A("# 诊断分歧归因分析")
    A("")
    A(f"> 数据来源：`data/{args.eval}.csv`（{len(merged)} 组实验）")
    A("")

    # ---- 1. 分歧集中在哪 ----
    A("## 1. 分歧的分布特征")
    A("")
    dis = merged[merged["truth"] != merged["llm"]]
    agree = merged[merged["truth"] == merged["llm"]]
    A(f"- 判错 {len(dis)} 组，判对 {len(agree)} 组")
    A(f"- 判错组的边界余量中位数：**{dis['margin'].median():+.4f}**")
    A(f"- 判对组的边界余量中位数：**{agree['margin'].median():+.4f}**")
    A("")
    A("### 按余量分箱")
    A("")
    bins = [(-np.inf, 0.0, "余量 < 0（已在错误一侧）"),
            (0.0, 0.02, "0 ~ 0.02（紧贴边界）"),
            (0.02, 0.05, "0.02 ~ 0.05（靠近边界）"),
            (0.05, 0.10, "0.05 ~ 0.10"),
            (0.10, np.inf, "> 0.10（远离边界）")]
    A("| 边界余量区间 | 实验数 | LLM 判对 | LLM 判错 | 判错率 |")
    A("|---|---|---|---|---|")
    for lo, hi, label in bins:
        g = merged[(merged["margin"] > lo) & (merged["margin"] <= hi)]
        if not len(g):
            continue
        wrong = int((g["truth"] != g["llm"]).sum())
        A(f"| {label} | {len(g)} | {len(g) - wrong} | {wrong} | {wrong / len(g):.0%} |")
    A("")

    # 关键结论
    near = merged[(merged["margin"] >= 0) & (merged["margin"] < 0.05)]
    near_wrong = int((near["truth"] != near["llm"]).sum())
    far = merged[merged["margin"] >= 0.05]
    far_wrong = int((far["truth"] != far["llm"]).sum())
    total_wrong = len(dis)

    A("### 结论")
    A("")
    if total_wrong:
        share = near_wrong / total_wrong if total_wrong else 0
        A(f"- 判错的 {total_wrong} 组中，**{near_wrong} 组（{share:.0%}）位于边界余量 < 0.05 的模糊带内**")
        if len(far):
            A(f"- 边界余量 ≥ 0.05 的 {len(far)} 组中，判错 {far_wrong} 组（{far_wrong / len(far):.0%}）")
        A("")

    # ---- 2. LLM 的偏差方向 ----
    A("## 2. LLM 的系统性偏差")
    A("")
    A("逐条列出分歧，看 LLM 把真实标签判成了什么：")
    A("")
    A("| 实验 | 真实标签 | LLM 判为 | 规则判为 | train_acc | val_acc | 泛化差距 | 边界余量 | LLM 置信度 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for _, r in dis.iterrows():
        A(f"| {r['run_id']} | {FAULT_CN[r['truth']]} | {FAULT_CN[r['llm']]} | "
          f"{FAULT_CN[r['rule']]} | {r['final_train_acc']:.3f} | {r['final_val_acc']:.3f} | "
          f"{r['final_gap']:+.3f} | {r['margin']:+.4f} | {r['confidence']:.2f} |")
    A("")

    # 偏差方向统计
    from collections import Counter
    pairs = Counter((r["truth"], r["llm"]) for _, r in dis.iterrows())
    A("偏差方向统计（真实 → LLM 判为）：")
    A("")
    for (t, p), n in pairs.most_common():
        A(f"- {FAULT_CN[t]} → {FAULT_CN[p]}：{n} 组")
    A("")

    # 关键检查：LLM 判 overfit 时，train_acc 是否真的饱和
    llm_of = dis[dis["llm"] == "overfit"]
    if len(llm_of):
        saturated = (llm_of["final_train_acc"] >= 0.90).sum()
        A(f"**关键检查**：LLM 判为过拟合并被判错的 {len(llm_of)} 组中，"
          f"训练准确率已达饱和（≥0.90）的仅 **{saturated}** 组。")
        A("")
        A("这说明 LLM 的过拟合判定**没有把「训练准确率饱和」当作必要前提**，"
          "而是看到泛化差距大就直接归为过拟合。这是一个可修正的提示词缺陷——"
          "过拟合在定义上是「训练集已拟合、验证集没跟上」的**合取条件**，"
          "两者缺一不可。")
        A("")

    # ---- 3. 可改进方向 ----
    A("## 3. 可改进方向")
    A("")
    A("基于以上分析，提示词可做三处强化：")
    A("")
    A("1. **明确合取条件**：过拟合必须同时满足「训练准确率已饱和」与「泛化差距大」，"
       "而非任一满足。")
    A("2. **给出可判定的数值门槛**：让模型按给定的数值条件判断，"
       "而不是凭「感觉差距大」。")
    A("3. **区分过拟合与平台期**：平台期的特征是「训练准确率本身也没到很高」，"
       "而过拟合是「训练准确率已很高但验证跟不上」。")
    A("")
    A("修改后应重新跑同一批实验做对照，这构成第 5 章的提示词消融实验。")
    A("")

    text = "\n".join(L)
    with open(os.path.join(REPORTS, "disagreement_analysis.md"), "w", encoding="utf-8") as f:
        f.write(text)
    merged.to_csv(os.path.join(DATA, f"{args.eval}_with_margin.csv"), index=False)

    print(text)
    print(f"\n报告 -> reports/disagreement_analysis.md")


if __name__ == "__main__":
    main()
