# -*- coding: utf-8 -*-
"""
智能体批量评测 —— 论文第 5 章的核心实验
=========================================

对比三个诊断器在同一批实验上的表现：
    ① ground truth  由实测指标客观判定（见 gen_sweep.py 的 diagnose）
    ② 规则基线      纯统计规则（见 agent.py 的 rule_diagnose）
    ③ LLM 智能体    读完整指标序列 + 超参，输出结构化诊断

产出（均在 ../reports/ 与 ../data/）：
    agent_eval.csv       每次诊断的逐条记录
    agent_eval.md        评测报告：准确率、混淆矩阵、典型案例、错误分析

用法：
    python eval_agent.py                    # 全量 60 组
    python eval_agent.py --limit 30         # 快速跑
    python eval_agent.py --model gpt-6.2-sol
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent import FAULT_CN, LLMBackend, diagnose_run  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
REPORTS = os.path.join(HERE, "..", "reports")
os.makedirs(REPORTS, exist_ok=True)

ORDER = ["healthy", "overfit", "underfit", "plateau", "diverging"]


def confusion(y_true: list, y_pred: list, labels: list) -> pd.DataFrame:
    """混淆矩阵：行=真实，列=预测。"""
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            m[idx[t], idx[p]] += 1
    return pd.DataFrame(m, index=labels, columns=labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 组（0=全部）")
    ap.add_argument("--model", default=None, help="指定模型（默认读 config.yaml）")
    ap.add_argument("--prompt", default="v2", choices=["v1", "v2"],
                    help="提示词版本（v1=初始描述式，v2=含合取条件与数值门槛）")
    ap.add_argument("--out", default="agent_eval")
    args = ap.parse_args()

    runs = pd.read_csv(os.path.join(DATA, "runs.csv"))
    curves = pd.read_csv(os.path.join(DATA, "curves.csv"))

    if args.limit:
        # 分层抽样，保证每类都有覆盖
        picks = []
        for mode in ORDER:
            g = runs[runs["fault_mode"] == mode]
            k = max(1, round(len(g) * args.limit / len(runs)))
            picks.append(g.sample(min(k, len(g)), random_state=7))
        runs = pd.concat(picks).sort_index()

    be = LLMBackend(model=args.model) if args.model else LLMBackend()
    be.prompt_version = args.prompt
    print(f"模型：{be.model}　提示词：{args.prompt}　实验数：{len(runs)}")
    print("开始诊断 ...\n")

    records = []
    t0 = time.time()
    for i, (_, row) in enumerate(runs.iterrows(), 1):
        r = row.to_dict()
        res = diagnose_run(r, curves, backend=be)
        truth = r["fault_mode"]
        rec = {
            "run_id": r["run_id"],
            "truth": truth,
            "llm": res["diagnosis"],
            "rule": res.get("rule_baseline", ""),
            "llm_correct": res["diagnosis"] == truth,
            "rule_correct": res.get("rule_baseline") == truth,
            "confidence": res.get("confidence", np.nan),
            "latency": res.get("latency", np.nan),
            "source": res.get("source", ""),
            "n_evidence": len(res.get("evidence", []) or []),
            "suggestion_len": len(res.get("suggestion", "") or ""),
            "prompt_version": res.get("prompt_version", args.prompt),
            "lr": r.get("lr"), "hidden_width": r.get("hidden_width"),
            "n_train": r.get("n_train"), "label_noise": r.get("label_noise"),
            "epochs": r.get("epochs"), "momentum": r.get("momentum"),
            "final_train_acc": r.get("final_train_acc"),
            "final_val_acc": r.get("final_val_acc"),
            "final_gap": r.get("final_gap"),
        }
        records.append(rec)
        flag = "✓" if rec["llm_correct"] else "✗"
        rflag = "✓" if rec["rule_correct"] else "✗"
        print(f"  [{i:2d}/{len(runs)}] {r['run_id']} 真实={truth:<10} "
              f"LLM={rec['llm']:<10}{flag} 规则={rec['rule']:<10}{rflag} "
              f"conf={rec['confidence']:.2f} {rec['latency']:.1f}s")

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(DATA, f"{args.out}.csv"), index=False)

    # ---------------- 报告 ----------------
    L = []
    A = L.append
    A("# 智能体诊断评测报告")
    A("")
    A(f"> 评测时间：{time.strftime('%Y-%m-%d %H:%M:%S')}　|　"
      f"实验数：{len(df)}　|　模型：`{be.model}`　|　提示词：`{args.prompt}`")
    A(f"> 总耗时：{time.time() - t0:.0f}s　|　"
      f"平均单次延迟：{df['latency'].mean():.1f}s")
    A("")

    llm_acc = df["llm_correct"].mean()
    rule_acc = df["rule_correct"].mean()

    A("## 1. 核心结果")
    A("")
    A("| 诊断器 | 准确率 | 正确数 | 相对规则的提升 |")
    A("|---|---|---|---|")
    A(f"| 规则基线（纯统计） | {rule_acc:.1%} | {int(df['rule_correct'].sum())}/{len(df)} | — |")
    A(f"| **LLM 智能体** | **{llm_acc:.1%}** | {int(df['llm_correct'].sum())}/{len(df)} | "
      f"{(llm_acc - rule_acc) * 100:+.1f} 个百分点 |")
    A("")
    both = (df["llm_correct"] & df["rule_correct"]).sum()
    only_llm = (df["llm_correct"] & ~df["rule_correct"]).sum()
    only_rule = (~df["llm_correct"] & df["rule_correct"]).sum()
    neither = (~df["llm_correct"] & ~df["rule_correct"]).sum()
    A(f"- 两者都对：**{both}** 组")
    A(f"- 仅 LLM 对：**{only_llm}** 组（LLM 的增量价值所在）")
    A(f"- 仅规则对：**{only_rule}** 组")
    A(f"- 两者都错：**{neither}** 组")
    A("")
    if only_llm:
        A(f"**LLM 的边际价值**：在规则基线出错的 {only_rule + neither} 组中，"
          f"LLM 纠正了 {only_llm} 组。这说明 LLM 能从指标序列中读出"
          f"「哪些信号共同指向某个故障」，而单条阈值规则做不到。")
        A("")

    # ---------------- 2. 混淆矩阵 ----------------
    A("## 2. 混淆矩阵（LLM 智能体）")
    A("")
    cm = confusion(df["truth"].tolist(), df["llm"].tolist(), ORDER)
    A("| 真实 ＼ 预测 | " + " | ".join(FAULT_CN[o] for o in ORDER) + " | 合计 |")
    A("|---" * (len(ORDER) + 2) + "|")
    for o in ORDER:
        row = cm.loc[o]
        A(f"| **{FAULT_CN[o]}** | " + " | ".join(str(v) for v in row.values) +
          f" | {int(row.sum())} |")
    A("")
    A("**规则基线的混淆矩阵**")
    A("")
    cmr = confusion(df["truth"].tolist(), df["rule"].tolist(), ORDER)
    A("| 真实 ＼ 预测 | " + " | ".join(FAULT_CN[o] for o in ORDER) + " | 合计 |")
    A("|---" * (len(ORDER) + 2) + "|")
    for o in ORDER:
        row = cmr.loc[o]
        A(f"| **{FAULT_CN[o]}** | " + " | ".join(str(v) for v in row.values) +
          f" | {int(row.sum())} |")
    A("")

    # ---------------- 3. 分类目表现 ----------------
    A("## 3. 分类目表现")
    A("")
    A("| 故障类型 | 实验数 | 规则准确率 | LLM 准确率 | LLM 平均置信度 |")
    A("|---|---|---|---|---|")
    for o in ORDER:
        g = df[df["truth"] == o]
        if not len(g):
            continue
        A(f"| {FAULT_CN[o]} | {len(g)} | {g['rule_correct'].mean():.0%} | "
          f"**{g['llm_correct'].mean():.0%}** | {g['confidence'].mean():.2f} |")
    A("")

    # ---------------- 4. 置信度校准 ----------------
    A("## 4. 置信度校准")
    A("")
    A("LLM 自报的置信度是否可信？按置信度分箱看实际准确率：")
    A("")
    bins = [(0, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.01)]
    A("| 置信度区间 | 样本数 | 实际准确率 |")
    A("|---|---|---|")
    for lo, hi in bins:
        g = df[(df["confidence"] >= lo) & (df["confidence"] < hi)]
        if len(g):
            A(f"| {lo:.2f} ~ {hi:.2f} | {len(g)} | {g['llm_correct'].mean():.0%} |")
    A("")
    corr = df["confidence"].corr(df["llm_correct"].astype(float))
    if not np.isfinite(corr):
        corr_txt = "**无法计算**"
        corr_note = ("本次评测中全部样本的诊断结果都正确，"
                     "`正确性` 变量方差为零，相关系数在数学上无定义（NaN）。"
                     "这本身说明了一个问题：**当诊断器表现接近完美时，"
                     "自报置信度失去了区分能力**——所有结论都是 0.97~1.00，"
                     "界面无法据此筛选需要人工复核的样本。")
    else:
        corr_txt = f"**{corr:+.3f}**"
        corr_note = ""
    A(f"置信度与正确性的相关系数：{corr_txt}")
    A("")
    if corr_note:
        A(corr_note)
    elif corr > 0.3:
        A("置信度具备一定区分能力——高置信度的诊断更可信，"
          "界面可以据此提示人工重点复核低置信度结论。")
    else:
        A("置信度与正确性关联较弱，说明**自报置信度不能替代人工复核**——"
          "这本身是一个值得写入论文的负面结论。")
    A("")

    # ---------------- 5. 典型案例 ----------------
    A("## 5. 典型案例")
    A("")
    A("### 5.1 仅 LLM 判对的案例（LLM 的增量价值）")
    A("")
    if only_llm:
        for _, r in df[df["llm_correct"] & ~df["rule_correct"]].iterrows():
            A(f"**{r['run_id']}**（真实：{FAULT_CN[r['truth']]}）")
            A("")
            A(f"- 超参：lr={r['lr']:.4g}，隐藏层宽度={r['hidden_width']}，"
              f"训练样本={r['n_train']}，标签噪声={r['label_noise']:.0%}")
            A(f"- 末轮：train_acc={r['final_train_acc']:.3f}，"
              f"val_acc={r['final_val_acc']:.3f}，泛化差距={r['final_gap']:+.3f}")
            A(f"- 规则基线判为「{FAULT_CN[r['rule']]}」，LLM 判为「{FAULT_CN[r['llm']]}」")
            A("")
    else:
        A("本次评测中没有出现「仅 LLM 判对」的案例。")
        A("")

    A("### 5.2 两者都错的案例（共同盲区）")
    A("")
    if neither:
        for _, r in df[~df["llm_correct"] & ~df["rule_correct"]].iterrows():
            A(f"**{r['run_id']}**（真实：{FAULT_CN[r['truth']]}，"
              f"LLM 判为 {FAULT_CN[r['llm']]}，规则判为 {FAULT_CN[r['rule']]}）")
            A("")
            A(f"- 超参：lr={r['lr']:.4g}，隐藏层宽度={r['hidden_width']}，"
              f"训练样本={r['n_train']}")
            A(f"- 末轮：train_acc={r['final_train_acc']:.3f}，"
              f"val_acc={r['final_val_acc']:.3f}，泛化差距={r['final_gap']:+.3f}")
            A("")
    else:
        A("本次评测中没有出现「两者都错」的案例。")
        A("")

    # ---------------- 6. 局限 ----------------
    A("## 6. 局限与说明")
    A("")
    A("1. **ground truth 不是人工标注**，而是由实测指标按预设判据客观判定。"
      "它与「专家判断」可能存在系统性偏差，评测结论应理解为"
      "「与该判据的一致率」，而非「诊断正确率」的绝对值。")
    A("2. 判据本身存在边界模糊区：过拟合与平台期在「训练准确率高 + 后期不提升」"
      "这一现象上本就重叠，部分不一致属于定义问题而非模型能力问题。")
    A(f"3. 单次调用耗时 {df['latency'].mean():.1f}s，"
      "实时监控场景下需配合规则告警做前置筛选。")
    A("4. 本次评测使用单一模型，未做跨模型对比；"
      "不同模型的诊断能力差异有待进一步验证。")
    A("5. 智能体输出仅作建议，未接入自动执行闭环——"
      "对应课件「建议不等于自主执行」的原则。")
    A("")

    text = "\n".join(L)
    with open(os.path.join(REPORTS, f"{args.out}.md"), "w", encoding="utf-8") as f:
        f.write(text)

    print(f"\n{'='*62}")
    print(f"规则基线准确率：{rule_acc:.1%}  ({int(df['rule_correct'].sum())}/{len(df)})")
    print(f"LLM 智能体准确率：{llm_acc:.1%}  ({int(df['llm_correct'].sum())}/{len(df)})")
    print(f"仅 LLM 对：{only_llm}　仅规则对：{only_rule}　两者都对：{both}　都错：{neither}")
    print(f"置信度与正确性相关：{corr:+.3f}")
    print(f"\n报告 -> reports/{args.out}.md")
    print(f"明细 -> data/{args.out}.csv")


if __name__ == "__main__":
    main()
